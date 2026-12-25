"""Local, read-only, layer-streamed SD-Turbo inference, for low Windows commit.
The CLIP encoder, denoiser and VAE all read the original SD-Turbo tensors.
See stabilityai/sd-turbo configs for the 23-layer encoder and epsilon schedule.
"""
import os
import json,struct,math,time
import numpy as np
import qwen as q
from ground31 import encode

def gelu(x):
    return x*.5*(1+np.tanh(.79788456*x*(1+.044715*x*x)))
def silu(x):
    return x/(1+np.exp(-np.clip(x,-65,65)))
def attention(q,k,v,heads,causal=False):
    c=q.shape[-1]//heads
    q,k,v=[a.reshape(-1,heads,c).transpose(1,0,2) for a in (q,k,v)]
    result=np.empty_like(q)
    # Only one query stripe per head is live. This caps O(hw^2) allocations.
    for i in range(heads):
        for j in range(0,q.shape[1],256):
            s=q[i,j:j+256]@k[i].T
            s*=1/math.sqrt(c)
            if causal:s[np.triu_indices(len(s),1)]=-np.inf
            s-=np.max(s,axis=1,keepdims=True)
            np.exp(s,out=s);s/=np.sum(s,axis=1,keepdims=True)
            result[i,j:j+256]=s@v[i]
    return result.transpose(1,0,2).reshape(-1,c*heads)
class Stream:
    def __init__(self,stop):
        self.path=q.ROOT/q.name('turbo')
        self.stop=stop
        with self.path.open('rb') as f:
            n=struct.unpack('<Q',f.read(8))[0]
            if n>20_000_000:raise ValueError('잘못된 가중치 헤더')
            self.data=json.loads(f.read(n));self.offset=f.tell()
    def get(self,k):
        q.guard(self.stop)
        t=self.data[k]
        if t['dtype']!='F32':raise ValueError('SD-Turbo F32 가중치가 필요합니다.')
        return np.memmap(self.path,dtype='f',mode='r',offset=self.offset+t['data_offsets'][0],shape=tuple(t['shape']))
    def norm(self,x,k,group=False,eps=1e-5):
        a=x.reshape(-1,32,x.shape[-1]//32) if group else x
        axis=(0,2) if group else -1
        a=a-a.mean(axis,keepdims=True)
        a/=np.sqrt(np.mean(a*a,axis,keepdims=True)+eps)
        a=a.reshape(x.shape)
        a*=self.get(k+'.weight');a+=self.get(k+'.bias')
        return a
    def linear(self,x,k):
        y=x@self.get(k+'.weight').T
        if k+'.bias' in self.data:y+=self.get(k+'.bias')
        return y
    def conv(self,x,k,stride=1):
        w=self.get(k+'.weight');b=self.get(k+'.bias')
        if w.shape[-1]==1:return x@w[:,:,0,0].T+b
        assert w.shape[2:]==(3,3)
        h,d,c=x.shape;rows=max(1,2000000//(9*c*d))
        out=np.empty(((h+stride-1)//stride,(d+stride-1)//stride,w.shape[0]),'f')
        tiles=np.lib.stride_tricks.sliding_window_view(np.pad(x,((1,1),(1,1),(0,0))),(3,3),axis=(0,1))[::stride,::stride]
        mat=w.reshape(len(w),-1)
        for start in range(0,len(tiles),rows):
            q.guard(self.stop)
            z=tiles[start:start+rows]
            out[start:start+rows]=(np.ascontiguousarray(z).reshape(-1,c*9)@mat.T+b).reshape(len(z),z.shape[1],-1)
        return out
    def text(self,text):
        k='conditioner.embedders.0.model.'
        ids=encode(text)[0].tolist()
        ids=ids[:76]+[49407] if len(ids)>77 else ids+[0]*(77-len(ids))
        x=self.get(k+'token_embedding.weight')[ids]+self.get(k+'positional_embedding')
        for i in range(23):
            pre=k+f'transformer.resblocks.{i}.'
            a=self.norm(x,pre+'ln_1')@self.get(pre+'attn.in_proj_weight').T+self.get(pre+'attn.in_proj_bias')
            x+=self.linear(attention(*np.split(a,3,1),16,True),pre+'attn.out_proj')
            x+=self.linear(gelu(self.linear(self.norm(x,pre+'ln_2'),pre+'mlp.c_fc')),pre+'mlp.c_proj')
        return self.norm(x,k+'ln_final')
    def block(self,x,k):
        h=self.conv(silu(self.norm(x,k+'.in_layers.0',True)),k+'.in_layers.2')
        h+=self.linear(self.temb,k+'.emb_layers.1')
        y=self.conv(silu(self.norm(h,k+'.out_layers.0',True)),k+'.out_layers.3')
        return y+(x if x.shape==y.shape else self.conv(x,k+'.skip_connection'))
    def spatial(self,x,k):
        f=self.linear(self.norm(x,k+'.norm',True,1e-6),k+'.proj_in').reshape(-1,x.shape[-1])
        b=k+'.transformer_blocks.0.'
        for i in [1,2]:
            p=b+'attn'+str(i)+'.'
            a=self.norm(f,b+'norm'+str(i));context=a if i==1 else self.context
            v=attention(self.linear(a,p+'to_q'),self.linear(context,p+'to_k'),self.linear(context,p+'to_v'),f.shape[1]//64)
            f+=self.linear(v,p+'to_out.0')
        a,g=np.split(self.linear(self.norm(f,b+'norm3'),b+'ff.net.0.proj'),2,1)
        f+=self.linear(a*gelu(g),b+'ff.net.2')
        return x+self.linear(f,k+'.proj_out').reshape(x.shape)
    def unet(self,x,t,update):
        k='model.diffusion_model.'
        r=t*np.exp(-np.log(10000.)*np.arange(160)/160)
        emb=np.r_[np.cos(r),np.sin(r)].astype('f')
        self.temb=silu(self.linear(silu(self.linear(emb,k+'time_embed.0')),k+'time_embed.2'))
        x=self.conv(x,k+'input_blocks.0.0');skip=[x]
        for i in range(1,12):
            b=k+f'input_blocks.{i}'
            if i%3==0:x=self.conv(x,b+'.0.op',2)
            else:
                x=self.block(x,b+'.0')
                if i<9:x=self.spatial(x,b+'.1')
            skip.append(x);update(i)
        x=self.block(x,k+'middle_block.0')
        x=self.spatial(x,k+'middle_block.1')
        x=self.block(x,k+'middle_block.2')
        for i in range(12):
            b=k+f'output_blocks.{i}'
            x=self.block(np.concatenate((x,skip.pop()),axis=-1),b+'.0')
            if i>=3:x=self.spatial(x,b+'.1')
            if i in (2,5,8):x=self.conv(x.repeat(2,0).repeat(2,1),b+('.1.conv' if i==2 else '.2.conv'))
            update(12+i)
        return self.conv(silu(self.norm(x,k+'out.0',True)),k+'out.2')
    def vae(self,x,update):
        k='first_stage_model.decoder.'
        def block(x,b):
            h=self.conv(silu(self.norm(x,b+'.norm1',True,1e-6)),b+'.conv1')
            h=self.conv(silu(self.norm(h,b+'.norm2',True,1e-6)),b+'.conv2')
            return h+(x if x.shape==h.shape else self.conv(x,b+'.nin_shortcut'))
        x=self.conv(self.conv(x/.18215,'first_stage_model.post_quant_conv'),k+'conv_in')
        x=block(x,k+'mid.block_1')
        b=k+'mid.attn_1.'
        y=self.norm(x,b+'norm',True,1e-6)
        x+=self.conv(attention(*(self.conv(y,b+s) for s in 'qkv'),1).reshape(x.shape),b+'proj_out')
        x=block(x,k+'mid.block_2')
        for i in (3,2,1,0):
            update(61+(3-i)*2,'SD-Turbo · 픽셀 복원 '+str(4-i)+'/4')
            for j in range(3):x=block(x,k+f'up.{i}.block.{j}')
            if i:x=self.conv(x.repeat(2,0).repeat(2,1),k+f'up.{i}.upsample.conv')
        x=self.conv(silu(self.norm(x,k+'norm_out',True,1e-6)),k+'conv_out')
        return np.clip((x+1)*127.5,0,255).astype('uint8')
    def draw(self,text,seed,update,size=384,steps=1):
        update(27,'SD-Turbo · 층별 읽기 · 문장 해석')
        self.context=self.text(text)
        sigmas=self.get('denoiser.sigmas')
        x=np.random.default_rng(seed).standard_normal((size//8,size//8,4),dtype='f')*sigmas[-1]
        ticks=[999,499] if steps==2 else [999]
        for j,t in enumerate(ticks):
            sigma=sigmas[t]
            eps=self.unet(x/math.sqrt(1+float(sigma)**2),t,lambda i:update(31+round(28*(j+i/24)/steps),f'SD-Turbo · 층별 생성 {i+1}/24'))
            x+=eps*((sigmas[ticks[j+1]] if j+1<len(ticks) else 0)-sigma)
        return self.vae(x,update)
if __name__=='__main__':
    import threading
    from PIL import Image
    t=time.monotonic()
    def report(p,m):print(round(time.monotonic()-t,1),m,q.memory(),flush=True)
    pic=Stream(threading.Event()).draw('close-up photograph of the exposed internal components of one smartphone, rear cover removed, intact rectangular frame, battery, rear camera and circuit board mounted in place, straight overhead view, white background',36,report,384)
    Image.fromarray(pic).save('trial.png')
    print(time.monotonic()-t)
