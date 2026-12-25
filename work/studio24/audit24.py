"""Conservative lower bound on individual PS24 coefficients that flip an 8-bit RGB channel.
For each Walsh basis vector, use only the 192 closest quantisation boundaries in each
direction. Single-parameter subtraction acts linearly before final clipping and rounding.
No gradient substitution. Float rounding uncertainty around a half-integer is excluded.
"""
from dense24 import *
import time,sys
from PIL import Image
root=Path('../../outputs/PhotoSeed_18/engine')
def limits(values,output,slope=1.,valid=None):
    thresholds=np.full((2,65536),np.inf,'d')
    idx=np.arange(65536,dtype='uint16')
    parity=np.unpackbits(idx.view('u1')).reshape(-1,16).sum(1)%2
    for direction in (1,-1):
        dist=.5+(output.astype('f')-values)*direction
        dist[(output==(255 if direction==1 else 0)) | (dist<=.00000001)]=np.inf
        if valid is not None:dist[~valid]=np.inf
        for i in np.argsort(dist)[:192]:
            if not np.isfinite(dist[i]):break
            # Dropping a positive coefficient subtracts the Walsh basis, so it
            # moves this pixel up when the basis sign is negative.
            plus=(parity[idx&i]==(1 if direction==1 else 0))
            d=(dist[i]+.00000001)*256*BAGS/slope
            np.minimum(thresholds[0],np.where(plus,d,np.inf),out=thresholds[0])
            np.minimum(thresholds[1],np.where(plus,np.inf,d),out=thresholds[1])
    return thresholds
def audit(prompt,seed,guide=None,save=None):
    trace=[];start=time.monotonic()
    pred,actual=decode(prompt,seed,root,guide=guide,trace=trace)
    pic=compose(pred,guide)
    if save:Image.fromarray(pic).save(save)
    if guide is None:vals=pred;valid=np.ones(pred.shape,bool);slope=1.
    else:
        assert guide.shape==pred.shape
        smooth=cv.GaussianBlur(guide.astype('f'),(0,0),4)
        slope=.45;delta=slope*(pred-smooth);valid=np.abs(delta)<16
        vals=guide.astype('f')+np.clip(delta,-18,18)
    assert np.array_equal(np.clip(np.rint(vals),0,255).astype('u1'),pic)
    th=np.concatenate([limits(vals[:,:,c].ravel(),pic[:,:,c].ravel(),slope,valid[:,:,c].ravel()) for c in range(3)],1)
    nz=[];changes=[]
    with (root/MODEL).open('rb') as f:
        for v in trace:
            z=n=0
            for j in range(0,H,32):
                w=cv.convertFp16(np.fromfile(f,'<i2',32*P).reshape(32,P))
                w*=v[j:j+32,None]
                z+=np.count_nonzero(w)
                n+=np.count_nonzero(w>th[0])+np.count_nonzero(w<-th[1])
                del w
            nz.append(int(z));changes.append(int(n))
    report=dict(prompt=prompt,seed=seed,guide=guide is not None,nonzero_per_block=nz,affected_per_block=changes,nonzero=sum(nz),at_least=sum(changes),seconds=round(time.monotonic()-start,1))
    print(report,flush=True);return report
if __name__=='__main__':
    prompts=['a passenger airplane flying in a clear blue sky','길 위의 빨간 버스','접시 위에 놓인 피자','잔디밭의 강아지','탁자 위의 꽃병','눈 덮인 산에서 스키 타는 사람','해변의 서퍼와 파란 바다','푸른 들판 위의 얼룩말']
    target=Path('../../outputs/PhotoSeed_24');target.mkdir(exist_ok=True)
    out=[]
    for i,p in enumerate(prompts[:int(sys.argv[1]) if len(sys.argv)>1 else None]):
        out.append(audit(p,36,save=target/f'Dense_{i}.png'))
        Path('audit24_precise.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),'utf8')
