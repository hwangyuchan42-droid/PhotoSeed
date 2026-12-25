"""CPU sprite compositing. All positions refer to the edit image, including off-screen parts."""
import math
import cv2 as cv
import numpy as np

def clip_pair(hw,shape,x,y):
    h,w=hw[:2];a,b=shape[:2]
    u=max(0,x);v=max(0,y);r=min(w,x+b);d=min(h,y+a)
    if r<=u or d<=v:return None
    return (np.s_[v:d,u:r],np.s_[v-y:d-y,u-x:r-x])

def softness(m,sigma):
    # Broad penumbra on a smaller buffer. The physical extent stays in image units.
    h,w=m.shape
    factor=max(1,min(int(sigma/2),max(1,min(w,h)//4)))
    small=cv.resize(m,(max(1,w//factor),max(1,h//factor)),interpolation=cv.INTER_AREA) if factor>1 else m
    z=cv.GaussianBlur(small,(0,0),max(.65,sigma/factor),borderType=cv.BORDER_CONSTANT)
    return cv.resize(z,(w,h)) if factor>1 else z

def b8(a):return np.clip(np.rint(a),0,255).astype(np.uint8)

def floor_geometry(pic,mask):
    """Keep the initial support point distinct from the back edge of the floor."""
    h,w=mask.shape
    _,y,_,height=cv.boundingRect(mask)
    foot=y+height-1
    # Accept a horizontal seam only if a strong, consistent colour jump spans
    # most of the frame. Ignore the subject and any protected holes in it.
    start=max(1,round(h*.35))
    end=min(h-1,round(h*.92))
    step=max(1,w//300)
    rows=pic[start-1:end:1,::step].astype(np.int16)
    block=mask[start-1:end,::step]!=0
    change=np.diff(rows,axis=0)
    change[block[1:]|block[:-1]]=0
    shift=np.median(change,axis=1)
    score=np.max(np.abs(shift),axis=1)
    edge=0
    if score.size and score.max()>=18:
        j=int(score.argmax())
        consistent=(np.abs(change[j]-shift[j]).max(axis=1)<max(14,score[j]*.5))
        if consistent.mean()>=.53:
            edge=start+j
    if edge and foot<edge:
        foot=edge+round((h-1-edge)*.32)
    return foot,edge

class Layer:
    def __init__(self,pic,m):
        x,y,w,h=cv.boundingRect(m)
        if min(w,h)<1:raise ValueError('선택 영역을 확인하세요.')
        self.mid=(x+w*.5,y+h*.5)
        self.alpha=m[y:y+h,x:x+w].copy()
        self.ink=pic[y:y+h,x:x+w]*self.alpha[:,:,None]
        self.key=None;self.shkey=None;self.shadow=None
    def geometry(self,size,angle,soft):
        if self.key==(size,angle,soft):return
        h,w=self.alpha.shape;s=size/100.
        mat=cv.getRotationMatrix2D((w/2,h/2),angle,s)
        c,r=np.abs(mat[0,:2]);W=math.ceil(w*c+h*r)+6;H=math.ceil(h*c+w*r)+6
        if W*H>13300000:raise ValueError('크기 또는 회전 각도를 줄여 주세요.')
        mat[:,2]+=[(W-w)/2,(H-h)/2]
        self.x=round(self.mid[0]-W/2);self.y=round(self.mid[1]-H/2)
        a=cv.warpAffine(self.alpha*255,mat,(W,H))
        rgb=cv.warpAffine(self.ink,mat,(W,H))
        solid=(a>127).astype('uint8')
        x,y,w,h=cv.boundingRect(solid)
        if not w:raise ValueError("선택 영역이 너무 작습니다.")
        self.bottom=y+h-1;self.width=w;self.height=h
        self.cx=int(np.median(np.where(solid[max(0,y+h-max(2,h//24)):y+h])[1]))
        if soft>0:
            # Taper inward to avoid importing background colors.
            ramp=cv.distanceTransform(solid,cv.DIST_L2,3)
            fade=np.clip(ramp/(soft+1.),0,1)
            a=b8(a*fade);rgb=b8(rgb*fade[:,:,None])
        self.a=a;self.inverse=cv.cvtColor(255-a,cv.COLOR_GRAY2RGB);self.rgb=rgb
        self.key=(size,angle,soft);self.shkey=None
    def make_shadow(self,light,alt,density,gap):
        if self.shkey==(light,alt,density,gap):return
        height=self.height;w=self.width;bottom=self.bottom
        slope=-math.cos(math.radians(light))/max(.21,math.tan(math.radians(alt)))
        depth=.39*math.sin(math.radians(light))/max(.7,math.tan(math.radians(alt)))
        # A non-zero projected footprint avoids singular side-light projections.
        depth=math.copysign(max(.075,abs(depth)),depth if abs(depth)>.00001 else 1.)
        sigma=min(32,max(1,height*.028+gap*.05))
        pad=int(sigma*3)+6
        a,b=self.a.shape;left=math.floor(min(0,height*slope))-pad
        top=math.floor(min(0,height*depth))-pad-int(.10*height)
        width=b+int(math.ceil(abs(slope)*height))+2*pad
        rows=math.ceil(abs(depth)*height)+2*pad+int(.2*height)
        k=min(1,960/max(width,rows))
        W,H=max(1,round(width*k)),max(1,round(rows*k))
        mat=np.array([[1,-slope,bottom*slope-left],[0,-depth,bottom*depth-top]],'f')*k
        projected=cv.warpAffine(self.a,mat,(W,H)).astype('f')/255
        shadow=.65*softness(projected,sigma*k)
        contact=np.zeros_like(projected)
        cv.ellipse(contact,(round((self.cx-left-gap*slope)*k),round((-top-gap*depth)*k)),
                   (max(1,round(.30*w*k)),max(1,round(.038*height*k))),0,0,360,1,-1)
        shadow+=softness(contact,max(1,.023*height*k))*(.65*math.exp(-gap/max(1,height*.065)))
        shadow*=density/100/(1+gap/max(1,height))
        shade=b8(np.minimum(shadow,1)*255)
        if k<1:shade=cv.resize(shade,(width,rows))
        self.shadow=255-cv.merge([shade,cv.convertScaleAbs(shade,alpha=.94),cv.convertScaleAbs(shade,alpha=.84)])
        self.shx=round(left+gap*slope);self.shy=round(bottom+top+gap*(1+depth))
        self.shkey=(light,alt,density,gap)
    def draw(self,bg,delta,size=100,angle=0,light=145,density=38,alt=52,soft=0,ground=None,protect=None,orig=None,floor_edge=0,receiver=None):
        self.geometry(size,angle,soft)
        x=self.x+round(delta[0]);y=self.y+round(delta[1])
        out=bg.copy();mask=np.zeros(bg.shape[:2],'uint8')
        part=clip_pair(bg.shape,self.a.shape,x,y)
        if part is None:
            if protect is not None:cv.copyTo(orig,protect,out)
            return out,mask
        if density:
            gap=0 if ground is None else max(0,int(ground-y-self.bottom))
            self.make_shadow(light,alt,density,gap)
            q=clip_pair(bg.shape,self.shadow.shape,x+self.shx,y+self.shy)
            if q:
                dst,src=q
                # Clip after blurring so even the penumbra stays on the ground.
                cut=max(0,int(floor_edge)-dst[0].start) if ground is not None else 0
                if cut<dst[0].stop-dst[0].start:
                    target=out[dst][cut:]
                    shade=self.shadow[src][cut:]
                    if receiver is not None:
                        from space19 import receive
                        depth,ref=receiver
                        shade=b8(255-(255-shade)*receive(depth[dst][cut:],ref)[...,None])
                    cv.multiply(target,shade,dst=target,scale=1/255)
        dst,src=part
        cv.multiply(out[dst],self.inverse[src],dst=out[dst],scale=1/255)
        cv.add(out[dst],self.rgb[src],dst=out[dst])
        mask[dst]=(self.a[src]>127).astype('uint8')
        if protect is not None:
            cv.copyTo(orig,protect,out)
        return out,mask

def guess_light(m,shadow):
    x,y,w,h=cv.boundingRect(m)
    xs=np.where(m[y+h-max(2,h//18):y+h])[1]
    yy,xx=np.where(shadow)
    if not len(xs) or len(xx)<max(18,m.sum()*.012):return None
    dx=xx-np.median(xs);dy=(yy-y-h+1)/.39
    dist=np.hypot(dx,dy)
    idx=dist>max(3,w*.23)
    if idx.sum()<20:return None
    u,v=np.mean(dx[idx]),np.mean(dy[idx])
    if np.hypot(u,v)<np.mean(dist[idx])*.45:return None
    return round(math.degrees(math.atan2(v,-u)))%360
