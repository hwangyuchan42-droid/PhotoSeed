"""Surface selection, local inverse UV projection and light-aware ink."""
import cv2 as cv
import numpy as np
import re
from functools import lru_cache

def target(s):
    # A poster title above a product is not printed on the product.
    if s.get('sign') or (s.get('pos') in ('top','bottom') and not re.search('표면|인쇄|각인|printed on',s['info'])):return None
    t=s['info'].lower()
    for kind,rx in (
        ('원통',r'머그|컵|텀블러|캔(?:에|\s|$)|물병|유리병|와인병|병에|보온병|원통|화분|꽃병|\b(mug|tumbler|cup|can of|soda can|bottle|vase|cylinder)\b'),
        ('구면',r'축구공|야구공|농구공|풍선|구체|구면|(?:^|\s)공에|\b(ball|sphere|balloon|basketball|football)\b'),
        ('자동',r'표면|라벨|인쇄|각인|물체|제품|가방|셔츠|옷에|상자|노트북|케이스|모자|책에|포장지|벽에|자동차|접시|쿠션|\b(surface|print on|printed|label|box|shirt|bag|case|hat|wall|car|book|pillow|plate)\b')):
        if re.search(rx,t):return kind
    if re.search(r'\S+에\s*(?:이?라고|글자|문구|적어|새겨|써|넣|$)|\bon (?:the |a )?\w+\s*$',t.strip()) and not s.get('pos'):return '자동'

@lru_cache(1)
def _depth(h,w,data):
    import space19
    return space19.depth(np.frombuffer(data,'u1').reshape(h,w,3))
def depth(img):
    small=cv.resize(img,None,fx=min(1,640/max(img.shape[:2])),fy=min(1,640/max(img.shape[:2])),interpolation=cv.INTER_AREA)
    d=_depth(*small.shape[:2],small.tobytes())
    return cv.resize(d,(img.shape[1],img.shape[0]))

@lru_cache(1)
def _subject(h,w,data,anchor):
    img=np.frombuffer(data,'u1').reshape(h,w,3)
    z=depth(img)
    h,w=z.shape
    x,y=anchor or (w//2,h//2)
    if not anchor:
        # Find a compact foreground region with a plausible centre, not the closest pixel.
        yy,xx=np.ogrid[:h,:w]
        scores=cv.GaussianBlur(z,(0,0),max(1,min(w,h)*.025))-.95*((xx/w-.5)**2+(yy/h-.5)**2)
        y,x=map(int,np.unravel_index(np.argmax(scores),z.shape))
        x=int(.55*x+.45*w/2);y=int(.55*y+.45*h/2)
    import models
    masks=models.predict(models.encode(img),[(x,y,1)])
    best=None
    for mask in masks:
        if not .012<mask.mean()<.92 or not mask[y,x]:continue
        x0,y0,a,b=cv.boundingRect(mask)
        fill=mask.sum()/(a*b)
        score=fill*.35+.45*min(1,mask.mean()/.23)+.25*z[mask>0].mean()-.13*(x0==0 or y0==0 or x0+a>=w or y0+b>=h)
        if best is None or score>best[0]:best=score,mask
    if best is None:raise ValueError('인쇄할 물체를 구분하기 어렵습니다. 편집실에서 물체를 선택한 뒤 글자를 넣으세요.')
    return best[1]
def subject(img,z,anchor=None):
    return _subject(*img.shape[:2],img.tobytes(),anchor)

def region(mask,text):
    m=(mask>0).astype('u1')
    h,w=m.shape
    x0,y0,a,b=cv.boundingRect(m)
    if a<36 or b<26:raise ValueError('글자를 넣을 물체가 너무 작습니다.')
    # Find the widest contiguous interior across a whole text band. Avoid handles and holes.
    best=None
    from flow34 import dense
    paragraph=dense(text)
    for k in ((.73,.65,.56,.47,.39,.30,.22,.16) if paragraph else (.42,.32,.23,.16)):
        half=max(10,int(b*k/2))
        for fraction in (.54,.47,.61,.40,.68,.33,.75):
            y=y0+int(b*fraction)
            if y-half<0 or y+half>=h:continue
            band=m[max(0,y-half):min(h,y+half+1)]
            runs=np.flatnonzero(np.diff(np.r_[0,band.min(0),0])).reshape(-1,2)
            for left,right in runs:
                span=right-left
                if span<32:continue
                score=span/a+.5*k-abs(fraction-.53)*.64-.15*abs((left+right)/2-x0-a/2)/a
                if paragraph:
                    score=(span/a)*k-.19*abs(fraction-.50)-.08*abs((left+right)/2-x0-a/2)/a
                if best is None or score>best[0]:
                    best=score,left+span*.074,right-span*.074-1,y-half,y+half
    if best is None:raise ValueError('연속된 표면을 찾지 못했습니다. 글자 영역을 직접 지정하세요.')
    _,l,r,t,d=best
    return np.float32([[l,t],[r,t],[r,d],[l,d]])

def estimate(z,quad,kind,mask=None):
    # Fit a plane plus transverse curvatures; reject jumps and non-smooth depth.
    u,v=np.meshgrid(np.linspace(-1,1,41),np.linspace(-1,1,27))
    dst=np.float32([[0,0],[40,0],[40,26],[0,26]])
    T=cv.getPerspectiveTransform(quad,dst)
    patch=cv.warpPerspective(z,T,(41,27))
    A=np.stack([np.ones_like(u),u,v,u*u,v*v,u*v],-1).reshape(-1,6)
    coeff=np.linalg.lstsq(A,patch.ravel(),rcond=None)[0]
    error=np.median(np.abs(A@coeff-patch.ravel()))
    _,sx,sy,cx,cy,cross=coeff
    if kind=='자동':
        if error>.055 or -cx<max(.016,3*error):kind='평면'
        elif -cy>max(.012,2*error) and -cy>.16*-cx:kind='구면'
        else:kind='원통'
    pitch=np.clip(-sy*1.1+.10,-.22,.27)
    curve=float(np.clip(.88-1.25*cx,.80,1.15))
    if kind=='평면':curve=0
    # Unknown surface orientation is deliberately bounded.
    return dict(kind=kind,angle=curve,pitch=float(pitch),tilt=float(np.clip(sx*.42,-.13,.13)),
                residual=cv.GaussianBlur((patch-(A@coeff).reshape(patch.shape)).astype('f'),(7,7),1.5) if error<.04 and curve else None,mask=mask)

def analyze(img,spec,mask=None,anchor=None):
    z=depth(img)
    if mask is None:mask=subject(img,z,anchor)
    q=region(mask,spec['text'])
    return q,estimate(z,q,spec.get('surface','자동'),mask)

def warp(raw,boxes,w,h,profile):
    # Inverse mapping keeps the sampling grid dense along both rims.
    if not profile:return raw,boxes
    sh,sw=raw.shape
    if profile["kind"]=="원호":sh=sw
    import relief27 as geo
    u=np.linspace(-1,1,sw,dtype='f')[None,:]
    v=np.linspace(-1,1,sh,dtype='f')[:,None]
    if profile['kind']=='원호':
        sign=1 if profile.get('bottom') else -1
        r=np.hypot(u,v)
        mx=np.arctan2(u,sign*v)/1.26
        my=(r-.728)*sign/.218
    elif profile.get('lathe'):
        mx,my=geo.maps(profile['lathe'],sw,sh,profile['bounds'])
    elif profile['kind']=='평면':
        mx,my=np.broadcast_arrays(u,v)
        if profile.get('bow'):
            bend=np.clip(profile['bow'],-.32,.32)
            my=(my-bend*(.5-u*u))/(1-abs(bend)*.53)
    else:
        theta=profile['angle']
        sine=np.sin(theta)
        arc=(1-np.sqrt(1-(u*sine)**2))/(1-np.cos(theta))
        drop=float(np.clip(profile['pitch']*w/h,-.32,.32))
        taper=1-arc*(.19 if profile['kind']=='구면' else .065)
        off=(.50-arc)*drop
        my=(v-off)/(taper*(.97-abs(drop)*.52))
        mx=np.arcsin(u*sine)/theta
        if profile['kind']=='구면':mx=mx/(1-.10*v*v)
        mx=mx+profile.get('tilt',0)*(1-mx*mx)
        mx,my=np.broadcast_arrays(mx,my)
    if profile.get('detail') is not None:mx,my=geo.distort(mx,my,profile['detail'])
    mx=np.ascontiguousarray((mx+1)*((raw.shape[1]-1)*.5),dtype='f')
    my=np.ascontiguousarray((my+1)*((raw.shape[0]-1)*.5),dtype='f')
    out=cv.remap(raw,mx,my,cv.INTER_LINEAR,borderMode=cv.BORDER_CONSTANT)
    if out[:2].any() or out[-2:].any() or out[:,:2].any() or out[:,-2:].any():
        raise ValueError('곡면에서 글자가 잘립니다. 영역을 넓혀 주세요.')
    import flow34
    return out,flow34.bounds(raw,out,boxes,mx,my)

def blend(clean,a,color,outline,profile,neon):
    # Estimate illumination from the erased surface. Keep texture and specular highlights in ink.
    x,y,w,h=cv.boundingRect(a)
    if not w:raise ValueError('표시되지 않는 글자가 있습니다.')
    if profile and profile.get('sign_light') and not neon:
        import finish32
        return finish32.lettering(clean,a,color,profile,x,y,w,h)
    crop=np.s_[max(0,y-8):y+h+8,max(0,x-8):x+w+8]
    bg=clean[crop].astype('f')
    alpha=a[crop]
    ink=np.float32(color)
    rim=cv.GaussianBlur(cv.dilate(alpha,np.ones((3,3),'u1')),(0,0),.88).astype('f')/255
    if profile and not neon:
        gray=cv.cvtColor(bg,cv.COLOR_RGB2GRAY)
        light=cv.GaussianBlur(gray,(0,0),max(1,min(9,h/20)))
        ref=np.median(light[alpha>50])
        gain=np.clip((light+28)/(ref+28),.40,1.35)
        reflection=np.maximum(light-ref,0)*.26
        ink=np.clip(ink*gain[:,:,None]**.8+((gray-light)*.34+reflection)[:,:,None],0,255)
        contrast=np.abs(gray-cv.cvtColor(ink,cv.COLOR_RGB2GRAY))
        rim*=np.clip((96-contrast)/76,0,.94)
        mask=profile.get('mask')
        if mask is not None:
            outside=mask[crop]==0
            if np.any(outside&(alpha>8)):raise ValueError('글자가 물체를 벗어납니다. 영역을 안쪽으로 옮겨 주세요.')
            rim[outside]=0
    else:rim*=.77
    A=alpha.astype('f')[:,:,None]/255
    if profile and profile.get('effect') and not neon:
        # Relief is separate from the ink. Cast only onto the receiving surface.
        l=float(profile.get('light',-.72))
        direction=1 if profile['effect']=='양각' else -1
        shift=np.clip(h*.054,1.2,5.0)
        T=np.float32([[1,0,-l*shift*direction],[0,1,.78*direction*shift]])
        cast=cv.warpAffine(A[:,:,0],T,(A.shape[1],A.shape[0]))
        cast=cv.GaussianBlur(cast,(0,0),.85)
        edge=(cv.Sobel(A[:,:,0],cv.CV_32F,1,0)*-l+cv.Sobel(A[:,:,0],cv.CV_32F,0,1)*.78)*direction
        inside=(mask[crop]>0) if mask is not None else np.ones_like(cast)
        bg=np.clip(bg*(1-.35*cast*inside)[:,:,None]+np.clip(edge*9,-29,33)[:,:,None]*inside[:,:,None],0,255)
        ink=np.clip(ink+np.clip(edge*7,-19,26)[:,:,None],0,255)
    rim=rim[:,:,None]
    out=clean.copy()
    out[crop]=np.clip(np.rint((bg*(1-rim)+np.float32(outline)*rim)*(1-A)+ink*A),0,255).astype('u1')
    return out
