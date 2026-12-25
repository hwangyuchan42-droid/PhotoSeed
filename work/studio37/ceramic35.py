"""Material and contact refinement on the PS27 mug's fitted surface."""
import numpy as np
import cv2 as cv

def cylinder(mask,quad):
    # Use the central silhouette, avoiding the handle and clipped edges.
    left,right=np.percentile(quad[:,0],[0,100]).round().astype(int)
    strip=mask[:,left:right+1]>0
    h,w=strip.shape
    y=h-1-np.argmax(strip[::-1],axis=0)
    x=np.linspace(-1,1,w)
    ok=(y<h-2)&(y>quad[:,1].max())&(abs(x)<.92)
    pitch=.074
    if ok.sum()>.68*w:
        fit=np.polyfit(x[ok],y[ok],2)
        if np.median(abs(np.polyval(fit,x[ok])-y[ok]))<.018*w and abs(fit[1])<.10*w:
            pitch=float(np.clip(-2*fit[0]/w,.006,.124))
    return dict(angle=.89,pitch=pitch,tilt=0.,residual=None)

def ceramic(value,liquid,light,color,seed):
    y,x=np.indices(value.shape[:2],dtype='f')
    r=np.random.default_rng(seed)
    u=(x-226)/(125-.028*(y-135))
    s=u*np.sign(light)
    v=(y-133)/285
    # A wide reflected window, narrow frame and softer counter-reflection.
    front=np.clip((v-.11+.098*u*u)*120,0,1)*np.clip((1-abs(u))*34,0,1)
    window=(np.exp(-((s-.56)/.205)**6)*.68+.32*np.exp(-((s-.56)/.34)**2))
    window*=1-.81*np.exp(-((s-.531)/.022)**2)
    window*=1-.38*np.exp(-((v-.32+.045*u*u)/.023)**2)
    window*=np.clip((.87-v)*2,0,1)
    shine=front*(window*.32+.27*np.exp(-((s+.92)/.058)**2))
    body=value.astype('f')*(1+.08*np.clip(v,0,1)[:,:,None])
    bounce=front*np.clip((v-.61)*2.5,0,1)*np.clip(1-v,0,.17)*5
    body+=bounce[:,:,None]*np.float32([22,9,-6])
    body+=(255-body)*shine[:,:,None]
    body+=np.float32([3,4,6])*front[:,:,None]
    # Use the trained liquid mask for occlusion by the lip.
    mask=np.uint8(liquid>.5)
    if mask.any():
        distance=cv.distanceTransform(mask,cv.DIST_L2,5)
        edge=np.exp(-distance/4.5)*np.clip((147-y)/6,0,1)
        noise=cv.GaussianBlur(r.standard_normal(x.shape,dtype='f'),(5,5),.96)
        crema=np.clip(edge*(1.28+noise)+.1*noise,0,1)
        coffee=np.float32([49,24,13])+crema[:,:,None]*np.float32([161,93,41])
        wr=np.exp(-((s-.47+noise*.028)/.28)**6)*np.clip((y-134)/24,0,1)
        coffee+=wr[:,:,None]*np.float32([102,94,85])
        coffee+=r.normal(0,2,(*x.shape,1)).astype('f')
        body=body*(1-liquid[:,:,None])+coffee*liquid[:,:,None]
    return np.clip(body,0,255)

def room(top,x,y,glow,r):
    # Softly defocused window and dark vertical dividers behind the table.
    H,W=x.shape
    sky=np.float32([231,238,226])
    light=np.clip((glow-.51)*6,0,1)
    light*=(1-.78*np.exp(-((glow-.83)/.031)**4))*(1-.64*np.exp(-((y-.21)/.023)**4))
    dark=top*np.float32([.55,.53,.52])
    b=dark*(1-light[:,:,None])+sky*light[:,:,None]
    for _ in range(7):
        cv.circle(b,(int(r.uniform()*W),int(r.uniform(0,.31)*H)),int(r.uniform(.008,.023)*H),(248,181,112),-1)
    return cv.resize(cv.GaussianBlur(cv.resize(b,(W//4,H//4)),(0,0),H*.005),(W,H),interpolation=cv.INTER_CUBIC)

def contact(shadow,alpha,px,sx,sy):
    y,x=np.indices(alpha.shape,dtype='f')
    bottom=np.max(y*(alpha>.64),axis=0)
    base=np.max(bottom)
    dx=(x-px)/sx
    dy=(y-base)/sy
    foot=np.clip((.205-abs(dx))*55,0,1)
    close=foot*np.exp(-np.maximum(0,y-bottom)/(.007*sy))
    ambient=np.exp(-(dx/.225)**2-((dy+.026)/.054)**2)
    return shadow*(1-.54*close)*(1-.29*ambient)
