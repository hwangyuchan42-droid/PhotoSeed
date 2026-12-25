"""Fit fascia edges around detected words. All coordinates come from the input image."""
import cv2 as cv
import numpy as np
import re

def paint(strip,default,pad):
    # Robust local paint estimate. Avoid sampling the window below the fascia.
    h,w=strip.shape[:2]
    roi=strip[pad:-pad,pad:-pad]
    hsv=cv.cvtColor(strip,cv.COLOR_RGB2HSV)
    samples=roi.reshape(-1,3).astype('i')
    ids=(samples//28)@np.array([100,10,1])
    hist=np.bincount(ids)
    if hist.max()<len(ids)*.082:return default
    tone=np.float32(np.median(samples[ids==hist.argmax()],axis=0))
    d=np.linalg.norm(strip.astype('f')-tone,axis=2)
    keep=d<48
    if keep.mean()<.24:return default
    if np.ptp(tone)>60:
        keep &= hsv[:,:,1]>90
    # Reconstruct smooth shading, excluding high-contrast residual strokes.
    k=max(2,h*.21)
    def blur(a):return cv.GaussianBlur(a.astype('f'),(0,0),k)
    gain=blur(keep)
    result=blur(strip*keep[:,:,None])+.05*tone
    fill=result/(gain[:,:,None]+.05)
    # Two paint colours may share one long OCR rectangle. Recover a real
    # diagonal colour boundary from both sides of the lettering.
    other=hist.copy()
    other[np.linalg.norm(np.stack(np.unravel_index(np.arange(len(hist)),(10,10,10)),axis=1)*28+14-tone,axis=1)<105]=0
    if other.max()>.063*len(ids):
        second=np.float32(np.median(samples[ids==other.argmax()],axis=0))
        if np.ptp(second)>88 and np.ptp(tone)>88:
            keep2=np.linalg.norm(strip.astype('f')-second,axis=2)<52
            runs=[]
            left=np.argmax([keep[:,:w//4].sum(),keep2[:,:w//4].sum()])
            L,R=(keep2,keep) if left else (keep,keep2)
            for y in range(h):
                l=np.where(L[y])[0];r=np.where(R[y])[0]
                if len(l)>.12*w and len(r)>.12*w and -.01*w<r.min()-l.max()<w*.14:
                    runs.append((y,.5*(l.max()+r.min())))
            if len(runs)>h*.16:
                line=edge(*np.array(runs).T)
                if line is not None:
                    X=np.arange(w)[None,:]-np.polyval(line,np.arange(h))[:,None]
                    mix=np.clip(.5+(-X if left else X)/max(3,.052*h),0,1)[:,:,None]
                    fill=fill*(1-mix)+mix*((blur(strip*keep2[:,:,None])+.05*second)/(blur(keep2)[:,:,None]+.05))
    return np.uint8(fill)

def edge(x,y):
    valid=np.ones_like(x,bool)
    for _ in range(3):
        if valid.sum()<5:return None
        a,b=np.polyfit(x[valid],y[valid],1)
        err=np.abs(y-a*x-b)
        valid=err<max(2,2.7*np.median(err[valid]))
    return a,b

def board(img,p):
    H,W=img.shape[:2]
    cx,cy=p.mean(0)
    width=np.ptp(p[:,0])
    height=((p[2,1]+p[3,1])-(p[0,1]+p[1,1]))*.5
    if width<height*1.32 or height<8:return
    x0=max(0,int(cx-width*1.62));x1=min(W,int(cx+width*1.62))
    y0=max(0,int(cy-height*2.5));y1=min(H,int(cy+height*2.5))
    strip=img[y0:y1,x0:x1]
    inside=np.zeros(strip.shape[:2],'u1')
    cv.fillConvexPoly(inside,np.int32(p-[x0,y0]),1)
    hsv=cv.cvtColor(strip,cv.COLOR_RGB2HSV)
    hue,sat,val=cv.split(hsv)
    good=(sat>98)&(val>81)
    coords=(inside>0)&good
    if coords.sum()>.25*inside.sum():
        hist=np.bincount(hue[coords],minlength=180)
        ref=sum(np.roll(hist,i) for i in range(-4,5)).argmax()
        dh=np.abs(hue.astype(int)-ref)
        hits=good&(np.minimum(dh,180-dh)<10)
        hits&=val>np.median(val[hits&(inside>0)])*.68
    else:
        tone=np.median(strip[inside>0],axis=0)
        hits=np.linalg.norm(strip-tone,axis=2)<47
    if np.sum(hits&coords)<inside.sum()*.19 and coords.sum()>.25*inside.sum():return
    k=max(3,round(height*.37)|1)
    solid=cv.morphologyEx(hits.astype('u1'),cv.MORPH_CLOSE,np.ones((max(2,k//4),k),'u1'))
    # Select the run crossing the lettering, discount vertical beams and window frames.
    xs=np.arange(x0,x1)
    guess=cy+(xs-cx)*(p[1,1]-p[0,1])/width-y0
    rows=[]
    for j,mid in enumerate(guess):
        changes=np.flatnonzero(np.diff(np.r_[0,solid[:,j],0])).reshape(-1,2)
        for a,b in changes:
            if a<=mid+.12*height and b>=mid-.12*height and height*.66<b-a<height*3.97:
                rows.append((j+x0,a+y0,b+y0))
                break
    if len(rows)<.52*width:return
    blocks=np.split(np.array(rows),np.flatnonzero(np.diff(np.array(rows)[:,0])>height*.61)+1)
    runs=max(blocks,key=lambda a:np.sum(abs(a[:,0]-cx)<width*.5))
    x,top,bot=runs.T
    if np.ptp(x)<.82*width or np.ptp(x)>width*3.1 or not x.min()<cx<x.max():return
    if np.ptp(x)>W*.89 and width<W*.63:return
    above,below=edge(x,top),edge(x,bot)
    if above is None or below is None:return
    xx=np.array([x.min(),x.max()])
    # Ignore columns with frame posts extending beyond the sign face.
    slope=(p[1,1]-p[0,1])/width
    for is_top,line in enumerate((bot,top)):
        offset=line-slope*(x-cx)
        mid=np.median(offset)
        good=np.abs(offset-mid)<height*.25
        if good.sum()<.38*len(x):continue
        fit=edge(x[good],line[good])
        if fit is not None:
            if is_top:above=fit
            else:below=fit
    # Only the runs nearest the text centre can extend the left/right margins.
    ok=(np.abs(top-np.polyval(above,x))<.26*height)&(np.abs(bot-np.polyval(below,x))<.26*height)
    if ok.sum()>.42*len(x):
        accepted=x[ok]
        for sign,idx in ((-1,0),(1,1)):
            inward=accepted[(accepted-cx)*sign>width*.30]
            if len(inward)>3:
                limit=inward[-1 if sign>0 else 0]
                for a,b in zip(inward[:-1],inward[1:]):
                    if b-a>.22*height:
                        limit=a if sign>0 else b
                        if sign>0:break
                if (limit-cx)*sign>.41*width:xx[idx]=limit
    # A vertical frame seam can separate two surfaces of the same hue.
    # Look for sustained loss of matching paint OUTSIDE the detected text.
    ys=np.linspace(np.polyval(above,xs),np.polyval(below,xs),36)[5:-5]
    strength=hits[np.clip(np.int32(ys-y0),0,len(hits)-1),np.arange(len(xs))].mean(0)
    for side,index in ((-1,0),(1,1)):
        seq=np.where(((xs-cx)*side>.495*width)&((xs-xx[index])*side<0))[0][::side]
        if len(seq)<6:continue
        gaps=np.flatnonzero(np.convolve((strength[seq]<.31)*1.,np.ones(5),'valid')>=4)
        if len(gaps) and gaps[0]>3:xx[index]=xs[seq[gaps[0]]]
    u=np.polyval(above,xx)
    v=np.polyval(below,xx)
    if np.min(v-u)<height*.85 or np.min(v-u)<np.max(v-u)*.60:return
    if abs(above[0]-below[0])>.18 or abs(above[0])>.62:return
    poly=np.float32([[xx[0],u[0]],[xx[1],u[1]],[xx[1],v[1]],[xx[0],v[0]]])
    if np.min(poly[:,1])<1 or np.max(poly[:,1])>=H-1:return
    return poly

def fit(img,placements):
    result=[]
    for j,(p,k) in enumerate(placements):
        new=board(img,p) if k=='글자' else None
        if new is not None:
            others=[q for q,_ in result+placements[j+1:]]
            if all(cv.intersectConvexConvex(q,new)[0]<.02*cv.contourArea(q) for q in others):
                p,k=new,'간판 면'
        result.append((p,k))
    return result

def curvature(img,poly):
    # Recover curvature only when BOTH edges bend together after perspective
    # rectification. A slanted straight line, a post or a window does not count.
    to=cv.getPerspectiveTransform(poly,np.float32([[0,32],[255,32],[255,128],[0,128]]))
    roi=cv.warpPerspective(img,to,(256,160),borderMode=cv.BORDER_REPLICATE)
    smooth=cv.GaussianBlur(roi,(7,7),1.6)
    grad=np.linalg.norm(cv.Sobel(smooth,cv.CV_32F,0,1),axis=2)
    x=np.arange(10,246);u=(x-127.5)/127.5
    offsets=[]
    for y in (32,128):
        strip=grad[y-21:y+22,x]
        dy=strip.argmax(0)-21
        valid=strip.max(0)>50
        for _ in range(3):
            if valid.sum()<.56*len(x):return 0.
            terms=np.polyfit(u[valid],dy[valid],2)
            valid &= np.abs(np.polyval(terms,u)-dy)<4
        if valid.sum()<.55*len(x) or abs(terms[1])>6:return 0.
        offsets.append(-terms[0])
    a,b=offsets
    if a*b<=0 or abs(a-b)>4 or abs(a+b)<7:return 0.
    return float(np.clip((a+b)/96,-.18,.18))

def style(img,poly,spec,profile,kind):
    to=cv.getPerspectiveTransform(poly,np.float32([[0,0],[255,0],[255,95],[0,95]]))
    face=cv.warpPerspective(img,to,(256,96))
    rgb=np.median(face[13:-13,15:-15],axis=(0,1))
    mono=cv.cvtColor(face,cv.COLOR_RGB2GRAY).astype('f')
    dx=np.median(mono[:,197:])-np.median(mono[:,:59])
    dy=np.median(mono[-20:])-np.median(mono[:20])
    # Prefer overhead illumination when there is little shading evidence.
    vec=np.float32([np.clip(dx,-35,35)-7,min(-12,dy-24)])
    vec/=np.linalg.norm(vec)
    profile.update(sign_light=vec.tolist(),tracking=10 if len(spec['text'])<=4 else 4)
    info=spec['info'].lower()
    if kind in ('간판 면','면'):profile['bow']=curvature(img,poly)
    if re.search(r'아치|휘어진|휘어지|arched|곡선형',info):
        profile['bow']=-.17
    if re.search('원통형|둥글게 감|cylindrical',info):
        profile.update(kind='원통',angle=.75,pitch=.062)
    r,g,b=rgb
    if not re.search(r'고딕|바탕|손글씨|명조|체로|주아|나눔|노토|font|serif|jua|bold|gothic',info) and spec['style']=='sans':
        family='검은고딕' if r>g*1.43 and r>b*1.35 else '주아' if r>150 and g>120 and b<105 else '도현체'
        if family=='검은고딕' and np.ptp(poly[:,0])<.27*img.shape[1]:family='도현체'
        spec['info']+=' '+family
    profile['flat_print']=bool(re.search('인쇄|printed|painted|칠판|현수막|천에|그림자 없이',info))

def lettering(clean,alpha,color,profile,x,y,w,h):
    margin=max(5,round(.24*h))
    roi=np.s_[max(0,y-margin):y+h+margin,max(0,x-margin):x+w+margin]
    bg=clean[roi].astype('f')
    gray=cv.cvtColor(bg,cv.COLOR_RGB2GRAY)
    a=alpha[roi].astype('f')/255
    dx,dy=profile['sign_light']
    size=min(h,w)
    soft=np.clip(.008*size,.36,1.1) if profile.get('photo_sign') else np.clip(.009*size,.48,1.6)
    a=cv.GaussianBlur(a,(0,0),soft)
    def offset(dist):
        return cv.warpAffine(a,np.float32([[1,0,-dx*dist],[0,1,-dy*dist]]),a.shape[::-1])
    lum=cv.GaussianBlur(gray,(0,0),max(1,size*.065))
    med=np.median(lum[a>.3])
    gain=np.clip((lum+75)/(med+75),.72,1.15)
    tone=np.float32(color)
    if tuple(color)==(255,250,236):tone=np.float32([253,241,209])
    if tuple(color)==(16,24,30):tone=np.float32([60,24,17]) if np.median(bg[:,:,0])>158 else np.float32([18,32,45])
    paint=tone*gain[:,:,None]+.049*(bg-tone)+.25*(gray-lum)[:,:,None]
    if profile.get('painted') and profile['flat_print']:
        if med<141 and tone.max()>170:
            bloom=cv.GaussianBlur(a,(0,0),max(1,size*.065))
            bg+=.24*bloom[:,:,None]*(tone-bg)
            paint=paint*.73+.27*tone
        paint=paint*.94+.06*bg
    if not profile['flat_print']:
        depth=max(.7,size*(.026 if profile.get('photo_sign') else .041))
        if profile.get('photo_sign') and med<99 and tone.max()>160:
            # Light spilling from backlit letters.
            glow=cv.GaussianBlur(a,(0,0),max(1,size*.081))
            bg+=.32*glow[:,:,None]*(tone-bg)
        blur=cv.GaussianBlur(offset(depth*1.82),(0,0),depth*.74)
        bg*=1-.50*blur[:,:,None]
        side=np.maximum(offset(depth),offset(depth*.5))[:,:,None]
        bg+=side*(paint*.43-bg)
        rim=cv.GaussianBlur(a,(0,0),max(.6,depth*.38))
        facing=dx*cv.Sobel(rim,cv.CV_32F,1,0)+dy*cv.Sobel(rim,cv.CV_32F,0,1)
        paint-=np.clip(facing*22,-53,49)[:,:,None]
    out=clean.copy()
    out[roi]=np.uint8(np.clip(bg+(paint-bg)*a[:,:,None]+.5,0,255))
    return out
