"""Select lettering on existing shop fronts, preserving unrelated signs."""
import cv2 as cv
import numpy as np
import re

def select(img,boxes,words):
    from ink32 import order
    h,w=img.shape[:2]
    choices=[]
    for q,prob in boxes:
        p=order(q)
        if not cv.isContourConvex(p) or np.any(p<3) or np.any(p>[w-4,h-4]):continue
        a,b,c,d=np.linalg.norm(p-np.roll(p,1,axis=0),axis=1)
        if min(a,b,c,d)<max(13,min(h,w)*.024) or max(a,b)>.72*max(w,h):continue
        ratio=(b+d)/(a+c)
        if not .18<ratio<11:continue
        # A neighboring line crossing the erase margin often belongs to
        # a closer sign obscuring this one. Don't paint over that edge.
        center=p.mean(0)
        expanded=center+(p-center)*(1+.4*min(a,b)/np.maximum(1,np.ptp(p,axis=0)))
        if any(cv.intersectConvexConvex(expanded,order(other))[0]>.085*min(cv.contourArea(p),cv.contourArea(other))
               for other,_ in boxes if other is not q):continue
        # Discount overlapping, multi-colour lettering with uneven margins.
        tile=cv.warpPerspective(img,cv.getPerspectiveTransform(p,np.float32([[7,7],[72,7],[72,72],[7,72]])),(80,80))
        border=np.concatenate([tile[:7].reshape(-1,3),tile[-7:].reshape(-1,3),tile[:,:7].reshape(-1,3),tile[:,-7:].reshape(-1,3)])
        consistency=np.mean(np.linalg.norm(border-np.median(border,axis=0),axis=1)<72)
        choices.append((p,ratio,prob*(.12+consistency**2)))
    choices.sort(key=lambda e:e[0][:,0].mean())
    # Assign in reading order. A wide name needs a different shape from
    # a two-syllable vertical label. Prefer separate storefronts.
    paths=[(0.,[])]
    for word in words:
        targets=[]
        for j,(p,r,prob) in enumerate(choices):
            length=max(1,len(word.strip()))
            vertical=r<.74 and length<=6 and word.isalnum()
            aspect=1/length if vertical else min(6,length)
            fit=np.exp(-.8*abs(np.log(r/aspect)))
            score=np.sqrt(cv.contourArea(p))*(prob+.22)*fit
            for prev,ids in paths:
                if ids and j<=ids[-1]:continue
                if any(cv.intersectConvexConvex(p,choices[i][0])[0]>0 for i in ids):continue
                gap=p[:,0].mean()-choices[ids[-1]][0][:,0].mean() if ids else w
                targets.append((prev+np.log(score)+np.log(.12+min(.88,6*gap/w)),ids+[j]))
        if not targets:break
        paths=sorted(targets,reverse=True)[:32]
    return [(choices[i][0],'사진 간판') for i in paths[0][1]]

def repaint(img,placements):
    # Rectify each line and infer the paint from surrounding pixels with
    # robust plane fitting. Keep neighboring lettering and frames out of the mask.
    out=img.copy()
    for p,_ in placements:
        a,b,c,d=np.linalg.norm(p-np.roll(p,1,axis=0),axis=1)
        W,H=round((b+d)/2),round((a+c)/2)
        pad=max(4,int(min(W,H)*.22))
        dst=np.float32([[0,0],[W,0],[W,H],[0,H]])+pad
        M=cv.getPerspectiveTransform(p,dst)
        buf=cv.warpPerspective(img,M,(W+pad*2,H+pad*2),borderMode=cv.BORDER_REFLECT).astype('f')
        y,x=np.indices(buf.shape[:2],dtype='f')
        dist=np.minimum(np.minimum(x,W+2*pad-1-x),np.minimum(y,H+2*pad-1-y))
        ring=(dist<1.26*pad)
        color=buf[ring]
        bins=(color.astype(int)//32)@np.array([64,8,1])
        main=np.median(color[bins==np.bincount(bins).argmax()],axis=0)
        A=np.stack((np.ones_like(x),x/W-.5,y/H-.5),-1)
        ref=main
        for i in range(3):
            match=(np.linalg.norm(buf-ref,axis=2)<(69 if i==0 else 39))
            if match.sum()<8:break
            coeff=np.linalg.lstsq(A[match],buf[match],rcond=None)[0]
            coeff[1:]=np.clip(coeff[1:],-70,70)
            ref=A@coeff
        # Reconstruct strokes and their outlines, feathering the original
        # paint back in. Keep the vertical sides and horizontal ends separate.
        sx=np.minimum(x,W+2*pad-1-x)
        sy=np.minimum(y,H+2*pad-1-y)
        along,cross=(sy,sx) if H>W else (sx,sy)
        blend=np.clip((along-.05*pad)/(.28*pad),0,1)*np.clip((cross-.31*pad)/(.59*pad),0,1)
        error=np.linalg.norm(buf-ref,axis=2)
        mask=np.float32(error>44)
        mask=cv.dilate(mask,np.ones((3,3),'u1'),iterations=max(1,round(.16*pad)))
        blend*=np.maximum(mask,.20)
        blend=cv.GaussianBlur(blend,(0,0),max(.47,pad*.052))
        rgb=np.clip(ref+np.random.default_rng(42).normal(0,2,(*x.shape,1)),0,255)
        x0,y0,w,h=cv.boundingRect(p)
        x0,y0=max(0,x0-pad*2),max(0,y0-pad*2)
        roi=out[y0:y0+h+4*pad,x0:x0+w+4*pad]
        inv=cv.getPerspectiveTransform(dst,p-np.float32([x0,y0]))
        alpha=cv.warpPerspective(blend,inv,roi.shape[1::-1])[:,:,None]
        fill=cv.warpPerspective(rgb,inv,roi.shape[1::-1])
        roi[:]=np.rint(roi*(1-alpha)+fill*alpha)
    return out

def lit_ink(img,p):
    face=cv.warpPerspective(img,cv.getPerspectiveTransform(p,np.float32([[0,0],[95,0],[95,95],[0,95]])),(96,96)).astype('f')
    rgb=face[10:-10,10:-10].reshape(-1,3)
    if np.median(rgb.mean(1))>94:return None
    lit=rgb[(np.ptp(rgb,axis=1)>110)&(rgb.max(1)>145)]
    if len(lit)<.115*len(rgb):return None
    hue=np.median(lit,axis=0)
    if np.ptp(hue)<105:return None
    return '#%02x%02x%02x'%tuple(np.clip(hue*.87+47,0,255).astype(int))

def decorate(img,p,local,profile,used):
    a,b,c,d=np.linalg.norm(p-np.roll(p,1,axis=0),axis=1)
    value=local['text']
    if (b+d)<.74*(a+c) and value.isalnum() and len(value)<=6:
        local['text']='\n'.join(value)
    profile['photo_sign']=True
    if local.get('style')!='sans' or re.search('고딕|바탕|손글씨|명조|체로|주아|나눔|노토|font|serif|jua|bold|gothic',local['original_info'],re.I):return
    choices=['dohyeon','jua','blackhansans','songmyung','nanumgothic']
    rgb=img[tuple(p.mean(0).astype(int)[::-1])]
    first='blackhansans' if rgb.mean()<90 else 'jua' if rgb[0]>rgb[2] else 'dohyeon'
    fam=next((s for s in [first]+choices if s not in used),first)
    local.update(family_override=fam,info=local['original_info']+' 굵게')
    used.add(fam)
