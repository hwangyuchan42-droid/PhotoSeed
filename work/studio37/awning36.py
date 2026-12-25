"""Recover sign surfaces from generated backgrounds with incomplete lettering."""
import cv2 as cv,numpy as np
import ink32,finish32
def fit(img,boxes,n,erase_regions=None):
    h,w=img.shape[:2]
    import letterfit37
    ranked=[];fallback=[]
    for b,s in boxes:
        p=ink32.order(b)
        a,c=np.linalg.norm(p[1]-p[0]),np.linalg.norm(p[3]-p[0])
        if min(a,c)<min(h,w)*.022 or a/c<1.15 or a/c>9 or p[:,1].mean()>.73*h:continue
        q=finish32.board(img,p)
        if q is not None and cv.contourArea(q)<cv.contourArea(p)*.75:q=None
        if q is None:
            # A parallelogram inferred from the ink, not an invented panel.
            q=p.mean(0)+(p-p.mean(0))*1.12
            fallback.append(q)
        if not cv.isContourConvex(q) or q.min()<2 or np.any(q>=[w-2,h-2]):continue
        area=cv.contourArea(q)
        ratio=np.linalg.norm(q[1]-q[0])/np.linalg.norm(q[0]-q[3])
        score=np.sqrt(area)*s*np.exp(-.39*abs(np.log(ratio/2.55)))*(.68 if p.mean(0)[1]<h*.38 and area<w*h*.012 else 1.)
        ranked.append((score,q))
    selected=[]
    for score,p in sorted(ranked,key=lambda t:-t[0]):
        if not any(cv.intersectConvexConvex(p,q)[0]>0 for q in selected):
            selected.append(p)
        if len(selected)==n:break
    if erase_regions is not None:
        erase_regions.extend((p,'점포 간판') for p in selected)
    if fallback:
        lines=letterfit37.border_lines(img)
        for j,p in enumerate(selected):
            if any(p is r for r in fallback):
                selected[j]=letterfit37.extend_face(p,lines,img.shape,selected[:j]+selected[j+1:])
    return [(p,'점포 간판') for p in sorted(selected,key=lambda t:t[:,0].mean())]

def erase(img,boxes,loc):
    h,w=img.shape[:2]
    result=img.copy()
    # Group unused OCR fragments on one lit panel by their connected
    # highlights. Retain the original panel boundary and illumination.
    k=max(3,round(min(h,w)*.013)|1)
    light=cv.morphologyEx(np.uint8(img.max(2)>104),cv.MORPH_CLOSE,np.ones((k,k),'u1'))
    count,ids,stats,_=cv.connectedComponentsWithStats(light)
    regions={}
    for i,(x,y,l,t,area) in enumerate(stats[1:],1):
        if not .002*h*w<area<.087*w*h or area<l*t*.41:continue
        if any(cv.pointPolygonTest(q,(float(x+l/2),float(y+t/2)),False)>=0 for q,_ in loc):continue
        if any(cv.intersectConvexConvex(np.float32([[x,y],[x+l,y],[x+l,y+t],[x,y+t]]),p)[0]>.08*cv.contourArea(p) for p,_ in loc):continue
        regions[i]=(x,y,l,t)
    done=set()
    # Suppress the model's pseudo-letters, preserving larger light patches.
    for p,s in sorted(boxes,key=lambda z:cv.contourArea(z[0])):
        p=ink32.order(p)
        if any(cv.intersectConvexConvex(p,q)[0]>.58*cv.contourArea(p) for q,_ in loc):continue
        ix,iy=p.mean(0).astype(int)
        tag=ids[iy,ix] if 0<=iy<h and 0<=ix<w else 0
        if tag in regions:
            if tag in done:continue
            done.add(tag)
            x,y,l,t=regions[tag]
            roi=result[y:y+t,x:x+l]
            active=np.uint8(ids[y:y+t,x:x+l]==tag)
            pix=roi[active>0].astype('f')
            color=np.percentile(pix,68,axis=0)
            # Fill thin gaps in a single lightbox without crossing into a neighbouring shop.
            active=cv.morphologyEx(np.pad(active,k),cv.MORPH_CLOSE,np.ones((k,k),'u1'))[k:-k,k:-k]
            d=cv.distanceTransform(cv.copyMakeBorder(active,1,1,1,1,cv.BORDER_CONSTANT,value=0),cv.DIST_L2,5)[1:-1,1:-1]
            alpha=np.clip(d/(k*.17),0,1)[:,:,None]
            v,u=np.indices((t,l),dtype='f')
            soft=(.79+.30*np.sin(np.pi*u/l)*np.sin(np.pi*v/t))[:,:,None]
            # Preserve variations across the frame, suppress letter-scale detail.
            tiny=cv.resize(roi,(3,max(3,round(2*t/l))),interpolation=cv.INTER_AREA)
            grad=cv.resize(tiny,(l,t),interpolation=cv.INTER_CUBIC)
            fill=.50*soft*color+.5*grad
            if t>1.05*l:
                # Unused hanging light box: retain its rim and housing,
                # subdue the face instead of leaving a large blown highlight.
                strength=np.clip(d/(.095*l),0,1)[:,:,None]
                fill=fill*(.74-.62*strength)+.023*roi+np.float32([6,10,14])
            fill+=np.random.default_rng(25).normal(0,1,(t,l,1)).astype('f')
            roi[:]=np.clip(roi*(1-alpha)+fill*alpha,0,255)
            continue
        a,b=np.linalg.norm(p[1]-p[0]),np.linalg.norm(p[3]-p[0])
        if min(a,b)<3:continue
        short=min(a,b)
        P=int(short*.68+2)
        x,y,l,k=cv.boundingRect(p)
        x,y=max(0,x-P),max(0,y-P)
        roi=result[y:y+k+2*P,x:x+l+2*P]
        H,W=roi.shape[:2]
        mask=np.zeros((H,W),'u1')
        shape=p-[x,y]
        shape=shape.mean(0)+(shape-shape.mean(0))*(1+.25*short/np.maximum(1,np.ptp(shape,0)))
        cv.fillConvexPoly(mask,np.int32(shape),255)
        m=cv.GaussianBlur(mask,(0,0),max(1,short*.042)).astype('f')[:,:,None]/255
        tiny=cv.resize(roi,(max(2,round(W/short*1.6)),max(2,round(H/short*1.6))),interpolation=cv.INTER_AREA)
        smooth=cv.resize(tiny,(W,H),interpolation=cv.INTER_CUBIC)
        # Rebuild a panel hue instead of bleeding high-contrast letters
        # into its surroundings. Keep structural edges outside the mask.
        ring=cv.dilate(mask,np.ones((int(.35*short)+1,)*2,'u1'))>mask
        if np.any(ring):
            col=roi[ring].astype('f')
            center=np.median(col,axis=0)
            if center.mean()<70:
                smooth=.06*smooth+.94*center
            elif center.mean()>149:
                smooth=.12*smooth+.88*center
            else:smooth=.37*smooth+.63*center
        roi[:]=np.clip(roi*(1-m)+smooth*m,0,255)
    return result

def resurface(src,dst,placements):
    for p,k in placements:
        # Rectify and estimate base pigment, avoiding highlights and strokes.
        x,y,w,h=cv.boundingRect(p)
        roi=dst[y:y+h,x:x+w]
        q=p-np.float32([x,y])
        T=cv.getPerspectiveTransform(q,np.float32([[0,0],[159,0],[159,79],[0,79]]))
        tile=cv.warpPerspective(src[y:y+h,x:x+w],T,(160,80))
        cells=tile.reshape(-1,3).astype('f')
        bins=(cells.astype(int)//32)@np.array([64,8,1])
        best=np.bincount(bins).argmax()
        pigment=np.median(cells[bins==best],axis=0)
        # High chroma illuminated fascia can be darker at the edges.
        sat=cv.cvtColor(tile,cv.COLOR_RGB2HSV)[:,:,1]>125
        if sat.mean()>.37:
            pigment=np.median(tile[sat],axis=0)
        lum=cv.cvtColor(tile,cv.COLOR_RGB2GRAY).astype('f')
        amb=cv.GaussianBlur(lum,(0,0),19)
        gain=np.clip((amb+90)/(np.median(amb)+90),.78,1.18)
        face=pigment*gain[:,:,None]+np.random.default_rng(0).normal(0,1.2,(80,160,1))
        B=np.linalg.inv(T)
        patch=cv.warpPerspective(face,B,(w,h),borderMode=cv.BORDER_REPLICATE)
        a=np.zeros((h,w),'u1')
        cv.fillConvexPoly(a,np.int32(q),255,cv.LINE_AA)
        m=cv.GaussianBlur(a,(0,0),max(1,h*.012)).astype('f')[:,:,None]/255
        roi[:]=np.clip(roi*(1-m)+patch*m,0,255)
    return dst

def compose(img,spec,stop,update):
    import qwen
    scale=min(3.5,1536/img.shape[1])
    img=cv.resize(img,None,fx=scale,fy=scale,interpolation=cv.INTER_CUBIC)
    boxes=ink32.detections(img)
    n=len(ink32.groups(spec))
    erasing=[]
    loc=fit(img,boxes,n,erasing)
    if len(loc)<n:
        return img,'간판을 모두 찾지 못했습니다. 글자 교정에서 위치를 지정하세요.',img,[]
    qwen.guard(stop)
    update(88,'간판 표면의 색과 조명 복원')
    bg=resurface(img,erase(img,boxes,erasing),erasing)
    pic,records,plain=ink32.fit_layers(bg,spec,loc)
    return pic,f'생성한 거리의 간판 {n}곳 · 위치와 문구 확인',plain,records
