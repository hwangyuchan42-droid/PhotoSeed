"""Perspective-aware local type, with a fail-closed glyph path and reversible clean background."""
import re,math
import cv2 as cv
import numpy as np
from functools import lru_cache
from PIL import ImageColor
import caption23 as layout,flow34
import surface25 as surf
from type24 import normalized,choose,glyph,catalog,FOLDER
def parse(request):
    # A mismatched quote must not silently turn requested lettering into a scene prompt.
    residue=layout.QUOTES.sub('',request)
    if any(mark in residue for mark in '“”「」"‘’') or re.search(r"(?<!\w)'|'(?!\w)",residue):raise ValueError('문구의 따옴표를 양쪽 모두 확인하세요.')
    scene,req=layout.parse(request)
    if req:
        req['surface']=surf.target(req)
        req['text']=normalized(req['text'])
        req['groups']=[normalized(next(x for x in m.groups() if x is not None).strip().replace('\\n','\n')) for m in layout.QUOTES.finditer(request)]
        # Validate coverage before invoking a costly generator.
        from type24 import covers
        for ch in set(req['text'])-set(' \n'):
            if not any(covers(r,ch) for r in catalog()):raise ValueError(f'“{ch}” 글자가 없습니다. 문구를 다시 확인하세요.')
    elif any(m in request for m in '“”「」"'):raise ValueError('문구의 따옴표를 양쪽 모두 확인하세요.')
    return scene,req
def reserve(scene,req):
    if not req:return scene
    if req.get('surface'):return scene[:390]+', front view, centered, close up, smooth blank unprinted surface, no lettering'
    if req['sign']:return scene[:390]+', blank signboard, unlettered plain surface, no watermark'
    return scene[:390]+', clear space at the '+(req['pos'] or 'top')+', no text or watermark'
@lru_cache(1)
def detector():
    import models
    cfg=models.ort.SessionOptions();cfg.intra_op_num_threads=3;cfg.inter_op_num_threads=1
    cfg.enable_cpu_mem_arena=False
    cfg.add_session_config_entry('session.intra_op.allow_spinning','0')
    return models.ort.InferenceSession(str(FOLDER/'Detect.onnx'),cfg,providers=['CPUExecutionProvider'])
def find(roi,force=False):
    h,w=roi.shape[:2];s=min(832/max(h,w),max(1,128/min(h,w)))
    dw=max(32,round(w*s/32)*32);dh=max(32,round(h*s/32)*32)
    gray=cv.cvtColor(roi,cv.COLOR_RGB2GRAY)
    empty=np.zeros((h,w),'u1')
    if gray.std()<4:return empty,[]
    det=detector()
    x=cv.resize(roi[:,:,::-1],(dw,dh)).astype('f')/127.5-1
    prob=det.run(None,{det.get_inputs()[0].name:x.transpose(2,0,1)[None]})[0][0,0]
    p=cv.resize(prob,(w,h))
    hot=(p>.28).astype('u1')
    # A known sign can contain imaginary letters missed by a conventional detector.
    # Only suppress high-contrast, stroke-like marks inside the target plane.
    k=max(5,min(85,int(h*.32)|1));kernel=cv.getStructuringElement(cv.MORPH_ELLIPSE,(k,k))
    dark=cv.morphologyEx(gray,cv.MORPH_BLACKHAT,kernel)
    light=cv.morphologyEx(gray,cv.MORPH_TOPHAT,kernel)
    marks=np.maximum(dark,light)
    raw=(marks>max(28,np.percentile(marks,65))).astype('u1')
    n,lab,stat,_=cv.connectedComponentsWithStats(hot)
    region=np.zeros_like(hot)
    for i,(x,y,a,b,area) in enumerate(stat[1:],1):
        if area<12 or p[lab==i].mean()<.46:continue
        r=min(h//3,round(.75*min(a,b))+3)
        region[max(0,y-r):y+b+r,max(0,x-r):x+a+r]=1
    # Clip to strokes of plausible text or to a simple sign's flat backing.
    if force and .003<raw.mean()<.33 and np.percentile(marks,50)<10:region[:]=1
    raw&=region
    n,lab,stat,_=cv.connectedComponentsWithStats(raw)
    ok=np.zeros(n,'u1')
    for i,(x,y,a,b,area) in enumerate(stat[1:],1):
        if 2<=area<.35*h*w and a<.93*w and b<.99*h:ok[i]=1
    mask=ok[lab]
    if mask.sum()<12 or mask.mean()>.48:return empty,[]
    # Approximate character boxes using vertical gaps after joining small fragments.
    ref=[]
    spans=np.where(np.diff(np.r_[0,(mask.sum(0)>0).astype(int),0]))[0].reshape(-1,2)
    for x0,x1 in spans:
        a=mask[:,x0:x1];_,y,u,v=cv.boundingRect(a)
        if v>=.16*h and u>=max(2,.12*v) and u<2*v:ref.append(a[y:y+v]*255)
    radius=max(1,min(5,round(h/42)))
    mask=cv.dilate(mask,cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*radius+1,)*2))*255
    return mask,ref
def plate(text,ids,width,height,tracking=0,line_gap=0):
    cursor=iter(ids);lines=[]
    for line in text.split('\n'):
        x=0;run=[]
        for ch in line:
            if ch==' ':x+=32;continue
            idx=next(cursor);a,left,top,adv=glyph(idx,ch)
            start=max(x+left,run[-1][1]+run[-1][0].shape[1]+3 if run else 0)
            run.append((a,start,top,ch))
            x=max(x+adv+2,start+a.shape[1]+3)+tracking
        lines.append((x,run))
    total=max(x for x,_ in lines)
    entries=[]
    for i,(w,run) in enumerate(lines):
        entries.extend((a,int(x+(total-w)/2),y+(118+line_gap)*i,ch) for a,x,y,ch in run)
    left=min(x for a,x,y,ch in entries);top=min(y for a,x,y,ch in entries)
    right=max(x+a.shape[1] for a,x,y,ch in entries);bottom=max(y+a.shape[0] for a,x,y,ch in entries)
    scale=min((width*.93)/(right-left),(height*.87)/(bottom-top))
    out=np.zeros((height,width),'u1')
    boxes=[]
    for a,x,y,ch in entries:
        x0=round((width-(right-left)*scale)/2+(x-left)*scale)
        y0=round((height-(bottom-top)*scale)/2+(y-top)*scale)
        w=max(1,round(a.shape[1]*scale));h=max(1,round(a.shape[0]*scale))
        if x0<1 or y0<1 or x0+w>=width or y0+h>=height:raise flow34.TooSmall('글자 여백이 부족합니다. 영역을 넓혀 주세요.')
        im=cv.resize(a,(w,h),interpolation=cv.INTER_AREA if scale<1 else cv.INTER_CUBIC)
        out[y0:y0+h,x0:x0+w]=np.maximum(out[y0:y0+h,x0:x0+w],im)
        boxes.append((x0,y0,w,h,ch))
    return out,boxes
def render(src,spec,quad,erase=True,ink=None,protect=None,sign=False,profile=None,metrics=None):
    pt=np.ascontiguousarray(quad,'f')
    if not cv.isContourConvex(pt) or cv.contourArea(pt,oriented=True)<48:raise ValueError('문구 영역의 네 모서리를 다시 잡으세요.')
    W,H=src.shape[1],src.shape[0]
    if pt.min()<0 or pt[:,0].max()>W-1 or pt[:,1].max()>H-1:raise ValueError('문구 영역이 화면 밖으로 잘립니다.')
    lens=np.linalg.norm(np.roll(pt,-1,axis=0)-pt,axis=1)
    w,h=[max(12,min(2400,round(max(lens[i::2])))) for i in (0,1)]
    rect=np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])
    roi=cv.warpPerspective(src,cv.getPerspectiveTransform(pt,rect),(w,h))
    mask,refs=find(roi,sign) if erase else (np.zeros((h,w),'u1'),[])
    text=normalized(spec['text'])
    ids=flow34.select(text,spec,roi,refs)
    cleaned=src.copy()
    if mask.any():
        dirty=cv.warpPerspective(mask,cv.getPerspectiveTransform(rect,pt),(W,H))
        if profile and profile.get('mask') is not None:dirty[profile['mask']==0]=0
        if protect is not None:dirty[protect>0]=0
        cleaned=cv.inpaint(src,dirty,min(7,max(2,round(h*.04))),cv.INPAINT_TELEA)
    scale=min(3,max(1,int(1900/max(w,h))))
    sw,sh=w*scale,h*scale
    arc=profile and profile['kind']=='원호'
    tracking=(profile or {}).get('tracking',0) if not flow34.dense(text) or (profile or {}).get('manual_tracking') else 0
    lines=flow34.wrap(text,ids,w,w*.235 if arc else h,tracking,bool(profile and profile.get('kind')!='평면'))
    if metrics is not None:metrics.update(lines=lines,count=len(ids))
    raw,boxes=plate('\n'.join(lines),ids,sw,round(sw*.235) if arc else sh,tracking,(profile or {}).get('line_gap',0))
    if profile and profile.get('reinforce') and boxes:
        # Give fine strokes a little extra weight at camera resolution.
        r=min(3,int(min(min(b[2],b[3]) for b in boxes)*.012))
        if r:
            thick=cv.dilate(raw,cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*r+1,2*r+1)))
            raw=cv.addWeighted(raw,.26,thick,.74,0)
    if arc:sh=sw
    raw,boxes=surf.warp(raw,boxes,w,h,profile)
    transform=cv.getPerspectiveTransform(np.float32([[0,0],[sw-1,0],[sw-1,sh-1],[0,sh-1]]),pt)
    a=cv.warpPerspective(cv.GaussianBlur(raw,(0,0),.38*scale),transform,(W,H))
    if protect is not None and np.any((protect>0)&(a>0)):raise ValueError('보호 영역이 글자를 가립니다. 위치를 옮겨 주세요.')
    if len(boxes)!=len(''.join(text.split())):raise ValueError('글자 수가 맞지 않습니다.')
    for x,y,gw,gh,ch in boxes:
        corners=cv.perspectiveTransform(np.float32([[[x,y],[x+gw-1,y],[x+gw-1,y+gh-1],[x,y+gh-1]]]),transform)[0]
        x1,y1,bw,bh=cv.boundingRect(corners)
        if min(x1,y1)<0 or x1+bw>W or y1+bh>H:raise ValueError('화면 밖으로 잘린 글자가 있습니다.')
        minimum=15 if ord(ch)>=0x3000 else 9
        if ch.isalnum() and ord(ch)>=0x3000 and min(np.linalg.norm(corners[1]-corners[0]),np.linalg.norm(corners[2]-corners[3]))<11:raise flow34.TooSmall('글자 폭이 좁습니다. 영역을 넓혀 주세요.')
        if ch.isalnum() and bh<minimum:raise flow34.TooSmall('문구 영역이 좁습니다. 짧게 쓰거나 영역을 넓혀 주세요.')
        if ch.isalnum() and min(np.linalg.norm(corners[3]-corners[0]),np.linalg.norm(corners[2]-corners[1]))<minimum-1:raise flow34.TooSmall('원근이 너무 커서 글자가 좁아집니다. 영역을 넓혀 주세요.')
        if a[y1:y1+bh,x1:x1+bw].max()<105:raise flow34.TooSmall('표시되지 않는 글자가 있습니다. 영역을 넓혀 주세요.')
    color=ImageColor.getrgb(ink) if ink else ((255,250,236) if cleaned[a>100].mean()<137 else (16,24,30))
    if not ink:
        for q,col in [('흰 글',(255,255,255)),('흰색 글',(255,255,255)),('검은 글',(5,5,5)),('빨간 글',(220,28,24)),('white text',(255,255,255)),('black text',(0,0,0))]:
            if q in spec['info']:color=col;break
    outline=(8,10,12) if np.mean(color)>126 else (255,253,246)
    if spec.get('style')=='neon':color=(255,255,255);outline=(0,144,187)
    out=surf.blend(cleaned,a,color,outline,profile,spec.get('style')=='neon')
    if protect is not None:out[protect>0]=src[protect>0]
    # Verify each projected glyph independently, including punctuation. A fully
    # invisible letter must not pass because a neighbouring glyph is visible.
    for x,y,gw,gh,ch in boxes:
        pts=np.float32([[[x,y],[x+gw-1,y],[x+gw-1,y+gh-1],[x,y+gh-1]]])
        corners=cv.perspectiveTransform(pts,transform)[0]
        X,Y,r,d=cv.boundingRect(corners)
        glyph_area=np.zeros((d,r),'u1')
        cv.fillConvexPoly(glyph_area,np.int32(np.rint(corners-[X,Y])),1)
        m=(glyph_area>0)&(a[Y:Y+d,X:X+r]>95)
        if not m.any():raise flow34.TooSmall('표시되지 않는 글자가 있습니다. 영역을 넓혀 주세요.')
        visible=np.abs(out[Y:Y+d,X:X+r][m].astype('f')-cleaned[Y:Y+d,X:X+r][m]).max(1)
        if np.mean(visible>=17)<.30:raise ValueError('배경과 글자 색이 비슷합니다. 다른 색을 고르세요.')
    families=list(dict.fromkeys(catalog()[i]['name'] for i in ids))
    if metrics is not None:metrics.update(font=', '.join(families),ink_bounds=list(cv.boundingRect(a)))
    note=('간판 원근' if sign else '문구')+' · '+', '.join(families)+' · '+str(len(text.replace('\n','')))+'자(공백 포함)'+(' · 기존 획 제거' if mask.any() else '')
    note+=f' · {len(lines)}줄'
    if profile:note=profile['kind']+' · 명암 반영 · '+note
    return out,note,cleaned
def compose(src,spec):
    if max(map(len,spec['text'].splitlines()))>25 and not spec['sign'] and max(src.shape[:2])<=1024:
        f=max(1,1408/src.shape[1])
        src=cv.resize(src,None,fx=f,fy=f,interpolation=cv.INTER_CUBIC)
    if min(src.shape[:2])<512:
        scale=512/min(src.shape[:2])
        src=cv.resize(src,None,fx=scale,fy=scale,interpolation=cv.INTER_CUBIC)
    if spec.get('surface'):
        pt,profile=surf.analyze(src,spec)
        for factor in (1,2):
            try:
                return render(src,spec,pt,profile=profile)
            except ValueError as e:
                if factor==2 or max(src.shape[:2])>1100 or '좁' not in str(e):raise
                src=cv.resize(src,None,fx=2,fy=2,interpolation=cv.INTER_CUBIC)
                pt=pt*2
                profile['mask']=cv.resize(profile['mask'],src.shape[:2][::-1],interpolation=cv.INTER_NEAREST)
    pt,sign=layout.surface(cv.cvtColor(src,cv.COLOR_RGB2GRAY),spec)
    try:return render(src,spec,pt,sign=sign)
    except ValueError as e:
        if '좁' not in str(e) and '여백' not in str(e) and '표시되지' not in str(e):raise
        if max(src.shape[:2])>1350:raise
        return render(cv.resize(src,None,fx=2,fy=2,interpolation=cv.INTER_CUBIC),spec,pt*2,sign=sign)
