"""Scene text belongs to physical surfaces. Never rasterize it with diffusion."""
import re,math,threading
import cv2 as cv,numpy as np
import letters24 as t, qwen as q
import finish32 as finish,flow34
def groups(spec):
    return spec.get('groups') or [spec['text']]
def street(text):
    return bool(re.search('상가|시장|거리|가게|식당|골목|상점|매장|street|stores?|shops?|market',text,re.I))
def reserved(scene,spec,stop):
    import poster28
    n=len(groups(spec))
    clean=re.sub(r'[ ,]+(?:이|가)?\s*(?:적혀|쓰여|써져|라고).*','',scene).strip(' ,.')
    clean=re.split(r'간판에는|간판마다|표지판에는',clean)[0].strip(' ,.') or scene
    desc=poster28.translate_scene(clean,stop)
    desc=re.split(r'\b(?:reading|displaying|saying|spelling|featuring the word|written)\b|["“]',desc,flags=re.I)[0].strip(' ,.').replace("'",'')
    if spec['sign']:
        if street(scene):
            number=str(n) if n>8 else ['One','Two','Three','Four','Five','Six','Seven','Eight'][n-1]
            return f'{number} adjacent street-level storefronts, straight on, each has a wide blank solid color shop sign above its door, red blue and yellow fascia panels, {desc}, realistic, unlettered, no words, no writing'
        return f'{desc}, large plain empty signboard with clearly visible edges, no symbols, blank surface'
    return t.reserve(desc,spec)
def detections(img):
    """Full frame DB heatmap at two scales, not an OCR transcript."""
    h,w=img.shape[:2]
    if min(h,w)<24 or img.std()<3:return []
    net=t.detector();key=net.get_inputs()[0].name
    prob=np.zeros((h,w),'f')
    for side in (480,896):
        scale=side/max(w,h)
        dst=tuple(max(32,round(l*scale/32)*32) for l in (w,h))
        x=cv.resize(img[:,:,::-1],dst).astype('f')/127.5-1
        a=net.run(None,{key:np.ascontiguousarray(x.transpose(2,0,1)[None])})[0][0,0]
        prob=np.maximum(prob,cv.resize(a,(w,h)))
    hot=np.uint8(prob>.25)
    contours=cv.findContours(hot,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]
    found=[]
    for c in contours:
        box=cv.minAreaRect(c);(x,y),(a,b),angle=box
        if min(a,b)<max(2,.003*min(w,h)) or a*b<19 or a*b>.22*w*h:continue
        xx,yy,ww,hh=cv.boundingRect(c)
        roi=prob[yy:yy+hh,xx:xx+ww]
        pixels=roi[roi>.25]
        if not len(pixels) or pixels.mean()<.48:continue
        pad=.84*min(a,b)+2
        corners=cv.boxPoints(((x,y),(a+pad,b+pad),angle))
        found.append((corners,float(pixels.mean())))
    return found
def clean(img,boxes=None,signs=False,manual=False):
    h,w=img.shape[:2]
    auto=boxes is None
    boxes=detections(img) if auto else boxes
    mask=np.zeros((h,w),'u1')
    for quad,score in boxes:
        pts=order(quad)
        if auto and not signs:
            pad=max(2,.20*min(np.linalg.norm(pts-np.roll(pts,1,axis=0),axis=1)))
            center=pts.mean(0)
            pts=center+(pts-center)*(1+pad/np.maximum(1,np.ptp(pts,axis=0))*2)
        if signs:
            cx=pts.mean(0)
            pts=cx+1.075*(pts-cx)
            vec=(pts[2]+pts[3]-pts[0]-pts[1])*.5
            pts[:2]-=.07*vec;pts[2:]+=.12*vec
        cv.fillConvexPoly(mask,np.int32(np.rint(pts)),255)
    if not mask.any():return img.copy(),0
    if mask.mean()>75 and not manual:return img.copy(),-1
    out=cv.inpaint(img,mask,min(8,max(2,round(min(w,h)/95))),cv.INPAINT_TELEA)
    if signs:
        # Restore each strip from the surrounding background. Reject dark/light
        # glyph ends in the sampled strips using a horizontal median.
        for quad,_ in boxes:
            pts=order(quad)
            a,b,c,d=np.linalg.norm(pts-np.roll(pts,1,axis=0),axis=1)
            if (b+d)/(a+c)<1.45:continue
            W,H=round(max(b,d)),round(max(a,c))
            if H<8:continue
            pad=round(H*.22)
            src=np.float32([[pad,pad],[pad+W,pad],[pad+W,pad+H],[pad,pad+H]])
            T=cv.getPerspectiveTransform(pts,src)
            strip=cv.warpPerspective(img,T,(W+2*pad,H+2*pad),borderMode=cv.BORDER_REPLICATE)
            top=np.median(strip[:max(2,pad//2)],axis=0)
            bot=np.median(strip[-max(2,pad//2):],axis=0)
            # A sampling strip can cross into a door/window at the bottom.
            # Keep only colors supported by the dominant horizontal paint.
            mode=strip.reshape(-1,3)[::4].astype('i')//32
            code=mode@np.array([64,8,1])
            counts=np.bincount(code)
            if counts.max()>.145*len(code):
                tone=np.median(strip.reshape(-1,3)[::4][code==counts.argmax()],axis=0)
                for line in (top,bot):line[np.linalg.norm(line-tone,axis=1)>56]=tone
            t=np.linspace(0,1,len(strip))[:,None,None]
            fill=np.uint8(top*(1-t)+bot*t)
            fill=cv.medianBlur(fill,min(65,(int(H*.36)|1)))
            fill=finish.paint(strip,fill,pad)
            alpha=np.zeros(strip.shape[:2],'u1')
            off=max(1,pad//3)
            alpha[off:-max(off,round(.7*pad)),off:-off]=255
            alpha=cv.GaussianBlur(alpha,(0,0),max(1,pad*.18))
            B=np.linalg.inv(T)
            m=cv.warpPerspective(alpha,B,(w,h)).astype('f')[:,:,None]/255
            out=np.uint8(out*(1-m)+cv.warpPerspective(fill,B,(w,h))*m)
    return out,len(boxes)
def order(quad):
    pts=np.asarray(quad,'f').reshape(4,2)
    l,r=np.split(pts[pts[:,0].argsort()],2)
    return np.array([*l[l[:,1].argsort()],*r[r[:,1].argsort()[::-1]]])[[0,3,2,1]]
def proposals(img,boxes):
    h,w=img.shape[:2];gray=cv.cvtColor(img,cv.COLOR_RGB2GRAY)
    best=[]
    def add(poly,bonus,kind):
        pt=order(poly)
        if not cv.isContourConvex(pt):return
        a,b,c,d=np.linalg.norm(pt-np.roll(pt,1,axis=0),axis=1)
        cx,cy=pt.mean(0)
        if min(b,d)<.086*w or min(a,c)<.022*h or max(a,c)>.35*h:return
        if abs(pt[1,1]-pt[0,1])>.55*b or abs(pt[3,0]-pt[0,0])>.55*a:return
        ar=(b+d)/(a+c)
        if not 1.25<ar<12:return
        if pt.min()<0 or pt[:,0].max()>=w or pt[:,1].max()>=h:return
        score=bonus+min(.42,b/w)*1.4+.38*min(a/(.1*h),1)-abs(math.log(ar/3.8))*.26
        score-=abs(cy/h-.39)*1.9
        best.append((score,pt,kind))
    for quad,p in boxes:add(quad,1+p,'글자')
    im=cv.bilateralFilter(img,7,44,44)
    lab=cv.cvtColor(im,cv.COLOR_RGB2LAB)
    for ch in cv.split(lab):
        can=cv.Canny(ch,32,96)
        for bm in [can,cv.morphologyEx(can,cv.MORPH_CLOSE,np.ones((3,3),'u1'))]:
            for c in cv.findContours(bm,cv.RETR_LIST,cv.CHAIN_APPROX_SIMPLE)[0]:
                if cv.contourArea(c)<.004*h*w:continue
                poly=cv.approxPolyDP(c,cv.arcLength(c,True)*.025,True)
                if len(poly)==4:
                    add(poly,.65,'면')
    return sorted(best,key=lambda z:-z[0])

def panel(src,pts,index):
    h,w=src.shape[:2]
    shade=np.zeros((h,w),'u1')
    qd=np.int32(np.rint(pts))
    cv.fillConvexPoly(shade,qd,255)
    x,y,b,d=cv.boundingRect(qd)
    thick=max(2,round(.028*d))
    shadow=np.zeros_like(shade)
    cv.fillConvexPoly(shadow,qd+[1,thick*2],145)
    sh=cv.GaussianBlur(shadow,(0,0),thick)/255
    out=(src*(1-sh[:,:,None])).astype('u1')
    inside=shade>0
    tone=np.median(src[inside],0)
    choices=[(155,44,29),(21,70,74),(235,193,102),(52,51,66)]
    color=tone if np.ptp(tone)>37 else np.array(choices[index%len(choices)])
    light=cv.cvtColor(src,cv.COLOR_RGB2GRAY)
    gain=cv.GaussianBlur(light,(0,0),max(2,d/9))[inside].astype('f')
    gain=np.clip((gain-gain.mean())/590+1,.82,1.16)
    out[inside]=np.clip(color[None,:]*gain[:,None],0,255)
    cv.polylines(out,[qd],True,tuple((color*.61).astype(int).tolist()),thick,cv.LINE_AA)
    return out
def locate(img,boxes,n,is_street):
    h,w=img.shape[:2]
    candidates=proposals(img,boxes)
    if is_street:candidates=[z for z in candidates if .09*h<z[1][:,1].mean()<.648*h and np.ptp(z[1][:,1])<h*.24]
    def apart(a,b):
        return cv.intersectConvexConvex(a,b)[0]<.015*min(cv.contourArea(a),cv.contourArea(b))
    out=[]
    if n>1 and is_street:
        for i in range(n):
            choices=[(s-3*abs((i+.5)/n-pt[:,0].mean()/w),pt,k) for s,pt,k in candidates
                     if i/n<=pt[:,0].mean()/w<(i+1)/n and all(apart(pt,v) for v,_ in out)]
            if not choices:break
            _,pt,k=max(choices,key=lambda z:z[0]);out.append((pt,k))
        if len(out)==n:return out
        out=[]
    for weight,poly,kind in candidates:
        if all(apart(poly,v) for v,k in out):
            out.append((poly,kind))
            if len(out)==n:break
    if len(out)==n:return sorted(out,key=lambda z:z[0][:,0].mean())
    # Use the longest facade seams for a row of attached sign panels.
    if is_street:
        gray=cv.cvtColor(img,cv.COLOR_RGB2GRAY)
        edges=cv.Canny(gray,55,125)
        lines=cv.HoughLinesP(edges,1,np.pi/360,28,minLineLength=max(24,int(.085*w)),maxLineGap=.018*w)
        segments=[]
        for x,y,r,b in ([] if lines is None else lines[:,0]):
            if abs(r-x)<.08*w:continue
            slope=(b-y)/(r-x)
            if abs(slope)>.42 or not .15*h<.5*(y+b)<.64*h:continue
            segments.append((float((x+r)*.5),float((y+b)*.5),float(slope),float(abs(x-r))))
        if segments:
            result=[]
            for i in range(n):
                cx=(i+.5)*w/n
                row=max(segments,key=lambda v:min(v[3]/w,.28)-abs(cx-v[0])/w-.92*abs(v[1]/h-.387))
                _,y,slope,length=row
                tw=min(w*.87/n,h*.68);th=min(.113*h,tw*.31)
                cy=np.clip(y-th*.55+slope*(cx-row[0]),.135*h,.595*h)
                a=np.float32([[-1,-1],[1,-1],[1,1],[-1,1]])*[tw*.5,th*.5]
                a[:,1]+=a[:,0]*slope
                result.append((np.float32(a+[cx,cy]),'간판 추가'))
            return result
    return out
def redraw(src,spec,locations,overrides=None,surfaces=None):
    pic=src.copy();records=[];used=set()
    for i,(value,(poly,kind)) in enumerate(zip(groups(spec),locations)):
        if kind=='간판 추가':pic=panel(pic,poly,i)
        xy=poly.mean(axis=0)
        shrink=.80 if kind=='간판 추가' else .686 if kind in ('면','간판 면') else .97
        inner=xy+(poly-xy)*shrink
        local=dict(spec,text=value,info=spec['info']+' 굵게',style=spec.get('style') or 'sans')
        kind_profile=dict(kind=kind,angle=.74,pitch=.075) if kind in ('원통','구면') else {'kind':'평면'}
        opts=overrides[i] if overrides else {}
        if kind=='인쇄면' and surfaces is not None:
            kind_profile=surfaces[i] or {'kind':'평면'}
            kind_profile=dict(kind_profile)
            inner=poly
            local=dict(spec,text=value)
        if spec['sign'] and kind_profile['kind']=='평면':
            finish.style(src,poly,local,kind_profile,kind)
        if spec['sign'] and kind!='인쇄면':
            import letterfit37
            local['original_info']=spec['info']
            inner=letterfit37.prepare(src,poly,local,kind_profile,opts,used,kind)
            if not re.search('입체|양각|돌출|글자 그림자|3d',spec['info'],re.I):
                kind_profile['flat_print']=True
                kind_profile['painted']=True
            if not re.search('색 글|흰 글|빨간 글|검은 글|white text|black text',spec['info'],re.I):
                kind_profile['sampled_ink']=spec.get('sampled',{}).get(str(i))
        if opts.get('family'):local['family_override']=opts['family']
        if opts.get('form'):
            form=opts['form']
            kind_profile.pop('lathe',None)
            kind_profile.update(kind=form if form in ('구면','원통') else '평면',angle=.82,pitch=.078,
                                bow={'위로 휨':-.27,'아래로 휨':.27}.get(form,0))
        if opts.get('finish'):
            if 'sign_light' not in kind_profile:kind_profile['sign_light']=[-.42,-.91]
            kind_profile['flat_print']=opts['finish']=='인쇄'
            if local.get('style')=='neon':local['style']='sans'
        layout=dict(print_area=inner.tolist(),tracking=kind_profile.get('tracking',0))
        pic,note,_=t.render(pic,local,inner,erase=False,ink=kind_profile.get('sampled_ink'),sign=kind!='인쇄면',profile=kind_profile,metrics=layout)
        record=dict(value=value,quad=poly.tolist(),kind=kind,note=note,options=opts,layout=layout,illumination=kind_profile.get('sign_light'))
        if kind=='인쇄면' and surfaces is not None:record['surface']=surfaces[i]
        records.append(record)
    return pic,records
def objects(img,spec,stop,update):
    import ground31,poster28
    keys=[f'part{i+1}' for i in range(len(groups(spec)))]
    update(85,'문구마다 인쇄할 물체 구분')
    names=poster28.complete(spec['request'],'Return JSON with one short English noun per quoted string, in order. Identify the physical object on which it should be printed. Do not translate the string. Include material and color if specified. /no_think',keys,stop,180)
    state={}
    ground31.find(img,[names[k] for k in keys],stop,lambda _,m:update(88,m),region=state)
    found=[]
    for key,heat,word in zip(keys,state['maps'],groups(spec)):
        if heat.max()<.28:return []
        mask=cv.resize(np.uint8(heat>max(.24,heat.max()*.55)),img.shape[1::-1],interpolation=cv.INTER_NEAREST)
        _,labels,stats,_=cv.connectedComponentsWithStats(mask)
        candidates=[]
        for idx,(_,_,w,h,area) in enumerate(stats[1:],1):
            if min(w,h)<32 or area<.004*mask.size or area>.85*mask.size:continue
            try:pt=t.surf.region(labels==idx,word)
            except ValueError:continue
            if any(cv.intersectConvexConvex(pt,b)[0]>0 for b,_ in found):continue
            candidates.append((area,pt))
        if not candidates:return []
        kind=t.surf.target(dict(info=names[key])) or '평면'
        found.append((max(candidates,key=lambda z:z[0])[1],kind))
    return found
def fit_layers(base,spec,placements,overrides=None,surfaces=None):
    """Size the canvas once for all text layers, including manual corrections."""
    limit=flow34.ceiling(base)
    factors=[]
    for j,((p,k),v) in enumerate(zip(placements,groups(spec))):
        form=(surfaces[j] or {}).get('kind',k) if surfaces else k
        factors.append(flow34.factor(base,p*(.70 if k in ('면','간판 면') else 1.),v,form))
    amount=min(limit,max(factors,default=1.))
    while True:
        buf=base if amount<=1 else cv.resize(base,None,fx=amount,fy=amount,interpolation=cv.INTER_CUBIC)
        adapted=surfaces
        if surfaces and amount>1:
            adapted=[dict(s,mask=cv.resize(s['mask'],buf.shape[1::-1],interpolation=cv.INTER_NEAREST))
                     if s and s.get('mask') is not None else s for s in surfaces]
        ratio=np.float32(buf.shape[1::-1])/np.float32(base.shape[1::-1])
        try:
            out,records=redraw(buf,spec,[(p*ratio,k) for p,k in placements],overrides,adapted)
            return out,records,buf
        except flow34.TooSmall:
            if amount>=limit:raise
            amount=min(limit,amount*1.55)
            del adapted,buf

def compose(img,spec,stop,update):
    q.guard(stop)
    h,w=img.shape[:2]
    n=len(groups(spec))
    if max(w,h)<1440:
        f=min(3.,1440/max(w,h))
        img=cv.resize(img,None,fx=f,fy=f,interpolation=cv.INTER_CUBIC)
    update(84,'그림 전체에서 글자 모양 검출')
    boxes=detections(img)
    if spec.get('photo') and spec['sign']:
        import sign35
        placements=sign35.select(img,boxes,groups(spec))
        if len(placements)<n:return img,'간판을 구분하지 못했습니다. 글자 교정에서 위치를 지정하세요.',img,[]
        spec['sampled']={str(i):sign35.lit_ink(img,p) for i,(p,_) in enumerate(placements)}
        base=sign35.repaint(img,placements)
        update(91,'선택한 간판의 기울기와 명암에 맞춰 인쇄')
        try:pic,records,base=fit_layers(base,spec,placements)
        except ValueError as e:return img,'배치 보류 · '+str(e),img,[]
        return pic,f'사진 간판 {n}곳 · 왼쪽부터 배치 · 글자 교정에서 위치 확인',base,records
    base,removed=clean(img,boxes,spec['sign'])
    q.guard(stop)
    if not spec['sign'] and spec.get('local_objects'):
        try:placements=objects(img,spec,stop,update)
        except InterruptedError:raise
        except (RuntimeError,ValueError,MemoryError,OSError):placements=[]
        if not placements and len(boxes)>=n:placements=locate(img,boxes,n,False)
    else:placements=locate(img,boxes,n,street(spec['info']))
    if len(placements)<n:return base,'배치 보류 · 글자 교정에서 각 영역을 지정하세요.',base,[]
    if spec['sign']:
        placements=finish.fit(img,placements)
    update(91,'각 문구의 원근과 획 검사')
    try:pic,records,base=fit_layers(base,spec,placements)
    except ValueError as e:return base,'배치 보류 · '+str(e),base,[]
    note=f'기존 글자 후보 {removed}곳 정리' if removed>=0 else '사진이 많이 지워질 수 있어 자동 지우기 생략'
    return pic,f'문구 {n}곳 · 총 {sum(len(r["layout"]["lines"]) for r in records)}줄 · {note} · 위치 확인 필요',base,records
