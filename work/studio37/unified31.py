"""One shared picture with named, editable callouts."""
import math,re,hashlib,time
import anatomy32 as anatomy
import numpy as np
from PIL import Image,ImageDraw
import qwen as q,poster28 as p,planner31 as plan,paint31,ground31
from diagram29 import arrow,paint_arrows,INK,GREEN,MUTED

def layout(points,n):
    from itertools import combinations
    best=None
    for sides in combinations(range(n),n//2):
        for inv in (False,True):
            left=[i for i in range(n) if (i in sides)!=inv]
            right=[i for i in range(n) if i not in left]
            cost=sum((x if i in left else 1-x) for i,(x,y) in points.items())
            if best is None or cost<best[0]:best=(cost,(left,right))
    return [sorted(side,key=lambda i:points.get(i,(0,(i+.5)/n))[1]) for side in best[1]]
def render(values,aspect,prompt,image,meta,anchors=None):
    n=len(values)//2
    anchors=dict(anchors or {})
    points={**meta['points'],**anchors}
    W,H={'정사각형':(1680,1680),'가로':(2048,1472),'세로':(1440,2048)}[aspect]
    paper=Image.new('RGB',(W,H),'white')
    d=ImageDraw.Draw(paper)
    layers=[];arr=[];labels={};ids=[]
    def put(txt,x,cy,w,h,sz,bold,col,limit=1,align='left'):
        f,rows,bounds,hh=p.lines(d,txt,int(w),int(h),int(sz),bold,limit)
        step=int(f.size*1.35)
        for j,(line,b) in enumerate(zip(rows,bounds)):
            xx=x-b[0]+(w-(b[2]-b[0]) if align=='right' else 0)
            yy=cy-(hh+(len(rows)-1)*step)/2+j*step-b[1]
            layers.append(((round(xx),round(yy)),line,f,col))
    pad=round(W*.043);top=round(H*.135)
    body=round(W*.222)
    d.line((pad,top-14,W-pad,top-14),fill='#b1cbc9',width=3)
    put(values[0],pad,top*.47,W*.681,top*.69,min(84,W*.051),True,INK,2)
    tag=f'위치 {len(points)}/{n} · 수동 {len(anchors)}' if anchors else meta['tag']
    put(tag,W*.72,top*.48,W*.28-pad,top*.48,34,True,GREEN,1,'right')
    if meta.get('warning'):
        put(meta['warning'],W*.68,top*.75,W*.32-pad,top*.22,24,True,'#aa4b23',1,'right')
    iw,ih=image.shape[1],image.shape[0]
    s=min((W-2*(pad+body+40))/iw,(H-top-pad)/ih)
    w,h=round(iw*s),round(ih*s)
    px=(W-w)//2;py=(H+top-h)//2-8
    paper.paste(Image.fromarray(image).resize((w,h),Image.Resampling.LANCZOS),(px,py))
    box=(px,py,w,h)
    for left,side in zip((True,False),layout(points,n)):
        for j,i in enumerate(side):
            rh=min((H-top-pad)/len(side),max(385,h/len(side)))
            cy=round(py+h/2+rh*(j-(len(side)-1)/2))
            if i in points:
                u,v=points[i];tx=px+round(u*(w-1));ty=py+round(v*(h-1))
                cy=round(.72*cy+.28*ty)
                start=pad+body+9 if left else W-pad-body-9
                bend=round((start+tx)*.5)
                a=arrow(bend,ty,tx,ty,1 if left else -1,23)
                a['line']=[(start,cy),(bend,ty),(tx,ty)]
                arr.append(a);ids.append(i)
            x=pad if left else W-pad-body
            labels[i]=(x-8,cy-90,body+16,203)
            align='left' if left else 'right'
            put(values[2*i+1],x,cy-52,body,84,52,True,GREEN,2,align)
            detail=values[2*i+2]
            if detail.strip():put(detail,x,cy+48,body,min(184,rh*.6),35,False,MUTED,5,align)
            if i not in points:put('위치 미확인',x,cy-125,body,37,25,True,'#aa4b23',1,align)
    final=paper.copy()
    paint_arrows(final,arr)
    d=ImageDraw.Draw(final)
    for pos,line,f,col in layers:d.text(pos,line,font=f,fill=col)
    return dict(pic=np.asarray(final),plain=np.asarray(paper),guide=list(values),aspect=aspect,source=meta['method'],prompt=prompt,
        scenes=[meta['scene']],pictures=[image],backends=[meta['method']],facts=meta['names'],
        unified=meta,arrows=arr,boxes=[box]*len(arr),anchors=anchors,target_ids=ids,frame=box,labels=labels,
        layers=[(x,y+f.getmetrics()[0],s,f.size,f.getlength(s),c) for (x,y),s,f,c in layers],
        engine=meta['method']+f' · 위치 {len(arr)}/{n}개\n'+('이름을 누른 뒤 그림에서 위치를 지정하세요.' if len(arr)<n else '이름을 누른 뒤 그림을 클릭하면 화살표가 이동합니다.'))

def description(subject,names,photoreal):
    subject=re.sub(r'(?i)\b(structure|anatomy|components?|cross section|diagram|internal parts|present)\b',' ',subject)
    subject=' '.join(subject.split())
    if not subject:raise ValueError('대상 이름을 명확히 적어 주세요.')
    if not photoreal:
        return ('A single '+subject+' in cutaway, detailed textbook illustration, straight overhead view. '
                'Show the whole outer contour of the '+subject+' with exposed '+', '.join(names)+
                ' distinctly visible, fitted together inside. Plain white background, unlabeled.')
    return (('High resolution technical photograph' if photoreal else 'Realistic scientific cutaway illustration')+
            ' of one complete '+subject+', opened to show its interior. Entire '+subject+
            ' visible, centered, with '+', '.join(names)+
            ' in their natural positions inside the same silhouette. Detailed internal structure. Clean white background. No lettering, no labels.')
def create(prompt,seed,aspect,stop,update,cache=None,enhanced=False,photo=None):
    q.guard(stop)
    if cache is None:cache={}
    fields=[v.strip() for v in prompt.removeprefix('구조도 · ').split('|')]
    custom=len(fields)>=3 and not re.search('[“”"]',prompt)
    n=len(fields)-1 if custom else p.request_info(prompt)[0]
    if not 2<=n<=6:raise ValueError('부품은 2~6개까지 입력하세요.')
    # A change of subject always invalidates both the image and all coordinates.
    key=(prompt,seed,enhanced,None if photo is None else hashlib.sha256(np.ascontiguousarray(photo)).digest())
    if cache.get('whole')==key and 'meta' in cache:
        update(91,'이전 분석과 이미지 재사용')
        return render(cache['values'],aspect,prompt,cache['one'],cache['meta'])
    prior=cache.get('analysis')
    if cache.get('whole')!=key:cache.clear()
    cache['whole']=key
    if prior and prior[0]==prompt:
        _,sub,names,values,method=prior
    else:
        if anatomy.reference(fields[0],n) and not custom:
            sub,names,values,method=anatomy.known()
        elif custom:
            values=[fields[0]]
            for entry in fields[1:]:
                h,_,d=entry.partition('=')
                if not h.strip():raise ValueError('부품 이름이 비어 있습니다.')
                values.extend((h.strip(),d.strip()))
            if all(v.isascii() for v in [fields[0]]+values[1::2]):
                sub,names,method=fields[0],values[1::2],'직접 지정'
            else:
                english=plan.translate([fields[0]]+values[1::2],stop)
                sub,names,method=english[0],english[1:],'명칭 번역'
        else:
            sub,names,values,method=plan.analyze(prompt,n,stop,update)
    cache['analysis']=prompt,sub,names,values,method
    cache.update(values=values,prompt=(prompt,True))
    sub,_,view=sub.partition(' :: ')
    profile=method==anatomy.MODE
    update(18,'한 대상의 내부 구조 생성 준비')
    count=0
    if photo is None:
        if 'raw' not in cache:
            # Limit the short CLIP prompt to the subject and physical nouns.
            text=anatomy.PHONE if profile else anatomy.describe(sub,view,names) if view else description(sub,names,True)
            pic,model,backend=paint31.generate(text,seed,stop,update,enhanced)
            cache['raw']=(pic,model,backend,text)
        pic,model,backend,text=cache['raw']
        count=paint31.COUNTS[model]
        name=f'{backend} · {count/1e9:.2f}B'
    else:
        pic=photo;name='입력 사진';text='입력 사진 · '+sub
    q.guard(stop)
    update(70,'원본 픽셀과 부품 이름 비교')
    points={};detector='미확인';reason='';region={}
    try:
        if profile:
            points=anatomy.inspect(pic,stop,update,region)
        else:
            points=anatomy.by_appearance(pic,names,view,sub,stop,update,region)
        detector='CLIPSeg + 형태 검사' if profile else 'CLIPSeg'
    except InterruptedError:raise
    except Exception as e:
        reason='위치 분석 보류 · '+str(e)[:72]
    q.guard(stop)
    weak=profile and 'CLIPSeg' in detector and (region.get('home') or len(points)<2)
    import fast35
    if (enhanced or not fast35.active()) and photo is None and (weak or (not points and detector=='CLIPSeg')) and 'second' not in cache:
        update(87,'구조 재검토 · 다른 구도로 한 번 더 생성')
        alt=anatomy.ALTERNATE if profile else description(sub,names,False)
        next_seed=(int(seed)+(38 if profile else 1))%2147483648
        def retry_update(progress,message):
            update(min(90,87+int(progress*.04)),'다른 구도 · '+message)
        try:
            candidate,k,runner=paint31.generate(alt,next_seed,stop,retry_update,enhanced)
            new_region={}
            other=anatomy.inspect(candidate,stop,retry_update,new_region) if profile else anatomy.by_appearance(candidate,names,view,sub,stop,retry_update,new_region)
            cache['second']=True
            if other and (not profile or anatomy.merit(other,new_region)>anatomy.merit(points,region)):
                points=other
                region=new_region
                retry_seed=next_seed
                pic,text=candidate,alt
                count=paint31.COUNTS[k]
                name=f'{runner} · {count/1e9:.2f}B'
                cache['raw']=(pic,k,runner,text)
                cache['retry_seed']=retry_seed
                reason=f'두 번째 구도 선택 · 시드 {retry_seed}'
            else:reason='두 번째 구도에서 위치 근거가 더 뚜렷해지지 않아 첫 그림을 유지했습니다.'
        except InterruptedError:raise
        except Exception as e:reason='첫 그림 유지 · '+str(e)[:78]
    if not profile and (q.can_see() or (not points and not q.missing(q.VL) and q.memory()[0]>=2.2 and q.memory()[1]>=7.5)) and len(points)<n:
        update(91,'Qwen2.5-VL · 부품 위치 교차 확인')
        try:
            extra=ground31.inside(plan.locate(pic,names,stop),region.get('mask'))
            # Reject discordant localizations. No placement by name or position.
            for i,pt in extra.items():
                if i in points and math.dist(points[i],pt)>.22:points.pop(i)
                elif i not in points and all(math.dist(pt,other)>.07 for other in points.values()):points[i]=pt
            detector='CLIPSeg + VL' if detector=='CLIPSeg' else 'VL'
        except InterruptedError:raise
        except Exception as e:reason='추가 검사 보류 · '+str(e)[:72]
    q.guard(stop)
    if profile:
        reason=(reason+' '+region.get('note','')).strip()
    tag=('사진' if photo is not None else '생성')+f' · 위치 추정 {len(points)}/{n}'
    meta=dict(method=name+' · '+detector,scene=text,names=names,points=points,tag=tag,count=count,planner=method,note=reason)
    meta['seed']=cache.get('retry_seed',seed) if photo is None else None
    if profile and region.get('home'):
        meta['warning']='하단 구조 불일치 의심'
    if 'retry_seed' in cache:meta['retry_seed']=cache['retry_seed']
    update(96,'한 장에 설명과 화살표 연결')
    result=render(values,aspect,prompt,pic,meta)
    cache.update(one=pic,values=values)
    if len(points)==len(names):cache['meta']=meta
    update(99,'그림과 위치 확인')
    return result

