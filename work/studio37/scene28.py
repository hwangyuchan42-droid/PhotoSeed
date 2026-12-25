"""Studio material decoder, written for PS26. No rendering code from the trainer is run here."""
from pathlib import Path
import re,threading,time,fast35,ceramic35
import cv2 as cv,numpy as np
import poster28 as poster, relief27 as geo
import letters24 as lettering, qwen as q
from functools import lru_cache
D=Path(__file__).parent.resolve()
cv.setNumThreads(3)
EXAMPLES=['나무 탁자 위에 놓인 흰 머그컵에 “봄날 카페”라고 써 줘','숲이 보이는 창가의 파란 물병에 “새벽”','대리석 위 초록색 꽃병에 “여름”','노을빛 아래의 빨간 공에 “한강”','나무 탁자 위의 흰 그릇에 “하루”','파란 하늘을 나는 비행기, 상단에 “여행”']
EXAMPLES[1:1]=['커피 원두가 음료가 되는 과정을 그림으로 알려줘','컴퓨터 사용 방법을 그림으로 만들어 줘','울퉁불퉁한 초록색 원형 간판에 “오늘의 정원”을 양각으로 새겨 줘','주름진 파란 물병에 “파도”라고 적어 줘','거친 바닥 위의 흰 공에 “지구”라고 써 줘']
TYPES={'mug':r'머그|컵|잔에|커피잔|\b(mug|cup)\b','vase':r'꽃병|화병|\bvase\b','bottle':r'물병|텀블러|보온병|유리병|병에|\b(bottle|tumbler)\b','ball':r'공에|(?:^|\s)공(?:이|을|의|\s|$)|축구공|농구공|구체|\b(ball|sphere)\b','bowl':r'그릇|사발|\bbowl\b'}
NAMES=dict(mug='머그컵',ball='공',vase='꽃병',bottle='물병',bowl='그릇')
COLORS=[('흰|하얀|하양|화이트|white',(244,241,235)),('파란|청색|파랑|푸른|blue',(42,105,175)),('빨간|빨강|붉은|red',(192,51,32)),('초록|녹색|그린|green',(41,121,92)),('노랑|노란|yellow',(245,178,30)),('검은|검정|검은색|black',(32,34,40)),('분홍|핑크|pink',(232,139,154)),('주황|orange',(238,101,38)),('보라|purple',(128,84,174)),('갈색|brown',(132,77,42))]
# Normalised printable areas on the trained surfaces.
PANELS={'mug':(.442,.56,.395,.20,'원통'),'bottle':(.5,.565,.235,.265,'원통'),'ball':(.5,.51,.48,.25,'구면'),'vase':(.5,.622,.366,.215,'구면'),'bowl':(.5,.674,.402,.12,'구면')}
EXAMPLES.insert(1,'해 질 무렵 나란히 선 음식점 세 곳이 보이는 상가 거리. 간판에 각각 「떡볶이」, 「순대」, 「튀김」이라고 적어 줘')
@lru_cache(1)
def weights(k):
    with np.load(D/'fit26'/(k+'.npz'),allow_pickle=False) as d:
        W=d['coef']
        if W.shape!=(11,2,512,512) or not np.isfinite(W).all():raise ValueError('잘못된 PS26 가중치입니다.')
        return W.astype('f').reshape(11,-1),d['alpha'].astype('f')/255,d['liquid'].astype('f')/255
def layer(k,color,light,seed=42):
    W,a,liquid=weights(k)
    x=light
    basis=np.float32([[1,x,x*x,np.sin(2*x),*[np.exp(-((x-t)*4.2)**2) for t in np.linspace(-1,1,7)]]])
    diffuse,shine=cv.gemm(basis,W,1,None,0).reshape(2,512,512)
    alpha=np.maximum(.001,a)
    d=np.clip(diffuse/alpha,0,1.2)
    f=np.maximum(0,shine/alpha)
    # Tone-map ceramic and coffee independently.
    ink=np.float32(color)
    value=ink*d[:,:,None]*np.stack((1.02-.04*d,.986+.01*d,1.02-.035*d),2)+f[:,:,None]*220
    value+=np.float32([11,10,10])*(1-d[:,:,None])
    coffee=np.float32([22,9,4])+f[:,:,None]*np.float32([159,99,52])
    liquid=cv.GaussianBlur(liquid,(3,3),.56)[:,:,None]
    value=value*(1-liquid)+coffee*liquid
    if k=='mug':value=ceramic35.ceramic(value,liquid[:,:,0],light,color,seed)
    return np.clip(value,0,255),a
def noise(r,h,w,H,W):
    return cv.resize(r.standard_normal((h,w),dtype='f'),(W,H),interpolation=cv.INTER_CUBIC)
def background(w,h,r,text,light):
    y,x=np.mgrid[:h,:w].astype('f')
    y/=h;x/=w
    wall=np.float32([127,98,68])
    if re.search('숲|정원|forest|garden',text):wall=np.float32([81,109,65])
    if re.search('바다|ocean|sea ',text):wall=np.float32([63,132,168])
    if re.search('밤|야경|night',text):wall=np.float32([30,37,58])
    glow=1-x if light<0 else x
    top=wall*(.64+.66*glow+.185*noise(r,4,9,h,w)+.13*noise(r,10,18,h,w))[:,:,None]
    top+=((np.cos(17*x+1.2)*.27+.47)*glow**2)[:,:,None]*np.float32([210,221,229])
    circles=np.zeros_like(top)
    for _ in range(47):
        cv.circle(circles,(int(r.uniform()*w),int(r.uniform(0,.38)*h)),int(r.uniform(.008,.044)*h),(float(r.uniform(40,220)),110,64),-1)
    top=ceramic35.room(top,x,y,glow,r)
    # Foreshortened oak grain with different depths of field.
    grain=noise(r,170,6,h,w)*.065+noise(r,440,32,h,w)*.046+noise(r,44,5,h,w)*.068+noise(r,570,600,h,w)*.025
    t=y+noise(r,10,8,h,w)*.008+.025*x
    grain+=.034*np.sin(t*412+7*noise(r,26,4,h,w))+.017*np.sin(t*1234)
    base=np.float32([168,112,71])
    if re.search('대리석|marble',text):
        base=np.float32([216,214,211])
        grain=noise(r,35,30,h,w)*.016-.085*np.exp(-abs(noise(r,6,7,h,w))*9)
    if re.search('스튜디오|studio',text):
        base=np.float32([194,188,178]);grain=grain*.04
        top[:]=base*.89
    wood=base*(.69+.36*glow+.25*(1-y)+grain)[:,:,None]
    back=cv.GaussianBlur(wood,(0,0),max(3,h*.009))
    blur=np.clip(abs(y-.78)*2.0,0,1)[:,:,None]
    wood=wood*(1-blur)+back*blur
    mix=np.clip((y-.29)/.09,0,1)[:,:,None]
    return top*(1-mix)+wood*mix
def paint(k,text,seed,aspect,back,update):
    r=np.random.default_rng(seed)
    H,W={'정사각형':(768,768),'가로':(704,1024),'세로':(960,720)}[aspect]
    side=min(W,H)
    scale=side*r.uniform(.91,1.03)
    light=r.uniform(-.95,-.58)
    if back is not None:
        lum=cv.cvtColor(back,cv.COLOR_RGB2GRAY);a=lum.shape[1]//3
        diff=lum[:,:a].mean()-lum[:,-a:].mean()
        if diff < -12:light=-light
    light=geo.lightdir(text,light)
    color=next((v for pattern,v in COLORS if re.search(pattern,text)),(244,241,235))
    if k=='disc':
        update(62,'원판과 표면 높이 계산')
        return geo.disc(W,H,text,seed,back,color,light)
    pos=.5
    placement=re.sub('(왼쪽|오른쪽)에서? (비추는 )?(빛|조명|광원)','',text)
    if re.search('왼쪽에|왼편에|on the left',placement):pos=.36;scale*=.8
    if re.search('오른쪽에|오른편에|on the right',placement):pos=.64;scale*=.8
    sx=scale*r.uniform(.968,1.038)
    sy=scale*r.uniform(.955,1.025)
    ox=pos*W-sx/2;oy=H*.535-sy/2
    update(57,'직접 학습한 명암과 반사광 계산')
    fg,alpha=layer(k,color,light,seed)
    mat=np.float32([[sx/512,0,ox],[0,sy/512,oy]])
    F=cv.warpAffine(fg*alpha[:,:,None],mat,(W,H),flags=cv.INTER_CUBIC)
    A=np.clip(cv.warpAffine(alpha,mat,(W,H),flags=cv.INTER_CUBIC),0,1)
    update(66,'물체와 배경 배치')
    if back is None:bg=background(W,H,r,text,light)
    else:
        bg=cv.resize(back,(W,H),interpolation=cv.INTER_CUBIC).astype('f')
        bg=cv.GaussianBlur(bg,(0,0),1.45)
    cx,cy,pw,ph,form=PANELS[k]
    px,py=ox+sx*cx,oy+sy*cy
    floor=bool(re.search('울퉁불퉁한 바닥|거친 바닥|자갈|요철이 있는 바닥|돌바닥',text))
    z=geo.field(seed,H,W,'주름' in text) if geo.rough(text) else None
    if floor:
        z*=np.clip((np.arange(H,dtype='f')[:,None]/H-.35)/.12,0,1)
        bg=geo.relief(bg,z,light)
    elif z is not None:
        F=geo.relief(F,z,light)
    shadow=geo.ground(k,W,H,px,oy,sx,sy,light,z if floor else None)
    if k=='mug':shadow=ceramic35.contact(shadow,A,px,sx,sy)
    update(78,'접지 그림자와 질감 합성')
    comp=F+bg*(shadow*(1-A))[:,:,None]
    comp=cv.GaussianBlur(comp,(3,3),.65)
    comp+=np.random.default_rng(seed ^ 0x26f1).normal(0,1.3,(H,W,1)).astype('f')
    comp=np.clip(np.rint(comp),0,255).astype('u1')
    quad=np.float32([[-1,-1],[1,-1],[1,1],[-1,1]])*[sx*pw/2,sy*ph/2]+[px,py]
    profile=dict(kind=form,lathe=k,bounds=(cy,pw,ph),light=light,mask=(A>.80).astype('u1'))
    if z is not None and not floor:profile['height']=z
    return comp,quad.astype('f'),profile

def parse_prompt(prompt):
    if not re.search("[\"“‘「']",prompt):
        m=re.search(r'(?:에|위에|표면에|겉면에|둘레에|가운데에)\s*((?:(?!에\s).)+?)(?:이라고|라고|이라는 글자[를]?|라는 글자[를]?)\s*(?:인쇄|적|쓰|써|넣|새|표시|각인|그려)',prompt)
        if m:prompt=prompt[:m.start(1)]+'“'+m[1].strip()+'”'+prompt[m.end(1):]
    return lettering.parse(prompt)

def photo_type(src,letters,text,mixed,update,anchor=None):
    from surface25 import region,analyze
    h,w=src.shape[:2]
    if not letters:raise ValueError('사진에 넣을 내용을 구분하지 못했어요. 넣고 싶은 글자만 입력해 보세요.')
    if letters.get('pos') in ('top','bottom') and not letters.get('surface') and not geo.circle(text):
        return lettering.layout.surface(cv.cvtColor(src,cv.COLOR_RGB2GRAY),letters)[0],None
    if mixed:
        update(44,'깊이와 물체 경계 추정')
        if min(q.memory())<1.5:raise MemoryError('깊이 분석에 필요한 메모리가 부족합니다. 자체 모드로 시도해 주세요.')
        from surface25 import depth
        import models
        try:
            spec=dict(letters,surface=letters.get('surface') or '자동')
            quad,prof=analyze(src,spec,anchor=anchor)
            z=depth(src) if geo.rough(text) else None
        finally:models.sessions.clear()
    else:
        # No external models are loaded in this path.
        update(46,'윤곽과 명암으로 영역 추정')
        gray=cv.cvtColor(src,cv.COLOR_RGB2GRAY)
        mask=np.ones((h,w),'u1')
        circles=cv.HoughCircles(cv.GaussianBlur(gray,(7,7),2),cv.HOUGH_GRADIENT,1.35,min(h,w)*.25,param1=75,param2=54,minRadius=int(.13*min(h,w)),maxRadius=int(.49*min(h,w))) if geo.circle(text) or letters.get('surface')=='구면' else None
        cx,cy=anchor or (w//2,h//2)
        if circles is not None:
            x,y,r=min(circles[0],key=lambda v:np.hypot(v[0]-cx,v[1]-cy)-.55*v[2])
            mask[:]=0;cv.circle(mask,(round(x),round(y)),round(r),1,-1)
        else:
            # Bound the heuristic patch around the selected point.
            mask[:]=0
            cv.rectangle(mask,(max(0,cx-int(.34*w)),max(0,cy-int(.26*h))),(min(w-1,cx+int(.34*w)),min(h-1,cy+int(.26*h))),1,-1)
        quad=region(mask,letters['text'])
        prof=dict(kind=letters.get('surface') if letters.get('surface') in ('구면','원통') else '평면',mask=mask,pitch=.11,angle=.87)
        z=np.zeros((h,w),'f')
    if geo.circle(text) and not re.search('가운데|중앙|수평|일자',text):
        x,y,a,b=cv.boundingRect(prof['mask'])
        size=min(a,b)*.421
        quad=np.float32([[-1,-1],[1,-1],[1,1],[-1,1]])*size+np.float32([x+a*.5,y+b*.5])
        prof['kind']='원호'
    g=cv.cvtColor(src,cv.COLOR_RGB2GRAY).astype('f')
    d=min(w,h)
    if prof['kind']=='원통':
        # Geometry is independent of the illumination of the printed patch.
        prof.update(ceramic35.cylinder(prof['mask'],quad))
    if geo.rough(text) and z is not None:
        prof['height']=np.tanh((cv.GaussianBlur(z,(0,0),max(1,d*.009))-cv.GaussianBlur(z,(0,0),d*.04))*7)
    y,x=np.where(prof['mask']>0)
    mid=x.mean()
    prof['light']=geo.lightdir(text,.72 if g[y[x>mid],x[x>mid]].mean()>g[y[x<mid],x[x<mid]].mean() else -.72)
    return quad,prof

def generate(prompt,seed,aspect,mixed,stop,notify,photo=None,anchor=None,task=0,full=False,cache=None):
    import ink32 as ink
    def update(p,msg):
        q.guard(stop);notify(p,msg)
    update(2,'그림과 안내문 요청 구분')
    if not 0<=seed<=2147483647:raise ValueError('시드를 0~2147483647 사이로 입력하세요.')
    common=dict(seed=seed,mode='혼합' if mixed else '자체',prompt=prompt)
    if task!=3:
        import read33,sheet33
        prompt,sheet=read33.plan(prompt,photo is not None,mixed,stop,update)
        if sheet:
            return dict(sheet33.layout(sheet,aspect,update),**common)
    if task==3 and poster.QUOTES.search(prompt) and not poster.diagram(prompt):
        task=2
    if photo is None and (task in (1,3) or (task==0 and poster.intent(prompt))):
        if not mixed:raise ValueError('AI 안내 그림은 Qwen3와 그림 생성 모델이 필요해요. 혼합 모드를 선택하세요.')
        guide_prompt=poster.requested_text(prompt,task)
        common['prompt']=guide_prompt
        return dict(poster.create(guide_prompt,seed,aspect,stop,update,cache,full),**common)
    if mixed and task==3 and photo is not None:
        import unified31
        common['prompt']=poster.requested_text(prompt,task)
        return dict(unified31.create(common['prompt'],seed,aspect,stop,update,cache,False,photo),**common)
    text,letters=parse_prompt(prompt)
    text=' '.join(text.lower().split())
    k=next((k for k,rx in TYPES.items() if re.search(rx,text)),None)
    if not k and (geo.circle(text) or re.search('돌판|원판|울퉁불퉁한 (?:곳|표면|판)',text)):k='disc'
    update(9,'장면에 맞는 자료 준비')
    separate=letters and (len(ink.groups(letters))>1 or (letters['sign'] and k!='disc'))
    if separate and photo is None and letters['sign'] and ink.street(text) and len(ink.groups(letters))>=2:
        import shop36
        return dict(shop36.generate(text,letters,seed,aspect,mixed,stop,update),**common)
    if separate and (mixed or photo is not None):
        letters.update(request=prompt,local_objects=mixed,photo=photo is not None)
        if photo is not None:
            base=photo;desc='사진 위 문구'
        else:
            import mix26
            update(12,'문구를 빼고 배경만 준비')
            desc_prompt=ink.reserved(text,letters,stop)
            base,desc=mix26.background(desc_prompt,seed,stop,update)
            if aspect!='정사각형':
                h,w=base.shape[:2]
                if aspect=='가로':base=base[h//8:h-h//8]
                else:base=base[:,w//8:w-w//8]
        pic,note,bg,records=ink.compose(base,letters,stop,update)
        update(98,'문구 배치 확인')
        return dict(pic=pic,plain=bg,engine=desc+'\n'+note,ink_spec=letters,records=records,**common)
    if photo is not None:
        img=photo
        quad,profile=photo_type(img,letters,text,mixed,update,anchor)
        desc='사진 위 인쇄 · '+('깊이 모델과 영역 분석' if mixed else '윤곽과 명암 추정')
    elif k:
        back=None;engine='자체 배경'
        if mixed and fast35.active() and k=='mug' and not re.search('바다|숲|야경|거리|공원|정원|해변|산속|배경|꽃|강아지|고양이|사람|outdoor|beach|forest|background',text):
            engine='빠른 생성 · 자체 탁자'
            update(28,'자체 머그컵과 탁자 · 추가 모델 로딩 생략')
        elif mixed:
            import mix26
            back,engine=mix26.background(mix26.setting(text),seed,stop,update)
            back,_=ink.clean(back)
        else:update(29,'배경의 색과 재질 준비')
        img,quad,profile=paint(k,text,seed,aspect,back,update)
        desc='PS27 '+NAMES.get(k,'원판')+' · 자체 형태와 명암  /  '+engine+(' 배경' if mixed else '')
    else:
        import dense24,fast25
        def stage(s):
            if s.startswith('층 계산'):
                update(int(10+int(s.split()[2].split('/')[0])*(.36 if mixed else .96)),'PS24 출력층 계산')
        description=fast25.simple(text)
        draft=None
        if fast25.can_draft(description or text):
            draft,used=dense24.sample(description or text,seed,q.ROOT,stop,stage)
            draft=fast25.layout(draft,text)
            desc='PS24 자체 초안 · '+used
            description=description or used
        elif mixed:
            update(12,'자체 모델에 없는 장면 · 그림 설명 준비')
            description=description or poster.translate_scene(text,stop)
            desc='직접 생성 · 자체 초안 생략'
        else:
            raise ValueError('자체 모델에 없는 단어입니다. 혼합 · 로컬 AI로 다시 시도하세요.')
        if mixed:
            import mix26
            if draft is None:
                import paint31
                img,key,name=paint31.generate(description,seed,stop,update)
                engine=name+f' · {paint31.COUNTS[key]/1e9:.2f}B'
            else:img,engine=mix26.background(description,seed,stop,update,draft)
            desc+=' + '+engine
        else:img=draft
        update(80,'이미지 정리')
        H,W={'정사각형':(512,512),'가로':(384,576),'세로':(576,384)}[aspect]
        side=max(W,H)
        img=cv.resize(img,(side,side),interpolation=cv.INTER_CUBIC)
        img=img[(side-H)//2:(side+H)//2,(side-W)//2:(side+W)//2].copy()
    update(82,'인쇄 영역 확인')
    if separate:
        pic,note,bg,records=ink.compose(img,letters,stop,update)
        return dict(pic=pic,plain=bg,engine=desc+'\n'+note,ink_spec=letters,records=records,**common)
    if mixed and photo is None and not k:
        img,nclean=ink.clean(img)
        if nclean<0:desc+=' · 원본 보호를 위해 자동 지우기 생략'
        elif nclean:desc+=f' · 글자 후보 {nclean}곳 정리'
    plain=img;extras={}
    if letters:
        if photo is None and not k and letters.get('surface'):
            quad,profile=photo_type(img,letters,text,mixed,lambda _,msg:update(85,msg))
        elif photo is None and (not k or (letters.get('pos') in ('top','bottom') and k!='disc')):
            quad,_=lettering.layout.surface(cv.cvtColor(img,cv.COLOR_RGB2GRAY),letters)
            profile=None
        geo.mark(profile,quad,text)
        update(90,'표면에 맞춰 글자 크기와 줄바꿈 계산')
        import flow34
        img,note,plain,layout,surface=flow34.print_one(img,quad,letters,profile,photo is not None)
        extras.update(layout=layout,records=[dict(value=letters['text'],quad=layout['quad'],kind='인쇄면',surface=surface,layout=layout)])
        desc+='\n'+note
    update(97,'출력 검사')
    if img.dtype!=np.uint8 or img.ndim!=3 or img.std()<1:raise ValueError('출력 오류입니다. 다른 시드로 시도하세요.')
    q.guard(stop)
    return dict(pic=img,plain=plain if letters else None,engine=desc,ink_spec=letters,seed=seed,mode='혼합' if mixed else '자체',prompt=prompt,**extras)

if __name__=='__main__':
    from PIL import Image
    for i,t in enumerate(EXAMPLES):
        start=time.perf_counter()
        res=generate(t,36,'정사각형',False,threading.Event(),lambda *a:None)
        print(res['engine'],round(time.perf_counter()-start,3),flush=True)
        Image.fromarray(res['pic']).save('pure'+str(i)+'.png')
