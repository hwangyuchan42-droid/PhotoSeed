"""Local planner and illustrated guide. Only the text layer sees literal captions."""
import re, json, threading, unicodedata
from functools import lru_cache
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import qwen as q, type24 as fonts
from caption23 import QUOTES

HOW=r'방법|사용\s*법|하는\s*법|만드는\s*법|절차|하는\s*순서|튜토리얼|단계별|설명서|안내문|안내도|안내\s*그림|가이드|인포\s*그래픽|교육용|학습지|한눈에|한살이|알려\s*줘|어떻게|어떤\s*차이|무엇|왜\s|비교해|정리해|이해하기|소개해|해설|설명해|설명해\s*줘|설명\s*그림|포스터|원리|구조와|과정|특징|에\s*대해|궁금|[?？]\s*$|\d+\s*(?:단계|가지|항목)|how to|explain|infographic|guide\b|tutorial|poster\b'
STRUCTURE=re.compile(
    r'구조(?!물|대|자|선|견|활동|요청|하|해|할|된)|구성\s*(?:요소|부품|품|도)|'
    r'내부\s*(?:구성|부품|모습)|단면도|분해도|해부도|부품별|각\s*부분의\s*역할|'
    r'\b(?:structure of|anatomy of|components of|exploded view|cutaway|diagram)\b',re.I)
def structural(request):
    if re.search(r'구조\s*(?:대원|작업|요청|현장|장면|활동|훈련|해\s*줘)',request):return False
    return bool(STRUCTURE.search(request) or re.search(
        r'화살표|구성(?=$|[ 을과도])|부위별|내부를|내부의|각\s*부분|구성하는|부품|부분별|'
        r'단면(?:을|$| )|기관별|해부학|분해해|분해해서|분해한|라벨링|명칭|내부\s*(?:그림|설명|도면)|'
        r'이루어져|이뤄져|어떤\s*(?:부분|기관)|속\s*(?:모습|구성)|구성돼|구성되|'
        r'\b(?:parts of|labelled|labeled|cross[- ]section|callouts?)\b',request,re.I))
def diagram(request):
    plain=QUOTES.sub(' ',request)
    if re.search(r'화살표\s*(?:는|를)?\s*(?:없이|빼|생략)|단계별 안내문|(?:단계|과정|순서).{0,8}화살표',plain):return False
    return structural(plain) or (structural(request) and intent(request))
def requested_text(prompt,task):
    return '구조도 · '+prompt if task==3 and not diagram(prompt) else prompt
def intent(request):
    plain=QUOTES.sub(' ',request)
    if re.search(r'(글자|문구|글씨|텍스트|설명)\s*(를|을)?\s*(없이|빼고|생략)|그림만|no text',plain,re.I):return False
    if re.search('인쇄|각인|새겨|적어|넣어|써 ?줘|간판|표면|이라고|에\\s*(?:라고|문구|글자)',plain) and QUOTES.search(request) and not re.search('안내문|인포그래픽|단계별',plain):return False
    if structural(plain) or re.search(HOW,plain,re.I):return True
    if structural(request) and not re.search('새겨|적어|쓰인|넣어|컵에|표면|글자|써줘',plain):return True
    return bool(re.search(HOW,request,re.I) and not re.search('새겨|적어|쓰인|넣어|컵에|표면|글자|써줘',plain))
def clean(s):
    return unicodedata.normalize('NFC',' '.join(s.split()))
def request_info(p):
    quotes=[next(s for s in m.groups() if s is not None).strip() for m in QUOTES.finditer(p)]
    outside=QUOTES.sub(' ',p)
    if any(c in outside for c in '“”"「」‘’'):raise ValueError('문구의 따옴표를 확인하세요.')
    # Only treat quoted strings as literal fields when the user gives a list.
    literal=len(quotes)>=3 and bool(re.search('단계별|안내문|제목|각 단계|소제목|그대로|[|]',p))
    num=re.search(r'(\d+|두|세|네|다섯|여섯)\s*(?:단계|가지|항목|부분|장면|개(?:의)?(?:\s*(?:항목|부품|부분))?|steps?\b|parts?\b)',outside,re.I)
    n=len(quotes)-1 if literal else 4 if diagram(p) else 3
    if num:
        k=num[1];n=int(k) if k.isdigit() else ['','','두','세','네','다섯','여섯'].index(k)
        if literal and n!=len(quotes)-1:raise ValueError('요청한 단계 수와 직접 입력한 단계 수가 다릅니다.')
    if not 2<=n<=6:raise ValueError('한 장에 2~6개 항목으로 나눠 주세요.')
    return n,quotes,literal
def grammar(keys):
    # Keep each field short. The model completes values, not the layout or keys.
    pattern=[]
    for i,key in enumerate(keys):
        prefix=('{' if not i else ', ')+'"'+key+'": "'
        kind='term' if key.startswith('part') else 'picture' if key.startswith(('scene','outline')) else 'body' if key.startswith('detail') else 'heading' if key!='title' else 'title'
        pattern.extend((json.dumps(prefix),kind,json.dumps('"')))
    rules=['root ::= '+' '.join(pattern)+' "}"']
    rules.extend([r'letter ::= [가-힣a-zA-Z0-9]',r'word ::= [가-힣a-zA-Z0-9 .,!?()/%·+-]',
                  'title ::= letter word{1,17}','heading ::= letter word{1,10}',
                  'body ::= letter word{4,47}',r"picture ::= [A-Za-z] [a-zA-Z0-9 ,.'-]{9,114}"])
    if any(k.startswith('part') for k in keys):rules.append('term ::= [A-Za-z] [a-zA-Z0-9 -]{1,37}')
    return '\n'.join(rules)
def ask(p,n,stop,full):
    if q.missing(['q3']):raise FileNotFoundError('engine 폴더에 Qwen3 4B 모델이 필요합니다.')
    if min(q.memory())<1.72:raise MemoryError('안내문을 작성할 여유 메모리가 부족합니다. 다른 앱을 닫아 주세요.')
    keys=['scene_topic']+[f'scene_fact{i}' for i in range(1,n+1)]+['title']+[f'{k}{i}' for i in range(1,n+1) for k in ('heading','detail')]+[f'scene{i}' for i in range(1,(n if full else 1)+1)]
    system=f"""You teach beginners. Write an accurate illustrated guide answering the user. Output JSON.
scene_topic: translate the user's actual question to English.
scene_fact1 through scene_fact{n}: answer it in English with {n} distinct facts or steps in order, at most 12 words each.
Then translate your answer into Korean for the title, headings and details. Use no numbering or emoji.
title: natural Korean title, max 16 characters.
heading: distinct Korean name of each step or concept, max 10 characters.
detail: one specific fact or action in Korean per heading, max 40 characters. Use textbook Korean. Do not invent numbers.
scene: English visual prompt, 10-16 words. {'One different scene for each corresponding step.' if full else 'One representative illustration for the topic.'} Start with the full, unambiguous name of the object including its domain. Specify its visible parts, shape, setting and physical action. Describe a single still moment, no lettering or explanations. /no_think"""
    if structural(p) and '화살표' not in p:
        system=system.replace(' /no_think','')+"""
This is a structure diagram, not instructions for using the item. Keep the subject in the Korean title. Each heading names one distinct component in Korean. Each detail tells what this component does or where it is located. Use standard terms familiar to students. For a physical subject describe an opened cutaway of the whole object showing these parts in place, not an exterior view. /no_think"""
    return complete(p,system,keys,stop,190+150*n)

def complete(p,system,keys,stop,budget):
    t='<|im_start|>system\n'+system+'<|im_end|>\n<|im_start|>user\n'+p.replace('<|','')+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
    args=[q.RUNTIME/'vl'/'llama-completion.exe','-no-cnv','--no-display-prompt','-p',t,'-m',q.name('q3'),'--offline','-ngl',0,'--no-warmup','--no-escape','--temp',0,'-c',2048,'-b',64,'-ub',32,'-t',5,'-n',budget,'--grammar',grammar(keys)]
    args+=['--no-repack','--device','none','-fa','on','-ctk','q8_0','-ctv','q8_0']
    obj=q.parse(q.run(args,stop,720),dict.fromkeys(keys,str))
    return {key:clean(obj[key]) for key in keys}
def translate_scene(text,stop):
    if text.isascii() and re.search('[A-Za-z]',text):return text
    if q.missing(['q3']):raise FileNotFoundError('그림 설명을 번역하려면 Qwen3 모델이 필요합니다. 영어로 입력할 수도 있습니다.')
    if min(q.memory())<1.72:raise MemoryError('장면 번역용 메모리가 부족합니다. 다른 앱을 닫고 다시 시도하세요.')
    return complete(text,'Translate this image request to one short visual prompt in English. Preserve the subject, attributes, location, style and action. JSON scene only, at most 16 words. /no_think',['scene'],stop,110)['scene']
def plan(p,stop,full=False):
    full=full or diagram(p)
    n,quotes,literal=request_info(p)
    for attempt in range(2):
        q.guard(stop)
        try:
            data=ask(p+('\n본문 detail은 꼭 한국어로 써 주세요. 영어는 scene에만 씁니다.' if attempt else ''),n,stop,full)
            values=[data['title']]
            if literal or (len(quotes)==1 and re.search('제목|타이틀|라는 이름',p)):values[0]=quotes[0]
            scenes=[]
            for i in range(1,n+1):
                if full or i==1:
                    scene=data[f'scene{i}']
                    if len(re.findall('[a-zA-Z]+',scene))<3 or len(scene)>250 or scene.casefold() in [v.casefold() for v in scenes]:raise ValueError('개별 삽화 설명이 충분하지 않습니다.')
                    scenes.append(scene)
                a,b=data[f'heading{i}'],data[f'detail{i}']
                if literal:a,_,b=quotes[i].partition('|')
                elif not re.search('[가-힣]{2}',b) or b.endswith(('-다.','기요.')):raise ValueError('한국어 설명을 다시 작성해야 합니다.')
                if not a or not (b or literal):raise ValueError('문장 일부가 비었습니다.')
                values.extend((a.strip(),b.strip()))
            if not values[0] or max(map(len,values))>120:raise ValueError('문장이 너무 깁니다. 항목을 줄여 주세요.')
            if not literal and len(set(values[1::2]))!=n:raise ValueError('소제목이 반복되었습니다.')
            return values,scenes,[data.get(f'scene_fact{i}','') for i in range(1,n+1)]
        except ValueError:
            if attempt:raise
def direction(scene,p):
    style='clean colorful gouache illustration, soft daylight, simple background'
    if structural(p):style='detailed technical cutaway illustration, assembled interior, white background'
    if re.search('실사|사진처럼|실제 사진|photo',p,re.I):style='realistic editorial photograph, natural daylight'
    elif re.search('수채화|watercolor',p,re.I):style='soft watercolor illustration on paper'
    elif re.search('만화|카툰|cartoon',p,re.I):style='bold cel shaded cartoon illustration'
    return f'{scene}, {style}, centered composition, no text, no labels, no watermark'

def revision(item,scenes):
    """Rebuild a bounded cache from the displayed guide, even after a failed new request."""
    seed=item['seed']
    scenes=[clean(s) for s in scenes]
    if len(scenes)!=len(item['scenes']) or any(not re.fullmatch(r"[A-Za-z][A-Za-z0-9 ,.'()-]{3,239}",s) for s in scenes):
        raise ValueError('각 삽화 설명을 영어로 4~240자 이내로 적어 주세요.')
    if scenes==item['scenes']:raise ValueError('다시 그릴 삽화의 설명을 바꿔 주세요.')
    images={(seed,i,direction(scene,item['prompt'])):(item['pictures'][i],item['backends'][i])
            for i,scene in enumerate(scenes) if scene==item['scenes'][i]}
    anchors={i:v for i,v in item.get('anchors',{}).items() if scenes[i]==item['scenes'][i]}
    return dict(prompt=(item['prompt'],len(scenes)>1),values=list(item['guide']),scenes=scenes,anchors=anchors,
                facts=list(item['facts']),images=images)

NAVY='#102f40'; TEAL='#007461'; MINT='#ccf3df'; ORANGE='#ffb473'
@lru_cache(54)
def font(size,bold):
    r=next(t for t in fonts.catalog() if t['name'].startswith('Noto Sans KR'))
    f=ImageFont.truetype(r['path'],size,layout_engine=ImageFont.Layout.BASIC)
    f.set_variation_by_axes([760 if bold else 470])
    return f
def lines(d,s,w,h,maxsize,bold,limit):
    r=next(t for t in fonts.catalog() if t['name'].startswith('Noto Sans KR'))
    if not s or len(s)>120 or any(not fonts.covers(r,ch) or ord(ch)<32 for ch in s):
        raise ValueError('안내문에 표시할 수 없는 글자나 빈칸이 있습니다. 문구를 확인하세요.')
    for size in range(maxsize,21,-2):
        f=font(size,bold)
        rows=['']
        for word in s.split(' '):
            t=(rows[-1]+' '+word) if rows[-1] else word
            if f.getlength(t)<=w:rows[-1]=t
            else:rows.append(word)
        if len(rows)>limit or max(f.getlength(x) for x in rows)>w:continue
        bounds=[d.textbbox((0,0),x,font=f) for x in rows]
        if max(b[2]-b[0] for b in bounds)>w:continue
        hh=max(b[3]-b[1] for b in bounds)
        if hh+int(size*1.35)*(len(rows)-1)<=h:return f,rows,bounds,hh
    raise ValueError('안내문이 너무 깁니다. 제목이나 설명을 줄여 주세요.')
def svg(item):
    import io,base64
    from xml.sax.saxutils import escape
    stream=io.BytesIO()
    image=Image.fromarray(item['plain'])
    image.save(stream,'PNG')
    w,h=image.size
    data=base64.b64encode(stream.getvalue()).decode('ascii')
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
           f'<image width="{w}" height="{h}" href="data:image/png;base64,{data}"/>']
    if item.get('arrows'):
        import diagram29
        parts.extend(diagram29.svg_arrows(item['arrows']))
    for x,y,s,sz,length,c in item['layers']:
        weight=480 if c=='#334d5c' else 750
        parts.append(f'<text x="{x}" y="{y}" font-family="Noto Sans KR, Malgun Gothic, sans-serif" font-size="{sz}" font-weight="{weight}" textLength="{length}" lengthAdjust="spacingAndGlyphs" fill="{c}" xml:space="preserve">{escape(s)}</text>')
    return ('\n'.join(parts)+'</svg>').encode('utf8')


def draw(values,aspect,source,prompt,pictures,scenes,backends,anchors=None):
    n=(len(values)-1)//2
    if not 2<=n<=6 or len(values)!=2*n+1 or len(pictures) not in (1,n):raise ValueError('항목 수와 삽화 수를 확인하세요.')
    W,H={'정사각형':(1536,1536),'가로':(1920,1280),'세로':(1280,1920)}[aspect]
    margin=round(W*.056)
    accent=('#205cb5' if '파란' in prompt else TEAL)
    paper=Image.new('RGB',(W,H),'#fffefb')
    d=ImageDraw.Draw(paper)
    labels=[]
    def put(s,x,y,w,h,sz,bold,col,limit=1):
        f,rows,bb,hh=lines(d,s,w,h,sz,bold,limit)
        gap=int(f.size*1.35)
        for j,(line,b) in enumerate(zip(rows,bb)):
            labels.append(((round(x-b[0]),round(y-(hh+(len(rows)-1)*gap)/2+j*gap-b[1])),line,f,col))
    def visual(i,x,y,size):
        im=Image.fromarray(pictures[i])
        size=int(size)
        mask=Image.new('L',(size,size))
        ImageDraw.Draw(mask).rounded_rectangle((0,0,size-1,size-1),radius=round(size*.055),fill=255)
        paper.paste(im.resize((size,size),Image.Resampling.LANCZOS),(round(x),round(y)),mask)
    top=int(H*.17)
    heading=max(74,min(100,int(.071*W)))
    single=len(pictures)==1
    portrait=W<H
    if single and portrait:
        side=W*.464
        top=int(side+1.7*margin)
        visual(0,W-margin-side,margin*.8,side)
        put(values[0],margin,top*.5,W-side-margin*2.5,side*.92,88,True,NAVY,4)
    else:
        put(values[0],margin,top*.53,W-2*margin,top*.74,heading,True,NAVY,2)
    d.rectangle((margin,top-5,W-margin,top),accent)
    gap=round(W*.028)
    # Wide sheets use a gallery. Tall sheets and longer explanations use rows.
    columns=(n if n<=3 and W>=H and (n==3 or W>H) else
             2 if n==4 and W<=H else 3 if n>=5 and W>H else 1)
    rows=(n+columns-1)//columns
    cw=(W-2*margin-gap*(columns-1))/columns
    rh=(H-top-H*.028)/rows
    if single:
        y0=top+H*.04
        span=H-y0-H*.055
        left=margin
        if not portrait:
            side=min(span,(W-margin*2)*.455)
            left+=side+gap*1.25
            span=min(span,max(side,n*178))
            y0+=(H-y0-margin-span)/2
            visual(0,margin,y0+(span-side)/2,side)
        width=W-margin-left
        rh=span/n
    for i,(title,body) in enumerate(zip(values[1::2],values[2::2])):
        if not title.strip():raise ValueError('각 항목에 제목이 필요합니다.')
        if single:
            y=y0+i*rh
            if i:d.line((left,y,W-margin,y),'#c7ded9',3)
            sz=min(58,int(rh*.241))
            numw=round(sz*1.66)
            cy=y+rh*(.254 if body else .5)
            put(str(i+1).zfill(2),left,cy,numw,rh*.28,sz,True,accent)
            put(title,left+numw,cy,width-numw,rh*.28,sz,True,NAVY)
            if body:put(body,left,y+rh*.644,width,rh*.477,min(42,int(rh*.183)),False,'#334d5c',4)
            continue
        iy,ix=divmod(i,columns)
        offset=(columns-(n%columns))*(cw+gap)/2 if iy==rows-1 and n%columns else 0
        x=margin+ix*(cw+gap)+offset
        y=top+rh*iy
        if columns>1:
            side=min(cw,rh*.555)
            cy=y+rh*.062
            visual(i,x+(cw-side)/2,cy,side)
            bottom=cy+side
            pad=rh*.05
            available=rh-(bottom-y)-pad
            label_sz=int(min(52,cw*.115,available*.21))
            numw=round(label_sz*1.65)
            mid=bottom+pad+available*.115
            put(str(i+1).zfill(2),x,mid,numw,available*.23,label_sz,True,accent)
            put(title,x+numw,mid,cw-numw,available*.23,label_sz,True,NAVY,1)
            if body:put(body,x,bottom+pad+available*.555,cw,available*.58,min(40,int(available*.18)),False,'#334d5c',5)
        else:
            if iy:d.line((margin,y,W-margin,y),'#d8e4df',3)
            side=min(cw*.36,rh*.84)
            visual(i,x,y+(rh-side)/2,side)
            left=x+side+gap*1.4
            width=W-margin-left
            sz=int(min(62,rh*.184))
            numw=round(sz*1.67)
            cy=y+rh*(.334 if body else .5)
            put(str(i+1).zfill(2),left,cy,numw,rh*.28,sz,True,accent)
            put(title,left+numw,cy,width-numw,rh*.27,sz,True,NAVY)
            if body:put(body,left,y+rh*.64,width,rh*.37,min(43,int(rh*.143)),False,'#334d5c',4)
    final=paper.copy()
    d=ImageDraw.Draw(final)
    for pos,s,f,c in labels:d.text(pos,s,font=f,fill=c)
    return dict(pic=np.asarray(final),plain=np.asarray(paper),guide=list(values),aspect=aspect,source=source,
        scenes=scenes,pictures=pictures,backends=backends,
        layers=[(x,y+f.getmetrics()[0],s,f.size,f.getlength(s),c) for (x,y),s,f,c in labels],
        engine=f'{source} · 삽화 {len(pictures)}장 · '+', '.join(dict.fromkeys(backends))+'\n내용과 그림이 맞는지 확인해 주세요.')
def wait_memory(stop,update,progress,need,seconds=40):
    # Windows may not reclaim the previous model's allocations immediately.
    for left in range(seconds,0,-1):
        q.guard(stop)
        free,commit=q.memory()
        if free>=need[0] and commit>=need[1]:return
        update(progress,f'메모리 대기 · 남은 대기 시간 {left}초 · 사용 가능 {free:.1f} GiB / 할당 여유 {commit:.1f} GiB')
        if stop.wait(1):q.guard(stop)

def create(p,seed,aspect,stop,update,cache=None,full=False):
    import mix26
    q.guard(stop)
    if diagram(p):
        import unified31
        return unified31.create(p,seed,aspect,stop,update,cache,full)
    parts=False
    full=full or parts
    if cache is None:cache={}
    if cache.get('prompt')!=(p,full):
        wait_memory(stop,update,5,(1.8,2.65))
        update(6,'Qwen3 · 구성 요소와 역할 정리' if parts else 'Qwen3 · 주제 분석과 삽화 구상')
        values,scenes,facts=plan(p,stop,full)
        cache.clear()
        cache.update(prompt=(p,full),values=values,scenes=scenes,facts=facts,images={})
    values,scenes=cache['values'],cache['scenes']
    n=len(scenes)
    pictures=[];models=[]
    # Check the type layout before paying for n image generations.
    draw(values,aspect,'Qwen3',p,[np.zeros((1,1,3),'u1')]*n,scenes,[])
    for i,scene in enumerate(scenes):
        q.guard(stop)
        progress=20+int(i*74/n)
        focus=values[2*i+1] if full else values[0]
        update(progress,('구성 요소' if parts else '삽화')+f' {i+1}/{n} · '+focus)
        desc=direction(scene,p)
        key=(seed,i,desc)
        if key not in cache['images']:
            def status(_,s):update(progress+1,f'삽화 {i+1}/{n} · '+s.split(' · ')[0].strip()+' · '+focus)
            wait_memory(stop,update,progress,(1.3,2.4))
            try:
                a,label=mix26.background(desc,(seed+i)%2147483648,stop,status,**({'component':True} if parts else {}))
            except MemoryError as exc:
                raise MemoryError('삽화 메모리 부족 · 다른 앱을 닫고 같은 요청으로 다시 누르면 이어서 그립니다.') from exc
            q.guard(stop)
            # Keep just the current set so a stopped run can continue.
            cache['images']={k:v for k,v in cache['images'].items() if k[0]==seed}
            from ink32 import clean
            cache['images'][key]=(clean(a)[0],label)
        a,label=cache['images'][key]
        pictures.append(a);models.append(label)
    update(95,'한글 제목과 설명 배치')
    result=draw(values,aspect,'Qwen3 초안',p,pictures,scenes,models,cache.get('anchors'))
    result['facts']=cache['facts']
    update(99,'삽화와 글자 레이어 확인')
    return result

