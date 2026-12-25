"""Separate literal copy from instructions before choosing the drawing engine."""
import re,unicodedata
from caption23 import QUOTES
import qwen as q
LABEL=re.compile(r'(?:(?:exact\s+)?(?:(?:korean|english)\s+)?text\s+(?:on|for)\s+)?(?:\bline\s*(\d+)|\b(first|second|third|fourth)\s+line|(\d+|첫|두\s*번째|두|세\s*번째|셋째|둘째|첫째|세|네\s*번째|네)\s*줄(?:에(?:는)?|은|는)?|(?<![가-힣])(?:부제목|부제|제목|title|subtitle)(?=\s*[:：]))\s*(?:\(([^)\n]+)\))?\s*(?:[:：=]\s*|(?=[“"「])|(?<=[는에은])\s*)',re.I)
FLAT=r'메뉴\s*판|메뉴표|가격표|시간표|명함|포스터|안내판|간판|현수막|표지판|문구만|글[씨자]만|텍스트만|타이포|배경|바탕|메뉴\b|(?:menu|price list|poster|sign|billboard|business card|typography|background|canvas|text.only)\b'
PLAIN=r'배경\s*(?:은|는|이|을)?\s*(?:없이|없이|빼|없게|그리지|생략)|(?:문구|글씨|글자|텍스트)\s*만|(?:흰|하얀|검은|까만|검정|하양|단색|파란|빨간|노란|녹색|흰색|검은색|검정색|화이트|초록색)\s*(?:배경|바탕|종이)|\b(?:no background|without (?:a )?background|just text|text.only|plain background|(?:solid|plain|white|black|blue|green|red|yellow) (?:background|canvas|paper))\b'
SCENE=r'거리|골목|상가|풍경|건물|매장|실내|인테리어|걸려|걸린|벽에|벽면|설치된|붙은|찍은|테이블|배경으로|옆에|위에 놓|달린|들고|상점가|\b(?:street|storefront|interior|facade|exterior|hanging|mounted|on (?:a |the )?(?:wall|table)|cityscape|landscape|holding|outside|inside|with (?:a |an )?(?:photo|illustration|image) of)\b'
OBJECT=r'컵|잔에|병에|병의|물병|텀블러|공에|그릇|원형|곡면|아치형|구체|티셔츠|표면|원통|차량|가방|모자|네온|양각|음각|나무판|\b(?:mug|cup|bottle|ball|sphere|shirt|cylindrical|neon|arched|round|curved|embossed)\b'
TYPE=r'정면|평면|단색|흰색|흰 |하얀|심플|미니멀|글씨|글자|고딕|명조|서체|폰트|중앙 정렬|\b(?:flat|front.facing|white|black|typography|minimal(?:ist)?|centered|sans.serif|plain|no shadows?|no perspective)\b'
def has(pattern,s):return bool(re.search(pattern,s,re.I))
def literal(m):return next(x for x in m.groups() if x is not None).strip().replace('\\n','\n')
def tidy(s):
    return re.sub(r'(?i)(?:[.。]\s*|\n|[,;]\s*)(?:render no|no other|do not|nothing else|only these|no additional|use (?:only |a )?|(?:다른|그 외|나머지|추가)\s*(?:글|문|텍스트)).*$', '',s.strip(),flags=re.S).strip()
def lines(text):
    found=list(LABEL.finditer(text))
    if not found:return None
    vals=[];labels=[]
    for j,m in enumerate(found):
        end=found[j+1].start() if j+1<len(found) else len(text)
        v=tidy(text[m.end():end])
        quoted=QUOTES.match(v)
        if quoted:v=literal(quoted)
        else:
            if j+1<len(found):v=v.rstrip(' \n.,;。')
            v=re.sub(r'\s*(?:이?라고\s*)?(?:써|적어|넣어|작성해)\s*줘[.!]?$','',v).strip()
        if not v:return None
        vals.append(v);labels.append(m[4] or '')
    return text[:found[0].start()].strip(),vals,labels

def simple(p,photo=False):
    """High confidence no-quote cases. Avoid paraphrasing content or names."""
    if QUOTES.search(p):return QUOTES.sub(' ',p),[literal(m) for m in QUOTES.finditer(p)],None
    if any(c in p for c in '“”"「」'):return None
    def emit(before,value,after=''):
        value=tidy(value)
        parts=[value]
        if has('간판|상가|상점|가게|signs',before):
            parts=[a.strip() for a in re.split('[,，、]',value) if a.strip()]
        return (before+' '+after).strip(),parts,None
    m=re.search(r'(?:문구|글자|글씨|텍스트|내용|caption|(?:exact (?:korean )?)?text|wording)\s*[:：=]\s*(.+)',p,re.I|re.S)
    if m:return emit(p[:m.start()],m[1])
    m=re.search(r'(?:메뉴판|가격표|안내판|간판|포스터|menu(?: board)?|sign|poster)\s*[:：]\s*(.+)',p,re.I|re.S)
    if m:return emit(p[:m.start(1)],m[1])
    m=re.search(r'\b(?:reading|saying|that reads|with the (?:text|words?|phrase)|labelled|labeled|written on it\s*:)\s+(.+)',p,re.I)
    if m:return emit(p[:m.start()],m[1])
    m=re.search(r'\b(?:print|write|put|display|render)\s+(.+?)\s+(on(?:to)?\s+.+)$',p,re.I)
    if m:return emit(m[2],m[1])
    m=re.search(r'(?:에(?:는|다(?:가)?)?|마다|위에|배경으로|바탕으로)\s+(?:(?:문구|글자|글씨|텍스트)(?:로|를|는|은)?\s+)?(.+?)(?:이?라고|이라는\s*글자|라는\s*글자|(?=\s*(?:이|가)?\s*(?:적혀|쓰여|써져|적힌|쓰인))|(?=\s+(?:써|적어|넣어|새겨|인쇄|표시)))',p)
    if m:
        v=m[1].strip()
        if '에 ' in v and has(r'간판에 |컵에 |상단에 |아래에 |표면에 ',v):
            n=v.rfind('에 ');return emit(p[:m.start(1)+n+1],v[n+2:],p[m.end():])
        v=re.sub('^(?:크게|작게|굵게|검은색으로|하얀색으로|흰색으로|빨간색으로|가운데에|가운데|정중앙에)\\s+','',v)
        return emit(p[:m.start(1)],v,p[m.end():])
    m=re.match(r'(.+?)(?:이?라고|이라는\s*글자|라는\s*글자)\s*(.+)',p)
    if m:return emit(m[2],m[1])
    m=re.search(r'(?:이름|상호|문구|텍스트)(?:은|는)\s+(.+?)(?:이야|입니다|라고|으로 해|로 해|이다|[.。]\s+|$)',p)
    if m:return emit(p[:m.start()],m[1],p[m.end():])
    if '\n' in p and has(FLAT,p.splitlines()[0]):
        header,rest=p.split('\n',1)
        return header,rest.strip().splitlines(),None
    m=re.match(r'(.*?(?:배경|바탕|간판|컵|메뉴판|상단|하단|표지판|포스터|현수막|팻말|표면|물병|그릇)에(?:는)?)[ \t]+(.+)$',p)
    if m and not has(r'그려|그림|사진|올려|있(?:는|다|음)|위에|만들|찍어|보여|위치|얹|풍경|뒷모습|옆에|모습|글자 없이|보이는|적혀|말고|부탁',m[2]):
        v=re.sub(r'\s+(?:글자|글씨|문구|텍스트)만[.!]?$', '',m[2])
        if not has(r'글자|글씨|문구|텍스트',v):return emit(m[1],v)
    if photo and not has(r'그려|생성|부품|찾아|구조|사진에|설명|넣어|새겨|써줘|적어|인쇄|write|print|draw|make |add ',p):
        return '표면에', [p],None
    return None

def plain(scene,numbered=False):
    s=scene.strip()
    if has(OBJECT,s):return False
    if has(SCENE,s) and not has('배경\\s*없이|no background',s):return False
    if has(PLAIN,s):return True
    if not s or has('메뉴\\s*판|가격표|명함|menu board|price list|business card',s):return True
    return numbered or (has(FLAT,s) and has(TYPE,s)) or has('^\\s*(?:글자|글씨|문구|텍스트|text|caption|타이포그래피|typography)\\s*$',s)

def infer(p,stop):
    """The local model proposes an exact span. Never print invented text."""
    import planner31
    small=planner31.has_tiny()
    if not small and q.missing(['q3']):return
    if min(q.memory())<(.95 if small else 2.2):return
    system=('Find the exact continuous substring to be printed in the picture. Copy it verbatim from the user, preserving language, spelling and case. Exclude location, particles, styling and directions. If no explicit text use an empty string. Choose flat for a plain design without a scene, object for printing on a physical surface. Return JSON. /no_think')
    system+='\nExample input: 컵 앞쪽 글씨로 하늘 정원 부탁해\nOutput: {"copy": "하늘 정원", "layout": "object"}\nExample input: Print the name Spring Lane on a plain background\nOutput: {"copy": "Spring Lane", "layout": "flat"}'
    msg='<|im_start|>system\n'+system+'<|im_end|>\n<|im_start|>user\n'+p.replace('<|','')+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
    grammar=r'root ::= "{\"copy\": \"" [^"\\\n{}]* "\", \"layout\": \"" ("flat" | "object") "\"}"'
    args=[q.RUNTIME/'vl'/'llama-completion.exe','-no-cnv','--no-display-prompt','-p',msg,'-m',planner31.TINY if small else q.name('q3'),'--offline','-ngl',0,'--no-warmup','--no-escape','--temp',0,'-c',2048,'-b',128,'-ub',32,'-t',5,'-n',180,'--grammar',grammar,'--no-repack','--device','none','-fa','on']
    try:
        result=q.parse(q.run(args,stop,150),dict(copy=str,layout=str))
    except InterruptedError:raise
    except (ValueError,RuntimeError,MemoryError,OSError):return
    value=result['copy'].strip()
    if value and value in p and value!=p and not has(r'써줘|부탁해|그려줘|넣어줘|표시해|글자만|글씨로',value):
        return p.replace(value,' ',1),[value],None,result['layout']=='flat'

def plan(text,photo,mixed,stop,update):
    text=unicodedata.normalize('NFC',text.strip())
    # Treat a pasted paragraph as one label, including its manual line breaks.
    literal_block=re.match(r'(?is)^([^\n]*?(?:문구|글씨|글자|텍스트|내용|caption|text)\s*[:：]\s*)(.+)$',text)
    if literal_block and (photo or has(OBJECT+'|간판|현수막|표지판',literal_block[1])) and not QUOTES.search(text):
        return literal_block[1].split(':')[0].split('：')[0]+' 「'+literal_block[2].strip()+'」',None
    data=lines(text)
    if not data and '\n' in text and not QUOTES.search(text):
        head,body=text.split('\n',1)
        if has(r'(?:컵|물병|텀블러|병|공|표면|간판|상자|라벨|물체|사진|셔츠|모자|종이|판)에(?:는)?\s*(?:적어\s*줘|넣어\s*줘|인쇄|써\s*줘)?\s*[:：]?\s*$',head):
            return head+' 「'+body.strip()+'」',None
        if photo and not has(r'간판|거리|표면에|넣어|써줘|인쇄|적어|write|print',head):
            return '표면에 「'+text+'」',None
    numbered=bool(data)
    if not data and photo and len(text)>80 and not QUOTES.search(text) and not has(r'(?:에|에는|마다)\s+.*(?:적어|쓰인|써\s*줘|적혀|인쇄|새겨|넣어)|(?:^|\s)(?:put|write|print)\s+|(?:^|\s)(?:간판|컵|표면|물체|물병|상자|사진)에',text):
        return '표면에 「'+text+'」',None
    if not data:data=simple(text,photo)
    force=False
    if not data and (photo or has(r'문구|글씨|텍스트|글자|써\s*줘|적어\s*줘|새겨\s*줘|\b(?:inscription|lettering|caption|reads|spell|write|print)\b',text)) and not has(r'글[자씨]\s*(?:없이|빼|없게)|no (?:text|letters)|["“”「」]',text):
        if mixed:
            update(4,'입력한 문장에서 인쇄할 문구 찾기')
            ans=infer(text,stop)
            if ans:data=ans[:3];force=ans[3]
    if not data:return text,None
    scene,values,styles=data
    if not values:return text,None
    if not scene and QUOTES.search(text) and not numbered:
        import poster28
        if poster28.intent(text):return text,None
    if not photo and (plain(scene,numbered) or (force and not has(OBJECT+'|'+SCENE,scene))):
        return text,dict(scene=scene,values=values,styles=styles or ['']*len(values))
    if numbered and (photo or has(OBJECT+'|간판|현수막|표지판',scene)):
        return scene+' 「'+'\n'.join(values)+'」',None
    if QUOTES.search(text) and not numbered:return text,None
    return scene+' '+' '.join('「'+v+'」' for v in values),None
