"""PS23: a compact caption encoder, conditional layout prior and learned RGB decoders."""
import numpy as np,cv2 as cv,re,hashlib,json
from pathlib import Path
K=48
H=2048
P=64*64*3
V=2048
C=192
B=128
WEIGHT='PS23_RGB.f16'
INDEX='PS23_Text.json'
PRIORS='PS23_Layout.npz'
EXAMPLES=['파란 하늘을 나는 비행기','푸른 들판 위의 얼룩말','해변의 서퍼와 파란 바다','접시 위에 놓인 피자','눈 덮인 산에서 스키 타는 사람','길 위의 빨간 버스','탁자 위의 꽃병','잔디밭의 강아지']
IGNORE=set('the this that there are with and into for from under its some one many several next other front has near two which being down sitting standing while have showing group another together seen their image picture photo taken very out these they like his her over top looks about than behind view looking having also side people who where against appears through around made three pair someone wearing holding standing different back each walking across large small little close lay laying lots full lot next only sits sit stands stand set shows what surrounded something just can background right left off shown both along'.split())
LEX={
'얼룩말':'zebra','강아지':'dog puppy','고양이':'cat','비행기':'airplane plane jet','공항':'airport','야구':'baseball','축구':'soccer','테니스':'tennis','농구':'basketball','자전거':'bicycle bike','오토바이':'motorcycle','기차':'train','철도':'railway train','트럭':'truck','버스':'bus','자동차':'car','승용차':'car','신호등':'traffic light','보트':'boat','요트':'boat sailboat','배가':'boat','스노보드':'snowboard','스키':'skiing skis','서퍼':'surfer','서핑':'surfing surfboard','파도':'waves','바닷가':'beach','해변':'beach','바다':'ocean sea','섬':'island','강물':'river','호수':'lake','폭포':'waterfall','숲':'forest trees','잔디':'grass','들판':'field grass','꽃병':'vase flowers','꽃':'flower','나무':'tree','구름':'clouds','하늘':'sky','눈 덮인':'snow','설산':'snow mountain','산에서':'mountain','산 위':'mountain','산과':'mountain','건물':'building','도심':'city street','도시':'city','거리':'street','길 위':'road','도로':'road','다리 위':'bridge','사막':'desert','공원':'park','코끼리':'elephant','기린':'giraffe','판다':'panda','곰':'bear','호랑이':'tiger','양떼':'sheep','젖소':'cow','새가':'bird','새 한':'bird','오리':'duck','당근':'carrot','피자':'pizza','접시':'plate','케이크':'cake','과일':'fruit','사과':'apple','바나나':'banana','오렌지':'orange','음식':'food','샌드위치':'sandwich','도넛':'donut','커피':'coffee','탁자':'table','테이블':'table','노트북':'laptop','컴퓨터':'computer','휴대폰':'phone','의자':'chair','침실':'bedroom','침대':'bed','부엌':'kitchen','주방':'kitchen','거실':'living room','소파':'couch','욕실':'bathroom','시계':'clock','우산':'umbrella','스케이트':'skateboard','여자':'woman','여성':'woman','남성':'man','남자':'man','사람':'person','아이':'child','소녀':'girl','소년':'boy','노을':'sunset','낮에':'day','밤에':'night','야경':'night city','빨간':'red','빨강':'red','붉은':'red','파란':'blue','푸른':'blue','초록':'green','녹색':'green','노란':'yellow','검은':'black','검정':'black','하얀':'white','흰색':'white','갈색':'brown','주황':'orange','분홍':'pink','보라색':'purple','개 한':'dog','말 한':'horse','소 한':'cow','양 한':'sheep','책상':'desk','열차':'train','도넛':'donut','벤치':'bench','교차로':'intersection'}
def translate(t):
    def replace(m):return ' '+LEX[m[0]]+' '
    return ' '.join(re.findall('[a-z]+',re.sub('|'.join(re.escape(k) for k in sorted(LEX,key=len,reverse=True)),replace,t.lower())))
def words(t):
    for w in re.findall('[a-z]+',t.lower()):
        if len(w)<3 or w in IGNORE:continue
        if w.endswith('ies') and len(w)>4:w=w[:-3]+'y'
        elif w.endswith(('sses','ches','xes','shes','buses')):w=w[:-2]
        elif w.endswith('s') and not w.endswith(('ss','us','is')) and len(w)>3:w=w[:-1]
        if w not in IGNORE:yield w
def vector(t,vocab,idf):
    ids=[vocab[w] for w in words(t) if w in vocab]
    a=np.bincount(ids,minlength=V).astype('f')**.6*idf
    return a/max(1e-7,np.linalg.norm(a))
def project():
    # Random Fourier hidden units are fixed and are excluded from the trained count.
    rng=np.random.default_rng(234567)
    return (rng.standard_normal((V,H),dtype='f')*1.18,rng.standard_normal((C,H),dtype='f')*.115,rng.uniform(0,6.283185,H).astype('f'))
def activate(lex,layout,bias):
    return np.cos(lex+layout+bias)
def read(root):
    root=Path(root)
    if not all((root/name).is_file() for name in (INDEX,WEIGHT,PRIORS)):raise ValueError('engine 폴더에 PS23 파일 3개가 모두 필요합니다.')
    m=json.loads((root/INDEX).read_text('utf8'))
    if m['version']!=23 or m['dims']!=[K,H,P] or (root/WEIGHT).stat().st_size!=K*H*P*2:raise ValueError('PS23 가중치를 확인하세요.')
    return m
def text_features(prompt,m):
    english=translate(prompt)
    vocab={w:i for i,w in enumerate(m['vocabulary'])}
    vec=vector(english,vocab,np.asarray(m['idf'],'f'))
    if not vec.any():raise ValueError('학습한 단어를 찾지 못했습니다. 다른 예시를 누르거나 영어 명사로 입력하세요.')
    actual=' '.join(dict.fromkeys(w for w in words(english) if w in vocab))
    return vec,actual
def sample(prompt,seed,root,stop=None,hint=None):
    root=Path(root);m=read(root);vec,actual=text_features(prompt,m)
    rng=np.random.default_rng(seed)
    if stop is not None and stop.is_set():raise InterruptedError('중단했습니다.')
    with np.load(root/PRIORS,allow_pickle=False) as prior:
        k=int((prior['topics']@vec).argmax())
        mean=prior[f'avg{k}'].astype('f')
        freq=prior[f'f{k}'].astype('f')
        mu=prior[f'm{k}'].astype('f')
        sd=prior[f's{k}'].astype('f')
        weights=prior[f'w{k}'].astype('f')
    score=freq@vec
    logits=(score-score.max())/max(.02,score.std()*.65)
    probs=np.exp(logits)*weights**.4
    i=rng.choice(len(probs),p=probs/probs.sum())
    z=mu[i]+.14*sd[i]*rng.standard_normal(C,dtype='f')
    if hint:hint(f'PS23  ·  {actual[:48]}  ·  64 × 64')
    if stop is not None and stop.is_set():raise InterruptedError('중단했습니다.')
    A,D,b=project()
    f=activate(vec@A,z@D,b)
    f[:C]=z*2.0
    # Decode all pixels from text and sampled visual features in bounded chunks.
    image=np.zeros(P,'f')
    with (root/WEIGHT).open('rb') as stream:
        stream.seek(k*H*P*2)
        for row in range(0,H,128):
            if stop is not None and stop.is_set():raise InterruptedError('중단했습니다.')
            w=cv.convertFp16(np.fromfile(stream,'<i2',128*P).reshape(128,P))
            for offset,value in m.get('corrections',{}).get(str(k),[]):
                if row*P<=offset<(row+128)*P:w.flat[offset-row*P]=value
            image+=cv.gemm(f[None,row:row+128],w,1,None,0)[0]
    if not np.isfinite(image).all():raise ValueError('PS23 생성 결과 오류')

    out=(image+mean).reshape(64,64,3)
    return np.clip(np.rint(out),0,255).astype('u1'),actual,k
