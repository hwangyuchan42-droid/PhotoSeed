"""Local shape matching and verified per-glyph font selection."""
import json,unicodedata,hashlib,math,re,bisect
from functools import lru_cache
from pathlib import Path
import numpy as np
import cv2 as cv
from PIL import Image,ImageFont,ImageDraw,ImageColor
import qwen
FOLDER=qwen.ROOT/'Fonts24'
def normalized(s):
    s=unicodedata.normalize('NFC',s.replace('\r\n','\n'))
    s=s.replace('\t','    ').replace('\r','\n')
    if not s.strip():raise ValueError('인쇄할 글자를 입력하세요.')
    for ch in s:
        if ch in ' \n':continue
        if unicodedata.category(ch)[0] in 'CMZ' or unicodedata.bidirectional(ch) in ('AL','R','AN') or not (ord(ch)<0x300 or 0x1100<=ord(ch)<=0x11ff or 0x2000<=ord(ch)<0x2600 or 0x3000<=ord(ch)<=0xd7a3 or 0xff00<=ord(ch)<0xffef):
            raise ValueError(f'정확하게 표시하기 어려운 문자 U+{ord(ch):04X}입니다. 한글이나 영문으로 바꿔 주세요.')
    return s
@lru_cache(maxsize=1)
def catalog():
    items=[]
    for name in sorted(FOLDER.glob('*/info.json')):
        r=json.loads(name.read_text('utf8'))
        if Path(r['file']).name!=r['file']:continue
        p=name.parent/r['file']
        if not p.is_file():continue
        r['path']=str(p)
        r['starts']=[a for a,b in r['ranges']]
        items.append(r)
    if not items:raise ValueError('engine 폴더에 Fonts24 글꼴 자료가 필요합니다.')
    return items
def covers(r,ch):
    k=ord(ch);i=bisect.bisect_right(r['starts'],k)-1
    return i>=0 and k<=r['ranges'][i][1]
@lru_cache(72)
def face(idx):
    r=catalog()[idx]
    with open(r['path'],'rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=r['sha']:raise ValueError('글꼴 파일이 손상됐습니다. '+r['family'])
    font=ImageFont.truetype(r['path'],96,layout_engine=ImageFont.Layout.BASIC)
    try:
        axes=font.get_variation_axes()
        if axes:font.set_variation_by_axes([min(a['maximum'],max(a['minimum'],520)) if b'weight' in a['name'].lower() else a['default'] for a in axes])
    except (OSError,ValueError):pass
    return font
@lru_cache(3072)
def glyph(idx,ch):
    f=face(idx)
    a,b,c,d=f.getbbox(ch,anchor='ls')
    im=Image.new('L',(max(4,c-a+8),max(4,d-b+8)))
    ImageDraw.Draw(im).text((4-a,4-b),ch,font=f,fill=255,anchor='ls')
    rect=im.getbbox()
    if rect is None:return None
    x,y,w,h=rect
    return np.asarray(im.crop(rect)),a-4+x,b-4+y,f.getlength(ch)
def descriptor(mask):
    a=cv.resize(mask,(48,48),interpolation=cv.INTER_AREA)
    a=(a>112).astype('u1')
    d=cv.distanceTransform(np.pad(a,1),cv.DIST_L2,3)[1:-1,1:-1]
    s=np.hstack([a.mean(),d.mean(),d.std(),np.percentile(d,95),np.mean(np.abs(np.diff(a.astype('f'),axis=0))),np.mean(np.abs(np.diff(a.astype('f'),axis=1))),mask.shape[1]/max(1,mask.shape[0])])
    return np.hstack((s,cv.resize(a.astype('f'),(6,6),interpolation=cv.INTER_AREA).ravel(),np.mean(a.reshape(8,6,8,6),axis=(0,1,3)),np.mean(a.reshape(8,6,8,6),axis=(1,2,3)))).astype('f')
def train():
    rng=np.random.default_rng(163)
    labels=[];vectors=[]
    for idx,r in enumerate(catalog()):
        for ch in 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz1234567890한글서울우리학교사랑봄날여름통해비행기카페커피차사진글자포토시드오늘의시작여행나무가게행복집':
            if not covers(r,ch):continue
            g=glyph(idx,ch)
            if g is None:continue
            for variant in (g[0],cv.GaussianBlur(g[0],(5,5),1.2)):
                vectors.append(descriptor(variant));labels.append(idx)
    X=np.stack(vectors)
    mu=X.mean(0);sd=X.std(0)+.0001;X=(X-mu)/sd
    A=rng.standard_normal((X.shape[1],384),dtype='f')*.15
    h=np.tanh(X@A)
    y=np.eye(len(catalog()),dtype='f')[labels]
    weights=np.linalg.solve(h.T@h+np.eye(h.shape[1],dtype='f')*2,h.T@y)
    assert np.isfinite(weights).all()
    np.savez(FOLDER/'FontMatch.npz',mu=mu,sd=sd,A=A,W=weights,names=[r['family'] for r in catalog()],samples=len(labels))
    print(len(labels),len(catalog()),sum(r['ko'] for r in catalog()))
@lru_cache(1)
def classifier():
    with np.load(FOLDER/'FontMatch.npz',allow_pickle=False) as d:
        if list(d['names'])!=[r['family'] for r in catalog()]:raise ValueError('글꼴 묶음과 분류 파일이 다릅니다.')
        return [d[k] for k in ('mu','sd','A','W')]
def choose(text,spec,roi,refs):
    items=catalog();mu,sd,A,W=classifier()
    chars=[ch for ch in text if ch not in ' \n']
    ko=any('\uac00'<=ch<='\ud7a3' for ch in chars)
    kind=spec.get('style')
    if not kind:
        kind='serif' if roi[:,:,0].mean()-roi[:,:,2].mean()>26 else 'sans'
    if kind=='neon':kind='sans'
    target=.36 if kind=='hand' else .44 if kind=='sans' else .32
    if '굵' in spec['info'] or 'bold' in spec['info']:target=.61
    info=spec['info'].lower().replace(' ','')
    alias={'나눔고딕':'nanumgothic','나눔명조':'nanummyeongjo','검은고딕':'blackhansans','주아':'jua','고운바탕':'gowunbatang','독도체':'dokdo','개구체':'gaegu','도현체':'dohyeon','노토산스':'notosanskr','나눔손글씨':'nanumpenscript'}
    preferred=next((f for n,f in alias.items() if n in info),None)
    rows=[]
    for k,ch in enumerate(chars):
        ref=refs[min(len(refs)-1,int((k+.5)*len(refs)/len(chars)))] if refs else None
        if ref is not None:
            v=descriptor(ref);prior=np.tanh((v-mu)/sd@A)@W
        row=np.full(len(items),-np.inf)
        for idx,r in enumerate(items):
            if not covers(r,ch):continue
            g=glyph(idx,ch)
            if g is None:continue
            a=g[0];ink=a.mean()/255
            score=(.53 if r['style']==kind else 0)+(.21 if r['ko']==ko else 0)-1.8*abs(ink-target)
            if ch.isalnum() and a.shape[0]<43:score-=.2
            if r['family'] in ('notosanskr','ibmplexsanskr','nanumgothic','gothica1','jua','dohyeon','inter','opensans','montserrat') and kind=='sans':score+=.27
            if r['family'] in ('notoserifkr','nanummyeongjo','gowunbatang','lora','merriweather') and kind=='serif':score+=.3
            if r['family'] in ('eastseadokdo','gugi','moiraione','blackandwhitepicture','dokdo','grandifloraone'):score-=.48
            if preferred==r['family'] or r['family'] in info:score+=5
            if spec.get('family_override')==r['family']:score+=15
            if ref is not None:
                diff=np.mean(np.abs(cv.resize(a,(24,24)).astype('f')-cv.resize(ref,(24,24))))/255
                score+=1.6*prior[idx]-2.2*diff-1.5*abs(ink-ref.mean()/255)
            row[idx]=score
        if not np.isfinite(row).any():raise ValueError(f'“{ch}” 글리프가 없습니다. 다른 문자로 바꿔 주세요.')
        rows.append(row)
    # Maximise the sum of per-letter scores with a penalty for style changes.
    dp=rows[0].copy();path=[]
    for row in rows[1:]:
        best=int(dp.argmax())
        prev=np.where(dp>=dp[best]-.66,np.arange(len(items)),best)
        dp=row+dp[prev]-.66*(prev!=np.arange(len(items)))
        path.append(prev)
    picked=[int(dp.argmax())]
    for prev in reversed(path):picked.append(int(prev[picked[-1]]))
    return picked[::-1]
if __name__=='__main__':train()
