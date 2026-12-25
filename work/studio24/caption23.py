"""Separate requested lettering from the image prompt. Infer a sign plane or quiet space."""
from pathlib import Path
import re,os,math
import cv2 as cv,numpy as np
from PIL import Image,ImageFont,ImageDraw
QUOTES=re.compile(r'''“([^”]+)”|"([^"]+)"|‘([^’]+)’|(?<!\w)'([^'\n]+)'(?!\w)|「([^」]+)」''')
def parse(request):
    values=[]
    def take(m):
        values.append(next(v.strip() for v in m.groups() if v is not None))
        return ' '
    scene=QUOTES.sub(take,request)
    if not values:
        m=re.search(r'(?:문구|글자|텍스트|제목|caption|text)\s*[:：]\s*(.+)$',request,re.I)
        if m:
            values=[m[1].strip()];scene=request[:m.start()]
        else:
            m=re.search(r'(?:간판에|현수막에|표지판에|상단에|하단에|가운데에|포스터에|위쪽에|아래쪽에)\s+(.{1,60}?)(?:이라고|라고)\s*(?:적|쓰|써|넣|새)',request)
            if not m:return request,None
            values=[m[1].strip()];scene=request[:m.start(1)]+' '+request[m.end(1):]
    text='\n'.join(values).replace('\\n','\n')
    if not text.strip() or len(text)>100 or len(text.splitlines())>4:raise ValueError('문구는 한 번에 100자, 네 줄까지 입력하세요.')
    info=scene.lower()
    sign=bool(re.search(r'간판|표지판|현수막|팻말|칠판|명판|빌보드|sign\b|signboard|billboard|shopfront|placard',info))
    pos=next((p for p,expr in [('top','위쪽|상단|맨 위|top'),('bottom','아래쪽|하단|맨 아래|bottom'),('middle','가운데|중앙|center|middle')] if re.search(expr,info)),None)
    style=next((p for p,expr in [('neon','네온|neon'),('serif','명조|바탕체|serif|고전|빈티지|우아|vintage'),('sans','고딕|현대|modern|굵게|bold|스포츠'),('hand','손글씨|필기체|handwriting|script')] if re.search(expr,info)),None)
    scene=re.sub(r'(?:이?라고|라는|글자[를가]?|문구[를가]?|텍스트[를가]?|[를을]?\s*적어\s*줘|써\s*줘|넣어\s*줘|글씨[를가]?|쓰인|적힌|쓰여진|[가이]?\s*쓰여\s*있는|\b(?:top title|title|text|saying|reading|reads|captioned|written|lettered)\b)', ' ',scene,flags=re.I)
    scene=scene.strip(' ,.;') or 'simple softly lit background'
    return scene,dict(text=text,sign=sign,pos=pos,style=style,info=info)
def reserve(scene,req):
    if not req:return scene
    pos=req['pos'] or 'top'
    desc='wide blank signboard, plain empty flat surface' if req['sign'] else 'clear empty space at the '+pos
    return (desc+', '+scene[:480]+', no lettering, no words, no watermark')
def surface(gray,spec):
    h,w=gray.shape
    target=dict(top=.17,bottom=.82,middle=.50).get(spec['pos'],.35)
    candidates=[]
    if spec['sign']:
        edges=cv.Canny(cv.GaussianBlur(gray,(5,5),1.3),32,105)
        for contour in cv.findContours(cv.morphologyEx(edges,cv.MORPH_CLOSE,np.ones((5,5),'u1')),cv.RETR_LIST,cv.CHAIN_APPROX_SIMPLE)[0]:
            if cv.contourArea(contour)<.021*h*w:continue
            poly=cv.approxPolyDP(contour,.032*cv.arcLength(contour,True),True).reshape(-1,2).astype('f')
            if len(poly)!=4 or not cv.isContourConvex(poly):continue
            x,y,a,b=cv.boundingRect(poly)
            if a<w*.24 or b<.068*h or a/b<1.45 or b>h*.52:continue
            left,right=np.split(poly[poly[:,0].argsort()],2)
            quad=np.array([*left[left[:,1].argsort()],*right[right[:,1].argsort()[::-1]]])[[0,3,2,1]]
            if not cv.isContourConvex(quad) or min(quad[2,1]-quad[1,1],quad[3,1]-quad[0,1])<.045*h:continue
            score=a*b/(w*h)-.11*abs((y+b*.5)/h-target)
            candidates.append((score,quad))
    if candidates:
        quad=max(candidates,key=lambda c:c[0])[1]
        return quad*.87+quad.mean(0)*.13,True
    height=min(.4,.165+.09*(len(spec['text'].splitlines())-1))
    cost=cv.magnitude(cv.Sobel(gray,cv.CV_32F,1,0),cv.Sobel(gray,cv.CV_32F,0,1))
    def score(y):
        return float(cost[int((y-height/2)*h):int((y+height/2)*h),w//9:8*w//9].mean())+abs(y-target)*(225 if spec['pos'] else 22)
    cy=min(np.linspace(height/2+.045,.955-height/2,31),key=score)
    y0,y1=(cy-height/2)*h,(cy+height/2)*h
    return np.float32([[.08*w,y0],[.92*w,y0],[.92*w,y1],[.08*w,y1]]),False
def inkfont(spec,roi):
    folder=Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'
    info=spec['info'];ko=bool(re.search('[가-힣ㄱ-ㅎㅏ-ㅣ]',spec['text']))
    st=spec['style']
    if not st:
        warmth=roi[:,:,0].mean()-roi[:,:,2].mean()
        st='serif' if warmth>18 and not spec['sign'] else 'sans'
    byname={'맑은 고딕':'malgun.ttf','나눔고딕':'NanumGothic.ttf','바탕체':'batang.ttc','굴림체':'gulim.ttc'}
    if not ko:byname.update({'impact':'impact.ttf','arial':'arialbd.ttf','georgia':'georgiab.ttf'})
    face=next((v for k,v in byname.items() if k in info),None)
    if face is None:
        face={'hand':'gulim.ttc' if ko else 'segoescb.ttf','serif':'HANBatangB.ttf' if ko else 'georgiab.ttf','sans':'malgunbd.ttf' if ko else 'arialbd.ttf','neon':'malgunbd.ttf' if ko else 'GOTHICB.TTF'}[st]
    if not (folder/face).is_file():face='malgunbd.ttf'
    return ImageFont.truetype(str(folder/face),128),st
def compose(src,spec):
    if spec is None:return src,''
    h,w=src.shape[:2]
    if min(h,w)<512:
        f=512/min(h,w);src=cv.resize(src,None,fx=f,fy=f,interpolation=cv.INTER_CUBIC);h,w=src.shape[:2]
    gray=cv.cvtColor(src,cv.COLOR_RGB2GRAY)
    quad,sign=surface(gray,spec)
    width=max(72,int(np.linalg.norm(quad[1]-quad[0])))
    height=max(28,int(np.linalg.norm(quad[3]-quad[0])))
    rect=np.float32([[0,0],[width-1,0],[width-1,height-1],[0,height-1]])
    T=cv.getPerspectiveTransform(quad,rect);inv=cv.getPerspectiveTransform(rect,quad)
    roi=cv.warpPerspective(src,T,(width,height))
    font,st=inkfont(spec,roi)
    lines=spec['text']
    pad=10
    test=ImageDraw.Draw(Image.new('L',(1,1)))
    l,t,r,b=test.multiline_textbbox((0,0),lines,font,align='center',spacing=20)
    mask=Image.new('L',(math.ceil(r-l+2*pad),math.ceil(b-t+2*pad)))
    ImageDraw.Draw(mask).multiline_text((pad-l,pad-t),lines,255,font=font,align='center',spacing=20)
    s=min(width/mask.width,height/mask.height)
    if s*128<11:raise ValueError('문구가 너무 깁니다. 줄바꿈을 넣거나 짧게 입력하세요.')
    small=cv.resize(np.asarray(mask),None,fx=s,fy=s,interpolation=cv.INTER_AREA)
    y,x=(height-small.shape[0])//2,(width-small.shape[1])//2
    plate=np.zeros((height,width),'u1');plate[y:y+small.shape[0],x:x+small.shape[1]]=small
    out=src.copy()
    # Only suppress likely old lettering inside a detected sign.
    if sign:
        g=cv.cvtColor(roi,cv.COLOR_RGB2GRAY)
        kernel=cv.getStructuringElement(cv.MORPH_RECT,(max(3,height//6),)*2)
        marks=np.maximum(cv.morphologyEx(g,cv.MORPH_BLACKHAT,kernel),cv.morphologyEx(g,cv.MORPH_TOPHAT,kernel))>42
        if .004<marks.mean()<.23:
            keep=cv.warpPerspective(cv.dilate(marks.astype('u1')*255,np.ones((3,3),'u1')),inv,(w,h))
            out=cv.inpaint(out,keep,3,cv.INPAINT_TELEA)
    alpha=cv.warpPerspective(plate,inv,(w,h)).astype('f')/255
    light=gray[alpha>.28].mean()<144
    color=np.float32([255,249,228] if light else [16,27,36])
    for word,val in [('흰 글',(255,255,255)),('흰색 글',(255,255,255)),('검은 글',(9,10,15)),('빨간 글',(235,51,36)),('white text',(255,255,255)),('black text',(5,8,10))]:
        if word in spec['info']:color=np.float32(val)
    blur=cv.GaussianBlur(alpha,(0,0),max(1,min(h,w)/260))
    halo=np.clip(blur*1.35,0,.8)[:,:,None]
    outline=10 if color.mean()>120 else 248
    if st=='neon':
        color=np.float32([247,255,255]);outline=np.float32([0,202,250])
        halo=np.clip(halo+cv.GaussianBlur(alpha,(0,0),6)[:,:,None],0,.95)
    out=out*(1-halo)+outline*halo
    out=out*(1-alpha[:,:,None])+color*alpha[:,:,None]
    note=('간판 원근' if sign else '여백')+' · '+font.getname()[0]+' · '+lines.replace('\n',' / ')
    return np.clip(np.rint(out),0,255).astype('u1'),note
