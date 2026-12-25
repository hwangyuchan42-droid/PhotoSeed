"""Measure the selected glyphs, balance paragraphs and budget pixels on the surface."""
from bisect import bisect_right
import math,re
import cv2 as cv
import numpy as np
import type24 as typography

class TooSmall(ValueError):
    pass

def dense(text):
    return len(text)>18 or '\n' in text

def select(text,spec,roi,refs):
    if dense(text):
        # Continuous reading needs consistent stroke widths. Avoid scoring every
        # character against every font for long paragraphs.
        group=spec.get('family_override')
        name=spec.get('info','').lower()
        preferences=[group]
        for key,fam in [('주아','jua'),('도현체','dohyeon'),('검은고딕','blackhansans'),('송명','songmyung')]:
            if key in name:preferences.append(fam)
        if spec.get('style')=='serif':preferences.append('notoserifkr')
        preferences+=['notosanskr','nanumgothic']
        chars=set(text)-set(' \n')
        for family in preferences:
            for i,f in enumerate(typography.catalog()):
                if f['family']==family and all(typography.covers(f,c) and typography.glyph(i,c) is not None for c in chars):
                    return [i]*sum(not c.isspace() for c in text)
    return typography.choose(text,spec,roi,refs)

def paragraph(line,widths,limit,balanced):
    if not line.strip():return ['']
    n=len(line)
    pos=[0.]
    for a in widths:pos.append(pos[-1]+a)
    if pos[n]<=limit:return [line]
    if not balanced:
        rows=[];i=0
        while i<n:
            j=bisect_right(pos,pos[i]+limit,i+1)-1
            if j==i:return None
            rows.append(line[i:j]);i=j
        return rows
    # Dynamic programming: raggedness, broken words, orphans and punctuation.
    target=pos[-1]/math.ceil(pos[-1]/limit)
    cost=[float('inf')]*n+[0.];nextpos=[0]*n
    for i in range(n-1,-1,-1):
        last=bisect_right(pos,pos[i]+limit,i+1)-1
        for j in range(i+1,last+1):
            used=pos[j]-pos[i]
            value=((used-target)/limit)**2+cost[j]+.24
            if j<n:
                if not (line[j-1].isspace() or line[j].isspace()):
                    value+=.29 if not line[j-1].isascii() else .7
                    if line[j] in '.,?!…。，、:;)]}’”%·' or line[j-1] in '([{“‘':value+=4.
                    if line[j-1].isdigit() and line[j].isdigit():value+=3.
            elif used<limit*.36:value+=.55
            if value<cost[i]:cost[i]=value;nextpos[i]=j
    i=0;rows=[]
    while i<n:
        j=nextpos[i]
        if j<=i:return None
        rows.append(line[i:j].strip(' '));i=j
        while i<n and line[i]==' ':i+=1
    return rows

def wrap(text,ids,w,h,tracking=0,curved=False):
    raw=text.split('\n')
    seq=iter(ids);parts=[]
    for line in raw:
        widths=[]
        for ch in line:
            if ch==' ':widths.append(32);continue
            a,left,_,adv=typography.glyph(next(seq),ch)
            widths.append(max(adv+2,max(left,0)+a.shape[1]+3)+tracking)
        parts.append((line,widths))
    if not dense(text) and sum(parts[0][1])<=max(w*96/24,6*96):return raw
    width=w*(.855 if curved else .92)
    height=h*(.78 if curved else .87)
    # Determine a feasible em size first. Try progressively roomier measures
    # to trade a few pixels for natural word boundaries.
    def rows(px,balance):
        lines=[]
        for line,ww in parts:
            out=paragraph(line,ww,96*width/px,balance)
            if out is None:return None
            lines.extend(out)
            if (1.23*len(lines)-.23)*px>height:return None
        return lines
    lo,hi=0.,min(width*4,height)+1
    for _ in range(15):
        mid=(lo+hi)/2
        if rows(mid,False):lo=mid
        else:hi=mid
    if lo<5:raise TooSmall('글자를 읽을 수 있게 인쇄 영역을 더 넓게 잡아 주세요.')
    for ratio in (1.,.96,.91,.85,.78):
        result=rows(lo*ratio,True)
        if result is not None:break
    if not result:result=rows(lo,False)
    if ''.join(''.join(result).split())!=''.join(text.split()):
        raise ValueError('문구가 빠져 인쇄를 중단했습니다.')
    return result

def factor(img,quad,text,form):
    if not dense(text):return 1.
    pt=np.float32(quad)
    lengths=np.linalg.norm(pt-np.roll(pt,-1,axis=0),axis=1)
    w,h=max(1,min(lengths[::2])),max(1,min(lengths[1::2]))
    if form=='원호':h=w*.235
    if form in ('원호','구면','원통'):w*=.74;h*=.84
    lines=text.split('\n')
    total=sum(1 if ord(c)>255 else .61 if c!=' ' else .34 for c in text)
    capacity=min(w*.89,h*.77/max(1,len(lines)),math.sqrt(w*h*.5/max(1,total)))
    goal=36 if form in ('구면','원호','원통') else 29
    return max(1.,goal/max(capacity,.01))

def ceiling(img):
    h,w=img.shape[:2]
    return max(1.,min(4096/max(h,w),math.sqrt(11_000_000/(h*w))))

def scale(img,quad,profile,amount):
    if amount<=1:return img,quad,profile
    h,w=img.shape[:2]
    out=cv.resize(img,(round(w*amount),round(h*amount)),interpolation=cv.INTER_CUBIC)
    poly=np.float32(quad)*np.float32([out.shape[1]/w,out.shape[0]/h])
    if profile and profile.get('mask') is not None:
        mask=cv.resize(profile['mask'].astype('u1'),out.shape[1::-1],interpolation=cv.INTER_NEAREST)
        profile=dict(profile,mask=mask)
    return out,poly,profile

def print_one(image,quad,spec,profile,erase):
    import letters24
    text=spec['text'];form=(profile or {}).get('kind','평면')
    limit=ceiling(image)
    amount=min(limit,factor(image,quad,text,form))
    while True:
        src,pt,pr=scale(image,quad,profile,amount)
        layout={}
        try:
            pic,note,bg=letters24.render(src,spec,pt,erase=erase,profile=pr,metrics=layout)
            layout.update(scale=float(amount),quad=pt.tolist(),form=form)
            if amount>1:note+=' · 출력 해상도 자동 조절'
            return pic,note,bg,layout,pr
        except TooSmall:
            if amount>=limit:raise
            amount=min(limit,max(amount*1.48,1.45))
            del src,pr

def bounds(raw,out,boxes,mx,my):
    # Carry the glyph IDs through the exact same inverse map as the ink.
    # Avoid scanning the entire warped surface once per character.
    ids=np.zeros(raw.shape,np.float32)
    original=[]
    for i,(x,y,w,h,ch) in enumerate(boxes,1):
        ids[y:y+h,x:x+w]=i
        original.append(np.count_nonzero(raw[y:y+h,x:x+w]>35))
    warped=cv.remap(ids,mx,my,cv.INTER_NEAREST,borderMode=cv.BORDER_CONSTANT)
    y,x=np.nonzero(out>35)
    ix=warped[y,x].astype('i')
    n=len(boxes)+1
    counts=np.bincount(ix,minlength=n)
    l=np.full(n,out.shape[1]);t=np.full(n,out.shape[0])
    r=np.zeros(n,int);d=np.zeros(n,int)
    np.minimum.at(l,ix,x);np.minimum.at(t,ix,y)
    np.maximum.at(r,ix,x);np.maximum.at(d,ix,y)
    if np.any(counts[1:]<np.maximum(1,.35*np.array(original))):
        raise TooSmall('굴곡이 심해 일부 획이 사라집니다. 더 넓고 평평한 영역을 선택하세요.')
    return [(int(l[i]),int(t[i]),int(r[i]-l[i]+1),int(d[i]-t[i]+1),box[-1]) for i,box in enumerate(boxes,1)]
