"""Measure installed glyphs and the available face before setting shop signs."""
import re, math
from functools import lru_cache
import numpy as np
import cv2 as cv
import type24 as fonts

NAMES={'노토산스':'notosanskr','나눔고딕':'nanumgothic','검은고딕':'blackhansans','도현':'dohyeon',
       '주아':'jua','송명':'songmyung','고운바탕':'gowunbatang','나눔명조':'nanummyeongjo',
       '함렛':'hahmlet','고운돋움':'gowundodum','IBM Plex':'ibmplexsanskr','동글':'dongle',
       '나눔손글씨':'nanumpenscript','개구체':'gaegu','독도체':'dokdo','노토세리프':'notoserifkr'}

def border_lines(img):
    h,w=img.shape[:2]
    factor=min(1.,768/max(w,h))
    g=cv.resize(cv.cvtColor(img,cv.COLOR_RGB2GRAY),None,fx=factor,fy=factor,interpolation=cv.INTER_AREA)
    lines=cv.createLineSegmentDetector().detect(g)[0]
    if lines is None:return []
    return [v for v in lines[:,0]/factor if abs(v[2]-v[0])>.04*w]

def extend_face(p,lines,shape,others):
    # Look for a pair of long, nearly parallel edges on opposite sides of
    # a detected line of text. These often span a much taller fascia.
    w,h=np.linalg.norm(p[1]-p[0]),np.linalg.norm(p[3]-p[0])
    if w<1.65*h:return p
    x,y=p.mean(0)
    slope=(p[1,1]-p[0,1])/max(1,p[1,0]-p[0,0])
    edges=[[],[]]
    for x1,y1,x2,y2 in lines:
        length=abs(x1-x2)
        if length<.45*w or abs(.5*(x1+x2)-x)>.93*w:continue
        m=(y2-y1)/(x2-x1)
        if abs(m-slope)>.13:continue
        delta=y1+m*(x-x1)-y
        if not .60*h<abs(delta)<1.43*h:continue
        rank=min(1,length/w)-.52*abs(delta/h if delta>0 else -delta/h)+.3-2*abs(m-slope)
        edges[int(delta>0)].append((rank,m,delta))
    pairs=[(a[0]+b[0]-.32*abs((a[2]+b[2])/h),a,b) for a in edges[0] for b in edges[1]
           if abs(a[1]-b[1])<.155 and 1.53*h<b[2]-a[2]<2.58*h]
    if not pairs:return p
    _,top,bottom=max(pairs,key=lambda row:row[0])
    width=min(w*1.54,2*min(x-3,shape[1]-x-3))
    if width<w:return p
    def at(e,u):
        return (x+u,y+e[2]*.94+u*e[1])
    q=np.float32([at(top,-width/2),at(top,width/2),at(bottom,width/2),at(bottom,-width/2)])
    if q[:,1].min()<1 or q[:,1].max()>=shape[0]-1 or not cv.isContourConvex(q):return p
    if any(cv.intersectConvexConvex(q,r)[0]>0 for r in others):return p
    return q

@lru_cache(512)
def measure(index,text):
    # Use ink bounds rather than font metadata or the nominal em size.
    face=fonts.catalog()[index]
    widths=[];heights=[];density=[]
    for c in text:
        if c.isspace():continue
        if not fonts.covers(face,c):return None
        g=fonts.glyph(index,c)
        if g is None:return None
        a=g[0]
        widths.append(a.shape[1]);heights.append(a.shape[0]);density.append(a.mean()/255)
    if not widths:return None
    return float(np.mean(density)),float(np.mean(widths)/max(1,np.median(heights))),float(np.std(heights)/np.mean(heights))

def explicit(info):
    text=info.lower().replace(' ','')
    for name,fam in NAMES.items():
        if name.lower().replace(' ','') in text or fam in text:return fam
    return None

def choose(local,opts,used,ratio,height,bright,warm,vertical):
    info=local['original_info']
    text=local['text']
    forced=explicit(info)
    if forced:return forced
    if not re.search('[가-힣]',text):return None
    style=local.get('style') or 'sans'
    serif=style=='serif' or bool(re.search('명조|바탕|전통|서점|다방|한옥|찻집|국밥|한정식|고전',info+text))
    friendly=bool(re.search('어린이|유아|둥근 글|둥근글|귀여|장난감|키즈',info+text))
    bold=bool(re.search('굵|두껍|bold',info,re.I))
    casual=style=='hand' or bool(re.search('손글씨|붓글씨',info))
    if casual:allowed=['nanumbrushscript','nanumpenscript','gaegu','yeonsung']
    elif serif:allowed=['songmyung','hahmlet','notoserifkr','nanummyeongjo']
    elif friendly:allowed=['jua','dongle','gowundodum','dohyeon']
    else:allowed=['notosanskr','dohyeon','ibmplexsanskr','nanumgothic','hahmlet','songmyung','jua']
    if bold:allowed+=['blackhansans']
    length=len(''.join(text.split()))
    goal=.41 if not serif else .34
    if not bright:goal-=.025
    if height<94:goal+=.075
    if length>6:goal-=.035
    if bold:goal=.59
    if re.search('가늘|얇은|얇게|thin',info,re.I):goal=.275
    sample=text if len(text)<=48 else text[:24]+text[-24:]
    scores=[]
    for idx,entry in enumerate(fonts.catalog()):
        family=entry['family']
        if family not in allowed:continue
        if not all(fonts.covers(entry,c) for c in set(text) if not c.isspace()):continue
        m=measure(idx,sample)
        if not m:continue
        ink,aspect,variation=m
        score=abs(ink-goal)*2.5+variation*.4
        if not vertical:score+=max(0,aspect*length/max(ratio,1)-1.35)*.22
        if family in used:score+=.29
        if family=='jua' and not friendly:score+=.21
        if family in ('songmyung','hahmlet') and not serif:
            score+=.24 if not warm or height<96 else .025
        if family=='dohyeon' and height<125:score-=.095
        if family=='notosanskr':score-=.045
        if friendly and family=='jua':score-=.30
        scores.append((score,family))
    return min(scores)[1] if scores else None

def prepare(src,p,local,profile,opts,used,kind):
    h,w=np.linalg.norm(p[3]-p[0]),np.linalg.norm(p[1]-p[0])
    h=(h+np.linalg.norm(p[2]-p[1]))*.5
    w=(w+np.linalg.norm(p[2]-p[3]))*.5
    ratio=w/max(h,1)
    text=local['text']
    vertical=ratio<.74 and text.isalnum() and len(text)<=6
    if vertical:local['text']='\n'.join(text)
    target=np.float32([[0,0],[95,0],[95,47],[0,47]])
    tile=cv.warpPerspective(src,cv.getPerspectiveTransform(p,target),(96,48))
    rgb=np.median(tile[7:-7,7:-7],axis=(0,1))
    family=choose(local,opts,used,ratio,h,rgb.mean()>140,rgb[0]-rgb[2]>22,vertical)
    local['info']=local['original_info']
    if family:used.add(family)
    family=opts.get('family') or family
    if family:local['family_override']=family
    profile['photo_sign']=True
    n=max(1,len(''.join(text.split())))
    multi='\n' in local['text'] or n>12
    # Wide faces allow breathing room between syllables. Avoid stretching
    # outlines and avoid tracking long words off the board.
    track=0 if multi else int(np.clip((ratio/n-.70)*25+4,2,28))
    tracking=int(opts.get('tracking',0))
    if vertical:profile['line_gap']=max(-16,min(24,tracking))
    profile['tracking']=max(0,min(48,track+tracking))
    profile['manual_tracking']=bool(tracking)
    if not opts.get('family') and not explicit(local['info']) and family in ('ibmplexsanskr','nanumgothic','hahmlet','songmyung'):
        profile['reinforce']=True
    if multi:fw,fh=.94,.94
    elif kind=='사진 간판':fw,fh=.93,.91
    else:
        fw=.88
        fh=float(np.clip(.63+.092*(ratio-1.9),.61,.87))
        if h<92:fh=max(fh,.81)
        if n>=4:fh=max(fh,.78)
        if family in ('blackhansans','jua'):fh*=.94
    factor=float(opts.get('size',100))/100
    fw=min(.99,fw*factor);fh=min(.99,fh*factor)
    unit=np.float32([[0,0],[1,0],[1,1],[0,1]])
    return cv.perspectiveTransform((.5+(unit-.5)*np.float32([fw,fh]))[None],cv.getPerspectiveTransform(unit,p))[0]
