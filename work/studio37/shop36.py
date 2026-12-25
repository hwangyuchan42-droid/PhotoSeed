"""Local storefront layout. Window illumination, facade spacing and street tones
are conditioned on the PS24 output. No input photos or external checkpoints."""
import cv2 as cv
import numpy as np
import re

def describe(text,n):
    # Translate a bounded set of street attributes. Preserve other scene
    # requests via the regular translator when no local words match.
    time='dusk' if re.search('해 질|해질|저녁|황혼|노을|dusk',text,re.I) else 'night' if re.search('밤|야간|night',text,re.I) else 'daylight'
    food=bool(re.search('식당|음식|분식|맛집|restaurant',text,re.I))
    topic='Korean restaurant' if food else 'Korean retail'
    num={1:'one',2:'two',3:'three',4:'four',5:'five',6:'six'}.get(n,str(n))
    local='street shops '+('restaurants ' if food else '')+'city building market '+time
    prompt=f'Street photography of {num} adjacent small {topic} storefronts, wide street level view, straight on across the street, a broad blank illuminated signboard above each shop, dark green, warm cream and red signs, windows glowing with warm light, sidewalk at {time}, realistic, unlettered'
    return local,prompt

def facade(r,palette,tone,source,day):
    h,w=840,480
    board,wall=palette
    im=np.empty((h,w,3),'u1')
    def rect(x,y,b,t,col):
        cv.rectangle(im,(x,y),(b,t),tuple(map(int,col)),-1)
    def line(x,y,b,t,col,n=1):
        cv.line(im,(x,y),(b,t),tuple(map(int,col)),n,cv.LINE_AA)
    dark=(24,25,29)
    trim=(83,69,54)
    rect(0,0,w,h,wall)
    # Brick/stonework and recessed upper windows
    step=int(r.choice([16,23,31]))
    for y in range(0,358,step):
        for x in range(-40 if (y//step)%2 else 0,w,80):
            rect(x,y,x+78,y+step-2,np.clip(np.array(wall)+r.integers(-12,13),0,255))
    for start in (39,266):
        rect(start-9,28,start+181,266,dark)
        for a in (start,start+88):
            c=(172,111,65) if r.random()<(.25 if day else .54) else (42,55,69)
            rect(a,36,a+82,255,c)
            for j in range(a,a+82,9):
                rect(j,36,j+4,253,np.array(c)*.83)
            rect(a,89,a+82,99,dark)
            rect(a,231,a+82,255,trim)
        rect(start-17,261,start+188,270,(111,100,95))
        for x in range(start-8,start+181,16):line(x,201,x,257,dark,3)
        rect(start-11,198,start+184,204,dark)
    rect(0,295,w,309,dark);rect(0,298,w,301,trim)
    rect(3,311,477,836,dark)
    # Interior shelves, pendant lamps and reflected window light
    rect(22,443,458,800,(81,44,30))
    base=np.array([219,149,75])*(1.08 if not day else .9)
    rect(20,553,461,731,base)
    for y in (606,676,717):
        for x in range(24,439,16):
            hh=int(r.integers(8,36))
            c=r.choice([(55,56,36),(116,48,30),(247,201,126),(200,112,42),(55,37,22)])
            rect(x,y-hh,x+10,y,c)
            rect(x+3,y-hh-6,x+7,y-hh,c)
        rect(20,y,460,y+7,dark)
        line(22,y+10,455,y+10,(255,232,155),2)
    for x in (90,225,375):
        y=int(r.integers(531,582))
        line(x,446,x,y,dark,3)
        cv.circle(im,(x,y),16,(255,246,184),-1,cv.LINE_AA)
        cv.ellipse(im,(x,y),(33,23),0,180,360,dark,-1,cv.LINE_AA)
        line(x-29,y,x+29,y,(238,143,73),2)
    rect(20,716,460,788,(76,39,21));rect(23,716,461,726,trim)
    im[459:795]=cv.GaussianBlur(im[459:795],(11,11),2.6)
    for x in range(35,441,90):
        rect(x,736,x+72,753,dark)
        for xx in (x+5,x+64):rect(xx,751,xx+5,809,dark)
    for x in (21,120,229,336,450):
        rect(x,447,x+10,816,dark)
        line(x,453,x,814,trim,2)
    rect(15,593,460,599,dark)
    rect(10,792,466,822,dark)
    doorside=int(r.choice([0,1]))
    x=25+doorside*210
    rect(x,774,x+206,816,trim)
    rect(x+86,646,x+91,704,(202,174,116))
    for side in (5,457):
        rect(side,458,side+16,820,trim)
        line(side+12,453,side+12,817,dark,2)
    rect(0,817,480,836,(72,63,53))
    rect(0,814,480,817,(146,121,94))
    # Individually lit sign face, with its own border and awning
    yy=int(r.integers(314,348));end=yy+114
    rect(4,yy-8,476,end+14,(12,15,21))
    rect(9,yy-4,471,end+4,(133,110,84))
    rect(12,yy,468,end,board)
    rect(20,yy+8,460,end-8,tuple(np.minimum(255,np.array(board)+9)))
    if r.random()<.82:
        shade=np.array(board)*.61
        for x in range(6,469,26):
            col=shade if x%52==6 else shade*.78
            rect(x,end+10,x+25,end+49,col)
            cv.ellipse(im,(x+13,end+49),(13,10),0,0,180,tuple(map(int,col)),-1,cv.LINE_AA)
        rect(4,end+9,477,end+13,trim)
    # Potted plants
    for x in [int(r.choice([39,421]))]:
        for i in range(120):
            xx,yt=int(r.normal(x,19)),int(r.normal(746,33))
            line(x,801,xx,yt,(36,50,34))
            cv.ellipse(im,(xx,yt),(5,13),int(r.integers(-60,60)),0,360,tuple(map(int,np.array([62,86,47])*r.uniform(.45,1.4))),-1,cv.LINE_AA)
        rect(x-25,782,x+25,828,(70,48,39));rect(x-28,780,x+28,790,(123,78,39))
    y,x=np.indices(im.shape[:2],dtype='f')
    value=im.astype('f')
    # Use the generated low-frequency scene as a spatial illumination map.
    sky=cv.resize(source,(w,h),interpolation=cv.INTER_CUBIC).astype('f')
    value=value*.91+sky*.086
    value*=np.clip(.86+tone*.21+.04*x/w,.7,1.16)[:,:,None]
    for cx in (114,365):
        d=np.hypot(x-cx,(y-yy)*1.2)
        value+=np.exp(-d*d/17300)[:,:,None]*np.float32([38,30,19])
        cv.line(value,(cx,yy-22),(cx,yy-5),dark,4)
        cv.ellipse(value,(cx,yy-5),(16,5),0,0,360,dark,-1)
        cv.line(value,(cx-12,yy-2),(cx+12,yy-2),(255,238,194),3)
    value+=r.normal(0,3,(h,w,1)).astype('f')
    return np.uint8(np.clip(value,0,255)),np.float32([[41,yy+10],[439,yy+10],[439,end-10],[41,end-10]])

def street(raw,seed,n,aspect,stop,update,day=False):
    import qwen
    r=np.random.default_rng(seed)
    w,h={'가로':(1536,992),'정사각형':(1344,1344),'세로':(1008,1392)}[aspect]
    out=cv.resize(raw,(w,h),interpolation=cv.INTER_CUBIC).astype('f')
    out=out*.57+np.float32([35,48,62])
    colors=[((111,31,21),(87,57,46)),((210,172,114),(58,66,73)),((15,66,63),(100,78,51)),((51,61,102),(85,77,72))]
    y,x=np.indices((h,w),dtype='f')
    samples=cv.resize(raw,(n,1),interpolation=cv.INTER_AREA)[0].mean(1)/128
    widths=(.75+.25*samples)*r.uniform(.93,1.06,n)*np.linspace(1.15,.85,n)
    br=np.r_[0,np.cumsum(widths)]/widths.sum()
    edges=np.rint(br*w).astype(int)
    base=h*.84-min(w,h)*.105*br
    top=base-min(w/n*1.94,h*1.05)*(1.15-.30*br)
    placements=[]
    for j in range(n):
        qwen.guard(stop)
        update(51+int(22*j/n),f'거리의 점포와 조명 {j+1}/{n}')
        l,b=edges[j:j+2]
        i=(j+seed//7)%len(colors)
        shop,p=facade(r,colors[i],samples[j],raw[:,int(br[j]*256):max(int(br[j]*256)+1,int(br[j+1]*256))],day)
        dst=np.float32([[l,top[j]],[b,top[j+1]],[b,base[j+1]],[l,base[j]]])
        M=cv.getPerspectiveTransform(np.float32([[0,0],[480,0],[480,840],[0,840]]),dst)
        region=cv.warpPerspective(shop,M,(w,h),borderMode=cv.BORDER_REPLICATE)
        horizon=np.interp(np.arange(l,b),edges,base)
        area=y[:,l:b]<horizon
        out[:,l:b][area]=region[:,l:b][area]
        placements.append((cv.perspectiveTransform(p[None],M)[0],'점포 간판'))
    ground=y-np.interp(x,edges,base).astype('f')
    # Pavement, curb and vertical streaks of reflected light.
    ref=cv.remap(out,x+r.normal(0,5,(h,w)).astype('f'),y-3.6*ground+r.normal(0,18,(h,w)).astype('f'),cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT)
    ref=cv.GaussianBlur(ref,(9,35),2,9)
    paving=ground<60
    plane=np.where(paving[:,:,None],np.float32([73,68,66]),np.float32([28,34,43]))+.41*ref
    plane+=r.normal(0,5,(h,w,1)).astype('f')
    plane[(np.mod(x+.48*ground,120)<1.7)&paving]*=.54
    plane[(ground>52)&paving]*=.45
    plane[(ground>48)&(ground<51)]+=42
    plane*=np.clip(.35+ground[:,:,None]/29,.3,1)
    out[ground>=0]=plane[ground>=0]
    glow=cv.GaussianBlur(np.maximum(0,out-166),(0,0),10)
    out=(out+glow*.65)*(1.06-.38*((x/w-.5)**2+(y/h-.48)**2))[:,:,None]
    out+=r.normal(0,2.2,(h,w,1)).astype('f')
    return np.uint8(np.clip(out,0,255)),placements

def generate(text,spec,seed,aspect,mixed,stop,update):
    import ink32,awning36,dense24,qwen,mix26
    n=len(ink32.groups(spec))
    local,prompt=describe(text,n)
    update(12,'거리 장면과 간판 배치 준비')
    if mixed:
        # Short attributes are handled locally. Preserve additional visual
        # instructions without feeding exact Korean copy to the diffusion model.
        rest=re.sub(r'해 질 무렵|저녁|밤|야간|나란히|선 |세 곳이|보이는|[가-힣]+곳|음식점|식당|상가|거리|간판[에는]*|각각|가게|이 많은|적혀있음|적어 줘|[\s.,]','',text)
        if len(rest)>3:
            import poster28
            extra=poster28.translate_scene(text.split('간판')[0] or text,stop)
            if extra:prompt=extra+', '+prompt
        raw,name=mix26.background(prompt,seed,stop,update)
        update(79,'생성한 거리에서 간판 테두리 찾기')
        frame=raw
        if aspect!='정사각형':
            h,w=raw.shape[:2]
            if aspect=='가로':frame=raw[:int(h*.8)]
            else:frame=raw[:,w//8:w-w//8]
        pic,note,base,records=awning36.compose(frame,spec,stop,update)
        desc=name+' · 거리 생성 / '+note
    else:
        def stage(msg):
            if msg.startswith('층 계산'):
                update(12+int(msg.split()[2].split('/')[0])//2,'PS24 거리 색과 명암 생성')
        raw,terms=dense24.sample(local,seed,qwen.ROOT,stop,stage)
        bg,loc=street(raw,seed,n,aspect,stop,update,'daylight' in local)
        update(86,'점포 면에 문구 인쇄')
        pic,records,base=ink32.fit_layers(bg,spec,loc)
        desc='PS24 거리 명암 + 절차적으로 그린 점포 · 외부 생성 모델 미사용'
    update(98,'간판의 문구와 배치 확인')
    return dict(pic=pic,plain=base,raw_scene=raw,records=records,ink_spec=spec,engine=desc)
