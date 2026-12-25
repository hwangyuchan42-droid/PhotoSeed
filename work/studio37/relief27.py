import numpy as np, cv2 as cv,re
# Profiles in the training camera's coordinate system. (vertical, radius)
profiles={
'mug':[(-.277,.185),(-.272,.195),(-.26,.219),(-.24,.23),(-.12,.236),(.16,.242),(.26,.245)],
'bottle':[(-.36,.127),(-.356,.141),(-.34,.148),(-.28,.15),(.14,.15),(.18,.143),(.224,.106),(.251,.076),(.278,.067),(.318,.067),(.322,.073),(.347,.073)],
'vase':[(-.328,.111),(-.307,.155),(-.225,.226),(-.123,.25),(-.026,.224),(.17,.115),(.25,.09),(.31,.098),(.34,.115)],
'bowl':[(-.217,.142),(-.188,.151),(-.172,.203),(-.098,.289),(.033,.335),(.147,.35)],
'ball':[(.304*np.sin(a),.304*np.cos(a)) for a in np.linspace(-np.pi/2,np.pi/2,151)]}
sin,cos=np.sin(.285),np.cos(.285)
def rough(s):return bool(re.search('울퉁|굴곡|요철|거친|주름|엠보|돌판|바위|자갈|rough|bumpy|folded',s,re.I))
def circle(s):return bool(re.search(r'원형|동그라미|둥근\s*(?:간판|판|로고)|원판|동그란|(?:^|\s)원(?:에|을|의|\s|$)|원둘레|원주|circle|circular',s,re.I))
def lightdir(s,default):
    if re.search('오른쪽.{0,7}(빛|조명|광원)|우측광|light from (the )?right',s):return abs(default)
    if re.search('왼쪽.{0,7}(빛|조명|광원)|좌측광|light from (the )?left',s):return -abs(default)
    return default
def field(seed,h,w,fold=False):
    rng=np.random.default_rng(seed ^ 11021)
    result=np.zeros((h,w),'f')
    for n,amp in ((8,1),(17,.45),(38,.17),(104,.06)):
        result+=amp*cv.resize(rng.standard_normal((n,n),dtype='f'),(w,h),interpolation=cv.INTER_CUBIC)
    if fold:
        y,x=np.mgrid[:h,:w].astype('f')
        result=.45*result+np.sin(44*x/w+1.8*np.sin(y/h*6)+result*.3)
    return np.tanh(result*.63)
def relief(base,z,light):
    h,w=z.shape
    gy,gx=np.gradient(z)
    shade=(gx*light-gy*.72)*(.009*min(h,w))
    return np.clip(base*(1+np.clip(shade,-.31,.27))[:,:,None],0,255)
def ground(k,W,H,px,oy,sx,sy,light,depth=None):
    # Project horizontal sections and the handle onto the receiver from the same
    # directional light as the fitted material. Separate soft and near contact layers.
    zz,rr=np.array(profiles[k]).T
    base=zz[0];gy=oy+sy*(.513-base*cos)
    layers=np.zeros((4,H,W),'u1')
    def cast(x,z,r):
        h=z-base
        i=int(np.searchsorted([.035,.155,.31],h))
        cx=px+sx*(x-h*light*.82/.64)
        cy=gy-sy*sin*h*.32/.64
        cv.ellipse(layers[i],(round(cx),round(cy)),(max(1,round(sx*r)),max(1,round(sy*sin*r))),0,0,360,255,-1,cv.LINE_AA)
    for h in np.linspace(zz[0],zz[-1],370):cast(0,h,np.interp(h,zz,rr))
    if k=='mug':
        for t in np.linspace(-1.72,1.72,170):cast(.224+.16*np.cos(t),.009+.163*np.sin(t),.027+.009*abs(np.sin(t))**6)
    occ=np.zeros((H,W),'f')
    for m,blur,power in zip(layers,[.005,.013,.028,.043],[.74,.51,.42,.34]):
        # Downsample for the softer, distant parts of the projection.
        f=max(1,int(blur*sx/4))
        soft=cv.GaussianBlur(cv.resize(m,(W//f,H//f),interpolation=cv.INTER_AREA),(0,0),max(.85,blur*sx/f))
        occ=np.maximum(occ,cv.resize(soft,(W,H))*(power/255))
    if depth is not None:
        y,x=np.mgrid[:H,:W].astype('f')
        dz=depth*sx*.012
        occ=cv.remap(occ,x-light*dz,y+.85*dz,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
    return 1-occ
def maps(k,w,h,box):
    # Invert the lathe's projection at screen points. The vertical coordinate follows
    # meridian arc length, the horizontal follows longitude, not the bounding box.
    cy,pw,ph=box
    zz,rr=np.array(profiles[k],dtype='f').T
    arc=np.r_[0,np.cumsum(np.hypot(np.diff(zz),np.diff(rr)))]
    y=np.linspace(cy-ph*.5,cy+ph*.5,h,dtype='f')[:,None]
    x=np.linspace(-.5*pw,.5*pw,w,dtype='f')[None,:]
    z=(.513-y)/cos
    for i in range(5):
        radius=np.interp(z,zz,rr).astype('f')
        z=(.513-y+sin*np.sqrt(np.maximum(0,radius*radius-x*x)))/cos
    r=np.interp(z,zz,rr)
    v=-np.interp(z,zz,arc)
    angle=np.arcsin(np.clip(x/np.maximum(.001,r),-1,1))
    span=np.clip(np.percentile(angle[:,-1],8),.58,1.28)
    upper=v[0].max();lower=v[-1].min()
    if lower-upper<.02:raise ValueError('인쇄 영역이 너무 좁습니다.')
    return (angle/span).astype('f'),((2*v-upper-lower)/(lower-upper)).astype('f')
def distort(mx,my,depth):
    h,w=mx.shape
    z=cv.resize(depth.astype('f'),(w,h),interpolation=cv.INTER_CUBIC)
    z=cv.GaussianBlur(z,(0,0),max(1,min(w,h)*.018))
    # Bound the displacement gradient to avoid folded or missing glyphs.
    gy,gx=np.gradient(z)
    z=z*min(1,.32/max(.01,np.max(abs(gx))*.014*w+np.max(abs(gy))*.048*h))
    return mx+.028*z,my+.096*z
def disc(W,H,text,seed,back,color,light):
    y,x=np.mgrid[:H,:W].astype('f')
    r=.382*min(W,H);u=(x-W*.5)/r;v=(y-H*.48)/r
    radial=np.hypot(u,v)
    rng=np.random.default_rng(seed)
    grit=rng.normal(0,2.1,(H,W)).astype('f')
    z=field(seed,H,W,'주름' in text) if rough(text) else np.zeros_like(x)
    bg=np.broadcast_to(np.float32([224,221,209]),(H,W,3)) if back is None else cv.resize(back,(W,H)).astype('f')
    bg=bg*(.97+.07*light*u-.046*v+grit*.004)[:,:,None]
    sh=np.clip((1-np.hypot(u+.083*light-.018*z,v-.085+.02*z))*r,0,1)
    bg*=1-.48*cv.GaussianBlur(sh,(0,0),r*.043)[:,:,None]
    bg=relief(bg,z,light)
    rim=np.clip((1-np.hypot(u+.014*light,v-.032))*r,0,1)
    bg=bg*(1-rim[:,:,None])+np.float32(color)*.46*rim[:,:,None]
    face=relief(np.float32(color)*(.93+.10*u*light-.106*v+.025*z+grit*.006)[:,:,None],z,light)
    a=np.clip((1-radial)*r+.5,0,1)
    edge=np.clip(2.4-abs(radial-.92)*r,0,1)
    face+=edge[:,:,None]*(-46 if np.mean(color)>130 else 40)
    im=bg*(1-a[:,:,None])+face*a[:,:,None]
    center=bool(re.search('가운데|중앙|수평|일자|정중앙',text)) or not circle(text)
    sx,sy=(.77*r,.29*r) if center else (.88*r,.88*r)
    cx=W*.5;cy=H*.48
    q=np.float32([[cx-sx,cy-sy],[cx+sx,cy-sy],[cx+sx,cy+sy],[cx-sx,cy+sy]])
    profile=dict(kind='평면' if center else '원호',mask=(radial<.91).astype('u1'),light=light,angle=0,pitch=0)
    if rough(text):profile['height']=z
    return np.clip(im,0,255).astype('u1'),q,profile
def mark(profile,quad,s):
    if not profile:return
    profile['effect']='각인' if re.search('음각|각인|파인',s) else '양각' if re.search('양각|입체 글|엠보|글자 그림자|돌출',s) else ''
    if 'height' in profile:
        q=np.float32([[0,0],[199,0],[199,139],[0,139]])
        profile['detail']=cv.warpPerspective(profile.pop('height'),cv.getPerspectiveTransform(quad,q),(200,140))
    profile['bottom']=bool(re.search('아래쪽|아래로|하단|밑부분',s))
