"""Readable priors for a particular teardown view. No baked pixels, anchors or image files.
Reference: https://www.ifixit.com/Teardown/iPhone+7+Teardown/67382
https://www.ifixit.com/Guide/iPhone+7+Taptic+Engine+Replacement/67527
The human-set numbers below are inference hyperparameters, not learned weights.
"""
import re, numpy as np, cv2 as cv
import ground31
MODE='아이폰 7 · 분해 자료 기반 관찰 조건'
from phoneB import PROMPT as ALTERNATE
PHONE="Top-down flat lay macro teardown photograph, a single Apple iPhone 7 with the front display completely removed, viewed straight into the exposed chassis from the screen side. Upright portrait orientation, complete narrow rounded black aluminum frame with all four corners visible on a white table. Inside the left two thirds is a large tall matte black rectangular lithium polymer battery pouch. A narrow vertical logic board with silver metal EMI shields, chips and ribbon cable connectors runs along the right side, with a single square rear camera assembly at the top right. Directly beneath the battery at bottom left is a short wide black Taptic Engine vibration motor, next to the black loudspeaker at bottom right. All components installed flush, tiny screws, crisp mechanical detail, even soft light, professional repair manual, full device in frame. No extra items."
def reference(s,n):
    return n==4 and bool(re.search(r'(?:아이폰|iphone)\s*7(?![a-z0-9+]|\s*(?:plus|플러스|\+))',s,re.I)) and not re.search('아이폰\\s*7\\s*외부|카메라만|후면에서|충전|외관|전면도|비교|제외|만 표시|포함',s)
def known():
    return 'iPhone 7',['lithium battery','logic board','vibration motor','loudspeaker'],[
        '아이폰 7 내부 구조','배터리','전기를 저장해 각 부품에 공급합니다.',
        '메인보드','여러 칩을 연결해 신호를 주고받습니다.',
        '탭틱 엔진','짧게 진동해 눌리는 느낌을 줍니다.',
        '스피커','전기 신호를 소리로 바꿉니다.'],MODE
def merit(points,region):
    # Score visible support, not the number of labels the planner wrote.
    return (1.2*(0 in points)+1.15*(1 in points)+.8*(2 in points)+.8*(3 in points)
            -.65*bool(region.get('home'))-.85*('bounds' not in region))
def describe(subject,view,names):
    return ('A single '+subject+', precision technical cutaway photograph. '+view.replace(' :: ','. ')+'. '
            'Keep all the visible parts mounted together in the original housing. '
            'Show the entire silhouette, realistic proportions, no exploded parts. '
            'Neutral clean background. No text or arrows.')
def by_appearance(pic,names,view,sub,stop,update,region):
    descriptions=view.split(' :: ')[1:]
    if len(descriptions)!=len(names):
        return ground31.find(pic,names,stop,update,subject=sub,region=region)
    state={}
    ground31.find(pic,list(names)+descriptions,stop,update,subject=sub,region=state)
    region['mask']=state['mask']
    words,visual=np.split(state['maps'][:-1],2)
    # Suppress high but nearly constant activations for the whole object.
    def contrast(m):
        return (m-np.percentile(m,35,axis=(1,2),keepdims=True)).clip(0,1)
    a,b=contrast(words),contrast(visual)
    scores=.55*a+.25*b+.20*np.minimum(a,b)
    if region['mask'] is not None:scores*=region['mask'][None]
    return ground31.inside(ground31.extract(scores),region['mask'])
def frame(pic,heat):
    """Find the biggest upright body contrasting with the background."""
    gray=cv.cvtColor(pic,cv.COLOR_RGB2GRAY)
    h,w=gray.shape
    edges=np.concatenate([gray[:3].ravel(),gray[-3:].ravel(),gray[:,:3].ravel(),gray[:,-3:].ravel()])
    bg=float(np.median(edges))
    dev=np.abs(gray.astype('f')-bg)
    _,fg=cv.threshold(np.uint8(dev),0,255,cv.THRESH_BINARY|cv.THRESH_OTSU)
    fg=cv.morphologyEx(fg,cv.MORPH_CLOSE,np.ones((9,9),'uint8'))
    cc=cv.findContours(fg,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]
    if not cc:return None
    c=max(cc,key=cv.contourArea)
    x,y,a,b=cv.boundingRect(c)
    if b<.44*h or not .33<a/b<.74 or cv.contourArea(c)<.69*a*b:return None
    if b*a<.17*h*w:return None
    # The "smartphone" heat map often scores bare electronics very low.
    # Accept a clean high-contrast chassis only with pixel evidence of internals.
    if np.percentile(heat[y:y+b,x:x+a],85)<.14:
        if np.std(edges)>19 or cv.contourArea(c)<.85*a*b or np.median(dev[y:y+b,x:x+a])<55:return None
    return (x,y,a,b),cv.drawContours(np.zeros_like(gray),[c],-1,1,-1)
# Use multiple independent names to reduce accidental associations.
QUERY=[('black lithium polymer battery pouch','smartphone battery'),
       ('motherboard with silver shields','circuit board'),
       ('Taptic Engine','flat black vibration motor'),
       ('phone loudspeaker','black speaker module')]
def inspect(pic,stop,update,region):
    state={}
    ground31.find(pic,[s for pair in QUERY for s in pair],stop,update,subject='smartphone',region=state)
    return evaluate(pic,state['maps'],region)
def evaluate(pic,maps,region):
    heat=np.stack([cv.resize(a,(pic.shape[1],pic.shape[0])) for a in maps])
    region['note']='생성 결과는 실제 분해도와 다를 수 있습니다. 화살표는 추정 위치입니다.'
    chassis=frame(pic,heat[-1])
    if chassis is None:
        region['note']='세로로 놓인 본체의 윤곽이 불분명합니다. 화면 쪽에서 본 내부인지 확인하세요.'
        return {}
    (x,y,w,h),mask=chassis
    region['mask']=mask
    crop=np.s_[y:y+h,x:x+w]
    gray=cv.cvtColor(pic,cv.COLOR_RGB2GRAY)[crop].astype('f')/255.
    evidence=heat[:-1,:, :].reshape(4,2,*mask.shape)[:,:,y:y+h,x:x+w]
    peaks=np.max(evidence,axis=1)
    common=evidence.mean(axis=1)
    edges=cv.Canny(np.uint8(gray*255),45,115).astype('f')/255
    blur=lambda a:cv.GaussianBlur(a,(0,0),max(2,w*.026))
    light=blur(gray)
    dark=1-light
    texture=np.minimum(1,blur(edges)*4)
    valid=cv.erode(mask,np.ones((max(3,w//14),)*2,'uint8'))[crop]>0
    # Local scoring uses observed light, texture, and agreement between synonyms.
    evidence_score=.57*common+.25*peaks+.18*np.minimum(evidence[:,0],evidence[:,1])
    shapes=np.stack([dark*(1-texture),texture*.54+light*.46,dark*(1-texture),dark*.65+texture*.35])
    scores=.68*evidence_score+.32*shapes
    # These inequalities are for rejecting a contradiction only, never assigning a location.
    v,u=np.mgrid[0:h,0:w].astype('f');v/=h;u/=w
    expected=[(u<.67)&(v<.84),(u>.53)&(v<.82),(u<.69)&(v>.69),(u>.47)&(v>.69)]
    region['bounds']=(x,y,w,h)
    circles=cv.HoughCircles(cv.medianBlur(np.uint8(gray*255),5),cv.HOUGH_GRADIENT,1.1,.07*w,
        param1=50,param2=20,minRadius=round(w*.056),maxRadius=round(w*.094))
    home=circles is not None and any(.42<cx/w<.58 and .89<cy/h<.97 for cx,cy,r in circles[0])
    if home:region['note']='홈 버튼처럼 보이는 원형이 남아 있습니다. 실제 분해 상태와 다릅니다. 형태로 추정한 화살표도 확인하세요.'
    region['home']=home
    result={}
    for i in range(4):
        if home and i>=2:continue
        heat_i=common[i]
        other=np.max(np.delete(common,i,axis=0),axis=0)
        diff=heat_i-other
        cand=valid & expected[i] & (heat_i>.16) & (heat_i>np.median(heat_i)+.065) & (diff>.012)
        if i==0:cand &= (dark>.54)&(texture<.65)
        if i==1:cand &= (texture>.16)|(light>.45)
        if i>1:cand &= (dark>.49)
        if not np.any(cand):continue
        thick=cv.distanceTransform(cand.astype('uint8'),cv.DIST_L2,5)
        if thick.max()<max(2,.012*w):continue
        ranked=(scores[i]+.25*diff+.16*thick/thick.max())*cand
        row,col=np.unravel_index(ranked.argmax(),ranked.shape)
        result[i]=(float(x+col)/(pic.shape[1]-1),float(y+row)/(pic.shape[0]-1))
    # A battery is large, dark, relatively smooth, and tall. The same area may
    # also score as a motor in CLIPSeg. Reject a competing label if it cannot fit.
    body=(valid & (dark>.58)&(texture<.57)&(evidence[0,0]>.50)).astype('uint8')
    body=cv.morphologyEx(body,cv.MORPH_CLOSE,np.ones((7,7),'uint8'))
    blobs=cv.findContours(body,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]
    def put(idx,xx,yy):
        result[idx]=(float(x+xx)/(pic.shape[1]-1),float(y+yy)/(pic.shape[0]-1))
    if blobs:
        big=max(blobs,key=cv.contourArea)
        l,t,b,d=cv.boundingRect(big)
        if d>.37*h and .27*w<b<.73*w and d>1.25*b and l+b*.5<.55*w and cv.contourArea(big)>.63*b*d:
            depth=cv.distanceTransform(body,cv.DIST_L2,5)
            rr,cc=np.unravel_index(depth[t:t+d,l:l+b].argmax(),(d,b))
            put(0,l+cc,t+rr)
    # Use only enclosed, high-fill regions next to or below a detected battery.
    if 0 in result:
        candidates=[]
        opened=[cv.morphologyEx(np.uint8(gray<z)*255,cv.MORPH_OPEN,np.ones((8,8),'uint8')) for z in (.14,.19,.27,.39)]
        for binary in [cv.Canny(np.uint8(gray*255),35,95),*opened]:
            for contour in cv.findContours(binary,cv.RETR_LIST,cv.CHAIN_APPROX_SIMPLE)[0]:
                l,t,b,d=cv.boundingRect(contour)
                cx,cy=l+b//2,t+d//2
                if min(b,d)<w*.12 or b*d>.24*w*h or cv.contourArea(contour)<.78*b*d:continue
                if not valid[cy,cx]:continue
                darkness=np.median(dark[t:t+d,l:l+b])
                if cx>.57*w and .24*h<cy<.70*h and d>1.35*b and darkness<.47 and peaks[1,cy,cx]>.28:
                    put(1,cx,cy)
                if cy<.70*h or cy>.91*h or darkness<.66 or not .068*h<d<.19*h:continue
                if cx>.55*w and .7<b/d<1.65 and peaks[3,cy,cx]>.05:candidates.append((3,b*d,cx,cy))
                if cx<.52*w and 1.7<b/d<3.9 and peaks[2,cy,cx]>.06:candidates.append((2,b*d,cx,cy))
        for idx,_,cx,cy in sorted(candidates):put(idx,cx,cy)
        if 1 in result:
            shield=valid & (u>.55)&(v<.7)&(light>.52)&(peaks[1]>.38)
            distance=cv.distanceTransform(np.uint8(shield),cv.DIST_L2,5)
            if distance.max()>w*.045:
                rr,cc=np.unravel_index(distance.argmax(),distance.shape)
                put(1,cc,rr)
    return result
