"""Shared global RGB regression with a separable orthonormal Walsh basis."""
from pathlib import Path
import json,hashlib
import cv2 as cv
import numpy as np
import core23 as c
H=2048
P=3*256*256
BAGS=4
MODEL='PS24_Spectrum.f16'
META='PS24_Spectrum.json'
def had(x):
    # normalised Walsh transform on the last dimension, its own inverse
    x=np.ascontiguousarray(x,dtype=np.float64 if x.dtype==np.float64 else np.float32)
    k=1
    while k<x.shape[-1]:
        a=x.reshape(-1,2,k)
        tmp=a[:,0].copy()
        np.add(tmp,a[:,1],out=a[:,0])
        np.subtract(tmp,a[:,1],out=a[:,1])
        k*=2
    x/=np.sqrt(np.float32(k))
    return x
def features(x,z,b):
    rng=np.random.default_rng(14241+b)
    W=rng.standard_normal((c.V,1280),dtype='f')*.87
    Z=rng.standard_normal((c.C,1280),dtype='f')*.086
    phase=rng.uniform(-np.pi,np.pi,1280).astype('f')
    xt=cv.gemm(x,W,1,None,0)
    zt=cv.gemm(z,Z,1,None,0)
    hidden=np.cos(xt+zt+phase)
    hidden[:,:384]=xt[:,:384]
    return np.concatenate((np.concatenate((2*z,np.tanh(z*1.6),np.abs(z),np.sin(zt[:,:192])),1),hidden),1)
def guide_layout(image):
    return (cv.resize(image,(8,8),interpolation=cv.INTER_AREA).reshape(-1).astype('f')-127.5)/62
def condition(prompt,seed,root,guide=None):
    m=c.read(root)
    x,words=c.text_features(prompt,m)
    rng=np.random.default_rng(seed)
    with np.load(root/c.PRIORS,allow_pickle=False) as pri:
        k=int((pri['topics']@x).argmax())
        freq=pri['f'+str(k)].astype('f')
        means=pri['m'+str(k)].astype('f')
        sd=pri['s'+str(k)].astype('f')
        sizes=pri['w'+str(k)].astype('f')
    score=freq@x
    probs=np.exp((score-score.max())/max(.02,score.std()*.65))*sizes**.4
    j=rng.choice(len(probs),p=probs/probs.sum())
    z=means[j]+.14*sd[j]*rng.standard_normal(c.C,dtype='f')
    if guide is not None:z=guide_layout(guide)
    return x,z,words
def load(root):
    root=Path(root)
    if not (root/META).is_file() or not (root/MODEL).is_file():
        raise FileNotFoundError('engine 폴더에 PS24_Spectrum 모델 두 파일이 필요합니다.')
    m=json.loads((root/META).read_text('utf8'))
    if m['dims']!=[BAGS,H,P] or m['version']!=24 or (root/MODEL).stat().st_size!=BAGS*H*P*2:
        raise ValueError('PS24 가중치 파일의 크기 또는 버전을 확인하세요.')
    return m
def decode(prompt,seed,root,stop=None,hint=None,guide=None,trace=None):
    meta=load(root)
    try:x,z,words=condition(prompt,seed,root,guide)
    except ValueError as err:
        if guide is None or '학습한 단어' not in str(err):raise
        x=np.zeros(c.V,'f');z=guide_layout(guide);words='참조 그림의 색 배치'
    if hint:hint('PS24 · 4개 출력층을 순서대로 읽습니다.')
    total=np.zeros(P,'d')
    with (Path(root)/MODEL).open('rb') as f:
        for i in range(BAGS):
            v=features(x[None],z[None],i)
            if trace is not None:trace.append(v[0])
            if hint:hint(f'PS24 · 공유 출력층 {i+1} / {BAGS}')
            for row in range(0,H,16):
                if stop is not None and stop.is_set():raise InterruptedError('중단했습니다.')
                w=cv.convertFp16(np.fromfile(f,'<i2',16*P).reshape(16,P))
                total+=np.einsum('i,ij->j',v[0,row:row+16],w,dtype='d')
                del w
    if not np.isfinite(total).all():raise ValueError('PS24 출력에 유효하지 않은 값이 있습니다.')
    pred=had((total/BAGS).reshape(3,-1)).T.reshape(256,256,3)+127.5
    return pred,words
def compose(pred,guide=None):
    if guide is not None:
        h,w=guide.shape[:2]
        base=cv.resize(pred,(w,h),interpolation=cv.INTER_CUBIC)
        # Preserve sharp boundaries and textures from the reference.
        smooth=cv.GaussianBlur(guide.astype('f'),(0,0),max(2,min(w,h)/64))
        base=guide.astype('f')+np.clip(.45*(base-smooth),-18,18)
    else:base=pred
    return np.clip(np.rint(base),0,255).astype('u1')
def sample(prompt,seed,root,stop=None,hint=None,guide=None):
    pred,text=decode(prompt,seed,root,stop,hint,guide)
    return compose(pred,guide),text
