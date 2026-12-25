"""Independent COCO shard 7, fixed seed, coarse RGB error. Batch float32 projection for evaluation."""
from dense24 import *
import time
cv.setNumThreads(4)
root=Path('../../outputs/PhotoSeed_18/engine')
def grid(im,w):return cv.resize(im,(w,w),interpolation=cv.INTER_AREA).astype('f')
with np.load('cache24/set7.npz') as data:
    captions=data['captions'];real=data['images']
x=[];z=[];old=[];truth=[]
for t,im in zip(captions,real):
    try:a,b,_=condition(t,36,root)
    except ValueError:continue
    x.append(a);z.append(b);truth.append(im)
    old.append(c.sample(t,36,root)[0])
n=len(old);print('evaluating',n,flush=True)
t=np.zeros((n,P),'f')
with (root/MODEL).open('rb') as f:
    for b in range(BAGS):
        U=features(np.stack(x),np.stack(z),b)
        for j in range(0,H,32):
            weights=cv.convertFp16(np.fromfile(f,'<i2',32*P).reshape(32,P))
            for i in range(0,P,8192):
                t[:,i:i+8192]+=cv.gemm(U[:,j:j+32],weights[:,i:i+8192],1,None,0)
            del weights
        print('block',b,flush=True)
new=[compose(had((item/BAGS).reshape(3,-1)).T.reshape(256,256,3)+127.5) for item in t]
stats={'photos':n,'seed':36}
for size in (8,64):
    def loadgrid(ims):return np.stack([grid(im,size) for im in ims])
    ref=loadgrid(truth)
    base=loadgrid(old);model=loadgrid(new)
    def err(ims):return ((ims-ref)**2).mean((1,2,3))
    scores=err(model);prev=err(base)
    stats[str(size)]={'PS23':float(prev.mean()),'PS24':float(scores.mean()),'wins':int((scores<prev).sum())}
print(stats)
Path('evaluation24.json').write_text(json.dumps(stats,indent=2))
