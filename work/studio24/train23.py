"""Fit a conditional generative model from scratch, without pretrained tensors."""
import os
os.environ['OPENBLAS_NUM_THREADS']='6'
os.environ['OMP_NUM_THREADS']='6'
from core23 import *
from scipy.linalg import cho_factor,cho_solve
from scipy.sparse import csr_matrix
from collections import Counter
import time,gc,sys
cv.setNumThreads(5)
root=Path('fit23')
def corpus():
    keys=set();seen=set();pics=[];texts=[]
    for z in sorted(Path('cache23').glob('set*.npz')):
        with np.load(z,allow_pickle=False) as a:
            for h,i,im,txt in zip(a['hashes'],a['ids'],a['images'],a['captions']):
                if h in seen or i in keys:continue
                keys.add(i);seen.add(h)
                pics.append(im);texts.append(str(txt))
    perm=np.random.default_rng(233).permutation(len(pics))
    assert len(perm)>8000
    return np.stack([pics[i] for i in perm]),[texts[i] for i in perm]
def unit(a):return a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-7)
def language(texts):
    counts=Counter()
    for s in texts:counts.update(sorted(set(words(s))))
    vs=[w for w,n in counts.most_common(V)]
    vocab={w:i for i,w in enumerate(vs)}
    assert len(vs)==V
    idf=np.array([(np.log((len(texts)+1)/(counts[w]+1))+1)**.62 for w in vs],'f')
    X=csr_matrix(np.stack([vector(t,vocab,idf) for t in texts]))
    # Spherical k-means on captions, with reproducible, separated starting centers.
    rng=np.random.default_rng(2317)
    centers=[]
    for _ in range(K):
        ix=rng.choice(len(texts),1024,replace=False)
        candidates=X[ix].toarray()
        c=unit(candidates.mean(0,keepdims=True))[0]
        if centers:
            affinity=(candidates@np.array(centers).T).max(1)
            cidx=(candidates@c-.65*affinity).argmax()
        else:cidx=(candidates@c).argmax()
        centers.append(candidates[cidx])
    T=np.stack(centers)
    for _ in range(21):
        sim=X@T.T
        bins=sim.argmax(1)
        members=csr_matrix((np.ones(len(texts),'f'),(bins,np.arange(len(texts)))),shape=(K,len(texts)))
        T=unit((members@X).toarray())
    print('topics',len(T),np.bincount(bins).min(),np.bincount(bins).max(),flush=True)
    return vs,idf,X,T
def fit_head(k,pics,vecs,sim,proj,fp32=False):
    # A photo can help neighbouring topics. Each head sees different examples.
    n=2400
    ids=np.argsort(-sim[:,k],kind='stable')[:n]
    im=pics[ids]
    x=vecs[ids].toarray()
    z=np.stack([cv.resize(a,(8,8),interpolation=cv.INTER_AREA) for a in im]).reshape(n,C).astype('f')
    z=(z-127.5)/62
    rng=np.random.default_rng(323+k)
    cv.setRNGSeed(32+k)
    _,labels,centers=cv.kmeans(z,B,None,(cv.TERM_CRITERIA_EPS|cv.TERM_CRITERIA_MAX_ITER,15,.002),1,cv.KMEANS_PP_CENTERS)
    size=np.bincount(labels[:,0],minlength=B)
    # Use distributions estimated from multiple photographs, never individual prototypes.
    valid=centers[size>=5]
    _,lab=cv.batchDistance(z,valid,cv.CV_32F,normType=cv.NORM_L2,K=1)
    lab=lab[:,0]
    size=np.bincount(lab,minlength=len(valid))
    W=np.zeros((len(valid),n),'f');W[lab,np.arange(n)]=1
    W/=size[:,None]
    mu=W@z
    sd=np.sqrt(np.maximum(W@(z*z)-mu*mu,.001))
    freq=unit(W@x)
    prior={'f':freq.astype('f2'),'m':mu.astype('f2'),'s':sd.astype('f2'),'w':size}
    A,D,b=proj
    z0=.65*z+.35*mu[lab]+.035*rng.standard_normal(z.shape,dtype='f')
    u=activate(x@A,z0@D,b)
    u[:,:C]=2*z0
    # Train the full RGB output layer by regularized least squares.
    gram=u.T@u
    gram.flat[::H+1]+=n*.16
    solve=cho_solve(cho_factor(gram,lower=True,overwrite_a=True,check_finite=False),u.T,check_finite=False)
    y=im.reshape(n,P).astype('f')
    avg=y.mean(axis=0)
    prior['avg']=avg
    y-=avg
    reg=solve@y
    if not np.isfinite(reg).all():raise ArithmeticError('Invalid parameters')
    if fp32:
        for i,j in zip(*np.where(reg==0)):
            reg[i,j]=solve[i].astype('d')@y[:,j].astype('d')
    return (reg if fp32 else reg.astype('<f2')),prior
def train():
    root.mkdir(exist_ok=True)
    pics,texts=corpus()
    count=len(texts)-400
    print('training',count,'held out',400,flush=True)
    vocab,idf,x,topics=language(texts[:count])
    meta=dict(version=23,dims=[K,H,P],training_photos=count,test_photos=400,captions=sum(len(s.splitlines()) for s in texts[:count]),vocabulary=vocab,idf=idf.tolist(),examples_per_topic=2400)
    del texts
    sim=x@topics.T;proj=project()
    stamp=time.monotonic()
    cache=root/'progress.json';partial=root/'partial.f16';nz=[]
    assert not (root/WEIGHT).exists()
    if cache.exists():
        prior=json.loads(cache.read_text())
        assert prior['config']==meta
        nz=prior['nonzero']
    with partial.open('r+b' if nz else 'wb') as writer:
        writer.seek(len(nz)*H*P*2)
        for k in range(len(nz),K):
            mat,stats=fit_head(k,pics,x,sim,proj)
            nz.append(int(np.count_nonzero(mat.view('<u2')&32767)))
            mat.tofile(writer);writer.flush()
            np.savez(root/f'head{k}.npz',**stats)
            tmp=root/'meta.tmp';tmp.write_text(json.dumps(dict(config=meta,nonzero=nz)));tmp.replace(cache)
            print(k+1,sum(nz),round(time.monotonic()-stamp,1),[vocab[i] for i in (-topics[k]).argsort()[:3]],flush=True)
            del mat,stats
    del pics,x;gc.collect()
    stats={'topics':topics}
    for k in range(K):
        with np.load(root/f'head{k}.npz') as data:
            for key in data.files:stats[key+str(k)]=data[key]
    assert sum(nz)>=1_000_000_000
    np.savez(root/PRIORS,**stats)
    partial.replace(root/WEIGHT)
    meta.update(stored=K*H*P,nonzero=sum(nz),checksums={})
    for name in (WEIGHT,PRIORS):
        with (root/name).open('rb') as f:meta['checksums'][name]=hashlib.file_digest(f,'sha256').hexdigest()
    (root/INDEX).write_text(json.dumps(meta))
if __name__=='__main__':train()
