"""Fit four shared ridge regressors from licensed-source COCO files. Local RAM bounded by tiling."""
import os
os.environ['OPENBLAS_NUM_THREADS']='6'
os.environ['OMP_NUM_THREADS']='6'
import time,gc
from dense24 import *
from scipy.linalg import cho_factor,cho_solve
from scipy.sparse import csr_matrix
cv.setNumThreads(5)
base=Path('cache24')
output=Path('fit24')
root=Path('../../outputs/PhotoSeed_18/engine')
def prepare():
    cfg=c.read(root);vocab={w:i for i,w in enumerate(cfg['vocabulary'])}
    idf=np.array(cfg['idf'],'f')
    hashes=set();ids=set()
    X=[];Z=[];ncap=0
    with (base/'spectra.tmp').open('wb') as sink:
        for sn in [1,2]:
            with np.load(base/f'set{sn}.npz') as a:
                imgs=a['images'];t=a['captions']
                keep=[]
                for j,(i,h) in enumerate(zip(a['ids'],a['hashes'])):
                    if i in ids or h in hashes:continue
                    ids.add(i);hashes.add(h);keep.append(j)
                    X.append(c.vector(t[j],vocab,idf))
                    Z.append(guide_layout(imgs[j]));ncap+=len(t[j].splitlines())
                for j in range(0,len(keep),32):
                    batch=imgs[keep[j:j+32]].transpose(0,3,1,2).reshape(-1,65536).astype('f')-127.5
                    had(batch).astype('<f2').tofile(sink)
                del imgs,t
                print('photos',len(X),flush=True)
    np.savez(base/'inputs.npz',x=np.stack(X),z=np.stack(Z),captions=ncap)
def run():
    output.mkdir(exist_ok=True)
    if not (base/'inputs.npz').exists():prepare()
    with np.load(base/'inputs.npz') as g:x,z,ncap=g['x'],g['z'],int(g['captions'])
    y=np.memmap(base/'spectra.tmp',dtype='<f2',mode='r',shape=(len(x),P))
    print('total',x.shape,ncap,flush=True)
    n=min(4000,len(x))
    assert len(x)>8000
    order=np.random.default_rng(2874).permutation(len(x))
    stamp=time.monotonic()
    fp=output/'progress.json'
    done=json.loads(fp.read_text()) if fp.exists() else []
    assert not (output/MODEL).exists()
    for b in range(len(done),BAGS):
        ids=np.sort(np.take(order,np.arange(n)+b*len(x)//BAGS,mode='wrap'))
        rng=np.random.default_rng(240+b)
        u=features(x[ids],z[ids]+.04*rng.standard_normal((n,c.C),dtype='f'),b)
        gram=u.T@u
        gram.flat[::H+1]+=n*.18
        inv=np.ascontiguousarray(cho_solve(cho_factor(gram,lower=True,overwrite_a=True),u.T))
        del gram,u
        print('fit',b,round(time.monotonic()-stamp,1),flush=True)
        path=output/'train.tmp'
        out=np.memmap(path,'<f2','w+' if b==0 else 'r+',shape=(BAGS,H,P))
        nz=0
        for j in range(0,P,8192):
            data=y[ids,j:j+8192]
            d=cv.convertFp16(data.view('<i2'))
            mat=inv@d
            if not np.isfinite(mat).all() or np.abs(mat).max()>65000:raise ValueError('range')
            half=cv.convertFp16(mat)
            nz+=int(np.count_nonzero(half.view('<u2')&32767))
            out[b,:,j:j+8192]=half.view('<f2')
            del d,mat,half,data
            if j%65536==0:print('band',j,round(time.monotonic()-stamp,1),flush=True)
        out.flush();del out
        done.append(nz)
        (output/'pending').write_text(json.dumps(done));(output/'pending').replace(fp)
        print('done',b,nz,round(time.monotonic()-stamp,1),flush=True)
    path=output/'train.tmp'
    with path.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
    assert sum(done)>10**9
    (output/META).write_text(json.dumps(dict(version=24,dims=[BAGS,H,P],stored=BAGS*H*P,nonzero=sum(done),per_block=done,photos=len(x),captions=ncap,samples_per_block=n,sha256=h),indent=2))
    path.replace(output/MODEL)
    print(h,flush=True)
if __name__=='__main__':run()
