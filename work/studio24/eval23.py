"""Paired-caption sanity check. Measures coarse layout only, never accuracy or perceived quality."""
from train23 import corpus
from core23 import *
import time
def grid(a):return cv.resize(a,(8,8),interpolation=cv.INTER_AREA).astype('f')
def main():
    root=Path('fit23');m=read(root)
    pics,texts=corpus()
    pics=pics[-400:].copy();texts=texts[-400:]
    rng=np.random.default_rng(2355)
    shuffled=rng.permutation(len(pics))
    results=[];used=[];start=time.monotonic()
    for i,t in enumerate(texts):
        try:im,desc,k=sample(t,2026,root)
        except ValueError as e:
            if '학습한 단어' not in str(e):raise
            continue
        used.append(k);results.append(grid(im))
    assert len(used)==len(pics)
    a=np.stack(results);b=np.stack([grid(im) for im in pics])
    def loss(y):return ((a-y)**2).mean((1,2,3))
    match=loss(b)
    mismatch=np.array([loss(b[rng.permutation(len(b))]) for j in range(500)])
    stats=dict(used=len(a),unique_heads=len(set(used)),caption_pairs_8x8_mse=float(match.mean()),shuffled_8x8_mse=float(mismatch.mean()),improvement_pct=float(100*(1-match.mean()/mismatch.mean())),runtime_seconds=time.monotonic()-start)
    print(stats,flush=True)
    Path('evaluation23.json').write_text(json.dumps(stats,indent=2))
if __name__=='__main__':main()
