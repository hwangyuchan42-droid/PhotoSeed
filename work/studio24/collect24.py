"""Fetch pinned public photo/caption shards. Never scan a user's own pictures."""
from pathlib import Path
import numpy as np, cv2 as cv, requests, tempfile, time,hashlib,json,sys
import pyarrow.parquet as pq
from concurrent.futures import ThreadPoolExecutor
M=json.loads(Path('manifest8.json').read_text('utf8'))
cv.setNumThreads(1)
def grab(i):
    name,size,sha=M['files'][i]
    for retry in range(3):
        handle=tempfile.TemporaryFile(dir='.')
        try:
            h=hashlib.sha256()
            with requests.get(M['base']+name,stream=True,timeout=70) as res:
                res.raise_for_status()
                for chunk in res.iter_content(1024**2):
                    handle.write(chunk);h.update(chunk)
                    if handle.tell()>size:raise ValueError('size')
            if handle.tell()!=size or h.hexdigest()!=sha:raise ValueError('checksum')
            handle.seek(0);return handle
        except Exception as err:
            handle.close()
            print('retry',i,type(err).__name__,flush=True)
            if retry==2:raise
            time.sleep(2+retry)
def process(i):
    path=Path('cache24')/f'set{i}.npz'
    if path.is_file():return
    print('fetching',i,flush=True)
    data=[];text=[];ids=[];hashes=[]
    with grab(i) as temp,pq.ParquetFile(temp) as f:
        for b in f.iter_batches(24,columns=['image','image_id']):
            if i==7 and len(data)>=100:break
            for row in b.to_pylist():
                if i==7 and len(data)>=100:break
                key=row['image_id']; pack=row.get('image')
                if key not in captions or not pack or not pack.get('bytes'):continue
                buf=pack['bytes']
                a=cv.imdecode(np.frombuffer(buf,'u1'),cv.IMREAD_COLOR)
                if a is None or min(a.shape[:2])<64:continue
                h,w=a.shape[:2];s=min(h,w);x=(w-s)//2;y=(h-s)//2
                pic=cv.resize(a[y:y+s,x:x+s],(256,256),interpolation=cv.INTER_AREA)
                if pic.std()<6:continue
                data.append(pic[:,:,::-1].copy());text.append(captions[key]);ids.append(key)
                hashes.append(hashlib.sha256(pic).hexdigest())
    tmp=path.with_suffix('.part')
    with tmp.open('wb') as g:np.savez(g,images=np.array(data),captions=np.array(text),ids=np.array(ids),hashes=np.array(hashes))
    tmp.replace(path);print(i,len(ids),flush=True)
if __name__=='__main__':
    Path('cache24').mkdir(exist_ok=True)
    captions={}
    with grab(0) as temp,pq.ParquetFile(temp) as f:
        for b in f.iter_batches(1024,columns=['image_id','captions']):
            for row in b.to_pylist():
                ss=[x['caption'].strip() for x in row['captions'] if x.get('caption','').strip()]
                if ss:captions[row['image_id']]='\n'.join(ss)
    print('caption sets',len(captions),flush=True)
    with ThreadPoolExecutor(1) as tp:list(tp.map(process,[int(i) for i in sys.argv[1:]] or [1,2]))
