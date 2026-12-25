"""Localized image evidence only. No subject labels or preset geometry."""
from functools import lru_cache
import json,re,math
import numpy as np,cv2 as cv
import qwen as q
from PIL import Image
ROOT=q.ROOT/'clipseg31'
@lru_cache(1)
def bpe():
    model=json.loads((ROOT/'tokenizer.json').read_text('utf8'))['model']
    return model['vocab'],{tuple(z.split()):i for i,z in enumerate(model['merges'])}
def encode(text):
    vocab,ranks=bpe()
    ids=[49406]
    # Component queries are English as specified by the planner grammar.
    for word in re.findall(r"[a-z]+|[0-9]|[^\sa-z0-9]+",text.lower()):
        pieces=list(word);pieces[-1]+='</w>'
        while len(pieces)>1:
            pair=min(zip(pieces,pieces[1:]),key=lambda z:ranks.get(z,1e9))
            if pair not in ranks:break
            new=[];i=0
            while i<len(pieces):
                if tuple(pieces[i:i+2])==pair:new.append(''.join(pair));i+=2
                else:new.append(pieces[i]);i+=1
            pieces=new
        ids.extend(vocab[t] for t in pieces)
    return np.array([ids[:76]+[49407]],dtype='int64')
def pin(maps,i):
    # Reject diffuse detections and peaks shared with another part.
    a=maps[i]
    base=float(np.median(a));top=float(np.percentile(a,99.87))
    if top<.16 or top-base<.115:return None
    competitors=np.max(np.delete(maps,i,axis=0),axis=0)
    diff=a-competitors
    mask=((a>max(.135,base+.54*(top-base)))&(diff>.023)).astype('uint8')
    n,reg,stats,_=cv.connectedComponentsWithStats(mask)
    best=None
    for k in range(1,n):
        area=stats[k,cv.CC_STAT_AREA]
        if not 35<=area<.58*mask.size:continue
        inside=(reg==k).astype('uint8')
        thickness=cv.distanceTransform(np.pad(inside,1),cv.DIST_L2,5)[1:-1,1:-1]
        score=inside*(a+.55*diff+.1*thickness/max(1.,thickness.max()))
        y,x=np.unravel_index(score.argmax(),score.shape)
        conf=float(score[y,x])*min(1.,area/110)
        if best is None or conf>best[0]:best=(conf,(float(x)/(a.shape[1]-1),float(y)/(a.shape[0]-1)))
    return best
def extract(maps):
    ordered=[]
    for i in range(len(maps)):
        point=pin(maps,i)
        if point:ordered.append((*point,i))
    result={}
    for conf,pt,i in sorted(ordered,reverse=True):
        if all(math.dist(pt,xy)>.065 for xy in result.values()):result[i]=pt
    return result
def silhouette(heat):
    peak=float(np.percentile(heat,99.7))
    if peak<.38:return None
    mask=(heat>=max(.24,.45*peak)).astype('uint8')
    n,ids,stats,_=cv.connectedComponentsWithStats(mask)
    if n<2:return None
    k=1+stats[1:,cv.CC_STAT_AREA].argmax()
    if not .04<stats[k,cv.CC_STAT_AREA]/heat.size<.96:return None
    outline=max(cv.findContours((ids==k).astype('uint8'),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0],key=cv.contourArea)
    return cv.drawContours(np.zeros_like(mask),[outline],-1,1,-1)
def inside(points,mask):
    if mask is None:return dict(points)
    h,w=mask.shape
    return {i:(x,y) for i,(x,y) in points.items() if mask[round(y*(h-1)),round(x*(w-1))]}
def find(image,parts,stop,update,debug=False,subject=None,region=None):
    if min(q.memory())<.85:raise MemoryError('인식 메모리 대기')
    import models
    ort=models.ort
    path=ROOT/'onnx/model_quantized.onnx'
    if path.stat().st_size!=139115836:raise ValueError('CLIPSeg 파일 확인')
    cfg=ort.SessionOptions()
    cfg.log_severity_level=3;cfg.intra_op_num_threads=3;cfg.inter_op_num_threads=1
    cfg.enable_cpu_mem_arena=False;cfg.enable_mem_pattern=False
    cfg.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    im=np.asarray(Image.fromarray(image).resize((352,352),Image.Resampling.BILINEAR),'f')/255.
    im=((im-[.485,.456,.406])/[.229,.224,.225]).astype('f').transpose(2,0,1)[None].copy()
    maps=[]
    sess=ort.InferenceSession(str(path),cfg,providers=['CPUExecutionProvider'])
    queries=list(parts)+([subject] if subject else [])
    for i,term in enumerate(queries):
        q.guard(stop)
        update(72+int(17*i/len(queries)),f'CLIPSeg · 위치 확인 {i+1}/{len(parts)}' if i<len(parts) else '본체 윤곽과 부품 위치 비교')
        if q.memory()[1]<.55:raise MemoryError('인식 중단')
        if not term.isascii():
            maps.append(np.zeros((352,352),'f'));continue
        ids=encode(term)
        values=sess.run(None,dict(input_ids=ids,pixel_values=im,attention_mask=np.ones_like(ids)))[0].reshape(352,352)
        maps.append(1/(1+np.exp(-np.clip(values,-30,30))))
    del sess
    maps=np.array(maps)
    if debug:print([(name,round(float(m.max()),3),round(float(np.median(m)),3)) for name,m in zip(parts,maps)])
    if region is not None:region["maps"]=maps
    if not subject:return extract(maps)
    mask=silhouette(maps[-1])
    if region is not None:region['mask']=mask
    return inside(extract(maps[:-1]),mask)
