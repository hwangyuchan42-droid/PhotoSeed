"""Optional relative-depth guidance for a subject travelling along a surface."""
import numpy as np
import cv2 as cv
from PIL import Image
import models,qwen

def depth(pic):
    if qwen.missing(['depth']):raise FileNotFoundError('engine에 깊이 모델이 없습니다.')
    cfg=models.ort.SessionOptions()
    cfg.intra_op_num_threads=4
    cfg.inter_op_num_threads=1
    cfg.enable_cpu_mem_arena=False
    session=models.ort.InferenceSession(str(qwen.ROOT/qwen.name('depth')),cfg,providers=['CPUExecutionProvider'])
    inp=session.get_inputs()[0]
    h,w=pic.shape[:2]
    scale=min(518/min(w,h),896/max(w,h))
    size=tuple(dim if isinstance(dim,int) else 14*max(4,round(v*scale/14)) for dim,v in zip(inp.shape[-2:][::-1],(w,h)))
    arr=np.asarray(Image.fromarray(pic).resize(size,Image.Resampling.BICUBIC),dtype='f')/255
    arr=(arr-np.array([.485,.456,.406],'f'))/np.array([.229,.224,.225],'f')
    z=session.run(None,{inp.name:np.ascontiguousarray(arr.transpose(2,0,1)[None])})[0].squeeze()
    if z.ndim!=2 or not np.isfinite(z).all():raise ValueError('깊이 추정 실패')
    lo,hi=np.percentile(z,[2,98])
    if hi-lo<1e-5:raise ValueError('물체 사이의 거리 차이가 불확실합니다.')
    return cv.resize(np.clip((z-lo)/(hi-lo),0,1).astype('f'),(w,h),interpolation=cv.INTER_LINEAR)
