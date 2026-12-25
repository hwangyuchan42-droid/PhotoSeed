import os,sys
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
root=Path(__file__).resolve().parent
weights=root/'weights'
if not weights.exists() and not getattr(sys,'frozen',False):weights=root.parent/'studio15'/'weights'
if not getattr(sys,'frozen',False):sys.path.insert(0,str(root.parent/'intent13'/'lib'))
import cv2 as cv
import numpy as np
import onnxruntime as ort
cv.ocl.setUseOpenCL(False)
cv.setNumThreads(3)
sessions={}
def net(key):
    if key not in sessions:
        cfg=ort.SessionOptions()
        cfg.intra_op_num_threads=min(6,os.cpu_count() or 2)
        cfg.inter_op_num_threads=1
        cfg.add_session_config_entry("session.intra_op.allow_spinning","0")
        cfg.enable_cpu_mem_arena=key!='lama'
        sessions[key]=ort.InferenceSession(str(weights/(key+'.onnx')),cfg,providers=['CPUExecutionProvider'])
    return sessions[key]

def encode(pic):
    h,w=pic.shape[:2];s=1024/max(h,w)
    u,v=round(w*s),round(h*s)
    a=cv.resize(pic,(u,v),interpolation=cv.INTER_AREA if s<1 else cv.INTER_LINEAR)
    b=np.zeros((1024,1024,3),'f')
    b[:v,:u]=(a.astype('f')-[123.675,116.28,103.53])/[58.395,57.12,57.375]
    return net('encoder').run(None,{'image':b.transpose(2,0,1)[None]})[0],(u/w,v/h),(h,w)

def predict(data,points):
    emb,scale,size=data
    coords=np.array([p[:2] for p in points],dtype='f')*scale
    labels=[p[2] for p in points]
    if 2 not in labels:
        coords=np.vstack([coords,[0,0]]);labels.append(-1)
    feeds=dict(image_embeddings=emb,point_coords=coords[None].astype('f'),point_labels=np.array([labels],'f'),
        mask_input=np.zeros((1,1,256,256),'f'),has_mask_input=np.zeros(1,'f'),orig_im_size=np.array(size,'f'))
    masks,scores=net('decoder').run(['masks','iou_predictions'],feeds)
    result=[]
    for i in ([0,1,2,3] if 2 in labels or len(points)>1 else [1,2,3]):
        m=(masks[0,i]>0).astype('uint8')
        value=float(scores[0,i])
        if i==0:value+=.18
        for x,y,k in points:
            if k in [0,1] and m[y,x]!=k:value-=1
        if m.mean()>.93:value-=.5
        if m.sum()>8:result.append((value,m))
    if not result:raise ValueError('선택한 물체를 찾지 못했습니다. 사각형을 그려 보세요.')
    return [m for _,m in sorted(result,key=lambda pair:-pair[0])]
