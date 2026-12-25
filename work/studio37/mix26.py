"""Optional on-device SD-Turbo path. Never called by pure mode."""
import fast35,tempfile,cv2 as cv
from pathlib import Path
from PIL import Image
import numpy as np
import qwen as q
from functools import lru_cache
cache=None
def background(prompt,seed,stop,update,source=None,component=False):
    global cache
    q.guard(stop)
    quick=fast35.active() and not q.missing(["turbo"])
    sig=quick,prompt,seed,None if source is None else source.tobytes(),component
    if cache and cache[0]==sig:return cache[1].copy(),cache[2]+' 재사용'
    if q.missing(['xl','turbo'])==['xl','turbo']:raise FileNotFoundError('engine 폴더에 생성 모델이 없습니다. 자체 모델을 선택하세요.')
    with tempfile.TemporaryDirectory(prefix='ps26-') as td:
        path=Path(td)
        dst=path/'scene.png'
        free,commit=q.memory()
        if free<1.2 or commit<2.2:raise MemoryError('메모리 여유가 부족합니다. 다른 앱을 닫거나 자체 모델을 선택하세요.')
        gpu=free>7.5 and commit>9 and (q.RUNTIME/'vk'/'sd-cli.exe').is_file()
        attempts=[]
        if not quick and not q.missing(['xl']) and free>=3.4 and commit>=4.1 and (not component or gpu or q.missing(['turbo'])):
            if gpu:attempts.append(('xl',True))
            attempts.append(('xl',False))
        if not q.missing(['turbo']):attempts.append(('turbo',False))
        if not attempts:raise MemoryError('SDXL을 실행할 메모리가 부족합니다. 자체 모델로 다시 시도하세요.')
        for i,(key,attempt) in enumerate(attempts):
            q.guard(stop)
            backend='Vulkan' if attempt else 'CPU'
            name='SDXL-Turbo' if key=='xl' else 'SD-Turbo'
            update(39+i*6,name+'  ·  '+('배경 생성 중' if source is None else '초안 정리 중')+'  ·  '+backend)
            n=512 if key=='xl' else 320 if component else 384
            file=path/(key+backend+'.png')
            args=[q.RUNTIME/('vk' if attempt else 'sd')/'sd-cli.exe','-m',q.name('turbo'),'--backend','cpu,diffusion=vulkan0' if attempt else 'cpu','--params-backend','disk','--type','f16','--mmap','--attn-type','flash','--prediction','eps','--scheduler','sgm_uniform','--sampling-method','euler','--cfg-scale',1,'--steps',2,'--seed',seed,'--vae-tiling','--vae-tile-size',256,'-W',n,'-H',n,'-t',5,'--disable-image-metadata','-p',prompt,'-o',file,'--disable-prefetch','--conditioning-cache-size',0]
            args[2]=q.name(key)
            args[args.index('--steps')+1]=2 if source is not None else 1
            args[args.index('--vae-tile-size')+1]=128
            if attempt:args+=['--max-vram','2.75']
            elif min(free,commit)<7:args+=['--tensor-type-rules',r'^model\.diffusion_model\..*\.weight=q4_0']
            if source is not None:
                init=path/'draft.png'
                Image.fromarray(source).resize((n,n),Image.Resampling.LANCZOS).save(init)
                args+=['-i',init,'--strength',.76]
            try:
                q.run(args,stop,300 if quick else 1200)
                q.guard(stop)
                with Image.open(file) as im:
                    a=np.array(im.convert('RGB'))
                if a.std()<1:raise RuntimeError('배경에 색 변화가 없습니다. 시드를 변경하세요.')
                label=name+' · '+backend
                cache=sig,a,label
                return a.copy(),label
            except InterruptedError:raise
            except (MemoryError,RuntimeError,OSError) as exc:
                if i+1==len(attempts):raise
                update(42+i*6,name+' 재시도 준비 · '+str(exc)[:52])
                free,commit=q.memory()
def setting(text):
    scene='an empty oak tabletop, softly blurred warm cafe window in the distance'
    for word,style in [('대리석','empty white marble countertop, luxury kitchen'),('바다','empty wooden table overlooking a beach, blue ocean'),('숲','empty wooden tabletop overlooking blurred green trees'),('야경','empty table by a window looking out at city lights at night'),('스튜디오','empty seamless warm gray studio floor')]:
        if word in text:scene=style
    return 'photo of '+scene+', foreground clear empty surface, shallow depth of field, soft side lighting, no objects, no text'
if __name__=='__main__':
    import threading
    a,label=background(setting(''),36,threading.Event(),print)
    print(label)
    Image.fromarray(a).save('sdtest.png')
