"""One local diffusion job at a time. Never synthesize missing parts with icons."""
import qwen as q
from pathlib import Path
import numpy as np
from PIL import Image
import tempfile,time
COUNTS={'zimg':6154908736,'klein':3875544576,'xl':2567463684,'turbo':865910724}
ENGINES={
'zimg':('Z-Image Turbo','zvae',8,3.9,6.9,512),
'klein':('FLUX.2 Klein','fvae',4,4.1,6.4,448),
'xl':('SDXL-Turbo',None,2,2.1,4.3,512),
'turbo':('SD-Turbo',None,2,.72,0.84,384)}
def options(free,commit,strict=False):
    for key,(label,vae,steps,ram,limit,size) in ENGINES.items():
        if strict and key!='zimg':continue
        if free<ram or commit<limit or q.missing([key]+(['q3',vae] if vae else [])):continue
        yield key
def command(key,text,seed,path,gpu=False):
    name,vae,steps,_,_,size=ENGINES[key]
    args=[q.RUNTIME/('vk' if gpu else 'sd')/'sd-cli.exe']
    if vae:
        args+=['--diffusion-model',q.name(key),'--llm',q.name('q3'),'--vae',q.name(vae)]
    else:
        args+=['-m',q.name(key),'--type','f16','--prediction','eps','--scheduler','sgm_uniform']
    args+=['--backend','cpu,diffusion=vulkan0' if gpu else 'cpu','--params-backend','disk','--mmap','--disable-prefetch','--conditioning-cache-size',0,
        '--attn-type','flash','--sampling-method','euler','--cfg-scale',1,'--steps',steps,'--seed',seed,
        '-W',size,'-H',size,'-t',5,'--vae-tiling','--vae-tile-size',128 if size<=512 else 256,'--disable-image-metadata','-p',text,'-o',path]
    if key=='zimg':args+=['--max-ram',4.1]
    elif key=='klein':args+=['--max-ram',3.8]
    elif key=='xl':args[args.index('--type')+1]='q4_0'
    if gpu:args+=['--max-vram',2.6]
    if key=='zimg':
        # Combining the file mapping and CPU copy can starve the Qwen workspace.
        args.remove('--mmap')
        args[args.index('-t')+1]=6
        if any(k in text.lower() for k in ('upright portrait','smartphone','iphone','mobile phone')):
            args[args.index('-W')+1]=384
            args[args.index('-H')+1]=640
    return args
def generate(text,seed,stop,update,strict=False):
    q.guard(stop)
    import fast35
    free,commit=q.memory()
    if not strict and fast35.active() and not q.missing(['turbo']) and free>=1.2 and commit>=2.2:
        import mix26
        img,label=mix26.background(text,seed,stop,update)
        return img,'turbo',label
    if strict and q.missing(['zimg','q3','zvae']):raise FileNotFoundError('6B 생성용 모델 파일을 확인하세요.')
    for _ in range(60 if strict else 16):
        free,commit=q.memory()
        keys=list(options(free,commit,strict))
        if keys:break
        update(22,f'메모리 대기 · 가용 {free:.1f} / 할당 {commit:.1f} GiB')
        if stop.wait(.5):q.guard(stop)
    if not keys:
        raise MemoryError(('6B 전용은 여유 RAM 3.9 / 할당 여유 6.9 GiB 필요 · 전용 해제 가능' if strict else '그림 생성 여유 메모리가 부족합니다. 다른 앱을 닫고 같은 요청을 다시 실행하세요.'))
    errors=[]
    with tempfile.TemporaryDirectory(prefix='ps31-',dir=q.APP) as tmp:
        for i,key in enumerate(keys):
            name,vae,steps,_,_,size=ENGINES[key]
            if key=='turbo':
                from stream31 import Stream
                if q.memory()[1]<.80:raise MemoryError('픽셀을 만들 메모리가 부족합니다. 설명은 보관했습니다.')
                pic=Stream(stop).draw(text,seed,update,384 if min(q.memory())>=1.22 else 320,2)
                if pic.std()<2:raise ValueError('단색 출력입니다. 시드를 바꿔 주세요.')
                return pic,key,'SD-Turbo · 층별 읽기'
            gpu=not strict and free>=8 and commit>=9 and (q.RUNTIME/'vk'/'sd-cli.exe').is_file()
            for vk in ([True,False] if gpu else [False]):
                q.guard(stop)
                path=Path(tmp)/(key+str(vk)+'.png')
                label=name+' · '+('Vulkan' if vk else 'CPU')
                update(30+i*5,('재시도 · ' if errors else '')+label+f' · {size}px · {steps}단계')
                try:
                    cmd=command(key,text,seed,path,vk)
                    dims=tuple(cmd[cmd.index(opt)+1] for opt in ('-W','-H'))
                    update(35+i*5,f'{label} · {dims[0]} × {dims[1]} · {steps}단계')
                    if key=='zimg':
                        import watch32
                        watch32.sample(cmd,stop,update)
                    else:q.run(cmd,stop,3600)
                    with Image.open(path) as out:
                        if out.size!=dims:raise ValueError('잘못된 이미지 크기')
                        pic=np.array(out.convert('RGB'))
                    if pic.std()<2:raise ValueError('단색 출력')
                    return pic,key,label
                except InterruptedError:raise
                except (RuntimeError,MemoryError,ValueError,OSError) as e:
                    if strict:raise
                    errors.append(name+' '+str(e)[:95])
                    if min(q.memory())<.7:break
        raise RuntimeError('생성 중단 · '+errors[-1])
