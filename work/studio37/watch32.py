"""Keep the existing worker's timeout, cancellation and commit guard.
Parse only sd-cli progress lines. No estimated percentage based on wall time."""
import qwen as q, re, os, subprocess, tempfile, ctypes, time
def sample(cmd,stop,update):
    q.guard(stop)
    args=list(map(str,cmd))
    assert q.name('zimg') in args and '--diffusion-model' in args
    steps=int(args[args.index('--steps')+1])
    start=time.monotonic()
    with tempfile.TemporaryDirectory(dir=q.APP) as tmp:
        log=os.path.join(tmp,'run.log')
        with open(log,'wb') as out:
            if q.FROZEN:ctypes.windll.kernel32.SetDllDirectoryW(None)
            try:
                proc=subprocess.Popen(args,cwd=q.ROOT,env=dict(os.environ,HF_HUB_OFFLINE='1'),stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            finally:
                if q.FROZEN:ctypes.windll.kernel32.SetDllDirectoryW(str(q.HERE))
            n=0
            try:
                with open(log,'rb') as reader:
                    while proc.poll() is None:
                        q.guard(stop)
                        if q.memory()[1]<.72:raise MemoryError('Windows 메모리 보호 중단')
                        if time.monotonic()-start>5400:raise TimeoutError('90분 초과')
                        reader.seek(max(0,os.path.getsize(log)-4096))
                        tail=reader.read()
                        matches=re.findall(rb'\|\s*(\d+)/'+str(steps).encode()+rb'\s*-',tail)
                        if matches and n<int(matches[-1])<=steps:
                            n=int(matches[-1]);update(36+int(25*n/steps),f'Z-Image Turbo · 6.15B · {n}/{steps}단계')
                        if n==steps:
                            tiles=re.findall(rb'\|\s*(\d+)/(\d+)\s*-',tail)
                            if tiles and int(tiles[-1][1])>steps:
                                part,total=map(int,tiles[-1])
                                update(61+int(8*part/total),f'화면 복원 · {part}/{total}구역')
                        stop.wait(.65)
            finally:
                if proc.poll() is None:proc.kill();proc.wait()
        q.guard(stop)
        if proc.returncode:
            lines=open(log,'rb').read().decode('utf8','replace').splitlines()
            errors=[l for l in lines if '[E]' in l]
            raise RuntimeError('6.15B 중단 · '+' '.join((errors or lines)[-2:])[:200])
