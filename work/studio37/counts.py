from math import prod
import qwen as q,struct,json
def count(f):
    def read(fmt):return struct.unpack('<'+fmt,f.read(struct.calcsize('<'+fmt)))[0]
    def string():return f.read(read('Q')).decode()
    def skip(typ):
        if typ==8:f.seek(read('Q'),1)
        elif typ==9:
            dt,n=read('I'),read('Q')
            for _ in range(n):skip(dt)
        else:f.seek([1,1,2,2,4,4,4,1,0,0,8,8,8][typ],1)
    if f.read(4)!=b'GGUF':
        f.seek(0)
        js=json.loads(f.read(read('Q')))
        return sum(prod(v['shape']) for k,v in js.items() if k.startswith('model.diffusion_model.'))
    version=read('I'); n=read('Q')
    for _ in range(read('Q')):
        string();skip(read('I'))
    c=0
    for _ in range(n):
        name=string();c+=prod(read('Q') for _ in range(read('I')))
        read('I');read('Q')
    return c
for k in ('zimg','klein','xl','turbo'):
    with (q.ROOT/q.name(k)).open('rb') as f:print(k,count(f))
