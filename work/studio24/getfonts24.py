"""Download Google Fonts OFL families into local application data. No OS installation."""
from pathlib import Path
import requests, re, hashlib, json, io, time
from concurrent.futures import ThreadPoolExecutor
from fontTools.ttLib import TTFont
dest=Path('../../outputs/PhotoSeed_18/engine/Fonts24')
families={
'sans':'notosanskr nanumgothic nanumgothiccoding gothicA1 gowundodum ibmplexsanskr dohyeon jua dongle blackhansans sunfloweR gugi stylish gamjaflower roboto montserrat inter oswald anton barlow bebasneue fjallaone opensans raleway poppins',
'serif':'notoserifkr nanummyeongjo gowunbatang songmyung hahmlet eastseadokdo playfairdisplay lora librebaskerville ebgaramond cinzel merriweather bitter abrilfatface dmserifdisplay crimsontext',
'hand':'nanumbrushscript nanumpenscript gaegu hiMelody singlEday dokdo cuteFont poorstory yeonsung kiranghaerang blackandwhitepicture gamjaflower grandifloraone bagelFatOne orbit moiraione sunflower pacifico caveat dancingScript satisfy permanentmarker indieflower lobster sacramento',
}
def get(url):
    for i in range(3):
        try:
            r=requests.get(url,timeout=(10,90))
            if r.status_code==404:raise FileNotFoundError(url)
            r.raise_for_status()
            return r.content
        except requests.RequestException:
            if i==2:raise
            time.sleep(2)
def fetch(pair):
    fam,style=pair
    path=dest/fam
    if (path/'info.json').exists():return
    base='https://raw.githubusercontent.com/google/fonts/main/ofl/'+fam+'/'
    try:
        meta=get(base+'METADATA.pb').decode()
        names=re.findall('filename: "([^"/]+[.]ttf)"',meta)
        names=[x for x in names if 'italic' not in x.lower()]
        if not names:return
        fn=min(names,key=lambda n:0 if 'Regular' in n else 1)
        if not re.fullmatch(r'[a-zA-Z0-9.,_ \[\]-]+\.ttf',fn):return
        license=get(base+'OFL.txt')
        if b'OPEN FONT LICENSE' not in license.upper():return
        data=get(base+fn)
        f=TTFont(io.BytesIO(data)); codes=sorted(f.getBestCmap())
        assert len(codes)>64
        ranges=[]
        for c in codes:
            if ranges and ranges[-1][1]+1==c:ranges[-1][1]=c
            else:ranges.append([c,c])
        rec=dict(family=fam,name=f['name'].getDebugName(1),style=style,ko=0xAC00 in codes,sha=hashlib.sha256(data).hexdigest(),file=fn,url=base+fn,ranges=ranges)
        path.mkdir(exist_ok=True)
        (path/fn).write_bytes(data);(path/'OFL.txt').write_bytes(license)
        (path/'info.json').write_text(json.dumps(rec))
        print(fam,len(data),flush=True)
    except Exception as err:print(fam,type(err).__name__,flush=True)
if __name__=='__main__':
    dest.mkdir(parents=True,exist_ok=True)
    chosen={f:s for s,row in families.items() for f in row.lower().split()}
    with ThreadPoolExecutor(4) as pool:list(pool.map(fetch,chosen.items()))
    print('total',len(list(dest.glob('*/info.json'))))
