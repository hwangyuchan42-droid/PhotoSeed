from pathlib import Path
import sys,json,hashlib,shutil,zipfile
from PIL import Image
from xml.etree import ElementTree as ET
out=Path('../../outputs/PhotoSeed_18')
def dest(ext):
    path=out/('PhotoSeed_37'+ext)
    if path.exists():raise FileExistsError(path)
    return path
def copy(src,ext):
    path=dest(ext)
    shutil.copyfile(src,path)
    assert path.read_bytes()==Path(src).read_bytes()
files='test32.py watch32.py anatomy32.py test31.py planner31.py unified31.py stream31.py paint31.py ground31.py counts.py diagram29.py studio28.py scene28.py relief27.py poster28.py models.py space19.py PhotoSeed_28.spec spectrum25.cpp spectrum25.dll files.json logo.gif qwen.py mix26.py test26.py test28.py sdtest.png caption23.py core23.py dense24.py fast25.py letters24.py surface25.py type24.py'.split()
guide=Path('Guide37.txt').read_text('utf8')
files.extend(['letterfit37.py','test37.py','awning36.py','shop36.py','test36.py','sign35.py','fast35.py','test35.py','ceramic35.py','flow34.py','test34.py','label34.txt','read33.py','sheet33.py','test33.py','menu.txt','phoneB.py','ink32.py','finish32.py','adjust32.py','testink32.py'])
if sys.argv[1]=='app':
    src=dest('_Source.zip')
    with zipfile.ZipFile(src,'x',zipfile.ZIP_DEFLATED) as z:
        for f in files+list(Path('fit26').glob('*')):z.write(f)
        z.writestr('README.txt',guide.encode('utf-8-sig'))
        z.writestr('BUILD.txt',Path('BUILD.txt').read_text('utf8'))
    with zipfile.ZipFile(src) as z:assert z.testzip() is None
    dest('_Guide.txt').write_text(guide,'utf-8-sig')
    copy('dist37/PhotoSeed_37/PhotoSeed_37.exe','.exe')
