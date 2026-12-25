import unittest,threading
from pathlib import Path
import numpy as np,cv2 as cv
import scene28 as s,flow34,ink32,read33,letters24 as t
req=Path(__file__).with_name('label34.txt').read_text('utf8').strip()
content=req.split(': ')[1]
def compact(v):return ''.join(v.split())
def generate(p):
    return s.generate(p,42,'정사각형',False,threading.Event(),lambda *_:None)
class Placement(unittest.TestCase):
    def test_multi(self):
        text='\n'.join('여름의 기록 '+str(i) for i in range(1,9))
        p,_=read33.plan(text,True,True,threading.Event(),lambda *_:None)
        self.assertEqual(s.parse_prompt(p)[1]['groups'],[text])
        a=generate('컵에\n'+text)
        self.assertEqual(a['layout']['lines'],text.splitlines())
    def test_quoted(self):
        value='오늘은 맑음\n내일은 비\n다음 주 여행\n봄 소풍\n여름 방학\n겨울 여행'
        _,spec=s.parse_prompt('컵에 “'+value+'”')
        self.assertEqual(spec['text'],value)
    def test_forms(self):
        self.assertGreater(len(compact(content)),100)
        for name in ('흰 머그컵','하얀 공','흰 물병','원형 간판'):
            with self.subTest(name=name):
                a=generate(name+'에 문구: '+content)
                self.assertEqual(compact(''.join(a['layout']['lines'])),compact(content))
                self.assertGreater(len(a['layout']['lines']),4)
                self.assertEqual(a['layout']['count'],len(compact(content)))
                self.assertEqual(a['pic'].shape,a['plain'].shape)
                changed=np.any(a['pic']!=a['plain'],axis=-1)
                self.assertTrue(changed.any())
                self.assertFalse(changed[a['records'][0]['surface']['mask']==0].any())
    def test_width(self):
        idx=next(i for i,r in enumerate(t.catalog()) if r['family']=='notosanskr')
        longword='가나다라마바사아자차카타파하'*10
        for text in [longword,content,'서울숲 04/12 안내\n'+longword+'\n마지막 문장']:
            ids=[idx]*len(compact(text))
            wide=flow34.wrap(text,ids,834,201);narrow=flow34.wrap(text,ids,260,750)
            self.assertLess(len(wide),len(narrow))
            for seq in [wide,narrow]:self.assertEqual(compact(''.join(seq)),compact(text))
    def test_switch(self):
        image=np.full((480,660,3),(220,232,244),'u1')
        quad=np.float32([[150,152],[510,131],[530,309],[155,329]])
        spec=s.parse_prompt('표지판에 “'+content+'”')[1]
        res,recs,bg=ink32.fit_layers(image,spec,[(quad,'직접 지정')])
        self.assertGreater(res.shape[0],image.shape[0])
        self.assertEqual(res.shape,bg.shape)
        self.assertEqual(compact(''.join(recs[0]['layout']['lines'])),compact(content))
    def test_doesnt_drop_text(self):
        huge='가'*480
        p,_=read33.plan(huge,True,False,threading.Event(),lambda *_:None)
        self.assertEqual(s.parse_prompt(p)[1]['text'],huge)
        im=np.zeros((300,300,3),'u1')
        quad=np.float32([[30,30],[62,30],[62,48],[30,48]])
        with self.assertRaises(ValueError):t.render(im,s.parse_prompt(p)[1],quad,erase=False)
if __name__=='__main__':unittest.main()
