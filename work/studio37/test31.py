import unittest,threading
from unittest.mock import patch
from pathlib import Path
import numpy as np
from PIL import Image
import qwen as q,ground31 as g,paint31 as b,scene28 as s,unified31 as u,stream31
from xml.etree import ElementTree as ET
class Diagram(unittest.TestCase):
    def setUp(self):
        self.img=np.random.default_rng(65).integers(0,255,(320,320,3),dtype='uint8')
        self.prompt='생소한 물체의 구조를 2개 부분으로 보여줘'
        self.plan=('unfamiliar object',['part a','part b'],['물체','구성 가','하나입니다.','구성 나','둘입니다.'],'계획')
    def generate(self,**kw):
        return s.generate(self.prompt,3,'세로',True,threading.Event(),lambda *_:None,**kw)
    def test_once(self):
        cache={}
        with patch.object(u.plan,'analyze',return_value=self.plan),patch.object(b,'generate',return_value=(self.img,'zimg','Z-Image Turbo')) as painter,patch.object(g,'find',return_value={0:(.2,.41),1:(.8,.64)}) as locate,patch.object(q,'can_see',return_value=False):
            a=self.generate(cache=cache);self.generate(cache=cache)
            painter.assert_called_once();locate.assert_called_once()
            self.assertEqual(len(a['pictures']),1)
            self.assertIs(a['pictures'][0],self.img)
            self.assertIn('unfamiliar object',painter.call_args.args[0])
            self.assertEqual(a['unified']['count'],6154908736)
            self.assertEqual(len(ET.fromstring(s.poster.svg(a)).findall('{*}g')),2)
            for i,arrow in zip(a['target_ids'],a['arrows']):
                x,y,w,h=a['frame']
                ax,ay=arrow['line'][-1]
                self.assertAlmostEqual((ax-x)/(w-1),a['unified']['points'][i][0],places=2)
    def test_no_imaginary_points(self):
        with patch.object(u.plan,'analyze',return_value=self.plan),patch.object(b,'generate',side_effect=AssertionError),patch.object(g,'find',side_effect=MemoryError()),patch.object(q,'can_see',return_value=False):
            a=self.generate(photo=self.img,task=3)
            self.assertFalse(a['arrows']);self.assertEqual(a['unified']['count'],0)
            self.assertTrue(np.array_equal(self.img,a['pictures'][0]))
            r=u.render(a['guide'],'가로',self.prompt,self.img,a['unified'],{1:(.36,.2)})
            self.assertEqual(r['target_ids'],[1])
    def test_no_template(self):
        self.prompt='핸드폰의 구조를 나타내줘'
        with patch.object(u.plan,'analyze',return_value=self.plan) as llm,patch.object(b,'generate',side_effect=MemoryError) as painter:
            with self.assertRaises(MemoryError):self.generate()
            llm.assert_called_once();painter.assert_called_once()
    def test_evidence(self):
        maps=np.zeros((2,352,352),'f')
        self.assertFalse(g.extract(maps))
        maps[:,50:95,80:110]=.8
        self.assertFalse(g.extract(maps))
        maps[1]=0;maps[1,180:240,240:280]=.8
        self.assertEqual(len(g.extract(maps)),2)
        self.assertLess(g.extract(maps)[0][0],.35)
    def test_second_view(self):
        cache={}
        with patch.object(u.plan,'analyze',return_value=self.plan),patch.object(b,'generate',side_effect=[(self.img,'turbo','first'),(255-self.img,'turbo','next')]) as painter,patch.object(g,'find',side_effect=[{},{1:(.2,.3)}]),patch.object(q,'can_see',return_value=False):
            a=self.generate(cache=cache)
            self.assertEqual(a['target_ids'],[1])
            self.assertEqual(a['unified']['retry_seed'],4)
            self.assertTrue(np.array_equal(a['pictures'][0],255-self.img))
            self.assertNotEqual(*[c.args[0] for c in painter.call_args_list])
    def test_outline(self):
        heat=np.zeros((120,120),'f')
        heat[20:95,30:80]=.85
        heat[10:14,8:11]=.9
        pts={0:(.5,.45),1:(.08,.10)}
        self.assertEqual(g.inside(pts,g.silhouette(heat)),{0:(.5,.45)})
        self.assertIsNone(g.silhouette(heat*0))
    def test_vl(self):
        with patch.object(q,'run',return_value='{"p0":"100,120,160,200","p1":"hidden"}'):
            found=u.plan.locate(self.img,['part a','part b'],threading.Event())
        self.assertEqual(found,{0:(130/448,160/448)})
    def test_options(self):
        with patch.object(q,'missing',return_value=[]):
            self.assertEqual(list(b.options(7,10,True)),['zimg'])
            self.assertEqual(list(b.options(1,1,True)),[])
            self.assertEqual(list(b.options(1,1)),['turbo'])
            a=b.command('zimg','a device',13,Path('out.png'))
            self.assertIn(q.name('zimg'),a);self.assertNotIn(q.name('turbo'),a)
    def test_bpe(self):
        self.assertEqual(g.encode('a photo of a cat').tolist(),[[49406,320,1125,539,320,2368,49407]])
    def test_attention(self):
        a=np.random.default_rng(7).normal(size=(70,128)).astype('f')
        t=stream31.attention(a,a,a,2,True)
        np.testing.assert_allclose(t[0],a[0],atol=1e-5)
    def test_cancel(self):
        event=threading.Event();event.set()
        with self.assertRaises(InterruptedError):b.generate('',0,event,print)
if __name__=='__main__':unittest.main()
