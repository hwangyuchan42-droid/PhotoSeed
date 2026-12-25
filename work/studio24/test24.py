import unittest
from unittest.mock import patch
import models
import dense24 as d, letters24 as l, type24 as f, create19 as g
import cv2 as cv, numpy as np
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
import threading
def fixture():
    im=Image.new('RGB',(760,294),(235,217,187))
    ImageDraw.Draw(im).text((380,144),'OLD CAFE',fill=(34,29,23),font=ImageFont.truetype('C:/Windows/Fonts/arialbd.ttf',102),anchor='mm')
    quad=np.float32([[45,53],[708,53],[708,240],[45,240]])
    return np.asarray(im),quad
class Check(unittest.TestCase):
    def test_old(self):
        a,q=fixture()
        b,n,clean=l.render(a,l.parse('빈티지 간판에 “봄날 카페”')[1],q,sign=True)
        self.assertIn('기존 획 제거',n)
        self.assertGreater(float(clean.mean()),float(a.mean()))
        self.assertTrue(np.array_equal(a[:40],b[:40]))
        self.assertGreater(np.abs(clean.astype('f')-b).mean(),3)
    def test_alphabet(self):
        for text in ('카페 “학교 2026”','간판에 「바람🌈」','커피 “사라진 글자','“a\u200db”'):
            if '학교' in text:self.assertEqual(l.parse(text)[1]['text'],'학교 2026')
            else:self.assertRaises(ValueError,l.parse,text)
        self.assertEqual(f.normalized('가'),'가')
        self.assertTrue(np.isfinite(f.classifier()[-1]).all())
    def test_mixed(self):
        a,q=fixture();req=l.parse('네온 간판에 “봄 SEOUL 17”')[1]
        ids=f.choose(req['text'],req,a,[])
        self.assertEqual(len(ids),8)
        for ch,i in zip('봄SEOUL17',ids):
            self.assertTrue(f.covers(f.catalog()[i],ch))
            self.assertTrue(f.glyph(i,ch)[0].any())
        q[1,1]+=30
        b,n,_=l.render(a,req,q)
        self.assertIn('8자',n)
        self.assertRaises(ValueError,l.render,a,req,q/12)
        self.assertRaises(ValueError,l.render,a,req,q,protect=np.ones(a.shape[:2],'u1'))
    def test_bags(self):
        m=d.load(g.q.ROOT)
        self.assertGreater(m['nonzero'],10**9)
        self.assertEqual(m['dims'],[4,2048,196608])
        ev=threading.Event();ev.set()
        self.assertRaises(InterruptedError,d.decode,'airplane',36,g.q.ROOT,ev)
    def test_signal(self):
        rng=np.random.default_rng(2)
        a=rng.standard_normal((1,65536))
        self.assertTrue(np.allclose(a,d.had(d.had(a.copy()))))
        # Check signs and amplitudes for several spatial coordinates.
        for j in [0,17,14563]:
            v=np.zeros((1,65536),'d');v[0,j]=1
            b=d.had(v)
            for k in (0,1,12,389,50267):
                self.assertAlmostEqual(b[0,k],(-1)**((j&k).bit_count())/256)
    def test_pipeline(self):
        events=[];im=np.full((256,256,3),170,'u1')
        with patch.object(g,'synthesize',return_value=(im,'public')) as syn,patch.object(g.dense24,'sample',return_value=(im,'text')) as own:
            g.generate('sky, top title “여행의 시작”',17,'정사각형',8,False,False,threading.Event(),lambda k,v:events.append((k,v)),'fusion24',False)
        self.assertNotIn('여행',syn.call_args.args[0]);self.assertIs(own.call_args.kwargs['guide'],im)
        self.assertFalse(np.array_equal(events[-1][1]['pic'],events[-1][1]['plain']))
if __name__=='__main__':unittest.main()
