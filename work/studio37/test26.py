import threading,unittest
from unittest.mock import patch
import scene28 as g,mix26 as m,numpy as np
from PIL import Image
from pathlib import Path
class Tests(unittest.TestCase):
    def go(self,text,mode=False):
        events=[]
        a=g.generate(text,36,'정사각형',mode,threading.Event(),lambda n,s:events.append(n))
        self.assertEqual(events,sorted(events));self.assertLess(max(events),100)
        return a
    def test_pure(self):
        with patch.object(m,'background',side_effect=AssertionError),patch.object(g.q,'run',side_effect=AssertionError):
            a=self.go(g.EXAMPLES[0]);b=self.go(g.EXAMPLES[0].replace('봄날 카페','별빛'))
            self.assertTrue(np.array_equal(a['plain'],b['plain']))
            self.assertFalse(np.array_equal(a['pic'],b['pic']))
            self.assertEqual(a['pic'].shape,(768,768,3))
            self.assertIn('자체',a['engine'])
    def test_cancel(self):
        e=threading.Event();e.set()
        self.assertRaises(InterruptedError,g.generate,'머그컵',36,'가로',True,e,print)
    def test_text(self):
        self.assertRaises(ValueError,self.go,'컵에 “봄날')
        self.assertRaises(ValueError,self.go,'컵에 “A\u200dB”')
    def test_failover(self):
        seen=[]
        def run(args,*a):
            seen.append(args[2])
            if len(seen)==1:raise MemoryError()
            im=np.arange(384*384*3,dtype=np.uint8).reshape(384,384,3)
            Image.fromarray(im).save(args[args.index('-o')+1])
        m.cache=None
        with patch.object(m.q,'run',run),patch.object(m.q,'memory',return_value=(5,5.5)):
            x=self.go(g.EXAMPLES[0],True)
            self.assertIn('SD-Turbo',x['engine'])
            self.assertEqual(seen,[m.q.name('xl'),m.q.name('turbo')])
            self.go(g.EXAMPLES[0],True)
            self.assertEqual(len(seen),2)
        m.cache=None
    def test_real_background(self):
        back=np.array(Image.open('sdtest.png').convert('RGB'))
        self.assertEqual(back.shape,(512,512,3))
        with patch.object(m,'background',return_value=(back,'SDXL-Turbo')):
            mixed=self.go(g.EXAMPLES[0],True)
        Image.fromarray(mixed['pic']).save('preview_mixed.png')
        pure=self.go(g.EXAMPLES[0])
        self.assertTrue(np.array_equal(pure['pic'][365:475,223:455],mixed['pic'][365:475,223:455]))
        self.assertGreater(np.abs(pure['pic'][:90].astype('f')-mixed['pic'][:90]).mean(),5)
if __name__=='__main__':unittest.main()
