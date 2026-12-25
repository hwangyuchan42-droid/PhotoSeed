import unittest,threading
from unittest.mock import patch
import numpy as np, cv2 as cv
import scene28 as s,shop36,dense24,mix26,ink32,awning36
class Street(unittest.TestCase):
    def setUp(self):
        self.stop=threading.Event()
        self.raw=np.random.default_rng(42).integers(10,184,(256,256,3),dtype='u1')
    def test_own(self):
        with patch.object(dense24,'sample',return_value=(self.raw,'street')) as neural,patch.object(mix26,'background',side_effect=AssertionError),patch.object(ink32,'detections',side_effect=AssertionError):
            a=s.generate(s.EXAMPLES[1],42,'정사각형',False,self.stop,lambda *a:None)
        self.assertEqual(neural.call_count,1)
        self.assertEqual([r['value'] for r in a['records']],['떡볶이','순대','튀김'])
        self.assertEqual(len(set(r['note'].split('원근 · ')[1].split(' · ')[0] for r in a['records'])),3)
        self.assertGreater(np.count_nonzero(a['plain']!=a['pic']),900)
        self.assertIs(a['raw_scene'],self.raw)
    def test_mix(self):
        with patch.object(mix26,'background',return_value=(self.raw,'mock')) as external,patch.object(dense24,'sample',side_effect=AssertionError),patch.object(ink32,'detections',return_value=[]),patch.object(s.poster,'translate_scene',side_effect=AssertionError):
            a=s.generate(s.EXAMPLES[1],42,'정사각형',True,self.stop,lambda *a:None)
        self.assertNotIn('떡볶이',external.call_args.args[0])
        self.assertIn('three adjacent',external.call_args.args[0])
        self.assertEqual(a['records'],[])
        self.assertIn('교정',a['engine'])
    def test_surface(self):
        for n in [2,3,5]:
            for aspect in ['정사각형','가로','세로']:
                a,loc=shop36.street(self.raw,42,n,aspect,self.stop,lambda *a:None)
                self.assertEqual(len(loc),n)
                for p,k in loc:
                    self.assertTrue(cv.isContourConvex(p))
                    self.assertTrue(np.all(p>=0) and np.all(p<a.shape[1::-1]))
    def test_condition(self):
        def run(v):
            return shop36.street(v,42,3,'가로',self.stop,lambda *a:None)
        a,_=run(self.raw)
        b,_=run(self.raw//2)
        self.assertGreater(np.mean(np.abs(a.astype('f')-b)),5)
    def test_flat_and_raised(self):
        _,spec=s.parse_prompt(s.EXAMPLES[1])
        loc=[(np.float32([[x,15],[x+158,10],[x+158,70],[x,68]]),'점포 간판') for x in (14,200,400)]
        canvas=np.full((105,600,3),80,'u1')
        flat,_=ink32.redraw(canvas,spec,loc)
        raised,_=ink32.redraw(canvas,spec,loc,[{'finish':'입체'},{},{}])
        self.assertFalse(np.array_equal(flat,raised))
        np.testing.assert_array_equal(flat[:,200:],raised[:,200:])
