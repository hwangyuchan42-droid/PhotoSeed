import unittest,threading
from unittest.mock import patch
from pathlib import Path
import numpy as np
import anatomy32 as a,paint31 as b,unified31 as u,qwen as q,watch32
import scene28 as s
class Structure(unittest.TestCase):
    def test_specific(self):
        self.assertTrue(a.reference('아이폰 7의 내부 구조',4))
        for txt in ['iPhone 7 Plus','아이폰 7플러스','아이폰 77','아이폰 15의 내부','핸드폰의 구조를 나타내줘','테니스 라켓']:
            self.assertFalse(a.reference(txt,4))
    def test_setup(self):
        opts=b.command('zimg',a.PHONE,36,Path('test.png'))
        self.assertEqual([opts[opts.index(k)+1] for k in ('-W','-H','--steps','--max-ram','-t')],[384,640,8,4.1,6])
        self.assertIn(q.name('zimg'),opts)
    def test_unrelated_image(self):
        pts=a.evaluate(np.full((278,140,3),255,'uint8'),np.ones((9,352,352),'f'),{})
        self.assertEqual(pts,{})
    def test_low_confidence(self):
        img=np.full((248,144,3),255,'uint8');img[12:-12,18:-18]=37
        values=np.zeros((9,352,352),'f');values[-1]=.9
        self.assertFalse(a.evaluate(img,values,{}))
    def test_no_substitution(self):
        with patch.object(q,'memory',return_value=(5,9)),patch.object(q,'missing',return_value=[]),patch.object(watch32,'sample',side_effect=RuntimeError('no memory')) as run:
            with self.assertRaisesRegex(RuntimeError,'no memory'):b.generate('test',36,threading.Event(),lambda *a:None,True)
            self.assertEqual(run.call_count,1)
    def test_guide(self):
        raw=np.zeros((160,96,3),'uint8')
        with patch.object(a,'inspect',return_value={0:(.3,.55),1:(.6,.3)}) as detect,patch.object(b,'generate',return_value=(raw,'zimg','Z-Image Turbo')) as draw:
            item=s.generate('아이폰 7의 내부 구조를 보여줘',36,'세로',True,threading.Event(),lambda *a:None,task=3,full=True)
            self.assertTrue(draw.call_args.args[-1])
            self.assertEqual(draw.call_args.args[0],a.PHONE)
            self.assertIs(raw,detect.call_args.args[0])
            self.assertEqual(sorted(item['target_ids']),[0,1])
            self.assertEqual(item['unified']['count'],6154908736)
    def test_review(self):
        raw=np.zeros((160,96,3),'uint8')
        with patch.object(a,'inspect',side_effect=[{0:(.2,.5)},{0:(.32,.34),1:(.68,.37)}]),patch.object(b,'generate',side_effect=[(raw,'zimg','Z-Image Turbo'),(raw+1,'zimg','Z-Image Turbo')]) as draw:
            item=s.generate('아이폰 7의 내부 구조를 보여줘',36,'세로',True,threading.Event(),lambda *a:None,task=3,full=True)
            self.assertEqual(draw.call_args.args[0],a.ALTERNATE)
            self.assertTrue(all(x.args[-1] for x in draw.call_args_list))
            self.assertEqual(item['unified']['retry_seed'],74)
            self.assertEqual(item['pictures'][0][0,0,0],1)
    def test_new_subject(self):
        plan=('camera :: lens in front of the sensor',['lens','sensor'],['카메라','렌즈','빛을 모읍니다.','센서','빛을 감지합니다.'],'Qwen')
        with patch.object(u.plan,'analyze',return_value=plan),patch.object(b,'generate',side_effect=MemoryError) as draw:
            with self.assertRaises(MemoryError):u.create('카메라 구조 2개 부분',4,'가로',threading.Event(),lambda *a:None,enhanced=True)
            self.assertIn('lens in front of the sensor',draw.call_args.args[0])
            self.assertNotIn('iPhone',draw.call_args.args[0])
if __name__=='__main__':unittest.main()
