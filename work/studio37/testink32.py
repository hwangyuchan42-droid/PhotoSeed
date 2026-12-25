import unittest,threading
from unittest.mock import patch
import numpy as np, cv2 as cv
import scene28 as s,ink32 as i,poster28 as p,letters24 as t, mix26
class Text(unittest.TestCase):
    def test_groups(self):
        _,a=s.parse_prompt('간판이 많은 상가 거리. 간판에는 "떡볶이","순대","튀김"이 적혀있음')
        self.assertEqual(i.groups(a),['떡볶이','순대','튀김'])
        _,a=s.parse_prompt('카드에 “두 줄\\n한 문구”')
        self.assertEqual(i.groups(a),['두 줄\n한 문구'])
    def test_translate(self):
        e=threading.Event()
        with patch.object(p.q,'missing',return_value=[]),patch.object(p.q,'memory',return_value=(5,10)),patch.object(p,'complete',return_value={'scene':'orange bird'}) as m:
            self.assertEqual(p.translate_scene('주황 새',e),'orange bird')
            self.assertIs(m.call_args.args[3],e)
    def test_boundaries(self):
        scene,a=s.parse_prompt('거리에 있는 간판 “과일”,“빵집”,“꽃”')
        with patch.object(p,'translate_scene',return_value="City shops displaying 'Hello'"):
            d=i.reserved(scene,a,threading.Event())
        self.assertNotIn('Hello',d)
        self.assertNotIn('과일',d)
    def test_planar(self):
        a=np.full((320,640,3),26,'u1')
        _,spec=s.parse_prompt('“새벽” “마을” “역” 간판')
        polys=[(np.float32([[x,80],[x+160,60],[x+160,127],[x,137]]),'직접 지정') for x in (15,230,460)]
        pic,records=i.redraw(a,spec,polys)
        self.assertEqual([v['value'] for v in records],['새벽','마을','역'])
        self.assertTrue(np.array_equal(a[170:],pic[170:]))
        self.assertTrue(all((pic[:,x:x+150]!=26).any() for x in (15,230,460)))
    def test_sign_geometry(self):
        import finish32
        bg=np.full((300,600,3),233,'u1')
        face=np.float32([[80,100],[520,65],[520,180],[80,215]])
        cv.fillConvexPoly(bg,face.astype('i'),(170,6,8))
        label=face.mean(0)+.48*(face-face.mean(0))
        found=finish32.board(bg,label)
        self.assertIsNotNone(found)
        self.assertLess(np.max(abs(face-found)),6)
        self.assertEqual(finish32.curvature(bg,face),0.)
        y,x=np.indices(bg.shape[:2])
        mid=146-19*(1-((x-300)/220)**2)
        bg[:]=233;bg[np.abs(y-mid)<58]=(180,4,8)
        self.assertLess(finish32.curvature(bg,np.float32([[80,88],[520,88],[520,204],[80,204]])),-.08)
    def test_independent_finishes(self):
        bg=np.full((270,720,3),(165,18,3),'u1')
        quad=np.float32([[36,90],[316,77],[316,174],[36,187]])
        _,spec=s.parse_prompt('간판 “햇살” “달빛”')
        loc=[(quad,'직접 지정'),(quad+np.float32([360,0]),'직접 지정')]
        base,_=i.redraw(bg,spec,loc)
        for shape in ('원통','구면','위로 휨','아래로 휨'):
            out,r=i.redraw(bg,spec,loc,[dict(family='jua',form=shape,finish='인쇄'),{}])
            self.assertIn('Jua',r[0]['note'])
            self.assertGreater(np.count_nonzero(base!=out),1000)
            np.testing.assert_array_equal(base[:,360:],out[:,360:])
    def test_no_caption(self):
        bg=np.full((288,288,3),71,'u1')
        _,a=s.parse_prompt('간판 “하늘” “사과”')
        pic,note,blank,records=i.compose(bg,a,threading.Event(),lambda *a:None)
        self.assertFalse(records)
        self.assertIn('보류',note)
        self.assertTrue(np.array_equal(pic,blank))
    def test_unsupported(self):
        with self.assertRaises(ValueError):s.parse_prompt('“과일🍎” 간판')
    def test_full_frame(self):
        bg=np.full((280,490,3),48,'u1')
        cv.putText(bg,'EXAMPLE',(30,200),cv.FONT_HERSHEY_SIMPLEX,2.4,(245,245,245),6)
        restored,n=i.clean(bg)
        self.assertGreater(n,0)
        self.assertLess(float(restored.std()),float(bg.std())*.3)
if __name__=='__main__':unittest.main()
