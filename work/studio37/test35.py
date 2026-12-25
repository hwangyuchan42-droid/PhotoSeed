import threading,unittest
from unittest.mock import patch
import numpy as np,cv2 as cv
import scene28 as scene,sign35,ink32,fast35,mix26,paint31,ceramic35
from surface25 import warp

class Regression(unittest.TestCase):
    def tearDown(self):
        fast35.enable(False)
    def test_light_without_dents(self):
        gray=np.tile(np.linspace(65,240,310,dtype='u1'),(260,1))
        mask=np.zeros_like(gray)
        cv.ellipse(mask,(155,135),(115,112),0,0,360,1,-1)
        _,spec=scene.parse_prompt('머그컵에 「안녕」')
        quad=np.float32([[75,85],[235,85],[235,173],[75,173]])
        outputs=[]
        for g in [gray,gray[:,::-1]]:
            src=cv.cvtColor(g,cv.COLOR_GRAY2RGB)
            with patch('surface25.analyze',return_value=(quad,dict(mask=mask,kind='원통'))):
                with patch.object(scene.q,'memory',return_value=(5,5)):
                    _,prof=scene.photo_type(src,spec,'머그컵',True,lambda *a:None)
            scene.geo.mark(prof,quad,'머그컵')
            self.assertNotIn('detail',prof)
            data=np.zeros((100,180),'u1');data[45:55,30:130]=255
            outputs.append((prof['light'],warp(data,[],160,88,prof)[0]))
        self.assertNotEqual(outputs[0][0],outputs[1][0])
        np.testing.assert_array_equal(outputs[0][1],outputs[1][1])
    def test_curvature(self):
        quad=np.float32([[70,64],[230,64],[230,140],[70,140]])
        m=np.zeros((300,300),'u1');m[35:224,42:260]=1
        p=ceramic35.cylinder(m,quad)
        cv.ellipse(m,(150,210),(110,34),0,0,360,1,-1)
        self.assertGreater(ceramic35.cylinder(m,quad)['pitch'],p['pitch'])
    def test_no_global_erasure(self):
        a=np.random.default_rng(0).integers(10,22,(560,960,3),dtype='u1')
        boxes=[]
        for i,x in enumerate([152,475,799]):
            q=cv.boxPoints(((x,240),(194,68),float(i*7-6)))
            cv.fillConvexPoly(a,q.astype(int),(216,154,49))
            boxes.append((q,.94))
        words=['하늘','바다','커피']
        loc=sign35.select(a,boxes[::-1],words)
        self.assertEqual(len(loc),3)
        self.assertTrue(all(abs(q[:,0].mean()-x)<2 for (q,k),x in zip(loc,[152,475,799])))
        spec=scene.parse_prompt('상가 거리 간판에 「하늘」,「바다」,「커피」')[1]
        spec['photo']=True
        with patch.object(ink32,'detections',return_value=boxes):
            p,n,b,records=ink32.compose(cv.resize(a,(1440,840)),spec,threading.Event(),lambda *x:None)
        self.assertEqual(len(records),3)
        self.assertEqual(len(set(r['note'].split('간판 원근')[-1] for r in records)),3)
        np.testing.assert_array_equal(p[430:],cv.resize(a,(1440,840))[430:])
    def test_missing(self):
        a=np.zeros((500,1440,3),'u1')
        spec=scene.parse_prompt('상가 거리 간판에 「바다」,「커피」')[1]
        spec['photo']=True
        p,n,b,records=ink32.compose(a,spec,threading.Event(),lambda *x:None)
        self.assertFalse(records)
        np.testing.assert_array_equal(a,p)
    def test_fast_mug(self):
        fast35.enable(True)
        with patch.object(mix26,'background',side_effect=AssertionError):
            a=scene.generate(scene.EXAMPLES[0],42,'정사각형',True,threading.Event(),lambda *x:None)
        self.assertIn('자체 탁자',a['engine'])
    def test_fast_model(self):
        fast35.enable(True)
        with patch.object(mix26,'background',return_value=(None,'SD-Turbo')),patch.object(scene.q,'missing',return_value=[]),patch.object(scene.q,'memory',return_value=(6,6)):
            self.assertEqual(paint31.generate('street',42,threading.Event(),print)[1],'turbo')
        with patch.object(scene.q,'missing',return_value=['zimg']):
            with self.assertRaises(FileNotFoundError):paint31.generate('street',42,threading.Event(),print,True)
