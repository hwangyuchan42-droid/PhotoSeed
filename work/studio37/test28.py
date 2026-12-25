import unittest,threading
from unittest.mock import patch
import numpy as np, xml.etree.ElementTree as ET
import poster28 as p, scene28 as g, mix26
class Test(unittest.TestCase):
    def test_wait_for_memory(self):
        stop=threading.Event()
        with patch.object(stop,'wait',return_value=False) as wait,patch.object(p.q,'memory',side_effect=[(2,1),(2,3)]):
            p.wait_memory(stop,lambda *a:None,20,(1.3,2.4))
            wait.assert_called_once_with(1)
        stop.set()
        with self.assertRaises(InterruptedError):p.wait_memory(stop,lambda *a:None,20,(1.3,2.4))
    def test_retry_from_text(self):
        cache={}
        values=['새 제목','첫 부품','설명입니다','둘째 부품','다른 설명입니다']
        with patch.object(p,'plan',return_value=(values,['a tiny component'],['one','two'])) as llm,patch.object(mix26,'background',side_effect=[MemoryError(),(np.ones((16,16,3),'u1'),'local')]),patch.object(p.q,'memory',return_value=(5,5)):
            args=('임의 기기의 사용 방법',36,'가로',threading.Event(),lambda *a:None,cache)
            self.assertRaises(MemoryError,p.create,*args)
            self.assertEqual(cache['values'],values)
            self.assertEqual(p.create(*args)['guide'],values)
            self.assertEqual(llm.call_count,1)
    def test_structure(self):
        for s in ['핸드폰의 구조를 나타내줘','핸드폰의 구조를 나타내 줘','스마트폰 구조','잎의 단면도','컴퓨터 구성 요소','자전거 분해도','What is the structure of a cell?']:
            self.assertTrue(p.intent(s),s)
        for s in ['구조대원 사진','구조물 그림','컵에 “스마트폰 구조”라고 적어줘','꽃의 구조를 글자 없이 그려줘','사람을 구조하는 모습']:
            self.assertFalse(p.intent(s),s)
        stop=threading.Event()
        with patch.object(p,'create',return_value={'guide':[]}) as create,patch('dense24.sample',side_effect=AssertionError):
            g.generate('핸드폰의 구조를 나타내줘',1400151678,'정사각형',True,stop,lambda *a:None)
            create.assert_called_once()
            self.assertEqual(create.call_args.args[0],'핸드폰의 구조를 나타내줘')
    def test_mixed_unknown(self):
        with patch.object(p,'translate_scene',return_value='a folded smartphone') as tr,patch('paint31.generate',return_value=(np.arange(36*36*3,dtype='u1').reshape(36,36,3),'zimg','Z-Image')) as bg,patch('dense24.sample',side_effect=AssertionError):
            g.generate('핸드폰의 구조를 나타내줘',36,'가로',True,threading.Event(),lambda *a:None,task=2)
            self.assertEqual(bg.call_args.args[0],'a folded smartphone')
            self.assertIn('6.15B',g.generate('핸드폰의 구조를 나타내줘',36,'가로',True,threading.Event(),lambda *a:None,task=2)['engine'])
            self.assertEqual(tr.call_count,2)
            with self.assertRaises(ValueError):
                g.generate('핸드폰의 구조를 나타내줘',36,'가로',False,threading.Event(),lambda *a:None,task=2)
            self.assertEqual(tr.call_count,2)
    def test_change_one_picture_only(self):
        stop=threading.Event()
        data=dict(seed=5,prompt='주제',facts=['first','second'],guide=['제목','처음','수정한 문장','끝','마무리'],
                  scenes=['one scene','two scene'],pictures=[np.ones((20,20,3),'u1')]*2,backends=['a','b'])
        cache=p.revision(data,['one scene','the new scene'])
        with patch.object(p,'ask',side_effect=AssertionError),patch.object(mix26,'background',return_value=(np.zeros((24,24,3),'u1'),'new')) as painter:
            r=p.create('주제',5,'가로',stop,lambda *a:None,cache,True)
            self.assertEqual(painter.call_count,1)
            self.assertEqual(r['backends'],['a','new'])
            self.assertEqual(r['guide'],data['guide'])
            self.assertEqual(data['scenes'][1],'two scene')
            self.assertRaises(ValueError,p.revision,data,['one scene',''])
    def test_request(self):
        for t in ['컴퓨터 사용 방법','설탕 결정이 생기는 원리','조선과 고려에 대해 설명해','검도와 펜싱의 차이점은?','달 관측 가이드','배터리 사용법','나비의 한살이']:
            self.assertTrue(p.intent(t),t)
        for t in ['컵에 “컴퓨터 사용 방법”이라고 넣어 줘','그림만 그려 줘','모래 위의 조개','조류 그림 글자 없이']:
            self.assertFalse(p.intent(t),t)
        self.assertEqual(p.request_info('바다에 대해 세 가지로 알려 줘')[0],3)
    def test_generic(self):
        def answer(t,n,stop,full):
            return dict(title='다른 주제',heading1='첫 번째',detail1='서로 다른 내용입니다.',heading2='다음 항목',detail2='추가 설명을 보여 줍니다.',scene1='blue and green objects on desk',scene2='yellow hat in the sky')
        def picture(t,seed,stop,notify):
            self.assertTrue(t.isascii())
            self.assertIn('no text',t)
            return np.full((128,128,3),seed,'u1'),'테스트'
        for topic in ['컴퓨터 사용 방법','심해 생물','현악기 관리법','기하학']:
            cache={};e=threading.Event()
            with patch.object(p,'ask',side_effect=answer) as llm,patch.object(mix26,'background',side_effect=picture) as painter:
                def render(seed,full):
                    return g.generate(topic+' 2단계',seed,'정사각형',True,e,lambda *x:None,task=1,full=full,cache=cache)
                a=render(3,True)
                self.assertEqual(llm.call_count,1)
                self.assertIn(topic,llm.call_args.args[0])
                self.assertEqual(painter.call_count,2)
                self.assertFalse(np.array_equal(a['pictures'][0],a['pictures'][1]))
                self.assertEqual(ET.fromstring(p.svg(a)).find('{*}text').text,'다른 주제')
                render(3,True)
                self.assertEqual(painter.call_count,2)
                render(3,False)
                self.assertEqual(painter.call_count,3)
                self.assertEqual(llm.call_count,2)
    def test_sizes(self):
        for n in range(2,7):
            for mode in ['정사각형','가로','세로']:
                v=['그림과 글로 이해하는 안내문']+['조금 긴 소제목입니다','동일한 작업이라도 조건과 상황에 따라 결과가 달라질 수 있습니다.']*n
                for size in (1,n):
                    with self.subTest(mode=mode,n=n,size=size):
                        x=p.draw(v,mode,'test','', [np.ones((8,8,3),'u1')]*size,[],[])
                        h,w=x['pic'].shape[:2]
                        for a,b,line,sz,l,col in x['layers']:
                            self.assertLessEqual(a+l,w)
                            self.assertLess(b,h)
    def test_fail(self):
        with patch.object(p,'ask',side_effect=MemoryError):
            self.assertRaises(MemoryError,p.plan,'컴퓨터 사용 방법',threading.Event())
        with patch.object(g.q,'run',side_effect=AssertionError):
            self.assertRaises(ValueError,g.generate,'컴퓨터 사용 방법',1,'세로',False,threading.Event(),lambda *x:None)
    def test_resume(self):
        events=[];store={};stop=threading.Event()
        def image(*args):
            events.append(args[0])
            if len(events)==2:raise InterruptedError
            return np.zeros((23,23,3),'u1'),'mock'
        with patch.object(p,'plan',return_value=(['제목','하나','설명','둘','설명'],['a','b'],['one','two'])),patch.object(mix26,'background',side_effect=image):
            args=('abc',1,'가로',stop,lambda *x:None,store,True)
            self.assertRaises(InterruptedError,p.create,*args)
            p.create(*args)
            self.assertEqual(len(events),3)
            self.assertEqual(events[-1],events[-2])
if __name__=='__main__':unittest.main()
