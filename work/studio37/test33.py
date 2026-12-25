import threading,unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
import scene28 as s,ink32,read33,sheet33
event=threading.Event()
example=Path(__file__).with_name('menu.txt').read_text('utf8').strip()
bare=example.replace('"','')
expected=['맑은 닭갈비 끓는 맛','값싼 흙냄비 · 24시간']
def plan(text,photo=False):
    return read33.plan(text,photo,False,event,lambda *_:None)
def generate(text,mixed=True,aspect='정사각형'):
    with patch('mix26.background',side_effect=AssertionError),patch('paint31.generate',side_effect=AssertionError),patch('ink32.clean',side_effect=AssertionError),patch('qwen.run',side_effect=AssertionError):
        return s.generate(text,42,aspect,mixed,event,lambda *_:None)
class Plain(unittest.TestCase):
    def test_menu(self):
        a=generate(example)
        self.assertEqual(a['sheet']['values'],expected)
        title,detail=a['typeset']
        self.assertGreater(title['weight'],detail['weight'])
        self.assertGreater(title['size'],detail['size'])
        self.assertGreater(detail['rect'][1],title['rect'][3])
        self.assertTrue(np.all(a['plain']==255))
        for entry in a['typeset']:
            l,t,r,b=entry['rect']
            self.assertLess(abs(l+r-a['pic'].shape[1]),2)
            self.assertEqual(a['pic'][t:b,l:r].min(),0)
        for req in [bare,'White background. '*30+bare]:
            np.testing.assert_array_equal(a['pic'],generate(req,False)['pic'])
    def test_korean(self):
        for req in ['메뉴판 첫 줄에는 '+expected[0]+', 두 번째 줄에는 '+expected[1],
                    '흰 메뉴판\n'+'\n'.join(expected),
                    '메뉴판 첫 줄: '+expected[0]+'\n둘째 줄: '+expected[1]]:
            self.assertEqual(plan(req)[1]['values'],expected)
    def test_long_copy(self):
        text='흰 바탕에 문구: '+'한글 문장 시험입니다. '*38
        result=generate(text)
        self.assertGreater(sum(len(r['value']) for r in result['typeset']),400)
    def test_literal_styles(self):
        result=generate('검은 배경에 흰색 글씨로 문구: 한여름 밤 · 24시',aspect='세로')
        self.assertEqual(result['typeset'][0]['value'],'한여름 밤 · 24시')
        self.assertEqual(result['plain'].max(),0)
        self.assertGreater(result['pic'].max(),248)
    def test_photo(self):
        self.assertIsNone(plan(example,True)[1])
        self.assertEqual(s.parse_prompt(plan('봄날',True)[0])[1]['text'],'봄날')
    def test_objects(self):
        for request,values in [('컵에 봄날 카페라고 써줘',['봄날 카페']),('거리의 간판에는 떡볶이, 순대, 튀김이 적혀있음',['떡볶이','순대','튀김']),('a storefront with a sign reading Blue Hill',['Blue Hill'])]:
            txt,sheet=plan(request)
            self.assertIsNone(sheet)
            self.assertEqual(s.parse_prompt(txt)[1]['groups'],values)
    def test_no_invention(self):
        with patch('planner31.has_tiny',return_value=True),patch('qwen.memory',return_value=(4,7)),patch('qwen.run',return_value='{"copy":"invented","layout":"flat"}'):
            self.assertIsNone(read33.infer('Write the name Cloudy Day',event))
    def test_no_scene_interception(self):
        for req in ['컴퓨터 조립 방법을 알려줘','한국 식당 실내 벽에 걸린 메뉴판 “오늘의 식사”','street photo with a menu board reading Sunday','아이폰 7 내부 구조','흰 컵에 “카페”라고 써줘']:
            self.assertIsNone(plan(req)[1],req)
    def test_large_mask(self):
        photo=np.zeros((256,256,3),'u1')
        photo[60:120,120:150]=255
        mask=[(np.float32([[10,10],[240,10],[240,240],[10,240]]),1.)]
        with patch('ink32.detections',return_value=mask):
            orig,count=ink32.clean(photo)
            self.assertEqual(count,-1)
            np.testing.assert_array_equal(orig,photo)
if __name__=='__main__':unittest.main()
