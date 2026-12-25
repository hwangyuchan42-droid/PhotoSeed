"""Local text-to-image backend. Only the most recent scene is cached in RAM."""
from functools import lru_cache
import re
import core23
import cv2 as cv
import numpy as np

LEX={**core23.LEX,'머그컵':'ceramic coffee mug','머그잔':'ceramic coffee mug','컵':'cup','물병':'water bottle','텀블러':'tumbler','도자기':'ceramic','주전자':'teapot','여객기':'passenger airplane','풍선':'balloon','축구공':'soccer ball','농구공':'basketball','하얀색':'white','흰':'white','파란색':'blue','맑은':'clear','나무 탁자':'wooden table','나무 테이블':'wooden table','햇빛':'sunlight','오후':'afternoon','왼쪽':'left','오른쪽':'right','정면':'front view','빈티지':'vintage','상자':'box','간판':'signboard','티셔츠':'T-shirt','빨간색':'red','카페':'cafe','꽃병':'vase','무지':'plain','물컵':'drinking cup','흰색':'white','에코백':'canvas tote bag'}
pattern=re.compile('|'.join(map(re.escape,sorted(LEX,key=len,reverse=True))))
def simple(prompt):
    # Only accept covered short phrases. Longer or ambiguous clauses go to Qwen.
    if prompt.isascii():return prompt
    if len(prompt)>78 or re.search('않|아니|말고|없|빼|제외|대신|지만|하지|금지',prompt):return None
    s=re.sub(r'\s+',' ',prompt).strip(' ,.')
    m=re.fullmatch(r'나무 (?:탁자|테이블) 위에? 놓인 (.+)',s)
    if m:
        item=simple(m[1])
        return item+' on a wooden table' if item else None
    s=re.sub(r'(?:\s*(?:위에|사진|하나|한 개|한 장|겉면에|표면에|앞면에|에|그려 줘|그려줘|인쇄해 줘|새겨 줘|새겨줘))+$','',s)
    s=pattern.sub(lambda m:' '+LEX[m[0]]+' ',s)
    return ' '.join(s.split()) if re.fullmatch('[a-zA-Z0-9 ,.-]+',s) and s.strip() else None

def layout(pic,prompt):
    # Shift the low-resolution composition only when there is a single requested direction.
    a=bool(re.search(r'왼쪽|왼편|\bleft\b',prompt,re.I))
    b=bool(re.search(r'오른쪽|오른편|\bright\b',prompt,re.I))
    if a==b:return pic
    h,w=pic.shape[:2]
    return cv.warpAffine(pic,np.float32([[1,0,w*(.16 if b else -.16)],[0,1,0]]),(w,h),borderMode=cv.BORDER_REPLICATE)

scene=None
@lru_cache(4)
def known_words():
    import qwen
    return set(core23.read(qwen.ROOT)['vocabulary'])
def can_draft(t):
    return any(k in known_words() for k in core23.words(core23.translate(t)))
