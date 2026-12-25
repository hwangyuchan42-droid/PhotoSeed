"""Typeset requested copy on a plain surface. No diffusion or OCR on this path."""
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
import numpy as np,re,unicodedata
import type24 as t
from read33 import has

def colors(scene):
    colors={'white|흰(?:색)?|하얀(?:색)?|화이트':'#ffffff','black|검은(?:색)?|검정(?:색)?|검(?:은)?|블랙':'#000000',
            'red|빨간(?:색)?|빨강':'#c72921','blue|파란(?:색)?|파랑':'#1542a0','green|초록(?:색)?|녹색':'#116843',
            'yellow|노란(?:색)?|노랑':'#ffda44','navy|남색':'#11203a','ivory|아이보리':'#fffaf0'}
    bg=fg=None
    for name,rgb in colors.items():
        key='(?:'+name+')'
        if has(key+r'\s*(?:(?:minimalist|plain|restaurant|menu|식당|메뉴)\s*)*(?:배경|바탕|종이|안내판|판|간판|메뉴판|background|paper|canvas|board|sign|poster)',scene):bg=rgb
        if has(key+r'\s*(?:(?:한글|고딕|명조|korean|sans-serif|serif|bold|regular)\s*)*(?:글자|글씨|문구|텍스트|글꼴|text|type|font|letters|lettering|ink)',scene):fg=rgb
    bg=bg or ('#000000' if fg=='#ffffff' else '#ffffff')
    if not fg or fg==bg:fg='#000000' if bg in ('#ffffff','#ffda44','#fffaf0') else '#ffffff'
    return bg,fg

@lru_cache(32)
def face(idx,px,weight):
    f=ImageFont.truetype(t.catalog()[idx]['path'],px,layout_engine=ImageFont.Layout.BASIC)
    try:
        axes=f.get_variation_axes()
        f.set_variation_by_axes([max(a['minimum'],min(weight,a['maximum'])) if b'weight' in a['name'].lower() else a['default'] for a in axes])
    except (OSError,ValueError):pass
    return f

def layout(spec,aspect,update):
    scene=spec['scene']
    W,H={'정사각형':(1800,1800),'가로':(2160,1440),'세로':(1440,2160)}[aspect]
    bg,fg=colors(scene)
    vals=spec['values']
    chars=set(''.join(vals))-set(' \n\t')
    if not chars:raise ValueError('인쇄할 글자를 입력하세요.')
    serif=has(r'명조|바탕체|(?<!sans-)(?<!sans )\bserif\b',scene)
    families=['notoserifkr','nanummyeongjo'] if serif else ['notosanskr','nanumgothic','ibmplexsanskr']
    candidates=sorted(enumerate(t.catalog()),key=lambda p:families.index(p[1]['family']) if p[1]['family'] in families else 10)
    idx=next((i for i,r in candidates if all(t.covers(r,c) for c in chars)),None)
    if idx is None:raise ValueError('이 문구 전체를 표시할 글꼴이 없습니다. 지원되지 않는 기호를 확인하세요.')
    update(24,'글꼴과 각 줄의 굵기 확인')
    attributes=[]
    for j,(val,style) in enumerate(zip(vals,spec['styles'])):
        title=j==0 and len(vals)>1
        scale=1. if title or len(vals)==1 else .64
        if has('smaller|small|작게|작은',style):scale=.62
        if has('large|크게|큰',style):scale=1.
        weight=740 if title or has(r'\bbold\b|굵게',scene) else 400
        if has(r'\b(?:regular|normal|light)\b|보통|얇',style):weight=400
        if has('bold|굵|진한',style):weight=760
        for line in val.replace('\t','    ').split('\n'):
            attributes.append((line,scale,weight))
    maxw=round(W*.84)
    def measure(px):
        rows=[];y=0
        for line,ratio,weight in attributes:
            size=round(px*ratio)
            if size<16:return None
            f=face(idx,size,weight)
            if not line:y+=size;continue
            # Bound line width during layout, including very long pasted copy.
            pos=0
            while pos<len(line):
                length=min(len(line)-pos,max(8,int(maxw/size*6)))
                lo,hi=0,length
                while lo<hi:
                    n=(lo+hi+1)//2
                    if f.getlength(line[pos:pos+n])<=maxw:lo=n
                    else:hi=n-1
                if lo==0:return None
                if pos+lo<len(line):
                    if len(line)<=maxw//16:return None
                    boundary=line.rfind(' ',pos,pos+lo)
                    if boundary>pos+lo*.52:lo=boundary-pos+1
                v=line[pos:pos+lo];pos+=lo
                if not v.strip():continue
                box=f.getbbox(v);w=box[2]-box[0];h=box[3]-box[1]
                if w>maxw:return None
                if rows:y+=round(px*(.41 if len(attributes)<=3 and pos==lo else .21))
                rows.append((v,size,weight,box,y))
                y+=h
                if y>H*.81:return None
        return rows,y
    low=round(16/min(r for _,r,_ in attributes));high=round(min(W,H)*.194)
    best=None
    while low<=high:
        mid=(low+high)//2
        candidate=measure(mid)
        if candidate:best=candidate;low=mid+1
        else:high=mid-1
    if not best:raise ValueError('한 장에 넣으면 글씨가 너무 작아집니다. 내용을 나눠 주세요.')
    update(74,'줄 간격과 여백 맞추기')
    rows,height=best
    plain=Image.new('RGB',(W,H),bg);out=plain.copy();draw=ImageDraw.Draw(out)
    details=[]
    for v,size,weight,(l,t0,r,b),y in rows:
        x=(W-r+l)//2
        if has(r'왼쪽 정렬|좌측 정렬|left.aligned',scene):x=round(W*.08)
        if has(r'오른쪽 정렬|우측 정렬|right.aligned',scene):x=round(W*.92)-r+l
        top=(H-height)//2+y
        draw.text((x-l,top-t0),v,font=face(idx,size,weight),fill=fg)
        details.append(dict(value=v,weight=weight,size=size,rect=[x,top,x+r-l,top+b-t0]))
    if ''.join(''.join(d['value'] for d in details).split())!=''.join(''.join(vals).split()):
        raise ValueError('문구 일부가 빠져 출력을 중단했습니다.')
    update(98,'인쇄할 문구 확인')
    return dict(pic=np.asarray(out),plain=np.asarray(plain),sheet=spec,typeset=details,
                engine=f'문구 전용 · {len(rows)}줄 · '+t.catalog()[idx]['family']+' · 배경 생성 생략')

def edit(app):
    import tkinter as tk
    from tkinter import messagebox
    a=app.item
    root=tk.Toplevel(app.w);root.title('문구 수정');root.transient(app.w);root.grab_set()
    tk.Label(root,text='한 줄씩 입력하세요. 처음 요청한 서식으로 다시 배치합니다.',pady=10).pack()
    field=tk.Text(root,height=12,width=50,font=('Malgun Gothic',12),wrap='word',undo=True)
    field.pack(padx=14,pady=5);field.insert('1.0','\n'.join(a['sheet']['values']))
    def apply():
        values=field.get('1.0','end-1c').strip().splitlines()
        styles=(a['sheet']['styles']+['']*len(values))[:len(values)]
        try:data=layout(dict(a['sheet'],values=values,styles=styles),a['key'][2],lambda *_:None)
        except ValueError as e:messagebox.showerror('문구 확인',str(e),parent=root);return
        a.update(data,saved=False);app.plain=False;app.restore();root.destroy()
    tk.Button(root,text='적용',command=apply,bg='#007666',fg='white',padx=18).pack(pady=10)
    return root
