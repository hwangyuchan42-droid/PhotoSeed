"""Non-destructive four-corner type adjustment, including missed or extra signs."""
import tkinter as tk
from tkinter import messagebox
import numpy as np,cv2 as cv
from PIL import Image,ImageTk
import ink32,letters24
import letterfit37
def open_editor(app):
    a=app.item
    if app.busy or not a or 'guide' in a:return
    root=tk.Toplevel(app.w);root.title('그림 속 글자 교정');root.transient(app.w);root.grab_set()
    slate='#103638';teal='#007666'
    original=a['pic'];h,w=original.shape[:2]
    scale=min(1,(root.winfo_screenwidth()-100)/w,max(128,root.winfo_screenheight()-378)/h)
    W,H=round(w*scale),round(h*scale)
    bar=tk.Frame(root,bg=slate);bar.pack(fill='x')
    records=a.get('records',[])
    spec=a.get('ink_spec') or dict(info='',text='',sign=False,pos=None,style=None)
    terms=ink32.groups(spec) if spec.get('text') else []
    names=[str(i+1)+'  '+v[:14].replace('\n',' ') for i,v in enumerate(terms)]+['새 글자','영역 지우기']
    target=tk.StringVar(value=names[0])
    tk.OptionMenu(bar,target,*names).pack(side='left',padx=9,pady=9)
    entry=tk.Text(root,width=44,height=3,font=('Malgun Gothic',11),wrap='word',undo=True)
    entry.pack(fill='x',padx=6,pady=3)
    msg=tk.StringVar()
    settings=tk.Frame(root,bg='#e8efec');settings.pack(fill='x')
    def choice(title,values):
        var=tk.StringVar(value='자동')
        tk.Label(settings,text=title,bg='#e8efec',fg=slate).pack(side='left',padx=(8,2))
        tk.OptionMenu(settings,var,'자동',*values).pack(side='left')
        return var
    fonts=letterfit37.NAMES
    font=choice('글꼴',fonts)
    form=choice('곡면',['평면','원통','구면','위로 휨','아래로 휨'])
    effect=choice('표현',['인쇄','입체'])
    size=spacing=None
    if spec.get('sign'):
        row=tk.Frame(root,bg='#e8efec');row.pack(fill='x')
        def menu(label,values):
            tk.Label(row,text=label,bg='#e8efec',fg=slate).pack(side='left',padx=(8,2))
            var=tk.StringVar(value='자동')
            tk.OptionMenu(row,var,'자동',*values).pack(side='left')
            return var
        size=menu('글자 크기',['65%','75%','85%','90%','95%','105%','110%','115%','120%','130%'])
        spacing=menu('자간',['-16','-8','-4','+4','+8','+16','+24'])
        actual=tk.StringVar()
        tk.Label(row,textvariable=actual,bg='#e8efec',fg=teal).pack(side='left',padx=8)
        def describe(layer):
            l=layer.get('layout',{})
            if not l.get('font'):actual.set('');return
            _,_,width,height=l['ink_bounds']
            actual.set(f"{l['font']}   ·   {width} × {height}px")
        root.sign_controls=(target,size,spacing,font)
    points=[];layers=list(records)
    base=a.get('plain') if records else original
    if base is None:base=original
    if terms and not records and a.get('plain') is not None:base=a['plain']
    buffer=[base,original]
    canvas=tk.Canvas(root,width=W,height=H,highlightthickness=0,bg='#e8efec');canvas.pack()
    tk.Label(root,textvariable=msg,fg=slate,pady=6,font=('Malgun Gothic',10),wraplength=max(W,500)).pack()
    def display():
        canvas.delete('all')
        canvas.imshow=ImageTk.PhotoImage(Image.fromarray(buffer[1]).resize((W,H),Image.Resampling.LANCZOS))
        canvas.create_image(0,0,image=canvas.imshow,anchor='nw')
        for x,y in points:
            x*=W/buffer[0].shape[1];y*=H/buffer[0].shape[0]
            canvas.create_oval(x-4,y-4,x+4,y+4,fill='#ffb840',outline='black')
        if len(points)>1:canvas.create_line(*[z*scale for xy in points for z in xy],fill='#ffb840',width=2)
    def reset(*_):
        points.clear();label=target.get()
        entry.configure(state='normal')
        idx=names.index(label)
        prior=layers[idx] if idx<len(terms) and idx<len(layers) else {}
        opts=prior.get('options',{})
        value=prior.get('value',terms[idx] if idx<len(terms) else '')
        font.set(next((k for k,v in fonts.items() if v==opts.get('family')),'자동'))
        if size is not None:
            size.set(str(opts['size'])+'%' if opts.get('size',100)!=100 else '자동')
            spacing.set(f"{opts['tracking']:+d}" if opts.get('tracking') else '자동')
            describe(prior)
        form.set(opts.get('form') or '자동');effect.set(opts.get('finish') or '자동')
        entry.delete('1.0','end');entry.insert('1.0',value)
        if label=='영역 지우기':entry.configure(state='disabled')
        msg.set('왼쪽 위 → 오른쪽 위 → 오른쪽 아래 → 왼쪽 아래 순으로 누르세요. 오른쪽 클릭은 점 초기화입니다.')
        display()
    def place(e):
        bh,bw=buffer[0].shape[:2]
        pt=(min(bw-1,max(0,e.x*bw/W)),min(bh-1,max(0,e.y*bh/H)))
        points.append(pt);display()
        if len(points)<4:return
        poly=np.float32(points);points.clear()
        render(poly)
    def preview():
        idx=names.index(target.get())
        if idx>=min(len(terms),len(layers)):
            msg.set('먼저 네 모서리를 지정하세요.');return
        render(np.float32(layers[idx]['quad']),layers[idx]['kind'])
    def render(poly,kind='직접 지정'):
        try:
            if not cv.isContourConvex(poly) or cv.contourArea(poly,oriented=True)<100:raise ValueError('네 모서리를 순서대로 다시 선택하세요.')
            label=target.get();tmp=buffer[0]
            active=list(layers)
            if label=='영역 지우기':
                tmp,_=ink32.clean(tmp,[(poly,1.)],manual=True)
            else:
                v=letters24.normalized(entry.get('1.0','end-1c').strip())
                if not v:raise ValueError('문구를 입력하세요.')
                options=dict(family=fonts.get(font.get()),form=None if form.get()=='자동' else form.get(),finish=None if effect.get()=='자동' else effect.get())
                if size is not None:
                    options.update(size=100 if size.get()=='자동' else int(size.get()[:-1]),
                                   tracking=0 if spacing.get()=='자동' else int(spacing.get()))
                item=dict(value=v,quad=poly.tolist(),kind=kind,options=options)
                i=names.index(label) if label in names[:-2] else len(active)
                if kind=='인쇄면' and i<len(active):item['surface']=active[i].get('surface')
                if i<len(active):active[i]=item
                elif i==len(active):active.append(item)
                else:raise ValueError('첫 문구부터 차례로 영역을 지정하세요.')
            loc=[(np.float32(r['quad']),r['kind']) for r in active]
            if active:out,updated,tmp=ink32.fit_layers(tmp,dict(spec,groups=[r['value'] for r in active]),loc,[r.get('options',{}) for r in active],[r.get('surface') for r in active])
            else:out,updated=tmp,[]
        except (ValueError,cv.error,TypeError) as ex:
            msg.set(str(ex));display();return
        layers[:]=updated;buffer[:]=[tmp,out]
        if size is not None and label!='영역 지우기':describe(updated[i])
        points.clear()
        total=sum(len(r['layout']['lines']) for r in layers)
        msg.set(f'총 {total}줄 · 배치를 확인하고 적용하세요.');display()
    def apply():
        if buffer[1] is original:root.destroy();return
        a.update(pic=buffer[1],plain=buffer[0],records=layers,ink_spec=dict(spec,groups=[r['value'] for r in layers],text='\n'.join(r['value'] for r in layers)),saved=False,engine='글자 교정 · '+str(len(layers))+'개 문구 · '+str(sum(len(r['layout']['lines']) for r in layers))+'줄')
        if 'layout' in a and layers:a['layout']=layers[0]['layout']
        app.plain=False;app.restore();root.destroy()
    def undo():
        buffer[:]=[base,original];layers[:]=list(records);reset()
    for txt,func in [('적용',apply),('취소',root.destroy),('처음으로',undo)]:
        tk.Button(bar,text=txt,command=func,bg=teal,fg='white',padx=10,pady=5,relief='flat').pack(side='right',padx=4)
    tk.Button(settings,text='현재 위치에서 미리 보기',command=preview,bg=teal,fg='white',padx=8,relief='flat').pack(side='right',padx=5)
    canvas.bind('<Button-1>',place);canvas.bind('<Button-3>',reset)
    target.trace_add('write',reset);reset()
    return root
