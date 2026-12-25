"""PhotoSeed 28 · local desktop studio."""
import tkinter as tk
from tkinter import filedialog,messagebox
from pathlib import Path
import time,secrets,threading,queue,sys,os,subprocess,traceback
os.environ['OPENBLAS_NUM_THREADS']='4'
from PIL import Image,ImageTk
import scene28 as gen
import qwen as q

INK='#103638';DIM='#486765';PAPER='#ffffff';BG='#edf3f1';TEAL='#006f60';PALE='#e0efeb';F='Malgun Gothic'
def box(p,bg=PAPER,**kw):return tk.Frame(p,bg=bg,**kw)
def lab(p,s,sz=10,c=INK,b=False,**kw):
    return tk.Label(p,text=s,font=(F,sz,'bold' if b else 'normal'),fg=c,bg=p['bg'],bd=0,anchor='w',justify='left',**kw)
def btn(p,s,fn,hot=False):
    return tk.Button(p,text=s,command=fn,font=(F,10,'bold'),bg=TEAL if hot else PALE,fg=PAPER if hot else INK,activebackground='#99d5c4',activeforeground=INK,relief='flat',bd=0,padx=10,pady=8,cursor='hand2',disabledforeground='#819995')
def group(p,options,call):
    buttons=[]
    for i,title in enumerate(options):
        b=btn(p,title,lambda j=i:call(j));b.pack(side='left',expand=True,fill='x',padx=(0,4 if i<len(options)-1 else 0))
        buttons.append(b)
    return buttons
def select(buttons,j):
    for i,b in enumerate(buttons):b.configure(bg=TEAL if i==j else PALE,fg=PAPER if i==j else INK)

class Studio:
    def __init__(self,w):
        self.w=w;w.title('PhotoSeed 37   ·   이미지 만들기');w.configure(bg=BG)
        self.previous=None
        self.partial=None
        sw,sh=w.winfo_screenwidth(),w.winfo_screenheight()
        w.geometry(f'{min(1160,sw-24)}x{min(806,sh-88)}');w.minsize(880,594)
        self.events=queue.Queue();self.stop=threading.Event();self.busy=False;self.closing=False
        self.results={};self.mode=1;self.task=0;self.guide_cache={};self.ratio=0;self.item=None;self.plain=False;self.example=0
        self.input=None;self.pin=None;self.input_id=0
        self.progress=0;self.target=0;self.pending=None;self.phase='';self.frame=0;self.last_frame=0;self.finished_at=None
        self.frames=[]
        with Image.open(gen.D/'logo.gif') as gif:
            for i in range(gif.n_frames):
                gif.seek(i)
                self.frames.append((ImageTk.PhotoImage(gif.convert('RGB').resize((156,156),Image.Resampling.LANCZOS)),gif.info.get('duration',70)/1000))
        bar=box(w,INK);bar.pack(fill='x')
        lab(bar,'PhotoSeed',18,PAPER,True).pack(side='left',padx=(23,12),pady=11)
        lab(bar,'37    /    이미지 만들기',10,'#a5e3ce',True).pack(side='left')
        self.load=btn(bar,'사진 열기',self.open_image);self.load.pack(side='right',padx=(0,18))
        self.edit=btn(bar,'25 버전 열기  ↗',self.editor);self.edit.pack(side='right',padx=18)
        lab(bar,'이 컴퓨터에서 실행',9,'#e2f0eb').pack(side='right')
        body=box(w,BG);body.pack(fill='both',expand=True,padx=16,pady=16)
        left=box(body,width=356);left.pack(side='left',fill='y',padx=(0,14));left.pack_propagate(False)
        actions=box(left);actions.pack(side='bottom',fill='x',padx=18,pady=14)
        self.go=btn(actions,'그림 만들기    ↵',self.start,True);self.go.pack(side='left',fill='x',expand=True,ipady=4)
        self.abort=btn(actions,'중단',self.halt);self.abort.pack(side='right',padx=(7,0),ipady=4)
        sc=tk.Canvas(left,width=1,height=1,highlightthickness=0,bg=PAPER)
        scroll=tk.Scrollbar(left,orient='vertical',width=12,command=sc.yview)
        scroll.pack(side='right',fill='y')
        sc.pack(side='left',fill='both',expand=True)
        opts=box(sc);slot=sc.create_window(0,0,window=opts,anchor='nw')
        def fit(*_):
            sc.configure(scrollregion=sc.bbox('all'))
            if opts.winfo_reqheight()<=sc.winfo_height():sc.yview_moveto(0)
        sc.bind('<Configure>',lambda e:(sc.itemconfigure(slot,width=e.width),fit()))
        opts.bind('<Configure>',fit);sc.configure(yscrollcommand=scroll.set)
        w.bind_all('<MouseWheel>',lambda e:sc.yview_scroll(-int(e.delta/120),'units') if e.x_root<left.winfo_rootx()+356 and scroll.winfo_ismapped() else None)
        def row(t=0):
            r=box(opts);r.pack(fill='x',padx=18,pady=(t,0));return r
        def title(s):lab(row(18),s,11,INK,True).pack(side='left')
        title('생성 방식')
        self.modes=group(row(9),['자체 모델','혼합 · 로컬 AI'],self.set_mode)
        self.detail=lab(row(9),'',9,DIM,wraplength=305);self.detail.pack(fill='x')
        self.tasks=group(row(10),['자동','안내문','일반 그림','구조도'],self.set_task)
        for button in self.tasks:button.configure(padx=4)
        self.quick=tk.BooleanVar(value=True)
        self.speed=tk.Checkbutton(row(4),text='빠른 생성 · 컵은 자체 배경, 일반 그림은 SD-Turbo',font=(F,9),bg=PAPER,activebackground=PAPER,fg=INK,anchor='w',variable=self.quick,wraplength=300,justify='left')
        self.speed.pack(fill='x')
        self.full=tk.BooleanVar(value=False)
        self.many=tk.Checkbutton(row(4),text='안내 그림을 항목마다 생성  ·  느림',font=(F,9),bg=PAPER,activebackground=PAPER,fg=INK,anchor='w',variable=self.full)
        self.many.pack(fill='x')
        r=row(10);lab(r,'주제 또는 장면',11,INK,True).pack(side='left')
        self.sample=btn(r,'다른 예시',self.next);self.sample.configure(pady=3,font=(F,9));self.sample.pack(side='right')
        inputbox=row(8)
        self.text=tk.Text(inputbox,height=5,width=12,wrap='word',bg='#f4f8f7',fg=INK,font=(F,11),relief='flat',highlightthickness=1,highlightbackground='#d8e7e3',highlightcolor=TEAL,padx=10,pady=9,undo=True)
        scrolltext=tk.Scrollbar(inputbox,command=self.text.yview)
        scrolltext.pack(side='right',fill='y')
        self.text.configure(yscrollcommand=scrolltext.set)
        self.text.pack(side='left',fill='x',expand=True);self.example=0;self.text.insert('1.0','아이폰 7의 내부 구조를 보여줘')
        self.text.bind('<MouseWheel>',lambda e:(self.text.yview_scroll(-int(e.delta/120)*2,'units'),'break')[1])
        self.text.bind('<Control-Return>',lambda _:(self.start(),'break')[1])
        self.hint=lab(row(6),'문구를 그대로 입력하세요.',9,DIM,wraplength=284)
        self.hint.pack(anchor='w')
        guidebar=row(7)
        self.revise=btn(guidebar,'안내문 수정',self.change);self.revise.pack(side='left',fill='x',expand=True)
        self.explain=btn(guidebar,'삽화 지시문',self.show_plan);self.explain.pack(side='left',fill='x',expand=True,padx=(5,0))
        title('화면 비율')
        self.shapes=['정사각형','가로','세로']
        self.ratios=group(row(8),['정사각형','가로','세로'],self.set_ratio);self.set_ratio(0)
        title('시드')
        r=row(7);self.seed=tk.StringVar(value='42')
        self.entry=tk.Entry(r,textvariable=self.seed,bg=BG,fg=INK,font=(F,12),bd=0,width=8)
        self.entry.pack(side='left',fill='x',expand=True,ipady=7)
        self.dice=btn(r,'새 시드',lambda:self.seed.set(str(secrets.randbelow(2147483648))));self.dice.pack(side='left',padx=(7,0))
        lab(row(8),'생성한 구조는 실제 기기와 다를 수 있습니다.',9,DIM,wraplength=300).pack(anchor='w')
        right=box(body);right.pack(side='left',fill='both',expand=True)
        tools=box(right);tools.pack(fill='x',padx=14,pady=12)
        self.header=lab(tools,'미리보기',12,INK,True);self.header.pack(side='left')
        self.savebtn=btn(tools,'저장',self.save,True);self.savebtn.pack(side='right')
        self.toggle=btn(tools,'글자 숨김',self.hide);self.toggle.pack(side='right',padx=7)
        self.compare=btn(tools,'이전 결과',self.swap);self.compare.pack(side='right')
        footer=box(right,'#f2f7f5');footer.pack(side='bottom',fill='x',padx=13,pady=(9,12))
        self.clock=lab(footer,'',10,DIM,True);self.clock.pack(side='right',padx=13)
        self.info=lab(footer,'',10,TEAL,True,height=2,wraplength=455)
        self.info.pack(side='left',fill='x',expand=True,padx=13,pady=9)
        footer.bind('<Configure>',lambda e:self.info.configure(wraplength=max(245,e.width-120)))
        self.c=tk.Canvas(right,highlightthickness=0,bg=PAPER);self.c.pack(fill='both',expand=True,padx=12)
        self.c.bind('<Configure>',self.draw);self.c.bind('<Button-1>',self.point)
        self.set_mode(1);self.set_task(0);self.lock();self.restore();w.protocol('WM_DELETE_WINDOW',self.close)
        w.after(40,self.poll)
    def set_mode(self,i):
        self.mode=i;select(self.modes,i)
        self.detail['text']=('제품과 일반 그림을 자체 방식으로 만듭니다. 안내 그림은 혼합 모드에서 가능합니다.' if not i else '구조도는 내부가 보이는 그림 한 장을 생성한 뒤 부품을 찾습니다.')
        if not i and self.task in (1,3):self.set_task(2)
        self.lock()
    def set_task(self,i):
        if self.input is not None and i==3 and self.task!=3 and self.text.get('1.0','end').strip()=='표면에 “봄날 카페”라고 적어 줘':
            self.text.delete('1.0','end');self.text.insert('1.0',self.prior)
        if self.task!=i:self.full.set(i==3)
        self.task=i;select(self.tasks,i)
        if i in (1,3) and not self.mode:self.set_mode(1)
        self.lock()
    def show_plan(self):
        if not self.item or 'guide' not in self.item:return
        a=self.item
        win=tk.Toplevel(self.w);win.title('삽화 생성 기록');win.transient(self.w)
        area=tk.Text(win,font=(F,10),width=68,height=10,bg=PAPER,fg=INK,wrap='word',padx=14,pady=14)
        area.pack(fill='both',expand=True)
        area.insert('end','입력한 요청\n'+a['prompt']+'\n\n')
        if a.get('unified'):
            area.insert('end',a['unified']['planner']+'  ·  '+a['source']+'  ·  '+a['unified']['tag']+'\n'+a['unified']['scene']+'\n')
            if a['unified'].get('count'):
                area.insert('end',f"이번 생성 본체 {a['unified']['count']:,}개 · 공개 가중치\n")
                area.insert('end',f"선택한 그림의 시드 {a['unified'].get('seed',a['seed'])} · 원본 {a['pictures'][0].shape[1]} × {a['pictures'][0].shape[0]}\n")
            if a['unified']['note']:area.insert('end',a['unified']['note']+'\n')
            for i,name in enumerate(a['facts']):
                loc=a['anchors'].get(i,a['unified']['points'].get(i))
                note='위치 미확인' if loc is None else '가로 %.1f%% · 세로 %.1f%%'%(loc[0]*100,loc[1]*100)
                area.insert('end',f"{i+1}. {a['guide'][2*i+1]} ({name})   {note}\n")
            area.insert('end','\n위치는 그림 왼쪽 위 기준입니다. 기종별 실제 배치와 다를 수 있습니다.\n이름을 누른 뒤 그림의 위치를 눌러 수정하세요.')
            area.configure(state='disabled')
            if a['unified']['count']:
                def save_generated():
                    name=filedialog.asksaveasfilename(parent=win,defaultextension='.png',initialfile='PhotoSeed37_original_'+str(a['unified'].get('retry_seed',a['seed']))+'.png',filetypes=[('PNG','*.png')])
                    if not name:return
                    try:
                        with open(name,'xb') as f:
                            Image.fromarray(a['pictures'][0]).save(f,'PNG')
                    except OSError as e:messagebox.showerror('원본 저장 실패',str(e),parent=win)
                btn(win,'화살표 없는 생성 원본 저장',save_generated,True).pack(pady=10)
            return
        area.insert('end','Qwen3가 정리한 내용 · 번역과 사실관계를 확인하세요.\n')
        for i,fact in enumerate(a.get('facts',[])):
            area.insert('end',f'{i+1}. '+fact+'\n'+a['guide'][2*i+2]+'\n\n')
        for i,scene in enumerate(a['scenes']):
            title=a['guide'][0 if len(a['scenes'])==1 else 1+2*i]
            area.insert('end',title+'   ·   '+a['backends'][i]+'   ·   시드 '+str((a['seed']+i)%2147483648)+'\n'+gen.poster.direction(scene,a['prompt'])+'\n\n')
        area.configure(state='disabled')
        lab(win,'바꾸고 싶은 삽화만 영어로 다시 설명하세요.',10,TEAL,True).pack(pady=6)
        fields=[]
        for i,s in enumerate(a['scenes']):
            r=box(win);r.pack(fill='x',padx=10,pady=3)
            lab(r,str(i+1),10,TEAL,True,width=3).pack(side='left')
            entry=tk.Entry(r,font=(F,10));entry.insert(0,s);entry.pack(side='left',fill='x',expand=True,ipady=3)
            fields.append(entry)
        def redraw():
            if self.busy or self.item is not a:
                win.destroy();return
            try:patch=gen.poster.revision(a,[e.get() for e in fields])
            except ValueError as e:messagebox.showerror('삽화 확인',str(e),parent=win);return
            self.start(patch)
            if self.busy:win.destroy()
        btn(win,'수정한 삽화만 다시 그리기',redraw,True).pack(pady=8)

    def set_ratio(self,i):self.ratio=i;select(self.ratios,i)
    def next(self):
        self.example=(self.example+1)%len(gen.EXAMPLES)
        self.text.delete('1.0','end');self.text.insert('1.0',gen.EXAMPLES[self.example])
    def lock(self):
        for b in [self.load,self.go,self.entry,self.text,self.sample,self.dice,self.edit,*self.tasks,*self.modes,*self.ratios]:b.configure(state='disabled' if self.busy else 'normal')
        self.revise.configure(state='normal' if self.item and not self.busy else 'disabled',text='안내문 수정' if self.item and 'guide' in self.item else '글자 교정')
        self.hint['text']='한 장에 2~6개를 설명합니다. 찾지 못하면 위치 미확인으로 표시합니다.' if self.task==3 else '물체 크기에 맞춰 글씨와 줄 수를 조절합니다. 직접 넣은 줄바꿈도 유지합니다.'
        self.explain.configure(state=self.revise['state'] if self.item and 'guide' in self.item else 'disabled',text='위치 확인' if self.item and self.item.get('unified') else '삽화 지시문')
        if not self.mode:
            self.detail['text']='상가 거리는 PS24 명암에 점포와 간판을 프로그램으로 그립니다.'
        if self.task==3:
            self.detail['text']='구조도는 6.15B 전용으로 시작합니다. 정확한 위치가 필요하면 내부 사진을 열어 주세요.'
        elif self.mode:
            self.detail['text']='문구만 필요하면 배경 생성 없이 바로 배치합니다. 결과에서 글자 교정을 눌러 수정할 수 있습니다.'
        self.speed.configure(state='disabled' if self.busy or self.input is not None or not self.mode else 'normal')
        self.many.configure(state='disabled' if self.busy or self.input is not None or self.task==2 or not self.mode else 'normal',text='6.15B 전용 · 메모리 부족 시 대기 후 중단' if self.task==3 else '안내문도 항목마다 삽화 생성  ·  느림')
        if self.input is not None:
            for b in [self.sample,self.tasks[1],self.dice,self.entry]:b.configure(state='disabled')
        self.go.configure(text='사진에서 부품 찾기' if self.input is not None and self.task==3 else '사진에 글자 넣기' if self.input is not None else '그림 만들기    ↵')
        self.abort.configure(state='normal' if self.busy and not self.finished_at else 'disabled')
        self.savebtn.configure(state='normal' if self.item and not self.busy else 'disabled')
        self.toggle.configure(state='normal' if self.item and self.item['plain'] is not None and not self.busy else 'disabled',text='글자 표시' if self.plain else '글자 숨김')
        other=self.other()
        self.compare.configure(state='normal' if other and not self.busy else 'disabled',text=(other['mode']+' 보기') if other else '비교 보기')
        if self.previous is not None and not self.item and not self.busy:
            self.compare.configure(state='normal',text='이전 결과 보기')
    def other(self):
        if self.item is None:return
        return self.results.get('혼합' if self.item['mode']=='자체' else '자체')
    def swap(self):
        if not self.busy and self.previous is not None and not self.item:
            self.item,self.previous=self.previous,None
            self.partial=None
            self.plain=False;self.restore()
            self.header['text']='이전 결과'
            self.info['text']='이전 요청  ·  '+self.item['prompt'][:86]
            self.clock['text']=''
            return
        if self.other() and not self.busy:self.item=self.other();self.plain=False;self.restore()
    def unsuccessful(self,reason,cancelled=False,partial=None):
        self.partial=partial
        if self.item is not None:self.previous=self.item
        self.item=None;self.pending=None;self.busy=False;self.plain=False
        self.progress=self.target=0;self.finished_at=None
        self.restore()
        self.header['text']='설명 초안 · 삽화 보류' if partial else '생성 중단' if cancelled else '생성 실패'
        self.info['text']=reason[:105]
    def halt(self):
        if self.busy and not self.finished_at:self.stop.set();self.phase='중단하는 중'
    def close(self):
        if self.busy:self.closing=True;self.halt()
        else:self.w.destroy()
    def start(self,revision=None):
        if self.busy:return
        text=self.text.get('1.0','end').strip()
        try:
            if not text:raise ValueError('만들고 싶은 장면이나 문구를 입력하세요.')
            seed=int(self.seed.get())
            if not 0<=seed<=2147483647:raise ValueError('시드는 0~2147483647 사이로 입력하세요.')
        except ValueError as e:self.unsuccessful(str(e));return
        quick=self.quick.get() and self.input is None
        task=self.task;full=bool(self.full.get()) or (not quick and task==0 and gen.poster.diagram(text))
        key=(text,seed,self.shapes[self.ratio],self.input_id,self.pin,task,full,quick);mix=bool(self.mode)
        if revision is not None and (not mix or key!=self.item['key']):
            messagebox.showinfo('설정 확인','처음 생성한 요청과 시드, 화면 비율, 생성 방식을 유지해 주세요.',parent=self.w)
            return
        old=self.results.get('혼합' if mix else '자체')
        if (old and not old.get('saved')) or any(v['key']!=key and not v.get('saved') for v in self.results.values()):
            if not messagebox.askyesno('새 그림','저장하지 않은 이전 결과가 교체됩니다. 계속할까요?',parent=self.w):return
        if revision is not None:self.guide_cache=revision
        self.partial=None
        self.busy=True;self.startat=time.monotonic();self.target=1;self.progress=0;self.frame=0;self.last_frame=0
        # Late events from the previous request cannot finish a new one.
        self.events=events=queue.Queue()
        self.stop=stop=threading.Event()
        self.pending=None;self.finished_at=None;self.phase='입력 확인';self.lock()
        self.step_since=self.startat
        self.clock['text']=''
        self.info['text']='단계별 진행률입니다. 단계마다 걸리는 시간은 다릅니다.'
        self.header['text']='혼합 생성 중' if mix else '자체 생성 중'
        self.draw()
        def work():
            try:
                import fast35
                fast35.enable(quick)
                item=gen.generate(*key[:3],mix,stop,lambda p,s:events.put(('step',(p,s))),self.input,self.pin,task,full,self.guide_cache)
                item['key']=key;events.put(('result',item))
            except MemoryError as e:
                request=gen.poster.requested_text(text,task)
                if mix and self.input is None and (task in (1,3) or (task==0 and gen.poster.intent(text))) and self.guide_cache.get('values') and self.guide_cache.get('prompt')==(request,full or gen.poster.diagram(request)):
                    events.put(('partial',(str(e),list(self.guide_cache['values']))))
                else:events.put(('error',str(e) or '메모리가 부족합니다. 다른 앱을 닫고 다시 시도하세요.'))
            except Exception as e:events.put(('error',str(e)))
            finally:events.put(('done',None))
        try:threading.Thread(target=work,daemon=True).start()
        except RuntimeError as e:self.unsuccessful(str(e))
    def poll(self):
        try:self.poll_once()
        except Exception as e:
            self.stop.set()
            self.unsuccessful('화면 갱신 오류 · '+str(e))
            if self.w.winfo_exists():self.w.after(100,self.poll)
    def poll_once(self):
        now=time.monotonic()
        while not self.events.empty():
            kind,data=self.events.get_nowait()
            if kind=='done':
                if self.busy and self.pending is None:self.unsuccessful('생성 작업이 결과 없이 종료됐습니다. 다시 시도하세요.')
                continue
            if kind=='step':
                self.target=max(self.target,min(99,data[0]))
                if self.phase!=data[1]:self.step_since=now
                if not self.stop.is_set():self.phase=data[1]
            elif kind=='partial' and not self.stop.is_set():
                self.unsuccessful(data[0],partial=data[1])
            elif kind=='error' or self.stop.is_set():
                self.unsuccessful('중단했습니다.' if self.stop.is_set() else str(data),self.stop.is_set())
            else:
                self.pending=data;self.target=100;self.phase='그림 준비 완료'
        if self.busy:
            self.clock['text']=f'{now-self.startat:.1f}초'
            self.info['text']=f'{self.phase}  ·  이 단계 {int(now-self.step_since)}초'
            if self.stop.is_set() and self.pending:
                self.unsuccessful('중단했습니다.',True)
            elif self.finished_at and now-self.finished_at>=.30:
                self.previous=None;self.item=self.pending;self.pending=None;self.busy=False;self.plain=False
                self.item['duration']=self.finished_at-self.startat
                self.results={k:v for k,v in self.results.items() if v['key']==self.item['key']}
                self.results[self.item['mode']]=self.item;self.restore()
            else:
                gap=self.target-self.progress
                self.progress+=min(gap,max(1,int(.25*gap)))
                if self.progress==100 and self.finished_at is None:self.finished_at=now;self.lock()
                if now>=self.last_frame:
                    self.frame=(self.frame+1)%len(self.frames)
                    self.last_frame=now+self.frames[self.frame][1]
                self.draw()
        if self.closing and not self.busy:self.w.destroy();return
        self.w.after(45 if self.busy else 100,self.poll)
    def shown(self):return self.item['plain'] if self.plain else self.item['pic']
    def restore(self):
        if self.item:
            h,w=self.item['pic'].shape[:2]
            self.header['text']=self.item['mode']+f'  ·  {w} × {h}'
            self.info['text']=self.item['engine'];self.clock['text']=f"100%  ·  {self.item['duration']:.1f}초"
        else:
            self.header['text']='미리보기';self.info['text']='장면을 입력하고 그림 만들기를 누르세요.    Ctrl + Enter';self.clock['text']=''
        self.lock();self.draw()
    def draw(self,*_):
        c=self.c;c.delete('all');w,h=c.winfo_width(),c.winfo_height()
        x,y=w/2,h/2
        if self.partial and not self.busy and not self.item:
            v=self.partial
            body='\n\n'.join(f'{i}. {a}   {b}' for i,(a,b) in enumerate(zip(v[1::2],v[2::2]),1))
            for size in (14,12,10,9):
                label=c.create_text(x,y,text=v[0]+'\n\n'+body,font=(F,size),width=max(1,w-60),fill=INK,tags='draft')
                bounds=c.bbox(label)
                if bounds[3]-bounds[1]<h-20 or size==9:break
                c.delete(label)
            return
        if self.busy or (not self.item and self.input is None):
            c.create_image(x,y-47 if self.busy else y-17,image=self.frames[self.frame if self.busy else 0][0],tags='logo')
            if self.busy:
                c.create_text(x,y+55,text=f'{self.progress}%',font=(F,20,'bold'),fill=TEAL,tags='percent')
                d=min(w*.35,169)
                c.create_rectangle(x-d,y+85,x+d,y+92,fill=PALE,outline='')
                if self.progress:c.create_rectangle(x-d,y+85,x-d+2*d*self.progress/100,y+92,fill=TEAL,outline='')
                c.create_text(x,y+120,text=self.phase,width=w-32,justify='center',font=(F,10),fill=DIM)
            else:c.create_text(x,y+86,text='어떤 장면을 만들까요?',font=(F,12),fill=DIM)
        else:
            im=Image.fromarray(self.shown() if self.item else self.input);im.thumbnail((max(1,w),max(1,h)),Image.Resampling.LANCZOS)
            self.preview=(x-im.width/2,y-im.height/2,im.width,im.height)
            self.photo=ImageTk.PhotoImage(im);c.create_image(x,y,image=self.photo,tags='result')
            if self.pin and self.input is not None and not self.item:
                ax,ay,w,h=self.preview
                px=ax+self.pin[0]*w/self.input.shape[1];py=ay+self.pin[1]*h/self.input.shape[0]
                c.create_oval(px-7,py-7,px+7,py+7,fill=TEAL,outline='white',width=2)
    def point(self,e):
        if self.busy:return
        if self.item and 'arrows' in self.item and not self.plain:
            ax,ay,w,h=self.preview
            u=(e.x-ax)*self.item['pic'].shape[1]/w
            v=(e.y-ay)*self.item['pic'].shape[0]/h
            if self.item.get('unified'):
                a=self.item
                for i,(x,y,bw,bh) in a['labels'].items():
                    if x<=u<x+bw and y<=v<y+bh:
                        a['selected']=i
                        self.info['text']=a['guide'][2*i+1]+' · 그림에서 화살표가 가리킬 곳을 누르세요.'
                        return
                x,y,bw,bh=a['frame']
                if x<=u<x+bw and y<=v<y+bh:
                    if 'selected' not in a:
                        self.info['text']='먼저 옮길 화살표의 부품 이름을 누르세요.'
                        return
                    i=a.pop('selected')
                    a['anchors'][i]=(min(1,(u-x)/(bw-1)),min(1,(v-y)/(bh-1)))
                    self.revise_guide(a['guide'])
                    self.info['text']=a['guide'][2*i+1]+' · 위치를 바꿨습니다.'
                return
            for i,(x,y,bw,bh) in enumerate(self.item['boxes']):
                if x<=u<x+bw and y<=v<y+bh:
                    self.item['anchors'][i]=((u-x)/bw,(v-y)/bh)
                    self.revise_guide(self.item['guide'])
                    self.info['text']=self.item['guide'][2*i+1]+' · 화살표 끝을 옮겼습니다.'
                    return
            return
        if self.input is None:return
        ax,ay,w,h=self.preview
        if not ax<=e.x<ax+w or not ay<=e.y<ay+h:return
        self.pin=(int((e.x-ax)*self.input.shape[1]/w),int((e.y-ay)*self.input.shape[0]/h))
        self.item=None;self.restore();self.info['text']='선택한 물체에 새 문구를 인쇄합니다.'
    def open_image(self,path=None):
        if self.busy:return
        if any(not a.get('saved') for a in self.results.values()) and not messagebox.askyesno('사진 전환','저장하지 않은 결과를 닫을까요?',parent=self.w):return
        if self.input is None:
            from PIL import ImageOps
            path=path or filedialog.askopenfilename(parent=self.w,filetypes=[('사진','*.jpg *.png *.jpeg *.webp *.bmp')])
            if not path:return
            try:
                with Image.open(path) as im:
                    if im.width*im.height>40000000 or min(im.size)<128:raise ValueError('사진은 짧은 쪽 128px 이상, 4천만 화소 이하로 준비하세요.')
                    im.draft('RGB',(2048,2048));im.thumbnail((1600,1600),Image.Resampling.LANCZOS)
                    self.input=gen.np.array(ImageOps.exif_transpose(im).convert('RGB'))
            except Exception as exc:messagebox.showerror('사진 열기',str(exc),parent=self.w);return
            self.prior=self.text.get('1.0','end').strip()
            if self.task!=3 and self.prior=='아이폰 7의 내부 구조를 보여줘':
                self.text.delete('1.0','end');self.text.insert('1.0','표면에 “봄날 카페”라고 적어 줘')
        else:
            self.input=None;self.text.delete('1.0','end');self.text.insert('1.0',self.prior)
        self.pin=None;self.input_id+=1;self.item=None;self.results={};self.previous=None;self.partial=None
        self.load.configure(text='사진 닫기' if self.input is not None else '사진 열기')
        self.restore()
        if self.input is not None:self.info['text']='구조도에서 사진 속 대상을 입력하세요. 일반 그림에서는 문구를 인쇄합니다.'
    def revise_guide(self,values):
        a=self.item
        if a.get('unified'):
            import unified31
            result=unified31.render(values,a['aspect'],a['prompt'],a['pictures'][0],a['unified'],a['anchors'])
        else:result=gen.poster.draw(values,a['aspect'],'수정한 안내문',a['prompt'],a['pictures'],a['scenes'],a['backends'],a.get('anchors'))
        a.update(result,saved=False);self.plain=False;self.restore()
    def change(self):
        if self.item and self.item.get('sheet') and not self.busy:
            import sheet33
            return sheet33.edit(self)
        if self.item and 'guide' not in self.item:
            import adjust32
            return adjust32.open_editor(self)
        if self.busy or not self.item or 'guide' not in self.item:return
        win=tk.Toplevel(self.w);win.title('안내문 수정');win.configure(bg=PAPER);win.transient(self.w)
        entries=[]
        for i,v in enumerate(self.item['guide']):
            r=box(win);r.pack(fill='x',padx=16,pady=4)
            lab(r,'제목' if not i else (f'항목 {(i+1)//2}' if i%2 else '설명'),10,TEAL,True,width=8).pack(side='left')
            field=tk.Entry(r,font=(F,11),width=54);field.pack(side='left',ipady=3);field.insert(0,v);entries.append(field)
        def apply():
            try:self.revise_guide([t.get().strip() for t in entries])
            except ValueError as e:messagebox.showerror('문구 확인',str(e),parent=win);return
            win.destroy()
        btn(win,'다시 배치하기',apply,True).pack(fill='x',padx=16,pady=10);win.grab_set()
    def hide(self):
        if not self.busy and self.item and self.item['plain'] is not None:
            self.plain=not self.plain;self.lock();self.draw()
    def save(self):
        if self.busy or (not self.item and self.input is None):return
        guide='guide' in self.item and not self.plain
        types=[('PNG','*.png')]+([('SVG 편집 가능한 안내문','*.svg')] if guide else [])
        path=filedialog.asksaveasfilename(parent=self.w,defaultextension='.png',initialfile='PhotoSeed37_'+self.item['mode']+'_'+str(self.item['seed']),filetypes=types)
        if path:
            try:
                svg=Path(path).suffix.lower()=='.svg'
                if svg and not guide:raise OSError('SVG는 안내문만 지원합니다.')
                with open(path,'xb') as f:
                    if svg:f.write(gen.poster.svg(self.item))
                    else:Image.fromarray(self.shown()).save(f,'PNG')
                if not self.plain:self.item['saved']=True
                self.info['text']='저장 완료  ·  '+Path(path).name
            except OSError:messagebox.showerror('저장 실패','다른 이름이나 폴더를 선택하세요.',parent=self.w)
    def editor(self):
        app=q.APP/'PhotoSeed_25.exe'
        if not app.exists():self.info['text']='기존 편집기는 PhotoSeed_25.exe가 필요합니다.';return
        env=dict(os.environ,PYINSTALLER_RESET_ENVIRONMENT='1')
        subprocess.Popen([str(app)],env=env,cwd=q.APP)
        self.info['text']='25 버전에서 이미지 편집실을 열고 저장한 PNG를 선택하세요.'
def main():
    w=tk.Tk()
    if '--check' not in sys.argv:
        Studio(w);w.mainloop();return
    log=Path('check37-'+str(os.getpid())+'.txt')
    try:
        w.withdraw();ui=Studio(w);w.update()
        assert ui.seed.get()=='42'
        guide='--guide' in sys.argv
        if '--sheet' in sys.argv:
            ui.text.delete('1.0','end');ui.text.insert('1.0',Path(sys.argv[sys.argv.index('--sheet')+1]).read_text('utf-8-sig'))
        elif guide:
            ui.text.delete('1.0','end');ui.text.insert('1.0',sys.argv[sys.argv.index('--guide')+1])
            if '--file' in sys.argv:
                ui.text.delete('1.0','end');ui.text.insert('1.0',Path(sys.argv[sys.argv.index('--file')+1]).read_text('utf-8-sig'))
            if '--quality' in sys.argv:ui.quick.set(False)
            if '--wide' in sys.argv:ui.set_ratio(1)
            if '--pure' in sys.argv:ui.set_mode(0)
            if '--full' in sys.argv:ui.full.set(True)
            if '--diagram' in sys.argv:ui.set_task(3)
            if '--strict' in sys.argv:ui.full.set(True)
            if '--photo' in sys.argv:
                ui.set_task(2 if '--lettering' in sys.argv else 3)
                ui.open_image(sys.argv[sys.argv.index('--photo')+1])
                assert ui.input is not None
            if '--seed' in sys.argv:ui.seed.set(sys.argv[sys.argv.index('--seed')+1])
        else:
            ui.set_mode(0);ui.text.delete('1.0','end');ui.text.insert('1.0',gen.EXAMPLES[0])
        ui.start();seen=[]
        while ui.busy:
            w.update();time.sleep(.023)
            if ui.busy:
                assert ui.c.find_withtag('logo') and not ui.c.find_withtag('result')
                seen.append(ui.progress)
        assert ui.item is not None,ui.info['text']
        assert seen==sorted(seen) and 100 in seen
        a=ui.item
        assert not gen.np.array_equal(a['pic'],a['plain'])
        Image.fromarray(ui.shown()).save(log.with_suffix('.png'))
        if 'raw_scene' in a:Image.fromarray(a['raw_scene']).save(log.with_suffix('.raw.png'))
        if '--sheet' in sys.argv:
            import json
            log.with_suffix('.json').write_text(json.dumps(a['typeset'],ensure_ascii=False),'utf8')
            assert a['seed']==42
            panel=ui.change();panel.withdraw()
            next(b for b in panel.winfo_children() if isinstance(b,tk.Button) and b['text']=='적용').invoke()
            ui.hide();assert gen.np.array_equal(ui.shown(),a['plain'])
        elif '--lettering' in sys.argv:
            import json
            assert [r['value'] for r in a['records']]==a['ink_spec']['groups']
            log.with_suffix('.json').write_text(json.dumps([{k:v for k,v in r.items() if k!='surface'} for r in a['records']],ensure_ascii=False),'utf8')
            ui.hide();assert gen.np.array_equal(ui.shown(),a['plain'])
            panel=ui.change();panel.withdraw()
            buttons=[b for row in panel.winfo_children() for b in row.winfo_children() if isinstance(b,tk.Button)]
            if '--editfile' in sys.argv:
                edit=Path(sys.argv[sys.argv.index('--editfile')+1]).read_text('utf-8-sig').strip()
                entry=next(b for b in panel.winfo_children() if isinstance(b,tk.Text))
                entry.delete('1.0','end');entry.insert('1.0',edit)
            if '--tweak' in sys.argv:
                target,size,spacing,font=panel.sign_controls
                old=a['records']
                size.set('75%');spacing.set('+8');font.set('도현')
            next(b for b in buttons if b['text']=='현재 위치에서 미리 보기').invoke()
            status=[b.getvar(b['textvariable']) for b in panel.winfo_children() if isinstance(b,tk.Label) and b['textvariable']]
            assert any('배치를 확인' in msg for msg in status),status
            if '--tweak' in sys.argv:
                next(b for b in buttons if b['text']=='적용').invoke()
                newer=a['records']
                assert newer[0]['options']['size']==75 and newer[0]['options']['tracking']==8
                assert newer[0]['layout']['ink_bounds'][3]<old[0]['layout']['ink_bounds'][3]
                assert [v['layout'] for v in old[1:]]==[v['layout'] for v in newer[1:]]
                Image.fromarray(ui.shown()).save(log.with_suffix('.edited.png'))
            elif '--editfile' in sys.argv:
                next(b for b in buttons if b['text']=='적용').invoke()
                assert a['records'][0]['value']==edit
                assert len(a['records'][0]['layout']['lines'])>4
                Image.fromarray(ui.shown()).save(log.with_suffix('.edited.png'))
            else:panel.destroy()
        elif guide:
            import json
            log.with_suffix('.json').write_text(json.dumps({k:a[k] for k in ('prompt','guide','scenes','backends','unified') if k in a},ensure_ascii=False),'utf8')
            log.with_suffix('.svg').write_bytes(gen.poster.svg(a))
            assert len(a['pictures'])==len(a['scenes'])>0
            if gen.poster.diagram(a['prompt']):
                assert len(a['pictures'])==1 and a['unified']
                assert len(a['arrows'])==len(a['unified']['points'])<=len(a['guide'])//2
                for (x,y,bw,bh),arrow in zip(a['boxes'],a['arrows']):
                    tx,ty=arrow['line'][-1]
                    assert x<=tx<x+bw and y<=ty<y+bh
                from types import SimpleNamespace
                ui.preview=(0,0,a['pic'].shape[1],a['pic'].shape[0])
                x,y,bw,bh=a['labels'][0]
                ui.point(SimpleNamespace(x=x+15,y=y+15))
                x,y,bw,bh=a['frame']
                ui.point(SimpleNamespace(x=x+bw*.25,y=y+bh*.5))
                assert abs(a['anchors'][0][0]-.25)<.01
            ui.show_plan()
            ui.hide();assert gen.np.array_equal(ui.shown(),a['plain'])
            ui.revise_guide(['바꾼 제목']+a['guide'][1:])
            assert ui.item['guide'][0]=='바꾼 제목'
        # Reproduce a failed next request with a previous image still present.
        ui.input=None
        a['saved']=True
        ui.seed.set('invalid');ui.start();w.update()
        assert ui.item is None and not ui.c.find_withtag('result') and not ui.clock['text']
        assert str(ui.savebtn['state'])=='disabled' and ui.progress==0
        ui.swap();assert ui.item is a
        ui.set_mode(0);ui.set_task(2);ui.seed.set('36')
        ui.text.delete('1.0','end');ui.text.insert('1.0','zzqxvvt')
        ui.start()
        while ui.busy:w.update();time.sleep(.02)
        assert ui.item is None and not ui.c.find_withtag('result') and not ui.clock['text']
        assert ui.header['text']=='생성 실패' and ui.previous is a
        ui.swap();assert ui.item is a and ui.header['text']=='이전 결과'
        log.write_text(str(a['duration'])+' s\n'+a['engine']+'\n오류 후 이전 그림 분리 및 복구 확인','utf8')
    except Exception:log.write_text(traceback.format_exc(),'utf8');sys.exit(1)
    finally:w.destroy()
if __name__=='__main__':main()
