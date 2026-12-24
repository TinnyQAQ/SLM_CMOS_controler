"""SLM–CMOS desktop console, one camera and one Blink HDMI SLM."""
import math, os, sys, time, ctypes, queue
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
from engine import Engine,SOURCES,SAVES,red_plane,hw
from plot import Plot,MAPS,NORMS,BLUE,INK
from bridge import HERE

BG='#edf2f9'
def line(parent,**kw):
    f=ttk.Frame(parent,**kw)
    f.pack(fill='x',pady=3)
    return f

def put(w,expand=False,side='left'):
    w.pack(side=side,fill='x' if expand else 'none',expand=expand,padx=3)
    return w

def label(p,text,head=False,expand=False):
    return put(ttk.Label(p,text=text,style='Head.TLabel' if head else 'TLabel'),expand)

def button(p,text,func,accent=False,expand=False):
    return put(ttk.Button(p,text=text,command=func,style='Accent.TButton' if accent else 'TButton',width=0),expand)

class Console:
    def __init__(self,root,demo=True):
        self.root=root
        root.title('SLM–CMOS 实验控制台    v1.1')
        root.configure(bg=BG)
        root.geometry(f'{min(1570,root.winfo_screenwidth()-35)}x{min(950,root.winfo_screenheight()-90)}')
        root.minsize(1050,665)
        root.option_add('*Font',('Microsoft YaHei UI',10))
        s=ttk.Style()
        s.theme_use('clam')
        root.tk.call('tk','scaling',min(float(root.tk.call('tk','scaling')),1.52))
        s.configure('.',font=('Microsoft YaHei UI',10),background='white',foreground=INK)
        s.configure('Head.TLabel',font=('Microsoft YaHei UI',11,'bold'))
        s.configure('Sub.TLabel',foreground='#375474',background='#f0f5fb')
        s.configure('TButton',borderwidth=1,background='#f3f7ff',padding=(8,5),bordercolor='#c5d3e7')
        s.configure('Accent.TButton',background=BLUE,foreground='white',bordercolor=BLUE)
        s.map('Accent.TButton',background=[('disabled','#b2bfd2'),('active','#1744bb')])
        s.map('TCombobox',fieldbackground=[('readonly','white')],foreground=[('readonly',INK)])
        s.configure('TCombobox',padding=4)
        s.configure('TEntry',padding=4)
        self.engine=Engine()
        self.v={}
        self.controls={}
        self.actions=[]
        self.files=[]
        self.pending_phase=None
        self.confirmed_override=None
        self.i=0
        self.custom=(0.,4095.)
        self.last=None
        self.busy=self.running=self.closing=False
        self.frames=0
        self.clock=time.monotonic()
        self.prev=[0,0,0]
        defaults=dict(demo=demo,source=SOURCES[0],map='Gray',unit='mm',bar=True,link=True,
          box=False,norm='Min-Max',span='自动',spatial=False,low='0',high='4095',
          exposure='10000',pixel='BayerRG12',settle='200',dll=str(hw.DEFAULT_DLL),lut=str(hw.DEFAULT_LUT),
          policy='center',pad='0',allow=False,init='750',depth='3',limit='0',
          file=str(HERE/'algorithms'/'mean_frames.py'),fn='mean_frames',lang='Python',mode='单帧',n='4',
          save=SAVES[0],format='tif',result_fmt='npy',output=str(HERE/'results'),images='',index='1')
        for k,v in defaults.items():
            self.v[k]=(tk.BooleanVar if isinstance(v,bool) else tk.StringVar)(root,value=v)
        header=ttk.Frame(root,padding=(12,6))
        header.pack(fill='x')
        put(ttk.Label(header,text='◉   SLM–CMOS 实验控制台',font=('Microsoft YaHei UI',15,'bold')),True)
        self.camera=put(ttk.Label(header,text='待机',foreground='#00725b'))
        self.slm=label(header,'SLM 未初始化')
        self.demo=self.check(header,'demo','模拟模式',self.switch)
        self.actions.append(button(header,'设备设置',self.settings))
        foot=ttk.Frame(root,padding=(6,2))
        foot.pack(side='bottom',fill='x')
        button(foot,'运行日志',self.logs)
        self.msg=put(ttk.Label(foot,width=37,foreground='#465b7d'),True)
        self.speed=label(foot,'取图 —     处理 —     显示 —')
        self.history=[]
        body=tk.Frame(root,bg=BG)
        body.pack(fill='both',expand=True,padx=8,pady=7)
        right=self.sidebar=tk.Frame(body,bg=BG,width=342)
        right.pack(side='right',fill='y',padx=(8,0))
        right.pack_propagate(False)
        fixed=ttk.Frame(right,padding=(7,2))
        fixed.pack(side='bottom',fill='x')
        scroll=ttk.Scrollbar(right)
        scroll.pack(side='right',fill='y')
        cv=tk.Canvas(right,bg=BG,highlightthickness=0,yscrollcommand=scroll.set)
        cv.pack(fill='both',expand=True)
        scroll.configure(command=cv.yview)
        side=tk.Frame(cv,bg=BG)
        pane=cv.create_window(0,0,window=side,anchor='nw')
        side.bind('<Configure>',lambda e:cv.configure(scrollregion=cv.bbox('all')))
        cv.bind('<Configure>',lambda e:cv.itemconfigure(pane,width=e.width))
        def panel(title):
            f=ttk.Frame(side,padding=9)
            f.pack(fill='x',pady=(0,7))
            label(line(f),title,True)
            return f
        f=panel('CMOS 参数')
        r=line(f)
        label(r,'曝光 μs')
        self.entry(r,'exposure',9,True).bind('<Return>',lambda e:self.update_live())
        button(r,'应用',self.update_live)
        r=line(f)
        label(r,'像素格式')
        self.combo(r,'pixel',hw.PIXEL_FORMATS,13,self.update_live,True)
        r=line(f)
        self.preview=button(r,'开始预览',self.toggle,True,True)
        self.snap=button(r,'单次拍照',lambda:self.capture(True),False,True)
        f=panel('SLM 控制')
        self.path(f,'images','相位目录')
        r=line(f)
        self.picker=put(ttk.Combobox(r,width=14,state='readonly'),True)
        self.picker.set('选择全息图')
        self.picker.bind('<<ComboboxSelected>>',lambda e:self.select(self.picker.current()))
        self.open_phase=button(r,'打开图片',self.browse_phase)
        r=line(f)
        self.thumb=put(ttk.Label(r,text='未选图',width=9,anchor='center',style='Sub.TLabel'))
        sub=put(ttk.Frame(r),True)
        self.phase_status=put(ttk.Label(line(sub),text='选图即更新',foreground='#047963',width=20),True)
        r=line(sub)
        self.back=button(r,'◀',lambda:self.select(self.i-1))
        self.entry(r,'index',5).bind('<Return>',lambda e:self.jump())
        self.total=label(r,'/ 0')
        self.forward=button(r,'▶',lambda:self.select(self.i+1))
        f=panel('自动采集')
        r=line(f)
        label(r,'稳定延时 ms')
        self.entry(r,'settle',8,True)
        self.path(f,'output','保存目录')
        for k,title,values in [('save','保存内容',SAVES),('format','原始格式',('tif','raw','png','npy','彩色 PNG','彩色 BMP')),
                               ('result_fmt','结果格式',('npy','tif'))]:
            r=line(f)
            label(r,title)
            self.combo(r,k,values,14,None,True)
        r=line(f)
        label(r,'最多张数（0 全部）')
        self.entry(r,'limit',5,True)
        self.start=button(line(fixed),'▶  开始自动采集',lambda:self.capture(False),True,True)
        self.cancel=button(line(fixed),'停止采集并保存已拍帧',self.engine.stop.set,False,True)
        self.progress=label(line(fixed),'未开始')
        left=ttk.Frame(body,padding=6)
        left.pack(fill='both',expand=True)
        r=line(left)
        label(r,'预览来源')
        self.combo(r,'source',SOURCES,15,self.layout)
        label(r,'渲染方式')
        self.combo(r,'map',MAPS,10,self.redraw)
        self.check(r,'bar','显示色标',self.redraw)
        r=line(left)
        label(r,'坐标')
        self.combo(r,'unit',('px','μm','mm'),4,self.redraw)
        for name,fn in [('−',lambda:self.active.magnify(.8)),('+',lambda:self.active.magnify(1.25)),
            ('1:1',self.one),('适应',lambda:self.active.change(1,.5,.5)),('全屏',self.full)]:
            button(r,name,fn)
        self.check(r,'box','框选')
        self.check(r,'link','联动缩放')
        self.check(r,'spatial','结果沿用标尺',self.redraw)
        alg=ttk.Frame(left,padding=(0,2))
        alg.pack(side='bottom',fill='x')
        r=line(alg)
        label(r,'算法接口',True)
        self.combo(r,'lang',('Python','MATLAB'),9,self.language)
        self.combo(r,'mode',('单帧','多帧'),6,self.update_live)
        label(r,'窗口')
        self.combo(r,'n',('2','3','4','5','6','8','10','16'),3,self.update_live)
        label(r,'帧')
        self.alg=put(ttk.Label(r,text='待加载',foreground='#047963'),True)
        r=line(alg)
        self.entry(r,'file',12,True)
        self.actions.append(button(r,'选择文件',self.choose_algo))
        label(r,'函数')
        self.entry(r,'fn',12)
        self.reload=button(r,'加载 / 重载',lambda:self.algorithm(False))
        self.test=button(r,'测试运行',lambda:self.algorithm(True))
        r=ttk.Frame(left)
        r.pack(side='bottom',fill='x',pady=4)
        label(r,'归一化')
        self.combo(r,'norm',NORMS,8,self.redraw)
        label(r,'范围')
        self.combo(r,'span',('自动','相机位深','自定义'),8,self.redraw)
        self.entry(r,'low',6)
        label(r,'至')
        self.entry(r,'high',6)
        button(r,'应用',self.set_range)
        button(r,'锁定',self.lock)
        self.pitch=label(r,'R · 4.8 μm')
        canvas=ttk.Frame(left)
        canvas.pack(fill='both',expand=True)
        canvas.columnconfigure((0,1),weight=1,uniform='images')
        canvas.rowconfigure(0,weight=1)
        self.plots=[Plot(canvas,self,i) for i in range(2)]
        self.layout()
        self.state('idle')
        self.log('模拟模式，不连接设备。取消勾选后才使用实机。' if demo else '实机模式')
        root.bind('<Escape>',lambda e:self.full(False))
        root.bind('<F11>',lambda e:self.full())
        root.bind('<Prior>',lambda e:self.step(-1))
        root.bind('<Next>',lambda e:self.step(1))
        root.protocol('WM_DELETE_WINDOW',self.close)
        self.poll()

    def entry(self,row,k,w,expand=False):
        e=put(ttk.Entry(row,width=w,textvariable=self.v[k]),expand)
        self.controls[k]=e
        return e
    def check(self,row,k,t,fn=None):
        return put(ttk.Checkbutton(row,text=t,variable=self.v[k],command=fn))
    def combo(self,row,k,vals,w,fn=None,expand=False):
        b=put(ttk.Combobox(row,textvariable=self.v[k],state='readonly',values=vals,width=w),expand)
        self.controls[k]=b
        if fn:b.bind('<<ComboboxSelected>>',lambda e:fn())
        return b
    def path(self,f,k,t):
        r=line(f)
        label(r,t)
        e=self.entry(r,k,10,True)
        if k=='images':e.bind('<Return>',lambda e:self.scan())
        def browse():
            v=filedialog.askopenfilename() if k in ('dll','lut') else filedialog.askdirectory()
            if v:
                self.v[k].set(v)
                if k=='images':self.scan()
        b=button(r,'…',browse)
        if k in ('images','output'):self.actions.append(b)
    def value(self,k):return self.v[k].get()
    def full(self,enable=None):
        if enable is None:enable=not self.root.attributes('-fullscreen')
        if enable and self.busy:return
        self.root.attributes('-fullscreen',enable)
        if enable:
            self.sidebar.pack_forget()
        elif not self.sidebar.winfo_manager():
            self.sidebar.pack(side='right',fill='y',padx=(8,0),before=self.sidebar.master.winfo_children()[1])
    def one(self):
        if self.active.area:self.active.change(1/self.active.fit,self.active.x,self.active.y)
    def settings(self):
        w=tk.Toplevel(self.root)
        w.title('Blink SDK 与采集设置')
        w.geometry('690x325')
        w.grab_set()
        self.path(w,'dll','SDK DLL')
        self.path(w,'lut','LUT 文件')
        r=line(w)
        label(r,'尺寸策略')
        self.combo(r,'policy',('center','strict','nearest'),9)
        for k,t in [('pad','补边灰度'),('depth','保存队列'),('init','初始化 ms')]:
            label(r,t)
            self.entry(r,k,6)
        self.check(line(w),'allow','允许 Write_image 非 1（仅完成实体切图验证后使用）')
        label(line(w),'只运行信任的算法文件。仅相机预览和单拍无需加载 SLM。')
        label(line(w),'单拍为新触发的一张图，多帧保存模式下为一组。手动切图不会停止 CMOS 预览。')
        button(line(w),'完成',w.destroy)
    def set_range(self):
        try:
            a,b=float(self.value('low')),float(self.value('high'))
            if not math.isfinite(b-a) or b<=a:raise ValueError()
        except ValueError:return self.log('请输入有限且递增的上下限')
        self.custom=(a,b)
        self.v['span'].set('自定义')
        if self.active.mode.current():self.v['norm'].set('自定义')
        self.redraw()
    def lock(self):
        if self.active.area:
            self.v['low'].set(str(self.active.lo))
            self.v['high'].set(str(self.active.hi))
            self.set_range()
    def redraw(self):
        for p in self.plots:p.draw()
    def layout(self,update=True):
        src=self.value('source')
        self.active=self.plots[int(src==SOURCES[1])]
        for p in self.plots:p.box.grid_forget()
        for i,p in enumerate(self.plots):
            if src==SOURCES[2] or src==SOURCES[i]:
                p.box.grid(row=0,column=i if src==SOURCES[2] else 0,columnspan=1 if src==SOURCES[2] else 2,sticky='nsew',padx=2)
            p.reset()
            p.data=None
        self.redraw()
        if self.last is not None:self.render(*self.last)
        if update:self.update_live()
    def render(self,raw,out,c):
        cap=255 if c['pixel']=='BayerRG8' else 4095
        p,q=self.plots
        p.set(red_plane(raw),cap)
        if out is not None:
            q.title.configure(text=c['lang']+' 处理结果')
            q.set(out,cap)
        elif q.data is not None:
            q.data=None
            q.draw()
    def language(self):
        ext='.py' if self.value('lang')=='Python' else '.m'
        self.v['file'].set(str(HERE/'algorithms'/('mean_frames'+ext)))
        self.v['fn'].set('mean_frames')
        self.alg.configure(text='待加载')
        self.update_live()
    def choose_algo(self):
        f=filedialog.askopenfilename(filetypes=[('算法','*.py *.m')])
        if f:
            self.v['file'].set(f)
            self.v['fn'].set(Path(f).stem)
            self.v['lang'].set('Python' if f.lower().endswith('.py') else 'MATLAB')
            self.alg.configure(text='待加载')
        self.log('请点击加载 / 重载以应用算法文件')
    def config(self,batch=False):
        c={k:v.get() for k,v in self.v.items()}
        c['channel']='R'
        if batch:
            c.update(self.phase_config())
        else:
            c.update(settle=0,limit=0)
        for k in ('settle','exposure','limit','depth','n'):
            c[k]=(float if k in ('settle','exposure') else int)(c[k])
            if not math.isfinite(c[k]) or c[k]<0:raise ValueError(k+' 参数越界')
        if not 1<=c['depth']<=64 or c['exposure']==0:raise ValueError('队列 1–64，曝光须大于零')
        if c['mode']=='单帧':c['n']=1
        if (c['source']!=SOURCES[0] or c['save']!=SAVES[0]) and Path(c['file']).suffix.lower()!=('.py' if c['lang']=='Python' else '.m'):
            raise ValueError('算法语言与扩展名不符')
        return c
    def phase_config(self):
        # Hand switching doesn't depend on unfinished camera/capture edits.
        c={k:self.value(k) for k in ('demo','dll','lut','allow','policy','init','pad')}
        c['init']=float(c['init'])
        c['pad']=int(c['pad'])
        if not math.isfinite(c['init']) or c['init']<0 or not 0<=c['pad']<=255:
            raise ValueError('初始化等待须非负，补边灰度范围 0–255')
        return c
    def dispatch(self,cmd,arg=None,config=None):
        if self.busy or self.closing:return
        try:c=config if config is not None else (self.config() if cmd not in ('stop','release') else {})
        except Exception as e:return self.log(str(e))
        self.busy=True
        self.state('batch' if cmd=='capture' else 'busy')
        if cmd in ('test','reload'):self.alg.configure(text='加载中…')
        self.engine.commands.put((cmd,arg,c))
    def toggle(self):self.dispatch('stop' if self.running else 'live')
    def update_live(self):
        self.controls['n'].state(['disabled' if self.busy or self.value('mode')=='单帧' else '!disabled'])
        if self.running and not self.busy:self.dispatch('live')
    def algorithm(self,test):
        if test and self.value('source')==SOURCES[0]:
            self.v['source'].set(SOURCES[2])
            self.layout(False)
        if test and not self.value('demo') and self.last is None:
            return self.log('请先开始预览并取得真实图像后测试')
        self.dispatch('test' if test else 'reload',self.last[0] if self.last else None)
    def switch(self):
        self.last=None
        self.confirmed_override=None
        self.phase_status.configure(text='选图即更新',foreground='#047963')
        self.thumb.configure(image='',text='未选图',width=9)
        self.layout(False)
        self.dispatch('release')
        self.log('模拟模式' if self.value('demo') else '实机模式：选目录即写入首张，选图片即更新 SLM')
    def browse_phase(self):
        file=filedialog.askopenfilename(title='选择后立即更新 SLM',filetypes=[('全息图','*.png *.bmp')])
        if file:
            path=Path(file)
            self.v['images'].set(str(path.parent))
            self.scan(selected=path)

    def scan(self,send=True,selected=None):
        if self.busy or self.closing:return False
        try:
            if not self.value('images').strip():raise ValueError('请先选择相位图目录')
            self.files=hw.input_files(Path(self.value('images')))
            self.picker.configure(values=[f.name for f in self.files])
            self.select(self.files.index(selected) if selected else 0,send)
            return True
        except Exception as e:
            self.files=[]
            self.picker.configure(values=())
            self.picker.set('未找到全息图')
            self.total.configure(text='/ 0')
            self.phase_status.configure(text='目录读取失败',foreground='#ac341c')
            self.thumb.configure(image='',text='—',width=9)
            self.log(str(e))
            return False
    def jump(self):
        try:i=int(self.value('index'))-1
        except ValueError:return self.log('请输入有效序号')
        self.select(i)
    def step(self,delta):
        if self.files and self.root.grab_current() is None:
            self.select(self.i+delta)
    def select(self,i,send=True):
        if send and (self.busy or self.closing):return
        if not self.files or self.files[0].parent!=Path(self.value('images')):
            if not send or not self.scan(False):return
        if not 0<=i<len(self.files):return self.log('图像序号超出范围')
        if send:
            try:c=self.phase_config()
            except ValueError as e:return self.log(str(e))
            if not self.verify():
                self.phase_status.configure(text='已取消写入',foreground='#ac341c')
                return
        self.i=i
        f=self.files[i]
        self.picker.current(i)
        self.v['index'].set(str(i+1))
        self.total.configure(text=f'/ {len(self.files)}')
        if send:
            self.phase_status.configure(text='更新中…',foreground=BLUE)
            self.pending_phase=self.engine.select_phase(f,c)
            self.capture_controls()

    def phase_done(self,status,thumb):
        self.photo=ImageTk.PhotoImage(thumb)
        self.thumb.configure(image=self.photo,width=72)
        ok=status in (1,'模拟')
        text='模拟已更新' if status=='模拟' else '已写入' if ok else f'写入未确认 ({status})'
        self.phase_status.configure(text=text,foreground='#047963' if ok else '#ac341c')
        if not ok:self.log(f'警告：Write_image 返回 {status}，请核对实际光路')

    def verify(self):
        if self.value('demo') or not self.value('allow'):
            self.confirmed_override=None
            return True
        key=(self.value('dll'),self.value('lut'))
        if self.confirmed_override!=key:
            if not messagebox.askyesno('未确认写入','本次会话允许 Write_image 返回非 1 后继续。已验证实体 SLM 正常切换？'):
                return False
            self.confirmed_override=key
        return True
    def capture(self,single):
        if self.busy or self.closing or self.pending_phase is not None:return
        try:c=self.config(batch=not single)
        except Exception as e:return self.log(str(e))
        if not c['output'].strip():return self.log('请选择保存目录')
        if c['format'].startswith('彩色') and c['save']!=SAVES[1]:
            if not messagebox.askokcancel('彩色导出','此选项将原始帧转换为 8 位彩色图，无法恢复完整 Bayer 数据。继续？'):return
        if single:
            files=[None]*(c['n'] if c['save']!=SAVES[0] else 1)
        else:
            if not self.scan(False) or not self.verify():return
            files=self.files[:c['limit'] or None]
            if c['save']!=SAVES[0] and len(files)%c['n']:
                return self.log(f"保存多帧结果时，相位图总数必须是 {c['n']} 的倍数")
        self.progress.configure(text='准备采集…')
        self.engine.stop.clear()
        self.dispatch('capture',files,c)
    def capture_controls(self):
        blocked=self.busy or self.pending_phase is not None
        for w in (self.snap,self.start):
            w.state(['disabled' if blocked else '!disabled'])
        self.demo.state(['disabled' if blocked or self.running else '!disabled'])
    def state(self,mode):
        busy=mode in ('batch','busy')
        self.busy=busy
        if not busy:self.running=mode=='live'
        for w in (*self.actions,self.preview,self.open_phase,self.picker,self.reload,self.test,self.back,self.forward):
            w.state(['disabled' if busy else '!disabled'])
        for k in ('source','pixel','lang','file','fn','mode','n','exposure','images','index','output','save','format','result_fmt','limit','settle'):
            self.controls[k].state(['disabled' if busy else '!disabled'])
        if self.value('mode')=='单帧':self.controls['n'].state(['disabled'])
        self.cancel.state(['!disabled' if mode=='batch' else 'disabled'])
        self.capture_controls()
        self.preview.configure(text='停止预览' if self.running else '开始预览')
        self.camera.configure(text=('模拟  ' if self.value('demo') else '实机  ')+dict(idle='待机',live='● CMOS 预览',busy='操作中',batch='采集中')[mode])
    def log(self,msg):
        self.history.append(time.strftime('%H:%M:%S  ')+msg)
        self.msg.configure(text=msg.replace('\n',' ')[:64])
        if hasattr(self,'logarea') and self.logarea.winfo_exists():
            self.logarea.insert('end',self.history[-1]+'\n')
            self.logarea.see('end')
    def logs(self):
        w=tk.Toplevel(self.root)
        w.title('运行日志')
        self.logarea=tk.Text(w,wrap='word')
        self.logarea.pack(fill='both',expand=True)
        self.logarea.insert('end','\n'.join(self.history)+'\n')
        self.logarea.see('end')
    def close(self):
        if not self.closing:
            self.closing=True
            self.engine.stop.set()
            self.engine.commands.put(('quit',None,None))
            self.log('等待当前任务结束并释放设备…')
    def poll(self):
        if self.closing and not self.engine.thread.is_alive():
            self.root.destroy()
            return
        while not self.engine.events.empty():
            k,*v=self.engine.events.get()
            if k=='state':self.state(*v)
            elif k=='alg':self.alg.configure(text=v[0])
            elif k=='slm':
                self.slm.configure(text='SLM 已初始化' if v[0].startswith('{') else 'SLM '+v[0])
                self.log('SLM '+v[0])
            elif k=='phase':
                if v[0] in self.files:self.select(self.files.index(v[0]),False)
                self.phase_done(v[1],v[2])
            elif k in ('manual_error','manual_done'):
                if v[0]!=self.pending_phase:continue
                self.pending_phase=None
                self.capture_controls()
                if k=='manual_error':
                    self.phase_status.configure(text='切图失败，见日志',foreground='#ac341c')
                    self.log(f'{v[1].name} 更新失败：{v[2]}')
                else:
                    self.phase_done(v[2],v[3])
            elif k=='progress':self.progress.configure(text=f'已拍 {v[0]} / {v[1]}')
            else:
                self.log(v[0])
                if k=='error':self.progress.configure(text='出错，请查看运行日志')
                if k in ('fallback','error'):
                    self.alg.configure(text='请查看日志')
                    if k=='fallback':
                        self.v['source'].set(SOURCES[0])
                        self.layout(False)
        try:
            self.last=self.engine.images.get_nowait()
            self.render(*self.last)
            self.frames+=1
        except queue.Empty:pass
        except Exception as e:self.log(str(e))
        dt=time.monotonic()-self.clock
        if dt>=1:
            values=self.engine.count+[self.frames]
            a,b,c=[(x-y)/dt for x,y in zip(values,self.prev)]
            self.speed.configure(text=f'取图 {a:.1f} fps     处理 {b:.1f} fps     显示 {c:.1f} fps')
            self.prev=values
            self.clock=time.monotonic()
        self.root.after(30,self.poll)

if __name__=='__main__':
    if os.name=='nt':
        ctypes.windll.user32.SetProcessDPIAware()
    root=tk.Tk()
    app=Console(root)
    root.mainloop()
