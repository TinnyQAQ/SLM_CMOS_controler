"""Canvas-based scalar plots. View ranges are in input sample coordinates."""
import tkinter as tk
from tkinter import ttk
import numpy as np
import cv2
from PIL import Image,ImageTk

MAPS=('Parula','Jet','Turbo','Hot','Gray','Viridis')
NORMS=('Min-Max','最大值','相机位深','自定义')
BLUE='#1657d9'
INK='#14253c'
def palette(name):
    v=np.arange(256,dtype=np.uint8)
    if name=='Gray':
        return np.repeat(v[:,None],3,1)
    return cv2.applyColorMap(v,getattr(cv2,'COLORMAP_'+name.upper())).reshape(256,3)[:,::-1].copy()

def bounds(a):
    if a.dtype.kind=='f' and not np.isfinite(a).all():
        a=a[np.isfinite(a)]
    return (float(a.min()),float(a.max())) if a.size else (0.,1.)

def limits(lo,hi,mode,norm,span,custom,cap):
    if mode=='归一化':
        if norm=='最大值': return 0.,hi if hi>0 else 1.
        if norm=='相机位深': return 0.,float(cap)
        if norm=='自定义': return custom
    elif span=='自定义':
        return custom
    elif span=='相机位深':
        return 0.,float(cap)
    return lo,hi if hi>lo else lo+1.

def spacing(unit):
    if unit=='px': return 1.
    return 4.8/(1000 if unit=='mm' else 1)

class Plot:
    def __init__(self,parent,app,result):
        self.app,self.result=app,result
        self.box=tk.Frame(parent,bg='white',highlightbackground='#c8d6ec',highlightthickness=1)
        bar=ttk.Frame(self.box,padding=5)
        bar.pack(fill='x')
        self.title=ttk.Label(bar,text='处理结果' if result else 'CMOS 原始画面',style='Head.TLabel')
        self.title.pack(side='left')
        self.mode=ttk.Combobox(bar,values=('绝对值','归一化'),width=7,state='readonly')
        self.mode.current(int(result))
        self.mode.pack(side='right')
        self.mode.bind('<<ComboboxSelected>>',lambda e:self.draw())
        self.cv=cv=tk.Canvas(self.box,bg='white',highlightthickness=0,width=300,height=220,cursor='crosshair')
        cv.pack(fill='both',expand=True)
        self.info=ttk.Label(self.box,anchor='center',style='Sub.TLabel',padding=5)
        self.info.pack(fill='x')
        self.data=self.drag=self.area=None
        self.reset()
        cv.bind('<Configure>',lambda e:self.draw())
        cv.bind('<MouseWheel>',self.wheel)
        cv.bind('<ButtonPress-1>',self.down)
        cv.bind('<B1-Motion>',self.move)
        cv.bind('<ButtonRelease-1>',self.up)
        cv.bind('<Motion>',self.hover)
        cv.bind('<Double-Button-1>',lambda e:self.change(1,.5,.5))
        cv.bind('<Enter>',lambda e:setattr(app,'active',self))

    def reset(self):
        self.zoom,self.x,self.y=1.,.5,.5

    def set(self,data,cap):
        if self.data is None or data.shape!=self.data.shape:
            self.reset()
        self.data,self.cap=data,cap
        self.extent=bounds(data)
        self.draw()

    def change(self,z,x,y,link=True):
        maxzoom=max(1,min(self.data.shape)/3) if self.data is not None else 10000.
        self.zoom=z=max(1.,min(maxzoom,z))
        off=.5/z
        self.x=max(off,min(1-off,x))
        self.y=max(off,min(1-off,y))
        self.draw()
        if link and self.app.value('link'):
            for p in self.app.plots:
                if p!=self and p.box.winfo_manager():
                    p.change(z,self.x,self.y,False)

    def wheel(self,e):
        self.magnify(1.25 if e.delta>0 else .8,e.x,e.y)

    def magnify(self,f,x=None,y=None):
        if self.area:
            l,t,w,h=self.area
            z=max(1,min(self.zoom*f,10000))
            dx=0 if x is None else (x-l)/w-.5
            dy=0 if y is None else (y-t)/h-.5
            self.change(z,self.x+dx*(1/self.zoom-1/z),self.y+dy*(1/self.zoom-1/z))

    def down(self,e):
        self.drag=(e.x,e.y,self.x,self.y)

    def move(self,e):
        if not self.drag or not self.area:return
        x,y,cx,cy=self.drag
        l,t,w,h=self.area
        if self.app.value('box'):
            self.cv.delete('roi')
            self.cv.create_rectangle(x,y,e.x,e.y,outline='white',dash=(4,2),tags='roi')
        else:
            self.change(self.zoom,cx+(x-e.x)/w/self.zoom,cy+(y-e.y)/h/self.zoom)

    def up(self,e):
        if self.drag and self.area and self.app.value('box'):
            x,y,cx,cy=self.drag
            l,t,w,h=self.area
            scale=max(abs(x-e.x)/w,abs(y-e.y)/h)
            if scale>.01:
                self.change(self.zoom/scale,cx+((x+e.x-2*l)/w-1)/2/self.zoom,
                            cy+((y+e.y-2*t)/h-1)/2/self.zoom)
        self.cv.delete('roi')
        self.drag=None

    def hover(self,e):
        if not self.area or self.data is None:return
        l,t,w,h=self.area
        if not l<=e.x<l+w or not t<=e.y<t+h:return
        x=min(self.data.shape[1]-1,int(self.left+(e.x-l)*self.nx/w))
        y=min(self.data.shape[0]-1,int(self.top+(e.y-t)*self.ny/h))
        self.readout(y,x)

    def readout(self,y,x):
        val=float(self.data[y,x])
        u=self.unit
        text=f'X {x*self.step:.5g}   Y {y*self.step:.5g} {u}     值 {val:.6g}'
        if not self.result:text+=' DN'
        if self.mode.current():text+=f'    归一化 {np.clip((val-self.lo)/(self.hi-self.lo),0,1):.4f}'
        self.info.configure(text=text)

    def draw(self):
        a=self.data
        c=self.cv
        c.delete('all')
        self.area=None
        W,H=c.winfo_width(),c.winfo_height()
        if a is None:
            self.info.configure(text='—')
            c.create_text(W/2,H/2,text='等待算法结果' if self.result else '点击「开始预览」查看画面',fill='#6d809c')
            return
        if not self.box.winfo_manager():return
        get=self.app.value
        color=get('bar')
        aw,ah=W-(152 if color else 82),H-72
        if min(aw,ah)<15:return
        ny,nx=a.shape
        self.fit=min(aw/nx,ah/ny)
        w,h=max(1,int(nx*self.fit)),max(1,int(ny*self.fit))
        l,t=56+(aw-w)//2,26+(ah-h)//2
        self.area=(l,t,w,h)
        self.nx,self.ny=nx/self.zoom,ny/self.zoom
        self.left,self.top=max(0,nx*self.x-self.nx/2),max(0,ny*self.y-self.ny/2)
        self.unit='px' if self.result and not get('spatial') else get('unit')
        self.step=spacing(self.unit)
        lo,hi=limits(*self.extent,self.mode.get(),get('norm'),get('span'),self.app.custom,self.cap)
        self.lo,self.hi=lo,hi
        xi=np.minimum((self.left+np.arange(w)*self.nx/w).astype(int),nx-1)
        yi=np.minimum((self.top+np.arange(h)*self.ny/h).astype(int),ny-1)
        v=a[np.ix_(yi,xi)].astype('f8')
        with np.errstate(all='ignore'):
            v=np.nan_to_num((v-lo)*(255/(hi-lo))).clip(0,255).astype('u1')
        lut=palette(get('map'))
        self.photo=ImageTk.PhotoImage(Image.fromarray(lut[v]))
        c.create_image(l,t,image=self.photo,anchor='nw')
        def text(x,y,s,anchor='center'):
            c.create_text(x,y,text=s,anchor=anchor,font=('Segoe UI',9),fill=INK)
        text(l,t-14,'Y ('+self.unit+')','w')
        text(l+w/2,t+h+33,'X ('+self.unit+')')
        text(l+w,t-14,f'{self.zoom:.2f} ×','e')
        ticks=4 if w>260 else 2
        for i in range(ticks+1):
            k=i/ticks
            text(l+k*w,t+h+12,f'{(self.left+k*(max(0,self.nx-1)))*self.step:.5g}')
            text(l-6,t+k*h,f'{(self.top+k*(max(0,self.ny-1)))*self.step:.5g}','e')
        if color:
            x=l+w+16
            self.cb=ImageTk.PhotoImage(Image.fromarray(lut[::-1,None,:]).resize((14,h)))
            c.create_image(x,t,image=self.cb,anchor='nw')
            text(x,t-14,'0–1' if self.mode.current() else ('值' if self.result else 'DN'),'w')
            for i in range(5):
                k=i/4
                text(x+19,t+h*k,f'{1-k:.2f}' if self.mode.current() else f'{hi-(hi-lo)*k:.4g}','w')
        if self.drag and get('box'):
            x,y,*_=self.drag
            c.create_rectangle(x,y,c.winfo_pointerx()-c.winfo_rootx(),c.winfo_pointery()-c.winfo_rooty(),outline='white',tags='roi')
        self.readout(min(ny-1,int(self.y*ny)),min(nx-1,int(self.x*nx)))
        self.hover(type('Point',(),dict(x=c.winfo_pointerx()-c.winfo_rootx(),y=c.winfo_pointery()-c.winfo_rooty())))

