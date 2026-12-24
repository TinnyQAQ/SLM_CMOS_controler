from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from collections import deque
from datetime import datetime
import csv, json, queue, threading, time
import numpy as np
import cv2
from PIL import Image
import hardware as hw
from bridge import Worker

SAVES=('仅原始数据','仅处理结果','原始 + 处理结果')
SOURCES=('CMOS 原始画面','算法处理结果','原始 + 处理结果')

def red_plane(raw):
    """RGGB sensor samples, without demosaicing, scaling or color mapping."""
    return raw[::2,::2]

def sample(t, exposure, fmt):
    y,x=np.ogrid[-1:1:720j,-1.34:1.34:960j]
    r=np.hypot(x-.09*np.sin(t*.15), y)
    a=np.exp(-r*6)*(.6+.4*np.cos(52*r)) + .09*np.exp(-y*y*2000)*np.cos(x*21)**14
    cap=255 if fmt=='BayerRG8' else 4095
    return np.clip((a*exposure/10000+.055*np.random.random(r.shape))*cap,0,cap).astype('u1' if cap==255 else 'u2')

def save(file,a):
    tmp=file.with_suffix(file.suffix+'.part')
    with tmp.open('wb') as f:
        if file.suffix=='.npy':
            np.save(f,a,allow_pickle=False)
        elif file.suffix=='.raw':
            f.write(memoryview(np.ascontiguousarray(a)).cast('B'))
        else:
            if a.dtype not in (np.uint8,np.uint16,np.float32,np.float64):
                raise ValueError(f'{a.dtype} 请使用 NPY 保存结果')
            ok,buf=cv2.imencode(file.suffix,a)
            if not ok:
                raise RuntimeError('写图失败')
            f.write(buf)
    tmp.replace(file)

class Engine:
    """Device owner, bounded writer and single serial algorithm worker."""
    def __init__(self):
        self.events=queue.Queue()
        self.commands=queue.Queue()
        self.images=queue.Queue(maxsize=1)
        self.stop=threading.Event()
        self.algo=ThreadPoolExecutor(1)
        # Blink creates a display window. Keep its entire lifetime on one
        # thread, independent of camera retrieval, including batch writes.
        self.slm_io=ThreadPoolExecutor(1,thread_name_prefix='Blink')
        self.selection=0
        self.phase_version=0
        self.live_version=0
        self.worker=self.spec=self.cam=self.slm=self.slmkey=None
        self.count=[0,0]
        self.preview=None
        self.live=None
        self.group=[]
        self.thread=threading.Thread(target=self.loop,daemon=True)
        self.thread.start()

    def emit(self,*args):
        self.events.put(args)

    def offer(self,*args):
        try:
            self.images.get_nowait()
        except queue.Empty:
            pass
        self.images.put_nowait(args)

    def close_worker(self):
        if self.worker:
            self.worker.close()
            self.worker=None

    def process(self,raws,c,force=False):
        spec=(c['file'],c['fn'])
        try:
            if force or self.spec!=spec or not self.worker:
                self.close_worker()
                self.emit('alg','加载中…')
                self.worker=Worker(spec)
                self.spec=spec
            if not raws:
                self.emit('alg','已加载')
                return
            out,ms=self.worker.run([red_plane(a) for a in raws])
            self.count[1]+=1
            self.emit('alg',f'{ms:.1f} ms')
            return out
        except Exception:
            self.close_worker()
            raise

    def finish_preview(self,wait=False):
        if self.preview is None:
            return
        job,a,c=self.preview
        if not wait and not job.done():
            return
        self.preview=None
        try:
            out=job.result()
            if c.get('batch') or (self.live is c and self.live_version==self.phase_version):
                self.offer(a,out,c)
        except Exception as e:
            if self.live is c:
                c['skip_preview']=True
                self.live=dict(c,source=SOURCES[0])
                self.group=[]
                self.emit('fallback',str(e))
            else:
                c['skip_preview']=True
                self.emit('fallback' if c.get('batch') else 'log',str(e))

    def preview_frame(self,a,c):
        self.finish_preview()
        if c['source']==SOURCES[0] or c.get('skip_preview'):
            self.offer(a,None,c)
            return
        self.group.append(a)
        if len(self.group)>=c['n']:
            if self.preview is None and not c.get('skip_preview'):
                self.preview=(self.algo.submit(self.process,self.group,c),a,c)
            self.group=[]

    def open(self,c,trigger):
        if not c['demo']:
            try:
                self.cam=hw.open_camera(c['exposure'],c['pixel'],trigger)
            except ModuleNotFoundError as ex:
                raise RuntimeError('相机依赖未安装。请在当前 Python 环境安装 pypylon 并检查 pylon 驱动。') from ex
            try:
                self.emit('log',f"相机 {self.cam.GetDeviceInfo().GetSerialNumber()}，曝光 {self.cam.ExposureTime.Value:g} μs")
            except Exception:
                self.release()
                raise

    def release(self):
        self.live=None
        self.group=[]
        if self.cam is not None:
            cam,self.cam=self.cam,None
            try:
                if cam.IsGrabbing():
                    cam.StopGrabbing()
            finally:
                cam.Close()

    def close_slm(self):
        if self.slm:
            self.slm.close()
            self.slm=None
        self.slmkey=None
        self.emit('slm','未初始化')

    def select_phase(self,file,c):
        # Called by the UI. Only the latest unstarted manual request matters.
        self.selection+=1
        self.slm_io.submit(self._manual_phase,self.selection,file,c)
        return self.selection

    def _manual_phase(self,ticket,file,c):
        if ticket!=self.selection:
            return
        try:
            meta,thumb=self.show(file,c)
        except Exception as exc:
            self.emit('manual_error',ticket,file,str(exc))
        else:
            self.phase_version+=1
            self.emit('manual_done',ticket,file,meta['status'],thumb)

    def show(self,file,c):
        key=(c['dll'],c['lut'],c['allow'],c['demo'],c['init'])
        if key!=self.slmkey:
            if self.slmkey is not None:
                self.close_slm()
            if c['demo']:
                self.emit('slm','模拟')
            else:
                dll=Path(c['dll']).resolve()
                self.slm=hw.MeadowlarkSLM(dll,Path(c['lut']).resolve(),
                    hw.api_from_header(dll.with_suffix('.h')),c['allow'],c['init'])
                self.emit('slm',str(self.slm.diagnostic_values()))
            self.slmkey=key
        phase,info=hw.load_phase(file,self.slm.size if self.slm else (1920,1200),c['policy'],c['pad'])
        thumb=Image.fromarray(phase)
        thumb.thumbnail((72,52),Image.Resampling.NEAREST)
        try:
            status=self.slm.show(phase) if self.slm else '模拟'
        except Exception:
            # Retry with a new SDK session on the next selection. A failed
            # image read above, by contrast, leaves the session intact.
            self.close_slm()
            raise
        return dict(slm=file.name,status=status,**info),thumb

    def live_step(self):
        version=self.phase_version
        if self.live_version!=version:
            # Discard unfinished averaging windows and invalidate older
            # algorithm results. Never mix samples across a manual switch.
            self.group=[]
            self.live=dict(self.live)
            self.live_version=version
        self.finish_preview()
        c=self.live
        if c['demo']:
            time.sleep(.066)
            self.count[0]+=1
            a=sample(self.count[0],c['exposure'],c['pixel'])
        else:
            from pypylon import pylon
            result=self.cam.RetrieveResult(250,pylon.TimeoutHandling_Return)
            if result is None:
                return
            with result as r:
                if not r.GrabSucceeded():
                    raise RuntimeError(r.ErrorDescription)
                self.count[0]+=1
                if time.monotonic()<self.next or c['source']!=SOURCES[0] and self.preview:
                    return
                a=hw.validate_raw_frame(r.Array.copy(),c['pixel'])
            self.next=time.monotonic()+.030
        if version==self.phase_version:
            self.preview_frame(a,c)

    def capture(self,files,c):
        c=dict(c,batch=True)
        processed=c['save']!=SAVES[0]
        rawsave=c['save']!=SAVES[1]
        n=c['n'] if processed else 1
        if len(files)%n:
            raise ValueError(f'保存多帧结果时，相位图总数必须是 {n} 的倍数')
        self.finish_preview(True)
        if processed:
            self.algo.submit(self.process,[],c).result()
        folder=Path(c['output'])/datetime.now().strftime(('demo_' if c['demo'] else 'run_')+'%Y%m%d_%H%M%S_%f')
        folder.mkdir(parents=True)
        self.emit('log',str(folder))
        self.open(c,True)
        if self.cam:
            c.update(serial=self.cam.GetDeviceInfo().GetSerialNumber(),actual_us=self.cam.ExposureTime.Value)
        if c['save']!=SAVES[0] or c['source']!=SOURCES[0]:
            c['algorithm_path']=str(Path(c['file']).resolve())
        (folder/'settings.json').write_text(json.dumps(c,ensure_ascii=False,indent=2),encoding='utf8')
        started=time.perf_counter()
        saved=0
        pending=deque()
        with (folder/'mapping.csv').open('w',encoding='utf-8-sig',newline='') as f, ThreadPoolExecutor(1) as pool:
            writer=csv.DictWriter(f,fieldnames='index time slm status source_size slm_size image_policy shape dtype raw wait_ms grab_ms group result error'.split())
            writer.writeheader()
            def flush():
                nonlocal saved
                row,future=pending.popleft()
                if future:
                    try:
                        future.result()
                    except Exception as ex:
                        row['error']=str(ex)
                        writer.writerow(row)
                        f.flush()
                        raise
                writer.writerow(row)
                f.flush()
                if not row['error']:
                    saved+=1
            try:
                for start in range(0,len(files),n):
                    if self.stop.is_set():
                        break
                    frames=[]
                    rows=[]
                    error=''
                    try:
                        for pos in range(start,start+n):
                            if self.stop.is_set() and pos>start:
                                raise RuntimeError('用户停止，末组不完整，未生成结果')
                            file=files[pos]
                            meta={}
                            if file:
                                meta,thumb=self.slm_io.submit(self.show,file,c).result()
                                self.emit('phase',file,meta['status'],thumb)
                                time.sleep(c['settle']/1000)
                            if self.cam:
                                a,ready,grab=hw.capture_raw(self.cam)
                                hw.validate_raw_frame(a,c['pixel'])
                            else:
                                a,ready,grab=sample(pos,c['exposure'],c['pixel']),0,0
                            self.count[0]+=1
                            frames.append(a)
                            fmt=c['format']
                            if rawsave and fmt.startswith('彩色'):
                                ext=fmt.split()[-1].lower()
                                raw=f"{pos+1:06d}_color.{ext}"
                                job=pool.submit(hw.save_frame,a,folder/raw,ext,c['pixel'])
                            else:
                                raw=f"{pos+1:06d}_raw.{fmt}" if rawsave else ''
                                job=pool.submit(save,folder/raw,a) if raw else None
                            rows.append((dict(index=pos+1,time=datetime.now().isoformat(timespec='milliseconds'),
                                raw=raw,shape=str(a.shape),dtype=a.dtype.name,wait_ms=round(ready,2),
                                grab_ms=round(grab,2),group=start//n+1,**meta),job))
                            self.emit('progress',pos+1,len(files))
                            if not processed:
                                self.preview_frame(a,c)
                            elif c['source']==SOURCES[0]:
                                self.offer(a,None,c)
                        if processed:
                            out=self.algo.submit(self.process,frames,c).result()
                            result=f"{start+1:06d}-{start+n:06d}_result.{c['result_fmt']}"
                            save(folder/result,out)
                            for row,_ in rows:
                                row['result']=result
                            if c['source']!=SOURCES[0]:
                                self.offer(a,out,c)
                    except Exception as ex:
                        error=str(ex)
                        raise
                    finally:
                        for row,job in rows:
                            row['error']=error
                            pending.append((row,job))
                    while len(pending)>=c['depth']:
                        flush()
            finally:
                while pending:
                    flush()
        self.finish_preview(True)
        fps=saved/max(.001,time.perf_counter()-started)
        (folder/'speed_summary.csv').write_text(f'frames,effective_fps\n{saved},{fps:.3f}\n')
        self.emit('log',f'保存完成 {saved}/{len(files)} 帧，{fps:.2f} fps')

    def loop(self):
        self.next=0
        while True:
            try:
                if self.live and self.commands.empty():
                    cmd='grab'
                    self.live_step()
                    continue
                cmd,arg,c=self.commands.get()
                if cmd=='quit':
                    try:
                        self.release()
                    finally:
                        try:
                            self.selection+=1
                            self.slm_io.submit(self.close_slm).result()
                        finally:
                            self.slm_io.shutdown()
                            self.algo.submit(self.close_worker).result()
                            self.algo.shutdown()
                    return
                if cmd=='release':
                    self.slm_io.submit(self.close_slm).result()
                elif cmd=='reload':
                    self.finish_preview(True)
                    self.algo.submit(self.process,[],c,True).result()
                    self.group=[]
                elif cmd=='test':
                    self.finish_preview(True)
                    a=arg if arg is not None else sample(1,c['exposure'],c['pixel'])
                    b=self.algo.submit(self.process,[a]*c['n'],c,True).result()
                    self.offer(a,b,c)
                    self.emit('log',f'测试完成，输出 {b.shape} {b.dtype}，多帧测试重复同一输入')
                elif cmd=='live':
                    if self.live and self.live['pixel']==c['pixel'] and self.live['demo']==c['demo']:
                        if self.cam and self.live['exposure']!=c['exposure']:
                            self.cam.ExposureTime.Value=c['exposure']
                            self.emit('log',f'曝光回读 {self.cam.ExposureTime.Value:g} μs')
                    else:
                        self.release()
                        self.open(c,False)
                    self.live=c
                    self.group=[]
                else:
                    resume=self.live is not None
                    self.release()
                    self.finish_preview(True)
                    if cmd=='capture':
                        self.capture(arg,c)
                        self.release()
                        if resume and self.commands.empty():
                            self.open(c,False)
                            self.live=c
                if cmd in ('test','reload') and self.live:
                    self.live=dict(self.live,skip_preview=False,**{k:c[k] for k in ('file','fn','lang','source','n')})
                    self.group=[]
                self.emit('state','live' if self.live else 'idle')
            except Exception as e:
                if cmd=='quit':
                    self.emit('log',str(e))
                    return
                if cmd in ('test','reload') and self.live:
                    self.live=dict(self.live,source=SOURCES[0])
                    self.group=[]
                    self.emit('fallback',str(e))
                    self.emit('state','live')
                else:
                    self.release()
                    self.emit('error',str(e))
                    self.emit('state','idle')
