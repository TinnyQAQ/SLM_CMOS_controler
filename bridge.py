"""One persistent, trusted user algorithm per worker. No Tk or camera imports."""
import os, sys, tempfile, time, subprocess, traceback, re
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent

def publish(folder,key,text):
    tmp = folder / ('tmp_'+key)
    tmp.write_text(text,encoding='utf-8')
    tmp.replace(folder/key)

def serve():
    p = Path(os.environ['CMOS_TEMP'])
    file = Path(os.environ['CMOS_FILE'])
    sys.path.insert(0,str(file.parent))
    scope = dict(__file__=str(file),__name__='custom_algorithm')
    exec(compile(file.read_bytes(),str(file),'exec'),scope)
    fn = scope[os.environ['CMOS_FN']]
    if not callable(fn):
        raise TypeError('函数不可调用')
    publish(p,'ready','ok')
    while not (p/'stop').exists():
        if not (p/'go').exists():
            time.sleep(.004)
            continue
        n,h,w,dtype=(p/'go').read_text().split()
        (p/'go').unlink()
        a=np.fromfile(p/'in.bin',dtype=dtype).reshape(int(n),int(h),int(w))
        start=time.perf_counter()
        b=np.asarray(fn(a[0] if len(a)==1 else a))
        ms=(time.perf_counter()-start)*1000
        if b.ndim!=2 or not b.size or b.dtype.kind not in 'uifb':
            raise ValueError('算法需要返回非空二维实数矩阵')
        b.astype(b.dtype.newbyteorder('<'),copy=False).tofile(p/'out.bin')
        publish(p,'done',f'{b.shape[0]} {b.shape[1]} {b.dtype.name} {ms}')

class Worker:
    def __init__(self, spec):
        file,fn=spec
        file=Path(file).resolve()
        if not file.is_file() or file.suffix.lower() not in ('.py','.m') or not fn.isidentifier():
            raise ValueError('请选择有效的算法文件和函数名')
        self.tmp=tempfile.TemporaryDirectory(prefix='slm_',ignore_cleanup_errors=True)
        self.p=p=Path(self.tmp.name)
        self.proc=None
        env=dict(os.environ, CMOS_TEMP=str(p), CMOS_FILE=str(file), CMOS_FN=fn, PYTHONUTF8='1')
        cmd=[sys.executable,'-B',str(Path(__file__).resolve())]
        if file.suffix.lower()=='.m':
            if file.stem!=fn:
                raise ValueError('MATLAB 主函数名应与文件名一致')
            cmd=['matlab','-wait','-sd',str(HERE),'-batch','cmos_bridge']
        try:
            with (p/'log').open('wb') as log:
                self.proc=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            self.wait('ready',120)
        except BaseException:
            self.close()
            raise

    def wait(self,key,timeout):
        start=time.monotonic()
        path=self.p/key
        while not path.exists():
            if (self.p/'error').exists():
                raise RuntimeError((self.p/'error').read_text(encoding='utf8',errors='replace')[-1800:])
            if self.proc.poll() is not None:
                raise RuntimeError('算法进程退出 '+(self.p/'log').read_bytes()[-1800:].decode('utf8','replace'))
            if time.monotonic()-start>timeout:
                raise TimeoutError(f'算法等待超时 {timeout}s')
            time.sleep(.004)
        data=path.read_text(encoding='utf8').strip()
        path.unlink()
        return data

    def run(self,frames):
        p=self.p
        with (p/'in.bin').open('wb') as f:
            for frame in frames:
                f.write(memoryview(np.ascontiguousarray(frame)).cast('B'))
        h,w=frames[0].shape
        publish(p,'go',f'{len(frames)} {h} {w} {frames[0].dtype.name}')
        y,x,d,ms=self.wait('done',30).split()
        dtype={'single':'float32','double':'float64'}.get(d,d)
        out=np.fromfile(p/'out.bin',dtype=dtype).reshape(int(y),int(x))
        if not np.isfinite(out).any():
            raise ValueError('输出全部是 NaN 或 Inf')
        return out,float(ms)

    def close(self):
        if self.proc is not None and self.proc.poll() is None:
            (self.p/'stop').touch()
            try:
                self.proc.wait(timeout=4)
            except subprocess.TimeoutExpired:
                if os.name=='nt':
                    subprocess.run(['taskkill','/T','/F','/PID',str(self.proc.pid)],capture_output=True)
                else:
                    self.proc.kill()
                self.proc.wait(timeout=5)
        self.tmp.cleanup()

if __name__=='__main__':
    try:
        serve()
    except BaseException:
        publish(Path(os.environ['CMOS_TEMP']),'error',traceback.format_exc())
        raise
