import csv, tempfile, unittest, os, time
import sys, threading
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path
import numpy as np
import cv2
import main as m
from engine import save, red_plane, hw
from bridge import HERE, Worker
from plot import spacing, palette, limits

class Pipeline(unittest.TestCase):
    def test_red_input_and_maps(self):
        a=np.arange(48,dtype='u2').reshape(6,8)
        np.testing.assert_array_equal(red_plane(a),a[::2,::2])
        self.assertEqual(red_plane(a).dtype,a.dtype)
        self.assertEqual(spacing('mm'),.0048)
        self.assertEqual(spacing('μm'),4.8)
        self.assertEqual(spacing('px'),1)
        for cmap in m.MAPS:self.assertEqual(palette(cmap).shape,(256,3))
        for n,b in zip(m.NORMS,[(-5,10),(0,10),(0,4095),(1,2)]):
            self.assertEqual(limits(-5,10,'归一化',n,'自动',(1,2),4095),b)

    def test_files(self):
        with tempfile.TemporaryDirectory() as temp:
            for dtype in ('u1','u2','f4','f8'):
                a=np.arange(60,dtype=dtype).reshape(6,10)
                if dtype=='u2':a*=62
                if dtype[0]=='f':a=a/3-10
                for ext in (['png','tif','npy','raw'] if dtype[0]=='u' else ['tif','npy']):
                    f=Path(temp)/('数据.'+ext)
                    save(f,a)
                    b=np.load(f) if ext=='npy' else np.fromfile(f,dtype=dtype).reshape(a.shape) if ext=='raw' else cv2.imdecode(np.fromfile(f,dtype='u1'),-1)
                    self.assertEqual(b.dtype,a.dtype)
                    np.testing.assert_array_equal(b,a)

    def check(self,name,lang):
        a=np.arange(15,dtype='u2').reshape(3,5)
        w=Worker((HERE/'algorithms'/(name+'.'+lang),name))
        try:
            if name=='mean_frames':
                np.testing.assert_allclose(w.run([a,a+1])[0],a+.5)
                np.testing.assert_array_equal(w.run([a])[0],a)
            else:
                np.testing.assert_allclose(w.run([a])[0],np.log1p(abs(np.fft.fftshift(np.fft.fft2(a)))),atol=1e-7)
        finally:w.close()

    def test_python(self):
        for fn in ('mean_frames','spectrum'):self.check(fn,'py')

    @unittest.skipUnless(os.getenv('CHECK_MATLAB'),'MATLAB optional')
    def test_matlab(self):
        for fn in ('mean_frames','spectrum'):self.check(fn,'m')

class Gui(unittest.TestCase):
    def setUp(self):
        self.r=m.tk.Tk()
        self.r.withdraw()
        self.a=m.Console(self.r)
        self.t=tempfile.TemporaryDirectory()
        self.base=Path(self.t.name)
        self.a.v['output'].set(self.t.name)

    def tearDown(self):
        self.a.close()
        self.r.mainloop()
        self.t.cleanup()

    def wait(self,check):
        start=time.monotonic()
        while not check():
            self.r.update()
            time.sleep(.01)
            if time.monotonic()-start>10:self.fail(self.a.history)

    def test_batch(self):
        a=self.a
        for i in (10,1,2,3):m.Image.new('L',(64,32),i).save(self.base/f'{i}.png')
        for k,v in dict(images=str(self.base),save=m.SAVES[2],mode='多帧',n='2',settle='0',source=m.SOURCES[2]).items():
            a.v[k].set(v)
        a.layout()
        a.capture(False)
        self.wait(lambda:not a.busy)
        folder=next(self.base.glob('demo_*'))
        with (folder/'mapping.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
        self.assertEqual([r['slm'] for r in rows],['1.png','2.png','3.png','10.png'])
        for i in [0,2]:
            group=rows[i:i+2]
            avg=np.mean([cv2.imdecode(np.fromfile(folder/r['raw'],dtype='u1'),-1)[::2,::2] for r in group],axis=0)
            for r in group:np.testing.assert_array_equal(np.load(folder/r['result']),avg)
        self.assertTrue((folder/'speed_summary.csv').is_file())

    def test_manual_live(self):
        # Replace both physical devices; a deliberately slow SLM must not
        # block the camera loop or open a second camera/SDK session.
        a=self.a
        self.assertNotIn('channel',a.controls)
        self.assertEqual(a.value('map'),'Gray')
        raw=np.arange(768,dtype='u2').reshape(24,32)
        entered,gate,fail=threading.Event(),threading.Event(),threading.Event()
        writes,owner,closed,opened=[],[],[],[]
        class Grab:
            Array=raw
            def __enter__(self):return self
            def __exit__(self,*exc):pass
            def GrabSucceeded(self):return True
        class Camera:
            ExposureTime=SimpleNamespace(Value=10000)
            def GetDeviceInfo(self):return SimpleNamespace(GetSerialNumber=lambda:'mock')
            def RetrieveResult(self,*a):
                time.sleep(.015)
                return Grab()
            def IsGrabbing(self):return True
            def StopGrabbing(self):pass
            def Close(self):closed.append('camera')
        class SLM:
            size=(8,6)
            def __init__(self,*args):
                opened.append('slm')
                owner.append(threading.get_ident())
            def diagnostic_values(self):return {}
            def show(self,phase):
                owner.append(threading.get_ident())
                writes.append(int(phase[0,0]))
                if fail.is_set():
                    raise RuntimeError('模拟 SDK 写入失败')
                if len(writes)==1:
                    entered.set()
                    gate.wait(5)
                return 1
            def close(self):
                owner.append(threading.get_ident())
                closed.append('slm')
        driver=SimpleNamespace(pylon=SimpleNamespace(TimeoutHandling_Return=0))
        for i in (1,2,3,4):
            m.Image.new('L',(8,6),i).save(self.base/f'T{i}.bmp')
        with patch.dict(sys.modules,{'pypylon':driver}),patch.object(hw,'open_camera',return_value=Camera()) as camera, \
             patch.object(hw,'MeadowlarkSLM',SLM),patch.object(hw,'api_from_header',return_value={}):
            a.v['demo'].set(False)
            a.v['images'].set(str(self.base))
            a.v['settle'].set('30000')
            a.toggle()
            self.wait(lambda:a.running and a.frames>=2)
            a.plots[0].change(2,.5,.5)
            try:
                a.scan()
                self.wait(entered.is_set)
                first=a.frames
                self.wait(lambda:a.frames>first+2)
                self.assertFalse(a.busy)
                self.assertTrue(a.start.instate(['disabled']))
                a.forward.invoke()
                a.forward.invoke()
                self.assertEqual(a.i,2)
            finally:
                gate.set()
            self.wait(lambda:a.pending_phase is None)
            self.assertEqual(writes,[1,3])
            a.back.invoke()
            self.wait(lambda:a.pending_phase is None)
            a.v['index'].set('4')
            a.jump()
            self.wait(lambda:a.pending_phase is None)
            self.assertEqual(writes,[1,3,2,4])
            self.assertEqual(a.plots[0].zoom,2)
            np.testing.assert_array_equal(a.plots[0].data,raw[::2,::2])
            self.assertEqual(camera.call_count,1)
            self.assertEqual(opened,['slm'])
            self.assertEqual(closed,[])
            self.assertTrue(a.running)
            fail.set()
            a.back.invoke()
            self.wait(lambda:a.pending_phase is None)
            self.assertTrue(any('模拟 SDK 写入失败' in msg for msg in a.history))
            before=a.frames
            self.wait(lambda:a.frames>before+1)
            fail.clear()
            a.forward.invoke()
            self.wait(lambda:a.pending_phase is None)
            self.assertEqual(a.phase_status.cget('text'),'已写入')
            self.assertEqual(camera.call_count,1)
            self.assertEqual(closed,['slm'])
            a.toggle()
            self.wait(lambda:not a.busy)
            a.demo.invoke()
            self.wait(lambda:not a.busy)
            self.assertEqual(closed,['slm','camera','slm'])
            self.assertEqual(len(set(owner)),1)

    def test_bad_phase_keeps_camera(self):
        a=self.a
        file=self.base/'good.png'
        m.Image.new('L',(4,4),22).save(file)
        (self.base/'bad.bmp').write_bytes(b'invalid')
        a.toggle()
        self.wait(lambda:a.frames>0)
        a.v['settle'].set('')
        with patch.object(m.filedialog,'askopenfilename',return_value=str(file)):
            a.browse_phase()
        self.wait(lambda:a.pending_phase is None)
        self.assertEqual(a.picker.get(),'good.png')
        self.assertEqual(a.engine.phase_version,1)
        a.picker.current(0)
        a.picker.event_generate('<<ComboboxSelected>>')
        self.wait(lambda:any('bad.bmp' in msg for msg in a.history))
        count=a.frames
        self.wait(lambda:a.frames>count+1)
        self.assertTrue(a.running)
        a.forward.invoke()
        self.wait(lambda:a.engine.phase_version==2 and a.pending_phase is None)
        self.assertTrue(a.running)

    def test_settle_only_in_batch(self):
        a=self.a
        file=self.base/'one.png'
        m.Image.new('L',(4,4),20).save(file)
        a.v['images'].set(str(self.base))
        a.v['settle'].set('160')
        a.toggle()
        self.wait(lambda:a.frames>0)
        t=time.monotonic()
        with patch.object(a.engine,'show',wraps=a.engine.show) as show:
            a.capture(False)
            self.wait(lambda:not a.busy)
            self.assertEqual(show.call_count,1)
        self.assertGreaterEqual(time.monotonic()-t,.16)
        self.assertTrue(a.running)

    def test_live_and_snap(self):
        a=self.a
        a.v['source'].set(m.SOURCES[2])
        a.layout()
        a.toggle()
        self.wait(lambda:a.frames>2)
        a.plots[0].change(2,.3,.6)
        self.wait(lambda:a.frames>4)
        self.assertEqual(a.plots[1].zoom,2)
        a.v['save'].set(m.SAVES[1])
        a.capture(True)
        self.wait(lambda:not a.busy)
        self.assertTrue(a.running)
        self.assertEqual(len(list(self.base.glob('demo_*/*result.npy'))),1)
        self.assertFalse(list(self.base.glob('demo_*/*raw.*')))

    def test_stop_pending(self):
        a=self.a
        for i in range(8):m.Image.new('L',(4,8),i).save(self.base/f'{i}.png')
        a.v['images'].set(str(self.base))
        a.v['settle'].set('100')
        a.capture(False)
        self.wait(lambda:a.engine.count[0]>=1)
        a.engine.stop.set()
        self.wait(lambda:not a.busy)
        folder=next(self.base.glob('demo_*'))
        with (folder/'mapping.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
        self.assertTrue(0<len(rows)<8)
        self.assertEqual(len(rows),len(list(folder.glob('*.tif'))))
        self.assertFalse(list(folder.glob('*.part')))

    def test_failure(self):
        a=self.a
        f=self.base/'broken.py'
        f.write_text('def broken(x): return 2')
        for k,v in dict(source=m.SOURCES[2],file=str(f),fn='broken').items():a.v[k].set(v)
        a.layout()
        a.toggle()
        self.wait(lambda:a.frames>1 and a.value('source')==m.SOURCES[0])
        self.assertTrue(a.running)
        self.assertTrue(any('二维' in msg for msg in a.history))

if __name__=='__main__':unittest.main()
