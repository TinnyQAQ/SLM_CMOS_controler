"""Meadowlark 1920 HDMI SLM + Basler acA4024-29uc automatic acquisition.

Windows 64-bit, pypylon + numpy + opencv-python + Pillow.
Adapted from the lab's slm_ccd_auto_gui.py. Device API only.
The installed SDK header is used to validate API declarations.
Write_image returning 0 is NOT silently accepted: use --probe-slm first.
"""

import ctypes
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(r"C:\Program Files\Meadowlark Optics\Blink 1920 HDMI")
DEFAULT_DLL = ROOT / "SDK" / "Blink_C_wrapper.dll"
DEFAULT_LUT = ROOT / "LUT Files" / "19x12_8bit_linearVoltage.lut"
CAMERA_MODEL = "acA4024-29uc"
PIXEL_FORMATS = ("BayerRG8", "BayerRG12")


def natural_key(p):
    return [int(x) if x.isdigit() else x.lower()
            for x in re.split(r"(\d+)", p.name)]


def input_files(folder):
    files = sorted([p for p in folder.iterdir()
                    if p.is_file() and p.suffix.lower() in (".png", ".bmp")],
                   key=natural_key)
    if not files:
        raise RuntimeError(f"无 PNG/BMP 文件: {folder}")
    return files


def load_phase(path, target_size, policy="center", pad_value=0):
    """Read an 8-bit phase map and fit to the *SDK-reported* SLM resolution.

    center (default): pixel-perfect centered padding/cropping; no interpolation.
    strict: require exact source size. nearest: explicitly resample via nearest neighbour.
    The DLL may read exactly width*height bytes, so never pass an undersized buffer.
    Returns a contiguous uint8 array plus mapping metadata for reproducibility.
    """
    width, height = map(int, target_size)
    if width < 1 or height < 1 or width > 16384 or height > 16384:
        raise ValueError(f"SLM 返回无效的宽高：{width}x{height}")
    with Image.open(path) as im:
        source_size = im.size
        if im.mode == "L":
            a = np.array(im, dtype=np.uint8, copy=True)
        elif im.mode in ("RGB", "RGBA"):
            rgb = np.asarray(im.convert("RGB"))
            if not (np.array_equal(rgb[:, :, 0], rgb[:, :, 1])
                    and np.array_equal(rgb[:, :, 0], rgb[:, :, 2])):
                raise ValueError(f"{path.name}: RGB 三通道不一致；请使用 8-bit 灰度相位图")
            a = rgb[:, :, 0]
        else:
            raise ValueError(f"{path.name}: 不支持模式 {im.mode}；请转换为 8-bit 灰度 L")

    if source_size == (width, height):
        result, action = a, "unchanged"
    elif policy == "strict":
        raise ValueError(f"{path.name}: 图片 {source_size} 与 SLM {width}x{height} 不一致")
    elif policy == "nearest":
        # Optional; nearest neighbour is deliberate but changes spatial geometry.
        result = np.asarray(Image.fromarray(a).resize(
            (width, height), resample=Image.Resampling.NEAREST))
        action = "nearest_resample"
    elif policy == "center":
        # Crop or pad *each axis independently* while preserving all surviving pixels.
        src_h, src_w = a.shape
        copy_w = min(src_w, width)
        copy_h = min(src_h, height)
        src_x = (src_w - copy_w) // 2
        src_y = (src_h - copy_h) // 2
        dst_x = (width - copy_w) // 2
        dst_y = (height - copy_h) // 2
        result = np.full((height, width), pad_value, dtype=np.uint8)
        result[dst_y:dst_y+copy_h, dst_x:dst_x+copy_w] = (
            a[src_y:src_y+copy_h, src_x:src_x+copy_w]
        )
        action = "center_pad_crop"
    else:
        raise ValueError(f"未知图片处理策略：{policy}")

    result = np.ascontiguousarray(result, dtype=np.uint8)
    if result.shape != (height, width) or result.nbytes != width * height:
        raise AssertionError("图像内存缓冲区尺寸不正确，禁止调用 Write_image")
    info = dict(source_size=f"{source_size[0]}x{source_size[1]}",
                slm_size=f"{width}x{height}", image_policy=action)
    return result, info


def api_from_header(header):
    """Fail closed if the unknown installed SDK ABI isn't one of our supported forms."""
    if not header.is_file():
        raise FileNotFoundError(f"找不到与 DLL 同目录的头文件：{header}")
    src = header.read_text(encoding="utf-8-sig", errors="replace")
    src = re.sub(r"/\*.*?\*/", " ", src, flags=re.S)
    src = re.sub(r"//[^\n]*", " ", src)

    def signature(name):
        matches = re.findall(r"\b" + re.escape(name) +
                             r"\s*\(([^()]*)\)\s*;", src, flags=re.S)
        if not matches:
            return None
        text = matches[0].strip()
        return [] if text in ("", "void") else [s.strip() for s in text.split(",")]

    create = signature("Create_SDK")
    write = signature("Write_image")
    # HDMI generations commonly use Load_lut(char*). Some older manuals name
    # Load_LUT_file(char*); PCIe variants can require a board number as well.
    # A declaration alone DOES NOT prove that the DLL exports the symbol.
    lut_forms = []
    for name in ("Load_lut", "Load_LUT_file"):
        params = signature(name)
        if params is None:
            continue
        if len(params) == 1 and "char" in params[0].lower() and "*" in params[0]:
            lut_forms.append({"name": name, "argc": 1})
        elif (len(params) == 2 and "int" in params[0].lower()
              and "char" in params[1].lower() and "*" in params[1]):
            lut_forms.append({"name": name, "argc": 2})
        else:
            raise RuntimeError(f"未知 LUT 函数声明：{name}({params})；请核对 .h")

    width = signature("Get_Width")
    height = signature("Get_Height")
    delete = signature("Delete_SDK")

    if create is None or len(create) not in (0, 1):
        raise RuntimeError("Create_SDK 声明无法确认，需查看 Blink_C_wrapper.h")
    if len(create) == 1 and "bool" not in create[0].lower():
        raise RuntimeError(f"未知 Create_SDK 参数：{create}，需核对头文件")
    if write is None or len(write) not in (2, 3):
        raise RuntimeError(f"未知 Write_image 声明：{write}，需核对头文件")
    if "char" not in write[-2].lower() or "int" not in write[-1].lower():
        raise RuntimeError(f"Write_image 参数类型不符合预期：{write}")
    if len(write) == 3 and "int" not in write[0].lower():
        raise RuntimeError(f"Write_image 第一参数不符合预期：{write}")
    if not lut_forms:
        raise RuntimeError("头文件未找到 Load_lut 或 Load_LUT_file 声明；请提供 .h 内容")
    if width != [] or height != [] or delete != []:
        raise RuntimeError("Get_Width / Get_Height / Delete_SDK 声明不符合预期")
    # Optional diagnostic functions are only used when confirmed in the local
    # header. Some SDK generations omit these exports entirely.
    diagnostics = [n for n in ("Get_SLMFound", "Get_COMFound", "Get_Depth")
                   if signature(n) == []]
    return {"create": len(create), "write": len(write),
            "lut_forms": lut_forms, "diagnostics": diagnostics}



class MeadowlarkSLM:
    def __init__(self, dll_path, lut_path, api, allow_unverified_writes=False,
                 init_wait_ms=750):
        if sys.platform != "win32" or ctypes.sizeof(ctypes.c_void_p) != 8:
            raise RuntimeError("厂商 DLL 需要 Windows + 匹配位数的 Python")
        if not dll_path.is_file() or not lut_path.is_file():
            raise FileNotFoundError("检查 --dll 与 --lut 指向的文件是否存在")
        self.api = api
        self.allow_unverified_writes = allow_unverified_writes
        self.init_wait_ms = init_wait_ms
        self.added_dirs = []
        self.initialized = False
        for folder in (dll_path.parent, dll_path.parent.parent, dll_path.parent.parent / "Cal Kit"):
            if folder.is_dir():
                self.added_dirs.append(os.add_dll_directory(str(folder)))
        self.lib = ctypes.CDLL(str(dll_path))

        # Resolve *actual exported symbols* first, before Create_SDK touches hardware.
        def required_export(name):
            try:
                return getattr(self.lib, name)
            except AttributeError as exc:
                raise RuntimeError(
                    f"DLL 未导出 {name}：{dll_path}。请检查 DLL 和头文件是否属于同一版本"
                ) from exc

        create = required_export("Create_SDK")
        create.argtypes = [] if api["create"] == 0 else [ctypes.c_bool]
        create.restype = None
        delete = required_export("Delete_SDK")
        delete.argtypes = []
        delete.restype = None

        # Prefer HDMI name Load_lut; only call forms verified in the local header.
        lut_choice = next((item for item in api["lut_forms"]
                           if hasattr(self.lib, item["name"])), None)
        if lut_choice is None:
            declared = ", ".join(x["name"] for x in api["lut_forms"])
            raise RuntimeError(
                f"DLL 中没有头文件声明的 LUT 函数（{declared}）。"
                "HDMI SDK 通常导出 Load_lut；不要写死 Load_LUT_file。"
                "请检查 SDK\\Blink_C_wrapper.dll/.h 是否配套。"
            )
        self.lut_function = lut_choice["name"]
        load_lut = required_export(self.lut_function)
        load_lut.argtypes = ([ctypes.c_char_p] if lut_choice["argc"] == 1
                             else [ctypes.c_uint, ctypes.c_char_p])
        load_lut.restype = ctypes.c_int
        self.lut_argc = lut_choice["argc"]

        self.write = required_export("Write_image")
        self.write.argtypes = ([ctypes.POINTER(ctypes.c_uint8), ctypes.c_int]
                               if api["write"] == 2 else
                               [ctypes.c_uint, ctypes.POINTER(ctypes.c_uint8), ctypes.c_int])
        self.write.restype = ctypes.c_int

        self.diagnostic_functions = {}
        for name in api.get("diagnostics", []):
            try:
                fn = getattr(self.lib, name)
            except AttributeError:
                print(f"[SLM 诊断] DLL 未导出头文件声明的可选函数 {name}")
            else:
                fn.argtypes = []
                fn.restype = ctypes.c_int
                self.diagnostic_functions[name] = fn
        get_width = required_export("Get_Width")
        get_height = required_export("Get_Height")
        get_width.argtypes = []
        get_height.argtypes = []
        get_width.restype = ctypes.c_int
        get_height.restype = ctypes.c_int

        try:
            create() if api["create"] == 0 else create(True)
            self.initialized = True
            lut_bytes = str(lut_path).encode("mbcs")
            status = (load_lut(lut_bytes) if self.lut_argc == 1
                      else load_lut(1, lut_bytes))
            if status != 1:
                raise RuntimeError(f"{self.lut_function} 返回 {status}，检查 LUT 是否与硬件匹配")
            w, h = get_width(), get_height()
            if not (1 <= w <= 16384 and 1 <= h <= 16384):
                raise RuntimeError(f"SDK 返回异常尺寸 {w}x{h}，已停止以免内存越界")
            self.size = (w, h)
            print(f"SLM SDK 报告尺寸：{w}x{h}；LUT 函数={self.lut_function}；LUT={lut_path.name}")
            print("注意：仅有 Get_Width/Get_Height 结果不能证明 HDMI 输出有效。")
            self.print_diagnostics()
            if self.init_wait_ms:
                print(f"[SLM 初始化] 等待 SDK 显示窗口就绪 {self.init_wait_ms:g} ms")
                time.sleep(self.init_wait_ms / 1000.0)
        except BaseException:
            self.close()
            raise

    def diagnostic_values(self):
        values = {}
        for name, fn in self.diagnostic_functions.items():
            try:
                values[name] = int(fn())
            except Exception as exc:
                values[name] = f"读取异常: {exc}"
        return values

    def print_diagnostics(self):
        values = self.diagnostic_values()
        if values:
            print(f"[SLM 诊断] {values}")
            if values.get("Get_SLMFound") == 0:
                print("[SLM 警告] Get_SLMFound=0：SDK 可能未识别到 SLM/HDMI 显示。")
            if values.get("Get_COMFound") == 0:
                print("[SLM 警告] Get_COMFound=0：SDK 可能未识别到控制器的 USB 串口。")
        else:
            print("[SLM 诊断] 此版本头文件未声明连接状态查询接口，需通过实际显示确认。")
        return values

    def show(self, array, probe=False):
        w, h = self.size
        if (array.dtype != np.uint8 or array.shape != (h, w)
                or not array.flags.c_contiguous or array.nbytes != w*h):
            raise ValueError(f"SLM 需要 {w}x{h} 连续 uint8 图像缓冲区")
        pointer = array.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        if self.api["write"] == 2:
            status = self.write(pointer, 1)
        else:
            status = self.write(1, pointer, 1)  # First / only SLM, SDK-specific 1-based index
        # The public HDMI header describes 1 as success, 0 as failure.
        # Some third-party HDMI drivers deliberately don't inspect this status,
        # so an opt-in diagnostic mode can *observe* writes even when 0 is returned.
        # This is not proof that the physical SLM changed its displayed phase.
        if status != 1:
            message = (f"Write_image 返回 {status}（预期 1）。"
                       "可能是 SDK 显示窗口/HDMI 映射/驱动未就绪，"
                       "请检查 SLM 画面是否真的变化。")
            if probe or self.allow_unverified_writes:
                print("[SLM 未确认] " + message)
                self.print_diagnostics()
            else:
                details = self.diagnostic_values()
                raise RuntimeError(
                    "SLM " + message + f" SDK状态={details}。"
                    "先运行 --probe-slm；仅在亲眼确认输出已变化后，"
                    "才允许添加 --allow-unverified-writes。"
                )
        return int(status)
        # A status of 1 still does not prove LCD phase has optically settled.

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def close(self):
        if self.initialized:
            self.lib.Delete_SDK()
            self.initialized = False
        for handle in self.added_dirs:
            handle.close()
        self.added_dirs.clear()


def configure_camera(cam, exposure_us, pixel_format, triggered):
    """Only reconfigure while camera is idle (not grabbing)."""
    if pixel_format not in PIXEL_FORMATS:
        raise ValueError(f"不支持像素格式：{pixel_format}")
    cam.AcquisitionMode.Value = "Continuous"
    cam.ExposureAuto.Value = "Off"
    cam.GainAuto.Value = "Off"
    cam.ExposureMode.Value = "Timed"
    cam.ExposureTime.Value = float(exposure_us)
    try:
        cam.PixelFormat.Value = pixel_format
    except Exception as exc:
        try:
            available = list(cam.PixelFormat.GetSymbolics())
        except Exception:
            available = "请到 pylon Viewer 查看 PixelFormat 可选值"
        raise RuntimeError(
            f"相机无法设置 {pixel_format}，可选格式={available}。"
            "BayerRG12 是未打包的 12-bit，不是 BayerRG12p。"
        ) from exc
    if cam.PixelFormat.Value != pixel_format:
        raise RuntimeError(f"PixelFormat 设置未生效：{cam.PixelFormat.Value}")
    cam.TriggerSelector.Value = "FrameStart"
    cam.TriggerMode.Value = "Off"
    if triggered:
        cam.TriggerSource.Value = "Software"
        cam.TriggerMode.Value = "On"


def open_camera(exposure_us, pixel_format="BayerRG8", triggered=True):
    from pypylon import pylon
    factory = pylon.TlFactory.GetInstance()
    matches = [d for d in factory.EnumerateDevices()
               if d.GetModelName().lower() == CAMERA_MODEL.lower()]
    if len(matches) != 1:
        raise RuntimeError(f"检测到 {len(matches)} 台 {CAMERA_MODEL}，要求恰好一台")
    cam = pylon.InstantCamera(factory.CreateDevice(matches[0]))
    cam.Open()
    try:
        configure_camera(cam, exposure_us, pixel_format, triggered)
        strategy = (pylon.GrabStrategy_OneByOne if triggered
                    else pylon.GrabStrategy_LatestImageOnly)
        cam.StartGrabbing(strategy)
    except BaseException:
        cam.Close()
        raise
    return cam


def validate_raw_frame(raw, pixel_format):
    """Reject unexpected packed formats, stride, and pixel types."""
    expected_dtype = np.dtype('uint8' if pixel_format == 'BayerRG8' else 'uint16')
    if raw.ndim != 2 or raw.dtype != expected_dtype:
        raise RuntimeError(
            f"取图格式异常：{pixel_format} 期望二维 {expected_dtype}，"
            f"得到 {raw.shape} / {raw.dtype}；检查相机 PixelFormat"
        )
    if pixel_format == 'BayerRG12' and raw.size and raw.max() > 4095:
        raise RuntimeError("BayerRG12 数据超过 4095，可能存在位对齐或解码问题")
    return np.ascontiguousarray(raw)


def make_preview(raw, pixel_format, max_width=780, max_height=560):
    """Red photosites only, display-only auto stretch; never modifies saved data."""
    validate_raw_frame(raw, pixel_format)
    red = raw[0::2, 0::2]
    step = max(1, int(np.ceil(max(red.shape[1] / max_width,
                                 red.shape[0] / max_height))))
    sample = red[::step, ::step]
    low = float(np.percentile(sample, 0.5))
    high = float(np.percentile(sample, 99.5))
    if high <= low + 0.5:
        high = low + 1
    view = np.clip((sample.astype(np.float32) - low) * (255.0/(high-low)),
                   0, 255).astype(np.uint8)
    return np.ascontiguousarray(view)


def capture_raw(cam):
    from pypylon import pylon
    t0 = time.perf_counter()
    cam.WaitForFrameTriggerReady(5000, pylon.TimeoutHandling_ThrowException)
    t1 = time.perf_counter()
    cam.ExecuteSoftwareTrigger()
    with cam.RetrieveResult(10000, pylon.TimeoutHandling_ThrowException) as r:
        if not r.GrabSucceeded():
            raise RuntimeError(f"CCD 取图失败：{r.ErrorDescription}")
        raw = r.Array.copy()  # release pylon buffer before next SLM change
    t2 = time.perf_counter()
    return raw, (t1 - t0) * 1000, (t2 - t1) * 1000


def sleep_until(target):
    dt = target - time.perf_counter()
    if dt > 0:
        time.sleep(dt)


def save_frame(raw, path, fmt, pixel_format="BayerRG8"):
    """Save exact Bayer pixels; 12-bit RAW is little-endian uint16, 0..4095.

    raw: headerless row-major Bayer8/u8 or Bayer12/u16.
    rawpng: lossless single-channel Bayer mosaic (uint8 or uint16 PNG).
    png/bmp: legacy color outputs, convert 12->8 for display/export; not RAW.
    """
    import cv2
    t0 = time.perf_counter()
    raw = validate_raw_frame(raw, pixel_format)
    temp = path.with_name(path.name + '.part')
    try:
        if fmt == 'raw':
            # On Windows, uint16 is little endian. Explicitly standardize.
            data = (raw if pixel_format == 'BayerRG8'
                    else raw.astype('<u2', copy=False))
            with temp.open('wb') as f:
                f.write(memoryview(data).cast('B'))
        else:
            if fmt == 'rawpng':
                # PNG 16-bit container retains 12-bit values without demosaicing.
                data, ext = raw, '.png'
            else:
                # Preserve legacy v4 color behavior. BMP is only 8-bit/channel.
                # 12->8 quantization affects these *color* exports, not RAW files.
                raw8 = (raw if pixel_format == 'BayerRG8' else
                        np.right_shift(raw, 4).astype(np.uint8))
                code = getattr(cv2, 'COLOR_BayerRGGB2BGR', cv2.COLOR_BayerBG2BGR)
                data = cv2.cvtColor(raw8, code)
                ext = '.' + fmt
            params = [cv2.IMWRITE_PNG_COMPRESSION, 1] if fmt in ('png','rawpng') else []
            ok, content = cv2.imencode(ext, data, params)
            if not ok:
                raise RuntimeError(f'无法编码：{path}')
            with temp.open('wb') as f:
                f.write(memoryview(content).cast('B'))
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()
    return (time.perf_counter()-t0)*1000



