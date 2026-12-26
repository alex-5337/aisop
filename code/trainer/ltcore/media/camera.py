"""摄像头录像：支持设备/后端/格式/分辨率/帧率/图像参数配置，并按单段文件大小自动切片。

默认单段达到 2GB 后，下一帧自动新建下一段（_02、_03…）。
"""
from __future__ import annotations

import os
import time
from pathlib import Path

from .camera_controls import probe_camera_controls
from .video import win_short_path

CAMERA_MAX_SEGMENT_BYTES = 2 * 1024 ** 3   # 单段超过 2GB 后自动切片
CAMERA_FOURCC = "mp4v"
CAMERA_FALLBACK_FPS = 25.0
CAMERA_MAX_FPS = 240.0
CAMERA_FOCUS_MAX = 1023    # UVC 绝对对焦常用范围 0~1023
CAMERA_ZOOM_MAX = 100      # 数字变焦滑块 0~100
CAMERA_ZOOM_FACTOR_MAX = 4.0  # 变焦 100 对应中心裁剪放大 4 倍

BACKEND_LABELS = (("自动（DirectShow → Media Foundation）", "auto"),
                  ("DirectShow（USB 摄像头常用）", "dshow"),
                  ("Media Foundation（Windows 默认）", "msmf"),
                  ("系统默认", "default"))
FOURCC_CHOICES = ("默认", "MJPG", "YUY2")
CAPTURE_PROPS = (
    ("brightness", "亮度", "CAP_PROP_BRIGHTNESS"),
    ("contrast", "对比度", "CAP_PROP_CONTRAST"),
    ("saturation", "饱和度", "CAP_PROP_SATURATION"),
    ("exposure", "曝光", "CAP_PROP_EXPOSURE"),
    ("gain", "增益", "CAP_PROP_GAIN"),
)
RESOLUTION_CHOICES = ("摄像头默认", "640×360", "640×480", "800×600",
                      "1280×720", "1280×960", "1920×1080", "2560×1440", "3840×2160")


def frame_is_blank(frame, threshold=2.0):
    """判断画面是否近乎全黑（刚打开或驱动重协商时的无效帧）。"""
    if frame is None:
        return True
    try:
        return float(frame.mean()) < float(threshold)
    except Exception:
        return False


def _new_session_base(out_dir):
    base = time.strftime("record_%Y%m%d_%H%M%S")
    cand = base
    n = 2
    while (Path(out_dir) / f"{cand}.mp4").exists():
        cand = f"{base}_{n}"
        n += 1
    return cand


def _backend_values(backend):
    """按配置返回尝试顺序：自动优先 DirectShow，失败再 Media Foundation/默认。"""
    import cv2
    key = str(backend or "auto").strip().lower()
    vals = []
    if key == "dshow":
        v = getattr(cv2, "CAP_DSHOW", None)
        if v is not None:
            vals.append(v)
    elif key == "msmf":
        v = getattr(cv2, "CAP_MSMF", None)
        if v is not None:
            vals.append(v)
    elif key == "default":
        vals.append(0)
    else:
        if os.name == "nt":
            for name in ("CAP_DSHOW", "CAP_MSMF"):
                v = getattr(cv2, name, None)
                if v is not None:
                    vals.append(v)
        vals.append(0)
    return list(dict.fromkeys(vals)) or [0]


class CameraRecorder:
    """摄像头捕获与分段录像（mp4v）；不依赖 Tk，便于独立测试与复用。"""

    def __init__(self, max_segment_bytes=CAMERA_MAX_SEGMENT_BYTES):
        self.max_segment_bytes = int(max_segment_bytes)
        self.cap = None
        self._pending = None
        self.width = 0
        self.height = 0
        self.fps = CAMERA_FALLBACK_FPS
        self.focus = 0
        self.zoom = 0
        self.autofocus = False
        self.backend_used = ""
        self.control_base = {}
        self.ranges = {}
        self.writer = None
        self.out_dir = None
        self._base = ""
        self.segment_index = 0
        self.segments = []
        self.current_path = None
        self.current_size = 0
        self.current_frames = 0
        self.total_frames = 0
        self.started_at = 0.0
        self._need_rotate = False

    @property
    def is_recording(self):
        return self.writer is not None

    def open(self, camera_index=0, backend="auto", width=0, height=0, fps=0,
             fourcc="", props=None):
        """打开摄像头并读取首帧确认可用；按配置应用像素格式、分辨率、硬件帧率与图像参数。"""
        if self.cap is not None:
            return
        import cv2
        props = props or {}
        ranges = probe_camera_controls(camera_index)
        started = None
        for code in _backend_values(backend):
            cap = cv2.VideoCapture(int(camera_index), code) if code else \
                cv2.VideoCapture(int(camera_index))
            if not cap.isOpened():
                try:
                    cap.release()
                except Exception:
                    pass
                continue
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass
            ok, frame = cap.read()
            if not ok or frame is None:
                try:
                    cap.release()
                except Exception:
                    pass
                continue
            started = (cap, frame, code)
            break
        if started is None:
            raise RuntimeError(
                "无法打开摄像头（设备 %s，接口 %s）。请检查 USB 摄像头是否连接、"
                "是否被其他程序占用，或切换接口（DirectShow / Media Foundation）、"
                "调整分辨率/像素格式后重试。"
                % (camera_index, backend or "auto"))
        cap, frame, code = started
        self.cap = cap
        self._pending = frame
        self.backend_used = str(code)
        self.ranges = ranges or {}
        if width or height or fourcc or fps or props:
            self._apply_format(cv2, width=width, height=height, fourcc=fourcc, fps=fps)
            for key, value in props.items():
                if value is None or str(value).strip() == "":
                    continue
                prop = getattr(cv2, "CAP_PROP_" + str(key).upper(), None)
                if prop is None:
                    continue
                try:
                    cap.set(prop, float(value))
                except Exception:
                    pass
            latest = None
            for _ in range(4):
                ok2, f2 = cap.read()
                if ok2 and f2 is not None:
                    latest = f2
                    if not frame_is_blank(f2):
                        break
            if latest is not None:
                frame = latest
                self._pending = frame
        self.height, self.width = frame.shape[:2]
        try:
            actual_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
        except Exception:
            actual_fps = 0.0
        if not 1.0 <= actual_fps <= CAMERA_MAX_FPS:
            try:
                actual_fps = float(fps or 0)
            except Exception:
                actual_fps = 0.0
        self.fps = actual_fps if 1.0 <= actual_fps <= CAMERA_MAX_FPS else CAMERA_FALLBACK_FPS
        self.zoom = 0
        focus_range = self.ranges.get("focus")
        if self.ranges and not focus_range:
            # 探测到该摄像头不支持对焦（如固定焦距摄像头）
            self.focus = 0
            self.autofocus = False
        else:
            self.focus = self._read_control(cv2, "CAP_PROP_FOCUS",
                                            int(focus_range["max"]) if focus_range
                                            else CAMERA_FOCUS_MAX)
            if focus_range:
                self.focus = max(int(focus_range["min"]),
                                 min(int(focus_range["max"]), self.focus))
            self.autofocus = (self._read_autofocus(cv2)
                              if not self.ranges or self.ranges.get("autofocus") else False)
        self.control_base = {}
        for key, _label, cv_name in CAPTURE_PROPS:
            prop = getattr(cv2, cv_name, None)
            if prop is None:
                continue
            try:
                value = float(cap.get(prop) or 0.0)
            except Exception:
                value = 0.0
            self.control_base[key] = value

    def _read_control(self, cv2, attr, hi):
        prop = getattr(cv2, attr, None)
        if prop is None or self.cap is None:
            return 0
        try:
            value = float(self.cap.get(prop))
        except Exception:
            return 0
        if value < 0:
            return 0
        return max(0, min(int(hi), int(round(value))))

    def _read_autofocus(self, cv2):
        """DirectShow 下自动对焦开启时 get 返回 1，手动模式返回 2。"""
        prop = getattr(cv2, "CAP_PROP_AUTOFOCUS", None)
        if prop is None or self.cap is None:
            return False
        try:
            return abs(float(self.cap.get(prop)) - 1.0) < 0.5
        except Exception:
            return False

    def _focus_bounds(self):
        focus_range = self.ranges.get("focus")
        if focus_range:
            return int(focus_range["min"]), int(focus_range["max"])
        return 0, CAMERA_FOCUS_MAX

    def _apply_format(self, cv2, width=None, height=None, fourcc=None, fps=None):
        """按 DirectShow 实测可靠的顺序设置采集格式：先宽高，再像素格式，最后帧率。
        默认像素格式下提升到 800×600 以上时自动改用 MJPG，否则 USB 带宽不足会严重掉帧。"""
        w = int(width) if width and int(width) > 0 else 0
        h = int(height) if height and int(height) > 0 else 0
        if w:
            try:
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
            except Exception:
                pass
        if h:
            try:
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
            except Exception:
                pass
        if fps is not None:
            try:
                target = float(fps)
            except (TypeError, ValueError):
                target = 0.0
            if 1.0 <= target <= CAMERA_MAX_FPS:
                try:
                    self.cap.set(cv2.CAP_PROP_FPS, target)
                except Exception:
                    pass
                try:
                    actual = float(self.cap.get(cv2.CAP_PROP_FPS) or 0)
                    self.fps = actual if 1.0 <= actual <= CAMERA_MAX_FPS else target
                except Exception:
                    self.fps = target
        fmt = str(fourcc or "").strip()
        if not fmt and w and h and w * h >= 800 * 600:
            fmt = "MJPG"
        if fmt:
            # 必须放在帧率之后设置：部分 USB 摄像头在设 FPS 时会把像素格式重置回 YUY2
            try:
                self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fmt))
            except Exception:
                pass

    def _focus_read(self, cv2, lo, hi):
        prop = getattr(cv2, "CAP_PROP_FOCUS", None)
        if prop is None or self.cap is None:
            return None
        try:
            value = float(self.cap.get(prop))
        except Exception:
            return None
        if value < 0:
            return None
        return max(lo, min(hi, int(round(value))))

    def _software_autofocus(self, cv2, lo, hi):
        """扫描对焦区间，按画面清晰度（拉普拉斯方差）选择最佳焦点；对焦写入过慢时跳过。"""
        prop = getattr(cv2, "CAP_PROP_FOCUS", None)
        if prop is None:
            return None
        try:
            started = time.time()
            self.cap.set(prop, float(max(lo, min(hi, self.focus))))
            if time.time() - started > 0.4:
                return None
        except Exception:
            return None
        for _ in range(2):
            self.read()

        def measure(pos):
            try:
                self.cap.set(prop, float(pos))
            except Exception:
                return -1.0
            # 镜头马达移动与帧缓冲刷新需要约 0.2 秒，等待不足会读到上一位置的旧帧
            time.sleep(0.18)
            best = -1.0
            for _ in range(3):
                frame = self.read()
                if frame is None or frame_is_blank(frame):
                    continue
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                value = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                if value > best:
                    best = value
            return best

        span = hi - lo
        if span <= 0:
            return self.focus
        scored = []
        for i in range(5):
            pos = lo + int(round(span * i / 4.0))
            value = measure(pos)
            if value >= 0:
                scored.append((value, pos))
        if not scored:
            return None
        best_value, best_pos = max(scored, key=lambda item: item[0])
        for step in (max(1, span // 8), max(1, span // 16)):
            for delta in (-1, 1):
                pos = max(lo, min(hi, best_pos + delta * step))
                value = measure(pos)
                if value > best_value:
                    best_value, best_pos = value, pos
        try:
            self.cap.set(prop, float(best_pos))
            time.sleep(0.1)
        except Exception:
            pass
        return best_pos

    def auto_focus(self):
        """自动对焦：优先硬件自动对焦；硬件无响应时改用清晰度扫描定位最佳焦点。"""
        if self.cap is None:
            raise RuntimeError("摄像头尚未打开")
        import cv2
        lo, hi = self._focus_bounds()
        focus_range = self.ranges.get("focus")
        if self.ranges and not focus_range:
            self.autofocus = False
            return False
        prop_af = getattr(cv2, "CAP_PROP_AUTOFOCUS", None)
        prop_focus = getattr(cv2, "CAP_PROP_FOCUS", None)
        if prop_af is not None and (not self.ranges or self.ranges.get("autofocus")):
            before = self._focus_read(cv2, lo, hi)
            try:
                self.cap.set(prop_af, 1)
            except Exception:
                pass
            deadline = time.time() + 0.8
            while time.time() < deadline:
                self.read()
                time.sleep(0.08)
                now = self._focus_read(cv2, lo, hi)
                if now is not None and before is not None and abs(now - before) > 2:
                    # 已确认硬件自动对焦生效，再等片刻读取更接近稳定的焦点
                    settle = time.time() + 0.4
                    while time.time() < settle:
                        self.read()
                        time.sleep(0.08)
                        latest = self._focus_read(cv2, lo, hi)
                        if latest is not None:
                            now = latest
                    self.autofocus = True
                    self.focus = now
                    return True
            try:
                self.cap.set(prop_af, 0)
            except Exception:
                pass
        self.autofocus = True
        if prop_focus is not None:
            best = self._software_autofocus(cv2, lo, hi)
            if best is not None:
                self.focus = best
        return True

    def _apply_digital_zoom(self, frame):
        """数字变焦：按变焦值居中裁剪后放大回原尺寸（硬件变焦无效时仍可见效果）。"""
        if frame is None or self.zoom <= 0:
            return frame
        import cv2
        z = max(0, min(CAMERA_ZOOM_MAX, int(self.zoom)))
        if z <= 0:
            return frame
        factor = 1.0 + (z / CAMERA_ZOOM_MAX) * (CAMERA_ZOOM_FACTOR_MAX - 1.0)
        h, w = frame.shape[:2]
        cw = max(2, int(round(w / factor)))
        ch = max(2, int(round(h / factor)))
        x0 = (w - cw) // 2
        y0 = (h - ch) // 2
        crop = frame[y0:y0 + ch, x0:x0 + cw]
        return cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR)

    def read(self):
        if self.cap is None:
            return None
        if self._pending is not None:
            frame = self._pending
            self._pending = None
            return self._apply_digital_zoom(frame)
        ok, frame = self.cap.read()
        if ok and frame is not None:
            self.height, self.width = frame.shape[:2]
            return self._apply_digital_zoom(frame)
        return None

    def apply_live(self, width=None, height=None, fps=None, offsets=None,
                   focus=None, zoom=None, autofocus=None, fourcc=None):
        """不重连直接调整预览与录制参数：分辨率/像素格式/硬件帧率绝对值、图像参数相对
        基准偏移、硬件对焦/自动对焦与数字变焦；只应用调用方给出的项。"""
        if self.cap is None:
            raise RuntimeError("摄像头尚未打开")
        import cv2
        if width or height or fourcc or fps is not None:
            before_fps = self.fps
            self._apply_format(cv2, width=width, height=height, fourcc=fourcc, fps=fps)
            if width or height or fourcc:
                try:
                    actual = float(self.cap.get(cv2.CAP_PROP_FPS) or 0)
                    if 1.0 <= actual <= CAMERA_MAX_FPS:
                        self.fps = actual
                    elif before_fps:
                        self.fps = before_fps
                except Exception:
                    pass
        for key, offset in (offsets or {}).items():
            prop = getattr(cv2, "CAP_PROP_" + str(key).upper(), None)
            if prop is None:
                continue
            base = float(self.control_base.get(key, 0.0))
            value = base + float(offset)
            limit = self.ranges.get(key)
            if limit:
                value = max(float(limit["min"]), min(float(limit["max"]), value))
            try:
                self.cap.set(prop, value)
            except Exception:
                pass
        if autofocus is not None:
            if autofocus:
                self.auto_focus()
            else:
                prop = getattr(cv2, "CAP_PROP_AUTOFOCUS", None)
                if prop is not None:
                    try:
                        self.cap.set(prop, 0)
                    except Exception:
                        pass
                self.autofocus = False
            lo, hi = self._focus_bounds()
            now = self._focus_read(cv2, lo, hi)
            if now is not None:
                self.focus = now
        if focus is not None and not self.autofocus:
            prop = getattr(cv2, "CAP_PROP_FOCUS", None)
            if prop is not None:
                lo, hi = self._focus_bounds()
                try:
                    want = max(lo, min(hi, int(round(float(focus)))))
                except (TypeError, ValueError):
                    want = None
                if want is not None:
                    try:
                        self.cap.set(prop, float(want))
                        got = float(self.cap.get(prop))
                        self.focus = (max(lo, min(hi, int(round(got))))
                                      if got >= 0 else want)
                    except Exception:
                        self.focus = want
        if zoom is not None:
            try:
                self.zoom = max(0, min(CAMERA_ZOOM_MAX, int(round(float(zoom)))))
            except (TypeError, ValueError):
                pass

    def start_recording(self, out_dir):
        if self.cap is None:
            raise RuntimeError("摄像头尚未打开")
        if self.writer is not None:
            raise RuntimeError("正在录制中")
        out = Path(out_dir).expanduser()
        out.mkdir(parents=True, exist_ok=True)
        self.out_dir = out
        self._base = _new_session_base(out)
        self.segment_index = 0
        self.segments = []
        self.total_frames = 0
        self.started_at = time.time()
        self._open_next_segment()
        return self.current_path

    def _open_next_segment(self):
        import cv2
        self.segment_index += 1
        if self.segment_index == 1:
            name = f"{self._base}.mp4"
        else:
            name = f"{self._base}_{self.segment_index:02d}.mp4"
        path = self.out_dir / name
        short_dir = Path(win_short_path(self.out_dir))
        targets = [str(short_dir / name)]
        if str(path) not in targets:
            targets.append(str(path))
        writer = None
        for target in targets:
            w = cv2.VideoWriter(
                target, cv2.VideoWriter_fourcc(*CAMERA_FOURCC), self.fps,
                (self.width, self.height))
            if w.isOpened():
                writer = w
                break
            try:
                w.release()
            except Exception:
                pass
        if writer is None:
            raise RuntimeError("无法创建录像文件：" + str(path))
        self.writer = writer
        self.current_path = path
        self.current_size = 0
        self.current_frames = 0
        self._need_rotate = False

    def _disk_size(self):
        try:
            return int(Path(self.current_path).stat().st_size)
        except OSError:
            return int(self.current_size)

    def _finish_segment(self):
        if self.writer is None:
            return None
        try:
            self.writer.release()
        finally:
            self.writer = None
        info = {"path": str(self.current_path), "size": self._disk_size(),
                "frames": int(self.current_frames)}
        self.segments.append(info)
        return info

    def write_frame(self, frame):
        """写入一帧；单段达到切片阈值后，下一帧自动切换到新文件。
        返回本次正好被关闭的上一段信息（未触发切片返回 None）。"""
        if self.writer is None or frame is None:
            return None
        rotated = None
        if self._need_rotate:
            rotated = self._finish_segment()
            self._open_next_segment()
        if frame.shape[1] != self.width or frame.shape[0] != self.height:
            import cv2
            frame = cv2.resize(frame, (self.width, self.height))
        self.writer.write(frame)
        self.current_frames += 1
        self.total_frames += 1
        self.current_size = self._disk_size()
        if self.current_size >= self.max_segment_bytes:
            self._need_rotate = True
        return rotated

    def stop_recording(self):
        if self.writer is not None:
            self._finish_segment()
            self.current_frames = 0
            self._need_rotate = False
        return {
            "segments": list(self.segments),
            "total_bytes": sum(s["size"] for s in self.segments),
            "total_frames": int(self.total_frames),
        }

    def status(self):
        recording = self.is_recording
        return {
            "recording": recording,
            "path": str(self.current_path) if self.current_path else "",
            "current_size": int(self.current_size),
            "current_frames": int(self.current_frames),
            "segments": len(self.segments),
            "total_frames": int(self.total_frames),
            "elapsed": max(0.0, time.time() - self.started_at) if recording else 0.0,
            "width": int(self.width),
            "height": int(self.height),
            "fps": float(self.fps),
        }

    def close(self):
        if self.writer is not None:
            self._finish_segment()
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None
        self._pending = None


def _dshow_camera_names():
    try:
        from pygrabber.dshow_graph import FilterGraph
        return [str(x) for x in FilterGraph().get_input_devices()]
    except Exception:
        return []


def _device_kind(name):
    low = str(name or "").lower()
    if any(k in low for k in ("ir camera", "infrared", "ir webcam", "红外")):
        return "红外"
    if any(k in low for k in ("hd webcam", "integrated", "built-in", "internal",
                              "内置", "笔记本", "facetime")):
        return "内置"
    return "外接 USB"


def camera_label(device):
    return f"{device['name']}（{device['kind']}）"


def _probe_camera_indices(max_index=6):
    try:
        import cv2
    except Exception:
        return []
    found = []
    for i in range(max(1, int(max_index))):
        for code in _backend_values("auto"):
            cap = cv2.VideoCapture(i, code) if code else cv2.VideoCapture(i)
            try:
                if cap.isOpened():
                    found.append(i)
                    break
            finally:
                try:
                    cap.release()
                except Exception:
                    pass
    return found


def list_camera_devices(max_index=6):
    """枚举摄像头设备：Windows 取 DirectShow 设备名（顺序与 OpenCV DSHOW 一致），
    失败时退回探测可用序号。返回 [{index,name,kind,label}]。"""
    names = _dshow_camera_names()
    devices = []
    if names:
        for i, name in enumerate(names):
            kind = _device_kind(name)
            devices.append({"index": i, "name": name, "kind": kind})
    else:
        for i in _probe_camera_indices(max_index=max_index):
            devices.append({"index": i, "name": f"摄像头 {i + 1}", "kind": "外接 USB"})
    for d in devices:
        d["label"] = camera_label(d)
    return devices


def preferred_camera_order(devices):
    """默认优先外接 USB，其次内置，最后红外；保持同优先级按序号。"""
    order = {"外接 USB": 0, "内置": 1, "未知": 2, "红外": 3}
    return [d["index"] for d in sorted(devices, key=lambda d: (
        order.get(d.get("kind"), 2), d.get("index", 0)))]


def scan_cameras(max_index=6, backend="auto"):
    """探测 0..max_index-1 可用摄像头，返回设备列表（序号/实际宽高/帧率）。"""
    found = []
    for idx in range(max(1, int(max_index))):
        rec = CameraRecorder()
        try:
            rec.open(idx, backend=backend)
            found.append({"index": idx, "width": rec.width, "height": rec.height,
                          "fps": rec.fps})
        except Exception:
            pass
        finally:
            try:
                rec.close()
            except Exception:
                pass
    return found
