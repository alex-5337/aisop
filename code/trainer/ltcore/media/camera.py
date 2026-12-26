"""摄像头录像：支持设备/后端/格式/分辨率/帧率/图像参数配置，并按单段文件大小自动切片。

默认单段达到 2GB 后，下一帧自动新建下一段（_02、_03…）。
"""
from __future__ import annotations

import os
import time
from pathlib import Path

from .video import win_short_path

CAMERA_MAX_SEGMENT_BYTES = 2 * 1024 ** 3   # 单段超过 2GB 后自动切片
CAMERA_FOURCC = "mp4v"
CAMERA_FALLBACK_FPS = 25.0
CAMERA_MAX_FPS = 240.0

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
        self.backend_used = ""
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
        """打开摄像头并读取首帧确认可用；按配置应用像素格式、分辨率、帧率与图像参数。"""
        if self.cap is not None:
            return
        import cv2
        props = props or {}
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
                if fourcc:
                    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
                if width and int(width) > 0:
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
                if height and int(height) > 0:
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
                if fps and float(fps) > 0:
                    cap.set(cv2.CAP_PROP_FPS, float(fps))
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

    def read(self):
        if self.cap is None:
            return None
        if self._pending is not None:
            frame = self._pending
            self._pending = None
            return frame
        ok, frame = self.cap.read()
        return frame if ok else None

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
