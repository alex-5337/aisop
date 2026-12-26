"""摄像头录像：读取摄像头帧并按单段文件大小自动切片（默认超过 2GB 自动新建下一段）。"""
from __future__ import annotations

import os
import time
from pathlib import Path

from .video import win_short_path

CAMERA_MAX_SEGMENT_BYTES = 2 * 1024 ** 3   # 单段超过 2GB 后自动切片
CAMERA_FOURCC = "mp4v"
CAMERA_FALLBACK_FPS = 25.0
CAMERA_MAX_FPS = 240.0


def _new_session_base(out_dir):
    base = time.strftime("record_%Y%m%d_%H%M%S")
    cand = base
    n = 2
    while (Path(out_dir) / f"{cand}.mp4").exists():
        cand = f"{base}_{n}"
        n += 1
    return cand


class CameraRecorder:
    """摄像头捕获与分段录像（mp4v）；不依赖 Tk，便于独立测试与复用。"""

    def __init__(self, max_segment_bytes=CAMERA_MAX_SEGMENT_BYTES):
        self.max_segment_bytes = int(max_segment_bytes)
        self.cap = None
        self._pending = None
        self.width = 0
        self.height = 0
        self.fps = CAMERA_FALLBACK_FPS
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

    def open(self, camera_index=0):
        """打开摄像头并读取首帧确认可用；优先 DirectShow，失败回退默认后端。"""
        if self.cap is not None:
            return
        import cv2
        candidates = []
        if os.name == "nt" and hasattr(cv2, "CAP_DSHOW"):
            candidates.append(cv2.CAP_DSHOW)
        candidates.append(0)
        started = None
        for backend in dict.fromkeys(candidates):
            cap = (cv2.VideoCapture(int(camera_index), backend)
                   if backend else cv2.VideoCapture(int(camera_index)))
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
            started = (cap, frame)
            break
        if started is None:
            raise RuntimeError(
                "无法打开摄像头（设备 %s），请检查摄像头是否连接、被占用或系统相机权限"
                % (camera_index,))
        cap, frame = started
        self.cap = cap
        self._pending = frame
        self.height, self.width = frame.shape[:2]
        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
        except Exception:
            fps = 0.0
        self.fps = fps if 1.0 <= fps <= CAMERA_MAX_FPS else CAMERA_FALLBACK_FPS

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
