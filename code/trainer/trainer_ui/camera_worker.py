"""摄像头录像后台工作循环：打开/重连摄像头、读取画面、录像切片与实时参数应用。"""
from __future__ import annotations

import os
import queue
import time

from ltcore.media import (
    CAMERA_MAX_SEGMENT_BYTES,
    CameraRecorder,
    frame_is_blank,
    list_camera_devices,
)

from .camera_dialog_utils import merge_live_payload, open_attempts


def _make_preview(frame, size):
    """在工作线程完成缩放与 BGR→RGB，主线程只做 PhotoImage 粘贴，避免高分预览卡 UI。"""
    if frame is None or not size:
        return None
    import cv2
    tw, th = int(size[0]), int(size[1])
    h, w = frame.shape[:2]
    if w <= 0 or h <= 0 or tw <= 0 or th <= 0:
        return None
    scale = min(tw / float(w), th / float(h))
    nw = max(1, int(w * scale))
    nh = max(1, int(h * scale))
    if (nw, nh) != (w, h):
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        small = cv2.resize(frame, (nw, nh), interpolation=interp)
    else:
        small = frame
    return cv2.cvtColor(small, cv2.COLOR_BGR2RGB)


def _apply_live(d, rec, payload):
    parts = []
    if payload.get("width") or payload.get("height"):
        parts.append("分辨率")
    if payload.get("fps") is not None:
        parts.append("帧率")
    if payload.get("autofocus"):
        parts.append("自动对焦")
    elif payload.get("focus") is not None:
        parts.append("对焦")
    if parts:
        if parts == ["自动对焦"]:
            text = "正在自动对焦…"
        elif parts == ["分辨率"]:
            text = "正在切换分辨率…"
        else:
            text = "正在调整" + "/".join(parts) + "…"
        d._events.put(("busy", text))
    try:
        rec.apply_live(width=payload.get("width"), height=payload.get("height"),
                       fps=payload.get("fps"), offsets=payload.get("offsets"),
                       focus=payload.get("focus"), zoom=payload.get("zoom"),
                       autofocus=payload.get("autofocus"),
                       fourcc=payload.get("fourcc"))
        d._set_state(width=rec.width, height=rec.height, fps=rec.fps,
                     focus=rec.focus, zoom=rec.zoom, autofocus=rec.autofocus)
        d._events.put(("live_done", {"focus": rec.focus, "autofocus": rec.autofocus}))
    except Exception:
        pass
    finally:
        if parts:
            d._events.put(("idle", None))


class CameraWorker:
    def __init__(self, dialog):
        self.dialog = dialog

    def run(self, cfg, device_order):
        d = self.dialog
        rec = None
        last_emit = 0.0
        last_dims = (0, 0)
        blank_streak = 0
        try:
            last_err = None
            dsh = "dshow" if os.name == "nt" else "auto"
            order = device_order or [cfg.get("camera_index", 0)]
            for idx in order:
                trial = {"camera_index": idx, "backend": dsh, "width": 0, "height": 0,
                         "fps": 0, "fourcc": cfg.get("fourcc", ""), "props": {}}
                cand = CameraRecorder(CAMERA_MAX_SEGMENT_BYTES)
                try:
                    cand.open(**trial)
                except Exception as e:
                    last_err = e
                    try:
                        cand.close()
                    except Exception:
                        pass
                    continue
                rec = cand
                cfg = trial
                break
            if rec is None:
                pref = order[0] if order else 0
                cand = CameraRecorder(CAMERA_MAX_SEGMENT_BYTES)
                try:
                    trial = {"camera_index": pref, "backend": "auto", "width": 0,
                             "height": 0, "fps": 0, "fourcc": cfg.get("fourcc", ""),
                             "props": {}}
                    cand.open(**trial)
                    rec = cand
                    cfg = trial
                except Exception as e:
                    last_err = e
                    try:
                        cand.close()
                    except Exception:
                        pass
            if rec is None:
                msg = str(last_err) if last_err else "未发现可用摄像头"
                d._set_state(phase="error", recording=False, error=msg)
                d._events.put(("error", msg))
            else:
                with d._lock:
                    d._rec = rec
                last_dims = (rec.width, rec.height)
                d._publish_preview(rec, cfg)
                d._events.put(("opened", d._info_of(rec, cfg)))
            while not d._stop.is_set():
                pending_live = {}
                try:
                    while True:
                        cmd = d._cmd_q.get_nowait()
                        kind = cmd[0]
                        if kind == "live":
                            pending_live = merge_live_payload(pending_live, cmd[1])
                            continue
                        if pending_live and rec is not None:
                            _apply_live(d, rec, pending_live)
                            pending_live = {}
                        if kind == "start" and rec is not None:
                            try:
                                path = rec.start_recording(cmd[1])
                            except Exception as e:
                                d._events.put(("error", str(e)))
                                continue
                            d._set_state(
                                phase="recording", recording=True, path=str(path),
                                current_size=0, current_frames=0, segments=0,
                                elapsed=0.0, total_frames=0, error="")
                            d._events.put(("started", str(path)))
                            last_emit = 0.0
                        elif kind == "stop" and rec is not None:
                            res = rec.stop_recording()
                            d._set_state(phase="preview", recording=False, path="",
                                         current_size=0, current_frames=0, elapsed=0.0)
                            d._events.put(("stopped", res))
                        elif kind == "reopen":
                            if rec is not None:
                                try:
                                    rec.close()
                                except Exception:
                                    pass
                                rec = None
                                with d._lock:
                                    d._rec = None
                            cfg = cmd[1]
                            strict = bool(cmd[2]) if len(cmd) > 2 else True
                            new_rec = CameraRecorder(CAMERA_MAX_SEGMENT_BYTES)
                            try:
                                used = open_attempts(new_rec, cfg, not strict)
                                rec = new_rec
                                cfg = used
                                blank_streak = 0
                                last_dims = (rec.width, rec.height)
                                with d._lock:
                                    d._rec = rec
                                d._publish_preview(rec, cfg)
                                d._events.put(("reopened", d._info_of(rec, cfg)))
                            except Exception as e:
                                try:
                                    new_rec.close()
                                except Exception:
                                    pass
                                d._set_state(phase="error", recording=False, error=str(e))
                                d._events.put(("error", str(e)))
                        elif kind == "scan":
                            if rec is not None:
                                try:
                                    rec.close()
                                except Exception:
                                    pass
                                rec = None
                                with d._lock:
                                    d._rec = None
                            d._set_state(phase="scanning", recording=False, error="")
                            try:
                                devices = list_camera_devices()
                            except Exception:
                                devices = []
                            d._events.put(("scanned", devices))
                            cfg = {"camera_index": cfg.get("camera_index", 0),
                                   "backend": cfg.get("backend", "auto"),
                                   "width": 0, "height": 0, "fps": 0,
                                   "fourcc": cfg.get("fourcc", ""), "props": {}}
                            new_rec = CameraRecorder(CAMERA_MAX_SEGMENT_BYTES)
                            try:
                                used = open_attempts(new_rec, cfg, True)
                                rec = new_rec
                                cfg = used
                                blank_streak = 0
                                last_dims = (rec.width, rec.height)
                                with d._lock:
                                    d._rec = rec
                                d._publish_preview(rec, cfg)
                            except Exception as e:
                                try:
                                    new_rec.close()
                                except Exception:
                                    pass
                                d._set_state(phase="error", recording=False, error=str(e))
                                d._events.put(("error", str(e)))
                except queue.Empty:
                    pass
                if pending_live and rec is not None:
                    _apply_live(d, rec, pending_live)
                if rec is None:
                    time.sleep(0.05)
                    continue
                frame = rec.read()
                if frame is None:
                    if d._stop.is_set():
                        break
                    try:
                        rec.close()
                    except Exception:
                        pass
                    rec = None
                    with d._lock:
                        d._rec = None
                    msg = "摄像头读取失败（设备可能已断开或被占用），请点「重新检测」或换一个摄像头"
                    d._set_state(phase="error", recording=False, error=msg)
                    d._events.put(("error", msg))
                    continue
                if frame_is_blank(frame):
                    blank_streak += 1
                    if blank_streak <= 5:
                        continue
                else:
                    blank_streak = 0
                if (rec.width, rec.height) != last_dims:
                    last_dims = (rec.width, rec.height)
                    d._set_state(width=rec.width, height=rec.height)
                preview = _make_preview(frame, d._preview_size)
                with d._lock:
                    d._latest = frame
                    if preview is not None:
                        d._preview_img = preview
                        d._preview_seq += 1
                if rec.is_recording:
                    rotated = rec.write_frame(frame)
                    if rotated:
                        d._events.put(("segment", rotated))
                    now = time.time()
                    if now - last_emit >= 0.15:
                        last_emit = now
                        st = rec.status()
                        d._set_state(
                            current_size=st["current_size"],
                            current_frames=st["current_frames"],
                            segments=st["segments"], elapsed=st["elapsed"],
                            total_frames=st["total_frames"])
        finally:
            if rec is not None:
                try:
                    if rec.is_recording:
                        d._events.put(("stopped", rec.stop_recording()))
                except Exception:
                    pass
                try:
                    rec.close()
                except Exception:
                    pass
            with d._lock:
                d._rec = None
                if d._state["phase"] != "error":
                    d._state["phase"] = "closed"
