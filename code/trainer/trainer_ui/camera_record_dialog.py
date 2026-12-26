"""摄像头录像窗口：自动识别并优先外接 USB 摄像头，实时预览、开始/停止录制、
单段超过 2GB 自动切片；常规使用无需调参，高级设置可展开选择接口/格式/分辨率/曝光等。"""
from __future__ import annotations

import queue
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

from PIL import Image, ImageTk

from ltcore.media import (
    BACKEND_LABELS,
    CAMERA_MAX_SEGMENT_BYTES,
    CAPTURE_PROPS,
    FOURCC_CHOICES,
    CameraRecorder,
    list_camera_devices,
    preferred_camera_order,
)

from . import theme
from .runtime import preferred_start_dir
from .theme import FONT_B, FONT_S, FONT_TITLE
from .widgets import DarkCombo


def _fmt_size(n):
    n = float(n or 0)
    if n >= 1024 ** 3:
        return f"{n / 1024 ** 3:.2f} GB"
    if n >= 1024 ** 2:
        return f"{n / 1024 ** 2:.1f} MB"
    if n >= 1024:
        return f"{n / 1024:.0f} KB"
    return f"{int(n)} B"


def _fmt_elapsed(sec):
    sec = max(0, int(sec or 0))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


class CameraRecordDialog(tk.Toplevel):
    """摄像头录像对话框：后台线程取帧/写文件，主线程只刷新预览与状态。"""

    PREVIEW_W = 560
    PREVIEW_H = 315

    @classmethod
    def show(cls, parent, app):
        dlg = cls(parent, app)
        parent.wait_window(dlg)
        return dlg

    def __init__(self, parent, app):
        super().__init__(parent)
        self.app = app
        px = app._px
        self.title("摄像头录像")
        self.configure(bg=theme.BG)
        self.transient(parent)
        self.resizable(False, False)
        self._preview_size = (px(self.PREVIEW_W), px(self.PREVIEW_H))
        if app.project_root is not None:
            default_dir = Path(app.project_root) / "recordings"
        else:
            videos = Path.home() / "Videos"
            default_dir = (videos if videos.is_dir() else preferred_start_dir()) / "aisop_recordings"

        self._lock = threading.Lock()
        self._cmd_q = queue.Queue()
        self._events = queue.Queue()
        self._stop = threading.Event()
        self._rec = None
        self._latest = None
        self._preview_photo = None
        self._img_item = None
        self._placeholder = None
        self._error_shown = False
        self._closing = False
        self._after_id = None
        self._worker = None
        self._ui_phase = None
        self._adv_visible = False
        self._setting_widgets = []
        self._state = {
            "phase": "opening", "error": "", "width": 0, "height": 0, "fps": 0.0,
            "backend": "", "recording": False, "path": "", "current_size": 0,
            "current_frames": 0, "segments": 0, "elapsed": 0.0, "total_frames": 0,
        }
        self._dir_var = tk.StringVar(value=str(default_dir))

        self._devices = self._detect_devices()
        default_idx = (preferred_camera_order(self._devices) or [0])[0]
        self._idx_var = tk.StringVar(value=self._label_for_index(default_idx))
        self._backend_var = tk.StringVar(value=BACKEND_LABELS[0][0])
        self._fmt_var = tk.StringVar(value="MJPG")
        self._w_var = tk.StringVar(value="1280")
        self._h_var = tk.StringVar(value="720")
        self._fps_var = tk.StringVar(value="30")
        self._prop_vars = {key: tk.StringVar() for key, _label, _cv in CAPTURE_PROPS}
        self._backend_map = {label: code for label, code in BACKEND_LABELS}
        self._backend_label = {code: label for label, code in BACKEND_LABELS}

        head = tk.Frame(self, bg=theme.BG)
        head.pack(fill="x", padx=px(18), pady=(px(12), px(2)))
        tk.Label(head, text="摄像头录像", bg=theme.BG, fg=theme.TEXT, font=FONT_TITLE).pack(
            anchor="w")
        tk.Label(head, text="自动选择外接 USB 摄像头；点「开始录制」即可，单段超过 2GB 自动切片",
                 bg=theme.BG, fg=theme.DIM, font=FONT_S).pack(anchor="w", pady=(px(2), 0))

        card = tk.Frame(self, bg=theme.PANEL, highlightbackground=theme.BORDER,
                        highlightthickness=1)
        card.pack(fill="x", padx=px(18), pady=(px(8), px(6)))
        self._canvas = tk.Canvas(card, width=self._preview_size[0], height=self._preview_size[1],
                                 bg=theme.DEEP, highlightthickness=0, bd=0)
        self._canvas.pack(padx=px(8), pady=px(8))
        self._placeholder = self._canvas.create_text(
            self._preview_size[0] // 2, self._preview_size[1] // 2,
            text="正在自动查找并打开摄像头…", fill=theme.DIM, font=FONT_S)

        # 主设备行：直接按名称选，不需要知道序号
        dev_card = tk.Frame(self, bg=theme.PANEL, highlightbackground=theme.BORDER,
                            highlightthickness=1)
        dev_card.pack(fill="x", padx=px(18), pady=(0, px(6)))
        drow = tk.Frame(dev_card, bg=theme.PANEL)
        drow.pack(fill="x", padx=px(10), pady=(px(7), px(3)))
        tk.Label(drow, text="摄像头", bg=theme.PANEL, fg=theme.DIM, font=FONT_S).pack(side="left")
        self._device_combo = DarkCombo(drow, textvariable=self._idx_var, width=36)
        self._device_combo.configure(values=[d["label"] for d in self._devices])
        self._device_combo.pack(side="left", fill="x", expand=True, padx=(px(8), px(8)))
        self._device_combo.bind("<<ComboboxSelected>>", lambda e: self._on_device_pick())
        self._device_combo.bind("<Return>", lambda e: self._on_device_pick())
        self._btn_adv = app._btn(drow, "高级设置 ▸", self._toggle_advanced, style="Small.TButton")
        self._btn_adv.pack(side="right")
        self._btn_refresh = app._btn(drow, "重新检测", self._refresh_devices,
                                     style="Small.TButton")
        self._btn_refresh.pack(side="right", padx=(0, px(6)))
        tk.Label(dev_card, text="默认已选外接 USB 摄像头；换设备直接下拉选，接上/拔下后点「重新检测」。",
                 bg=theme.PANEL, fg=theme.DIM, font=FONT_S, anchor="w").pack(
            fill="x", padx=px(10), pady=(0, px(6)))

        # 高级设置（默认收起）
        self._adv_frame = tk.Frame(self, bg=theme.PANEL, highlightbackground=theme.BORDER,
                                   highlightthickness=1)
        self._build_settings(self._adv_frame)

        self._info_frame = tk.Frame(self, bg=theme.BG)
        self._info_frame.pack(fill="x", padx=px(18))
        self._status = tk.Label(self._info_frame, text="正在自动查找并打开摄像头…", bg=theme.BG,
                                fg=theme.DIM, font=FONT_B, anchor="w", justify="left",
                                wraplength=px(620))
        self._status.pack(fill="x")
        self._file_label = tk.Label(self._info_frame, text="", bg=theme.BG, fg=theme.DIM,
                                    font=FONT_S, anchor="w", justify="left", wraplength=px(640))
        self._file_label.pack(fill="x", pady=(px(2), 0))

        dir_row = tk.Frame(self, bg=theme.BG)
        dir_row.pack(fill="x", padx=px(18), pady=(px(8), 0))
        tk.Label(dir_row, text="保存目录", bg=theme.BG, fg=theme.DIM, font=FONT_S).pack(
            side="left")
        self._dir_entry = tk.Entry(
            dir_row, textvariable=self._dir_var, bg=theme.FIELD, fg=theme.TEXT,
            insertbackground=theme.TEXT, bd=0, relief="flat", highlightthickness=1,
            highlightbackground=theme.BORDER, highlightcolor=theme.GREEN, font=FONT_S)
        self._dir_entry.pack(side="left", fill="x", expand=True, padx=(px(8), px(6)), ipady=px(4))
        self._browse_btn = app._btn(dir_row, "选择目录", self._choose_dir, style="Small.TButton")
        self._browse_btn.pack(side="right")

        bottom = tk.Frame(self, bg=theme.BG)
        bottom.pack(fill="x", padx=px(18), pady=px(12))
        tk.Label(bottom, text="单段达到 2GB 自动新建下一段：record_时间戳.mp4 / _02 / _03…",
                 bg=theme.BG, fg=theme.DIM, font=FONT_S, anchor="w").pack(side="left")
        self._record_btn = app._btn(bottom, "开始录制", self._toggle_record, green=True)
        self._record_btn.configure(state="disabled")
        self._record_btn.pack(side="right", padx=(px(8), 0))
        self._btn_close = app._btn(bottom, "关闭", self._on_close)
        self._btn_close.pack(side="right")

        self.bind("<Escape>", lambda e: self._on_close())
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.update_idletasks()
        self._center_window()
        self.grab_set()
        self.focus_set()
        try:
            self._initial_cfg = self._read_cfg()
        except ValueError as e:
            messagebox.showwarning("摄像头参数", str(e), parent=self)
            self._initial_cfg = {"camera_index": default_idx, "backend": "auto",
                                 "width": 0, "height": 0, "fps": 0, "fourcc": "", "props": {}}
        order = preferred_camera_order(self._devices) or [self._initial_cfg["camera_index"]]
        self._worker = threading.Thread(target=self._run,
                                        args=(self._initial_cfg, order), daemon=True)
        self._worker.start()
        self._after_id = self.after(50, self._tick)

    def _center_window(self):
        px = self.app._px
        self.update_idletasks()
        w, h = max(px(650), self.winfo_reqwidth()), self.winfo_reqheight()
        parent = self.master
        x = parent.winfo_rootx() + (parent.winfo_width() - w) // 2
        y = parent.winfo_rooty() + (parent.winfo_height() - h) // 2
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        self.geometry(f"{w}x{h}+{max(0, min(x, sw - w))}+{max(0, min(y, sh - h))}")

    def _detect_devices(self):
        try:
            devices = list_camera_devices()
        except Exception:
            devices = []
        if not devices:
            devices = [{"index": 0, "name": "摄像头 1", "kind": "外接 USB",
                        "label": "摄像头 1（外接 USB）"}]
        return devices

    def _label_for_index(self, idx):
        for d in self._devices:
            if d.get("index") == idx:
                return d.get("label") or d.get("name") or str(idx)
        return str(idx)

    def _name_for_index(self, idx):
        for d in self._devices:
            if d.get("index") == idx:
                return d.get("name") or d.get("label") or str(idx)
        return f"设备 {idx}"

    def _device_index(self):
        text = self._idx_var.get().strip()
        for d in self._devices:
            if text in (d.get("label"), d.get("name"), str(d.get("index"))):
                return d.get("index")
        for d in self._devices:
            name = str(d.get("name") or "")
            if name and name in text:
                return d.get("index")
        return None

    def _entry(self, parent, var, width=6):
        e = tk.Entry(parent, textvariable=var, width=width, bg=theme.FIELD, fg=theme.TEXT,
                     insertbackground=theme.TEXT, bd=0, relief="flat", highlightthickness=1,
                     highlightbackground=theme.BORDER, highlightcolor=theme.GREEN, font=FONT_S)
        self._setting_widgets.append(e)
        return e

    def _build_settings(self, card):
        px = self.app._px
        row1 = tk.Frame(card, bg=theme.PANEL)
        row1.pack(fill="x", padx=px(10), pady=(px(8), px(2)))
        tk.Label(row1, text="接口后端", bg=theme.PANEL, fg=theme.DIM, font=FONT_S).pack(side="left")
        self._backend_combo = DarkCombo(row1, textvariable=self._backend_var, width=24)
        self._backend_combo.configure(values=[label for label, _c in BACKEND_LABELS])
        self._backend_combo.pack(side="left", padx=(px(4), px(10)))
        self._setting_widgets.append(self._backend_combo)
        tk.Label(row1, text="像素格式", bg=theme.PANEL, fg=theme.DIM, font=FONT_S).pack(side="left")
        self._fmt_combo = DarkCombo(row1, textvariable=self._fmt_var, width=6)
        self._fmt_combo.configure(values=list(FOURCC_CHOICES))
        self._fmt_combo.pack(side="left", padx=(px(4), 0))
        self._setting_widgets.append(self._fmt_combo)

        row2 = tk.Frame(card, bg=theme.PANEL)
        row2.pack(fill="x", padx=px(10), pady=(px(4), px(2)))
        for label, var, width in (("宽", self._w_var, 5), ("高", self._h_var, 5),
                                  ("帧率", self._fps_var, 4)):
            tk.Label(row2, text=label, bg=theme.PANEL, fg=theme.DIM, font=FONT_S).pack(side="left")
            self._entry(row2, var, width).pack(side="left", padx=(px(4), px(8)), ipady=px(2))
        tk.Label(row2, text="留空=摄像头默认；USB 建议 DirectShow + MJPG + 1280×720@30",
                 bg=theme.PANEL, fg=theme.DIM, font=FONT_S).pack(side="left", padx=(px(4), 0))

        row3 = tk.Frame(card, bg=theme.PANEL)
        row3.pack(fill="x", padx=px(10), pady=(px(3), px(8)))
        for key, label, _cv in CAPTURE_PROPS:
            tk.Label(row3, text=label, bg=theme.PANEL, fg=theme.DIM, font=FONT_S).pack(side="left")
            self._entry(row3, self._prop_vars[key], 4).pack(
                side="left", padx=(px(3), px(6)), ipady=px(2))
        self._btn_apply = self.app._btn(row3, "应用设置 / 重连", self._apply_settings,
                                        style="Small.TButton")
        self._btn_apply.pack(side="right")

    @staticmethod
    def _parse_number(text, label, integer=False, allow_negative=False):
        s = str(text or "").strip()
        if not s:
            return 0
        try:
            v = float(s)
        except ValueError:
            raise ValueError(f"{label} 需要填写数字")
        if integer:
            if v != int(v):
                raise ValueError(f"{label} 需要填写整数")
            v = int(v)
        if not allow_negative and v < 0:
            raise ValueError(f"{label} 不能为负数")
        return v

    def _read_cfg(self):
        idx = self._device_index()
        if idx is None:
            raise ValueError("请从下拉列表选择摄像头设备")
        backend = self._backend_map.get(self._backend_var.get().strip(), "auto")
        fmt = self._fmt_var.get().strip()
        fourcc = "" if fmt in ("", "默认") else fmt
        width = self._parse_number(self._w_var.get(), "宽度", integer=True)
        height = self._parse_number(self._h_var.get(), "高度", integer=True)
        fps = self._parse_number(self._fps_var.get(), "帧率")
        props = {}
        for key, label, _cv in CAPTURE_PROPS:
            raw = self._prop_vars[key].get().strip()
            if raw:
                props[key] = self._parse_number(raw, label, allow_negative=True)
        return {"camera_index": idx, "backend": backend, "width": width, "height": height,
                "fps": fps, "fourcc": fourcc, "props": props}

    def _apply_cfg_fields(self, cfg):
        if not cfg:
            return
        if "backend" in cfg:
            self._backend_var.set(self._backend_label.get(cfg.get("backend"), BACKEND_LABELS[0][0]))
        if "fourcc" in cfg:
            self._fmt_var.set(cfg.get("fourcc") or "默认")
        if "width" in cfg:
            self._w_var.set(str(cfg.get("width") or ""))
        if "height" in cfg:
            self._h_var.set(str(cfg.get("height") or ""))
        if "fps" in cfg:
            self._fps_var.set(str(cfg.get("fps") or ""))
        if "camera_index" in cfg:
            self._idx_var.set(self._label_for_index(cfg["camera_index"]))

    def _snap(self):
        with self._lock:
            return dict(self._state)

    def _set_state(self, **kw):
        with self._lock:
            self._state.update(kw)

    def _publish_preview(self, rec, cfg):
        self._set_state(phase="preview", recording=False, path="", current_size=0,
                        current_frames=0, segments=0, elapsed=0.0, total_frames=0,
                        width=rec.width, height=rec.height, fps=rec.fps,
                        backend=str(cfg.get("backend") or "auto"), error="")

    @staticmethod
    def _info_of(rec, cfg):
        return {"index": cfg.get("camera_index", 0), "width": rec.width,
                "height": rec.height, "fps": rec.fps, "cfg": dict(cfg)}

    @staticmethod
    def _open_attempts(rec, cfg, allow_fallback):
        attempts = [dict(cfg)]
        if allow_fallback:
            fb = {"camera_index": cfg.get("camera_index", 0), "backend": "auto",
                  "width": 0, "height": 0, "fps": 0, "fourcc": "", "props": {}}
            if fb != cfg:
                attempts.append(fb)
        last = None
        for attempt in attempts:
            try:
                rec.open(**attempt)
                return attempt
            except Exception as e:
                last = e
                try:
                    rec.close()
                except Exception:
                    pass
        raise last or RuntimeError("无法打开摄像头")

    def _run(self, cfg, device_order):
        rec = None
        last_emit = 0.0
        try:
            last_err = None
            for idx in (device_order or [cfg.get("camera_index", 0)]):
                trial = dict(cfg, camera_index=idx)
                cand = CameraRecorder(CAMERA_MAX_SEGMENT_BYTES)
                try:
                    used = self._open_attempts(cand, trial, True)
                except Exception as e:
                    last_err = e
                    try:
                        cand.close()
                    except Exception:
                        pass
                    continue
                rec = cand
                cfg = used
                break
            if rec is None:
                msg = str(last_err) if last_err else "未发现可用摄像头"
                self._set_state(phase="error", recording=False, error=msg)
                self._events.put(("error", msg))
            else:
                with self._lock:
                    self._rec = rec
                self._publish_preview(rec, cfg)
                self._events.put(("opened", self._info_of(rec, cfg)))
            while not self._stop.is_set():
                try:
                    while True:
                        cmd = self._cmd_q.get_nowait()
                        kind = cmd[0]
                        if kind == "start" and rec is not None:
                            try:
                                path = rec.start_recording(cmd[1])
                            except Exception as e:
                                self._events.put(("error", str(e)))
                                continue
                            self._set_state(
                                phase="recording", recording=True, path=str(path),
                                current_size=0, current_frames=0, segments=0,
                                elapsed=0.0, total_frames=0, error="")
                            self._events.put(("started", str(path)))
                            last_emit = 0.0
                        elif kind == "stop" and rec is not None:
                            res = rec.stop_recording()
                            self._set_state(phase="preview", recording=False, path="",
                                            current_size=0, current_frames=0, elapsed=0.0)
                            self._events.put(("stopped", res))
                        elif kind == "reopen":
                            if rec is not None:
                                try:
                                    rec.close()
                                except Exception:
                                    pass
                                rec = None
                                with self._lock:
                                    self._rec = None
                            cfg = cmd[1]
                            strict = bool(cmd[2]) if len(cmd) > 2 else True
                            new_rec = CameraRecorder(CAMERA_MAX_SEGMENT_BYTES)
                            try:
                                used = self._open_attempts(new_rec, cfg, not strict)
                                rec = new_rec
                                cfg = used
                                with self._lock:
                                    self._rec = rec
                                self._publish_preview(rec, cfg)
                                self._events.put(("reopened", self._info_of(rec, cfg)))
                            except Exception as e:
                                try:
                                    new_rec.close()
                                except Exception:
                                    pass
                                self._set_state(phase="error", recording=False, error=str(e))
                                self._events.put(("error", str(e)))
                        elif kind == "scan":
                            if rec is not None:
                                try:
                                    rec.close()
                                except Exception:
                                    pass
                                rec = None
                                with self._lock:
                                    self._rec = None
                            self._set_state(phase="scanning", recording=False, error="")
                            try:
                                devices = list_camera_devices()
                            except Exception:
                                devices = []
                            self._events.put(("scanned", devices))
                            new_rec = CameraRecorder(CAMERA_MAX_SEGMENT_BYTES)
                            try:
                                used = self._open_attempts(new_rec, cfg, True)
                                rec = new_rec
                                cfg = used
                                with self._lock:
                                    self._rec = rec
                                self._publish_preview(rec, cfg)
                            except Exception as e:
                                try:
                                    new_rec.close()
                                except Exception:
                                    pass
                                self._set_state(phase="error", recording=False, error=str(e))
                                self._events.put(("error", str(e)))
                except queue.Empty:
                    pass
                if rec is None:
                    time.sleep(0.05)
                    continue
                frame = rec.read()
                if frame is None:
                    if self._stop.is_set():
                        break
                    try:
                        rec.close()
                    except Exception:
                        pass
                    rec = None
                    with self._lock:
                        self._rec = None
                    msg = "摄像头读取失败（设备可能已断开或被占用），请点「重新检测」或换一个摄像头"
                    self._set_state(phase="error", recording=False, error=msg)
                    self._events.put(("error", msg))
                    continue
                with self._lock:
                    self._latest = frame
                if rec.is_recording:
                    rotated = rec.write_frame(frame)
                    if rotated:
                        self._events.put(("segment", rotated))
                    now = time.time()
                    if now - last_emit >= 0.15:
                        last_emit = now
                        st = rec.status()
                        self._set_state(
                            current_size=st["current_size"],
                            current_frames=st["current_frames"],
                            segments=st["segments"], elapsed=st["elapsed"],
                            total_frames=st["total_frames"])
        finally:
            if rec is not None:
                try:
                    if rec.is_recording:
                        self._events.put(("stopped", rec.stop_recording()))
                except Exception:
                    pass
                try:
                    rec.close()
                except Exception:
                    pass
            with self._lock:
                self._rec = None
                if self._state["phase"] != "error":
                    self._state["phase"] = "closed"

    def _drain_events(self):
        while True:
            try:
                kind, payload = self._events.get_nowait()
            except queue.Empty:
                return
            if kind in ("opened", "reopened"):
                self._error_shown = False
                self._apply_cfg_fields(payload.get("cfg") or {})
                idx = payload.get("index")
                if idx is not None:
                    self._idx_var.set(self._label_for_index(idx))
                self.app.log("%s：%s，实际 %d×%d @ %.0f fps"
                             % ("摄像头已打开" if kind == "opened" else "摄像头已重连",
                                self._name_for_index(idx), payload.get("width", 0),
                                payload.get("height", 0), payload.get("fps", 0)))
            elif kind == "scanned":
                devices = payload or []
                if devices:
                    self._devices = devices
                    labels = [d["label"] for d in devices]
                    self._device_combo.configure(values=labels)
                    if self._idx_var.get().strip() not in labels:
                        pref = (preferred_camera_order(devices) or [devices[0]["index"]])[0]
                        self._idx_var.set(self._label_for_index(pref))
                    self.app.log("检测到摄像头：" + "、".join(labels))
                else:
                    self.app.log("未检测到摄像头（可检查 USB 连接或系统相机权限后重试）")
            elif kind == "started":
                self.app.log(f"开始录像：{payload}")
            elif kind == "segment":
                self.app.log(
                    "录像自动切片：已保存 %s（%s），继续录制下一段"
                    % (payload.get("path", ""), _fmt_size(payload.get("size", 0))))
            elif kind == "stopped":
                segs = payload.get("segments") or []
                if segs:
                    total = payload.get("total_bytes") or sum(s.get("size", 0) for s in segs)
                    self.app.log("录像已保存：%d 段，共 %s → %s"
                                 % (len(segs), _fmt_size(total),
                                    Path(segs[0]["path"]).parent))
                else:
                    self.app.log("录像已停止（没有写入有效画面）")
            elif kind == "error":
                if not self._error_shown:
                    self._error_shown = True
                    messagebox.showerror("摄像头录像", str(payload), parent=self)

    def _set_settings_enabled(self, enabled):
        state = "normal" if enabled else "disabled"
        for w in self._setting_widgets:
            try:
                w.configure(state=state)
            except Exception:
                pass
        try:
            self._btn_apply.configure(state=state)
        except Exception:
            pass

    def _update_ui(self):
        st = self._snap()
        phase = st["phase"]
        if phase != self._ui_phase:
            self._ui_phase = phase
            editable = phase in ("preview", "error")
            self._set_settings_enabled(editable)
            self._device_combo.configure(state="normal" if editable else "disabled")
            self._btn_refresh.configure(state="normal" if editable else "disabled")
            self._dir_entry.configure(state="normal" if editable else "disabled")
            self._browse_btn.configure(state="normal" if editable else "disabled")
        if phase in ("opening", "scanning"):
            text = "正在扫描摄像头设备…" if phase == "scanning" else "正在自动查找并打开摄像头…"
            self._status.configure(text=text, fg=theme.DIM)
            self._record_btn.configure(text="开始录制", state="disabled")
        elif phase == "preview":
            self._status.configure(
                text="摄像头就绪  %d×%d  @ %.0f fps"
                     % (st["width"], st["height"], st["fps"]), fg=theme.DIM)
            self._record_btn.configure(text="开始录制", state="normal")
        elif phase == "recording":
            seg_idx = int(st["segments"]) + 1
            self._status.configure(
                text="● 录制中  %s  ·  第 %d 段  %s"
                     % (_fmt_elapsed(st["elapsed"]), seg_idx,
                        _fmt_size(st["current_size"])), fg=theme.GREEN)
            self._record_btn.configure(text="停止录制", state="normal")
        elif phase == "error":
            self._status.configure(text="错误：" + st["error"], fg=theme.ORANGE)
            self._record_btn.configure(text="开始录制", state="disabled")
        path = st.get("path") or ""
        self._file_label.configure(
            text=("当前文件：" + path) if path else ("保存目录：" + self._dir_var.get()))

    def _render_preview(self):
        with self._lock:
            frame = self._latest
        if frame is None:
            return
        try:
            rgb = frame[:, :, ::-1]
            im = Image.fromarray(rgb)
            tw, th = self._preview_size
            scale = min(tw / max(1, im.width), th / max(1, im.height))
            nw, nh = max(1, int(im.width * scale)), max(1, int(im.height * scale))
            if (nw, nh) != im.size:
                im = im.resize((nw, nh), getattr(Image, "Resampling", Image).BILINEAR)
            photo = ImageTk.PhotoImage(im)
            self._preview_photo = photo
            if self._img_item is None:
                if self._placeholder is not None:
                    self._canvas.delete(self._placeholder)
                    self._placeholder = None
                self._img_item = self._canvas.create_image(
                    tw // 2, th // 2, image=photo, anchor="center")
            else:
                self._canvas.itemconfigure(self._img_item, image=photo)
        except Exception:
            pass

    def _tick(self):
        if self._closing or not self.winfo_exists():
            return
        self._drain_events()
        self._update_ui()
        self._render_preview()
        self._after_id = self.after(50, self._tick)

    def _toggle_advanced(self):
        self._adv_visible = not self._adv_visible
        px = self.app._px
        if self._adv_visible:
            self._adv_frame.pack(fill="x", padx=px(18), pady=(0, px(6)),
                                 before=self._info_frame)
            self._btn_adv.configure(text="高级设置 ▾")
        else:
            self._adv_frame.pack_forget()
            self._btn_adv.configure(text="高级设置 ▸")
        self.update_idletasks()
        w, h = max(px(650), self.winfo_reqwidth()), self.winfo_reqheight()
        x, y = self.winfo_x(), self.winfo_y()
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        self.geometry(f"{w}x{h}+{max(0, min(x, sw - w))}+{max(0, min(y, sh - h))}")

    def _choose_dir(self):
        cur = self._dir_var.get().strip()
        initial = cur if cur and Path(cur).parent.exists() else str(preferred_start_dir())
        picked = filedialog.askdirectory(parent=self, title="选择录像保存目录",
                                         initialdir=initial)
        if picked:
            self._dir_var.set(picked)

    def _on_device_pick(self):
        if self._snap()["phase"] not in ("preview", "error"):
            return
        try:
            cfg = self._read_cfg()
        except ValueError as e:
            messagebox.showwarning("摄像头参数", str(e), parent=self)
            return
        self._error_shown = False
        self._set_state(phase="opening", error="")
        self._cmd_q.put(("reopen", cfg, False))

    def _apply_settings(self):
        if self._snap()["phase"] == "recording":
            return
        try:
            cfg = self._read_cfg()
        except ValueError as e:
            messagebox.showwarning("摄像头参数", str(e), parent=self)
            return
        self._error_shown = False
        self._set_state(phase="opening", error="")
        self._cmd_q.put(("reopen", cfg, True))

    def _refresh_devices(self):
        if self._snap()["phase"] == "recording":
            return
        self._error_shown = False
        self._set_state(phase="scanning", error="")
        self._cmd_q.put(("scan",))

    def _toggle_record(self):
        st = self._snap()
        if st["phase"] == "preview":
            out = self._dir_var.get().strip()
            if not out:
                messagebox.showwarning("摄像头录像", "请先选择录像保存目录。", parent=self)
                return
            try:
                Path(out).expanduser().mkdir(parents=True, exist_ok=True)
            except OSError as e:
                messagebox.showerror("摄像头录像", f"无法创建保存目录：{e}", parent=self)
                return
            self._record_btn.configure(text="启动中…", state="disabled")
            self._cmd_q.put(("start", str(Path(out).expanduser())))
        elif st["phase"] == "recording":
            self._record_btn.configure(text="保存中…", state="disabled")
            self._cmd_q.put(("stop",))

    def _on_close(self):
        if self._closing:
            return
        self._closing = True
        if self._after_id is not None:
            try:
                self.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None
        st = self._snap()
        if st["phase"] == "recording":
            self._cmd_q.put(("stop",))
        self._stop.set()
        self._close_deadline = time.time() + 3.0
        self._poll_close()

    def _poll_close(self):
        self._drain_events()
        if self._worker is not None and self._worker.is_alive() \
                and time.time() < self._close_deadline:
            self.after(30, self._poll_close)
            return
        self._drain_events()
        try:
            self._worker.join(timeout=0.3)
        except Exception:
            pass
        try:
            self.destroy()
        except Exception:
            pass
