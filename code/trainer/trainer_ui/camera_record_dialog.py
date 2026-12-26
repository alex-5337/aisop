"""摄像头录像窗口：自动识别并优先外接 USB 摄像头，实时预览、开始/停止录制、
单段超过 2GB 自动切片；对焦、变焦与画面参数滑块实时生效。"""
from __future__ import annotations

import os
import queue
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

from PIL import Image, ImageTk

from ltcore.media import (
    BACKEND_LABELS,
    CAMERA_FOCUS_MAX,
    CAMERA_ZOOM_MAX,
    CAPTURE_PROPS,
    FOURCC_CHOICES,
    RESOLUTION_CHOICES,
    list_camera_devices,
    preferred_camera_order,
)

from . import theme
from .camera_dialog_utils import (
    fmt_elapsed as _fmt_elapsed,
    fmt_size as _fmt_size,
    parse_number as _parse_number,
    parse_resolution as _parse_resolution,
    resolution_label as _resolution_label,
)
from .camera_worker import CameraWorker
from .runtime import preferred_start_dir
from .theme import FONT_B, FONT_S, FONT_TITLE
from .widgets import DarkCheck, DarkCombo, DarkSlider


class CameraRecordDialog(tk.Toplevel):
    """摄像头录像对话框：后台线程取帧/写文件，主线程只刷新预览与状态。"""

    PREVIEW_W = 560
    PREVIEW_H = 315
    TICK_MS = 33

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
        self._preview_img = None
        self._preview_seq = 0
        self._last_render_seq = -1
        self._status_cache = None
        self._file_cache = None
        self._record_btn_key = None
        self._preview_photo = None
        self._img_item = None
        self._placeholder = None
        self._error_shown = False
        self._closing = False
        self._after_id = None
        self._worker = None
        self._ui_phase = None
        self._live_after = None
        self._suppress_live = False
        self._pending_live = {}
        self._busy_msg = ""
        self._opening_msg = ""
        self._resize_until = 0.0
        self._last_preview_dims = (0, 0)
        self._setting_widgets = []
        self._state = {
            "phase": "opening", "error": "", "width": 0, "height": 0, "fps": 0.0,
            "focus": 0, "zoom": 0, "autofocus": False, "backend": "",
            "recording": False, "path": "", "current_size": 0, "current_frames": 0,
            "segments": 0, "elapsed": 0.0, "total_frames": 0,
        }
        self._dir_var = tk.StringVar(value=str(default_dir))

        self._devices = self._detect_devices()
        default_idx = (preferred_camera_order(self._devices) or [0])[0]
        self._idx_var = tk.StringVar(value=self._label_for_index(default_idx))
        self._backend_var = tk.StringVar(value=BACKEND_LABELS[0][0])
        self._fmt_var = tk.StringVar(value="MJPG")
        self._res_var = tk.StringVar(value="摄像头默认")
        self._fps_var = tk.IntVar(value=25)
        self._focus_var = tk.IntVar(value=0)
        self._zoom_var = tk.IntVar(value=0)
        self._autofocus_var = tk.BooleanVar(value=False)
        self._sliders = {}
        self._supported = {"focus": True, "autofocus": True, "brightness": True,
                           "contrast": True, "saturation": True, "exposure": True,
                           "gain": True}
        self._prop_vars = {key: tk.IntVar(value=0) for key, _label, _cv in CAPTURE_PROPS}
        self._backend_map = {label: code for label, code in BACKEND_LABELS}
        self._backend_label = {code: label for label, code in BACKEND_LABELS}

        head = tk.Frame(self, bg=theme.BG)
        head.pack(fill="x", padx=px(20), pady=(px(10), px(2)))
        tk.Label(head, text="摄像头录像", bg=theme.BG, fg=theme.TEXT, font=FONT_TITLE).pack(
            anchor="w")
        tk.Label(head, text="自动优先外接 USB 摄像头 · 点「开始录制」即可，单段超过 2GB 自动切片",
                 bg=theme.BG, fg=theme.DIM, font=FONT_S).pack(anchor="w", pady=(px(2), 0))

        card = tk.Frame(self, bg=theme.PANEL, highlightbackground=theme.BORDER,
                        highlightthickness=1)
        card.pack(fill="x", padx=px(20), pady=(px(6), px(6)))
        self._canvas = tk.Canvas(card, width=self._preview_size[0], height=self._preview_size[1],
                                 bg=theme.DEEP, highlightthickness=0, bd=0)
        self._canvas.pack(padx=px(6), pady=px(6))
        self._placeholder = self._canvas.create_text(
            self._preview_size[0] // 2, self._preview_size[1] // 2,
            text="正在自动查找并打开 USB 摄像头…", fill=theme.DIM, font=FONT_S)

        # 主设备行：直接按名称选，不需要知道序号
        dev_card = tk.Frame(self, bg=theme.PANEL, highlightbackground=theme.BORDER,
                            highlightthickness=1)
        dev_card.pack(fill="x", padx=px(20), pady=(0, px(6)))
        drow = tk.Frame(dev_card, bg=theme.PANEL)
        drow.pack(fill="x", padx=px(14), pady=(px(7), px(2)))
        tk.Label(drow, text="摄像头", bg=theme.PANEL, fg=theme.DIM, font=FONT_S).pack(side="left")
        self._device_combo = DarkCombo(drow, textvariable=self._idx_var, width=42)
        self._device_combo.configure(values=[d["label"] for d in self._devices])
        self._device_combo.pack(side="left", fill="x", expand=True, padx=(px(10), px(8)))
        self._device_combo.bind("<<ComboboxSelected>>", lambda e: self._on_device_pick())
        self._device_combo.bind("<Return>", lambda e: self._on_device_pick())
        self._btn_refresh = app._btn(drow, "重新检测", self._refresh_devices,
                                     style="Small.TButton")
        self._btn_refresh.pack(side="right")
        tk.Label(dev_card, text="默认优先外接 USB 摄像头；插拔设备后点「重新检测」",
                 bg=theme.PANEL, fg=theme.DIM, font=FONT_S, anchor="w").pack(
            fill="x", padx=px(14), pady=(0, px(5)))

        set_card = tk.Frame(self, bg=theme.PANEL, highlightbackground=theme.BORDER,
                            highlightthickness=1)
        set_card.pack(fill="x", padx=px(20), pady=(0, px(6)))
        title_row = tk.Frame(set_card, bg=theme.PANEL)
        title_row.pack(fill="x", padx=px(14), pady=(px(7), px(1)))
        tk.Label(title_row, text="摄像头设置", bg=theme.PANEL, fg=theme.TEXT,
                 font=FONT_B).pack(side="left")
        tk.Label(title_row, text="常规使用无需调参，拖动滑块实时生效", bg=theme.PANEL,
                 fg=theme.DIM, font=FONT_S).pack(side="left", padx=(px(10), 0))
        self._autofocus_check = DarkCheck(title_row, text="自动对焦",
                                          variable=self._autofocus_var,
                                          command=self._on_autofocus_toggle)
        self._autofocus_check.pack(side="right")
        self._setting_widgets.append(self._autofocus_check)

        sg = tk.Frame(set_card, bg=theme.PANEL)
        sg.pack(fill="x", padx=px(14), pady=(px(2), px(2)))
        tk.Label(sg, text="接口后端", bg=theme.PANEL, fg=theme.DIM, font=FONT_S).grid(
            row=0, column=0, sticky="w", pady=px(2))
        self._backend_combo = DarkCombo(sg, textvariable=self._backend_var, width=34)
        self._backend_combo.configure(values=[label for label, _c in BACKEND_LABELS])
        self._backend_combo.grid(row=0, column=1, sticky="w", padx=(px(8), px(14)), pady=px(2))
        self._backend_combo.bind("<<ComboboxSelected>>", lambda e: self._on_setting_pick())
        self._setting_widgets.append(self._backend_combo)
        tk.Label(sg, text="像素格式", bg=theme.PANEL, fg=theme.DIM, font=FONT_S).grid(
            row=0, column=2, sticky="w", pady=px(2))
        self._fmt_combo = DarkCombo(sg, textvariable=self._fmt_var, width=6)
        self._fmt_combo.configure(values=list(FOURCC_CHOICES))
        self._fmt_combo.grid(row=0, column=3, sticky="w", padx=(px(8), px(10)), pady=px(2))
        self._fmt_combo.bind("<<ComboboxSelected>>", lambda e: self._on_setting_pick())
        self._setting_widgets.append(self._fmt_combo)
        self._btn_apply = app._btn(sg, "重连", self._apply_settings, style="Small.TButton")
        self._btn_apply.grid(row=0, column=4, sticky="e", pady=px(2))
        sg.columnconfigure(4, weight=1)
        tk.Label(sg, text="分辨率", bg=theme.PANEL, fg=theme.DIM, font=FONT_S).grid(
            row=1, column=0, sticky="w", pady=px(2))
        self._res_combo = DarkCombo(sg, textvariable=self._res_var, width=12)
        self._res_combo.configure(values=list(RESOLUTION_CHOICES))
        self._res_combo.grid(row=1, column=1, sticky="w", padx=(px(8), px(14)), pady=px(2))
        self._res_combo.bind("<<ComboboxSelected>>", lambda e: self._on_resolution_pick())
        self._setting_widgets.append(self._res_combo)
        tk.Label(sg, text="分辨率选中即实时调整，其他项自动重连", bg=theme.PANEL,
                 fg=theme.DIM, font=FONT_S).grid(row=1, column=2, columnspan=3, sticky="w",
                                                 padx=(px(2), 0), pady=px(2))

        grid = tk.Frame(set_card, bg=theme.PANEL)
        grid.pack(fill="x", padx=px(14), pady=(px(3), px(2)))
        grid.columnconfigure(1, weight=1, uniform="camsl")
        grid.columnconfigure(5, weight=1, uniform="camsl")
        grid.columnconfigure(3, minsize=px(18))
        self._add_slider(grid, 0, 0, "focus", "对焦", self._focus_var, 0, CAMERA_FOCUS_MAX,
                         release_only=True)
        self._add_slider(grid, 0, 4, "zoom", "变焦", self._zoom_var, 0, CAMERA_ZOOM_MAX)
        for i, (key, label, _cv) in enumerate(CAPTURE_PROPS):
            self._add_slider(grid, 1 + i // 2, 0 if i % 2 == 0 else 4, key, label,
                             self._prop_vars[key], -50, 50)
        fps_row = 1 + len(CAPTURE_PROPS) // 2
        fps_col = 0 if len(CAPTURE_PROPS) % 2 == 0 else 4
        self._add_slider(grid, fps_row, fps_col, "fps", "帧率", self._fps_var, 5, 60,
                         suffix="fps", release_only=True)
        tk.Label(set_card,
                 text="对焦与帧率松开后生效（硬件帧率）；变焦 0–100 为数字变焦 1×–4×；各滑块范围按当前摄像头硬件自动设置",
                 bg=theme.PANEL, fg=theme.DIM, font=FONT_S, anchor="w", justify="left",
                 wraplength=px(640)).pack(fill="x", padx=px(14), pady=(px(1), px(7)))

        self._info_frame = tk.Frame(self, bg=theme.BG)
        self._info_frame.pack(fill="x", padx=px(20))
        self._status = tk.Label(self._info_frame, text="正在自动查找并打开 USB 摄像头…",
                                bg=theme.BG, fg=theme.DIM, font=FONT_B, anchor="w",
                                justify="left", wraplength=px(660))
        self._status.pack(fill="x")
        self._file_label = tk.Label(self._info_frame, text="", bg=theme.BG, fg=theme.DIM,
                                    font=FONT_S, anchor="w", justify="left",
                                    wraplength=px(660))
        self._file_label.pack(fill="x", pady=(px(1), 0))

        dir_row = tk.Frame(self, bg=theme.BG)
        dir_row.pack(fill="x", padx=px(20), pady=(px(6), 0))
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
        bottom.pack(fill="x", padx=px(20), pady=(px(8), px(10)))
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
        self._initial_cfg = {"camera_index": default_idx,
                             "backend": "dshow" if os.name == "nt" else "auto",
                             "width": 0, "height": 0, "fps": 0, "fourcc": "MJPG",
                             "props": {}}
        order = preferred_camera_order(self._devices) or [self._initial_cfg["camera_index"]]
        self._session = CameraWorker(self)
        self._worker = threading.Thread(target=self._session.run,
                                        args=(self._initial_cfg, order), daemon=True)
        self._worker.start()
        self._after_id = self.after(self.TICK_MS, self._tick)

    def _add_slider(self, grid, row, col, key, label, var, lo, hi, suffix="",
                    release_only=False):
        px = self.app._px
        tk.Label(grid, text=label, bg=theme.PANEL, fg=theme.DIM, font=FONT_S,
                 anchor="w").grid(row=row, column=col, sticky="w", padx=(0, px(6)), pady=px(1))
        if release_only:
            slider = DarkSlider(grid, variable=var, from_=lo, to=hi, width=px(140),
                                height=px(22), bg=theme.PANEL,
                                release_command=lambda v, k=key: self._on_slider_change(k, v))
        else:
            slider = DarkSlider(grid, variable=var, from_=lo, to=hi, width=px(140),
                                height=px(22), bg=theme.PANEL,
                                command=lambda v, k=key: self._on_slider_change(k, v))
        slider.grid(row=row, column=col + 1, sticky="ew", pady=px(1))
        value = tk.Label(grid, text="", bg=theme.PANEL, fg=theme.TEXT, font=FONT_S,
                         width=5, anchor="e")
        value.grid(row=row, column=col + 2, sticky="e", padx=(px(6), 0), pady=px(1))

        def _sync(*_a, v=var, lbl=value, suf=suffix):
            try:
                lbl.configure(text=f"{int(v.get())}{suf}")
            except Exception:
                pass

        var.trace_add("write", _sync)
        _sync()
        self._sliders[key] = slider
        self._setting_widgets.append(slider)

    def _center_window(self):
        px = self.app._px
        self.update_idletasks()
        w, h = max(px(720), self.winfo_reqwidth()), self.winfo_reqheight()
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

    def _read_cfg(self):
        idx = self._device_index()
        if idx is None:
            raise ValueError("请从下拉列表选择摄像头设备")
        backend = self._backend_map.get(self._backend_var.get().strip(), "auto")
        fmt = self._fmt_var.get().strip()
        fourcc = fmt
        width, height = _parse_resolution(self._res_var.get())
        fps = _parse_number(self._fps_var.get(), "帧率")
        return {"camera_index": idx, "backend": backend, "width": width, "height": height,
                "fps": fps, "fourcc": fourcc, "props": {}}

    def _apply_cfg_fields(self, cfg):
        if not cfg:
            return
        if "backend" in cfg:
            self._backend_combo.set_value(
                self._backend_label.get(cfg.get("backend"), BACKEND_LABELS[0][0]))
        if "fourcc" in cfg:
            self._fmt_combo.set_value(cfg.get("fourcc") or "MJPG")
        if "width" in cfg or "height" in cfg:
            self._res_combo.set_value(_resolution_label(cfg.get("width"), cfg.get("height")))
        if "camera_index" in cfg:
            self._device_combo.set_value(self._label_for_index(cfg["camera_index"]))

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
                        focus=rec.focus, zoom=rec.zoom, autofocus=rec.autofocus,
                        backend=str(cfg.get("backend") or "auto"), error="")

    @staticmethod
    def _info_of(rec, cfg):
        return {"index": cfg.get("camera_index", 0), "width": rec.width,
                "height": rec.height, "fps": rec.fps, "focus": rec.focus,
                "zoom": rec.zoom, "autofocus": rec.autofocus,
                "ranges": dict(rec.ranges), "base": dict(rec.control_base),
                "cfg": dict(cfg)}

    def _drain_events(self):
        while True:
            try:
                kind, payload = self._events.get_nowait()
            except queue.Empty:
                return
            if kind in ("opened", "reopened"):
                self._error_shown = False
                self._opening_msg = ""
                self._suppress_live = True
                try:
                    self._apply_camera_ranges(payload)
                    self._apply_cfg_fields(payload.get("cfg") or {})
                    idx = payload.get("index")
                    if idx is not None:
                        self._device_combo.set_value(self._label_for_index(idx))
                    if payload.get("width") and payload.get("height"):
                        self._res_combo.set_value(_resolution_label(payload["width"],
                                                                    payload["height"]))
                        self._last_preview_dims = (payload["width"], payload["height"])
                    try:
                        self._fps_var.set(max(5, min(60, int(round(payload.get("fps") or 25)))))
                    except Exception:
                        pass
                    for var in self._prop_vars.values():
                        var.set(0)
                    focus = payload.get("focus")
                    if focus is not None:
                        focus_range = (payload.get("ranges") or {}).get("focus")
                        lo = int(focus_range["min"]) if focus_range else 0
                        hi = int(focus_range["max"]) if focus_range else CAMERA_FOCUS_MAX
                        self._focus_var.set(max(lo, min(hi, int(focus))))
                    zoom = payload.get("zoom")
                    if zoom is not None:
                        self._zoom_var.set(max(0, min(CAMERA_ZOOM_MAX, int(zoom))))
                    self._autofocus_var.set(bool(payload.get("autofocus")))
                finally:
                    self._suppress_live = False
                self._sync_control_states()
                self._pending_live = {}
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
                        self._device_combo.set_value(self._label_for_index(pref))
                    self.app.log("检测到摄像头：" + "、".join(labels))
                else:
                    self.app.log("未检测到摄像头（可检查 USB 连接或系统相机权限后重试）")
            elif kind == "live_done":
                data = payload or {}
                self._suppress_live = True
                try:
                    if data.get("focus") is not None:
                        self._focus_var.set(int(data["focus"]))
                    if data.get("autofocus") is not None:
                        self._autofocus_var.set(bool(data["autofocus"]))
                finally:
                    self._suppress_live = False
                self._sync_control_states()
            elif kind == "busy":
                self._busy_msg = str(payload or "正在应用摄像头参数…")
            elif kind == "idle":
                self._busy_msg = ""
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

    def _apply_camera_ranges(self, payload):
        """按当前摄像头探测到的硬件范围重设各滑块区间；探测失败时保持默认范围。"""
        ranges = payload.get("ranges") or {}
        if not ranges:
            return
        base = payload.get("base") or {}
        focus_range = ranges.get("focus")
        self._supported["focus"] = bool(focus_range)
        self._supported["autofocus"] = bool(ranges.get("autofocus"))
        if focus_range:
            slider = self._sliders.get("focus")
            if slider is not None:
                slider.set_range(focus_range["min"], focus_range["max"])
        for key, _label, _cv in CAPTURE_PROPS:
            limit = ranges.get(key)
            self._supported[key] = bool(limit)
            slider = self._sliders.get(key)
            if not limit or slider is None:
                continue
            offset = float(base.get(key, 0.0))
            lo = int(round(float(limit["min"]) - offset))
            hi = int(round(float(limit["max"]) - offset))
            if hi <= lo:
                self._supported[key] = False
                continue
            slider.set_range(lo, hi)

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
        self._sync_control_states(enabled)

    @staticmethod
    def _set_widget_state(widget, enabled):
        if widget is None:
            return
        try:
            widget.configure(state="normal" if enabled else "disabled")
        except Exception:
            pass

    def _sync_control_states(self, editable=None):
        if editable is None:
            editable = self._snap()["phase"] in ("preview", "error")
        editable = bool(editable)
        focus_ok = self._supported.get("focus", True)
        self._set_widget_state(
            self._sliders.get("focus"),
            editable and focus_ok and not bool(self._autofocus_var.get()))
        self._set_widget_state(
            self._autofocus_check,
            editable and self._supported.get("autofocus", True))
        for key, _label, _cv in CAPTURE_PROPS:
            self._set_widget_state(self._sliders.get(key),
                                   editable and self._supported.get(key, True))

    def _on_autofocus_toggle(self):
        self._sync_control_states()
        if self._snap()["phase"] != "preview":
            return
        on = bool(self._autofocus_var.get())
        if on:
            self._pending_live.pop("focus", None)
        self._pending_live["autofocus"] = on
        if self._live_after is None:
            self._live_after = self.after(80, self._flush_live)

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
        status_text = None
        status_fg = theme.DIM
        if phase in ("opening", "scanning"):
            if phase == "scanning":
                status_text = "正在扫描摄像头设备…"
            else:
                status_text = self._opening_msg or "正在自动查找并打开 USB 摄像头…"
            self._set_record_btn("开始录制", "disabled")
        elif phase == "preview":
            if self._busy_msg:
                status_text, status_fg = self._busy_msg, theme.YELLOW
            else:
                status_text = ("摄像头就绪  %d×%d  ·  %.0f fps"
                               % (st["width"], st["height"], st["fps"]))
                status_fg = theme.GREEN
            self._set_record_btn("开始录制", "normal")
            dims = (st["width"], st["height"])
            if dims[0] and dims[1]:
                if dims != self._last_preview_dims or time.time() > self._resize_until:
                    self._last_preview_dims = dims
                    label = _resolution_label(*dims)
                    if self._res_var.get() != label:
                        self._res_combo.set_value(label)
        elif phase == "recording":
            seg_idx = int(st["segments"]) + 1
            status_text = ("● 录制中  %s  ·  第 %d 段  %s"
                           % (_fmt_elapsed(st["elapsed"]), seg_idx,
                              _fmt_size(st["current_size"])))
            status_fg = theme.GREEN
            self._set_record_btn("停止录制", "normal")
        elif phase == "error":
            status_text, status_fg = "错误：" + st["error"], theme.ORANGE
            self._set_record_btn("开始录制", "disabled")
        if status_text is not None:
            key = (status_text, status_fg)
            if key != self._status_cache:
                self._status_cache = key
                self._status.configure(text=status_text, fg=status_fg)
        path = st.get("path") or ""
        file_text = ("当前文件：" + path) if path \
            else "单段达到 2GB 自动新建下一段：record_时间戳.mp4 / _02 / _03…"
        if file_text != self._file_cache:
            self._file_cache = file_text
            self._file_label.configure(text=file_text)

    def _set_record_btn(self, text, state):
        key = (text, state)
        if self._record_btn_key == key:
            return
        self._record_btn_key = key
        self._record_btn.configure(text=text, state=state)

    def _render_preview(self):
        with self._lock:
            seq = self._preview_seq
            img = self._preview_img
        if img is None or seq == self._last_render_seq:
            return
        self._last_render_seq = seq
        try:
            tw, th = self._preview_size
            nh, nw = img.shape[:2]
            im = Image.fromarray(img)
            photo = self._preview_photo
            if photo is None or photo.width() != nw or photo.height() != nh:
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
            else:
                photo.paste(im)
        except Exception:
            pass

    def _tick(self):
        if self._closing or not self.winfo_exists():
            return
        self._drain_events()
        self._update_ui()
        self._render_preview()
        self._after_id = self.after(self.TICK_MS, self._tick)

    def _choose_dir(self):
        cur = self._dir_var.get().strip()
        initial = cur if cur and Path(cur).parent.exists() else str(preferred_start_dir())
        picked = filedialog.askdirectory(parent=self, title="选择录像保存目录",
                                         initialdir=initial)
        if picked:
            self._dir_var.set(picked)

    def _fast_cfg(self, idx):
        """切换设备用快速裸开配置：不带宽高/帧率，按当前下拉保留像素格式。"""
        backend = self._backend_map.get(self._backend_var.get().strip(), "auto") or "auto"
        fourcc = self._fmt_var.get().strip()
        return {"camera_index": idx, "backend": backend, "width": 0, "height": 0,
                "fps": 0, "fourcc": fourcc, "props": {}}

    def _on_device_pick(self):
        if self._snap()["phase"] not in ("preview", "error"):
            return
        idx = self._device_index()
        if idx is None:
            messagebox.showwarning("摄像头参数", "请从下拉列表选择摄像头设备", parent=self)
            return
        self._error_shown = False
        self._opening_msg = "正在切换摄像头…"
        self._set_state(phase="opening", error="")
        self._cmd_q.put(("reopen", self._fast_cfg(idx), False))

    def _on_setting_pick(self):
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

    def _on_resolution_pick(self):
        if self._snap()["phase"] != "preview":
            return
        width, height = _parse_resolution(self._res_var.get())
        if not width or not height:
            try:
                cfg = self._read_cfg()
            except ValueError as e:
                messagebox.showwarning("摄像头参数", str(e), parent=self)
                return
            self._error_shown = False
            self._set_state(phase="opening", error="")
            self._cmd_q.put(("reopen", cfg, False))
            return
        self._resize_until = time.time() + 3.0
        payload = {"width": width, "height": height}
        fmt = self._fmt_var.get().strip()
        if fmt:
            payload["fourcc"] = fmt
        self._cmd_q.put(("live", payload))

    def _on_slider_change(self, key, value):
        if self._suppress_live:
            return
        if self._snap()["phase"] != "preview" or not key:
            return
        val = int(float(value))
        if key == "fps":
            self._pending_live["fps"] = val
        elif key in ("focus", "zoom"):
            self._pending_live[key] = val
        else:
            self._pending_live.setdefault("offsets", {})[key] = val
        if self._live_after is None:
            self._live_after = self.after(80, self._flush_live)

    def _flush_live(self):
        self._live_after = None
        payload = self._pending_live
        self._pending_live = {}
        if not payload or self._snap()["phase"] != "preview":
            return
        self._cmd_q.put(("live", payload))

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
        if self._live_after is not None:
            try:
                self.after_cancel(self._live_after)
            except Exception:
                pass
            self._live_after = None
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
