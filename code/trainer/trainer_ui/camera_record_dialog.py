"""摄像头录像窗口：实时预览、设备/参数可选可调、开始/停止录制、单段超过 2GB 自动切片。"""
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
    scan_cameras,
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

    PREVIEW_W = 640
    PREVIEW_H = 360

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
        self._setting_widgets = []
        self._state = {
            "phase": "opening", "error": "", "width": 0, "height": 0, "fps": 0.0,
            "backend": "", "recording": False, "path": "", "current_size": 0,
            "current_frames": 0, "segments": 0, "elapsed": 0.0, "total_frames": 0,
        }
        self._dir_var = tk.StringVar(value=str(default_dir))

        # 摄像头配置控件
        self._idx_var = tk.StringVar(value="0")
        self._backend_var = tk.StringVar(value=BACKEND_LABELS[0][0])
        self._fmt_var = tk.StringVar(value=FOURCC_CHOICES[0])
        self._w_var = tk.StringVar()
        self._h_var = tk.StringVar()
        self._fps_var = tk.StringVar()
        self._prop_vars = {key: tk.StringVar() for key, _label, _cv in CAPTURE_PROPS}
        self._backend_map = {label: code for label, code in BACKEND_LABELS}

        head = tk.Frame(self, bg=theme.BG)
        head.pack(fill="x", padx=px(18), pady=(px(12), px(2)))
        tk.Label(head, text="摄像头录像", bg=theme.BG, fg=theme.TEXT, font=FONT_TITLE).pack(
            anchor="w")
        tk.Label(head, text="实时预览；点击「开始录制」录像，单段超过 2GB 自动切片保存",
                 bg=theme.BG, fg=theme.DIM, font=FONT_S).pack(anchor="w", pady=(px(2), 0))

        card = tk.Frame(self, bg=theme.PANEL, highlightbackground=theme.BORDER,
                        highlightthickness=1)
        card.pack(fill="x", padx=px(18), pady=(px(8), px(8)))
        self._canvas = tk.Canvas(card, width=self._preview_size[0], height=self._preview_size[1],
                                 bg=theme.DEEP, highlightthickness=0, bd=0)
        self._canvas.pack(padx=px(8), pady=px(8))
        self._placeholder = self._canvas.create_text(
            self._preview_size[0] // 2, self._preview_size[1] // 2,
            text="正在打开摄像头…", fill=theme.DIM, font=FONT_S)

        # 参数设置卡片
        cfg_card = tk.Frame(self, bg=theme.PANEL, highlightbackground=theme.BORDER,
                            highlightthickness=1)
        cfg_card.pack(fill="x", padx=px(18), pady=(0, px(8)))
        self._build_settings(cfg_card)

        info = tk.Frame(self, bg=theme.BG)
        info.pack(fill="x", padx=px(18))
        self._status = tk.Label(info, text="正在打开摄像头…", bg=theme.BG, fg=theme.DIM,
                                font=FONT_B, anchor="w", justify="left", wraplength=px(660))
        self._status.pack(fill="x")
        self._file_label = tk.Label(info, text="", bg=theme.BG, fg=theme.DIM, font=FONT_S,
                                    anchor="w", justify="left", wraplength=px(680))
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
        w, h = max(px(720), self.winfo_reqwidth()), self.winfo_reqheight()
        x = parent.winfo_rootx() + (parent.winfo_width() - w) // 2
        y = parent.winfo_rooty() + (parent.winfo_height() - h) // 2
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        self.geometry(f"{w}x{h}+{max(0, min(x, sw - w))}+{max(0, min(y, sh - h))}")
        self.grab_set()
        self.focus_set()
        try:
            self._initial_cfg = self._read_cfg()
        except ValueError as e:
            messagebox.showwarning("摄像头参数", str(e), parent=self)
            self._initial_cfg = {"camera_index": 0, "backend": "auto", "width": 0,
                                 "height": 0, "fps": 0, "fourcc": "", "props": {}}
        self._worker = threading.Thread(target=self._run, args=(self._initial_cfg,), daemon=True)
        self._worker.start()
        self._after_id = self.after(50, self._tick)

    def _entry(self, parent, var, width=6, state="normal"):
        e = tk.Entry(parent, textvariable=var, width=width, bg=theme.FIELD, fg=theme.TEXT,
                     insertbackground=theme.TEXT, bd=0, relief="flat", highlightthickness=1,
                     highlightbackground=theme.BORDER, highlightcolor=theme.GREEN, font=FONT_S)
        e.configure(state=state)
        self._setting_widgets.append(e)
        return e

    def _build_settings(self, card):
        px = self.app._px
        row1 = tk.Frame(card, bg=theme.PANEL)
        row1.pack(fill="x", padx=px(10), pady=(px(8), px(2)))
        tk.Label(row1, text="设备", bg=theme.PANEL, fg=theme.DIM, font=FONT_S).pack(side="left")
        self._idx_combo = DarkCombo(row1, textvariable=self._idx_var, width=4)
        self._idx_combo.configure(values=[str(i) for i in range(6)])
        self._idx_combo.pack(side="left", padx=(px(4), px(10)))
        self._setting_widgets.append(self._idx_combo)
        tk.Label(row1, text="接口", bg=theme.PANEL, fg=theme.DIM, font=FONT_S).pack(side="left")
        self._backend_combo = DarkCombo(row1, textvariable=self._backend_var, width=22)
        self._backend_combo.configure(values=[label for label, _c in BACKEND_LABELS])
        self._backend_combo.pack(side="left", padx=(px(4), px(10)))
        self._setting_widgets.append(self._backend_combo)
        tk.Label(row1, text="格式", bg=theme.PANEL, fg=theme.DIM, font=FONT_S).pack(side="left")
        self._fmt_combo = DarkCombo(row1, textvariable=self._fmt_var, width=5)
        self._fmt_combo.configure(values=list(FOURCC_CHOICES))
        self._fmt_combo.pack(side="left", padx=(px(4), 0))
        self._setting_widgets.append(self._fmt_combo)

        row2 = tk.Frame(card, bg=theme.PANEL)
        row2.pack(fill="x", padx=px(10), pady=(px(4), px(2)))
        for label, var, width in (("宽", self._w_var, 5), ("高", self._h_var, 5),
                                  ("帧率", self._fps_var, 4)):
            tk.Label(row2, text=label, bg=theme.PANEL, fg=theme.DIM, font=FONT_S).pack(side="left")
            self._entry(row2, var, width=width).pack(side="left", padx=(px(4), px(8)), ipady=px(2))
        tk.Label(row2, text="留空=摄像头默认；USB 摄像头建议：DirectShow + MJPG + 1280×720@30",
                 bg=theme.PANEL, fg=theme.DIM, font=FONT_S).pack(side="left", padx=(px(4), 0))

        row3 = tk.Frame(card, bg=theme.PANEL)
        row3.pack(fill="x", padx=px(10), pady=(px(3), px(8)))
        for key, label, _cv in CAPTURE_PROPS:
            tk.Label(row3, text=label, bg=theme.PANEL, fg=theme.DIM, font=FONT_S).pack(side="left")
            self._entry(row3, self._prop_vars[key], width=4).pack(
                side="left", padx=(px(3), px(6)), ipady=px(2))
        self._btn_scan = self.app._btn(row3, "扫描设备", self._scan_devices, style="Small.TButton")
        self._btn_scan.pack(side="right")
        self._btn_apply = self.app._btn(row3, "应用设置 / 重连", self._apply_settings,
                                        style="Small.TButton")
        self._btn_apply.pack(side="right", padx=(0, px(6)))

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
        idx = self._parse_number(self._idx_var.get(), "摄像头序号", integer=True)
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
                "height": rec.height, "fps": rec.fps}

    def _run(self, cfg):
        rec = None
        last_emit = 0.0
        try:
            rec = CameraRecorder(CAMERA_MAX_SEGMENT_BYTES)
            try:
                rec.open(**cfg)
                with self._lock:
                    self._rec = rec
                self._publish_preview(rec, cfg)
                self._events.put(("opened", self._info_of(rec, cfg)))
            except Exception as e:
                try:
                    rec.close()
                except Exception:
                    pass
                rec = None
                self._set_state(phase="error", recording=False, error=str(e))
                self._events.put(("error", str(e)))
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
                            new_rec = CameraRecorder(CAMERA_MAX_SEGMENT_BYTES)
                            try:
                                new_rec.open(**cfg)
                                rec = new_rec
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
                                found = scan_cameras(max_index=6, backend=cmd[1])
                            except Exception:
                                found = []
                            self._events.put(("scanned", found))
                            new_rec = CameraRecorder(CAMERA_MAX_SEGMENT_BYTES)
                            try:
                                new_rec.open(**cfg)
                                rec = new_rec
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
                    msg = "摄像头读取失败（设备可能已断开或被占用），请调整设置后点「应用设置 / 重连」"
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
            if kind == "opened":
                self._error_shown = False
                self.app.log("摄像头已打开：设备 %s，实际 %d×%d @ %.0f fps"
                             % (payload.get("index"), payload.get("width"),
                                payload.get("height"), payload.get("fps", 0)))
            elif kind == "reopened":
                self._error_shown = False
                self.app.log("摄像头已重连：设备 %s，实际 %d×%d @ %.0f fps"
                             % (payload.get("index"), payload.get("width"),
                                payload.get("height"), payload.get("fps", 0)))
            elif kind == "scanned":
                items = payload or []
                if items:
                    self.app.log("扫描摄像头：发现 " + "、".join(
                        "设备 %d（%d×%d@%.0f）" % (r["index"], r["width"], r["height"], r["fps"])
                        for r in items))
                    self._idx_combo.configure(values=[str(r["index"]) for r in items])
                    cur = self._idx_var.get().strip()
                    if cur not in {str(r["index"]) for r in items}:
                        self._idx_var.set(str(items[0]["index"]))
                else:
                    self.app.log("扫描摄像头：未发现可用设备（可检查连接或切换接口后重试）")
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
        for b in (self._btn_scan, self._btn_apply):
            try:
                b.configure(state=state)
            except Exception:
                pass

    def _update_ui(self):
        st = self._snap()
        phase = st["phase"]
        if phase != self._ui_phase:
            self._ui_phase = phase
            editable = phase in ("preview", "error")
            self._set_settings_enabled(editable)
            self._dir_entry.configure(state="normal" if editable else "disabled")
            self._browse_btn.configure(state="normal" if editable else "disabled")
        if phase in ("opening", "scanning"):
            text = "正在扫描摄像头设备…" if phase == "scanning" else "正在打开摄像头…"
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

    def _choose_dir(self):
        cur = self._dir_var.get().strip()
        initial = cur if cur and Path(cur).parent.exists() else str(preferred_start_dir())
        picked = filedialog.askdirectory(parent=self, title="选择录像保存目录",
                                         initialdir=initial)
        if picked:
            self._dir_var.set(picked)

    def _apply_settings(self):
        st = self._snap()
        if st["phase"] == "recording":
            return
        try:
            cfg = self._read_cfg()
        except ValueError as e:
            messagebox.showwarning("摄像头参数", str(e), parent=self)
            return
        self._error_shown = False
        self._set_state(phase="opening", error="")
        self._cmd_q.put(("reopen", cfg))

    def _scan_devices(self):
        st = self._snap()
        if st["phase"] == "recording":
            return
        backend = self._backend_map.get(self._backend_var.get().strip(), "auto")
        self._error_shown = False
        self._set_state(phase="scanning", error="")
        self._cmd_q.put(("scan", backend))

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
