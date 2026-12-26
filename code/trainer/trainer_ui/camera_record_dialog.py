"""摄像头录像窗口：实时预览、开始/停止录制、单段超过 2GB 自动切片。"""
from __future__ import annotations

import queue
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

from PIL import Image, ImageTk

from ltcore.media import CAMERA_MAX_SEGMENT_BYTES, CameraRecorder

from . import theme
from .runtime import preferred_start_dir
from .theme import FONT_B, FONT_H, FONT_S, FONT_TITLE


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
        self._state = {
            "phase": "opening", "error": "", "width": 0, "height": 0, "fps": 0.0,
            "recording": False, "path": "", "current_size": 0, "current_frames": 0,
            "segments": 0, "elapsed": 0.0, "total_frames": 0,
        }
        self._dir_var = tk.StringVar(value=str(default_dir))

        head = tk.Frame(self, bg=theme.BG)
        head.pack(fill="x", padx=px(18), pady=(px(14), px(2)))
        tk.Label(head, text="摄像头录像", bg=theme.BG, fg=theme.TEXT, font=FONT_TITLE).pack(
            anchor="w")
        tk.Label(head, text="实时预览；点击「开始录制」录像，单段超过 2GB 自动切片保存",
                 bg=theme.BG, fg=theme.DIM, font=FONT_S).pack(anchor="w", pady=(px(2), 0))

        card = tk.Frame(self, bg=theme.PANEL, highlightbackground=theme.BORDER,
                        highlightthickness=1)
        card.pack(fill="x", padx=px(18), pady=px(12))
        self._canvas = tk.Canvas(card, width=self._preview_size[0], height=self._preview_size[1],
                                 bg=theme.DEEP, highlightthickness=0, bd=0)
        self._canvas.pack(padx=px(10), pady=px(10))
        self._placeholder = self._canvas.create_text(
            self._preview_size[0] // 2, self._preview_size[1] // 2,
            text="正在打开摄像头…", fill=theme.DIM, font=FONT_S)

        info = tk.Frame(self, bg=theme.BG)
        info.pack(fill="x", padx=px(18))
        self._status = tk.Label(info, text="正在打开摄像头…", bg=theme.BG, fg=theme.DIM,
                                font=FONT_B, anchor="w", justify="left", wraplength=px(640))
        self._status.pack(fill="x")
        self._file_label = tk.Label(info, text="", bg=theme.BG, fg=theme.DIM, font=FONT_S,
                                    anchor="w", justify="left", wraplength=px(660))
        self._file_label.pack(fill="x", pady=(px(2), 0))

        dir_row = tk.Frame(self, bg=theme.BG)
        dir_row.pack(fill="x", padx=px(18), pady=(px(10), 0))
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
        bottom.pack(fill="x", padx=px(18), pady=px(14))
        tk.Label(bottom, text="切片规则：当前段文件达到 2GB 后，下一帧自动新建下一段（_02、_03…）",
                 bg=theme.BG, fg=theme.DIM, font=FONT_S, anchor="w").pack(side="left")
        self._record_btn = app._btn(bottom, "开始录制", self._toggle_record, green=True)
        self._record_btn.configure(state="disabled")
        self._record_btn.pack(side="right", padx=(px(8), 0))
        self._btn_close = app._btn(bottom, "关闭", self._on_close)
        self._btn_close.pack(side="right")

        self.bind("<Escape>", lambda e: self._on_close())
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.update_idletasks()
        w, h = max(px(700), self.winfo_reqwidth()), self.winfo_reqheight()
        x = parent.winfo_rootx() + (parent.winfo_width() - w) // 2
        y = parent.winfo_rooty() + (parent.winfo_height() - h) // 2
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        self.geometry(f"{w}x{h}+{max(0, min(x, sw - w))}+{max(0, min(y, sh - h))}")
        self.grab_set()
        self.focus_set()
        self._worker = threading.Thread(target=self._run, daemon=True)
        self._worker.start()
        self._after_id = self.after(50, self._tick)

    def _snap(self):
        with self._lock:
            return dict(self._state)

    def _run(self):
        rec = CameraRecorder(CAMERA_MAX_SEGMENT_BYTES)
        with self._lock:
            self._rec = rec
        try:
            rec.open(0)
        except Exception as e:
            with self._lock:
                self._state.update(phase="error", error=str(e), recording=False)
            self._events.put(("error", str(e)))
            return
        with self._lock:
            self._state.update(phase="preview", width=rec.width, height=rec.height,
                               fps=rec.fps, recording=False, error="")
        last_emit = 0.0
        try:
            while not self._stop.is_set():
                try:
                    while True:
                        cmd = self._cmd_q.get_nowait()
                        if cmd[0] == "start":
                            try:
                                path = rec.start_recording(cmd[1])
                            except Exception as e:
                                self._events.put(("error", str(e)))
                                continue
                            with self._lock:
                                self._state.update(
                                    phase="recording", recording=True, path=str(path),
                                    current_size=0, current_frames=0, segments=0,
                                    elapsed=0.0, total_frames=0, error="")
                            self._events.put(("started", str(path)))
                            last_emit = 0.0
                        elif cmd[0] == "stop":
                            res = rec.stop_recording()
                            with self._lock:
                                self._state.update(
                                    phase="preview", recording=False, path="",
                                    current_size=0, current_frames=0, elapsed=0.0)
                            self._events.put(("stopped", res))
                except queue.Empty:
                    pass
                frame = rec.read()
                if frame is None:
                    if self._stop.is_set():
                        break
                    raise RuntimeError("摄像头读取失败（设备可能已断开或被占用）")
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
                        with self._lock:
                            self._state.update(
                                current_size=st["current_size"],
                                current_frames=st["current_frames"],
                                segments=st["segments"], elapsed=st["elapsed"],
                                total_frames=st["total_frames"])
        except Exception as e:
            try:
                if rec.is_recording:
                    self._events.put(("stopped", rec.stop_recording()))
            except Exception:
                pass
            with self._lock:
                self._state.update(phase="error", recording=False, error=str(e))
            self._events.put(("error", str(e)))
        finally:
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
            if kind == "started":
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

    def _update_ui(self):
        st = self._snap()
        phase = st["phase"]
        if phase == "opening":
            self._status.configure(text="正在打开摄像头…", fg=theme.DIM)
            self._record_btn.configure(text="开始录制", state="disabled")
        elif phase == "preview":
            self._status.configure(
                text="摄像头就绪  %d×%d  @ %.0f fps"
                     % (st["width"], st["height"], st["fps"]), fg=theme.DIM)
            self._record_btn.configure(text="开始录制", state="normal")
            self._dir_entry.configure(state="normal")
            self._browse_btn.configure(state="normal")
        elif phase == "recording":
            seg_idx = int(st["segments"]) + 1
            self._status.configure(
                text="● 录制中  %s  ·  第 %d 段  %s"
                     % (_fmt_elapsed(st["elapsed"]), seg_idx,
                        _fmt_size(st["current_size"])), fg=theme.GREEN)
            self._record_btn.configure(text="停止录制", state="normal")
            self._dir_entry.configure(state="disabled")
            self._browse_btn.configure(state="disabled")
        elif phase == "error":
            self._status.configure(text="错误：" + st["error"], fg=theme.ORANGE)
            self._record_btn.configure(text="开始录制", state="disabled")
            self._dir_entry.configure(state="normal")
            self._browse_btn.configure(state="normal")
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
        cur = self._dir_var.get().strip() or str(preferred_start_dir())
        picked = filedialog.askdirectory(parent=self, title="选择录像保存目录",
                                         initialdir=str(Path(cur).parent if Path(cur).parent.exists()
                                                         else preferred_start_dir()))
        if picked:
            self._dir_var.set(picked)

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
