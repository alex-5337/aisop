# -*- coding: utf-8 -*-
"""USB 摄像头实时调参工具（调动态拖影 / 模糊用）

左侧：实时画面（随窗口缩放自适应）；
右侧：设备/分辨率/格式选择、实时清晰度指标、截屏按钮、参数滑块、截图缩略图列表。

用法：
    python usb_cam_tuner.py              # 打开界面
    python usb_cam_tuner.py --selftest   # 不开界面，打印实测数据
"""
import csv
import itertools
import os
import queue
import sys
import threading
import time
import tkinter as tk
from datetime import datetime
from tkinter import ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

# (key, 中文名, CAP_PROP, 最小值, 最大值)
# 范围按这台 USB Live camera 实测有效区间设定（越界会被驱动忽略回默认值）
PARAMS = [
    ("exposure",   "曝光",   cv2.CAP_PROP_EXPOSURE,       -13,  0),
    ("gain",       "增益",   cv2.CAP_PROP_GAIN,            0,   64),
    ("brightness", "亮度",   cv2.CAP_PROP_BRIGHTNESS,     -64,   64),
    ("contrast",   "对比度", cv2.CAP_PROP_CONTRAST,        0,  160),
    ("hue",        "色相",   cv2.CAP_PROP_HUE,           -40,   40),
    ("saturation", "饱和度", cv2.CAP_PROP_SATURATION,      0,   255),
    ("backlight",  "背光",   cv2.CAP_PROP_BACKLIGHT,       0,    3),
    ("sharpness",  "锐度",   cv2.CAP_PROP_SHARPNESS,       0,   255),
    ("gamma",      "伽马",   cv2.CAP_PROP_GAMMA,           0,   255),
    ("wbtemp",     "色温",   cv2.CAP_PROP_WB_TEMPERATURE, 2800, 6500),
    ("focus",      "对焦",   cv2.CAP_PROP_FOCUS,           0,   255),
    ("zoom",       "变焦",   cv2.CAP_PROP_ZOOM,           100,  400),
    ("fps",        "帧率",   cv2.CAP_PROP_FPS,              5,   30),
    ("bitrate",    "码率kbps", cv2.CAP_PROP_BITRATE,        0, 20000),
]

AUTO_FOCUS = cv2.CAP_PROP_AUTOFOCUS
AUTO_WB = cv2.CAP_PROP_AUTO_WB


def set_camera_prop(cap, prop, value, fmt="MJPG"):
    """写摄像头属性。OpenCV DSHOW 设 FPS 会把像素格式重置成 YUY2（1080P 只剩 ~2.6fps），
    需要重新把 FOURCC 压回所选格式。"""
    ok = cap.set(prop, float(value))
    if prop == cv2.CAP_PROP_FPS and fmt:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fmt))
    return ok

# 分辨率固定 1080P；格式默认 MJPG（1080P YUY2 只有 ~7fps，MJPG 可跑满 30fps）
MODES = ["1920x1080"]
FORMATS = ["MJPG", "YUY2"]

# 自动调参候选参数（所有可能影响运动残影/稳定性的参数穷举；checked 为默认参与的组合）
# key, 中文名, 默认候选值(逗号分隔), 默认是否参与
GHOST_PARAMS = [
    ("exposure",   "曝光",     "-8,-7,-6,-5,-4,-3", True),
    ("gain",       "增益",     "0,16,32,48,64",     True),
    ("brightness", "亮度",     "0",                 False),
    ("contrast",   "对比度",   "128",               False),
    ("hue",        "色相",     "0",                 False),
    ("saturation", "饱和度",   "128",               False),
    ("backlight",  "背光",     "0",                 False),
    ("sharpness",  "锐度",     "5",                 False),
    ("gamma",      "伽马",     "48,64,96",          False),
    ("wbtemp",     "色温",     "5300",              False),
    ("focus",      "对焦",     "240",               False),
    ("zoom",       "变焦(实测无效)", "100",         False),
    ("fps",        "帧率",     "30",                True),
    ("bitrate",    "码率kbps(驱动不支持)", "0",     False),
]
PARAM_BY_KEY = {p[0]: p for p in PARAMS}
# 截图目录放在仓库 output/ 下（output 已被 .gitignore 忽略）
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SHOT_DIR = os.path.join(_REPO_ROOT, "output", "usb_cam_shots")


def open_camera(index, mode, fmt):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(f"打开摄像头 {index} 失败")
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if fmt:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fmt))
    if mode:
        w, h = (int(x) for x in mode.split("x"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    if fmt:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fmt))
    return cap


def cam_desc(cap):
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    return "".join(chr((fourcc >> 8 * i) & 0xFF) for i in range(4))


def measure(frame):
    """实时清晰度：Laplacian 方差 / Tenengrad 梯度均值 / 平均亮度。"""
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lv = float(cv2.Laplacian(g, cv2.CV_32F).var())
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    ten = float(np.sqrt(gx * gx + gy * gy).mean())
    return lv, ten, float(g.mean())


class App:
    def __init__(self, root):
        self.root = root
        root.title("USB 摄像头动态调参 — 拖影 / 清晰度")
        root.geometry("1380x840")
        root.minsize(1000, 700)
        root.configure(bg="#1b1b1b")
        root.grid_rowconfigure(0, weight=1)
        root.grid_columnconfigure(0, weight=1)

        self.cap = None
        self.current_fmt = FORMATS[0]
        self.running = False
        self.reader = None
        self.pending = {}
        self.lock = threading.Lock()
        self.latest_frame = None
        self.latest_stats = "实时: 打开中…"
        self.last_frame = None
        self.photo = None
        self.photo_size = (0, 0)
        self.shot_thumbs = []

        # ---------- 左：画面 + 状态条 ----------
        left = tk.Frame(root, bg="#111111")
        left.grid(row=0, column=0, sticky="nsew")
        left.grid_rowconfigure(0, weight=1)
        left.grid_columnconfigure(0, weight=1)
        self.canvas = tk.Canvas(left, bg="#111111", highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.canvas.bind("<Configure>", lambda e: self.on_canvas_resize())

        bar = tk.Frame(left, bg="#1e1e1e")
        bar.grid(row=1, column=0, sticky="ew")
        self.stat_var = tk.StringVar(value="实时: 打开中…")
        tk.Label(bar, textvariable=self.stat_var, fg="#7fd4a0", bg="#1e1e1e",
                 anchor="w", font=("Consolas", 10)).pack(fill="x", padx=8, pady=3)

        # ---------- 右：控制面板 ----------
        side = tk.Frame(root, bg="#242424", width=390)
        side.grid(row=0, column=1, sticky="ns")
        side.pack_propagate(False)

        top = tk.Frame(side, bg="#242424")
        top.pack(fill="x", padx=10, pady=(10, 4))
        tk.Label(top, text="设备", fg="#ddd", bg="#242424").pack(side="left")
        self.dev_var = tk.StringVar(value="0")
        dev = ttk.Combobox(top, textvariable=self.dev_var, values=["0", "1", "2", "3"],
                           width=3, state="readonly")
        dev.pack(side="left", padx=(4, 8))
        tk.Label(top, text="分辨率 1920x1080(固定)", fg="#ddd", bg="#242424").pack(side="left")
        self.mode_var = tk.StringVar(value=MODES[0])
        tk.Label(top, text="格式", fg="#ddd", bg="#242424").pack(side="left", padx=(8, 0))
        self.fmt_var = tk.StringVar(value=FORMATS[0])
        fmt = ttk.Combobox(top, textvariable=self.fmt_var, values=FORMATS,
                           width=5, state="readonly")
        fmt.pack(side="left", padx=(4, 0))
        dev.bind("<<ComboboxSelected>>", lambda e: self.reopen())
        fmt.bind("<<ComboboxSelected>>", lambda e: self.reopen())

        tools = tk.Frame(side, bg="#242424")
        tools.pack(fill="x", padx=10, pady=(2, 4))
        tk.Button(tools, text="截屏（保存原帧）", command=self.save_shot,
                  bg="#2f6f4f", fg="white", activebackground="#3f8f66",
                  activeforeground="white", relief="flat", padx=8, pady=4).pack(side="left")
        tk.Button(tools, text="打开截图目录", command=self.open_shot_dir,
                  bg="#333333", fg="#ddd", activebackground="#444444",
                  activeforeground="white", relief="flat", padx=8, pady=4).pack(
            side="left", padx=(8, 0))
        tk.Button(tools, text="自动调参（扇子实测）", command=self.open_autotune,
                  bg="#2f5f8f", fg="white", activebackground="#3f7fbf",
                  activeforeground="white", relief="flat", padx=8, pady=4).pack(
            side="left", padx=(8, 0))

        auto_row = tk.Frame(side, bg="#242424")
        auto_row.pack(fill="x", padx=10, pady=(2, 2))
        self.auto_focus_var = tk.BooleanVar(value=False)
        self.auto_wb_var = tk.BooleanVar(value=False)
        for text, var, prop in [("自动对焦", self.auto_focus_var, AUTO_FOCUS),
                                ("自动白平衡", self.auto_wb_var, AUTO_WB)]:
            tk.Checkbutton(auto_row, text=text, variable=var, fg="#ddd", bg="#242424",
                           selectcolor="#242424", activebackground="#242424",
                           activeforeground="#fff",
                           command=lambda p=prop, v=var: self.on_auto_toggle(p, v)).pack(
                side="left", padx=(0, 10))

        # 底部固定高度的截图列表
        shots_panel = tk.Frame(side, bg="#242424", height=215)
        shots_panel.pack(side="bottom", fill="x", padx=10, pady=(4, 8))
        shots_panel.pack_propagate(False)
        tk.Label(shots_panel, text="截图列表（点击查看大图）", fg="#ddd", bg="#242424",
                 anchor="w").pack(fill="x", pady=(0, 2))
        shots_wrap = tk.Frame(shots_panel, bg="#242424")
        shots_wrap.pack(fill="both", expand=True)
        self.shots_canvas = tk.Canvas(shots_wrap, bg="#1e1e1e", highlightthickness=0)
        sb = ttk.Scrollbar(shots_wrap, orient="vertical", command=self.shots_canvas.yview)
        self.shots_canvas.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.shots_canvas.pack(side="left", fill="both", expand=True)
        self.shots_inner = tk.Frame(self.shots_canvas, bg="#1e1e1e")
        self.shots_window = self.shots_canvas.create_window((0, 0), window=self.shots_inner, anchor="nw")
        self.shots_inner.bind(
            "<Configure>",
            lambda e: self.shots_canvas.configure(scrollregion=self.shots_canvas.bbox("all")))
        self.shots_canvas.bind(
            "<Configure>",
            lambda e: self.shots_canvas.itemconfigure(self.shots_window, width=e.width))
        self.shots_canvas.bind(
            "<Enter>", lambda e: self.shots_canvas.bind_all("<MouseWheel>", self.on_shots_wheel))
        self.shots_canvas.bind("<Leave>", lambda e: self.shots_canvas.unbind_all("<MouseWheel>"))

        # 滑块区：占满上方剩余高度，参数多时可滚动
        self.sliders_canvas = tk.Canvas(side, bg="#242424", highlightthickness=0)
        self.sliders_canvas.pack(fill="both", expand=True, padx=10, pady=(2, 2))
        self.sliders_frame = tk.Frame(self.sliders_canvas, bg="#242424")
        self.sliders_window = self.sliders_canvas.create_window(
            (0, 0), window=self.sliders_frame, anchor="nw")
        self.sliders_frame.bind(
            "<Configure>",
            lambda e: self.sliders_canvas.configure(scrollregion=self.sliders_canvas.bbox("all")))
        self.sliders_canvas.bind(
            "<Configure>",
            lambda e: self.sliders_canvas.itemconfigure(self.sliders_window, width=e.width))
        self.sliders_canvas.bind(
            "<Enter>", lambda e: self.sliders_canvas.bind_all("<MouseWheel>", self.on_sliders_wheel))
        self.sliders_canvas.bind("<Leave>", lambda e: self.sliders_canvas.unbind_all("<MouseWheel>"))

        self.slider_vars = {}
        self.value_labels = {}
        self.open()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.after(10, self.refresh)

    # ---------------- 相机与读取线程 ----------------
    def open(self):
        try:
            cap = open_camera(int(self.dev_var.get()), self.mode_var.get(), self.fmt_var.get())
        except Exception as e:
            self.latest_stats = f"打开失败: {e}"
            return
        self.cap = cap
        self.current_fmt = self.fmt_var.get()
        self.pending = {}
        self.rebuild_sliders()
        self.start_reader()
        self.load_shots()

    def start_reader(self):
        self.running = True
        self.reader = threading.Thread(target=self.read_loop, daemon=True)
        self.reader.start()

    def open_autotune(self):
        d = getattr(self, "autotune_win", None)
        if d is not None:
            try:
                if d.win.winfo_exists():
                    d.win.lift()
                    return
            except Exception:
                pass
        self.autotune_win = AutoTuneDialog(self)

    def apply_params_ui(self, values):
        """调参结束后把最优参数写回设备与界面滑块（reader 线程已停止时调用）。"""
        if self.cap is None:
            return
        fmt = self.current_fmt
        for key, v in values.items():
            p = PARAM_BY_KEY.get(key)
            if p is None or p[2] == cv2.CAP_PROP_BITRATE:
                continue
            lo, hi = p[3], p[4]
            iv = int(max(lo, min(hi, int(v))))
            set_camera_prop(self.cap, p[2], iv, fmt)
            if key in self.slider_vars:
                self.slider_vars[key].set(iv)
                self.value_labels[key].config(text=f"{iv}  [{lo}..{hi}]")
        self.auto_focus_var.set(False)
        self.auto_wb_var.set(False)

    def reopen(self):
        self.stop_reader()
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.open()

    def stop_reader(self):
        self.running = False
        if self.reader is not None:
            self.reader.join(timeout=2.0)
            self.reader = None

    def read_loop(self):
        cap = self.cap
        fps_t0 = time.time()
        fps_n = 0
        stat_t = 0.0
        while self.running and cap is not None:
            with self.lock:
                items, self.pending = self.pending, {}
            fmt = self.current_fmt
            for k, v in items.items():
                if k == cv2.CAP_PROP_BITRATE:
                    continue  # 驱动不支持码率控制（返回 False，读回 -1）
                set_camera_prop(cap, k, v, fmt)
            ok, frame = cap.read()
            now = time.time()
            if not ok or frame is None:
                time.sleep(0.05)
                continue
            fps_n += 1
            if stat_t == 0.0:
                stat_t = now
            if now - stat_t >= 0.5:
                fps = fps_n / (now - fps_t0)
                fps_n = 0
                fps_t0 = now
                stat_t = now
                lv, ten, mn = measure(frame)
                stats = (f"实时: {frame.shape[1]}x{frame.shape[0]} {cam_desc(cap)}  FPS {fps:.1f}\n"
                         f"清晰度 lapVar {lv:.0f}  Tenengrad {ten:.1f}  亮度 {mn:.0f}")
                with self.lock:
                    self.latest_stats = stats
            with self.lock:
                self.latest_frame = frame

    def rebuild_sliders(self):
        for w in self.sliders_frame.winfo_children():
            w.destroy()
        self.slider_vars.clear()
        self.value_labels.clear()
        af = self.cap.get(AUTO_FOCUS)
        aw = self.cap.get(AUTO_WB)
        self.auto_focus_var.set(bool(af is not None and af > 0.5))
        self.auto_wb_var.set(bool(aw is not None and aw > 0.5))
        for key, label, prop, lo, hi in PARAMS:
            cur = self.cap.get(prop)
            if not np.isfinite(cur):
                cur = lo
            unsupported = prop == cv2.CAP_PROP_BITRATE and cur < 0
            if prop == cv2.CAP_PROP_FPS and cur < 0:
                cur = hi  # DSHOW 读不到帧率时默认 30fps
            cur = float(np.clip(cur, lo, hi))
            row = tk.Frame(self.sliders_frame, bg="#242424")
            row.pack(fill="x", pady=(0, 2))
            head = tk.Frame(row, bg="#242424")
            head.pack(fill="x")
            tk.Label(head, text=label, fg="#ddd", bg="#242424", width=8,
                     anchor="w").pack(side="left")
            txt = "驱动不支持" if unsupported else f"{cur:.0f}  [{lo}..{hi}]"
            vlabel = tk.Label(head, text=txt, fg="#8ab4ff", bg="#242424")
            vlabel.pack(side="right")
            self.value_labels[key] = vlabel
            var = tk.DoubleVar(value=cur)
            self.slider_vars[key] = var
            sc = ttk.Scale(row, from_=lo, to=hi, variable=var, length=320,
                           command=lambda v, k=key: self.on_slide(k, v))
            if unsupported:
                sc.state(["disabled"])
            sc.pack(fill="x")

    def on_slide(self, key, value):
        if key == "bitrate":
            return
        v = int(round(float(value)))
        lo, hi = next((p[3], p[4]) for p in PARAMS if p[0] == key)
        label = self.value_labels.get(key)
        if label:
            label.config(text=f"{v}  [{lo}..{hi}]")
        prop = next(p[2] for p in PARAMS if p[0] == key)
        with self.lock:
            if key == "focus" and self.auto_focus_var.get():
                self.auto_focus_var.set(False)
                self.pending[AUTO_FOCUS] = 0.0
            if key == "wbtemp" and self.auto_wb_var.get():
                self.auto_wb_var.set(False)
                self.pending[AUTO_WB] = 0.0
            self.pending[prop] = v

    def on_auto_toggle(self, prop, var):
        with self.lock:
            self.pending[prop] = 1.0 if var.get() else 0.0

    # ---------------- 画面刷新（主线程，不阻塞相机读取） ----------------
    def refresh(self):
        with self.lock:
            frame = self.latest_frame
            stats = self.latest_stats
        self.stat_var.set(stats)
        if frame is not None:
            self.last_frame = frame
            self.draw_frame(frame)
        self.root.after(15, self.refresh)

    def draw_frame(self, frame):
        cw = max(64, self.canvas.winfo_width())
        ch = max(64, self.canvas.winfo_height())
        h, w = frame.shape[:2]
        s = min(cw / w, ch / h)
        nw, nh = max(1, int(w * s)), max(1, int(h * s))
        if (nw, nh) != self.photo_size:
            self.photo_size = (nw, nh)
        small = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        self.photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.canvas.delete("vid")
        self.canvas.create_image(cw // 2, ch // 2, image=self.photo, anchor="center", tags="vid")

    def on_canvas_resize(self):
        # 尺寸变化后立即用最后一帧重画，避免黑边/拉伸残留
        self.photo_size = (0, 0)
        if self.last_frame is not None:
            self.draw_frame(self.last_frame)

    # ---------------- 截图 ----------------
    def save_shot(self):
        if self.last_frame is None:
            self.show_temp_msg("还没有画面，无法截屏")
            return
        os.makedirs(SHOT_DIR, exist_ok=True)
        name = datetime.now().strftime("cam_%Y%m%d_%H%M%S_%f")[:-3] + ".png"
        path = os.path.join(SHOT_DIR, name)
        frame = self.last_frame.copy()
        ok, buf = cv2.imencode(".png", frame)
        if not ok:
            self.show_temp_msg("编码失败")
            return
        buf.tofile(path)
        self.add_shot_item(path, frame.shape[1], frame.shape[0])

    def show_temp_msg(self, msg):
        self.stat_var.set(msg)

    def open_shot_dir(self):
        os.makedirs(SHOT_DIR, exist_ok=True)
        try:
            os.startfile(SHOT_DIR)
        except Exception as e:
            self.show_temp_msg(f"打开目录失败: {e}")

    def load_shots(self):
        for w in self.shots_inner.winfo_children():
            w.destroy()
        self.shot_thumbs.clear()
        if not os.path.isdir(SHOT_DIR):
            return
        files = []
        for n in os.listdir(SHOT_DIR):
            if n.lower().endswith((".png", ".jpg", ".jpeg")):
                p = os.path.join(SHOT_DIR, n)
                files.append((os.path.getmtime(p), p))
        files.sort(reverse=True)
        for _, p in files[:30]:
            self.add_shot_item(p, None, None, update_scroll=False)
        self.shots_canvas.update_idletasks()
        self.shots_canvas.configure(scrollregion=self.shots_canvas.bbox("all"))

    def add_shot_item(self, path, w, h, update_scroll=True):
        img = cv2.imread(path)
        if img is None:
            return
        if w is None:
            h0, w0 = img.shape[:2]
            w, h = w0, h0
        th = 54
        tw = max(1, int(img.shape[1] * th / img.shape[0]))
        thumb = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
        thumb = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(thumb, cv2.COLOR_BGR2RGB)))
        self.shot_thumbs.append(thumb)

        row = tk.Frame(self.shots_inner, bg="#1e1e1e", cursor="hand2")
        # 新截图插到最上面
        existing = self.shots_inner.winfo_children()
        if update_scroll and existing:
            row.pack(fill="x", padx=4, pady=3, before=existing[0])
        else:
            row.pack(fill="x", padx=4, pady=3)
        img_label = tk.Label(row, image=thumb, bg="#1e1e1e")
        img_label.pack(side="left")
        name = os.path.basename(path)
        base = name[len("cam_"):] if name.startswith("cam_") else name
        parts = os.path.splitext(base)[0].split("_")
        if len(parts) >= 2 and len(parts[0]) == 8 and len(parts[1]) == 6:
            ts = f"{parts[0][4:6]}-{parts[0][6:8]} {parts[1][0:2]}:{parts[1][2:4]}:{parts[1][4:6]}"
        else:
            ts = base
        text = f"{ts}\n{w}x{h}"
        info = tk.Label(row, text=text, fg="#ccc", bg="#1e1e1e", justify="left",
                        font=("Consolas", 8), anchor="w")
        info.pack(side="left", padx=6)
        for widget in (row, img_label, info):
            widget.bind("<Button-1>", lambda e, p=path: self.open_viewer(p))
        self.shots_canvas.update_idletasks()
        self.shots_canvas.configure(scrollregion=self.shots_canvas.bbox("all"))

    def open_viewer(self, path):
        img = cv2.imread(path)
        if img is None:
            self.show_temp_msg("图片读取失败")
            return
        win = tk.Toplevel(self.root)
        win.title(f"截图查看 — {os.path.basename(path)}")
        win.geometry("1000x680")
        win.configure(bg="black")
        cv = tk.Canvas(win, bg="black", highlightthickness=0)
        cv.pack(fill="both", expand=True)
        state = {"photo": None}

        def redraw(_=None):
            cw, ch = max(64, cv.winfo_width()), max(64, cv.winfo_height())
            h, w = img.shape[:2]
            s = min(cw / w, ch / h)
            nw, nh = max(1, int(w * s)), max(1, int(h * s))
            small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
            state["photo"] = ImageTk.PhotoImage(
                Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))
            cv.delete("all")
            cv.create_image(cw // 2, ch // 2, image=state["photo"], anchor="center")

        cv.bind("<Configure>", redraw)
        win.bind("<Escape>", lambda e: win.destroy())
        win.after(50, redraw)

    def on_shots_wheel(self, event):
        self.shots_canvas.yview_scroll(int(-event.delta / 120), "units")

    def on_sliders_wheel(self, event):
        self.sliders_canvas.yview_scroll(int(-event.delta / 120), "units")

    def close(self):
        self.stop_reader()
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.root.destroy()


class AutoTuneDialog:
    """自动调参窗口：穷举候选参数组合，一边摇扇子一边实测残影与稳定性。"""

    def __init__(self, app):
        self.app = app
        self.win = tk.Toplevel(app.root)
        self.win.title("自动调参 — 摇扇子实测（1920×1080 固定）")
        self.win.geometry("1080x860")
        self.win.configure(bg="#202020")
        self.win.protocol("WM_DELETE_WINDOW", self.on_close)
        self.queue = queue.Queue()
        self.stop_event = threading.Event()
        self.worker = None
        self.best_row = None
        self.row_by_idx = {}

        tip = ("用法：拿扇子在镜头前持续摇晃，点「开始自动调参」。程序逐个组合设置参数，等待稳定后采样，"
               "计算运动区域清晰度（残影越小越高）、亮度、噪声、FPS；只保留亮度/噪声/FPS 达标的组合，"
               "取残影清晰度最高（噪声折算后）的一组，并自动应用到界面。分辨率固定 1920×1080。")
        tk.Label(self.win, text=tip, fg="#bbb", bg="#202020", justify="left", anchor="w",
                 wraplength=1050).pack(fill="x", padx=10, pady=(8, 4))

        cfg = tk.Frame(self.win, bg="#202020")
        cfg.pack(fill="x", padx=10, pady=2)
        tk.Label(cfg, text="参与", fg="#888", bg="#202020", width=4).grid(row=0, column=0)
        tk.Label(cfg, text="参数", fg="#888", bg="#202020", anchor="w", width=16).grid(row=0, column=1, sticky="w")
        tk.Label(cfg, text="候选值（逗号分隔，可改）", fg="#888", bg="#202020", anchor="w").grid(row=0, column=2, sticky="w")
        tk.Label(cfg, text="有效范围", fg="#888", bg="#202020", anchor="w", width=14).grid(row=0, column=3, sticky="w")
        self.entries = {}
        for i, (key, label, defc, checked) in enumerate(GHOST_PARAMS, start=1):
            p = PARAM_BY_KEY[key]
            bv = tk.BooleanVar(value=checked)
            tv = tk.StringVar(value=defc)
            tk.Checkbutton(cfg, variable=bv, bg="#202020", activebackground="#202020",
                           selectcolor="#202020").grid(row=i, column=0, padx=4)
            tk.Label(cfg, text=label, fg="#ddd", bg="#202020", anchor="w", width=16).grid(
                row=i, column=1, sticky="w")
            tk.Entry(cfg, textvariable=tv, width=34, bg="#2d2d2d", fg="#eee",
                     insertbackground="#eee", relief="flat").grid(row=i, column=2, sticky="w")
            tk.Label(cfg, text=f"{p[3]}..{p[4]}", fg="#888", bg="#202020", anchor="w").grid(
                row=i, column=3, sticky="w", padx=6)
            self.entries[key] = {"var": bv, "text": tv}

        samp = tk.Frame(self.win, bg="#202020")
        samp.pack(fill="x", padx=10, pady=(6, 2))
        self.svars = {}
        defaults = [("settle_ms", "稳定等待ms", "300"), ("sample_ms", "采样时长ms", "800"),
                    ("bmin", "亮度下限", "60"), ("bmax", "亮度上限", "160"),
                    ("min_fps", "最低FPS", "24"), ("noise_max", "噪声上限", "12"),
                    ("motion_thresh", "运动阈值", "15")]
        for j, (k, lab, dv) in enumerate(defaults):
            tk.Label(samp, text=lab, fg="#bbb", bg="#202020").grid(row=0, column=j * 2, sticky="e")
            v = tk.StringVar(value=dv)
            tk.Entry(samp, textvariable=v, width=5, bg="#2d2d2d", fg="#eee",
                     insertbackground="#eee", relief="flat").grid(row=0, column=j * 2 + 1, padx=(2, 8))
            self.svars[k] = v

        btns = tk.Frame(self.win, bg="#202020")
        btns.pack(fill="x", padx=10, pady=(4, 2))
        self.start_btn = tk.Button(btns, text="开始自动调参", command=self.start,
                                   bg="#2f6f4f", fg="white", activebackground="#3f8f66",
                                   activeforeground="white", relief="flat", padx=14, pady=5)
        self.start_btn.pack(side="left")
        self.stop_btn = tk.Button(btns, text="停止", command=self.stop_event.set,
                                  bg="#8f3030", fg="white", activebackground="#bf4040",
                                  activeforeground="white", relief="flat", padx=14, pady=5,
                                  state="disabled")
        self.stop_btn.pack(side="left", padx=(10, 0))
        self.best_var = tk.StringVar(value="尚未调参")
        tk.Label(btns, textvariable=self.best_var, fg="#ffd866", bg="#202020",
                 anchor="w").pack(side="left", padx=(12, 0))

        cols = [("idx", "#", 36), ("combo", "参数组合", 340), ("bright", "亮度", 60),
                ("noise", "噪声", 60), ("sharp", "残影清晰度", 90), ("fps", "FPS", 60),
                ("jitter", "帧抖动ms", 80), ("verdict", "判定", 150), ("score", "得分", 70)]
        table = tk.Frame(self.win, bg="#202020")
        table.pack(fill="both", expand=True, padx=10, pady=(4, 4))
        self.tree = ttk.Treeview(table, columns=[c[0] for c in cols], show="headings", height=12)
        for cid, name, w in cols:
            self.tree.heading(cid, text=name)
            self.tree.column(cid, width=w, anchor="w" if cid in ("combo", "verdict") else "center")
        sb = ttk.Scrollbar(table, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.tree.pack(side="left", fill="both", expand=True)
        self.tree.tag_configure("bad", foreground="#e07a7a")
        self.tree.tag_configure("ok", foreground="#a8e6a8")
        self.tree.tag_configure("best", foreground="#101010", background="#ffd866")

        self.progress_var = tk.StringVar(value="提示：点开始后请持续摇扇子；中途可点停止，已测结果会保留")
        tk.Label(self.win, textvariable=self.progress_var, fg="#8ab4ff", bg="#202020",
                 anchor="w", justify="left", wraplength=1050).pack(fill="x", padx=10, pady=(0, 8))

        self.win.after(100, self.poll)

    # ---------- 读取配置并启动 ----------
    def _parse_int(self, key, default, lo, hi):
        try:
            v = int(float(self.svars[key].get().strip()))
        except Exception:
            v = default
        return max(lo, min(hi, v))

    def start(self):
        if self.worker is not None and self.worker.is_alive():
            return
        plans = []
        keys = []
        for key, label, _, _ in GHOST_PARAMS:
            ent = self.entries[key]
            if not ent["var"].get():
                continue
            p = PARAM_BY_KEY[key]
            raw = ent["text"].get().replace("，", ",").replace(" ", ",")
            try:
                vals = [int(float(x)) for x in raw.split(",") if x.strip() != ""]
            except Exception:
                self.progress_var.set(f"候选值格式错误：{label}")
                return
            if not vals:
                self.progress_var.set(f"候选值为空：{label}")
                return
            vals = [max(p[3], min(p[4], v)) for v in vals]
            plans.append((key, vals))
            keys.append(key)
        if not plans:
            self.progress_var.set("至少勾选一个参数")
            return
        combos = [dict(zip(keys, c)) for c in itertools.product(*[v for _, v in plans])]
        if len(combos) > 200:
            self.progress_var.set(f"组合数 {len(combos)} 太多（>200），请减少候选值")
            return

        settle_ms = self._parse_int("settle_ms", 300, 50, 3000)
        sample_ms = self._parse_int("sample_ms", 800, 200, 5000)
        bmin = self._parse_int("bmin", 60, 0, 255)
        bmax = self._parse_int("bmax", 160, 1, 255)
        min_fps = self._parse_int("min_fps", 24, 5, 60)
        noise_max = self._parse_int("noise_max", 12, 1, 100)
        motion_thresh = self._parse_int("motion_thresh", 15, 3, 100)
        if bmax <= bmin:
            self.progress_var.set("亮度上限必须大于下限")
            return

        if self.app.cap is None:
            self.progress_var.set("摄像头未打开")
            return
        base = {}
        for key, label, prop, lo, hi in PARAMS:
            var = self.app.slider_vars.get(key)
            cur = round(var.get()) if var is not None else lo
            base[key] = int(max(lo, min(hi, cur)))

        for iid in self.tree.get_children():
            self.tree.delete(iid)
        self.row_by_idx.clear()
        self.best_row = None
        self.stop_event.clear()
        self.best_var.set("运行中… 请持续摇扇子")
        self.progress_var.set(f"共 {len(combos)} 组，预计 {len(combos) * (settle_ms + sample_ms) / 1000:.0f}s；正在切换参数…")
        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")

        # 每个组合采样阶段录一段原分辨率视频，便于逐帧复盘
        vid_dir = os.path.join(_REPO_ROOT, "output", "usb_cam_tune_videos",
                               datetime.now().strftime("%Y%m%d_%H%M%S"))
        try:
            os.makedirs(vid_dir, exist_ok=True)
        except Exception:
            vid_dir = ""
        self.vid_dir = vid_dir
        if vid_dir:
            self.progress_var.set(self.progress_var.get() + f"，视频存 {vid_dir}")
        self.app.stop_reader()
        params = dict(combos=combos, base=base, settle_ms=settle_ms, sample_ms=sample_ms,
                      bmin=bmin, bmax=bmax, min_fps=min_fps, noise_max=noise_max,
                      motion_thresh=motion_thresh, vid_dir=vid_dir,
                      fmt=self.app.current_fmt)
        self.worker = threading.Thread(target=self.work, args=(params,), daemon=True)
        self.worker.start()

    # ---------- 后台测量线程 ----------
    def work(self, cfg):
        app = self.app
        cap = app.cap
        combos = cfg["combos"]
        base = cfg["base"]
        settle_s = cfg["settle_ms"] / 1000.0
        sample_ms = cfg["sample_ms"]
        min_frames_motion = 0.2
        best = None
        best_score = -1e9
        rows = []
        note = ""
        # 相机当前值就是 base（界面滑块已同步），先视为已写入，首组只设变化的候选参数
        last_vals = dict(base)

        def apply_vals(vals):
            # 只写发生变化的参数：这台相机每次 cap.set 后首帧会有 ~300ms 延迟
            fmt = cfg.get("fmt", "MJPG")
            for k, v in vals.items():
                if last_vals.get(k) == v:
                    continue
                p = PARAM_BY_KEY.get(k)
                if p is not None and p[2] != cv2.CAP_PROP_BITRATE:
                    set_camera_prop(cap, p[2], v, fmt)
                    last_vals[k] = v

        try:
            cap.set(AUTO_FOCUS, 0.0)
            cap.set(AUTO_WB, 0.0)
            for idx, combo in enumerate(combos):
                if self.stop_event.is_set():
                    note = "已手动停止"
                    break
                vals = dict(base)
                vals.update(combo)
                apply_vals(vals)
                desc = " ".join(f"{PARAM_BY_KEY[k][1].split('(')[0]}={v}" for k, v in vals.items())
                t_end = time.perf_counter() + settle_s
                while time.perf_counter() < t_end and not self.stop_event.is_set():
                    ok, frame = cap.read()
                    if not ok:
                        time.sleep(0.01)
                        continue
                    self._push(frame, f"自动调参 {idx + 1}/{len(combos)}  稳定中…  {desc}")
                if self.stop_event.is_set():
                    note = "已手动停止"
                    break

                brights, sharps, noises, dts = [], [], [], []
                motion_frames = 0
                nframes = 0
                prev = None
                last_t = None
                vid_name = "_".join(f"{k}{v}" for k, v in combo.items())
                vid_name = f"{idx + 1:02d}_{vid_name}.avi" if vid_name else f"{idx + 1:02d}.avi"
                vid_path = os.path.join(cfg["vid_dir"], vid_name) if cfg.get("vid_dir") else ""
                writer = None
                t_start = time.perf_counter()
                t_end = t_start + sample_ms / 1000.0
                try:
                    while True:
                        if time.perf_counter() >= t_end or self.stop_event.is_set():
                            break
                        ok, frame = cap.read()
                        if not ok:
                            time.sleep(0.005)
                            continue
                        tn = time.perf_counter()
                        if last_t is not None:
                            dts.append((tn - last_t) * 1000.0)
                        last_t = tn
                        self._push(frame, f"自动调参 {idx + 1}/{len(combos)}  采样 {nframes}帧  {desc}")
                        if vid_path:
                            if writer is None:
                                h0, w0 = frame.shape[:2]
                                writer = cv2.VideoWriter(
                                    vid_path, cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (w0, h0))
                            if writer.isOpened():
                                writer.write(frame)
                        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                        brights.append(float(gray.mean()))
                        small = cv2.resize(gray, (960, 540), interpolation=cv2.INTER_AREA).astype(np.float32)
                        if prev is not None:
                            diff = cv2.absdiff(small, prev)
                            mask = diff > cfg["motion_thresh"]
                            frac = float(mask.mean()) * 100.0
                            static = ~mask
                            if frac >= 0.5:
                                gx = cv2.Sobel(small, cv2.CV_32F, 1, 0, ksize=3)
                                gy = cv2.Sobel(small, cv2.CV_32F, 0, 1, ksize=3)
                                mag = cv2.magnitude(gx, gy)
                                sharps.append(float(mag[mask].mean()))
                                motion_frames += 1
                            if static.any():
                                lap = cv2.Laplacian(small, cv2.CV_32F)
                                noises.append(float(np.median(np.abs(lap[static]))))
                        prev = small
                        nframes += 1
                finally:
                    if writer is not None:
                        writer.release()
                elapsed = max(1e-3, time.perf_counter() - t_start)
                fps = nframes / elapsed
                jitter = float(np.std(dts)) if len(dts) > 2 else 0.0
                bright = float(np.mean(brights)) if brights else 0.0
                noise = float(np.median(noises)) if noises else 0.0
                sharp = float(np.median(sharps)) if sharps else 0.0
                has_motion = nframes > 0 and motion_frames >= max(1, int(nframes * min_frames_motion))
                reasons = []
                if not has_motion:
                    reasons.append("无运动")
                if not (cfg["bmin"] <= bright <= cfg["bmax"]):
                    reasons.append("亮度超界")
                if fps < cfg["min_fps"]:
                    reasons.append("FPS低")
                if noise > cfg["noise_max"]:
                    reasons.append("噪声高")
                valid = not reasons
                score = sharp / (1.0 + 0.05 * max(noise, 0.0)) if valid else -1.0
                row = dict(idx=idx + 1, combo=desc, params=dict(vals), bright=bright, noise=noise,
                           sharp=sharp, fps=fps, jitter=jitter, valid=valid,
                           reason="通过" if valid else "/".join(reasons), score=score,
                           video=vid_name if vid_path else "", frames=nframes)
                rows.append(row)
                self.queue.put(("row", row))
                if valid and score > best_score:
                    best_score = score
                    best = dict(vals)
            if self.stop_event.is_set() and not note:
                note = "已手动停止"
        except Exception as e:
            note = f"异常: {e}"
        self.queue.put(("done", best, dict(base), rows, note))

    def _push(self, frame, text):
        with self.app.lock:
            self.app.latest_frame = frame
            self.app.latest_stats = text

    # ---------- 主线程刷新表格 ----------
    def _drain_queue(self):
        try:
            while True:
                item = self.queue.get_nowait()
                if item[0] == "row":
                    self.add_row(item[1])
                elif item[0] == "done":
                    self.finish(item[1], item[2], item[3], item[4])
        except queue.Empty:
            pass

    def poll(self):
        self._drain_queue()
        try:
            if self.win.winfo_exists():
                self.win.after(100, self.poll)
        except Exception:
            pass

    def add_row(self, row):
        iid = self.tree.insert("", "end", values=(
            row["idx"], row["combo"], f"{row['bright']:.0f}", f"{row['noise']:.1f}",
            f"{row['sharp']:.1f}", f"{row['fps']:.1f}", f"{row['jitter']:.1f}",
            row["reason"], f"{row['score']:.1f}"))
        self.tree.item(iid, tags=("ok",) if row["valid"] else ("bad",))
        self.row_by_idx[row["idx"]] = (iid, row)
        self.tree.see(iid)

    def finish(self, best, base, rows, note):
        self.start_btn.config(state="normal")
        self.stop_btn.config(state="disabled")
        if best is not None:
            self.app.apply_params_ui(best)
            self.app.start_reader()
            # 找到得分最高且通过的组合高亮
            valid = [r for r in rows if r["valid"]]
            if valid:
                top = max(valid, key=lambda r: r["score"])
                self.best_row = top
                rec = self.row_by_idx.get(top["idx"])
                if rec:
                    self.tree.item(rec[0], tags=("best",))
                p = PARAM_BY_KEY
                self.best_var.set(
                    f"最优: {top['combo']}  残影清晰度 {top['sharp']:.1f} 噪声 {top['noise']:.1f} "
                    f"亮度 {top['bright']:.0f} FPS {top['fps']:.1f}（已应用）")
            self.progress_var.set(f"完成 {len(rows)} 组{('，' + note) if note else ''}")
        else:
            # 没有达标组合：恢复原参数，重启取帧线程，保证画面不中断
            self.app.apply_params_ui(base)
            self.app.start_reader()
            self.best_var.set("无达标组合")
            self.progress_var.set(
                f"共测 {len(rows)} 组，没有同时满足亮度/噪声/FPS/有运动的组合"
                f"{('（' + note + '）') if note else ''}；已恢复原参数，可放宽阈值或检查是否摇扇子")
        # 结果落盘
        try:
            os.makedirs(os.path.join(_REPO_ROOT, "output"), exist_ok=True)
            path = os.path.join(_REPO_ROOT, "output",
                                datetime.now().strftime("usb_cam_tune_%Y%m%d_%H%M%S.csv"))
            with open(path, "w", newline="", encoding="utf-8-sig") as f:
                w = csv.writer(f)
                w.writerow(["序号", "参数组合", "亮度", "噪声", "残影清晰度", "FPS", "帧抖动ms", "判定", "得分",
                            "采样帧数", "视频文件"])
                for r in rows:
                    w.writerow([r["idx"], r["combo"], round(r["bright"], 1), round(r["noise"], 2),
                                round(r["sharp"], 2), round(r["fps"], 1), round(r["jitter"], 1),
                                r["reason"], round(r["score"], 2), r.get("frames", 0),
                                r.get("video", "")])
            self.progress_var.set(self.progress_var.get() + f"；已保存 {path}")
            if getattr(self, "vid_dir", ""):
                self.progress_var.set(self.progress_var.get() + f"；视频目录 {self.vid_dir}")
        except Exception:
            pass

    def on_close(self):
        self.stop_event.set()
        self._closing = True
        self.win.after(100, self._try_close)

    def _try_close(self):
        if self.worker is not None and self.worker.is_alive():
            try:
                if self.win.winfo_exists():
                    self.win.after(100, self._try_close)
            except Exception:
                pass
            return
        # 窗口销毁前把 done 消息处理掉，确保取帧线程恢复
        self._drain_queue()
        try:
            self.win.destroy()
        except Exception:
            pass


def selftest():
    cap = open_camera(0, "640x480", "YUY2")
    ok, frame = cap.read()
    if not ok:
        print("no frame")
        return 1
    print(f"opened: {frame.shape[1]}x{frame.shape[0]} {cam_desc(cap)}")
    for key, label, prop, lo, hi in PARAMS:
        print(f"  {label:4s} prop={int(prop):3d} current={cap.get(prop):8.2f} slider=[{lo},{hi}]")
    t0 = time.time()
    n = 0
    last = 0.0
    while time.time() - t0 < 1.5:
        ok, f = cap.read()
        if not ok:
            print("read failed")
            break
        n += 1
        if time.time() - last >= 0.5:
            last = time.time()
            lv, ten, mn = measure(f)
            print(f"  live t={last - t0:.1f}s lapVar={lv:.1f} tenengrad={ten:.1f} mean={mn:.1f}")
    print("avg fps:", round(n / 1.5, 1))
    cap.release()
    return 0


def main():
    if "--selftest" in sys.argv:
        return selftest()
    root = tk.Tk()
    app = App(root)
    if "--autotune" in sys.argv:
        root.after(400, app.open_autotune)
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())