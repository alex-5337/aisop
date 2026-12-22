"""模态对话框：目录选择（带图片预览）、视频抽帧设置、项目管理、标注版本管理。"""

import os
import re
import time
import tkinter as tk
from PIL import Image, ImageTk
from ltcore.config import IMG_EXTS
from ltcore.media import probe_video, video_frames_dir
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from . import theme
from .runtime import preferred_start_dir
from .theme import FONT_B, FONT_H, FONT_S, FONT_TITLE
from .widgets import DarkCheck


class DirPickerDialog(tk.Toplevel):
    """自定义目录选择框：左侧浏览目录，右侧实时预览当前目录下的所有图片，便于判断。"""

    MAX_PREVIEW = 120

    @classmethod
    def pick(cls, parent, app, initial_dir=None, title="选择图片目录"):
        dlg = cls(parent, app, initial_dir, title)
        parent.wait_window(dlg)
        return dlg.result

    def __init__(self, parent, app, initial_dir=None, title="选择图片目录"):
        super().__init__(parent)
        self.app = app
        self.px = app._px
        px = self.px
        self.result = None
        self.cwd = None
        self._thumbs = []
        self._dir_paths = []
        self._preview_w = px(680)
        self.title(title)
        self.configure(bg=theme.BG)
        self.withdraw()
        self.transient(parent)

        top = tk.Frame(self, bg=theme.PANEL, highlightbackground=theme.BORDER, highlightthickness=1)
        top.pack(fill="x", padx=px(12), pady=(px(12), px(8)))
        tk.Label(top, text=title, bg=theme.PANEL, fg=theme.TEXT,
                 font=FONT_H).pack(side="left", padx=px(12), pady=px(8))
        app._btn(top, "转到", self._goto_typed).pack(side="right", padx=(px(6), px(12)),
                                                    pady=px(6))
        self.path_var = tk.StringVar()
        self.path_entry = tk.Entry(top, textvariable=self.path_var, bg=theme.FIELD, fg=theme.TEXT,
                                   insertbackground=theme.TEXT, bd=0, relief="flat",
                                   highlightthickness=1, highlightbackground=theme.BORDER,
                                   highlightcolor=theme.GREEN, font=FONT_S)
        self.path_entry.pack(side="right", fill="x", expand=True, padx=px(4),
                             pady=px(8), ipady=px(4))
        self.path_entry.bind("<Return>", lambda e: (self._goto_typed(), "break")[1])
        tk.Label(top, text="路径", bg=theme.PANEL, fg=theme.DIM, font=FONT_S).pack(
            side="right", padx=(px(6), px(4)))

        body = tk.Frame(self, bg=theme.BG)
        body.pack(fill="both", expand=True, padx=px(12))
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)

        left = tk.Frame(body, bg=theme.PANEL, width=px(230), highlightbackground=theme.BORDER,
                        highlightthickness=1)
        left.grid(row=0, column=0, sticky="ns", padx=(0, px(8)))
        left.grid_propagate(False)
        left.rowconfigure(1, weight=1)
        left.columnconfigure(0, weight=1)
        drives = tk.Frame(left, bg=theme.PANEL)
        drives.grid(row=0, column=0, sticky="ew", padx=px(8), pady=px(8))
        for d in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            if os.path.exists(f"{d}:\\"):
                app._btn(drives, d + ":", lambda dd=d: self.set_dir(dd + ":\\")).pack(
                    side="left", padx=(0, px(4)))
        self.dir_list = tk.Listbox(left, bg=theme.FIELD, fg=theme.TEXT, font=FONT_S, bd=0,
                                   highlightthickness=0, selectbackground=theme.GREEN_DIM,
                                   selectforeground=theme.GREEN, activestyle="none",
                                   exportselection=False)
        self.dir_list.grid(row=1, column=0, sticky="nsew", padx=px(8), pady=(0, px(8)))
        self.dir_list.bind("<<ListboxSelect>>", self._on_dir_select)

        right = tk.Frame(body, bg=theme.PANEL, highlightbackground=theme.BORDER, highlightthickness=1)
        right.grid(row=0, column=1, sticky="nsew")
        right.rowconfigure(1, weight=1)
        right.columnconfigure(0, weight=1)
        head = tk.Frame(right, bg=theme.PANEL)
        head.grid(row=0, column=0, sticky="ew", padx=px(12), pady=(px(10), px(4)))
        self.count_label = tk.Label(head, text="", bg=theme.PANEL, fg=theme.TEXT, font=FONT_H, anchor="w")
        self.count_label.pack(side="left")
        tk.Label(head, text="点击左侧目录切换，下方显示该目录下的所有图片", bg=theme.PANEL, fg=theme.DIM,
                 font=FONT_S).pack(side="right")
        wrap = tk.Frame(right, bg=theme.DEEP)
        wrap.grid(row=1, column=0, sticky="nsew", padx=px(12), pady=(0, px(12)))
        wrap.rowconfigure(0, weight=1)
        wrap.columnconfigure(0, weight=1)
        self.preview = tk.Canvas(wrap, bg=theme.DEEP, highlightthickness=0, bd=0)
        self.preview.grid(row=0, column=0, sticky="nsew")
        sb = ttk.Scrollbar(wrap, style="Slim.Vertical.TScrollbar", command=self.preview.yview)
        sb.grid(row=0, column=1, sticky="ns")
        self.preview.configure(yscrollcommand=sb.set)
        self.preview.bind("<MouseWheel>",
                          lambda e: self.preview.yview_scroll(int(-e.delta / 120), "units"))

        bottom = tk.Frame(self, bg=theme.BG)
        bottom.pack(fill="x", padx=px(12), pady=px(12))
        app._btn(bottom, "选择当前目录", self._choose, green=True).pack(side="right")
        app._btn(bottom, "取消", self._cancel).pack(side="right", padx=(0, px(8)))
        self.bind("<Escape>", lambda e: self._cancel())

        w, h = px(980), px(640)
        self.update_idletasks()
        pw, ph = max(parent.winfo_width(), 1), max(parent.winfo_height(), 1)
        x = max(0, parent.winfo_rootx() + (pw - w) // 2)
        y = max(0, parent.winfo_rooty() + (ph - h) // 2)
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        x = min(x, max(0, sw - w))
        y = min(y, max(0, sh - h))
        self.geometry(f"{w}x{h}+{x}+{y}")
        self.minsize(px(820), px(540))

        start = None
        if initial_dir and Path(initial_dir).is_dir():
            start = Path(initial_dir)
        else:
            start = preferred_start_dir()
        self.set_dir(start)
        self.deiconify()
        self.grab_set()
        self.focus_set()
        self.protocol("WM_DELETE_WINDOW", self._cancel)

    def _on_dir_select(self, _e=None):
        sel = self.dir_list.curselection()
        if not sel:
            return
        i = sel[0]
        if 0 <= i < len(self._dir_paths):
            self.set_dir(self._dir_paths[i])

    def _goto_typed(self):
        s = self.path_var.get().strip().strip('"')
        if not s:
            return
        try:
            s = os.path.expandvars(os.path.expanduser(s))
            p = Path(s)
            if p.is_file():
                p = p.parent
            if p.is_dir():
                self.set_dir(p)
                return
        except Exception:
            pass
        messagebox.showwarning("目录不存在", f"找不到目录：\n{s}", parent=self)
        self.path_var.set(str(self.cwd) if self.cwd else "")
        self.path_entry.focus_set()
        self.path_entry.select_range(0, "end")

    def set_dir(self, d):
        p = Path(d)
        if not p.is_dir():
            return
        self.cwd = p
        self.path_var.set(str(p))
        self.dir_list.delete(0, "end")
        self._dir_paths = []
        if p.parent != p:
            self._dir_paths.append(p.parent)
            self.dir_list.insert("end", "..  上一级")
        try:
            subs = sorted((x for x in p.iterdir() if x.is_dir()),
                          key=lambda x: x.name.lower())
        except OSError:
            subs = []
        for s in subs:
            self._dir_paths.append(s)
            self.dir_list.insert("end", "    " + s.name)
        self._load_preview(p)

    def _load_preview(self, p):
        self._thumbs = []
        self.preview.delete("all")
        px = self.px
        try:
            files = sorted(x for x in p.iterdir()
                           if x.is_file() and x.suffix.lower() in IMG_EXTS)
        except OSError:
            files = []
        n = len(files)
        self.count_label.configure(text=f"共 {n} 张图片")
        if n == 0:
            self.preview.configure(scrollregion=(0, 0, 1, 1))
            self.preview.create_text(px(8), px(12), anchor="nw", fill=theme.DIM, font=FONT_S,
                                     text="该目录下没有图片")
            return
        cell_w, cell_h = px(152), px(132)
        thumb_w, thumb_h = px(132), px(96)
        pad = px(8)
        cols = max(1, (self._preview_w - pad * 2) // cell_w)
        shown = files[:self.MAX_PREVIEW]
        for i, fp in enumerate(shown):
            r, c = divmod(i, cols)
            cx = pad + c * cell_w
            cy = pad + r * cell_h
            try:
                im = Image.open(fp).convert("RGB")
                im.thumbnail((thumb_w, thumb_h), Image.LANCZOS)
                ph = ImageTk.PhotoImage(im)
                self._thumbs.append(ph)
                self.preview.create_image(cx + cell_w // 2, cy + thumb_h // 2, image=ph)
            except Exception:
                self.preview.create_text(cx + cell_w // 2, cy + thumb_h // 2,
                                         text="无法预览", fill=theme.DIM, font=FONT_S)
            name = fp.name
            if len(name) > 18:
                name = name[:8] + "…" + name[-8:]
            self.preview.create_text(cx + cell_w // 2, cy + thumb_h + px(6), anchor="n",
                                     text=name, fill=theme.DIM, font=FONT_S)
        rows = (len(shown) + cols - 1) // cols
        height = rows * cell_h + pad * 2
        self.preview.configure(scrollregion=(0, 0, self._preview_w, max(height, px(240))))
        if n > self.MAX_PREVIEW:
            self.count_label.configure(text=f"共 {n} 张图片（仅预览前 {self.MAX_PREVIEW} 张）")

    def _choose(self):
        if self.cwd is not None:
            self.result = str(self.cwd)
        self.destroy()

    def _cancel(self):
        self.result = None
        self.destroy()


class VideoFrameDialog(tk.Toplevel):
    """选择视频后设置抽帧频率：每秒 N 帧 / 每 N 秒 1 帧 / 逐帧。"""

    @classmethod
    def pick(cls, parent, app, video_path, project_root):
        info = probe_video(video_path)
        if info is None:
            messagebox.showerror("无法读取视频",
                                 "打不开该视频文件，请确认格式为 mp4 / avi / mov / mkv 等常见格式。",
                                 parent=parent)
            return None
        dlg = cls(parent, app, video_path, info, project_root)
        parent.wait_window(dlg)
        return dlg.result

    def __init__(self, parent, app, video_path, info, project_root):
        super().__init__(parent)
        video_path = Path(video_path)
        self.px = app._px
        px = self.px
        self.result = None
        self.video = video_path
        self.info = info
        self.dest = video_frames_dir(video_path, project_root)
        self.title("选择视频抽帧方式（推荐全部帧）")
        self.configure(bg=theme.BG)
        self.transient(parent)
        self.resizable(False, False)

        fps = info["fps"]
        total = info["total"]
        dur = f"{int(total / fps) // 60:02d}:{int(total / fps) % 60:02d}" if fps > 0 and total > 0 else "未知"
        tk.Label(self, text=video_path.name, bg=theme.BG, fg=theme.TEXT, font=FONT_TITLE).pack(
            anchor="w", padx=px(18), pady=(px(14), px(2)))
        meta = f"{info['w']}×{info['h']}   ·   {fps:.2f} fps   ·   总帧数 {total}   ·   时长 {dur}"
        tk.Label(self, text=meta, bg=theme.BG, fg=theme.DIM, font=FONT_S).pack(anchor="w", padx=px(18))

        card = tk.Frame(self, bg=theme.PANEL, highlightbackground=theme.BORDER, highlightthickness=1)
        card.pack(fill="x", padx=px(18), pady=(px(12), px(8)))
        tk.Label(card, text="抽取方式", bg=theme.PANEL, fg=theme.TEXT,
                 font=FONT_H).pack(anchor="w", padx=px(12), pady=(px(10), px(6)))
        # 默认「全部帧（逐帧，不抽帧）」：自动标注要跨帧把同一件物品串起来、再铺回每一帧，
        # 抽帧会跳帧，移动中的物品容易断链/漏标，因此推荐全帧；等间隔抽帧保留给做预览/小样本时用。
        self.mode_var = tk.IntVar(value=3)
        self.fps_var = tk.StringVar(value="1")
        self.sec_var = tk.StringVar(value="1")
        r3 = tk.Frame(card, bg=theme.PANEL)
        r3.pack(fill="x", padx=px(12), pady=px(3))
        tk.Radiobutton(r3, text="全部帧（逐帧，不抽帧，推荐）", variable=self.mode_var, value=3,
                       bg=theme.PANEL, fg=theme.TEXT, activebackground=theme.PANEL, activeforeground=theme.TEXT,
                       selectcolor=theme.FIELD, highlightthickness=0, bd=0, font=FONT_S,
                       command=self._update).pack(side="left")
        tk.Label(r3, text="（自动标注需要连续帧串物品，跳帧会影响效果）", bg=theme.PANEL, fg=theme.DIM,
                 font=FONT_S).pack(side="left", padx=px(8))
        r1 = tk.Frame(card, bg=theme.PANEL)
        r1.pack(fill="x", padx=px(12), pady=px(3))
        tk.Radiobutton(r1, text="每秒抽取", variable=self.mode_var, value=1,
                       bg=theme.PANEL, fg=theme.TEXT, activebackground=theme.PANEL, activeforeground=theme.TEXT,
                       selectcolor=theme.FIELD, highlightthickness=0, bd=0, font=FONT_S,
                       command=self._update).pack(side="left")
        self.fps_entry = tk.Entry(r1, textvariable=self.fps_var, width=6, justify="center",
                                  bg=theme.FIELD, fg=theme.TEXT, insertbackground=theme.TEXT, bd=0,
                                  relief="flat", highlightthickness=1,
                                  highlightbackground=theme.BORDER, highlightcolor=theme.GREEN,
                                  font=FONT_S)
        self.fps_entry.pack(side="left", padx=px(6))
        self.fps_entry.bind("<KeyRelease>", lambda e: self._pick(1))
        self.fps_entry.bind("<FocusIn>", lambda e: self._pick(1))
        tk.Label(r1, text="帧", bg=theme.PANEL, fg=theme.DIM, font=FONT_S).pack(side="left")
        tk.Label(r1, text="（1 = 每秒 1 帧，可填小数）", bg=theme.PANEL, fg=theme.DIM,
                 font=FONT_S).pack(side="left", padx=px(8))
        r2 = tk.Frame(card, bg=theme.PANEL)
        r2.pack(fill="x", padx=px(12), pady=(px(3), px(10)))
        tk.Radiobutton(r2, text="每隔", variable=self.mode_var, value=2,
                       bg=theme.PANEL, fg=theme.TEXT, activebackground=theme.PANEL, activeforeground=theme.TEXT,
                       selectcolor=theme.FIELD, highlightthickness=0, bd=0, font=FONT_S,
                       command=self._update).pack(side="left")
        self.sec_entry = tk.Entry(r2, textvariable=self.sec_var, width=6, justify="center",
                                  bg=theme.FIELD, fg=theme.TEXT, insertbackground=theme.TEXT, bd=0,
                                  relief="flat", highlightthickness=1,
                                  highlightbackground=theme.BORDER, highlightcolor=theme.GREEN,
                                  font=FONT_S)
        self.sec_entry.pack(side="left", padx=px(6))
        self.sec_entry.bind("<KeyRelease>", lambda e: self._pick(2))
        self.sec_entry.bind("<FocusIn>", lambda e: self._pick(2))
        tk.Label(r2, text="秒抽取 1 帧", bg=theme.PANEL, fg=theme.DIM, font=FONT_S).pack(side="left")

        self.est_label = tk.Label(self, text="", bg=theme.BG, fg=theme.GREEN, font=FONT_B, anchor="w")
        self.est_label.pack(fill="x", padx=px(18), pady=(px(4), px(2)))
        out_txt = str(self.dest)
        tk.Label(self, text="输出目录：" + out_txt, bg=theme.BG, fg=theme.DIM, font=FONT_S,
                 anchor="w", justify="left", wraplength=px(560)).pack(fill="x", padx=px(18))

        bottom = tk.Frame(self, bg=theme.BG)
        bottom.pack(fill="x", padx=px(18), pady=px(14))
        app._btn(bottom, "开始抽取", self._ok, green=True).pack(side="right")
        app._btn(bottom, "取消", self._cancel).pack(side="right", padx=(0, px(8)))

        self.bind("<Escape>", lambda e: self._cancel())
        self.bind("<Return>", lambda e: self._ok())

        self.update_idletasks()
        w = max(px(620), self.winfo_reqwidth())
        h = self.winfo_reqheight()
        pw, ph = max(parent.winfo_width(), 1), max(parent.winfo_height(), 1)
        x = max(0, parent.winfo_rootx() + (pw - w) // 2)
        y = max(0, parent.winfo_rooty() + (ph - h) // 2)
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        x = min(x, max(0, sw - w))
        y = min(y, max(0, sh - h))
        self.geometry(f"{w}x{h}+{x}+{y}")
        self._update()
        self.grab_set()
        self.focus_set()
        self.protocol("WM_DELETE_WINDOW", self._cancel)

    def _pick(self, v):
        if self.mode_var.get() != v:
            self.mode_var.set(v)
            self._update()

    def _params(self):
        """返回 (step, desc)；输入非法返回 None。"""
        fps, total = self.info["fps"], self.info["total"]
        mode = self.mode_var.get()
        # 智能抽帧已停用（注释保留）：
        # if mode == 0:
        #     return 0, "智能抽帧（变化驱动 + 稳定态优先）"
        if mode == 0:
            mode = 1  # 兼容旧值：不再提供智能抽帧，回退为每秒抽取
        try:
            if mode == 1:
                v = float(self.fps_var.get())
                if v <= 0:
                    raise ValueError
                step = max(1, int(round(fps / v))) if fps > 0 else 1
                desc = f"每秒抽 {v:g} 帧"
            elif mode == 2:
                sec = float(self.sec_var.get())
                if sec <= 0:
                    raise ValueError
                step = max(1, int(round(fps * sec))) if fps > 0 else 1
                desc = f"每 {sec:g} 秒抽 1 帧"
            else:
                step = 1
                desc = "全部帧（逐帧）"
        except ValueError:
            return None
        return step, desc

    def _update(self):
        p = self._params()
        if p is None:
            self.est_label.configure(text="请输入大于 0 的数字", fg=theme.YELLOW)
            return
        step, desc = p
        fps, total = self.info["fps"], self.info["total"]
        # 智能抽帧已停用（注释保留）：
        # if step == 0:
        #     self.est_label.configure(
        #         text="将扫描全部帧，只保留每个稳定状态最清晰的一帧（数量随内容变化）",
        #         fg=GREEN)
        #     return
        if fps <= 0:
            self.est_label.configure(text="无法读取视频帧率，将按逐帧抽取", fg=theme.YELLOW)
            return
        est = (total + step - 1) // step if total > 0 else 0
        real = fps / step
        if step > 1:
            txt = (f"预计抽取约 {est} 帧（约 {real:.2f} 帧/秒）——抽帧会跳帧，跨帧串物品和漏标检查会变差，"
                   "建议选「全部帧」")
            self.est_label.configure(text=txt, fg=theme.YELLOW)
            return
        txt = f"将抽取全部 {total} 帧（{real:.2f} 帧/秒，全帧不跳帧）"
        self.est_label.configure(text=txt, fg=theme.YELLOW if est > 1000 else theme.GREEN)

    def _ok(self):
        p = self._params()
        if p is None:
            messagebox.showwarning("频率无效", "请输入大于 0 的数字。", parent=self)
            return
        step, desc = p
        self.result = {"step": step, "desc": desc, "dest": str(self.dest),
                       "fps": float(self.info.get("fps", 0) or 0)}
        self.destroy()

    def _cancel(self):
        self.result = None
        self.destroy()


class ProjectDialog(tk.Toplevel):
    """项目管理：列出 output/projects 下已有项目，支持新增、选择打开、重命名、删除。"""

    @classmethod
    def open(cls, parent, app):
        dlg = cls(parent, app)
        parent.wait_window(dlg)
        return dlg.result

    def __init__(self, parent, app):
        super().__init__(parent)
        self.app = app
        self.px = app._px
        px = self.px
        self.result = None
        self.root_dir = self.app.paths.projects_root
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.title("项目管理")
        self.configure(bg=theme.BG)
        self.transient(parent)
        self.resizable(False, False)

        tk.Label(self, text="项目管理", bg=theme.BG, fg=theme.TEXT, font=FONT_H).pack(
            anchor="w", padx=px(16), pady=(px(14), px(2)))
        tk.Label(self, text=f"项目根目录：{self.root_dir}", bg=theme.BG, fg=theme.DIM, font=FONT_S,
                 wraplength=px(440), justify="left").pack(anchor="w", padx=px(16))

        nrow = tk.Frame(self, bg=theme.PANEL, highlightbackground=theme.BORDER, highlightthickness=1)
        nrow.pack(fill="x", padx=px(16), pady=(px(12), px(8)))
        tk.Label(nrow, text="新建项目", bg=theme.PANEL, fg=theme.TEXT, font=FONT_H).pack(
            anchor="w", padx=px(12), pady=(px(8), px(4)))
        r = tk.Frame(nrow, bg=theme.PANEL)
        r.pack(fill="x", padx=px(12), pady=(0, px(8)))
        self.name_var = tk.StringVar(value="")
        self.name_entry = tk.Entry(r, textvariable=self.name_var, bg=theme.FIELD, fg=theme.TEXT,
                                   insertbackground=theme.TEXT, bd=0, relief="flat",
                                   highlightthickness=1, highlightbackground=theme.BORDER,
                                   highlightcolor=theme.GREEN, font=FONT_S)
        self.name_entry.pack(side="left", fill="x", expand=True, ipady=px(4))
        self.name_entry.bind("<Return>", lambda e: self._create())
        app._btn(r, "创建并打开", self._create, green=True).pack(side="left", padx=(px(6), 0))
        tk.Label(nrow, text="项目以 8 位 UUID 区分（作为文件夹名），项目名可重复，仅作显示用途。",
                 bg=theme.PANEL, fg=theme.DIM, font=FONT_S).pack(anchor="w", padx=px(12), pady=(0, px(8)))

        lrow = tk.Frame(self, bg=theme.PANEL, highlightbackground=theme.BORDER, highlightthickness=1)
        lrow.pack(fill="both", expand=True, padx=px(16), pady=(0, px(10)))
        head = tk.Frame(lrow, bg=theme.PANEL)
        head.pack(fill="x", padx=px(12), pady=(px(8), px(4)))
        tk.Label(head, text="已有项目", bg=theme.PANEL, fg=theme.TEXT, font=FONT_H).pack(side="left")
        self.show_archived = tk.BooleanVar(value=False)
        DarkCheck(head, text="显示已归档", variable=self.show_archived,
                  command=self._refresh, padx=px(8), pady=px(2)).pack(
            side="left", padx=(px(10), 0))
        self.count_label = tk.Label(head, text="", bg=theme.PANEL, fg=theme.DIM, font=FONT_S)
        self.count_label.pack(side="right")
        lf = tk.Frame(lrow, bg=theme.FIELD)
        lf.pack(fill="both", expand=True, padx=px(12), pady=(0, px(10)))
        sb = ttk.Scrollbar(lf, style="Slim.Vertical.TScrollbar")
        sb.pack(side="right", fill="y")
        self.listbox = tk.Listbox(lf, bg=theme.FIELD, fg=theme.TEXT, font=FONT_S, bd=0,
                                  highlightthickness=0, selectbackground=theme.GREEN_DIM,
                                  selectforeground=theme.GREEN, activestyle="none",
                                  exportselection=False, height=8, yscrollcommand=sb.set)
        self.listbox.pack(side="left", fill="both", expand=True)
        sb.config(command=self.listbox.yview)
        self.listbox.bind("<Double-Button-1>", lambda e: self._open_selected())
        ops = tk.Frame(lrow, bg=theme.PANEL)
        ops.pack(fill="x", padx=px(12), pady=(0, px(4)))
        app._btn(ops, "重命名", self._rename_selected,
                 style="Small.TButton").pack(side="left")
        app._btn(ops, "归档", self._archive_selected,
                 style="Small.TButton").pack(side="left", padx=(px(6), 0))
        app._btn(ops, "恢复归档", self._restore_selected,
                 style="Small.TButton").pack(side="left", padx=(px(6), 0))
        app._btn(ops, "删除项目", self._delete_selected,
                 style="Small.TButton").pack(side="left", padx=(px(6), 0))
        tk.Label(lrow, text="归档移入 _archive 可随时恢复；删除会移除全部图片、标注和训练产物",
                 bg=theme.PANEL, fg=theme.DIM, font=FONT_S).pack(anchor="w", padx=px(12), pady=(0, px(8)))
        self._paths = []
        self._archived = []
        self._names = []
        self._refresh()

        bottom = tk.Frame(self, bg=theme.BG)
        bottom.pack(fill="x", padx=px(16), pady=px(12))
        app._btn(bottom, "打开选中项目", self._open_selected, green=True).pack(side="right")
        app._btn(bottom, "取消", self._cancel).pack(side="right", padx=(0, px(8)))
        self.bind("<Escape>", lambda e: self._cancel())

        self.update_idletasks()
        w = max(px(500), self.winfo_reqwidth())
        h = self.winfo_reqheight()
        pw, ph = max(parent.winfo_width(), 1), max(parent.winfo_height(), 1)
        x = max(0, parent.winfo_rootx() + (pw - w) // 2)
        y = max(0, parent.winfo_rooty() + (ph - h) // 2)
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        x = min(x, max(0, sw - w))
        y = min(y, max(0, sh - h))
        self.geometry(f"{w}x{h}+{x}+{y}")
        self.grab_set()
        self.focus_set()
        self.name_entry.focus_set()
        self.protocol("WM_DELETE_WINDOW", self._cancel)

    def _refresh(self):
        self.listbox.delete(0, "end")
        self._paths = []
        self._archived = []
        self._names = []
        self.app.sync_projects()
        rows = self.app.projects.list_projects()
        shown = 0
        for r in rows:
            if r["archived"] and not self.show_archived.get():
                continue
            p = r["path"]
            self._paths.append(p)
            self._archived.append(r["archived"])
            self._names.append(r["name"])
            txt = f"{r['name']}（{p.name}）" + \
                  (f"    创建于 {r['created']}" if r["created"] else "")
            if r["archived"]:
                txt = "［已归档］" + txt + \
                      (f"    归档于 {r['archived_at']}" if r["archived_at"] else "")
            self.listbox.insert("end", txt)
            if r["archived"]:
                self.listbox.itemconfigure(shown, foreground=theme.DIM)
            shown += 1
        total = len(rows)
        arc_n = sum(1 for r in rows if r["archived"])
        self.count_label.configure(text=f"{total - arc_n} 个项目" +
                                        (f"，{arc_n} 个已归档" if arc_n else ""))
        if self._paths:
            self.listbox.selection_set(0)

    def _create(self):
        name = self.name_var.get().strip()
        if not name:
            messagebox.showwarning("请输入项目名称", "请先填写新项目名称。", parent=self)
            self.name_entry.focus_set()
            return
        try:
            d = self.app.create_project(name)  # 项目名可重复，内部以 UUID 区分
        except Exception as e:
            messagebox.showerror("创建失败", f"创建项目失败：{e}", parent=self)
            return
        self.result = d
        self.destroy()

    def _open_selected(self):
        sel = self.listbox.curselection()
        if not sel:
            messagebox.showinfo("未选择项目", "请先在列表中选择一个项目。", parent=self)
            return
        if self._archived[sel[0]]:
            messagebox.showinfo("项目已归档", "请先「恢复归档」后再打开该项目。", parent=self)
            return
        p = self._paths[sel[0]]
        try:
            self.app.load_directory(p)
        except Exception as e:
            messagebox.showerror("打开失败", f"打开项目失败：{e}", parent=self)
            return
        self.result = p
        self.destroy()

    def _selected_path(self):
        sel = self.listbox.curselection()
        if not sel:
            messagebox.showinfo("未选择项目", "请先在列表中选择一个项目。", parent=self)
            return None
        return self._paths[sel[0]]

    def _selected_archived(self):
        sel = self.listbox.curselection()
        return bool(sel) and self._archived[sel[0]]

    def _archive_selected(self):
        p = self._selected_path()
        if p is None:
            return
        if self._selected_archived():
            messagebox.showinfo("已归档", "该项目已在归档中。", parent=self)
            return
        try:
            self.app.archive_project(p)
        except Exception as e:
            messagebox.showerror("归档失败", f"归档项目失败：{e}", parent=self)
            return
        self._refresh()

    def _restore_selected(self):
        p = self._selected_path()
        if p is None:
            return
        if not self._selected_archived():
            messagebox.showinfo("未归档", "该项目未归档，无需恢复。", parent=self)
            return
        try:
            self.app.restore_project(p.name)
        except Exception as e:
            messagebox.showerror("恢复失败", f"恢复归档失败：{e}", parent=self)
            return
        self._refresh()

    def _ask_name(self, title, initial=""):
        """小型名称输入对话框，返回输入的名称或 None。"""
        px = self.px
        win = tk.Toplevel(self)
        win.title(title)
        win.configure(bg=theme.PANEL)
        win.transient(self)
        win.resizable(False, False)
        result = {"name": None}
        tk.Label(win, text=title, bg=theme.PANEL, fg=theme.TEXT, font=FONT_H).pack(
            anchor="w", padx=px(16), pady=(px(12), px(6)))
        var = tk.StringVar(value=initial)
        entry = tk.Entry(win, textvariable=var, width=32, bg=theme.FIELD, fg=theme.TEXT,
                         insertbackground=theme.TEXT, bd=0, relief="flat", highlightthickness=1,
                         highlightbackground=theme.BORDER, highlightcolor=theme.GREEN, font=FONT_S)
        entry.pack(fill="x", padx=px(16), ipady=px(4))

        def ok():
            result["name"] = var.get().strip()
            win.destroy()

        entry.bind("<Return>", lambda e: ok())
        row = tk.Frame(win, bg=theme.PANEL)
        row.pack(fill="x", padx=px(16), pady=px(12))
        self.app._btn(row, "确定", ok, green=True).pack(side="right")
        self.app._btn(row, "取消", win.destroy).pack(side="right", padx=(0, px(8)))
        win.bind("<Escape>", lambda e: win.destroy())
        win.update_idletasks()
        w = max(px(340), win.winfo_reqwidth())
        h = win.winfo_reqheight()
        x = max(0, self.winfo_rootx() + (self.winfo_width() - w) // 2)
        y = max(0, self.winfo_rooty() + (self.winfo_height() - h) // 2)
        win.geometry(f"{w}x{h}+{x}+{y}")
        win.grab_set()
        entry.focus_set()
        entry.select_range(0, "end")
        win.protocol("WM_DELETE_WINDOW", win.destroy)
        self.wait_window(win)
        return result["name"] or None

    def _rename_selected(self):
        p = self._selected_path()
        if p is None:
            return
        old_name = self._names[self.listbox.curselection()[0]]
        name = self._ask_name("重命名项目", old_name)
        if not name or name == old_name:
            return
        try:
            self.app.rename_project(p, name)
        except Exception as e:
            messagebox.showerror("重命名失败", f"重命名项目失败：{e}", parent=self)
            return
        self._refresh()

    def _delete_selected(self):
        p = self._selected_path()
        if p is None:
            return
        current = (self.app.project_root is not None
                   and Path(self.app.project_root) == p)
        tip = "该项目当前已打开，删除后将回到未选择项目状态。\n" if current else ""
        disp = self._names[self.listbox.curselection()[0]]
        if not messagebox.askyesno(
                "删除项目",
                f"{tip}确定永久删除项目「{disp}」（{p.name}）？\n"
                f"项目内全部图片、标注和训练产物都会被删除，不可恢复。\n{p}",
                parent=self):
            return
        try:
            self.app.delete_project(p)
        except Exception as e:
            messagebox.showerror("删除失败", f"删除项目失败：{e}", parent=self)
            return
        self._refresh()

    def _cancel(self):
        self.result = None
        self.destroy()


class VersionDialog(tk.Toplevel):
    """标注版本管理：存当前为快照、导出标准 YOLO 数据集、恢复、重命名、删除。"""

    @classmethod
    def open(cls, parent, app):
        dlg = cls(parent, app)
        parent.wait_window(dlg)

    def __init__(self, parent, app):
        super().__init__(parent)
        self.app = app
        self.px = app._px
        px = self.px
        self.project = app.project_root
        self.title("标注版本管理")
        self.configure(bg=theme.BG)
        self.transient(parent)
        self.resizable(False, False)
        tk.Label(self, text="标注版本管理", bg=theme.BG, fg=theme.TEXT, font=FONT_H).pack(
            anchor="w", padx=px(16), pady=(px(14), px(2)))
        tk.Label(self, text="版本是项目标注的不可变快照（标注+物料清单）；训练完成后会自动生成含模型的版本，"
                            "可下载该版本的 ONNX 模型，也可导出标准 YOLO 数据集。",
                 bg=theme.BG, fg=theme.DIM, font=FONT_S, wraplength=px(520), justify="left").pack(
            anchor="w", padx=px(16))

        nrow = tk.Frame(self, bg=theme.PANEL, highlightbackground=theme.BORDER, highlightthickness=1)
        nrow.pack(fill="x", padx=px(16), pady=(px(12), px(8)))
        r = tk.Frame(nrow, bg=theme.PANEL)
        r.pack(fill="x", padx=px(12), pady=px(8))
        app._btn(r, "存当前为新版本", self._save_current, green=True).pack(side="left")
        tk.Label(r, text="把当前全部标注与物料清单固化为快照", bg=theme.PANEL, fg=theme.DIM,
                 font=FONT_S).pack(side="left", padx=(px(8), 0))

        lrow = tk.Frame(self, bg=theme.PANEL, highlightbackground=theme.BORDER, highlightthickness=1)
        lrow.pack(fill="both", expand=True, padx=px(16), pady=(0, px(10)))
        head = tk.Frame(lrow, bg=theme.PANEL)
        head.pack(fill="x", padx=px(12), pady=(px(8), px(4)))
        tk.Label(head, text="已有版本", bg=theme.PANEL, fg=theme.TEXT, font=FONT_H).pack(side="left")
        self.count_label = tk.Label(head, text="", bg=theme.PANEL, fg=theme.DIM, font=FONT_S)
        self.count_label.pack(side="right")
        lf = tk.Frame(lrow, bg=theme.FIELD)
        lf.pack(fill="both", expand=True, padx=px(12), pady=(0, px(10)))
        sb = ttk.Scrollbar(lf, style="Slim.Vertical.TScrollbar")
        sb.pack(side="right", fill="y")
        self.listbox = tk.Listbox(lf, bg=theme.FIELD, fg=theme.TEXT, font=FONT_S, bd=0,
                                  highlightthickness=0, selectbackground=theme.GREEN_DIM,
                                  selectforeground=theme.GREEN, activestyle="none",
                                  exportselection=False, height=8, yscrollcommand=sb.set)
        self.listbox.pack(side="left", fill="both", expand=True)
        sb.config(command=self.listbox.yview)
        ops = tk.Frame(lrow, bg=theme.PANEL)
        ops.pack(fill="x", padx=px(12), pady=(0, px(2)))
        app._btn(ops, "导出完整数据集", self._export_full,
                 style="Small.TButton").pack(side="left")
        app._btn(ops, "仅导出标注", self._export_labels,
                 style="Small.TButton").pack(side="left", padx=(px(6), 0))
        self.dl_btn = app._btn(ops, "下载模型", self._download_model,
                               style="Small.TButton")
        self.dl_btn.pack(side="left", padx=(px(6), 0))
        self.dl_btn.configure(state="disabled")
        app._btn(ops, "恢复此版本", self._restore,
                 style="Small.TButton").pack(side="left", padx=(px(6), 0))
        ops2 = tk.Frame(lrow, bg=theme.PANEL)
        ops2.pack(fill="x", padx=px(12), pady=(0, px(4)))
        app._btn(ops2, "重命名", self._rename,
                 style="Small.TButton").pack(side="left")
        app._btn(ops2, "删除", self._delete,
                 style="Small.TButton").pack(side="left", padx=(px(6), 0))
        self.model_status = tk.Label(lrow, text="选中版本后显示模型状态（有模型 / 无模型）",
                                     bg=theme.PANEL, fg=theme.DIM, font=FONT_S, anchor="w",
                                     wraplength=px(540), justify="left")
        self.model_status.pack(fill="x", padx=px(12), pady=(0, px(2)))
        tk.Label(lrow, text="训练完成的版本带 ONNX 模型，可点「下载模型」保存；恢复会覆盖当前标注"
                            "（恢复前自动备份当前状态）。",
                 bg=theme.PANEL, fg=theme.DIM, font=FONT_S).pack(anchor="w", padx=px(12), pady=(0, px(8)))
        self.listbox.bind("<<ListboxSelect>>", self._on_select_version)
        self._vids = []
        self._refresh()

        bottom = tk.Frame(self, bg=theme.BG)
        bottom.pack(fill="x", padx=px(16), pady=px(12))
        app._btn(bottom, "关闭", self.destroy).pack(side="right")
        self.bind("<Escape>", lambda e: self.destroy())
        self.update_idletasks()
        w = max(px(520), self.winfo_reqwidth())
        h = self.winfo_reqheight()
        pw, ph = max(parent.winfo_width(), 1), max(parent.winfo_height(), 1)
        x = max(0, parent.winfo_rootx() + (pw - w) // 2)
        y = max(0, parent.winfo_rooty() + (ph - h) // 2)
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        self.geometry(f"{w}x{h}+{min(x, max(0, sw - w))}+{min(y, max(0, sh - h))}")
        self.grab_set()
        self.focus_set()

    def _ask(self, title, prompt, initial=""):
        """深色主题输入框（替代系统浅色 simpledialog），返回字符串或 None。"""
        px = self.px
        win = tk.Toplevel(self)
        win.title(title)
        win.configure(bg=theme.BG)
        win.transient(self)
        win.resizable(False, False)
        tk.Label(win, text=prompt, bg=theme.BG, fg=theme.TEXT, font=FONT_S).pack(
            anchor="w", padx=px(16), pady=(px(14), px(6)))
        var = tk.StringVar(value=initial)
        e = tk.Entry(win, textvariable=var, bg=theme.FIELD, fg=theme.TEXT, insertbackground=theme.TEXT,
                     bd=0, relief="flat", highlightthickness=1,
                     highlightbackground=theme.BORDER, highlightcolor=theme.GREEN, font=FONT_S)
        e.pack(fill="x", padx=px(16), ipady=px(4))
        row = tk.Frame(win, bg=theme.BG)
        row.pack(fill="x", padx=px(16), pady=px(12))
        result = {"v": None}

        def ok():
            result["v"] = var.get()
            win.destroy()

        self.app._btn(row, "确定", ok, green=True).pack(side="right")
        self.app._btn(row, "取消", win.destroy).pack(side="right", padx=(0, px(8)))
        e.bind("<Return>", lambda ev: ok())
        win.bind("<Escape>", lambda ev: win.destroy())
        win.update_idletasks()
        w = max(px(360), win.winfo_reqwidth())
        h = win.winfo_reqheight()
        x = max(0, self.winfo_rootx() + (self.winfo_width() - w) // 2)
        y = max(0, self.winfo_rooty() + (self.winfo_height() - h) // 2)
        win.geometry(f"{w}x{h}+{x}+{y}")
        win.grab_set()
        e.focus_set()
        e.select_range(0, "end")
        self.wait_window(win)
        return result["v"]

    def _refresh(self):
        self.listbox.delete(0, "end")
        rows = self.app.projects.list_versions(self.project)
        self._vids = [r["id"] for r in rows]
        self._versions = {r["id"]: r for r in rows}
        for r in rows:
            mtxt = "有模型" if r.get("model_path") else "无模型"
            self.listbox.insert("end", f"v{r['id']}  {r['name']}  ·  "
                                f"{r['image_count']}图/{r['box_count']}框/{r['class_count']}类"
                                f"  ·  {mtxt}")
        self.count_label.configure(text=f"共 {len(rows)} 个版本")
        self._on_select_version()

    def _on_select_version(self, _e=None):
        """选中版本时提示该版本有没有模型，并联动「下载模型」按钮可用状态。"""
        sel = self.listbox.curselection()
        row = None
        if sel:
            vid = self._vids[sel[0]]
            row = getattr(self, "_versions", {}).get(vid)
        if row is None:
            self.model_status.configure(text="选中版本后显示模型状态（有模型 / 无模型）", fg=theme.DIM)
            if hasattr(self, "dl_btn"):
                self.dl_btn.configure(state="disabled")
            return
        has_model = bool(row.get("model_path"))
        if hasattr(self, "dl_btn"):
            self.dl_btn.configure(state="normal" if has_model else "disabled")
        note = f" ｜ 备注：{row['note']}" if row.get("note") else ""
        if has_model:
            self.model_status.configure(
                text=f"v{row['id']}：有模型（{Path(row['model_path']).name}），可点「下载模型」保存"
                     + note,
                fg=theme.GREEN)
        else:
            self.model_status.configure(
                text=f"v{row['id']}：无模型（仅标注与物料清单快照，不能下载模型）" + note, fg=theme.DIM)

    def _selected_vid(self):
        sel = self.listbox.curselection()
        if not sel:
            messagebox.showwarning("未选择版本", "请先在列表中选中一个版本。", parent=self)
            return None
        return self._vids[sel[0]]

    def _busy_guard(self):
        if self.app._ai_busy:
            messagebox.showwarning("AI 任务进行中", "请等待 AI 标注完成后再操作版本。", parent=self)
            return True
        return False

    def _save_current(self):
        if self._busy_guard():
            return
        if not self.app.images:
            messagebox.showwarning("无图片", "当前项目没有图片，无需保存版本。", parent=self)
            return
        name = self._ask("新版本", "版本名称：", time.strftime("版本 %Y-%m-%d %H:%M"))
        if not name:
            return
        note = self._ask("新版本", "备注（可空）：") or ""
        vid = self.app.projects.create_version(self.project, self.app.images,
                                               self.app.classes, self.app.material_descs,
                                               name.strip(), note.strip())
        self.app.log(f"已保存标注版本 v{vid}：{name.strip()}")
        self._refresh()

    def _export(self, include_images):
        vid = self._selected_vid()
        if vid is None:
            return
        rows = self.app.projects.list_versions(self.project)
        name = next((r["name"] for r in rows if r["id"] == vid), f"version_{vid}")
        dest = filedialog.asksaveasfilename(parent=self, title="导出 YOLO 数据集",
                                            defaultextension=".zip", initialfile=f"{name}.zip",
                                            filetypes=[("ZIP 压缩包", "*.zip")])
        if not dest:
            return
        try:
            res = self.app.projects.export_version(self.project, vid, dest,
                                                   include_images=include_images)
        except Exception as e:
            messagebox.showerror("导出失败", str(e), parent=self)
            return
        mode = "完整数据集" if include_images else "仅标注"
        msg = f"已导出{mode}：{dest}\n标注 {res['labels']} 个"
        if include_images:
            msg += f"，图片 {res['exported']} 张"
            if res["missing"]:
                msg += f"（{res['missing']} 张图已不存在，跳过）"
        self.app.log(msg.replace("\n", " "))
        messagebox.showinfo("导出完成", msg, parent=self)

    def _export_full(self):
        self._export(True)

    def _export_labels(self):
        self._export(False)

    def _download_model(self):
        """下载选中版本归档的 ONNX 模型到用户指定位置。"""
        vid = self._selected_vid()
        if vid is None:
            return
        src = self.app.projects.get_version_model(self.project, vid)
        if src is None:
            messagebox.showwarning(
                "该版本无模型",
                f"版本 v{vid} 没有关联模型。\n只有训练完成后自动生成的版本（列表标「有模型」）带模型。",
                parent=self)
            return
        rows = self.app.projects.list_versions(self.project)
        row = next((r for r in rows if r["id"] == vid), None)
        safe = re.sub(r'[\\/:*?"<>|]+', "_", (row["name"] if row else "")).strip()
        init_name = f"{safe or f'version_{vid}'}.onnx"
        dest = filedialog.asksaveasfilename(parent=self, title="下载该版本的模型",
                                            defaultextension=".onnx", initialfile=init_name,
                                            filetypes=[("ONNX 模型", "*.onnx")])
        if not dest:
            return
        try:
            self.app.projects.export_version_model(self.project, vid, dest)
        except Exception as e:
            messagebox.showerror("下载失败", str(e), parent=self)
            return
        self.app.log(f"已下载版本 v{vid} 的模型：{dest}")
        messagebox.showinfo("下载完成", f"已保存该版本的模型：\n{dest}", parent=self)

    def _restore(self):
        vid = self._selected_vid()
        if vid is None or self._busy_guard():
            return
        if not messagebox.askyesno("恢复版本",
                                   f"用版本 v{vid} 覆盖当前标注与物料清单？\n恢复前会自动备份当前状态。",
                                   parent=self):
            return
        self.app.projects.create_version(self.project, self.app.images, self.app.classes,
                                         self.app.material_descs,
                                         time.strftime("恢复前备份 %H:%M:%S"), "自动备份")
        try:
            classes, descs = self.app.projects.restore_version(self.project, vid)
        except Exception as e:
            messagebox.showerror("恢复失败", str(e), parent=self)
            return
        self.app.classes = classes
        self.app.material_descs = descs
        self.app.load_directory(self.project)
        model = self.app.projects.get_version_model(self.project, vid)
        if model is not None:
            self.app.onnx_path = str(model)
            self.app._vmodel.clear()
            self.app._refresh_verify_bar()
            self.app.log(f"已恢复版本 v{vid} 关联模型：{model.name}")
        self.app.log(f"已恢复标注版本 v{vid}（{len(classes)} 类物料）")
        self._refresh()

    def _rename(self):
        vid = self._selected_vid()
        if vid is None:
            return
        name = self._ask("重命名版本", "版本名称：")
        if not name:
            return
        note = self._ask("重命名版本", "备注（可空）：") or ""
        self.app.projects.rename_version(self.project, vid, name.strip(), note.strip())
        self._refresh()

    def _delete(self):
        vid = self._selected_vid()
        if vid is None or self._busy_guard():
            return
        if not messagebox.askyesno("删除版本", f"删除版本 v{vid}？此操作不可撤销。", parent=self):
            return
        self.app.projects.delete_version(self.project, vid)
        self.app.log(f"已删除标注版本 v{vid}")
        self._refresh()
