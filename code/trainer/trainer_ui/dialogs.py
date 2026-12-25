"""目录选择与模态对话框公共入口。"""

import os
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

from PIL import Image, ImageTk
from ltcore.config import IMG_EXTS

from . import theme
from .project_dialog import ProjectDialog
from .runtime import preferred_start_dir
from .theme import FONT_H, FONT_S
from .version_dialog import VersionDialog
from .video_frame_dialog import VideoFrameDialog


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
