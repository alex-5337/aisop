"""视频抽帧设置对话框。"""

import tkinter as tk
from pathlib import Path
from tkinter import messagebox

from ltcore.media import probe_video, video_frames_dir

from . import theme
from .theme import FONT_B, FONT_H, FONT_S, FONT_TITLE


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
