"""视频导入与已有图片的三档选帧窗口。"""

import tkinter as tk
from pathlib import Path
from tkinter import messagebox

from ltcore.media import (
    DEFAULT_DENSITY, FRAME_PRESETS, MIN_CLASS_FRAMES, MIN_LABELED_FRAMES,
    probe_video, sample_count, sample_coverage, sample_fps, video_frames_dir,
)

from . import theme
from .theme import FONT_B, FONT_S, FONT_TITLE


class VideoFrameDialog(tk.Toplevel):
    """导入时预估保存帧数，重选时预览关键帧数。"""

    @classmethod
    def pick(cls, parent, app, video_path, project_root):
        info = probe_video(video_path)
        if info is None:
            messagebox.showerror("无法读取视频", "请检查视频是否可播放或改用常见视频格式。", parent=parent)
            return None
        dlg = cls(parent, app, video_path, info, project_root)
        parent.wait_window(dlg)
        return dlg.result

    @classmethod
    def pick_density(cls, parent, app):
        dlg = cls(parent, app)
        if dlg.winfo_exists():
            parent.wait_window(dlg)
        return dlg.result

    def __init__(self, parent, app, video_path=None, info=None, project_root=None):
        super().__init__(parent)
        self.result = None
        self.info = info
        self.app = app
        self.density = DEFAULT_DENSITY
        self.preview = {}
        self.buttons = {}
        px = app._px
        self.title("视频抽帧" if info else "自动选择关键帧")
        self.configure(bg=theme.BG)
        self.transient(parent)
        self.resizable(False, False)
        if info:
            self.dest = video_frames_dir(video_path, project_root)
            title = Path(video_path).name
            fps, total = info["fps"], info["total"]
            duration = int(total / fps) if fps > 0 and total > 0 else 0
            meta = f"{info['w']} × {info['h']}"
            if fps > 0:
                meta += f"    ·    {fps:g} 帧/秒"
            if total > 0:
                meta += f"    ·    共 {total} 帧"
            if duration:
                meta += f"    ·    {duration // 60:02d}:{duration % 60:02d}"
            note = f"保存到 {self.dest}"
        else:
            title = "自动选择关键帧"
            meta = f"当前 {len(app.images)} 张图片，已选 {len(app._keyframe_set())} 张关键帧"
            note = "应用后将替换本项目原有的全部星标。图片与标注保持不变。"
            modes = app.project_store.video_modes(Path(app.project_root).name)
            current = {modes.get(p.parent.name, DEFAULT_DENSITY) for p in app.images
                       if p.parent.parent.name == "video"}
            if len(current) == 1:
                mode = current.pop()
                if mode in FRAME_PRESETS:
                    self.density = mode
        if app.llm_cfg.get("ai_view_mode") == "all":
            note += "\n当前设置为全部帧交给 AI，星标不限制 AI 看图数量。"

        tk.Label(self, text=title, bg=theme.BG, fg=theme.TEXT, font=FONT_TITLE,
                 wraplength=px(500), justify="left").pack(anchor="w", padx=px(18), pady=(px(16), px(4)))
        tk.Label(self, text=meta, bg=theme.BG, fg=theme.DIM, font=FONT_S).pack(anchor="w", padx=px(18))
        card = tk.Frame(self, bg=theme.PANEL, highlightbackground=theme.BORDER, highlightthickness=1)
        card.pack(fill="x", padx=px(18), pady=px(14))
        row = tk.Frame(card, bg=theme.PANEL)
        row.pack(fill="x", padx=px(10), pady=(px(12), px(6)))
        for mode, preset in FRAME_PRESETS.items():
            btn = app._btn(row, preset.title, lambda m=mode: self._pick(m), style="Mode.TButton")
            btn.pack(side="left", expand=True, fill="x", padx=px(3))
            self.buttons[mode] = btn
        self.estimate = tk.Label(card, bg=theme.PANEL, fg=theme.GREEN, font=FONT_B, anchor="w")
        self.estimate.pack(fill="x", padx=px(14), pady=(px(6), px(4)))
        self.hint = tk.Label(card, bg=theme.PANEL, fg=theme.TEXT, font=FONT_S, anchor="w", height=3,
                             wraplength=px(480), justify="left")
        self.hint.pack(fill="x", padx=px(14), pady=(0, px(14)))
        tk.Label(self, text=note, bg=theme.BG, fg=theme.DIM, font=FONT_S, wraplength=px(500),
                 anchor="w", justify="left").pack(fill="x", padx=px(18))
        bottom = tk.Frame(self, bg=theme.BG)
        bottom.pack(fill="x", padx=px(18), pady=px(16))
        app._btn(bottom, "开始抽取" if info else "应用", self._ok, green=True).pack(side="right")
        app._btn(bottom, "取消", self.destroy).pack(side="right", padx=(0, px(8)))
        self.bind("<Escape>", lambda e: self.destroy())
        self.bind("<Return>", lambda e: self._ok())
        self._pick(self.density)
        if not self.winfo_exists():
            return
        self.update_idletasks()
        w, h = max(px(540), self.winfo_reqwidth()), self.winfo_reqheight()
        x = parent.winfo_rootx() + (parent.winfo_width() - w) // 2
        y = parent.winfo_rooty() + (parent.winfo_height() - h) // 2
        self.geometry(f"{w}x{h}+{max(0, min(x, self.winfo_screenwidth() - w))}"
                      f"+{max(0, min(y, self.winfo_screenheight() - h))}")
        self.grab_set()
        self.focus_set()

    def _pick(self, mode):
        preset = FRAME_PRESETS[mode]
        if self.info:
            fps, total = self.info["fps"], self.info["total"]
            rate = sample_fps(fps, mode, total)
            size = sample_count(total, fps, mode)
            pace = "逐帧保留" if rate == fps or not rate else f"每秒约 {rate:.2f} 帧"
            self.desc = f"{preset.title}档 · {pace}"
            text = f"{pace}，预计保存 {size} 张" if size else f"{pace}，总帧数未知"
            detail = f"优先选满 {preset.candidates} 张清晰候选，变化较多时加选。"
            if 0 < size < preset.candidates:
                detail = f"原片仅 {size} 张，已逐帧保留，建议补拍不同角度或动作。"
        else:
            if mode not in self.preview:
                app = self.app
                try:
                    picked = app.projects.preview_keyframes(
                        app.project_root, list(app.images), density=mode, thr=app.llm_cfg.get("keyframe_thr"))
                except Exception as e:
                    messagebox.showerror("选帧预览失败", str(e), parent=self)
                    self.destroy()
                    return
                total, short = sample_coverage(app.project_root, picked, app.classes)
                self.preview[mode] = len(picked), total, len(short)
            size, total, short = self.preview[mode]
            text = f"将选中 {size} / {len(self.app.images)} 张关键帧"
            if not total:
                detail = "尚无有效标注，完成标注后才能核对每类样本量。"
            else:
                detail = f"有效标注 {total} 张（建议至少 {MIN_LABELED_FRAMES} 张）"
                detail += f"，{short} 类不足 {MIN_CLASS_FRAMES} 张。" if short else "，各类样本量达标。"
        self.density = mode
        for name, btn in self.buttons.items():
            btn.configure(style="ModeOn.TButton" if name == mode else "Mode.TButton")
        self.estimate.configure(text=text)
        self.hint.configure(text=f"每 {preset.gap} 张至少选 1 张关键帧，保留视频首尾和变化帧。\n{detail}")

    def _ok(self):
        if self.info:
            self.result = {"density": self.density, "desc": self.desc, "dest": str(self.dest),
                           "fps": self.info["fps"]}
        else:
            self.result = self.density
        self.destroy()
