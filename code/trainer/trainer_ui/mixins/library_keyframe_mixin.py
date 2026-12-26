"""图片列表的关键帧选择与标记。"""

import tkinter as tk
from pathlib import Path

from ltcore.media import FRAME_PRESETS
from ..video_frame_dialog import VideoFrameDialog


class LibraryKeyframeMixin:
    def _keyframe_set(self):
        """当前生效的关键帧集合（自动选帧 + 手动★覆盖）。"""
        if not self.images:
            return set()
        if self.project_root is None:
            return set(self.images)
        try:
            return set(self.projects.keyframes_for_project(
                self.project_root, list(self.images),
                thr=self.llm_cfg.get("keyframe_thr")))
        except Exception:
            return set(self.images)

    def _refresh_keyframe_label(self):
        lbl = getattr(self, "ai_anchor_label", None)
        if lbl is None:
            return
        try:
            if getattr(self, "_ai_view_mode", lambda: "keyframes")() == "all":
                lbl.configure(
                    text=f"AI 看图：全部帧交给 AI（{len(self.images)} 张）\n"
                         "（逐帧找框，不抽关键帧、不做本地补框）")
            else:
                n = len(self._keyframe_set())
                lbl.configure(
                    text=f"AI 只看关键帧：{n}/{len(self.images)} 张\n"
                         "（左侧「自动」切换密度，行首 ★ 手动标记；\n"
                         "其余非关键帧由本地跟踪自动补框）")
        except tk.TclError:
            pass

    def toggle_keyframe(self, idx=None):
        """手动标记/取消关键帧（写入项目关键帧覆盖记录，立即刷新列表）。"""
        if self.project_root is None:
            self.log("仅项目模式支持关键帧标记")
            return
        if not self.images:
            self.log("请先导入图片，再标记关键帧")
            return
        if idx is None:
            idx = self.cur
        if not (0 <= idx < len(self.images)):
            return
        p = self.images[idx]
        try:
            rel = str(Path(p).relative_to(Path(self.project_root) / "images"))
        except ValueError:
            self.log("该图片不在项目图片目录内，无法标记关键帧")
            return
        keys = self._keyframe_set()
        new_flag = p not in keys
        self.projects.set_keyframe_override(self.project_root, rel, new_flag)
        self.log(f"{'已设为关键帧 ★' if new_flag else '已取消关键帧 ☆'}：{self._img_display_name(p)}")
        self._refresh_list()
        self._refresh_keyframe_label()

    def toggle_selected_keyframe(self):
        """星形按钮：切换选中图片的关键帧；未选中时切换当前图。"""
        sel = list(self.img_list.curselection()) if hasattr(self, "img_list") else []
        if len(sel) == 1:
            self.toggle_keyframe(sel[0])
        else:
            self.toggle_keyframe(self.cur)

    def auto_keyframes(self):
        """在确认档位后重选关键帧，取消不动原有星标。"""
        if self.project_root is None:
            self.log("仅项目模式支持自动选关键帧")
            return
        if not self.images:
            self.log("请先导入图片，再自动选择关键帧")
            return
        try:
            density = VideoFrameDialog.pick_density(self.root, self)
            if density is None:
                return
            picked = self.projects.smart_keyframes_for_project(
                self.project_root, list(self.images), thr=self.llm_cfg.get("keyframe_thr"),
                density=density)
        except Exception as e:
            self.log(f"自动选关键帧失败：{e}")
            return
        self.log(f"{FRAME_PRESETS[density].title}档选出关键帧 {len(picked)}/{len(self.images)} 张"
                 "（可在行首 ★ 手动增删）")
        self._refresh_list()
