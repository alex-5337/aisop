"""摄像头录像预览画布渲染：主线程复用 PhotoImage 增量绘制画面，
硬件耗时操作期间叠加半透明加载层与旋转指示（纯界面绘制，不持有业务状态）。"""
from __future__ import annotations

from tkinter import font as tkfont

from PIL import Image, ImageTk

from . import theme
from .theme import FONT_B, FONT_S


class PreviewRenderer:
    """预览画布渲染器：仅在新帧序号变化时更新画面，忙碌时显示加载层。"""

    def __init__(self, canvas, size, px):
        self.canvas = canvas
        self.size = size
        self.px = px
        self.photo = None
        self.img_item = None
        self.placeholder = None
        self.last_seq = -1
        self._ov_bg = None
        self._ov_panel = None
        self._ov_arc = None
        self._ov_text = None
        self._ov_state = None
        self._ov_angle = 0

    def show_placeholder(self, text):
        tw, th = self.size
        if self.placeholder is not None:
            self.canvas.itemconfigure(self.placeholder, text=text)
            return
        self.placeholder = self.canvas.create_text(
            tw // 2, th // 2, text=text, fill=theme.DIM, font=FONT_S)

    def render(self, seq, img):
        """有新帧时更新画面：同尺寸复用 PhotoImage 原地 paste，尺寸变化才重建。"""
        if img is None or seq == self.last_seq:
            return
        self.last_seq = seq
        try:
            tw, th = self.size
            nh, nw = img.shape[:2]
            im = Image.fromarray(img)
            photo = self.photo
            if photo is None or photo.width() != nw or photo.height() != nh:
                photo = ImageTk.PhotoImage(im)
                self.photo = photo
                if self.img_item is None:
                    if self.placeholder is not None:
                        self.canvas.delete(self.placeholder)
                        self.placeholder = None
                    self.img_item = self.canvas.create_image(
                        tw // 2, th // 2, image=photo, anchor="center")
                else:
                    self.canvas.itemconfigure(self.img_item, image=photo)
            else:
                photo.paste(im)
        except Exception:
            pass

    def _hide_overlay(self):
        for item in (self._ov_bg, self._ov_panel, self._ov_arc, self._ov_text):
            if item is not None:
                try:
                    self.canvas.delete(item)
                except Exception:
                    pass
        self._ov_bg = self._ov_panel = self._ov_arc = self._ov_text = None
        self._ov_state = None

    def set_overlay(self, text):
        """在预览上叠加半透明加载层与旋转指示；text 为空或尚无画面则隐藏。"""
        if self.img_item is None:
            text = None
        if not text:
            if self._ov_bg is not None:
                self._hide_overlay()
            return
        canvas = self.canvas
        tw, th = self.size
        u = self.px
        if self._ov_bg is None:
            self._ov_bg = canvas.create_rectangle(0, 0, tw, th, fill=theme.DEEP,
                                                   stipple="gray50", outline="",
                                                   tags=("overlay",))
            self._ov_panel = canvas.create_rectangle(0, 0, 0, 0, fill=theme.PANEL,
                                                      outline=theme.BORDER, width=1,
                                                      tags=("overlay",))
            self._ov_arc = canvas.create_arc(0, 0, 0, 0, start=0, extent=260,
                                              style="arc", outline=theme.GREEN,
                                              width=max(2, u(3)), tags=("overlay",))
            self._ov_text = canvas.create_text(tw // 2, th // 2, text=text,
                                                fill=theme.TEXT, font=FONT_B,
                                                tags=("overlay",))
        if text != self._ov_state:
            self._ov_state = text
            canvas.itemconfigure(self._ov_text, text=text)
            text_w = tkfont.Font(font=FONT_B).measure(text)
            spin, gap, pad = u(18), u(10), u(16)
            panel_h = u(44)
            panel_w = min(tw - u(24), text_w + spin + gap + pad * 2)
            cx, cy = tw // 2, th // 2
            x0, y0 = cx - panel_w // 2, cy - panel_h // 2
            canvas.coords(self._ov_panel, x0, y0, x0 + panel_w, y0 + panel_h)
            sx = cx - (text_w + spin + gap) // 2
            canvas.coords(self._ov_arc, sx, cy - spin // 2, sx + spin, cy + spin // 2)
            canvas.coords(self._ov_text, sx + spin + gap, cy)
            canvas.itemconfigure(self._ov_text, anchor="w")
        self._ov_angle = (self._ov_angle - 24) % 360
        canvas.itemconfigure(self._ov_arc, start=self._ov_angle)
