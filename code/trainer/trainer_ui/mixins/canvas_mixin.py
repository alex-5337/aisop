"""画布显示：缩放适配、重绘标注框与轨迹高亮。

职责边界：仅包含与「画布显示」相关的方法，不持有独立状态，通过 self 共享 App 状态。
"""

from PIL import Image, ImageTk

from .. import theme
from ..theme import FONT_S, class_color


class CanvasMixin:
    """画布显示：缩放适配、重绘标注框与轨迹高亮。"""

    def _schedule_fit(self, _e=None):
        if self._fit_job is not None:
            try:
                self.root.after_cancel(self._fit_job)
            except Exception:
                pass
        self._fit_job = self.root.after(70, self._fit_now)

    def _fit_now(self):
        self._fit_job = None
        self._fit_and_redraw()

    def _fit_and_redraw(self, force=False):
        if self.pil is None:
            self.photo = None
            self._fit_key = None
            self._redraw()
            return
        cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
        iw, ih = self.pil.size
        s = min(cw / iw, ch / ih)
        dw, dh = max(1, int(iw * s)), max(1, int(ih * s))
        ox, oy = (cw - dw) // 2, (ch - dh) // 2
        key = (id(self.pil), ox, oy, dw, dh)
        if not force and key == self._fit_key and self.photo is not None:
            return
        self._fit_key = key
        self.disp = (ox, oy, dw, dh)
        if s < 1:
            im = self.pil.resize((dw, dh), Image.LANCZOS, reducing_gap=2.0)
        else:
            im = self.pil.resize((dw, dh), Image.BICUBIC)
        self.photo = ImageTk.PhotoImage(im)
        self._redraw()

    def _redraw(self):
        c = self.canvas
        c.delete("all")
        if hasattr(self, "box_class_combo"):
            self._refresh_box_class()
        if self.photo is not None:
            ox, oy, dw, dh = self.disp
            c.create_image(ox, oy, anchor="nw", image=self.photo)
        ox, oy, dw, dh = self.disp
        if dw <= 0:
            return
        lw = max(1, self._px(2))
        lw1 = max(1, self._px(1))
        dash = (self._px(4), self._px(3))
        off = self._px(4)
        rad = max(2, self._px(3))
        reveal = self._slide_reveal
        for i, (cls, x, y, w, h) in enumerate(self.boxes):
            if reveal is not None and i >= reveal[1]:
                break  # 幻灯片入场动画：标注框随扫描进度逐个显现
            px, py, pw, ph = ox + x * dw, oy + y * dh, w * dw, h * dh
            color = class_color(cls)
            sel = (i == self.sel_box)
            c.create_rectangle(px, py, px + pw, py + ph, outline=color,
                               width=(lw * 2 if sel else lw))
            if 0 <= cls < len(self.classes):
                label = f"{cls + 1}  {self.classes[cls]}"
            else:
                label = "未指定物料"
            if self.verify:
                label = "标注 · " + label
            c.create_text(px, py - off, anchor="sw", fill=color, font=FONT_S, text=label)
        if self.verify:
            # YOLO11 识别框统一用固定颜色+虚线+加粗，与标注框（物料色实线）一眼区分
            for name, score, (x, y, w, h) in self.verify_boxes:
                px, py, pw, ph = ox + x * dw, oy + y * dh, w * dw, h * dh
                no = self.classes.index(name) + 1 if name in self.classes else None
                vcolor = theme.YOLO
                c.create_rectangle(px, py, px + pw, py + ph, outline=vcolor,
                                   width=lw * 2, dash=dash)
                c.create_text(px, py - off, anchor="sw", fill=vcolor, font=FONT_S,
                              text="YOLO11 · " + (f"{no}  " if no else "")
                                   + f"{name} {score:.2f}")
        for (x, y, w, h) in self.track_hl:
            px, py, pw, ph = ox + x * dw, oy + y * dh, w * dw, h * dh
            c.create_rectangle(px, py, px + pw, py + ph, outline=theme.YELLOW, width=lw, dash=dash)
        if self.verify:
            return
        if self.mode == "select" and 0 <= self.sel_box < len(self.boxes):
            hs = max(3, self._px(4))
            for hx, hy in self._handle_points(self.sel_box):
                c.create_rectangle(hx - hs, hy - hs, hx + hs, hy + hs,
                                   fill=theme.YELLOW, outline="#0a0a0a")
            cx, cy, r = self._badge_geom(self.sel_box)
            c.create_oval(cx - r, cy - r, cx + r, cy + r, fill="#ef4444",
                          outline="#0a0a0a")
            c.create_text(cx, cy, text="×", fill="#ffffff",
                          font=("Microsoft YaHei UI", 9, "bold"))
        if self.drag and self.drag["kind"] == "draw":
            x0, y0, x1, y1 = (self.drag[k] for k in ("x0", "y0", "x1", "y1"))
            px, py = ox + min(x0, x1) * dw, oy + min(y0, y1) * dh
            c.create_rectangle(px, py, px + abs(x1 - x0) * dw, py + abs(y1 - y0) * dh,
                               outline=theme.YELLOW, width=lw1, dash=dash)
        if self.poly:
            pts = [(ox + px * dw, oy + py * dh) for px, py in self.poly]
            hover = None
            if self.poly_hover is not None:
                hover = (ox + self.poly_hover[0] * dw, oy + self.poly_hover[1] * dh)
            if len(pts) >= 2:
                c.create_line(*[v for p in pts for v in p], fill=theme.GREEN, width=lw)
            if len(pts) >= 3:
                c.create_line(pts[-1][0], pts[-1][1], pts[0][0], pts[0][1],
                              fill=theme.YELLOW, width=lw1, dash=dash)
            if hover is not None:
                c.create_line(pts[-1][0], pts[-1][1], hover[0], hover[1],
                              fill=theme.GREEN, width=lw)
                if len(pts) >= 2:
                    c.create_line(hover[0], hover[1], pts[0][0], pts[0][1],
                                  fill=theme.YELLOW, width=lw1, dash=dash)
            for pt in pts:
                c.create_oval(pt[0] - rad, pt[1] - rad, pt[0] + rad, pt[1] + rad,
                              fill=theme.GREEN, outline="#0a0a0a")
