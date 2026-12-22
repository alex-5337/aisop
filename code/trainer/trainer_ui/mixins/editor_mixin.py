"""画布标注：框/多边形编辑、选中与改类、撤销、标签保存。

职责边界：仅包含与「画布标注」相关的方法，不持有独立状态，通过 self 共享 App 状态。
"""

import re
import tkinter as tk
from ltcore.llm_v2 import archive_manual_crops
from ltcore.media import write_label_file

from .. import theme


class EditorMixin:
    """画布标注：框/多边形编辑、选中与改类、撤销、标签保存。"""

    def set_mode(self, m):
        self.mode = m
        self.drag = None
        self.poly = []
        self.poly_hover = None
        if m != "select":
            # 绘制模式不显示/不响应旧框的移动缩放手柄，避免挡住在已有框内部画堆叠框
            self.sel_box = -1
        self._set_icon_btn(self.mode_select_btn,
                           style="ModeOn.TButton" if m == "select" else "Mode.TButton")
        self._set_icon_btn(self.mode_poly_btn,
                           style="ModeOn.TButton" if m == "poly" else "Mode.TButton")
        self._set_icon_btn(self.mode_box_btn,
                           style="ModeOn.TButton" if m == "box" else "Mode.TButton")
        self.hint.configure(text={
            "select": "选择模式：点框选中，拖动移动，拖角缩放，×/Delete 删除，可在「选中框物料」改物料；画新框请切到「矩形框/闭合线」",
            "poly": "闭合线：左键逐点加（可在已有框内部/重叠处画堆叠框），双击/右键/点起点闭合；移动/缩放请切回「选择」",
            "box": "矩形框：左键拖拽绘制（可在已有框内部/重叠处画堆叠框）；画完填「选中框物料」；移动/缩放请切回「选择」",
        }.get(m, ""))
        try:
            self.canvas.configure(cursor="arrow" if m == "select" else self._pen_cursor)
        except tk.TclError:
            pass
        self._redraw()

    def _ensure_class(self):
        # 允许先画框后填物料：无物料时画框记为未指定（cls=-1），画后再指定/新建物料
        return True

    def _norm(self, x, y):
        ox, oy, dw, dh = self.disp
        if dw <= 0 or dh <= 0:
            return None
        nx, ny = (x - ox) / dw, (y - oy) / dh
        if not (0 <= nx <= 1 and 0 <= ny <= 1):
            return None
        return nx, ny

    def _norm_clamped(self, x, y):
        ox, oy, dw, dh = self.disp
        if dw <= 0 or dh <= 0:
            return None
        return max(0.0, min(1.0, (x - ox) / dw)), max(0.0, min(1.0, (y - oy) / dh))

    def _handle_points(self, i):
        """选中框的 8 个缩放手柄（画布坐标）：0左上 1上 2右上 3右 4右下 5下 6左下 7左。"""
        c, x, y, w, h = self.boxes[i]
        ox, oy, dw, dh = self.disp
        l, t = ox + x * dw, oy + y * dh
        r, b = ox + (x + w) * dw, oy + (y + h) * dh
        mx, my = (l + r) / 2.0, (t + b) / 2.0
        return [(l, t), (mx, t), (r, t), (r, my), (r, b), (mx, b), (l, b), (l, my)]

    def _badge_geom(self, i):
        """选中框右上角的 × 删除按钮：(cx, cy, r) 画布坐标。"""
        pts = self._handle_points(i)
        return pts[2][0], pts[2][1], max(6, self._px(8))

    def _hit_handle(self, ex, ey):
        if not (0 <= self.sel_box < len(self.boxes)):
            return None
        tol = max(5, self._px(7))
        for hi, (hx, hy) in enumerate(self._handle_points(self.sel_box)):
            if abs(ex - hx) <= tol and abs(ey - hy) <= tol:
                return hi
        return None

    def _hit_badge(self, ex, ey):
        if not (0 <= self.sel_box < len(self.boxes)):
            return False
        cx, cy, r = self._badge_geom(self.sel_box)
        return (ex - cx) ** 2 + (ey - cy) ** 2 <= (r + 3) ** 2

    def _hit_box(self, n):
        for i in range(len(self.boxes) - 1, -1, -1):
            c, x, y, w, h = self.boxes[i]
            if x <= n[0] <= x + w and y <= n[1] <= y + h:
                return i
        return -1

    def _push_undo(self, snapshot=None):
        snap = snapshot if snapshot is not None else [list(b) for b in self.boxes]
        self._undo.append(snap)
        if len(self._undo) > 60:
            self._undo.pop(0)

    def undo(self):
        if isinstance(self.root.focus_get(), tk.Entry):
            return
        if not self._undo:
            self.log("没有可撤销的标注操作")
            return
        self.boxes = [list(b) for b in self._undo.pop()]
        self.sel_box = -1
        self.drag = None
        self.poly = []
        self.poly_hover = None
        self.dirty = True
        self._redraw()
        self._refresh_status()
        self.log("已撤销上一步标注操作")

    def _update_cursor(self, x, y):
        if self.mode in ("box", "poly"):
            # 绘制模式：画布上用笔形光标，不显示移动/缩放手柄光标（允许在任何位置起笔）
            n = self._norm(x, y)
            cur = self._pen_cursor if n is not None else "arrow"
        elif self._hit_badge(x, y):
            cur = "hand2"
        else:
            hi = self._hit_handle(x, y)
            if hi is not None:
                cur = ["size_nw_se", "size_ns", "size_ne_sw", "size_we",
                       "size_nw_se", "size_ns", "size_ne_sw", "size_we"][hi]
            else:
                n = self._norm(x, y)
                over_box = n is not None and self._hit_box(n) >= 0
                cur = "fleur" if over_box else "arrow"
        try:
            self.canvas.configure(cursor=cur)
        except tk.TclError:
            pass

    def _mouse_down(self, e):
        if self.verify or self.pil is None:
            return
        # 进行中的闭合线：继续加点 / 点回起点闭合
        if self.mode == "poly" and self.poly:
            n = self._norm(e.x, e.y)
            if n is None:
                return
            ox, oy, dw, dh = self.disp
            lx, ly = self.poly[-1]
            if abs(n[0] - lx) * dw <= 2 and abs(n[1] - ly) * dh <= 2:
                return
            fx, fy = self.poly[0]
            if len(self.poly) >= 3 and abs(n[0] - fx) * dw <= 10 and abs(n[1] - fy) * dh <= 10:
                self._poly_close()
                return
            self.poly.append(n)
            self.poly_hover = n
            self._redraw()
            self._refresh_status()
            return
        n = self._norm(e.x, e.y)
        # 0) 绘制模式：优先画新框，可在已有框内部/重叠处画堆叠框（不选中/移动/缩放旧框）
        if self.mode in ("box", "poly"):
            if n is None:
                self.sel_box = -1
                self._redraw()
                return
            if not self._ensure_class():
                self._redraw()
                return
            if self.mode == "poly":
                if not self.poly:
                    self.sel_box = -1
                self.poly.append(n)
                self.poly_hover = n
                self._redraw()
                self._refresh_status()
            else:
                self.sel_box = -1
                self.drag = {"kind": "draw", "x0": n[0], "y0": n[1], "x1": n[0], "y1": n[1]}
            return
        # 以下为选择模式：可操作已有框（删除/缩放/选中移动）
        # 1) 点中选中框右上角 × → 删除
        if self._hit_badge(e.x, e.y):
            self.delete_box()
            return
        # 2) 拖拽选中框的 8 个缩放手柄 → 缩放
        hi = self._hit_handle(e.x, e.y)
        if hi is not None:
            self.drag = {"kind": "resize", "handle": hi, "started": False,
                         "box": list(self.boxes[self.sel_box]),
                         "before": [list(b) for b in self.boxes]}
            return
        if n is None:
            self.sel_box = -1
            self._redraw()
            return
        # 3) 点已有框：选中并可拖动
        hit = self._hit_box(n)
        if hit >= 0:
            self.sel_box = hit
            c, x, y, w, h = self.boxes[hit]
            self.drag = {"kind": "move", "dx": n[0] - x, "dy": n[1] - y,
                         "started": False, "before": [list(b) for b in self.boxes]}
            self._redraw()
            return
        # 选择模式空白处：只取消选中，不画新框
        self.sel_box = -1
        self._redraw()

    def _mouse_move(self, e):
        if self.mode == "poly" and self.poly:
            self.poly_hover = self._norm_clamped(e.x, e.y)
            self._redraw()
            return
        if not self.drag:
            self._update_cursor(e.x, e.y)
            return
        n = self._norm_clamped(e.x, e.y)
        if n is None:
            return
        kind = self.drag["kind"]
        if kind == "draw":
            self.drag["x1"], self.drag["y1"] = n[0], n[1]
        elif kind == "resize":
            if not self.drag["started"]:
                self.drag["started"] = True
                self._push_undo(self.drag["before"])
            x0, y0, w0, h0 = self.drag["box"][1], self.drag["box"][2], self.drag["box"][3], self.drag["box"][4]
            l, t, r, b = x0, y0, x0 + w0, y0 + h0
            hi = self.drag["handle"]
            if hi in (0, 6, 7):
                l = n[0]
            elif hi in (2, 3, 4):
                r = n[0]
            if hi in (0, 1, 2):
                t = n[1]
            elif hi in (4, 5, 6):
                b = n[1]
            if r - l < 0.005:
                if hi in (0, 6, 7):
                    l = r - 0.005
                else:
                    r = l + 0.005
            if b - t < 0.005:
                if hi in (0, 1, 2):
                    t = b - 0.005
                else:
                    b = t + 0.005
            l, r = max(0.0, min(1.0, l)), max(0.0, min(1.0, r))
            t, b = max(0.0, min(1.0, t)), max(0.0, min(1.0, b))
            bx = self.boxes[self.sel_box]
            bx[1], bx[2], bx[3], bx[4] = l, t, max(0.005, r - l), max(0.005, b - t)
            self.dirty = True
        else:  # move
            if not self.drag["started"]:
                self.drag["started"] = True
                self._push_undo(self.drag["before"])
            b = self.boxes[self.sel_box]
            b[1] = max(0.0, min(1.0 - b[3], n[0] - self.drag["dx"]))
            b[2] = max(0.0, min(1.0 - b[4], n[1] - self.drag["dy"]))
            self.dirty = True
        self._redraw()

    def _mouse_up(self, _e):
        if not self.drag:
            return
        unassigned = False
        if self.drag["kind"] == "draw":
            x0, y0 = self.drag["x0"], self.drag["y0"]
            x1, y1 = self.drag["x1"], self.drag["y1"]
            x, y = min(x0, x1), min(y0, y1)
            w, h = abs(x1 - x0), abs(y1 - y0)
            if w > 0.005 and h > 0.005:
                self._push_undo()
                cls = self.sel_class if self.classes else -1
                self.boxes.append([cls, x, y, w, h])
                self.sel_box = len(self.boxes) - 1
                self.dirty = True
                unassigned = cls < 0
        self.drag = None
        self._redraw()
        self._refresh_status()
        if unassigned:
            self._focus_box_class()

    def _poly_close(self, _e=None):
        if self.mode != "poly" or not self.poly:
            return
        if len(self.poly) < 3:
            self.log("闭合线至少需要 3 个顶点")
            return
        xs = [p[0] for p in self.poly]
        ys = [p[1] for p in self.poly]
        x, y = min(xs), min(ys)
        w, h = max(xs) - x, max(ys) - y
        unassigned = False
        if w > 0.005 and h > 0.005:
            self._push_undo()
            cls = self.sel_class if self.classes else -1
            self.boxes.append([cls, x, y, w, h])
            self.sel_box = len(self.boxes) - 1
            self.dirty = True
            unassigned = cls < 0
        self.poly = []
        self.poly_hover = None
        self._redraw()
        self._refresh_status()
        if unassigned:
            self._focus_box_class()

    def _poly_undo(self, _e=None):
        if isinstance(self.root.focus_get(), tk.Entry):
            return
        if self.poly:
            self.poly.pop()
            if not self.poly:
                self.poly_hover = None
            self._redraw()
            self._refresh_status()

    def _cancel(self):
        if self.poly:
            self.poly = []
            self.poly_hover = None
            self._redraw()
            return
        self.drag = None
        self.sel_box = -1
        self._redraw()

    def delete_box(self):
        if 0 <= self.sel_box < len(self.boxes):
            self._push_undo()
            self.boxes.pop(self.sel_box)
            self.sel_box = -1
            self.dirty = True
            self._redraw()
            self._refresh_status()

    def _class_display(self, i):
        """物料在列表/下拉/画布上的统一显示：编号 + 名称。"""
        if 0 <= i < len(self.classes):
            return f"{i + 1}  {self.classes[i]}"
        return ""

    def _class_display_values(self):
        return [self._class_display(i) for i in range(len(self.classes))]

    def _resolve_class_input(self, raw):
        """把「编号  名称」显示串、纯编号或物料名解析为物料清单中的名称；新名称原样返回。"""
        s = (raw or "").strip()
        if not s:
            return ""
        for i, c in enumerate(self.classes):
            if s == self._class_display(i):
                return c
        if s in self.classes:
            return s
        m = re.match(r"^(\d+)\s+(.+)$", s)
        if m:
            idx = int(m.group(1)) - 1
            if 0 <= idx < len(self.classes) and m.group(2).strip() == self.classes[idx]:
                return self.classes[idx]
        if s.isdigit():
            idx = int(s) - 1
            if 0 <= idx < len(self.classes):
                return self.classes[idx]
        return s

    def _refresh_box_class(self):
        """同步「选中框物料」下拉框：选中框时启用并显示其类别（带编号），否则禁用。"""
        active = not self.verify and 0 <= self.sel_box < len(self.boxes)
        cls = self.boxes[self.sel_box][0] if active else None
        sig = (self.sel_box, tuple(self.classes), cls, self.verify)
        if getattr(self, "_box_class_sig", None) == sig:
            return
        self._box_class_sig = sig
        self.box_class_combo.configure(values=self._class_display_values())
        if cls is not None:
            self.box_class_combo.set_value(
                self._class_display(cls) if 0 <= cls < len(self.classes) else "")
            self.box_class_combo.configure(state="normal")  # 可下拉选，也可输入编号/名称筛选或新建
            if hasattr(self, "box_bar"):
                self.box_bar.configure(highlightbackground=theme.GREEN)
                self.box_class_hint.configure(text=f"已选中 #{self.sel_box + 1}", fg=theme.GREEN)
        else:
            self.box_class_combo.set_value("")
            self.box_class_combo.configure(state="disabled")
            if hasattr(self, "box_bar"):
                self.box_bar.configure(highlightbackground=theme.BORDER)
                self.box_class_hint.configure(text="先选中标注框", fg=theme.DIM)

    def _focus_box_class(self):
        """画完未指定框后把焦点交给「选中框物料」，便于立即填写物料名。"""
        self.box_class_combo.focus_set()
        self.box_class_combo.selection_range(0, "end")
        self.box_class_combo.icursor("end")

    def _select_box_class_text(self):
        """点进输入框时全选现有文本，直接输入即可替换成搜索关键词。"""
        try:
            if self.box_class_combo.cget("state") == "normal":
                self.box_class_combo.entry.selection_range(0, "end")
                self.box_class_combo.entry.icursor("end")
        except tk.TclError:
            pass

    def _commit_box_class(self, _e=None, keep_focus=False):
        """提交「选中框物料」：选现有物料或输入新名（自动新建），赋给选中框并即时保存。
        回车/点选提交后焦点移回画布，避免焦点留在输入框里继续打字误改物料。"""
        if self.verify or not (0 <= self.sel_box < len(self.boxes)):
            return
        name = self._resolve_class_input(self.box_class_var.get())
        if not name:
            return
        if name not in self.classes:
            self.classes.append(name)
            self.material_descs.setdefault(name, "")
            self.material_metas.setdefault(name, {})
            self.counts.append(0)
            self.save_classes(silent=True)
            self._refresh_classes()
            self.log(f"新建物料：{name}")
        new = self.classes.index(name)
        old = self.boxes[self.sel_box][0]
        if new == old:
            self.box_class_combo.set_value(self._class_display(new))
            if not keep_focus:
                self._leave_box_selector_focus()
            return
        self._push_undo()
        self.boxes[self.sel_box][0] = new
        old_name = self.classes[old] if 0 <= old < len(self.classes) else "未指定"
        self.box_class_combo.set_value(self._class_display(new))
        self.save_labels(silent=True)
        self._redraw()
        self.log(f"框物料已设：{old_name} → {name}（编号 {new + 1}）")
        if not keep_focus:
            self._leave_box_selector_focus()

    def _leave_box_selector_focus(self):
        """把焦点从「选中框物料」移回画布，恢复键盘快捷键并防止误输入。"""
        def _go():
            try:
                if self.canvas.winfo_exists():
                    self.canvas.focus_set()
            except tk.TclError:
                pass
        try:
            self.root.after_idle(_go)
        except tk.TclError:
            pass

    def save_labels(self, silent=False):
        if self.cur < 0:
            return
        # 未指定物料的框兜底归入「未命名物料」，保证 YOLO 标签类别索引合法、不丢框
        if any(b[0] < 0 for b in self.boxes):
            ph = "未命名物料"
            if ph not in self.classes:
                self.classes.append(ph)
                self.material_descs.setdefault(ph, "")
                self.material_metas.setdefault(ph, {})
                self.counts.append(0)
                self.save_classes(silent=True)
            idx = self.classes.index(ph)
            n = sum(1 for b in self.boxes if b[0] < 0)
            for b in self.boxes:
                if b[0] < 0:
                    b[0] = idx
            if not silent:
                self.log(f"{n} 个框未指定物料，已暂归「{ph}」（点框后可在「选中框物料」改）")
        lp = self._label_path(self.images[self.cur])
        write_label_file(lp, self.boxes)
        # 手工框同样切图存档：物料清单对人工补框也有图像依据；缺参考图的类顺手补上
        try:
            ents = [(self.classes[b[0]], b[1:5]) for b in self.boxes
                    if 0 <= b[0] < len(self.classes)]
            nc, nr = archive_manual_crops(self.project_root, self.images[self.cur], ents)
            if nc and not silent:
                self.log(f"手工框切图存档：{nc} 张" + (f"，补参考图 {nr} 类" if nr else ""))
        except Exception:
            pass
        self._set_label_cache(self.images[self.cur], self.boxes)
        self.dirty = False
        self._refresh_counts()
        self._refresh_list()
        self._refresh_classes()
        self._refresh_status()
        if not silent:
            self.log(f"已保存标注：{lp.name}（{len(self.boxes)} 框）")
