"""图片列表交互：超长省略与跑马灯、幻灯片播放、导航、删图、快捷键。

职责边界：仅包含与「图片列表交互」相关的方法，不持有独立状态，通过 self 共享 App 状态。
"""

import tkinter as tk
from pathlib import Path
from PIL import Image
from ltcore.media import read_label_file
from tkinter import messagebox, font as tkfont

from .. import theme
from ..theme import FONT_B, FONT_H, FONT_S

IMG_LIST_PLAY_MS = 300  # 图片列表连续播放节拍（毫秒）


def _img_play_highlight(boxes, sel_idx):
    """当前帧里属于所选物料的框坐标（归一化 x,y,w,h），供播放时轨迹高亮。"""
    if sel_idx is None or sel_idx < 0:
        return []
    return [[float(x) for x in b[1:5]] for b in (boxes or [])
            if len(b) >= 5 and int(b[0]) == sel_idx]


class LibraryMixin:
    """图片列表交互：超长省略与跑马灯、幻灯片播放、导航、删图、快捷键。"""

    def _list_font(self):
        if not hasattr(self, "_ui_list_font"):
            self._ui_list_font = tkfont.Font(font=FONT_S)
        return self._ui_list_font

    def _list_avail_width(self, lb):
        try:
            w = lb.winfo_width()
        except tk.TclError:
            w = 0
        if w <= 1:
            w = self._px(180)
        return max(40, w - self._px(14))

    def _fit_list_text(self, text, avail):
        """文本超过可用像素宽度时截断并加 …（悬停/选中时可看全文）。"""
        font = self._list_font()
        if avail <= 0 or font.measure(text) <= avail:
            return text
        ell = "…"
        ew = font.measure(ell)
        lo, hi = 0, len(text)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if font.measure(text[:mid]) + ew <= avail:
                lo = mid
            else:
                hi = mid - 1
        return text[:lo].rstrip() + ell

    def _slice_text_for_width(self, text, start, avail):
        """跑马灯窗口：从 start 起循环取能塞进 avail 宽度的文本。"""
        font = self._list_font()
        s = text[start:] + text
        lo, hi = 0, len(s)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if font.measure(s[:mid]) <= avail:
                lo = mid
            else:
                hi = mid - 1
        return s[:max(1, lo)]

    def _replace_list_item(self, lb, idx, text):
        """替换单行文本并保留原有选中状态（Listbox 删除行会清选中）。"""
        try:
            if lb.get(idx) == text:
                return
        except tk.TclError:
            return
        fg = lb.itemcget(idx, "foreground")
        sel = list(lb.curselection())
        lb.delete(idx)
        lb.insert(idx, text)
        try:
            lb.itemconfigure(idx, foreground=fg)
        except tk.TclError:
            pass
        if sel:
            lb.selection_clear(0, "end")
            for j in sel:
                lb.selection_set(j)

    def _set_list_items(self, lb, key, texts, prefixes=None):
        """写入列表：存完整文本，未选中时按宽度截断加 …。
        prefixes 为每行固定前缀（如 ● 标注状态），选中跑马灯时前缀固定在行首。
        上千行时：行数不变只替换变化行；整表重建用批量插入，避免逐条 insert 卡顿。"""
        avail = self._list_avail_width(lb)
        texts = list(texts)
        prefix_list = list(prefixes) if prefixes is not None else [""] * len(texts)
        st = self._marquee.get(key)
        if (st is not None and len(st.get("full", [])) == len(texts)
                and lb.size() == len(texts) and st.get("avail") == avail
                and len(st.get("trunc", [])) == len(texts)):
            old_full = st["full"]
            trunc = st["trunc"]
            for i, t in enumerate(texts):
                if old_full[i] == t:
                    continue
                new_tr = self._fit_list_text(t, avail)
                trunc[i] = new_tr
                try:
                    if lb.get(i) != new_tr:
                        lb.delete(i)
                        lb.insert(i, new_tr)
                except tk.TclError:
                    pass
            st["full"] = texts
            st["prefix"] = prefix_list
            return
        trunc = [self._fit_list_text(t, avail) for t in texts]
        st = {"full": texts, "prefix": prefix_list, "trunc": trunc,
              "active": -1, "off": 0, "avail": avail, "src_idx": -1}
        self._marquee[key] = st
        lb.delete(0, "end")
        chunk = 300  # 分批一次塞多行，比拼 1700 次 insert 快得多
        for i in range(0, len(trunc), chunk):
            lb.insert("end", *trunc[i:i + chunk])

    def _rewrite_list_rows(self, lb, rows):
        """按最新截断文本整表重写（保留原有选中项）；窗口宽度变化后所有行长度保持一致。"""
        try:
            sel = list(lb.curselection())
        except tk.TclError:
            return
        lb.delete(0, "end")
        chunk = 300
        for i in range(0, len(rows), chunk):
            lb.insert("end", *rows[i:i + chunk])
        if sel:
            lb.selection_clear(0, "end")
            for j in sel:
                if j < len(rows):
                    lb.selection_set(j)

    def _sync_marquee(self, key, lb):
        """同步列表选中态到跑马灯：仅单选且超长时滚动展示全文。"""
        st = self._marquee.get(key)
        if st is None:
            return
        self._refreshing_list = True
        try:
            sel = list(lb.curselection())
            new_idx = sel[0] if len(sel) == 1 else -1
            old_idx = st.get("active", -1)
            if old_idx >= 0 and old_idx != new_idx and old_idx < len(st["trunc"]):
                if old_idx < lb.size():
                    self._replace_list_item(lb, old_idx, st["trunc"][old_idx])
            st["active"] = new_idx
            st["off"] = 0
            st["src_idx"] = -1
            # 列表实际宽度变化（首次布局/拖动分栏）时重算并整表重写，避免只有点过的那行长度不一样
            new_avail = self._list_avail_width(lb)
            if st.get("avail") != new_avail or len(st.get("trunc", [])) != len(st["full"]):
                st["avail"] = new_avail
                st["trunc"] = [self._fit_list_text(t, new_avail) for t in st["full"]]
                self._rewrite_list_rows(lb, st["trunc"])
                sel = list(lb.curselection())
                new_idx = sel[0] if len(sel) == 1 else -1
                st["active"] = new_idx
            if 0 <= new_idx < len(st["full"]):
                if self._list_font().measure(st["full"][new_idx]) <= st["avail"]:
                    if new_idx < lb.size():
                        self._replace_list_item(lb, new_idx, st["full"][new_idx])
                else:
                    self._ensure_marquee_tick()
        finally:
            self._refreshing_list = False

    def _ensure_marquee_tick(self):
        if getattr(self, "_marquee_job", None) is None:
            try:
                self._marquee_job = self.root.after(120, self._marquee_tick)
            except tk.TclError:
                self._marquee_job = None

    def _marquee_tick(self):
        """跑马灯动画：每次左移一个字，循环展示；不超长的选中项不滚动。"""
        self._marquee_job = None
        more = False
        for key, attr in (("img", "img_list"),):
            lb = getattr(self, attr, None)
            st = self._marquee.get(key)
            if lb is None or st is None:
                continue
            idx = st.get("active", -1)
            if not (0 <= idx < len(st["full"])) or idx >= lb.size():
                st["active"] = -1
                continue
            sel = list(lb.curselection())
            if len(sel) != 1 or sel[0] != idx:
                self._sync_marquee(key, lb)
                st = self._marquee.get(key) or {}
                idx = st.get("active", -1)
                if not (0 <= idx < len(st.get("full", []))):
                    continue
            avail = self._list_avail_width(lb)
            if avail != st.get("avail"):
                st["avail"] = avail
                st["trunc"] = [self._fit_list_text(t, avail) for t in st["full"]]
                self._rewrite_list_rows(lb, st["trunc"])
            full = st["full"][idx]
            if self._list_font().measure(full) <= avail:
                self._replace_list_item(lb, idx, full)
                continue
            prefixes = st.get("prefix") or []
            pref = prefixes[idx] if idx < len(prefixes) else ""
            name = full[len(pref):] if pref and full.startswith(pref) else full
            scroll_avail = max(self._px(40), avail - self._list_font().measure(pref))
            loop = name + "   "
            if st.get("src_idx") != idx:
                st["src_idx"] = idx
                st["off"] = 0
            off = st.get("off", 0)
            self._replace_list_item(
                lb, idx, pref + self._slice_text_for_width(loop, off, scroll_avail))
            off += 1
            if off >= len(loop):
                off = 0
            st["off"] = off
            more = True
        if more:
            self._ensure_marquee_tick()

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
                         "（左侧「自动」算法选帧，行首 ★ 手动标记；\n"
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
        """按钮「自动」：按画面变化自动挑选关键帧并写入覆盖表。"""
        if self.project_root is None:
            self.log("仅项目模式支持自动选关键帧")
            return
        if not self.images:
            self.log("请先导入图片，再自动选择关键帧")
            return
        try:
            picked = self.projects.smart_keyframes_for_project(
                self.project_root, list(self.images), thr=self.llm_cfg.get("keyframe_thr"))
        except Exception as e:
            self.log(f"自动选关键帧失败：{e}")
            return
        self.log(f"自动选出关键帧 {len(picked)}/{len(self.images)} 张（可在行首 ★ 手动增删）")
        self._refresh_list()
        self._refresh_keyframe_label()

    def _refresh_list(self):
        fulls, colors, prefixes = [], [], []
        key_set = self._keyframe_set()
        for p in self.images:
            annotated = self._label_annotated(p)
            star = "★" if p in key_set else "☆"
            dot = "●" if annotated else "○"
            pref = f"{star} {dot}  "
            prefixes.append(pref)
            fulls.append(pref + self._img_display_name(p))
            colors.append(theme.GREEN if annotated else theme.DIM)
        self._refreshing_list = True
        try:
            self._set_list_items(self.img_list, "img", fulls, prefixes)
            st = self._marquee.get("img") or {}
            prev_colors = st.get("colors") or []
            for i, fg in enumerate(colors):
                if i < len(prev_colors) and prev_colors[i] == fg:
                    continue  # 只改颜色变了的行
                try:
                    self.img_list.itemconfigure(i, foreground=fg)
                except tk.TclError:
                    pass
            st["colors"] = colors
            if 0 <= self.cur < len(self.images):
                self.img_list.selection_clear(0, "end")
                self.img_list.selection_set(self.cur)
                self.img_list.see(self.cur)
            self._sync_marquee("img", self.img_list)
        finally:
            self._refreshing_list = False
        self.list_title.configure(text=f"图片列表 {len(self.images)} 张（★关键帧 {len(key_set)}）")
        self._refresh_keyframe_label()

    def _stop_img_play(self):
        job = getattr(self, "_img_play_job", None)
        self._img_play_job = None
        self._img_play_playing = False
        if job is not None:
            try:
                self.root.after_cancel(job)
            except Exception:
                pass
        btn = getattr(self, "img_play_btn", None)
        if btn is not None:
            try:
                btn.configure(text="▶")
            except tk.TclError:
                pass

    def toggle_img_play(self):
        """图片列表播放：逐帧播放全部图片；选中物料时同步高亮其标注框（轨迹整合）。"""
        if getattr(self, "_img_play_playing", False):
            self._stop_img_play()
            return
        if not self.images:
            return
        self._img_play_playing = True
        if hasattr(self, "img_play_btn"):
            self.img_play_btn.configure(text="⏸")
        self._img_play_step()

    def _img_play_step(self):
        self._img_play_job = None
        if not getattr(self, "_img_play_playing", False) or not self.images:
            return
        idx = (self.cur + 1) % len(self.images)
        self._img_play_nav = True
        try:
            self.load_image(idx)
        finally:
            self._img_play_nav = False
        sel = self.sel_class if 0 <= getattr(self, "sel_class", -1) < len(self.classes) else None
        self.track_hl = _img_play_highlight(self.boxes, sel)
        self._redraw()
        try:
            self._img_play_job = self.root.after(IMG_LIST_PLAY_MS, self._img_play_step)
        except tk.TclError:
            self._stop_img_play()

    def load_image(self, idx):
        # 手动切图时停掉未播完的幻灯片动画与图片播放，不抢用户的浏览
        if getattr(self, "_img_play_playing", False) and not getattr(self, "_img_play_nav", False):
            self._stop_img_play()
        self._stop_slides()
        if self.dirty:
            self.save_labels(silent=True)
        self.cur = idx
        self._fit_key = None
        self.pil = Image.open(self.images[idx]).convert("RGB")
        self.boxes = read_label_file(self._label_path(self.images[idx]))
        self.sel_box = -1
        self.dirty = False
        self.verify_boxes = []
        self.track_hl = []
        self._undo = []
        self.poly = []
        self.poly_hover = None
        self._fit_and_redraw()
        self._sync_img_list_selection()
        self._refresh_status()
        if self.verify and self.onnx_path:
            self.run_verify()

    def _sync_img_list_selection(self):
        """只同步图片列表的选中项与滚动位置，不重建整张列表（上千张图切换不卡）。"""
        if not (0 <= self.cur < len(self.images)):
            return
        self._refreshing_list = True
        try:
            if list(self.img_list.curselection()) != [self.cur]:
                self.img_list.selection_clear(0, "end")
                self.img_list.selection_set(self.cur)
            self.img_list.see(self.cur)
            self._sync_marquee("img", self.img_list)
        except tk.TclError:
            pass
        finally:
            self._refreshing_list = False

    def _queue_slide(self, p, boxes):
        """把刚标注完的图片放进幻灯片队列；队首播放时按节拍依次切换。"""
        idx = self._img_index(p)
        if idx is None:
            self._refresh_list()
            return
        self._slide_queue.append((idx, p, [list(b) for b in boxes]))
        if not self._slide_playing:
            self._slide_playing = True
            self._next_slide()

    def _next_slide(self):
        self._slide_job = None
        if not self._slide_queue:
            self._slide_playing = False
            if len(self.images) > 300:
                self._refresh_list()  # 大项目连播时列表只在播完后统一刷新一次
            if self.verify and self.onnx_path:
                self.run_verify()
            return
        idx, p, boxes = self._slide_queue.pop(0)
        if not (0 <= idx < len(self.images) and self.images[idx] == p):
            self._next_slide()
            return
        self._show_slide(idx, boxes)
        # 一次涌入多张时按短节拍翻页（像幻灯片）；零散完成时留足完整动画时间；
        # 全帧项目（上千帧）队列很长时用快速连翻（25ms/张），避免放好几分钟
        if len(self.images) > 300 and len(self._slide_queue) >= 8:
            delay = 25
        elif len(self._slide_queue) >= 4:
            delay = 120
        else:
            delay = 240
        self._slide_job = self.root.after(delay, self._next_slide)

    def _cancel_slide_fx(self):
        job = getattr(self, "_slide_fx_job", None)
        if job is not None:
            try:
                self.root.after_cancel(job)
            except Exception:
                pass
            self._slide_fx_job = None
        self._slide_reveal = None

    def _stop_slides(self):
        """停止幻灯片播放（手动切图/开始新任务时调用），清队列与未播完动画。"""
        self._slide_queue.clear()
        self._slide_playing = False
        job = getattr(self, "_slide_job", None)
        if job is not None:
            try:
                self.root.after_cancel(job)
            except Exception:
                pass
            self._slide_job = None
        self._cancel_slide_fx()
        try:
            self.canvas.delete("slidefx")
        except tk.TclError:
            pass

    def _show_slide(self, idx, boxes):
        """切换到刚标注完的图片，并播放“扫描识别”入场动画。"""
        self._cancel_slide_fx()
        try:
            self.canvas.delete("slidefx")
        except tk.TclError:
            pass
        if self.dirty:
            self.save_labels(silent=True)
        self.cur = idx
        self._fit_key = None
        self.pil = Image.open(self.images[idx]).convert("RGB")
        self.boxes = [list(b) for b in boxes]
        self.sel_box = -1
        self.dirty = False
        self.verify_boxes = []
        self._undo = []
        self.poly = []
        self.poly_hover = None
        self._slide_reveal = (len(self.boxes), 0)
        self._fit_and_redraw()
        big = len(self.images) > 300
        if big:
            # 上千帧项目不能每翻一页都重建整个列表（会卡死），只移动选中项；播完队尾统一刷新
            try:
                self.img_list.selection_clear(0, "end")
                self.img_list.selection_set(idx)
                self.img_list.see(idx)
            except tk.TclError:
                pass
        else:
            self._refresh_list()
        self._refresh_status()
        if big and len(self._slide_queue) >= 8:
            # 队列很长：跳过扫描动画，只快速翻页 + HUD 进度牌
            self._slide_reveal = None
            self._redraw()
            self._draw_slide_chip(self.images[idx], len(self.boxes))
        else:
            self._play_slide_fx(self.images[idx], len(self.boxes))

    def _play_slide_fx(self, p, n_boxes):
        """入场动画：扫描线自上而下扫过图片，标注框随扫描进度逐个显现；
        扫完后在左上角显示 HUD 进度牌（第几张 / 共几张 / 文件名 / 框数）。"""
        steps, interval = 8, 14
        ox, oy, dw, dh = self.disp
        if dw <= 0:
            self._slide_reveal = None
            self._redraw()
            return
        lw = max(2, self._px(2))

        def draw(step):
            self._slide_fx_job = None
            if step >= steps:
                self._slide_reveal = None
                self._redraw()
                self._draw_slide_chip(p, n_boxes)
                return
            frac = (step + 1) / float(steps)
            shown = 0 if n_boxes <= 0 else max(1, int(round(n_boxes * frac)))
            self._slide_reveal = (n_boxes, shown)
            self._redraw()
            y = oy + dh * frac
            c = self.canvas
            try:
                c.create_line(ox, y, ox + dw, y, fill=theme.GREEN_DIM, width=lw * 4,
                              tags="slidefx")
                c.create_line(ox, y, ox + dw, y, fill=theme.GREEN, width=lw, tags="slidefx")
            except tk.TclError:
                return
            self._slide_fx_job = self.root.after(interval, lambda: draw(step + 1))

        draw(0)

    def _draw_slide_chip(self, p, n_boxes):
        """画布左上角的 HUD 进度牌（下次重绘或切换图片时自动消失）。"""
        try:
            ox, oy, dw, dh = self.disp
            if dw <= 0:
                return
            done = getattr(self, "_batch_done_n", 0)
            total = getattr(self, "_batch_total", 0)
            head = f"AI 标注完成  {done}/{total}" if total else "AI 标注完成"
            text = f"{head}    {p.name}    {n_boxes} 个框"
            c = self.canvas
            c.delete("slidefx")
            tid = c.create_text(ox + self._px(18), oy + self._px(16), anchor="nw",
                                text=text, fill=theme.TEXT, font=FONT_H, tags="slidefx")
            bb = c.bbox(tid)
            if not bb:
                return
            pad_x, pad_y = self._px(11), self._px(7)
            rid = c.create_rectangle(bb[0] - pad_x, bb[1] - pad_y,
                                     bb[2] + pad_x, bb[3] + pad_y,
                                     fill=theme.DEEP, outline=theme.GREEN, width=1, tags="slidefx")
            c.tag_lower(rid, tid)
            c.create_rectangle(bb[0] - pad_x, bb[1] - pad_y,
                               bb[0] - pad_x + max(2, self._px(3)), bb[3] + pad_y,
                               fill=theme.GREEN, outline="", tags="slidefx")
            c.tag_raise(tid)
        except tk.TclError:
            pass

    def nav(self, delta):
        if not self.images:
            return
        self.load_image(max(0, min(len(self.images) - 1, self.cur + delta)))

    def _key_nav(self, delta):
        if isinstance(self.root.focus_get(), tk.Entry):
            return
        self.nav(delta)

    def _on_list_select(self, _e):
        if self._refreshing_list:
            return  # 程序刷新列表时忽略选中事件，避免递归触发加载
        sel = self.img_list.curselection()
        # 多选时保留选择（供批量删除），不触发加载/刷新折叠选区
        if len(sel) == 1 and sel[0] != self.cur:
            self.load_image(sel[0])

    def _on_list_ctrl(self, e):
        """Ctrl+点击：累加/取消单个选中，不折叠已有多选。"""
        idx = self.img_list.nearest(e.y)
        if not (0 <= idx < len(self.images)):
            return "break"
        if idx in self.img_list.curselection():
            self.img_list.selection_clear(idx)
        else:
            self.img_list.selection_set(idx)
        self._img_anchor = idx
        return "break"

    def _on_list_shift(self, e):
        """Shift+点击：从上次锚点连选一段，不依赖 Tk 原生 anchor（会被刷新重置）。"""
        idx = self.img_list.nearest(e.y)
        if not (0 <= idx < len(self.images)):
            return "break"
        lo, hi = sorted((getattr(self, "_img_anchor", 0), idx))
        self.img_list.selection_clear(0, "end")
        self.img_list.selection_set(lo, hi)
        return "break"

    def _on_list_click(self, e):
        """普通点击：行首 ★ 切换关键帧；其余记录多选锚点，选图交给 Listbox 原生行为。"""
        idx = self.img_list.nearest(e.y)
        if 0 <= idx < len(self.images) and e.x <= self._px(18):
            self.toggle_keyframe(idx)
            return "break"
        if e.state & 0x0001 or e.state & 0x0004:  # Shift / Control
            return None
        if 0 <= idx < len(self.images):
            self._img_anchor = idx
        return None

    def _on_img_list_menu(self, e):
        if not self.images:
            return
        idx = self.img_list.nearest(e.y)
        if not (0 <= idx < len(self.images)):
            return
        sel = list(self.img_list.curselection())
        if idx not in sel:
            self.img_list.selection_clear(0, "end")
            self.img_list.selection_set(idx)
            sel = [idx]
        menu = tk.Menu(self.img_list, tearoff=0, bg=theme.FIELD, fg=theme.TEXT,
                       activebackground=theme.GREEN_DIM, activeforeground=theme.GREEN,
                       font=FONT_S, bd=0)
        if len(sel) > 1:
            menu.add_command(label=f"批量删除选中 {len(sel)} 张（含标注）",
                             command=lambda: self.delete_images(list(sel)))
        menu.add_command(label="标记 / 取消关键帧 ★",
                         command=lambda: self.toggle_keyframe(idx))
        menu.add_command(label="删除该图片（含标注）",
                         command=lambda: self.delete_image(idx))
        try:
            menu.tk_popup(e.x_root, e.y_root)
        finally:
            menu.grab_release()

    def _delete_images_now(self, idxs):
        """批量删除图片+标注并只刷新一次界面（逐张删逐张刷 UI 在上千张时会卡死）。
        返回 (实际删除张数, 是否有图片参与过 AI 基准清单)。"""
        idx_set = {i for i in idxs if 0 <= i < len(self.images)}
        if not idx_set:
            return 0, False
        if self.dirty and self.cur not in idx_set:
            self.save_labels(silent=True)  # 保留当前图未保存的修改
        deleted = [(i, self.images[i]) for i in sorted(idx_set)]
        key_set = set((self.ai_manifest or {}).get("keyframes") or [])
        was_key = False
        stop = None
        if self.project_root is not None:
            stop = {self.project_root / "images" / "photo",
                    self.project_root / "images" / "video"}
        dirs = set()
        n = 0
        for _i, p in deleted:
            if self._img_display_name(p) in key_set:
                was_key = True
            if self.project_root is not None:
                try:
                    rel = str(Path(p).relative_to(Path(self.project_root) / "images"))
                    self.projects.clear_keyframe_override(self.project_root, rel)
                except Exception:
                    pass
            lp = self._label_path(p)
            try:
                p.unlink()
            except OSError as e:
                self.log(f"删除图片失败：{e}")
                continue
            n += 1
            try:
                if lp.exists():
                    lp.unlink()
            except OSError:
                pass
            self._annot_cache.pop(str(p), None)
            self._label_boxes_cache.pop(str(p), None)
            if stop is not None:
                d = p.parent
                while d not in stop and d.is_dir():
                    dirs.add(d)
                    d = d.parent
        # 一次性从列表里过滤掉被删项（不逐个 pop，避免上千张时 O(n²) 平移）
        self.images = [p for i, p in enumerate(self.images) if i not in idx_set]
        self._img_pos = {}
        for d in sorted(dirs, key=lambda x: len(x.parts), reverse=True):
            try:
                if d.is_dir() and not any(d.iterdir()):
                    d.rmdir()  # 清理删空的来源子目录
            except OSError:
                pass
        first = min(idx_set)
        self.cur = -1
        self.dirty = False
        self.boxes = []
        self.pil = None
        self._refresh_counts()
        self._refresh_classes()
        self._refresh_list()
        if self.images:
            self.load_image(min(first, len(self.images) - 1))
        else:
            self._fit_and_redraw()
            self._refresh_status()
        return n, was_key

    def delete_image(self, idx):
        if not (0 <= idx < len(self.images)):
            return
        disp = self._img_display_name(self.images[idx])
        if not messagebox.askyesno(
                "删除图片", f"删除该图片及其标注？\n{disp}", parent=self.root):
            return
        n, was_key = self._delete_images_now([idx])
        if not n:
            return
        self.log(f"已删除图片：{disp}（含标注）")
        if was_key:
            self.log("该图参与过 AI 基准清单；下次 AI 标注时会自动发现变化并重新盘点物料")

    def delete_images(self, idxs):
        """批量删除选中图片（含标注），一次确认；一次性删文件并只刷新一次界面。"""
        idxs = sorted({i for i in idxs if 0 <= i < len(self.images)})
        if not idxs:
            return
        if not messagebox.askyesno(
                "批量删除图片", f"删除选中的 {len(idxs)} 张图片及其标注？",
                parent=self.root):
            return
        n, was_key = self._delete_images_now(idxs)
        self.log(f"已批量删除 {n} 张图片（含标注）")
        if was_key:
            self.log("部分图片参与过 AI 基准清单；下次 AI 标注时会自动发现变化并重新盘点物料")

    def delete_selected_images(self):
        """图标入口：删除选中的图片（多选=批量删除）；未选中时删除当前图。"""
        sel = list(self.img_list.curselection())
        if len(sel) > 1:
            self.delete_images(sel)
        elif len(sel) == 1:
            self.delete_image(sel[0])
        elif 0 <= self.cur < len(self.images):
            self.delete_image(self.cur)
        else:
            self.log("请先选中要删除的图片")

    def show_shortcuts(self):
        """快捷键与操作提示窗（键盘图标入口）。"""
        px = self._px
        win = tk.Toplevel(self.root)
        win.title("快捷键与操作提示")
        win.configure(bg=theme.PANEL)
        win.transient(self.root)
        win.resizable(False, False)
        body = tk.Frame(win, bg=theme.PANEL)
        body.pack(fill="both", expand=True, padx=px(16), pady=px(14))
        tk.Label(body, text="快捷键与操作提示", bg=theme.PANEL, fg=theme.TEXT,
                 font=FONT_H).pack(anchor="w", pady=(0, px(4)))
        groups = [
            ("编辑与标注", [("A / D", "上一张 / 下一张图片"),
                            ("Ctrl + Z", "撤销当前图上的上一步标注"),
                            ("Delete", "删除选中的标注框"),
                            ("Backspace", "闭合线模式：退回上一个顶点"),
                            ("双击 / 右键", "闭合线模式：闭合当前闭合线"),
                            ("Esc", "取消绘制 / 关闭弹窗"),
                            ("Ctrl + S", "立即保存（系统本身已自动保存）")]),
            ("图片列表", [("点击行首 ★", "标记 / 取消关键帧"),
                          ("星形按钮", "标记 / 取消选中图片的关键帧"),
                          ("叉号按钮", "删除选中图片（多选为批量删除）"),
                          ("右键图片列表", "删除该图 / 批量删除选中"),
                          ("Ctrl / Shift + 点击", "多选图片")]),
            ("物料", [("Ctrl / Shift + 点击", "多选物料（用于合并或批量删除）"),
                      ("上下拖动物料", "调整物料顺序（编号、颜色与标注索引自动同步）"),
                      ("铅笔按钮 / 双击物料", "编辑物料名称、说明与本体属性"),
                      ("复制按钮", "复制选中物料（继承说明与本体属性，不复制标注框）"),
                      ("合并按钮", "合并选中的同物异名物料"),
                      ("叉号按钮", "删除选中物料及其标注"),
                      ("导入 / 导出按钮", "导入物料清单 / 导出模板")]),
        ]
        for title, rows in groups:
            tk.Label(body, text=title, bg=theme.PANEL, fg=theme.GREEN, font=FONT_B,
                     anchor="w").pack(fill="x", pady=(px(6), px(2)))
            grid = tk.Frame(body, bg=theme.PANEL)
            grid.pack(fill="x")
            grid.columnconfigure(0, minsize=px(160))
            for r, (k, d) in enumerate(rows):
                tk.Label(grid, text=k, bg=theme.PANEL, fg=theme.TEXT, font=FONT_S,
                         anchor="w").grid(row=r, column=0, sticky="w", pady=px(1))
                tk.Label(grid, text=d, bg=theme.PANEL, fg=theme.DIM, font=FONT_S,
                         anchor="w").grid(row=r, column=1, sticky="w", pady=px(1),
                                          padx=(px(12), 0))
        row = tk.Frame(body, bg=theme.PANEL)
        row.pack(fill="x", pady=(px(12), 0))
        self._btn(row, "关闭", win.destroy).pack(side="right")
        win.bind("<Escape>", lambda e: win.destroy())
        win.update_idletasks()
        w = max(px(480), win.winfo_reqwidth())
        h = win.winfo_reqheight()
        x = max(0, self.root.winfo_rootx() + (self.root.winfo_width() - w) // 2)
        y = max(0, self.root.winfo_rooty() + (self.root.winfo_height() - h) // 2)
        win.geometry(f"{w}x{h}+{x}+{y}")
        win.grab_set()
        win.focus_set()
