"""物料示意图：样本采集、参考图轮播、隐藏/删除样本与模型目录选择。

职责边界：仅包含与「物料示意图」相关的方法，不持有独立状态，通过 self 共享 App 状态。
"""

import json
import os
import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageColor, ImageDraw, ImageTk
from ltcore.llm import _crop_rect, _padded_rect
from ltcore.paths import safe_dir_name
from pathlib import Path

from .. import theme
from ..theme import FONT_B, FONT_S, REF_CYCLE_MS, THEMES, THEME_DARK


class ReferenceMixin:
    """物料示意图：样本采集、参考图轮播、隐藏/删除样本与模型目录选择。"""

    def _class_ref_path(self, name):
        """物料参考图路径：优先本轮 v2 结果 refs，其次项目 material_refs 目录存图。"""
        if not name or self.project_root is None:
            return None
        relp = ((self.ai_manifest or {}).get("refs") or {}).get(name)
        if relp:
            p = Path(self.project_root) / relp
            if p.exists():
                return p
        p = Path(self.project_root) / "material_refs" / (safe_dir_name(name) + ".jpg")
        return p if p.exists() else None

    def _even_sample(self, items, limit):
        """按原顺序均匀抽取至多 limit 项（跨时间线取样，避免连续帧重复）。"""
        n = len(items)
        if limit <= 0 or n <= limit:
            return list(items)
        step = (n - 1) / float(limit - 1) if limit > 1 else 0
        picked, used = [], set()
        for k in range(limit):
            j = int(round(k * step))
            while j in used and j + 1 < n:
                j += 1
            while j in used and j - 1 >= 0:
                j -= 1
            used.add(j)
            picked.append(items[j])
        return [items[j] for j in sorted(used)]

    def _material_samples(self, name, limit=None):
        """收集某物料的示例裁剪图（从原图按标注框裁出，保持原比例），带缓存：
        limit=None 返回全部（轮播显示全）；limit=N 时均匀取 N 张。
        返回 [{"img": 图片索引或 None, "box": 框或 None, "crop": PIL图}]。"""
        ci = self.classes.index(name) if name in self.classes else -1
        cnt = self.counts[ci] if 0 <= ci < len(self.counts) else -1
        cache = getattr(self, "_sample_cache", None)
        if cache is None:
            cache = self._sample_cache = {}
        key = (name, id(self.ai_manifest), id(self.images), cnt, limit,
               getattr(self, "_ref_hidden_epoch", 0), str(self.project_root or ""))
        if cache.get("_key") == key:
            return cache["_samples"]
        hidden = set(self._hidden_refs(name))
        samples = self._collect_material_samples(name, limit, hidden)
        if hidden:
            samples = [s for s in samples if self._sample_key(s) not in hidden]
        cache.clear()
        cache["_key"] = key
        cache["_samples"] = samples
        return samples

    def _pick_standard_samples(self, name, limit, hidden=None):
        """从某物料全部标注框里选最标准的 limit 张（每图最多 1 张）：
        清晰度高、框大小与宽高比接近该物料中位数、不贴画面边缘的优先；
        多框聚合后按分数从高到低返回（不同图片优先，避免连续帧重复）。"""
        import math
        import numpy as np
        import cv2
        ci = self.classes.index(name)
        hits = []
        for i, p in enumerate(self.images):
            for b in self._label_boxes(p):
                if int(b[0]) == ci:
                    hits.append({"img": i,
                                 "box": [int(b[0])] + [float(x) for x in b[1:5]],
                                 "crop": None})
        hidden = set(hidden or ())
        if hidden:
            hits = [s for s in hits if self._sample_key(s) not in hidden]
        if not hits:
            return []
        areas, aspects = [], []
        for s in hits:
            x, y, w, h = s["box"][1:5]
            areas.append(max(1e-6, w * h))
            aspects.append(max(1e-6, w / max(1e-6, h)))
        med_a = float(np.median(areas))
        med_r = float(np.median(aspects))
        scored = []
        for s in hits:
            i = s["img"]
            x, y, w, h = s["box"][1:5]
            try:
                with Image.open(self.images[i]) as src:
                    im = src.convert("RGB")
                    iw, ih = im.size
                    if iw < 2 or ih < 2:
                        continue
                    x0 = max(0, int(round((x - w / 2.0) * iw)))
                    y0 = max(0, int(round((y - h / 2.0) * ih)))
                    x1 = min(iw, int(round((x + w / 2.0) * iw)))
                    y1 = min(ih, int(round((y + h / 2.0) * ih)))
                    if x1 - x0 < 2 or y1 - y0 < 2:
                        continue
                    crop = np.asarray(im.crop((x0, y0, x1, y1)).convert("L"), dtype=np.uint8)
                    sharp = float(cv2.Laplacian(crop, cv2.CV_64F).var())
            except Exception:
                continue
            sharp_n = min(1.0, math.log1p(max(0.0, sharp)) / math.log1p(2000.0))
            area_sim = math.exp(-abs(math.log(max(1e-6, w * h) / med_a)))
            aspect_sim = math.exp(-abs(math.log(
                max(1e-6, w / max(1e-6, h)) / med_r)))
            edge = (x - w / 2.0 <= 0.002 or y - h / 2.0 <= 0.002
                    or x + w / 2.0 >= 0.998 or y + h / 2.0 >= 0.998)
            tiny = w * h < 0.002
            score = (1.2 * sharp_n + 1.0 * area_sim + 0.8 * aspect_sim
                     + (0.4 if not edge else -0.6) - (0.5 if tiny else 0.0))
            scored.append((score, s))
        scored.sort(key=lambda t: t[0], reverse=True)
        out, used_imgs = [], set()
        for _score, s in scored:
            if s["img"] in used_imgs:
                continue
            used_imgs.add(s["img"])
            out.append(s)
            if limit and len(out) >= limit:
                break
        return out

    def _collect_material_samples(self, name, limit=None, hidden=None):
        """示意图来源：全部标注框里选最标准的 6 张（limit 可覆盖）；
        无标注时兜底历史 v2 轨迹视图 crops 或 material_refs 单张。"""
        if name not in getattr(self, "classes", []):
            return []
        limit = 6 if limit is None else int(limit)
        out = ReferenceMixin._pick_standard_samples(self, name, limit, hidden)
        if out:
            return out
        if ReferenceMixin._all_class_box_samples(self, name):
            return []  # 有标注框但全部被隐藏/不可读：不再兜底旧轨迹或参考图
        man = self.ai_manifest or {}
        fmap = None
        # 仅新版展示分组（按移入来源保持候选组）才用 tracks；旧状态混组结果退回按当前标注裁图
        use_tracks = int(man.get("track_group_v") or 0) >= 2
        for tr in ((man.get("tracks") or []) if use_tracks else []):
            if tr.get("class") != name:
                continue
            for v in (tr.get("views") or []):
                cp = v.get("crop")
                if not cp or self.project_root is None:
                    continue
                p = Path(self.project_root) / str(cp).replace("\\", os.sep)
                ckey = "C|" + str(cp).replace("\\", "/").lower()
                if ckey in (hidden or set()) or not p.exists():
                    continue
                try:
                    with Image.open(p) as src:
                        crop = src.convert("RGB")
                except Exception:
                    continue
                if crop.width < 2 or crop.height < 2:
                    continue
                img_idx, box = None, None
                if fmap is None:
                    fmap = {}
                    for k, im_path in enumerate(self.images):
                        fmap[self._img_display_name(im_path).replace("\\", "/")] = k
                fr = str(v.get("frame") or "").replace("\\", "/")
                if fr in fmap:
                    img_idx = fmap[fr]
                    bx = v.get("box")
                    if bx and len(bx) >= 4 and name in self.classes:
                        box = [self.classes.index(name)] + [float(x) for x in bx[:4]]
                out.append({"img": img_idx, "box": box, "crop": crop,
                            "path": str(cp)})
        if out:
            return ReferenceMixin._even_sample(self, out, limit) if limit else out
        refp = self._class_ref_path(name)
        if refp is not None and self._sample_key({"ref": Path(refp).name}) not in (hidden or set()):
            try:
                with Image.open(refp) as src:
                    out.append({"img": None, "box": None,
                                "ref": Path(refp).name,
                                "crop": src.convert("RGB")})
            except Exception:
                pass
        return out[:limit] if limit else out

    def _all_class_box_samples(self, name):
        """某物料当前全部标注框（按标注文件逐框收集，同一帧可有多个框）。"""
        if name not in getattr(self, "classes", []):
            return []
        ci = self.classes.index(name)
        out = []
        for i, p in enumerate(self.images):
            for b in self._label_boxes(p):
                if int(b[0]) != ci:
                    continue
                out.append({"img": i,
                            "box": [int(b[0])] + [float(x) for x in b[1:5]],
                            "crop": None})
        return out

    def _fit_crop_photo(self, crop, box_w, box_h, radius=None):
        """把示例裁剪等比缩放（小图可放大看清）后居中放进圆角单元格，返回 PhotoImage：
        圆角与细边按 2 倍超采样绘制（抗锯齿），角部与面板底色融合；只等比缩放不拉伸。"""
        box_w, box_h = max(8, int(box_w)), max(8, int(box_h))
        rad = self._px(7) if radius is None else int(radius)
        bg = ImageColor.getrgb(theme.PANEL)
        edge = ImageColor.getrgb(theme.BORDER)
        cell_bg = ImageColor.getrgb(theme.DEEP)
        cw, ch = crop.size
        s = min(box_w / float(max(1, cw)), box_h / float(max(1, ch)))
        ss = 2
        W, H = box_w * ss, box_h * ss
        nw, nh = max(1, int(round(cw * s * ss))), max(1, int(round(ch * s * ss)))
        im = crop.resize((nw, nh), Image.LANCZOS)
        cell = Image.new("RGBA", (W, H), cell_bg + (255,))
        cell.paste(im, ((W - nw) // 2, (H - nh) // 2))
        mask = Image.new("L", (W, H), 0)
        R = max(0, min(rad * ss, W // 2, H // 2))
        ImageDraw.Draw(mask).rounded_rectangle([0, 0, W - 1, H - 1], radius=R, fill=255)
        out = Image.new("RGBA", (W, H), bg + (0,))
        out.paste(cell, (0, 0), mask)
        bw = ss * 2
        ImageDraw.Draw(out).rounded_rectangle(
            [bw // 2, bw // 2, W - 1 - bw // 2, H - 1 - bw // 2],
            radius=R, outline=edge + (255,), width=bw)
        flat = Image.new("RGB", (W, H), bg)
        flat.paste(out, (0, 0), out)
        return ImageTk.PhotoImage(flat.resize((box_w, box_h), Image.LANCZOS))

    def _ref_arrow_photo(self, side, hover, size):
        """圆形翻页按钮图标（PIL 超采样抗锯齿；按主题/尺寸缓存）。"""
        key = (side, bool(hover), int(size), theme._CURRENT_THEME)
        cache = getattr(self, "_ref_arrow_cache", None)
        if cache is None:
            cache = self._ref_arrow_cache = {}
        ph = cache.get(key)
        if ph is not None:
            return ph
        pal = THEMES.get(theme._CURRENT_THEME, THEME_DARK)
        fill = ImageColor.getrgb(pal["BTN_ACTIVE_BG"] if hover else pal["FIELD"])
        ring = ImageColor.getrgb(pal["GREEN"] if hover else pal["BORDER"])
        fg = ImageColor.getrgb(pal["TEXT"])
        size = max(8, int(size))
        S = size * 4
        im = Image.new("RGBA", (S, S), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        ring_w = max(2, int(round(S * 0.055)))
        d.ellipse([ring_w // 2, ring_w // 2, S - 1 - ring_w // 2, S - 1 - ring_w // 2],
                  fill=fill + (255,), outline=ring + (255,), width=ring_w)
        cx, cy = S / 2.0, S / 2.0
        hw, hh = S * 0.085, S * 0.16
        lw = max(2, int(round(S * 0.075)))
        if side == "left":
            pts = [(cx + hw, cy - hh), (cx - hw, cy), (cx + hw, cy + hh)]
        else:
            pts = [(cx - hw, cy - hh), (cx + hw, cy), (cx - hw, cy + hh)]
        d.line(pts, fill=fg + (255,), width=lw, joint="curve")
        r = lw / 2.0
        for p in (pts[0], pts[-1]):
            d.ellipse((p[0] - r, p[1] - r, p[0] + r, p[1] + r), fill=fg + (255,))
        im = im.resize((size, size), Image.LANCZOS)
        bg = ImageColor.getrgb(theme.PANEL)
        flat = Image.new("RGB", (size, size), bg)
        flat.paste(im, (0, 0), im)
        ph = ImageTk.PhotoImage(flat)
        cache[key] = ph
        return ph

    def _sample_key(self, sample):
        """示意图样本的稳定标识（用于隐藏记录；不含会随拖拽重排变化的物料索引）"""
        if sample.get("path"):
            return "C|" + str(sample["path"]).replace("\\", "/").lower()
        if sample.get("img") is not None and sample.get("box"):
            try:
                nm = self._img_display_name(self.images[sample["img"]])
            except Exception:
                nm = f"#{sample['img']}"
            b = sample["box"]
            return "L|" + str(nm).replace("\\", "/").lower() + "|" + ",".join(
                f"{float(v):.4f}" for v in b[1:5])
        if sample.get("ref"):
            return "R|" + str(sample["ref"]).lower()
        return ""

    def _hidden_refs(self, name=None):
        """读取项目内“已从示意图移除”的隐藏记录（sample_hidden.json，按物料名分组）。"""
        root = str(self.project_root or "")
        cache = getattr(self, "_hidden_ref_cache", None)
        if cache is None or cache.get("root") != root:
            data = {}
            if root:
                p = Path(root) / "sample_hidden.json"
                if p.is_file():
                    try:
                        obj = json.loads(p.read_text("utf-8"))
                        if isinstance(obj, dict):
                            data = {str(k): [str(x) for x in v]
                                    for k, v in obj.items() if isinstance(v, list)}
                    except Exception:
                        data = {}
            cache = self._hidden_ref_cache = {"root": root, "data": data}
        data = cache["data"]
        return data if name is None else data.get(str(name), [])

    def _save_hidden_refs(self):
        root = str(self.project_root or "")
        if not root:
            return
        try:
            (Path(root) / "sample_hidden.json").write_text(
                json.dumps(self._hidden_refs(), ensure_ascii=False, indent=1),
                encoding="utf-8")
        except Exception as e:
            self.log(f"示意图移除记录保存失败：{e}")

    def _hide_ref_sample(self, name, sample):
        """把某张示意图加入隐藏记录（只从示意图移除，不删标注框/原图/裁剪存档）。"""
        key = self._sample_key(sample)
        if not key:
            return False
        data = self._hidden_refs()
        cur = data.setdefault(str(name), [])
        if key not in cur:
            cur.append(key)
        self._ref_hidden_epoch = getattr(self, "_ref_hidden_epoch", 0) + 1
        self._save_hidden_refs()
        return True

    def _delete_ref_sample(self, sample):
        """物料面板轮播：移除当前示意图，重建轮播并停在原位置（删最后一张则停新末位）。"""
        sel = self._tree_sel_indices()
        idx = sel[0] if sel else self.sel_class
        if not (0 <= idx < len(self.classes)):
            return False
        name = self.classes[idx]
        ctl = getattr(self, "_ref_ctl", None)
        pos = ctl["state"]["i"] if ctl else 0
        if not self._hide_ref_sample(name, sample):
            return False
        self._refresh_class_ref()
        ctl2 = getattr(self, "_ref_ctl", None)
        if ctl2 is not None and ctl2["samples"]:
            ctl2["show"](min(pos, len(ctl2["samples"]) - 1))
        self.log(f"已从示意图移除「{name}」的一张示例（标注框与原图未动）")
        return True

    def _build_ref_carousel(self, parent, samples, cw, ch, on_open=None,
                            anchor="w", tip=None, autoplay=True, on_delete=None):
        """圆角单元格 + 圆形翻页按钮 + 居中计数的示意图轮播（Canvas 绘制）。
        返回控制字典 {canvas, state, show, step, cancel, samples}；首张加载失败返回 None。"""
        px = self._px
        n = len(samples)
        has_nav = n > 1
        ctrl_h = px(30) if has_nav else 0
        cv = tk.Canvas(parent, width=cw, height=ch + ctrl_h, bg=theme.PANEL,
                       highlightthickness=0, bd=0)
        cv.pack(anchor=anchor)
        state = {"i": 0, "job": None, "photo": None}

        def load(k):
            try:
                crop = self._sample_crop(samples[k])
                if crop is None:
                    return None
                return self._fit_crop_photo(crop, cw, ch)
            except Exception:
                return None

        first = None
        for k in range(n):
            first = load(k)
            if first is not None:
                state["i"] = k
                break
        if first is None:
            return None
        state["photo"] = first
        img_item = cv.create_image(0, 0, anchor="nw", image=first, tags=("img",))
        if on_open is not None:
            cv.configure(cursor="hand2")
            cv.tag_bind("img", "<Button-1>", lambda e: on_open(samples[state["i"]]))

        def show(k):
            k %= n
            photo = load(k)
            if photo is None:
                return
            state["i"] = k
            state["photo"] = photo
            try:
                if not cv.winfo_exists():
                    return
                cv.itemconfigure(img_item, image=photo)
                if has_nav:
                    cv.itemconfigure("cnt", text=f"{k + 1} / {n}")
            except tk.TclError:
                pass

        def step(d):
            if n > 1:
                show(state["i"] + d)

        if has_nav:
            cy = ch + px(15)
            asz = px(22)
            cv.create_text(cw // 2, cy, text=f"{state['i'] + 1} / {n}",
                           fill=theme.DIM, font=FONT_B, tags=("cnt",))

            def arrow(side, x, delta):
                tag = "ar_" + side
                item = cv.create_image(x, cy, image=self._ref_arrow_photo(side, False, asz),
                                       tags=(tag,))

                def hover(on, _e=None, it=item, s=side):
                    try:
                        cv.itemconfigure(it, image=self._ref_arrow_photo(s, on, asz))
                        if on_open is None:
                            cv.configure(cursor="hand2" if on else "")
                    except tk.TclError:
                        pass

                cv.tag_bind(tag, "<Enter>", lambda e, _h=hover: _h(True))
                cv.tag_bind(tag, "<Leave>", lambda e, _h=hover: _h(False))
                cv.tag_bind(tag, "<Button-1>", lambda e, dd=delta: step(dd))

            arrow("left", px(11) + asz // 2, -1)
            arrow("right", cw - px(11) - asz // 2, 1)

        if on_delete is not None and n >= 1:
            ds = px(19) if cw < px(180) else px(22)
            d_cx = cw - px(6) - ds // 2
            d_cy = px(6) + ds // 2
            pal = THEMES.get(theme._CURRENT_THEME, THEME_DARK)

            def dhover(on, _e=None):
                try:
                    if on:
                        cv.itemconfigure("refdel_bg", fill="#e5484d", outline="#e5484d")
                        cv.itemconfigure("refdel_fg", fill="#ffffff")
                        cv.configure(cursor="hand2")
                    else:
                        cv.itemconfigure("refdel_bg", fill=pal["DEEP"], outline=pal["BORDER"])
                        cv.itemconfigure("refdel_fg", fill=pal["DIM"])
                        if on_open is None:
                            cv.configure(cursor="")
                except tk.TclError:
                    pass

            cv.create_oval(d_cx - ds // 2, d_cy - ds // 2, d_cx + ds // 2, d_cy + ds // 2,
                           fill=pal["DEEP"], outline=pal["BORDER"],
                           tags=("refdel", "refdel_bg"))
            arm = ds * 0.22
            lw = max(1, int(round(px(1.6))))
            for a, b in (((-arm, -arm), (arm, arm)), ((-arm, arm), (arm, -arm))):
                cv.create_line(d_cx + a[0], d_cy + a[1], d_cx + b[0], d_cy + b[1],
                               fill=pal["DIM"], width=lw, capstyle="round",
                               tags=("refdel", "refdel_fg"))
            cv.tag_bind("refdel", "<Enter>", lambda e: dhover(True))
            cv.tag_bind("refdel", "<Leave>", lambda e: dhover(False))

            def do_del(_e=None):
                if samples:
                    s = samples[state["i"]]
                    cv.after_idle(lambda: on_delete(s))

            cv.tag_bind("refdel", "<Button-1>", do_del)

        def cancel():
            job = state.get("job")
            state["job"] = None
            if job is not None:
                try:
                    cv.after_cancel(job)
                except Exception:
                    pass

        def tick():
            state["job"] = None
            try:
                if not cv.winfo_exists():
                    return
            except tk.TclError:
                return
            show(state["i"] + 1)
            try:
                state["job"] = cv.after(REF_CYCLE_MS, tick)
            except tk.TclError:
                state["job"] = None

        if has_nav and autoplay:
            state["job"] = cv.after(REF_CYCLE_MS, tick)
        if tip:
            self._attach_tip(cv, tip)
        return {"canvas": cv, "state": state, "show": show, "step": step,
                "cancel": cancel, "samples": samples}

    def _sample_crop(self, sample):
        """取示例裁剪图（懒加载：标注兜底样本首次显示时才从原图裁，结果缓存回样本字典）。"""
        crop = sample.get("crop")
        if crop is not None:
            return crop
        i = sample.get("img")
        b = sample.get("box")
        if i is None or not (0 <= i < len(self.images)) or not b:
            return None
        with Image.open(self.images[i]) as src:
            im = src.convert("RGB")
        crop = _crop_rect(im, _padded_rect([float(x) for x in b[1:5]], 0.06))
        if crop.width < 2 or crop.height < 2:
            return None
        sample["crop"] = crop
        return crop

    def _goto_sample(self, sample):
        """点击物料示例图：跳到它所在的原图帧并选中对应标注框。"""
        idx = sample.get("img")
        if idx is None or not (0 <= idx < len(self.images)):
            return
        self.load_image(idx)
        box = sample.get("box")
        if box and len(box) >= 5:
            best, bestd = -1, 1e9
            for k, b in enumerate(self.boxes):
                if int(b[0]) != int(box[0]):
                    continue
                d = sum(abs(float(b[j]) - float(box[j])) for j in (1, 2, 3, 4))
                if d < bestd:
                    best, bestd = k, d
            if best >= 0 and bestd < 0.02:
                self.sel_box = best
                self._redraw()
        self.log(f"已跳到示例原图：{self._img_display_name(self.images[idx])}")

    def _cancel_ref_job(self):
        ctl = getattr(self, "_ref_ctl", None)
        if ctl is not None:
            ctl["cancel"]()

    def _refresh_class_ref(self):
        box = getattr(self, "class_ref_box", None)
        if box is None:
            return
        px = self._px
        sel = self._tree_sel_indices()
        idx = sel[0] if sel else self.sel_class
        name = self.classes[idx] if 0 <= idx < len(self.classes) else None
        samples = self._material_samples(name) if name else []
        sig = (name, len(samples), id(self.ai_manifest), theme._CURRENT_THEME,
               getattr(self, "_ref_hidden_epoch", 0))
        if getattr(self, "_ref_sig", None) == sig and getattr(self, "_ref_built", False):
            return  # 同一物料示例未变：保留轮播当前位置，不重绘不重置
        self._cancel_ref_job()
        self._ref_ctl = None
        for w in box.winfo_children():
            w.destroy()
        self._ref_sig = sig
        self._ref_built = True
        self._ref_samples = samples
        if name is None:
            tk.Label(box, text="选中物料查看示例图", bg=theme.PANEL, fg=theme.DIM,
                     font=FONT_S, anchor="w").pack(fill="x")
            return
        trow = tk.Frame(box, bg=theme.PANEL)
        trow.pack(fill="x", pady=(0, px(3)))
        tk.Frame(trow, bg=theme.GREEN, width=px(3), height=px(12)).pack(side="left", padx=(0, px(5)))
        tk.Label(trow, text="示意图", bg=theme.PANEL, fg=theme.TEXT, font=FONT_B).pack(side="left")
        tk.Label(trow, text=" · " + name, bg=theme.PANEL, fg=theme.DIM, font=FONT_S).pack(side="left")
        if not samples:
            tip = ("示意图已全部移除（可在「全部标注框」查看原标注框）"
                   if self._all_class_box_samples(name)
                   else "暂无示例图（该物料还没有标注框）")
            tk.Label(box, text=tip, bg=theme.PANEL, fg=theme.DIM,
                     font=FONT_S, anchor="w").pack(fill="x", pady=(px(2), 0))
            return
        ctl = self._build_ref_carousel(
            box, samples, px(132), px(104), on_open=self._goto_sample, anchor="w",
            on_delete=self._delete_ref_sample,
            tip="示例图轮播（从原图按标注框裁出，等比不拉伸）；左右箭头翻看，"
                "点图跳到该原图并选中框，右上角 × 移除不适合的示意图")
        if ctl is None:
            tk.Label(box, text="示例图加载失败", bg=theme.PANEL, fg=theme.DIM,
                     font=FONT_S, anchor="w").pack(fill="x")
            self._ref_samples = []
        else:
            self._ref_ctl = ctl
        ci2 = self.classes.index(name) if name in self.classes else -1
        total_boxes = (int(self.counts[ci2])
                       if 0 <= ci2 < len(getattr(self, "counts", [])) else len(samples))
        brow = tk.Frame(box, bg=theme.PANEL)
        brow.pack(fill="x", pady=(px(2), 0))
        tk.Label(brow, text="代表 %d 张 · 标注 " % len(samples), bg=theme.PANEL,
                 fg=theme.DIM, font=FONT_S).pack(side="left")
        cnt_lbl = tk.Label(brow, text="%d 框" % total_boxes, bg=theme.PANEL,
                           fg=theme.GREEN, font=FONT_B, cursor="hand2")
        cnt_lbl.pack(side="left")
        cnt_lbl.bind("<Button-1>", lambda e, n=name: self.open_all_class_boxes(n))
        self._attach_tip(
            cnt_lbl,
            "示意图是代表视角（%d 张）；点击数字查看该物料全部 %d 个标注框，"
            "可点缩略图跳到原图并选中框" % (len(samples), total_boxes))

    def open_all_class_boxes(self, name=None, parent=None):
        """查看某物料全部标注框（分页缩略图，点击跳转原图并选中对应框）。"""
        px = self._px
        if name is None:
            sel = self._tree_sel_indices()
            idx = sel[0] if sel else getattr(self, "sel_class", -1)
            name = self.classes[idx] if 0 <= idx < len(self.classes) else None
        if not name or name not in getattr(self, "classes", []):
            messagebox.showinfo("全部标注框", "请先选中一个物料。", parent=self.root)
            return None
        old = getattr(self, "_all_boxes_win", None)
        if old is not None:
            try:
                if old.winfo_exists():
                    old.destroy()
            except Exception:
                pass
        samples = self._all_class_box_samples(name)
        if not samples:
            messagebox.showinfo("全部标注框", "「%s」暂无标注框。" % name, parent=self.root)
            return None

        owner = parent if parent is not None else self.root
        # 若从物料属性弹窗打开，先释放其模态抓取，避免新窗被遮挡/无法点击
        released_parent = False
        if parent is not None and parent is not self.root:
            try:
                if parent.grab_current() == parent:
                    parent.grab_release()
                    released_parent = True
            except Exception:
                released_parent = False

        PAGE_SIZE, COLS = 16, 4
        total = len(samples)
        pages = max(1, (total + PAGE_SIZE - 1) // PAGE_SIZE)
        win = tk.Toplevel(self.root)
        self._all_boxes_win = win
        win.title("全部标注框 · " + name)
        win.configure(bg=theme.PANEL)
        win.transient(owner)
        win.resizable(False, False)

        def close():
            try:
                if win.winfo_exists():
                    win.destroy()
            except Exception:
                pass
            if released_parent:
                try:
                    if parent is not None and parent.winfo_exists():
                        parent.grab_set()
                        parent.lift()
                except Exception:
                    pass

        win.protocol("WM_DELETE_WINDOW", close)

        head = tk.Frame(win, bg=theme.PANEL)
        head.pack(fill="x", padx=px(16), pady=(px(12), px(6)))
        tk.Frame(head, bg=theme.GREEN, width=px(3), height=px(18)).pack(
            side="left", padx=(0, px(8)))
        tk.Label(head, text="全部标注框 · " + name, bg=theme.PANEL, fg=theme.TEXT,
                 font=FONT_B).pack(side="left")
        tk.Label(head, text=" 共 %d 个框（按标注文件统计）" % total, bg=theme.PANEL,
                 fg=theme.DIM, font=FONT_S).pack(side="left")

        grid = tk.Frame(win, bg=theme.PANEL)
        grid.pack(fill="both", expand=True, padx=px(16), pady=(0, px(4)))
        for c in range(COLS):
            grid.columnconfigure(c, weight=1, uniform="allbox")

        foot = tk.Frame(win, bg=theme.PANEL)
        foot.pack(fill="x", padx=px(16), pady=(px(4), px(12)))
        page_lbl = tk.Label(foot, text="", bg=theme.PANEL, fg=theme.DIM, font=FONT_S)
        page_lbl.pack(side="left")
        state = {"page": 0, "photos": []}

        def jump(sample):
            try:
                self._goto_sample(sample)
            finally:
                close()

        def render():
            for w in grid.winfo_children():
                w.destroy()
            state["photos"] = []
            start = state["page"] * PAGE_SIZE
            chunk = samples[start:start + PAGE_SIZE]
            cw, ch = px(150), px(102)
            for j, s in enumerate(chunk):
                r, c = divmod(j, COLS)
                cell = tk.Frame(grid, bg=theme.PANEL)
                cell.grid(row=r, column=c, padx=px(4), pady=px(4), sticky="n")
                photo = None
                try:
                    crop = self._sample_crop(s)
                    if crop is not None:
                        photo = self._fit_crop_photo(crop, cw, ch)
                except Exception:
                    photo = None
                if photo is not None:
                    state["photos"].append(photo)
                k = start + j + 1
                try:
                    fn = os.path.basename(self._img_display_name(self.images[s["img"]]))
                except Exception:
                    fn = "#%s" % s.get("img")
                cap = "#%d  %s" % (k, fn)
                if photo is not None:
                    btn = tk.Button(
                        cell, image=photo, text=cap, compound="top",
                        bg=theme.PANEL, fg=theme.TEXT, activebackground=theme.DEEP,
                        activeforeground=theme.TEXT, bd=0, highlightthickness=0,
                        cursor="hand2", font=FONT_S,
                        command=lambda sm=s: jump(sm))
                else:
                    btn = tk.Button(
                        cell, text=cap + "\n(裁剪失败)", bg=theme.PANEL, fg=theme.DIM,
                        activebackground=theme.DEEP, bd=0, highlightthickness=0,
                        cursor="hand2", font=FONT_S,
                        command=lambda sm=s: jump(sm))
                btn.pack()
            page_lbl.configure(
                text="第 %d / %d 页 · 共 %d 个标注框" % (state["page"] + 1, pages, total))
            prev_btn.configure(state=("disabled" if state["page"] <= 0 else "normal"))
            next_btn.configure(state=("disabled" if state["page"] >= pages - 1 else "normal"))

        def go(delta):
            p = max(0, min(pages - 1, state["page"] + delta))
            if p == state["page"]:
                return
            state["page"] = p
            render()

        next_btn = self._btn(foot, "下一页", lambda: go(1), style="Small.TButton")
        next_btn.pack(side="right")
        prev_btn = self._btn(foot, "上一页", lambda: go(-1), style="Small.TButton")
        prev_btn.pack(side="right", padx=(0, px(6)))
        win.bind("<Escape>", lambda e: close())
        win.bind("<Left>", lambda e: go(-1))
        win.bind("<Right>", lambda e: go(1))
        render()
        win.update_idletasks()
        rows = min(4, max(1, (min(total, PAGE_SIZE) + COLS - 1) // COLS))
        w = px(700)
        h = px(100 + rows * 138)
        x = max(0, self.root.winfo_rootx() + (self.root.winfo_width() - w) // 2)
        y = max(0, self.root.winfo_rooty() + (self.root.winfo_height() - h) // 2)
        win.geometry("%dx%d+%d+%d" % (w, h, x, y))
        # 提到最前并短暂置顶，避免被主窗口或属性弹窗遮住
        win.lift()
        win.focus_force()
        def _unpin():
            try:
                win.attributes("-topmost", False)
            except Exception:
                pass
        try:
            win.attributes("-topmost", True)
            win.after(350, _unpin)
        except Exception:
            pass
        return win

    def _refresh_verify_bar(self):
        self.model_btn.configure(state="normal")
        self.deploy_btn.configure(state="normal" if self.onnx_path else "disabled")
        self.verify_btn.configure(text="退出验证" if self.verify else "验证效果")
        self.model_label.configure(
            text=Path(self.onnx_path).name if self.onnx_path else "未加载模型")

    def _model_output_dir(self):
        """当前项目的模型输出目录：优先 runs/train/weights，其次最新的 runs/*/weights。"""
        roots = []
        for base in (self.project_root, self.dataset_root):
            if base is not None and Path(base).is_dir() and Path(base) not in roots:
                roots.append(Path(base))
        for base in roots:
            tr = base / "runs" / "train" / "weights"
            if tr.is_dir():
                return tr
        for base in roots:
            r = base / "runs"
            if r.is_dir():
                try:
                    ws = sorted(r.glob("*/weights"),
                                key=lambda p: p.stat().st_mtime, reverse=True)
                    for w in ws:
                        if w.is_dir():
                            return w
                except OSError:
                    pass
                return r
        return None

    def _find_latest_model(self):
        """在当前项目的模型输出目录中自动查找最近训练导出的 ONNX 模型。"""
        out = self._model_output_dir()
        cands = []
        if out is not None and out.is_dir():
            try:
                cands = [p for p in out.glob("*.onnx") if p.is_file()]
            except OSError:
                cands = []
        if not cands:
            roots = []
            for base in (self.project_root, self.dataset_root):
                if base is not None and Path(base).is_dir() and Path(base) not in roots:
                    roots.append(Path(base))
            for base in roots:
                for pat in ("runs/**/weights/*.onnx", "runs/**/*.onnx"):
                    try:
                        for p in base.glob(pat):
                            if p.is_file():
                                cands.append(p)
                    except OSError:
                        pass
        if not cands:
            return None
        try:
            cands = sorted(set(cands),
                           key=lambda p: (p.name != "best.onnx", -p.stat().st_mtime))
        except OSError:
            return None
        return cands[0]

    def _model_pick_dir(self):
        """「切换模型」对话框起始目录：指向模型的输出目录（项目 runs/train/weights）。"""
        out = self._model_output_dir()
        if out is not None:
            return str(out)
        if self.onnx_path:
            p = Path(self.onnx_path).parent
            if p.is_dir():
                return str(p)
        return self._pick_start_dir()
