"""AI 人工抽检与浏览：复核判定窗口、品类词表维护窗口与轨迹浏览窗口。"""

import time
import tkinter as tk
from PIL import Image, ImageTk
from ltcore.llm import _crop_rect, _padded_rect
from ltcore.llm_v2 import is_invalid_kind, is_valid_new_kind, normalize_kind
from ltcore.media import write_label_file
from pathlib import Path
from tkinter import messagebox, ttk

from .. import theme
from ..theme import FONT_B, FONT_H, FONT_S


class AiReviewMixin:
    """AI 人工抽检与浏览：复核判定窗口、品类词表维护窗口与轨迹浏览窗口。"""

    def _review_frame_map(self):
        return {self._img_display_name(p): p for p in self.images}

    def _review_crop_photo(self, fmap, rel, box, height=150, max_width=640):
        """按相对帧名 + 归一化框裁出缩略图（深色背景居中，限宽防撑破布局）。失败返回 None。"""
        p = fmap.get(rel)
        if p is None or not box:
            return None
        try:
            with Image.open(p) as src:
                im = src.convert("RGB")
            crop = _crop_rect(im, _padded_rect(box, 0.05))
            w, h = crop.size
            scale = min(height / max(1, h), max_width / max(1, w))
            nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
            crop = crop.resize((nw, nh), Image.LANCZOS)
            canvas = Image.new("RGB", (max(nw, 120), height), (24, 28, 34))
            canvas.paste(crop, ((canvas.width - nw) // 2, (height - nh) // 2))
            return ImageTk.PhotoImage(canvas)
        except Exception:
            return None

    def _rebuild_frame_boxes(self, res, rel):
        """从 tracks 重建某帧的全部框 [类名,x,y,w,h]（合并/改类后保持一致）。"""
        out = []
        for tr in res.get("tracks") or []:
            cls = tr.get("class")
            if not cls:
                continue
            for m in tr.get("members") or []:
                if m.get("frame") == rel:
                    out.append([cls] + list(m.get("box") or []))
        return out

    def _rewrite_review_labels(self, res, rels):
        """把受影响帧的标签按当前 tracks 重写落盘（只动这些帧，不碰其它手工标注）。"""
        fmap = self._review_frame_map()
        idx = {n: i for i, n in enumerate(self.classes)}
        for rel in rels:
            p = fmap.get(rel)
            if p is None:
                continue
            boxes = []
            for item in self._rebuild_frame_boxes(res, rel):
                if len(item) != 5 or item[0] not in idx:
                    continue
                boxes.append([idx[item[0]]] + [float(v) for v in item[1:]])
            res.setdefault("frames", {})[rel] = self._rebuild_frame_boxes(res, rel)
            write_label_file(self._label_path(p), boxes)
            self._set_label_cache(p, boxes)

    def _record_human_decision(self, res, item, decision, cls=None):
        fb = res.setdefault("feedback", {})
        fb.setdefault("human_decisions", []).append(
            {"track_id": item.get("track_id"), "decision": decision,
             "class": cls, "ts": time.time()})

    def _apply_review_decision(self, res, item, decision, cls=None):
        """应用一条人工判定：assign=定类 / ignore=忽略。
        返回受影响的帧相对名集合（用于重写标签）。"""
        tracks = {tr.get("track_id"): tr for tr in res.get("tracks") or []}
        affected = set()
        tid = item.get("track_id")
        if decision == "assign":
            tr = tracks.get(tid)
            if tr is not None and cls:
                tr["class"] = cls
                tr["review"] = []
                for m in tr.get("members") or []:
                    affected.add(m.get("frame"))
        # ignore：不改框，仅消除复核标记
        if decision == "ignore":
            tr = tracks.get(tid)
            if tr is not None:
                tr["review"] = []
        # 从 review 列表移除该条
        rv = res.get("review") or []
        res["review"] = [r for r in rv if r is not item]
        self._record_human_decision(res, item, decision, cls)
        return affected

    def open_ai_review(self):
        res = self.ai_manifest
        if not res or not res.get("review"):
            messagebox.showinfo("人工抽检", "当前没有待复核样本。", parent=self.root)
            return
        px = self._px
        win = tk.Toplevel(self.root)
        win.title("人工抽检 · 低置信与未定类复核")
        win.configure(bg=theme.PANEL)
        win.transient(self.root)
        win.geometry(f"{px(720)}x{px(560)}")
        tk.Label(win, text="人工抽检（只处理低置信 / 未定类 / 本体校验 / 找框失败）",
                 bg=theme.PANEL, fg=theme.TEXT, font=FONT_H).pack(anchor="w", padx=px(14), pady=(px(12), px(2)))
        tk.Label(win, text="「定类为」把该轨迹归入所选物料并重写受影响帧；「忽略」仅消除复核标记。",
                 bg=theme.PANEL, fg=theme.DIM, font=FONT_S, wraplength=px(680), justify="left").pack(
            anchor="w", padx=px(14))
        body = tk.Frame(win, bg=theme.PANEL)
        body.pack(fill="both", expand=True, padx=px(14), pady=px(8))
        canvas = tk.Canvas(body, bg=theme.PANEL, highlightthickness=0)
        sb = ttk.Scrollbar(body, style="Slim.Vertical.TScrollbar", command=canvas.yview)
        inner = tk.Frame(canvas, bg=theme.PANEL)
        inner.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        win_id = canvas.create_window((0, 0), window=inner, anchor="nw")
        # 内容宽度锁定为画布宽：宽裁剪图不再把卡片撑出可视区（否则右侧被裁且无横向滚动）
        canvas.bind("<Configure>", lambda e: (canvas.itemconfigure(win_id, width=e.width),
                                              canvas.configure(scrollregion=canvas.bbox("all"))))
        canvas.configure(yscrollcommand=sb.set)
        canvas.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        canvas.bind_all("<MouseWheel>", lambda e: canvas.yview_scroll(int(-e.delta / 120), "units"))
        self._review_photos = []
        fmap = self._review_frame_map()

        def crop_label(parent, rel, box):
            ph = self._review_crop_photo(fmap, rel, box)
            if ph is None:
                tk.Label(parent, text="（无视图）", bg=theme.PANEL, fg=theme.DIM, font=FONT_S).pack()
                return
            self._review_photos.append(ph)
            tk.Label(parent, image=ph, bg=theme.PANEL).pack()

        def conclude(res_, item, decision, cls=None):
            affected = self._apply_review_decision(res_, item, decision, cls)
            if affected is None:
                return
            if affected:
                self._rewrite_review_labels(res_, affected)
            self._persist_v2_result(res_)
            self._refresh_counts()
            self._refresh_classes()
            self._refresh_list()
            self._refresh_status()
            self._refresh_manifest_label()
            render()

        def render():
            for w in inner.winfo_children():
                w.destroy()
            self._review_photos = []
            items = res.get("review") or []
            if not items:
                tk.Label(inner, text="全部复核完成 ✓", bg=theme.PANEL, fg=theme.GREEN,
                         font=FONT_B).pack(pady=px(20))
                return
            for item in items:
                card = tk.Frame(inner, bg=theme.FIELD, highlightthickness=1,
                                highlightbackground=theme.BORDER)
                card.pack(fill="x", pady=px(6))
                kind = item.get("kind")
                reasons = "、".join(str(x) for x in (item.get("reasons") or []))
                title = (f"物料 {item.get('name')} · 本体校验" if kind == "ontology"
                         else f"轨迹 {item.get('track_id')}")
                tk.Label(card, text=f"{title} · {reasons}",
                         bg=theme.FIELD, fg=theme.YELLOW, font=FONT_B, anchor="w",
                         wraplength=px(660), justify="left").pack(
                    fill="x", padx=px(10), pady=(px(8), px(4)))
                if kind == "ontology":
                    btns = tk.Frame(card, bg=theme.FIELD)
                    btns.pack(fill="x", padx=px(10), pady=px(8))
                    self._btn(btns, "忽略", lambda it=item: conclude(res, it, "ignore"),
                              style="Small.TButton").pack(side="left")
                elif kind == "failed_frame":
                    tk.Label(card, text=f"帧 {item.get('frame')} 找框失败，需人工补标",
                             bg=theme.FIELD, fg=theme.DIM, font=FONT_S, anchor="w").pack(
                        fill="x", padx=px(10))
                    btns = tk.Frame(card, bg=theme.FIELD)
                    btns.pack(fill="x", padx=px(10), pady=px(8))
                    def goto(it=item):
                        rel = it.get("frame")
                        for i, p in enumerate(self.images):
                            if self._img_display_name(p) == rel:
                                self.load_image(i)
                                win.destroy()
                                return
                    self._btn(btns, "去标注", goto, style="Small.TButton").pack(side="left")
                    self._btn(btns, "忽略", lambda it=item: conclude(res, it, "ignore"),
                              style="Small.TButton").pack(side="left", padx=(px(6), 0))
                else:
                    v = (item.get("views") or [{}])[0]
                    crop_label(card, v.get("frame"), v.get("box"))
                    btns = tk.Frame(card, bg=theme.FIELD)
                    btns.pack(fill="x", padx=px(10), pady=px(8))
                    tk.Label(btns, text="定类为", bg=theme.FIELD, fg=theme.DIM, font=FONT_S).pack(side="left")
                    cvar = tk.StringVar(value=self.classes[0] if self.classes else "")
                    cb = ttk.Combobox(btns, textvariable=cvar, values=list(self.classes),
                                      width=18, state="readonly", font=FONT_S)
                    cb.pack(side="left", padx=px(6))
                    self._btn(btns, "确定", lambda it=item, cv=cvar: conclude(
                        res, it, "assign", cv.get()), green=True,
                        style="Small.TButton").pack(side="left")
                    self._btn(btns, "忽略", lambda it=item: conclude(res, it, "ignore"),
                              style="Small.TButton").pack(side="left", padx=(px(6), 0))
        render()
        win.bind("<Escape>", lambda e: win.destroy())
        win.bind("<Destroy>", lambda e: canvas.unbind_all("<MouseWheel>"))
        win.focus_set()

    def _show_kind_vocab_win(self, parent, on_change):
        """品类维护：项目品类词表增删改合并；在用物料按归一品类同步改归并持久化。"""
        px = self._px
        pid = self._project_id()
        if not pid:
            messagebox.showinfo("品类维护", "品类词表按项目隔离，请先打开项目。", parent=parent)
            return
        win = tk.Toplevel(parent)
        win.title("品类维护")
        win.configure(bg=theme.PANEL)
        win.geometry(f"{px(420)}x{px(480)}")
        win.transient(parent)
        tk.Label(win, text="品类词表（物料列表按品类树形分组；删/改/合并时在用物料同步改归）",
                 bg=theme.PANEL, fg=theme.DIM, font=FONT_S, wraplength=px(380),
                 justify="left").pack(anchor="w", padx=px(10), pady=(px(10), px(6)))
        lb = tk.Listbox(win, selectmode="extended", bg=theme.FIELD, fg=theme.TEXT, font=FONT_S,
                        bd=0, highlightthickness=1, highlightbackground=theme.BORDER,
                        selectbackground=theme.GREEN_DIM, selectforeground=theme.GREEN,
                        activestyle="none")
        lb.pack(fill="both", expand=True, padx=px(10))
        bar = tk.Frame(win, bg=theme.PANEL)
        bar.pack(fill="x", padx=px(10), pady=px(10))

        def vocab():
            return self.project_store.kind_vocab(pid)

        def counts(words):
            cnt = {w: 0 for w in words}
            for n in self.classes:
                k = normalize_kind((self.material_metas.get(n) or {}).get("kind", ""),
                                   n, words)
                if k in cnt:
                    cnt[k] += 1
            return cnt

        def refresh():
            words = vocab()
            cnt = counts(words)
            lb.delete(0, "end")
            for w in words:
                lb.insert("end", f"{w}（{cnt.get(w, 0)} 类）")
            on_change()

        def selected():
            words = vocab()
            return [words[i] for i in lb.curselection()]

        def ask(title, prompt, initial=""):
            dlg = tk.Toplevel(win)
            dlg.title(title)
            dlg.configure(bg=theme.PANEL)
            dlg.transient(win)
            dlg.resizable(False, False)
            tk.Label(dlg, text=prompt, bg=theme.PANEL, fg=theme.TEXT, font=FONT_S,
                     wraplength=px(320), justify="left").pack(
                anchor="w", padx=px(16), pady=(px(12), px(6)))
            var = tk.StringVar(value=initial)
            e = tk.Entry(dlg, textvariable=var, width=24, bg=theme.FIELD, fg=theme.TEXT,
                         insertbackground=theme.TEXT, bd=0, relief="flat", highlightthickness=1,
                         highlightbackground=theme.BORDER, highlightcolor=theme.GREEN, font=FONT_S)
            e.pack(fill="x", padx=px(16), ipady=px(4))
            row = tk.Frame(dlg, bg=theme.PANEL)
            row.pack(fill="x", padx=px(16), pady=px(12))
            res = {"v": None}

            def ok():
                res["v"] = var.get().strip()
                dlg.destroy()
            self._btn(row, "确定", ok, green=True).pack(side="right")
            self._btn(row, "取消", dlg.destroy).pack(side="right", padx=(0, px(8)))
            e.bind("<Return>", lambda ev: ok())
            dlg.bind("<Escape>", lambda ev: dlg.destroy())
            dlg.grab_set()
            e.focus_set()
            win.wait_window(dlg)
            return res["v"] or None

        def reassign(mapping, old_words):
            changed = False
            for n in self.classes:
                meta = self.material_metas.setdefault(n, {})
                k = normalize_kind(meta.get("kind", ""), n, old_words)
                if k in mapping and meta.get("kind") != mapping[k]:
                    meta["kind"] = mapping[k]
                    changed = True
            if changed:
                self.save_classes(silent=True)

        def check_word(w, allow_existing=True):
            if not w:
                return False
            if allow_existing and w in vocab():
                return True
            if is_invalid_kind(w) or not is_valid_new_kind(w):
                messagebox.showwarning(
                    "品类维护",
                    "品类词须为 2~4 字具体中文词，不能为空，也不能是“其他/未知/未分类”。",
                    parent=win)
                return False
            return True

        def add():
            w = ask("新增品类", "品类词（2~4 字具体上位词，不含「其他」）：")
            if not w or not check_word(w):
                return
            if self.project_store.kind_vocab_add(pid, w):
                self.log(f"品类词表新增：{w}")
                refresh()

        def rename():
            sel = selected()
            if len(sel) != 1:
                messagebox.showinfo("改名", "请选中一个品类词。", parent=win)
                return
            old = sel[0]
            new = ask("品类改名", f"「{old}」改名为：", old)
            if not new or new == old or not check_word(new):
                return
            old_words = vocab()
            if self.project_store.kind_vocab_rename(pid, old, new):
                reassign({old: new}, old_words)
                self.log(f"品类改名：{old} → {new}")
                refresh()

        def remove():
            sel = selected()
            if not sel:
                return
            cnt = counts(vocab())
            used_sel = [w for w in sel if cnt.get(w, 0) > 0]
            if used_sel:
                target = ask(
                    "删除品类",
                    f"「{'、'.join(used_sel)}」下仍有在用物料，不能改归「其他」。\n"
                    "请填写迁移目标品类词（2~4 字具体词）：", "")
                if not target:
                    return
                if target in sel or not check_word(target, allow_existing=True):
                    messagebox.showwarning("删除品类", "迁移目标不能是被删除的词。", parent=win)
                    return
                msg = (f"删除品类词：{'、'.join(sel)}？\n"
                       f"{sum(cnt.get(w, 0) for w in used_sel)} 个在用物料将改归「{target}」。")
            else:
                target = None
                msg = f"删除品类词：{'、'.join(sel)}？"
            if not messagebox.askyesno("删除品类", msg, parent=win):
                return
            old_words = vocab()
            removed = []
            for w in sel:
                if w in used_sel:
                    if self.project_store.kind_vocab_remove(pid, w, migrate_to=target):
                        removed.append(w)
                else:
                    if self.project_store.kind_vocab_remove(pid, w):
                        removed.append(w)
            if used_sel and target:
                reassign({w: target for w in removed if w in used_sel}, old_words)
            if removed:
                self.log(f"品类词表删除：{'、'.join(removed)}")
            refresh()

        def merge():
            sel = selected()
            if not sel:
                messagebox.showinfo("合并", "请选中要合并的品类词（可多选）。", parent=win)
                return
            target = ask("合并品类", f"将「{'、'.join(sel)}」合并到哪个品类词？", sel[0])
            if not target or not check_word(target):
                return
            old_words = vocab()
            if self.project_store.kind_vocab_merge(pid, sel, target):
                reassign({w: target for w in sel if w != target}, old_words)
                self.log(f"品类合并：{'、'.join(sel)} → {target}")
                refresh()

        for txt, fn in (("新增", add), ("改名", rename), ("删除", remove), ("合并", merge)):
            self._btn(bar, txt, fn, style="Small.TButton").pack(side="left", padx=(0, px(6)))
        refresh()
        win.bind("<Escape>", lambda e: win.destroy())

    def _show_tracks_win(self):
        """轨迹浏览：全部短轨列表（类/框数/帧范围/复核），选中看最佳视角与成员裁剪，
        双击或「跳到首帧并高亮」定位到对应帧并在画布高亮该轨迹成员框。"""
        px = self._px
        tracks = (self.ai_manifest or {}).get("tracks") or []
        if not tracks:
            messagebox.showinfo("轨迹", "暂无轨迹数据，先跑一次 AI 批量标注。", parent=self.root)
            return
        by_id = {str(tr.get("track_id")): tr for tr in tracks}
        fmap = self._review_frame_map()
        win = tk.Toplevel(self.root)
        win.title("轨迹浏览")
        win.configure(bg=theme.PANEL)
        win.geometry(f"{px(900)}x{px(560)}")
        top = tk.Frame(win, bg=theme.PANEL)
        top.pack(fill="x", padx=px(10), pady=(px(10), px(4)))
        tk.Label(top, text="筛选", bg=theme.PANEL, fg=theme.DIM, font=FONT_S).pack(side="left")
        fvar = tk.StringVar(value="全部")
        cb = ttk.Combobox(top, textvariable=fvar, state="readonly", width=18,
                          values=["全部", "待复核"] + list(self.classes), font=FONT_S)
        cb.pack(side="left", padx=px(6))
        cnt_var = tk.StringVar()
        tk.Label(top, textvariable=cnt_var, bg=theme.PANEL, fg=theme.DIM, font=FONT_S).pack(
            side="left", padx=px(8))
        tk.Label(top, text="双击行：跳到首帧并高亮成员框", bg=theme.PANEL, fg=theme.DIM,
                 font=FONT_S).pack(side="right")
        body = tk.Frame(win, bg=theme.PANEL)
        body.pack(fill="both", expand=True, padx=px(10), pady=px(6))
        left = tk.Frame(body, bg=theme.PANEL)
        left.pack(side="left", fill="both", expand=True)
        st = ttk.Style(win)
        st.configure("Tracks.Treeview", background=theme.FIELD, foreground=theme.TEXT,
                     fieldbackground=theme.FIELD, font=FONT_S, rowheight=px(22))
        st.map("Tracks.Treeview", background=[("selected", theme.GREEN_DIM)],
               foreground=[("selected", theme.GREEN)])
        tree = ttk.Treeview(left, columns=("cls", "n", "span", "rev"), show="headings",
                            selectmode="browse", style="Tracks.Treeview")
        for c, t, w in (("cls", "类", 130), ("n", "框数", 50),
                        ("span", "帧范围", 180), ("rev", "复核", 150)):
            tree.heading(c, text=t)
            tree.column(c, width=px(w), anchor="w")
        tsb = ttk.Scrollbar(left, orient="vertical", command=tree.yview,
                            style="Slim.Vertical.TScrollbar")
        tree.configure(yscrollcommand=tsb.set)
        tsb.pack(side="right", fill="y")
        tree.pack(side="left", fill="both", expand=True)
        right = tk.Frame(body, bg=theme.PANEL, width=px(360))
        right.pack(side="right", fill="both", padx=(px(10), 0))
        right.pack_propagate(False)
        info_var = tk.StringVar(value="选中一条轨迹")
        tk.Label(right, textvariable=info_var, bg=theme.PANEL, fg=theme.TEXT, font=FONT_S,
                 wraplength=px(340), justify="left").pack(anchor="w")
        preview = tk.Label(right, bg=theme.FIELD, fg=theme.DIM, font=FONT_S, text="（无视图）")
        preview.pack(fill="x", pady=px(6))
        tk.Label(right, text="成员裁剪（点击跳帧）", bg=theme.PANEL, fg=theme.DIM,
                 font=FONT_S).pack(anchor="w")
        strip = tk.Frame(right, bg=theme.PANEL)
        strip.pack(fill="both", expand=True)
        btns = tk.Frame(right, bg=theme.PANEL)
        btns.pack(fill="x", pady=px(8))
        self._track_photos = []

        def jump(rel, tr):
            for i, p in enumerate(self.images):
                if self._img_display_name(p) == rel:
                    self.load_image(i)
                    self.track_hl = [list(m["box"]) for m in tr.get("members") or []
                                     if m.get("frame") == rel]
                    self._redraw()
                    return

        def show(tr):
            self._track_photos = []
            for w in strip.winfo_children():
                w.destroy()
            members = tr.get("members") or []
            rev = "、".join(tr.get("review") or []) or "无"
            info_var.set(f"轨迹 {tr.get('track_id')} · {tr.get('class') or '未定类'}"
                         f" · {len(members)} 框\n复核：{rev}")
            v = (tr.get("views") or [{}])[0]
            ph = self._review_crop_photo(fmap, v.get("frame"), v.get("box"), height=px(140))
            if ph is None:
                preview.configure(image="", text="（无视图）")
            else:
                self._track_photos.append(ph)
                preview.configure(image=ph, text="")
            for i, m in enumerate(members[:12]):
                mph = self._review_crop_photo(fmap, m.get("frame"), m.get("box"), height=px(64))
                if mph is None:
                    continue
                self._track_photos.append(mph)
                b = tk.Button(strip, image=mph, bg=theme.FIELD, bd=0, relief="flat",
                              activebackground=theme.GREEN_DIM, cursor="hand2",
                              command=lambda r=m.get("frame"), t=tr: jump(r, t))
                b.grid(row=i // 3, column=i % 3, padx=px(3), pady=px(3))
            if len(members) > 12:
                tk.Label(strip, text=f"…共{len(members)}框", bg=theme.PANEL, fg=theme.DIM,
                         font=FONT_S).grid(row=4, column=0, sticky="w", padx=px(3))

        def refresh():
            tree.delete(*tree.get_children())
            f = fvar.get()
            n = 0
            for tr in tracks:
                cls = tr.get("class") or "未定类"
                rev = tr.get("review") or []
                if f == "待复核" and not rev:
                    continue
                if f not in ("全部", "待复核") and cls != f:
                    continue
                members = tr.get("members") or []
                fr = [Path(str(m.get("frame") or "")).name for m in members]
                span = (fr[0] + " … " + fr[-1]) if fr else "-"
                tree.insert("", "end", iid=str(tr.get("track_id")),
                            values=(cls, len(members), span, "、".join(rev) or "—"))
                n += 1
            cnt_var.set(f"{n} 条轨迹")

        def sel(_e=None):
            it = tree.focus()
            if it and it in by_id:
                show(by_id[it])

        def locate(_e=None):
            tr = by_id.get(tree.focus())
            if tr and tr.get("members"):
                jump(tr["members"][0].get("frame"), tr)

        self._btn(btns, "跳到首帧并高亮", locate, green=True,
                  style="Small.TButton").pack(side="left")
        tree.bind("<<TreeviewSelect>>", sel)
        tree.bind("<Double-Button-1>", locate)
        cb.bind("<<ComboboxSelected>>", lambda e: refresh())
        refresh()
        kids = tree.get_children()
        if kids:
            tree.focus(kids[0])
            tree.selection_set(kids[0])
            sel()

        def close():
            self.track_hl = []
            self._redraw()
            win.destroy()
        win.bind("<Escape>", lambda e: close())
        win.protocol("WM_DELETE_WINDOW", close)
