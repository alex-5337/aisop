"""物料增删改合：新增、复制、属性编辑、合并与删除，及属性/合并弹窗。"""

import tkinter as tk
from PIL import Image
from ltcore.config import ONTOLOGY_KIND_PRESETS
from ltcore.llm_v2 import is_invalid_kind, is_valid_new_kind
from ltcore.media import ONTOLOGY_COLUMNS
from pathlib import Path
from tkinter import messagebox

from .. import theme
from ..theme import FONT_B, FONT_H, FONT_S
from ..widgets import DarkCombo


class MaterialCrudMixin:
    """物料增删改合：新增、复制、属性编辑、合并与删除，及属性/合并弹窗。"""

    def _remember_kind(self, word):
        """属性窗里输入的品类词若不在项目词表，自动并入词表（成为独立分组）。
        非法品类（空 / 其他 / 未知 / 未分类 / 空泛词）拒绝写入并返回空串。"""
        w = (word or "").strip()
        if not w or is_invalid_kind(w):
            return ""
        pid = self._project_id()
        if not pid:
            return w if (w in ONTOLOGY_KIND_PRESETS or is_valid_new_kind(w)) else ""
        try:
            vocab = self.project_store.kind_vocab(pid)
            if w not in vocab:
                if not self.project_store.kind_vocab_add(pid, w):
                    return ""
                self.log(f"品类词表新增：{w}")
        except Exception as e:
            self.log(f"品类词表写入失败：{e}")
            return ""
        return w

    def add_class(self):
        name = self.class_entry.get().strip()
        if not name:
            self.log("请先输入物料名再点「添加」")
            self.class_entry.focus_set()
            return
        if name in self.classes:
            self.log(f"物料已存在：{name}")
            return
        val = self._ask_material_props(name, "", {}, is_new=True)
        if not val:
            return
        new_name, desc, meta = val
        new_name = new_name.strip()
        if not new_name:
            return
        if new_name in self.classes:
            messagebox.showwarning("名称重复", f"物料「{new_name}」已存在，请使用另一个名称。",
                                   parent=self.root)
            return
        if meta.get("kind"):
            meta["kind"] = self._remember_kind(meta["kind"])
        self.classes.append(new_name)
        self.material_descs[new_name] = desc
        self.material_metas[new_name] = meta if meta else {}
        self.counts.append(0)
        self.sel_class = len(self.classes) - 1
        self.class_entry.delete(0, "end")
        self._refresh_classes()
        self._refresh_status()
        self.save_classes(silent=True)
        if self.project_root is not None:
            self._load_manifest()
        kind_txt = f"（品类:{meta['kind']}）" if meta.get("kind") else ""
        self.log(f"已新增物料：{new_name}{kind_txt}")

    def copy_class(self, idx=None):
        """复制选中物料：生成新条目并继承说明与本体属性，不复制标注框。"""
        if idx is None:
            sel = self._tree_sel_indices()
            if not sel:
                self.log("请先在物料列表中选中一个物料，再点复制按钮")
                return
            idx = sel[0]
        if not (0 <= idx < len(self.classes)):
            return
        orig = self.classes[idx]
        base = f"{orig}_副本"
        new = base
        k = 2
        while new in self.classes:
            new = f"{base}{k}"
            k += 1
        self.classes.append(new)
        self.material_descs[new] = self.material_descs.get(orig, "")
        self.material_metas[new] = dict(self.material_metas.get(orig) or {})
        self.counts.append(0)
        self.sel_class = len(self.classes) - 1
        self.save_classes(silent=True)
        self._refresh_classes()
        self._refresh_box_class()
        self.log(f"已复制物料：{orig} → {new}（编号 {self.sel_class + 1}，"
                 f"已继承说明与属性，未复制标注框；可双击改名）")

    def edit_class_properties(self, idx=None):
        """编辑物料属性：名称、说明及本体本质属性（品类/材质/形态/结构/用途）。"""
        if idx is None:
            sel = self._tree_sel_indices()
            if len(sel) != 1:
                self.log("请先在物料列表中选中一个物料，再点「属性」编辑（也可双击物料）")
                return
            idx = sel[0]
        if not (0 <= idx < len(self.classes)):
            return
        old_name = self.classes[idx]
        cur_meta = dict(self.material_metas.get(old_name) or {})
        cur_desc = self.material_descs.get(old_name, "")
        val = self._ask_material_props(old_name, cur_desc, cur_meta,
                                       ref_path=self._class_ref_path(old_name))
        if not val:
            return
        new_name, desc, meta = val
        if meta.get("kind"):
            meta["kind"] = self._remember_kind(meta["kind"])
        if new_name != old_name:
            if new_name in self.classes:
                messagebox.showwarning("名称重复", f"物料「{new_name}」已存在，请使用另一个名称。",
                                       parent=self.root)
                return
            self.classes[idx] = new_name
            self.material_descs.pop(old_name, None)
            self.material_metas.pop(old_name, None)
            if self.project_root is not None:
                try:
                    pid = self._project_id()
                    if pid:
                        self.project_store.rename_alias_canonical(pid, old_name, new_name)
                except Exception:
                    pass
        self.material_descs[new_name] = desc
        if meta:
            self.material_metas[new_name] = meta
        else:
            self.material_metas.pop(new_name, None)
        self.save_classes(silent=True)
        self._refresh_classes()
        self._refresh_status()
        if self.project_root is not None:
            self._load_manifest()  # 物料描述/元数据变化后刷新基准视图
        meta_txt = "，".join(f"{zh}:{meta[k]}" for k, zh in ONTOLOGY_COLUMNS if meta.get(k))
        renamed = f"（{old_name} → {new_name}）" if new_name != old_name else ""
        self.log(f"已更新物料属性：{new_name}{renamed}"
                 + (f"（{meta_txt}）" if meta_txt else "（未填本体属性）"))

    def _ask_material_props(self, name, desc, meta, ref_path=None, is_new=False):
        """物料属性编辑窗（is_new=True 为新增物料）：返回 (名称, 说明, 元数据dict) 或 None。"""
        px = self._px
        win = tk.Toplevel(self.root)
        win.title("新增物料" if is_new else "物料属性")
        win.configure(bg=theme.PANEL)
        win.transient(self.root)
        win.resizable(False, False)
        preview_wrap = tk.Frame(win, bg=theme.PANEL)
        preview_wrap.pack(fill="x")
        self._mat_props_ctl = None

        def build_preview(items, focus_idx=0):
            old = getattr(self, "_mat_props_ctl", None)
            if old is not None:
                try:
                    old["cancel"]()
                except Exception:
                    pass
            self._mat_props_ctl = None
            for w in preview_wrap.winfo_children():
                w.destroy()
            if not items:
                if not is_new:
                    tk.Label(preview_wrap, text="暂无示例图（该物料还没有标注框）",
                             bg=theme.PANEL, fg=theme.DIM, font=FONT_S, anchor="w").pack(
                        fill="x", padx=px(16), pady=(px(12), 0))
                return
            top_row = tk.Frame(preview_wrap, bg=theme.PANEL)
            top_row.pack(fill="x", padx=px(16), pady=(px(12), 0))
            hrow = tk.Frame(top_row, bg=theme.PANEL)
            hrow.pack(fill="x")
            tk.Frame(hrow, bg=theme.GREEN, width=px(3), height=px(14)).pack(
                side="left", padx=(0, px(6)))
            tk.Label(hrow, text="示意图", bg=theme.PANEL, fg=theme.TEXT, font=FONT_B).pack(side="left")
            ci = self.classes.index(name) if name in getattr(self, "classes", []) else -1
            total_boxes = (int(self.counts[ci])
                           if 0 <= ci < len(getattr(self, "counts", [])) else len(items))
            tk.Label(hrow, text=f" · {name}（代表 {len(items)} 张 / 标注 ", bg=theme.PANEL,
                     fg=theme.DIM, font=FONT_S).pack(side="left")
            cnt_lbl = tk.Label(hrow, text=f"{total_boxes} 框", bg=theme.PANEL,
                               fg=theme.GREEN, font=FONT_B, cursor="hand2")
            cnt_lbl.pack(side="left")
            cnt_lbl.bind("<Button-1>",
                         lambda e, n=name, p=win: self.open_all_class_boxes(n, parent=p))
            self._attach_tip(cnt_lbl, "点击数字查看该物料全部 %d 个标注框" % total_boxes)
            tk.Label(hrow, text="）", bg=theme.PANEL, fg=theme.DIM,
                     font=FONT_S).pack(side="left")
            tk.Label(hrow, text="等比不拉伸 · 右上角 × 移除",
                     bg=theme.PANEL, fg=theme.MUTED, font=FONT_S).pack(side="right")
            holder = tk.Frame(top_row, bg=theme.PANEL)
            holder.pack(fill="x", pady=(px(6), 0))

            def on_del(sample):
                ctl0 = getattr(self, "_mat_props_ctl", None)
                cur = ctl0["state"]["i"] if ctl0 else 0
                if not self._hide_ref_sample(name, sample):
                    return
                rest = self._material_samples(name)
                build_preview(rest, min(cur, max(0, len(rest) - 1)))

            ctl = self._build_ref_carousel(
                holder, items, px(240), px(160), on_open=None, anchor="center",
                on_delete=on_del,
                tip="示意图轮播（从原图按标注框裁出，等比不拉伸）；左右箭头翻看，"
                    "右上角 × 移除不适合的示意图")
            self._mat_props_ctl = ctl
            if ctl is not None and focus_idx > 0:
                ctl["show"](focus_idx)

        if not is_new:
            init_items = []
            try:
                init_items = list(self._material_samples(name))
            except Exception:
                init_items = []
            if not init_items and ref_path:
                try:
                    with Image.open(ref_path) as src:
                        init_items = [{"img": None, "box": None,
                                       "ref": Path(ref_path).name,
                                       "crop": src.convert("RGB")}]
                except Exception:
                    init_items = []
            build_preview(init_items, 0)
        body = tk.Frame(win, bg=theme.PANEL)
        body.pack(fill="both", expand=True, padx=px(16), pady=px(14))
        body.columnconfigure(1, weight=1)
        tk.Label(body, text="新增物料" if is_new else "编辑物料属性",
                 bg=theme.PANEL, fg=theme.TEXT, font=FONT_H).grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, px(2)))
        tk.Label(body, text="品类/材质/形态/结构/用途 属本体本质属性，跨照片稳定，用于区分物料与命名；"
                           "不要填颜色、大小、方位、动作等随照片变化的偶然属性。",
                 bg=theme.PANEL, fg=theme.DIM, font=FONT_S, wraplength=px(440), justify="left").grid(
            row=1, column=0, columnspan=2, sticky="w", pady=(0, px(8)))

        def _field(row, label, value):
            tk.Label(body, text=label, bg=theme.PANEL, fg=theme.DIM, font=FONT_S).grid(
                row=row, column=0, sticky="w", pady=px(4))
            var = tk.StringVar(value=value or "")
            ent = tk.Entry(body, textvariable=var, width=36, bg=theme.FIELD, fg=theme.TEXT,
                           insertbackground=theme.TEXT, bd=0, relief="flat", highlightthickness=1,
                           highlightbackground=theme.BORDER, highlightcolor=theme.GREEN, font=FONT_S)
            ent.grid(row=row, column=1, sticky="ew", padx=(px(10), 0), pady=px(4), ipady=px(4))
            return var, ent

        name_var, name_ent = _field(2, "物料名称", name)
        desc_var, _ = _field(3, "说明（可选）", desc)
        hint_map = {
            "kind": "品类路径：大类-中类-小类（如 机械件-紧固件-螺钉）",
            "material": "材质（如 纸质 / 塑料 / 金属 / 泡沫）",
            "form": "形态（如 方形 / 长条形 / 圆柱形 / 片状）",
            "structure": "结构（如 带盖 / 带孔 / 折叠 / 捆扎，可空）",
            "function": "用途（如 包装 / 承载 / 分隔 / 固定，可空）",
        }
        meta_vars = {}
        pid = self._project_id()
        try:
            kind_words = list(self.project_store.kind_vocab(pid)) if pid else []
        except Exception:
            kind_words = []
        for i, (key, zh) in enumerate(ONTOLOGY_COLUMNS):
            row = 4 + i
            if key == "kind":
                tk.Label(body, text=zh, bg=theme.PANEL, fg=theme.DIM, font=FONT_S).grid(
                    row=row, column=0, sticky="w", pady=px(4))
                var = tk.StringVar(value=(meta or {}).get(key, "") or "")
                combo = DarkCombo(body, textvariable=var, width=34)
                combo.configure(values=kind_words)
                combo.grid(row=row, column=1, sticky="ew", padx=(px(10), 0), pady=px(4))
                # 下拉展开时 Enter 只确认选中项，不连带触发窗口「保存」
                combo.entry.unbind("<Return>")

                def _combo_return(_e=None, c=combo):
                    if c._popup is not None and c._shown:
                        c._on_return()
                        return "break"
                    return None

                combo.entry.bind("<Return>", _combo_return)
                self._attach_tip(combo.entry,
                                 "品类：点右侧箭头从项目品类词表选择，或直接输入新词"
                                 "（保存时自动加入词表并作为新分组）")
                meta_vars[key] = var
            else:
                meta_vars[key], _ = _field(row, zh, (meta or {}).get(key, ""))
        tk.Label(body, text="品类可从项目词表下拉选择，也可输入新词（保存时自动加入词表）；"
                           "可选字段留空即可；字段含义：" + "；".join(
            f"{zh}—{hint_map.get(key, zh)}" for key, zh in ONTOLOGY_COLUMNS),
            bg=theme.PANEL, fg=theme.DIM, font=FONT_S, wraplength=px(480),
            justify="left").grid(row=4 + len(ONTOLOGY_COLUMNS), column=0, columnspan=2,
                                 sticky="w", pady=(px(4), 0))
        result = {"val": None}

        def ok(_e=None):
            nm = name_var.get().strip()
            if not nm:
                messagebox.showwarning("物料名称不能为空", "请填写物料名称。", parent=win)
                name_ent.focus_set()
                return
            m = {k: v.get().strip() for k, v in meta_vars.items() if v.get().strip()}
            kind_val = m.get("kind", "").strip()
            vocab = list(kind_words) if pid else list(ONTOLOGY_KIND_PRESETS)
            if (is_invalid_kind(kind_val)
                    or (kind_val not in vocab and kind_val not in ONTOLOGY_KIND_PRESETS
                        and not is_valid_new_kind(kind_val))):
                messagebox.showwarning(
                    "品类无效",
                    "品类须填写大类-中类-小类三级路径（每段 2~4 字，用 - 连接，如 机械件-紧固件-螺钉；"
                    "旧单段品类词仍兼容），不能为空或“其他/未知/未分类”。",
                    parent=win)
                if "kind" in meta_vars:
                    combo = None
                    for ch in body.winfo_children():
                        if isinstance(ch, DarkCombo):
                            combo = ch
                            break
                    if combo is not None:
                        combo.focus_set()
                return
            result["val"] = (nm, desc_var.get().strip(), m)
            win.destroy()

        btns = tk.Frame(body, bg=theme.PANEL)
        btns.grid(row=5 + len(ONTOLOGY_COLUMNS), column=0, columnspan=2, sticky="ew",
                  pady=(px(12), 0))
        self._btn(btns, "保存", ok, green=True).pack(side="right")
        self._btn(btns, "取消", win.destroy).pack(side="right", padx=(0, px(8)))
        win.bind("<Return>", ok)
        win.bind("<Escape>", lambda e: win.destroy())
        win.update_idletasks()
        w = max(px(520), win.winfo_reqwidth())
        h = win.winfo_reqheight()
        x = max(0, self.root.winfo_rootx() + (self.root.winfo_width() - w) // 2)
        y = max(0, self.root.winfo_rooty() + (self.root.winfo_height() - h) // 2)
        win.geometry(f"{w}x{h}+{x}+{y}")
        win.grab_set()
        win.focus_set()
        self.root.wait_window(win)
        return result["val"]

    def _ask_merge_target(self, names):
        """合并物料：弹出深色小窗选择保留的主名，返回主名或 None。"""
        px = self._px
        win = tk.Toplevel(self.root)
        win.title("合并物料")
        win.configure(bg=theme.PANEL)
        win.transient(self.root)
        win.resizable(False, False)
        tk.Label(win, text="合并物料", bg=theme.PANEL, fg=theme.TEXT, font=FONT_H).pack(
            anchor="w", padx=px(16), pady=(px(14), px(2)))
        tk.Label(win, text="选中的物料视为同一种，其余物料的标注框将统一改为所选主名：",
                 bg=theme.PANEL, fg=theme.DIM, font=FONT_S).pack(anchor="w", padx=px(16))
        lb = tk.Listbox(win, bg=theme.FIELD, fg=theme.TEXT, font=FONT_S, bd=0, highlightthickness=1,
                        highlightbackground=theme.BORDER, highlightcolor=theme.GREEN,
                        selectbackground=theme.GREEN_DIM, selectforeground=theme.GREEN,
                        activestyle="none", exportselection=False,
                        height=min(len(names), 8), width=30)
        lb.pack(fill="x", padx=px(16), pady=(px(8), px(4)))
        for n in names:
            lb.insert("end", n)
        lb.selection_set(0)
        result = {"name": None}

        def ok(_e=None):
            sel = lb.curselection()
            if sel:
                result["name"] = names[sel[0]]
            win.destroy()

        row = tk.Frame(win, bg=theme.PANEL)
        row.pack(fill="x", padx=px(16), pady=px(14))
        self._btn(row, "合并", ok, green=True).pack(side="right")
        self._btn(row, "取消", win.destroy).pack(side="right", padx=(0, px(8)))
        lb.bind("<Double-Button-1>", ok)
        win.bind("<Return>", ok)
        win.bind("<Escape>", lambda e: win.destroy())
        win.update_idletasks()
        w = max(px(340), win.winfo_reqwidth())
        h = win.winfo_reqheight()
        x = max(0, self.root.winfo_rootx() + (self.root.winfo_width() - w) // 2)
        y = max(0, self.root.winfo_rooty() + (self.root.winfo_height() - h) // 2)
        win.geometry(f"{w}x{h}+{x}+{y}")
        win.grab_set()
        win.focus_set()
        self.root.wait_window(win)
        return result["name"]

    def merge_classes(self):
        """把选中的多个同物异名物料合并为一个：改写全部标注文件并保存，并登记别名。"""
        sel = self._tree_sel_indices()
        if len(sel) < 2:
            self.log("请先在物料列表中选中至少两个要合并的物料（Ctrl/Shift 可多选）")
            return
        names = [self.classes[i] for i in sel if 0 <= i < len(self.classes)]
        target = self._ask_merge_target(names)
        if not target or target not in self.classes:
            return
        target_idx = self.classes.index(target)
        sources = [self.classes.index(n) for n in names
                   if n != target and n in self.classes]
        if not sources:
            return
        src_set = set(sources)
        if self.dirty:
            self.save_labels(silent=True)
        # 旧索引→新索引：被合并类别指向主名的新索引，其余保持相对顺序
        new_index, ni = {}, 0
        for i in range(len(self.classes)):
            if i in src_set:
                continue
            new_index[i] = ni
            ni += 1
        for s in sources:
            new_index[s] = new_index[target_idx]
        changed_boxes = 0
        for p in self.images:
            lp = self._label_path(p)
            if not lp.exists():
                continue
            lines, changed = [], False
            for ln in lp.read_text("utf-8").splitlines():
                f = ln.split()
                if len(f) < 5:
                    continue
                c = int(float(f[0]))
                if c in src_set:
                    changed_boxes += 1
                newc = new_index.get(c, 0)
                if newc != c:
                    changed = True
                f[0] = str(newc)
                lines.append(" ".join(f))
            if changed:
                lp.write_text("".join(k + "\n" for k in lines), "utf-8")
        # 主名描述/元数据：主名没有时借用第一个有内容的来源物料
        desc = self.material_descs.get(target, "")
        meta = dict(self.material_metas.get(target) or {})
        for s in sources:
            sn = self.classes[s]
            if not desc and self.material_descs.get(sn, ""):
                desc = self.material_descs.get(sn, "")
            if not meta and self.material_metas.get(sn):
                meta = dict(self.material_metas.get(sn) or {})
        source_names = [self.classes[s] for s in sources]
        self.classes = [c for i, c in enumerate(self.classes) if i not in src_set]
        self.material_descs = {c: (desc if c == target else self.material_descs.get(c, ""))
                               for c in self.classes}
        self.material_metas = {c: (dict(meta) if c == target
                                   else dict(self.material_metas.get(c) or {}))
                               for c in self.classes}
        self.counts = [0] * len(self.classes)
        if 0 <= self.cur < len(self.images):
            self.boxes = [[new_index.get(b[0], 0), *b[1:]] for b in self.boxes]
        if hasattr(self, "_undo"):
            self._undo = [[[new_index.get(b[0], 0), *b[1:]] for b in snap]
                          for snap in self._undo]
        self.sel_class = max(0, min(self.sel_class, len(self.classes) - 1))
        self.sel_box = -1
        self._invalidate_label_caches()
        self.save_classes(silent=True)
        self._prune_unused_kinds()
        if self.project_root is not None:
            try:
                pid = self._project_id()
                if pid:
                    self.project_store.add_material_aliases(
                        pid, {n: target for n in source_names})
                self._purge_material_artifacts(
                    source_names, rename={n: target for n in source_names})
            except Exception as e:
                self.log(f"别名登记失败：{e}")
        if self.project_root is not None:
            self._load_manifest()  # 别名/物料变更后刷新基准视图
        self._refresh_counts()
        self._refresh_classes()
        self._refresh_list()
        self._redraw()
        self._refresh_status()
        self.log(f"已合并物料：{'、'.join(source_names)} → {target}"
                 f"（改写标注框 {changed_boxes} 个）")

    def delete_class(self):
        sel = self._tree_sel_indices()
        if not sel:
            self.log("请先在物料列表中选中要删除的物料")
            return
        removed = set(sel)
        names = [self.classes[i] for i in sel]
        prompt = (f"删除物料「{names[0]}」及其全部标注框？" if len(names) == 1
                  else f"删除选中的 {len(names)} 个物料及其全部标注框？\n{'、'.join(names)}")
        if not messagebox.askyesno("删除物料", prompt, parent=self.root):
            return
        # 旧索引→新索引映射（跳过被删类别），保证剩余框索引不错位
        new_index, ni = {}, 0
        for i in range(len(self.classes)):
            if i not in removed:
                new_index[i] = ni
                ni += 1
        for p in self.images:
            lp = self._label_path(p)
            if not lp.exists():
                continue
            keep = []
            for ln in lp.read_text("utf-8").splitlines():
                f = ln.split()
                if len(f) < 5:
                    continue
                c = int(float(f[0]))
                if c in removed:
                    continue
                f[0] = str(new_index[c])
                keep.append(" ".join(f))
            lp.write_text("".join(k + "\n" for k in keep), "utf-8")
        self.boxes = [[new_index[b[0]], *b[1:]] for b in self.boxes if b[0] not in removed]
        self.classes = [c for i, c in enumerate(self.classes) if i not in removed]
        for n in names:
            self.material_descs.pop(n, None)
            self.material_metas.pop(n, None)
        if hasattr(self, "_undo"):
            self._undo = [[[new_index[b[0]], *b[1:]] for b in snap if b[0] in new_index]
                          for snap in self._undo]
        self.sel_class = max(0, min(self.sel_class, len(self.classes) - 1))
        self.sel_box = -1
        self._invalidate_label_caches()
        self.save_classes(silent=True)
        self._prune_unused_kinds()
        if self.project_root is not None:
            self._purge_material_artifacts(names)
        if self.project_root is not None:
            self._load_manifest()  # 统一物料清单变更后刷新基准视图
        self._refresh_counts()
        self._refresh_classes()
        self._refresh_list()
        self._redraw()
        self._refresh_status()
        self.log(f"已删除物料「{'、'.join(names)}」及其标注")
