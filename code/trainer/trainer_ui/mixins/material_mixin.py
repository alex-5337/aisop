"""物料与品类管理：增删改、合并、拖动排序、派生文件清理与清单导出。

职责边界：仅包含与「物料与品类管理」相关的方法，不持有独立状态，通过 self 共享 App 状态。
"""

import json
import time
import tkinter as tk
from PIL import Image
from ltcore.config import ONTOLOGY_KIND_PRESETS
from ltcore.llm_v2 import (build_hierarchy, effective_kind_vocab, is_invalid_kind,
                           is_valid_new_kind, normalize_kind)
from ltcore.media import MATERIAL_TEMPLATE_NAME, ONTOLOGY_COLUMNS, read_material_entries, write_classes, write_data_yaml, write_material_template
from ltcore.paths import safe_dir_name
from pathlib import Path
from tkinter import filedialog, font as tkfont, messagebox, ttk

from .. import theme
from ..theme import FONT_B, FONT_H, FONT_S, class_color
from ..widgets import DarkCombo


class MaterialMixin:
    """物料与品类管理：增删改、合并、拖动排序、派生文件清理与清单导出。"""

    def _refresh_classes(self):
        if getattr(self, "_cls_drag", None) and self._cls_drag.get("active"):
            return  # 拖动预览中不重建，避免打乱拖动状态
        tree = self.class_tree
        pid = self._project_id()
        kinds = self.project_store.kind_vocab(pid) if pid else None
        open_state = {iid: bool(tree.item(iid, "open")) for iid in tree.get_children()}
        sel_idx = self._tree_sel_indices()
        tree.delete(*tree.get_children())
        groups = {}
        for i, c in enumerate(self.classes):
            k = normalize_kind((self.material_metas.get(c) or {}).get("kind", ""), c, kinds)
            groups.setdefault(k, []).append(i)
        order = sorted(k for k in groups if k)
        if "" in groups:
            order.append("")  # 未分类（待判定）只作展示分组，不写入 kind
        tree.tag_configure("kindnode", foreground=theme.DIM)
        for k in order:
            idxs = groups[k]
            label = f"{k}（{len(idxs)}）" if k else f"未分类（待判定）（{len(idxs)}）"
            kid = tree.insert("", "end", iid=f"kind:{k}", text=label,
                              open=open_state.get(f"kind:{k}", True), tags=("kindnode",))
            for i in idxs:
                n = self.counts[i] if i < len(self.counts) else 0
                tree.insert(kid, "end", iid=str(i),
                            text=f"{i + 1:>2}  {self.classes[i]}    {n}", tags=(f"cls{i}",))
                tree.tag_configure(f"cls{i}", foreground=class_color(i))
        keep = [str(i) for i in sel_idx if 0 <= i < len(self.classes)]
        if not keep and 0 <= self.sel_class < len(self.classes):
            keep = [str(self.sel_class)]
        if keep:
            tree.selection_set(keep)
            tree.see(keep[0])
        if hasattr(self, "cls_count_label"):
            self.cls_count_label.configure(text=f"共 {len(self.classes)} 个物料")
        self._refresh_class_ref()

    def _prune_unused_kinds(self):
        """物料删除/合并后，清理品类词表里已无物料使用的词（不再保留「其他」兜底桶）。"""
        pid = self._project_id()
        if not pid:
            return []
        try:
            words = self.project_store.kind_vocab(pid)
            used = set()
            for c in self.classes:
                k = normalize_kind((self.material_metas.get(c) or {}).get("kind", ""), c, words)
                if k:
                    used.add(k)
            # 注意：删除全部物料时 used 为空，也必须清空品类词表，不能残留旧品类
            gone = self.project_store.kind_vocab_prune(pid, used)
            if gone:
                self.log(f"品类词表清理（无物料使用）：{'、'.join(gone)}")
            return gone
        except Exception as e:
            self.log(f"品类词表清理失败：{e}")
            return []

    def _purge_material_artifacts(self, removed_names):
        """物料删除/合并后清理其派生内容：示例隐藏记录、参考图、crops 切图与 v2 状态。"""
        removed = {str(n) for n in (removed_names or []) if n}
        pid = self._project_id()
        if not removed or not pid or self.project_root is None:
            return
        root = Path(self.project_root)
        keep = [c for c in self.classes if c not in removed]
        n_ref = n_crop = 0
        # 1) sample_hidden.json：只保留剩余物料的隐藏记录
        try:
            hidden = self._hidden_refs()
            gone = [n for n in list(hidden) if n not in keep]
            if gone:
                for n in gone:
                    hidden.pop(n, None)
                self._save_hidden_refs()
        except Exception as e:
            self.log(f"清理示例隐藏记录失败：{e}")
        # 2) material_refs：只保留仍存在物料对应的参考图
        ref_dir = root / "material_refs"
        if ref_dir.is_dir():
            allowed = {safe_dir_name(c) + ".jpg" for c in keep}
            for p in ref_dir.glob("*.jpg"):
                if p.name in allowed:
                    continue
                try:
                    p.unlink()
                    n_ref += 1
                except OSError:
                    pass
        # 3) v2_state：裁剪掉被删物料的轨迹/词典/待复核等，用剩余轨迹重算 crops 白名单
        st = None
        try:
            raw = self.project_store.get_app_state(f"v2_state_{pid}")
            if raw:
                st = json.loads(raw)
        except Exception:
            st = None
        if not isinstance(st, dict):
            st = None
        refs = set()
        if st is not None:
            refs = self._prune_v2_state(pid, st, removed, keep)
        elif not keep:
            refs = set()
        # 4) crops：删除不再被任何保留轨迹/待复核视图引用的切图（含历史孤儿）
        crop_dir = root / "crops"
        if crop_dir.is_dir() and (st is not None or not keep):
            for p in crop_dir.iterdir():
                if not p.is_file():
                    continue
                if ("crops/" + p.name) in refs:
                    continue
                try:
                    p.unlink()
                    n_crop += 1
                except OSError:
                    pass
        self._ref_hidden_epoch = getattr(self, "_ref_hidden_epoch", 0) + 1
        if n_ref or n_crop:
            self.log(f"已清理物料派生文件：参考图 {n_ref} 张，切图 {n_crop} 张")

    def _prune_v2_state(self, pid, st, removed, keep):
        """按剩余物料裁剪 v2_state 并落库，返回仍被保留视图引用的 crops 相对路径集合。"""
        def _keep_map(d):
            if not isinstance(d, dict):
                return {}
            return {k: v for k, v in d.items() if k in keep}

        st["v2"] = True
        st["names"] = list(keep)
        st["desc"] = _keep_map(st.get("desc"))
        meta = _keep_map(st.get("meta"))
        st["meta"] = meta
        st["refs"] = _keep_map(st.get("refs"))
        st["aliases"] = ({a: c for a, c in st["aliases"].items() if a in keep and c in keep}
                         if isinstance(st.get("aliases"), dict) else {})
        st["dictionary"] = [d for d in (st.get("dictionary") or [])
                            if isinstance(d, dict) and d.get("name") in keep]
        tracks = ([t for t in (st.get("tracks") or [])
                   if isinstance(t, dict) and t.get("class") not in removed] if keep else [])
        st["tracks"] = tracks
        kept_ids = {t.get("track_id") for t in tracks if t.get("track_id") is not None}
        frames = {}
        if keep:
            for fr, items in (st.get("frames") or {}).items():
                if isinstance(items, list):
                    frames[fr] = [it for it in items
                                  if isinstance(it, (list, tuple)) and it and it[0] not in removed]
        st["frames"] = frames
        review = []
        if keep:
            for r in (st.get("review") or []):
                if not isinstance(r, dict):
                    continue
                if r.get("kind") == "ontology":
                    if r.get("name") in removed:
                        continue
                elif r.get("track_id") is not None and r.get("track_id") not in kept_ids:
                    continue
                review.append(r)
        st["review"] = review
        stats = dict(st.get("stats") or {})
        stats["classes"] = len(keep)
        stats["tracks"] = len(tracks)
        stats["review"] = len(review)
        st["stats"] = stats
        kinds = st.get("kinds")
        try:
            vocab = self.project_store.kind_vocab(pid)
            if vocab:
                kinds = list(vocab)
        except Exception:
            pass
        st["kinds"] = kinds or []
        st["hierarchy"] = build_hierarchy(keep, meta, st["kinds"])
        try:
            if keep:
                self.project_store.set_app_state(
                    f"v2_state_{pid}", json.dumps(st, ensure_ascii=False))
            else:
                deleter = getattr(self.project_store, "delete_app_state", None)
                if deleter:
                    deleter(f"v2_state_{pid}")
                    deleter(f"v2_sig_{pid}")
                else:
                    empty = {"v2": True, "names": [], "desc": {}, "meta": {}, "aliases": {},
                             "refs": {}, "frames": {}, "tracks": [], "dictionary": [],
                             "review": [], "stats": {}, "keyframes": [], "kinds": [],
                             "kinds_new": [],
                             "hierarchy": {"parent": {}, "groups": {}, "ungrouped": []}}
                    self.project_store.set_app_state(
                        f"v2_state_{pid}", json.dumps(empty, ensure_ascii=False))
        except Exception as e:
            self.log(f"清理 v2 标注状态失败：{e}")
        refs = set()
        for t in tracks:
            for v in (t.get("views") or []):
                if isinstance(v, dict) and v.get("crop"):
                    refs.add(str(v["crop"]).replace("\\", "/"))
        for r in review:
            for v in (r.get("views") or []):
                if isinstance(v, dict) and v.get("crop"):
                    refs.add(str(v["crop"]).replace("\\", "/"))
        return refs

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

    def _tree_sel_indices(self):
        """树选中项 → 物料索引：叶节点直接取索引，品类节点展开为其全部子物料。"""
        out = []
        for iid in self.class_tree.selection():
            if iid.startswith("kind:"):
                out.extend(int(c) for c in self.class_tree.get_children(iid))
            else:
                out.append(int(iid))
        return sorted(set(out))

    def _on_class_select(self, _e):
        if getattr(self, "_cls_drag", None) and self._cls_drag.get("active"):
            return
        sel = self._tree_sel_indices()
        if sel:
            self.sel_class = sel[0]
        self._refresh_class_ref()

    def _on_class_dblclick(self, e):
        """双击物料叶节点：打开该物料的属性编辑窗口；双击品类节点保持默认开合。"""
        iid = self.class_tree.identify_row(e.y)
        if iid and not iid.startswith("kind:"):
            idx = int(iid)
            if 0 <= idx < len(self.classes):
                self.sel_class = idx
                self.edit_class_properties(idx)

    def _on_class_click_count(self, e):
        """点击物料行末尾的标注数量数字 → 弹出该物料全部标注框。"""
        tree = self.class_tree
        iid = tree.identify_row(e.y)
        if not iid or iid.startswith("kind:"):
            return None
        try:
            idx = int(iid)
        except ValueError:
            return None
        if not (0 <= idx < len(self.classes)):
            return None
        text = str(tree.item(iid, "text") or "")
        n = int(self.counts[idx]) if idx < len(getattr(self, "counts", [])) else 0
        cnt = str(n)
        rest = text.rstrip()
        if not rest.endswith(cnt):
            return None
        prefix = rest[:-len(cnt)]
        try:
            style_name = tree.cget("style") or "Cls.Treeview"
            fspec = ttk.Style(tree).lookup(style_name, "font") or FONT_S
            f = tkfont.Font(font=fspec)
            bbox = tree.bbox(iid, "#0")
            if not bbox:
                return None
            x0 = bbox[0]
            cnt_x0 = x0 + f.measure(prefix)
            cnt_x1 = x0 + f.measure(rest)
        except Exception:
            return None
        if cnt_x0 - 5 <= e.x <= cnt_x1 + 5:
            self.sel_class = idx
            try:
                tree.selection_set(iid)
            except Exception:
                pass
            self._refresh_class_ref()
            self.open_all_class_boxes(self.classes[idx])
        return None

    def _class_drag_press(self, e):
        """按下物料叶节点：记录起点；带 Ctrl/Shift 的多选操作与品类节点不进入拖动。"""
        self._cls_drag = None
        tree = self.class_tree
        if not self.classes:
            return None
        iid = tree.identify_row(e.y)
        if not iid or iid.startswith("kind:"):
            return None
        if e.state & 0x0001 or e.state & 0x0004:  # Shift / Ctrl
            return None
        self._cls_drag = {"iid": iid, "idx": int(iid), "y_root": e.y_root,
                          "active": False, "moved": False}
        return None

    def _class_drag_motion(self, e):
        """拖动叶节点：同品类内移动=排序；拖到其他品类或其叶子上=改归属（层级）并定位。"""
        d = self._cls_drag
        if not d:
            return None
        tree = self.class_tree
        if not d["active"]:
            if abs(e.y_root - d["y_root"]) < self._px(5):
                return None
            sel = tree.selection()
            if len(sel) != 1 or sel[0] != d["iid"]:
                self._cls_drag = None
                return None
            d["active"] = True
            tree.configure(cursor="fleur")
        h = tree.winfo_height()
        edge = self._px(16)
        if e.y < edge:
            tree.yview_scroll(-1, "units")
        elif e.y > h - edge:
            tree.yview_scroll(1, "units")
        iid = d["iid"]
        target = tree.identify_row(e.y)
        if not target or target == iid:
            return "break"
        if target.startswith("kind:"):
            if target == "kind:":
                return "break"  # 不能拖入「未分类（待判定）」；请拖到具体品类
            if target != tree.parent(iid):
                tree.move(iid, target, "end")
                d["moved"] = True
            return "break"
        tparent = tree.parent(target)
        if not tparent:
            return "break"
        if tparent == tree.parent(iid):
            if tree.index(target) != tree.index(iid):
                tree.move(iid, tparent, tree.index(target))
                d["moved"] = True
        else:
            tree.move(iid, tparent, tree.index(target))
            d["moved"] = True
        return "break"

    def _class_drag_release(self, e):
        d = self._cls_drag
        self._cls_drag = None
        if not d:
            return None
        tree = self.class_tree
        try:
            tree.configure(cursor="")
        except tk.TclError:
            pass
        if not d.get("active"):
            return None
        if not d.get("moved"):
            self._refresh_classes()
            return "break"
        pid = self._project_id()
        kinds = self.project_store.kind_vocab(pid) if pid else None
        rekind = []
        for kid in tree.get_children():
            word = kid.split(":", 1)[1]
            if not word:
                continue
            for c in tree.get_children(kid):
                idx = int(c)
                name = self.classes[idx]
                meta = self.material_metas.setdefault(name, {})
                if normalize_kind(meta.get("kind", ""), name, kinds) != word:
                    meta["kind"] = word
                    rekind.append(f"{name}→{word}")
        order = [int(c) for kid in tree.get_children()
                 for c in tree.get_children(kid)]
        moved = self.reorder_classes(order, select_old=d["idx"])
        if not moved:
            if rekind:
                self.save_classes(silent=True)
                if self.project_root is not None:
                    self._load_manifest()
            self._refresh_classes()
            self._refresh_status()
        if rekind:
            self.log("已调整物料层级：" + "、".join(rekind))
        return "break"

    def reorder_classes(self, order, select_old=None):
        """按拖动后的顺序（新位置→旧索引）重排物料：同步改写全部标注的类别索引并保存。"""
        n = len(self.classes)
        if sorted(order) != list(range(n)) or list(order) == list(range(n)):
            return False
        if self.dirty:
            self.save_labels(silent=True)
        old_names = list(self.classes)
        new_index = {old: new for new, old in enumerate(order)}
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
                nc = new_index.get(c, c)
                if nc != c:
                    changed = True
                    changed_boxes += 1
                f[0] = str(nc)
                lines.append(" ".join(f))
            if changed:
                lp.write_text("".join(k + "\n" for k in lines), "utf-8")
        self.boxes = [[new_index.get(b[0], b[0]), *b[1:]] for b in self.boxes]
        self._undo = [[[new_index.get(b[0], b[0]), *b[1:]] for b in snap]
                      for snap in self._undo]
        sel_name = old_names[self.sel_class] if 0 <= self.sel_class < n else None
        self.classes = [old_names[i] for i in order]
        self.material_descs = {c: self.material_descs.get(c, "") for c in self.classes}
        self.material_metas = {c: dict(self.material_metas.get(c) or {})
                               for c in self.classes}
        if select_old is not None and select_old in new_index:
            self.sel_class = new_index[select_old]
        elif sel_name in self.classes:
            self.sel_class = self.classes.index(sel_name)
        else:
            self.sel_class = max(0, min(self.sel_class, n - 1))
        self.sel_box = -1
        self._refresh_counts()
        self._refresh_classes()
        self._redraw()
        self._refresh_status()
        self.save_classes(silent=True)
        if self.project_root is not None:
            self._load_manifest()
        moved = self.classes[self.sel_class] if self.classes else ""
        self.log(f"已调整物料顺序：{moved} → 第 {self.sel_class + 1} 位"
                 f"（同步改写标注框 {changed_boxes} 个）")
        return True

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
            "kind": "品类（如 盒 / 袋 / 板 / 杆 / 支架）",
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
                    "品类必须填写具体品类词（2~4 字，不能为空，不能是“其他/未知/未分类”）。",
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
                    changed = True
                    changed_boxes += 1
                f[0] = str(new_index.get(c, 0))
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
        self.sel_class = max(0, min(self.sel_class, len(self.classes) - 1))
        self.sel_box = -1
        self._refresh_counts()
        self._refresh_classes()
        self._refresh_list()
        self._redraw()
        self._refresh_status()
        self.save_classes(silent=True)
        self._prune_unused_kinds()
        if self.project_root is not None:
            try:
                pid = self._project_id()
                if pid:
                    self.project_store.add_material_aliases(
                        pid, {n: target for n in source_names})
                self._purge_material_artifacts(source_names)
                self._load_manifest()  # 别名/物料变更后刷新基准视图
            except Exception as e:
                self.log(f"别名登记失败：{e}")
        self._refresh_classes()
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
        self.sel_class = max(0, min(self.sel_class, len(self.classes) - 1))
        self.sel_box = -1
        self._refresh_counts()
        self._refresh_classes()
        self._refresh_list()
        self._redraw()
        self._refresh_status()
        self.save_classes(silent=True)
        self._prune_unused_kinds()
        if self.project_root is not None:
            self._purge_material_artifacts(names)
            self._load_manifest()  # 统一物料清单变更后刷新基准视图
        self._refresh_classes()
        self.log(f"已删除物料「{'、'.join(names)}」及其标注")

    def import_material_list(self):
        """从物料清单文件（xlsx/csv/txt/json）导入物料名，合并到当前项目物料表。"""
        if self.dataset_root is None or not self.dataset_root.is_dir():
            messagebox.showwarning("请先打开项目", "请先新建或打开一个项目，再导入物料清单。",
                                   parent=self.root)
            return
        f = filedialog.askopenfilename(
            parent=self.root, title="导入物料清单",
            initialdir=self._pick_start_dir(),
            filetypes=[("物料清单", "*.xlsx *.xlsm *.csv *.txt *.json"),
                       ("所有文件", "*.*")])
        if not f:
            return
        try:
            entries = read_material_entries(f)
        except Exception as e:
            messagebox.showerror("导入失败", f"读取物料清单失败：{e}", parent=self.root)
            return
        if not entries:
            messagebox.showwarning("导入物料清单", "文件中没有读取到任何物料名称。",
                                   parent=self.root)
            self.log(f"物料清单为空：{f}")
            return
        names = [e[0] for e in entries]
        desc_in = {e[0]: e[1] for e in entries if len(e) > 1 and e[1]}
        meta_in = {e[0]: e[2] for e in entries if len(e) > 2 and e[2]}
        added = [n for n in names if n not in self.classes]
        existing = len(names) - len(added)
        desc_changed = False
        for n, d in desc_in.items():
            if n in self.classes and d and self.material_descs.get(n, "") != d:
                self.material_descs[n] = d
                desc_changed = True
        meta_changed = 0
        for n, m in meta_in.items():
            cur = self.material_metas.get(n) or {}
            merged = dict(cur)
            merged.update({k: v for k, v in m.items() if v})
            if merged != cur:
                self.material_metas[n] = merged
                meta_changed += 1
        if added:
            self.classes.extend(added)
            for n in added:
                self.material_descs[n] = desc_in.get(n, "")
                self.material_metas.setdefault(n, {})
            self.counts.extend([0] * len(added))
        if added or desc_changed or meta_changed:
            self.save_classes(silent=True)
            if added:
                self._refresh_counts()
                self._refresh_classes()
                self._refresh_status()
        if self.project_root is not None:
            self._load_manifest()  # 统一物料清单变化后刷新基准视图（名称/描述/元数据）
        self.log(f"导入物料清单：共 {len(names)} 个，新增 {len(added)} 个"
                 + (f"，已存在 {existing} 个" if existing else "")
                 + ("，更新说明 %d 个" % len(desc_in) if desc_changed else "")
                 + ("，导入本体元数据 %d 个" % meta_changed if meta_changed else ""))

    def export_material_template(self):
        """导出物料清单模板（xlsx；预填现有物料，可直接增改后回导）。"""
        base = Path(self._pick_start_dir())
        f = filedialog.asksaveasfilename(
            parent=self.root, title="导出物料清单模板",
            initialdir=str(base), initialfile=MATERIAL_TEMPLATE_NAME,
            defaultextension=".xlsx",
            filetypes=[("Excel 工作簿", "*.xlsx"), ("CSV 文件", "*.csv")])
        if not f:
            return
        try:
            out = write_material_template(f, classes=self.classes,
                                          descs=self.material_descs,
                                          metas=self.material_metas)
        except PermissionError:
            # 目标文件被占用（常见于该模板仍在 Excel 中打开）：自动改存为带时间戳的新文件
            fp = Path(f)
            alt = fp.with_name(f"{fp.stem}_{time.strftime('%H%M%S')}{fp.suffix}")
            try:
                out = write_material_template(str(alt), classes=self.classes,
                                              descs=self.material_descs,
                                              metas=self.material_metas)
                self.log(f"目标文件被占用（可能正在 Excel 中打开），已改存为：{out}")
            except Exception as e2:
                self.log(f"导出物料清单模板失败：{e2}")
                messagebox.showerror("导出失败", f"导出模板失败：{e2}", parent=self.root)
                return
        except Exception as e:
            self.log(f"导出物料清单模板失败：{e}")
            messagebox.showerror("导出失败", f"导出模板失败：{e}", parent=self.root)
            return
        self.log(f"已导出物料清单模板：{out}"
                 + (f"（预填现有 {len(self.classes)} 个物料）" if self.classes else ""))
        messagebox.showinfo("导出模板", f"模板已保存：\n{out}", parent=self.root)

    def save_classes(self, silent=False):
        """保存统一物料清单：数据库（项目模式，唯一权威）+ classes.txt + data.yaml。"""
        if self.dataset_root is None:
            if not silent:
                self.log("请先选择图片目录")
            return
        if self.project_root is not None:
            try:
                self.projects.save_materials(
                    self.project_root,
                    [(c, self.material_descs.get(c, ""), self.material_metas.get(c, {}))
                     for c in self.classes])
            except Exception as e:
                self.log(f"物料清单写入数据库失败：{e}")
        write_classes(self.dataset_root, self.classes)
        self._write_data_yaml()
        if not silent:
            self.log(f"已保存物料表（{len(self.classes)} 个）与 data.yaml")

    def _write_data_yaml(self):
        write_data_yaml(self.dataset_root, self.image_dir, self.classes)
