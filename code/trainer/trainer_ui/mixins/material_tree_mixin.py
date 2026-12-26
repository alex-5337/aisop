"""物料树展示与拖动：品类分组树刷新、选中/双击/计数点击、拖动排序与改归品类。"""

import tkinter as tk
from ltcore.config import KIND_LEVEL_NAMES, split_kind_path
from ltcore.llm_v2 import normalize_kind

from .. import theme
from ..theme import class_color


class MaterialTreeMixin:
    """物料树展示与拖动：品类（大类/中类/小类）→ 物料四级树、选中、拖动排序与改归品类。"""

    def _iter_leaf_iids(self, node):
        tree = self.class_tree
        for child in tree.get_children(node):
            if str(child).startswith("kind:"):
                yield from self._iter_leaf_iids(child)
            else:
                yield str(child)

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
        tree.tag_configure("kindnode", foreground=theme.DIM)
        node_ids = {}

        def ensure_nodes(parts):
            parent = ""
            prefix = []
            for depth, seg in enumerate(parts):
                prefix.append(seg)
                iid = "kind:" + "/".join(prefix)
                if iid not in node_ids:
                    if len(parts) == 1:
                        level = "品类"
                    else:
                        level = KIND_LEVEL_NAMES[depth] if depth < len(KIND_LEVEL_NAMES) else ""
                    text = f"{seg}（0）"
                    if level:
                        text = f"{level}：{seg}（0）"
                    node_ids[iid] = tree.insert(
                        parent, "end", iid=iid, text=text,
                        open=open_state.get(iid, True), tags=("kindnode",))
                parent = iid
            return parent

        def count_materials(node):
            total = 0
            for child in tree.get_children(node):
                if str(child).startswith("kind:"):
                    total += count_materials(child)
                else:
                    total += 1
            return total

        for k in sorted(groups, key=lambda x: (x == "", x)):
            idxs = groups[k]
            if k:
                parts = split_kind_path(k)
                parent = ensure_nodes(parts) if parts else ""
                if not parent:
                    iid = "kind:"
                    if iid not in node_ids:
                        node_ids[iid] = tree.insert(
                            "", "end", iid=iid, text="未定品类（待判定）（0）",
                            open=open_state.get(iid, True), tags=("kindnode",))
                    parent = iid
            else:
                iid = "kind:"
                if iid not in node_ids:
                    node_ids[iid] = tree.insert(
                        "", "end", iid=iid, text="未定品类（待判定）（0）",
                        open=open_state.get(iid, True), tags=("kindnode",))
                parent = iid
            for i in idxs:
                n = self.counts[i] if i < len(self.counts) else 0
                tree.insert(parent, "end", iid=str(i),
                            text=f"{i + 1:>2}  {self.classes[i]}    {n}", tags=(f"cls{i}",))
                tree.tag_configure(f"cls{i}", foreground=class_color(i))

        def fill_text(iid):
            txt = tree.item(iid, "text")
            base = txt.split("（", 1)[0]
            tree.item(iid, text=f"{base}（{count_materials(iid)}）")
            for child in tree.get_children(iid):
                if str(child).startswith("kind:"):
                    fill_text(child)
        for iid in tree.get_children():
            if str(iid).startswith("kind:"):
                fill_text(iid)
        keep = [str(i) for i in sel_idx if 0 <= i < len(self.classes)]
        if not keep and 0 <= self.sel_class < len(self.classes):
            keep = [str(self.sel_class)]
        if keep:
            tree.selection_set(keep)
            tree.see(keep[0])
        if hasattr(self, "cls_count_label"):
            self.cls_count_label.configure(text=f"共 {len(self.classes)} 个物料")
        self._refresh_class_ref()

    def _tree_sel_indices(self):
        """树选中项 → 物料索引：叶节点直接取索引，品类节点递归展开其全部物料。"""
        out = []
        for iid in self.class_tree.selection():
            iid = str(iid)
            if iid.startswith("kind:"):
                out.extend(int(c) for c in self._iter_leaf_iids(iid))
            elif iid.isdigit():
                out.append(int(iid))
        return sorted(set(out))

    def _on_class_ctrl_a(self, _e=None):
        """Ctrl+A 全选物料列表的全部物料叶节点（不选品类节点，避免重复计数）。"""
        tree = self.class_tree
        leaves = []
        for node in tree.get_children():
            if str(node).startswith("kind:"):
                leaves.extend(self._iter_leaf_iids(node))
            else:
                leaves.append(str(node))
        if not leaves:
            return "break"
        tree.selection_set(leaves)
        self._on_class_select(None)
        try:
            tree.see(leaves[0])
        except tk.TclError:
            pass
        return "break"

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
        order = []
        for top in tree.get_children():
            leaves = list(self._iter_leaf_iids(top)) if str(top).startswith("kind:") else [str(top)]
            for c in leaves:
                if not c.isdigit():
                    continue
                idx = int(c)
                order.append(idx)
                parent = str(tree.parent(c))
                word = ""
                if parent.startswith("kind:") and parent != "kind:":
                    word = parent.split(":", 1)[1].replace("/", "-")
                name = self.classes[idx]
                meta = self.material_metas.setdefault(name, {})
                if word and normalize_kind(meta.get("kind", ""), name, kinds) != word:
                    meta["kind"] = word
                    rekind.append(f"{name}→{word}")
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
        # 标签文件已按新顺序重写，必须清掉旧的标注缓存与示例缓存，否则界面仍用旧索引查框会错位
        self._invalidate_label_caches()
        self.save_classes(silent=True)
        if self.project_root is not None:
            self._load_manifest()
        self._refresh_counts()
        self._refresh_classes()
        self._redraw()
        self._refresh_status()
        moved = self.classes[self.sel_class] if self.classes else ""
        self.log(f"已调整物料顺序：{moved} → 第 {self.sel_class + 1} 位"
                 f"（同步改写标注框 {changed_boxes} 个）")
        return True
