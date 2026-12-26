"""物料清单持久化与清理：清单导入/导出、保存与 data.yaml、品类词表与派生文件清理。"""

import json
import time
from ltcore.llm_v2 import build_hierarchy, is_valid_new_kind, normalize_kind
from ltcore.media import MATERIAL_TEMPLATE_NAME, read_material_entries, write_classes, write_data_yaml, write_material_template
from ltcore.paths import safe_dir_name
from pathlib import Path
from tkinter import filedialog, messagebox


class MaterialIoMixin:
    """物料清单持久化与清理：清单导入/导出、保存与 data.yaml、品类词表与派生文件清理。"""

    def _sync_material_kinds_to_vocab(self):
        """把物料表里已使用但尚未登记到项目品类词表的合法 kind 登记进去。

        导入物料清单/旧版本恢复后物料 kind 可能没进词表，会导致物料树大量落入
        「未定品类（待判定）」；这里按需补登记（非法占位词不登记，仍留待判定）。
        返回本次新增登记的品类词列表。"""
        pid = self._project_id() if self.project_root is not None else None
        if not pid:
            return []
        added = []
        try:
            vocab = set(self.project_store.kind_vocab(pid))
            for c in self.classes:
                raw = str((self.material_metas.get(c) or {}).get("kind", "") or "").strip()
                if not raw or raw in vocab:
                    continue
                k = normalize_kind(raw, c, list(vocab))
                if not k:
                    k = raw if is_valid_new_kind(raw) else ""
                if not k:
                    continue
                if self.project_store.kind_vocab_add(pid, k):
                    added.append(k)
                    vocab.add(k)
        except Exception as e:
            try:
                self.log(f"登记物料品类词表失败：{e}")
            except Exception:
                pass
        return added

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

    def _purge_material_artifacts(self, removed_names, rename=None):
        """物料删除/合并后清理派生内容：示例隐藏记录、参考图、crops 切图与 v2 状态。

        rename 为合并映射 {被并入物料名: 主名}；合并时状态里的旧名框/轨迹改归主名而不是删除。
        """
        removed = {str(n) for n in (removed_names or []) if n}
        rename = {str(k): str(v) for k, v in (rename or {}).items()}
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
        # 2) material_refs：合并时主名缺参考图则继承来源图，再只保留仍存在物料的参考图
        ref_dir = root / "material_refs"
        if ref_dir.is_dir():
            for src, tgt in rename.items():
                sp = ref_dir / (safe_dir_name(src) + ".jpg")
                dp = ref_dir / (safe_dir_name(tgt) + ".jpg")
                if sp.exists() and not dp.exists():
                    try:
                        dp.write_bytes(sp.read_bytes())
                    except OSError:
                        pass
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
            refs = self._prune_v2_state(pid, st, removed, keep, rename=rename)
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

    def _prune_v2_state(self, pid, st, removed, keep, rename=None):
        """按剩余物料裁剪 v2_state 并落库，返回仍被保留视图引用的 crops 相对路径集合。"""
        rename = {str(k): str(v) for k, v in (rename or {}).items()}

        def _mapped(name):
            return rename.get(name, name)
        def _keep_map(d):
            if not isinstance(d, dict):
                return {}
            return {k: v for k, v in d.items() if k in keep}

        st["v2"] = True
        st["names"] = list(keep)
        st["desc"] = _keep_map(st.get("desc"))
        meta = _keep_map(st.get("meta"))
        st["meta"] = meta
        old_refs = st.get("refs") if isinstance(st.get("refs"), dict) else {}
        refs = _keep_map(old_refs)
        for src, tgt in rename.items():
            if tgt in keep and tgt not in refs and old_refs.get(src):
                refs[tgt] = old_refs[src]
        st["refs"] = refs
        aliases = {}
        for a, c in (st.get("aliases") or {}).items() if isinstance(st.get("aliases"), dict) else []:
            if c in keep and (a in keep or rename.get(a) == c):
                aliases[a] = c
        for src, tgt in rename.items():
            if tgt in keep:
                aliases[src] = tgt
        st["aliases"] = aliases
        st["dictionary"] = [d for d in (st.get("dictionary") or [])
                            if isinstance(d, dict) and d.get("name") in keep]
        tracks = []
        if keep:
            for t in st.get("tracks") or []:
                if not isinstance(t, dict):
                    continue
                cls = _mapped(t.get("class"))
                if cls in keep:
                    nt = dict(t)
                    nt["class"] = cls
                    tracks.append(nt)
        st["tracks"] = tracks
        kept_ids = {t.get("track_id") for t in tracks if t.get("track_id") is not None}
        frames = {}
        if keep:
            for fr, items in (st.get("frames") or {}).items():
                if isinstance(items, list):
                    mapped = []
                    for it in items:
                        if not isinstance(it, (list, tuple)) or not it:
                            continue
                        nm = _mapped(it[0])
                        if nm not in removed and nm in keep:
                            mapped.append([nm] + list(it[1:]))
                    frames[fr] = mapped
        st["frames"] = frames
        review = []
        if keep:
            for r in (st.get("review") or []):
                if not isinstance(r, dict):
                    continue
                if r.get("kind") == "ontology":
                    if r.get("name") in removed or r.get("name") in rename:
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
        added_kinds = self._sync_material_kinds_to_vocab()
        if added or desc_changed or meta_changed or added_kinds:
            self.save_classes(silent=True)
            if added:
                self._refresh_counts()
                self._refresh_classes()
                self._refresh_status()
            elif added_kinds:
                self._refresh_classes()
                self._refresh_status()
        if self.project_root is not None:
            self._load_manifest()  # 统一物料清单变化后刷新基准视图（名称/描述/元数据）
        self.log(f"导入物料清单：共 {len(names)} 个，新增 {len(added)} 个"
                 + (f"，已存在 {existing} 个" if existing else "")
                 + ("，更新说明 %d 个" % len(desc_in) if desc_changed else "")
                 + ("，导入本体元数据 %d 个" % meta_changed if meta_changed else "")
                 + (f"，登记品类 {len(added_kinds)} 个" if added_kinds else ""))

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
