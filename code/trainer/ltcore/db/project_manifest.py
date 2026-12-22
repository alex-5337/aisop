"""基准清单与物料别名 Mixin。"""

import sqlite3

from ._common import _now

class ProjectManifestMixin:
    """基准清单与物料别名读写。"""

    def legacy_manifest_items(self, pid):
        """旧版独立基准条目（仅用于首次迁移到统一物料清单）。"""
        try:
            rows = self.db.query(
                "SELECT name, descr FROM project_manifest_items "
                "WHERE project_id=? ORDER BY position", (pid,))
            return [(r["name"], r["descr"] or "") for r in rows]
        except sqlite3.OperationalError:
            return []
    def manifest_get(self, pid):
        """返回统一物料清单（名/描述/本体元数据）+ 别名表 + 上次盘点关键帧；未盘点返回 None。"""
        head = self.db.query_one(
            "SELECT project_id FROM project_manifests WHERE project_id=?", (pid,))
        if head is None:
            return None
        mats = self.get_materials(pid)
        if not mats:
            return None
        names = [m["name"] for m in mats]
        desc = {m["name"]: m["descr"] for m in mats}
        meta = {m["name"]: m["meta"] for m in mats if m.get("meta")}
        keys = [r["path"] for r in self.db.query(
            "SELECT path FROM project_manifest_keyframes "
            "WHERE project_id=? ORDER BY position", (pid,))]
        aliases = {}
        for r in self.db.query(
                "SELECT alias, canonical FROM project_material_aliases WHERE project_id=?", (pid,)):
            # 只保留仍有效的别名：主名还在清单中，别名本身不是另一个独立类别
            if r["canonical"] in names and r["alias"] not in names and r["alias"] != r["canonical"]:
                aliases[r["alias"]] = r["canonical"]
        return {"names": names, "desc": desc, "aliases": aliases, "meta": meta,
                "keyframes": keys}
    def manifest_save(self, pid, manifest, replace=False):
        """盘点结果并入统一物料清单（已有保持顺序，新物料追加并写入描述/元数据），
        同时记录本次盘点关键帧与同物异名别名表。
        replace=True 时用本次盘点结果整体替换旧清单（提示词升级/基准重建时清理旧版污染类名）。"""
        names = list(manifest.get("names", []))
        desc = manifest.get("desc", {}) or {}
        meta_in = manifest.get("meta", {}) or {}
        keys = list(manifest.get("keyframes", []))
        mats = [] if replace else self.get_materials(pid)
        by_name = {m["name"]: m for m in mats}
        for n in names:
            d = desc.get(n, "") or ""
            nm = meta_in.get(n) if isinstance(meta_in.get(n), dict) else None
            if n in by_name:
                if d:
                    by_name[n]["descr"] = d
                if nm:
                    by_name[n]["meta"] = nm
            else:
                item = {"name": n, "descr": d, "meta": nm or {}}
                mats.append(item)
                by_name[n] = item
        aliases = manifest.get("aliases") or {}
        aliases = {str(a).strip(): str(c).strip() for a, c in aliases.items()
                   if str(a).strip() and str(c).strip()}
        with self.db.transaction() as c:
            self._write_materials(
                c, pid, [(m["name"], m["descr"], m.get("meta") or {}) for m in mats])
            c.execute("DELETE FROM project_material_aliases WHERE project_id=?", (pid,))
            for a, can in aliases.items():
                if a != can:
                    c.execute("INSERT INTO project_material_aliases(project_id, alias, canonical) "
                              "VALUES(?,?,?) ON CONFLICT(project_id, alias) DO UPDATE SET "
                              "canonical=excluded.canonical", (pid, a, can))
            c.execute("INSERT INTO project_manifests(project_id, updated) VALUES(?,?) "
                      "ON CONFLICT(project_id) DO UPDATE SET updated=excluded.updated",
                      (pid, _now()))
            c.execute("DELETE FROM project_manifest_keyframes WHERE project_id=?", (pid,))
            for i, path in enumerate(keys):
                c.execute("INSERT INTO project_manifest_keyframes"
                          "(project_id, position, path) VALUES(?,?,?)", (pid, i, path))
    def add_material_aliases(self, pid, mapping):
        """手动登记别名（如用户在物料栏合并两个同物异名物料后），供标注名称归一复用。"""
        mapping = {str(a).strip(): str(c).strip() for a, c in (mapping or {}).items()}
        mapping = {a: c for a, c in mapping.items() if a and c and a != c}
        if not mapping:
            return
        with self.db.transaction() as c:
            for a, can in mapping.items():
                c.execute("INSERT INTO project_material_aliases(project_id, alias, canonical) "
                          "VALUES(?,?,?) ON CONFLICT(project_id, alias) DO UPDATE SET "
                          "canonical=excluded.canonical", (pid, a, can))
    def rename_alias_canonical(self, pid, old, new):
        """物料重命名后同步别名表里的主名，避免旧别名失效。"""
        if not old or not new or old == new:
            return
        self.db.execute(
            "UPDATE project_material_aliases SET canonical=? WHERE project_id=? AND canonical=?",
            (new, pid, old))
