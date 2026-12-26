"""项目物料清单读写 Mixin。"""

from ..config import ONTOLOGY_FIELDS, material_meta

from ._common import _json_obj

class ProjectMaterialsMixin:
    """项目物料清单读写。"""

    def get_materials(self, pid):
        cols = ", ".join(ONTOLOGY_FIELDS)
        rows = self.db.query(
            f"SELECT name, descr, {cols} FROM project_materials "
            "WHERE project_id=? ORDER BY position", (pid,))
        out = []
        for r in rows:
            meta = {k: (r[k] or "") for k in ONTOLOGY_FIELDS if (r[k] or "")}
            out.append({"name": r["name"], "descr": r["descr"] or "", "meta": meta})
        return out
    @staticmethod
    def _write_materials(c, pid, materials):
        """materials 每项为 (name, descr) 或 (name, descr, meta_dict)；
        未传 meta 时按名称沿用旧值（UI 保存物料清单不会丢失本体元数据）。"""
        old = {}
        for r in c.execute(
                f"SELECT name, {', '.join(ONTOLOGY_FIELDS)} FROM project_materials "
                "WHERE project_id=?", (pid,)):
            old[r[0]] = {k: (r[k] or "") for k in ONTOLOGY_FIELDS if (r[k] or "")}
        c.execute("DELETE FROM project_materials WHERE project_id=?", (pid,))
        for i, item in enumerate(materials):
            name, descr = item[0], item[1]
            meta = item[2] if len(item) > 2 else old.get(name, {})
            if not isinstance(meta, dict):
                meta = _json_obj(meta) if meta else {}
            meta = material_meta(meta)
            vals = [str(meta.get(k, "") or "").strip() for k in ONTOLOGY_FIELDS]
            c.execute(
                "INSERT INTO project_materials(project_id, position, name, descr, "
                + ", ".join(ONTOLOGY_FIELDS) + ") VALUES("
                + ",".join("?" * (4 + len(ONTOLOGY_FIELDS))) + ")",
                (pid, i, name, descr or "", *vals))
    def save_materials(self, pid, materials):
        """全量保存物料清单（顺序即标签索引；调用方负责维持既有索引不变）。
        materials 可为 [(name, descr)…] 或 [(name, descr, meta)…]。"""
        with self.db.transaction() as c:
            self._write_materials(c, pid, list(materials))
