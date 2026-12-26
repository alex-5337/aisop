"""标注版本仓储 Mixin。"""

from ._common import _now
from ..config import material_meta

class ProjectVersionsMixin:
    """标注版本仓储。"""

    def version_create(self, pid, name, note, classes, labels, image_count, box_count,
                       model_path="", metas=None):
        """classes=[(name,descr)…]（顺序=标签索引），labels={相对labels路径: 文本}。返回版本号。
        metas 为 {name: 本体元数据 dict}（可选，保存品类和物料属性）。"""
        import json as _json
        metas = metas or {}
        with self.db.transaction() as c:
            cur = c.execute(
                "INSERT INTO project_annotation_versions"
                "(project_id, name, note, created_at, image_count, box_count, class_count, model_path) "
                "VALUES(?,?,?,?,?,?,?,?)",
                (pid, name, note or "", _now(), int(image_count), int(box_count), len(classes),
                 model_path or ""))
            vid = cur.lastrowid
            for i, (n, d) in enumerate(classes):
                meta = material_meta(metas.get(n))
                c.execute("INSERT INTO project_version_classes(version_id, position, name, descr, meta) "
                          "VALUES(?,?,?,?,?)", (vid, i, n, d or "",
                                                _json.dumps(meta, ensure_ascii=False)))
            for rel, content in labels.items():
                c.execute("INSERT INTO project_version_labels(version_id, path, content) "
                          "VALUES(?,?,?)", (vid, str(rel), content))
        return vid
    def version_list(self, pid):
        rows = self.db.query(
            "SELECT version_id, name, note, created_at, image_count, box_count, class_count, "
            "model_path FROM project_annotation_versions WHERE project_id=? "
            "ORDER BY version_id DESC", (pid,))
        return [{"id": r["version_id"], "name": r["name"], "note": r["note"] or "",
                 "created": r["created_at"], "image_count": r["image_count"],
                 "box_count": r["box_count"], "class_count": r["class_count"],
                 "model_path": r["model_path"] or ""} for r in rows]
    def version_get(self, pid, vid):
        h = self.db.query_one(
            "SELECT version_id, name, note, created_at, image_count, box_count, class_count, "
            "model_path FROM project_annotation_versions WHERE version_id=? AND project_id=?",
            (vid, pid))
        if h is None:
            return None
        classes = [(r["name"], r["descr"] or "") for r in self.db.query(
            "SELECT name, descr FROM project_version_classes WHERE version_id=? ORDER BY position",
            (vid,))]
        metas = {}
        try:
            for r in self.db.query(
                    "SELECT name, meta FROM project_version_classes WHERE version_id=?",
                    (vid,)):
                import json as _json
                try:
                    mt = _json.loads(r["meta"] or "{}")
                except Exception:
                    mt = {}
                if isinstance(mt, dict) and mt:
                    metas[r["name"]] = material_meta(mt)
        except Exception:
            metas = {}
        labels = {r["path"]: r["content"] for r in self.db.query(
            "SELECT path, content FROM project_version_labels WHERE version_id=?", (vid,))}
        return {"id": h["version_id"], "name": h["name"], "note": h["note"] or "",
                "created": h["created_at"], "image_count": h["image_count"],
                "box_count": h["box_count"], "class_count": h["class_count"],
                "model_path": h["model_path"] or "", "classes": classes,
                "metas": metas, "labels": labels}
    def version_set_model(self, pid, vid, model_path):
        self.db.execute(
            "UPDATE project_annotation_versions SET model_path=? WHERE version_id=? AND project_id=?",
            (model_path or "", vid, pid))
    def version_rename(self, pid, vid, name, note):
        self.db.execute(
            "UPDATE project_annotation_versions SET name=?, note=? WHERE version_id=? AND project_id=?",
            (name, note or "", vid, pid))
    def version_delete(self, pid, vid):
        with self.db.transaction() as c:
            c.execute("DELETE FROM project_version_labels WHERE version_id=?", (vid,))
            c.execute("DELETE FROM project_version_classes WHERE version_id=?", (vid,))
            c.execute("DELETE FROM project_annotation_versions WHERE version_id=? AND project_id=?",
                      (vid, pid))
    def migrate_version_labels(self, fn):
        """对全部历史版本快照的标注文本执行 fn(content)->new_content 一次性迁移。"""
        rows = self.db.query("SELECT version_id, path, content FROM project_version_labels")
        changed = 0
        with self.db.transaction() as c:
            for r in rows:
                new = fn(r["content"] or "")
                if new != (r["content"] or ""):
                    c.execute("UPDATE project_version_labels SET content=? "
                              "WHERE version_id=? AND path=?",
                              (new, r["version_id"], r["path"]))
                    changed += 1
        return changed
