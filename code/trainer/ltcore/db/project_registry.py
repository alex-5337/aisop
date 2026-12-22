"""项目注册表与导入记录仓储（ProjectStore Mixin）。"""

from ._common import _now

class ProjectRegistryMixin:
    """项目注册表与导入记录读写。"""

    def register(self, pid, created=None, status="active", name=None):
        """登记项目；同 id 已存在时清除删除标记并恢复状态，名称/创建时间保留原值。"""
        set_name = "name=excluded.name, " if name is not None else ""
        with self.db.transaction() as c:
            c.execute(
                "INSERT INTO projects(id, name, created_at, status, archived_at) "
                "VALUES(?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET "
                f"{set_name}status=excluded.status, deleted_at=NULL",
                (pid, name or pid, created or _now(), status,
                 _now() if status == "archived" else None))
    def get(self, pid):
        row = self.db.query_one(
            "SELECT id, name, created_at, status, archived_at, deleted_at "
            "FROM projects WHERE id=?", (pid,))
        if row is None:
            return None
        return {"id": row["id"], "name": row["name"], "created": row["created_at"] or "",
                "status": row["status"], "archived_at": row["archived_at"] or "",
                "deleted_at": row["deleted_at"] or ""}
    def set_name(self, pid, name):
        self.db.execute("UPDATE projects SET name=? WHERE id=?", (name, pid))
    def set_status(self, pid, status):
        """生命周期唯一入口：归档登记 archived_at，删除登记 deleted_at；
        恢复为 active 时保留最近归档时间作为历史。"""
        now = _now()
        with self.db.transaction() as c:
            if status == "archived":
                c.execute("UPDATE projects SET status='archived', archived_at=?, "
                          "deleted_at=NULL WHERE id=?", (now, pid))
            elif status == "deleted":
                c.execute("UPDATE projects SET status='deleted', "
                          "deleted_at=COALESCE(deleted_at, ?) WHERE id=?", (now, pid))
            else:
                c.execute("UPDATE projects SET status='active', deleted_at=NULL "
                          "WHERE id=?", (pid,))
    def list(self):
        """未删除项目（含已归档），按创建时间倒序。"""
        rows = self.db.query(
            "SELECT id, name, created_at, status, archived_at "
            "FROM projects WHERE status != 'deleted' ORDER BY created_at DESC")
        return [{"id": r["id"], "name": r["name"], "created": r["created_at"] or "",
                 "status": r["status"], "archived": r["status"] == "archived",
                 "archived_at": r["archived_at"] or ""} for r in rows]
    def all_ids_with_status(self):
        rows = self.db.query("SELECT id, status FROM projects")
        return [(r["id"], r["status"]) for r in rows]
    def mark_deleted_missing(self, pid):
        self.db.execute("UPDATE projects SET status='deleted', "
                        "deleted_at=COALESCE(deleted_at, ?) WHERE id=?", (_now(), pid))
    def update_status_only(self, pid, status):
        self.db.execute("UPDATE projects SET status=? WHERE id=?", (status, pid))
    def change_id(self, old, new):
        """仅用于旧版名称目录迁移为 UUID 时的一次性主键更换，子表级联。
        外键检查延迟到事务提交，避免“先改父后改子”时被立即校验拦截。"""
        with self.db.transaction() as c:
            c.execute("PRAGMA defer_foreign_keys=ON")
            c.execute("UPDATE projects SET id=? WHERE id=?", (new, old))
            c.execute("UPDATE project_imports SET project_id=? WHERE project_id=?", (new, old))
            c.execute("UPDATE project_manifests SET project_id=? WHERE project_id=?", (new, old))
            c.execute("UPDATE project_manifest_items SET project_id=? WHERE project_id=?",
                      (new, old))
            c.execute("UPDATE project_manifest_keyframes SET project_id=? WHERE project_id=?",
                      (new, old))
            c.execute("UPDATE project_materials SET project_id=? WHERE project_id=?",
                      (new, old))
            c.execute("UPDATE project_material_aliases SET project_id=? WHERE project_id=?",
                      (new, old))
            c.execute("UPDATE project_kind_vocab SET project_id=? WHERE project_id=?",
                      (new, old))
            c.execute("UPDATE project_video_keys SET project_id=? WHERE project_id=?",
                      (new, old))
            c.execute("UPDATE project_videos SET project_id=? WHERE project_id=?",
                      (new, old))
            c.execute("UPDATE project_keyframe_overrides SET project_id=? WHERE project_id=?",
                      (new, old))
            c.execute("UPDATE project_annotation_versions SET project_id=? WHERE project_id=?",
                      (new, old))
            c.execute("UPDATE project_inventory_cache SET project_id=? WHERE project_id=?",
                      (new, old))
    def remove_fully(self, pid):  # 仅测试/运维使用，正常删除走软删除
        with self.db.transaction() as c:
            c.execute("DELETE FROM project_version_labels WHERE version_id IN "
                      "(SELECT version_id FROM project_annotation_versions WHERE project_id=?)", (pid,))
            c.execute("DELETE FROM project_version_classes WHERE version_id IN "
                      "(SELECT version_id FROM project_annotation_versions WHERE project_id=?)", (pid,))
            for t in ("project_material_aliases", "project_kind_vocab", "project_materials",
                      "project_video_keys",
                      "project_videos", "project_keyframe_overrides",
                      "project_annotation_versions", "project_inventory_cache",
                      "project_manifest_items", "project_manifest_keyframes",
                      "project_manifests", "project_imports", "projects"):
                c.execute(f"DELETE FROM {t} WHERE {'id' if t == 'projects' else 'project_id'}=?",
                          (pid,))
    def add_import(self, pid, kind, source, target, count):
        self.db.execute(
            "INSERT INTO project_imports(project_id, kind, source, target, count, time) "
            "VALUES(?,?,?,?,?,?)", (pid, kind, str(source), str(target), int(count), _now()))
    def list_imports(self, pid):
        rows = self.db.query(
            "SELECT kind, source, target, count, time FROM project_imports "
            "WHERE project_id=? ORDER BY id", (pid,))
        return [dict(r) for r in rows]
