"""视频元数据、视频关键帧与关键帧覆盖 Mixin。"""

from ._common import _now

class ProjectVideoMixin:
    """视频元数据、视频关键帧与关键帧覆盖读写。"""

    def video_meta_get(self, pid, video):
        return self.db.query_one(
            "SELECT mode, frame_count FROM project_videos WHERE project_id=? AND video=?",
            (pid, video))

    def video_modes(self, pid):
        rows = self.db.query("SELECT video, mode FROM project_videos WHERE project_id=?", (pid,))
        return {row["video"]: row["mode"] for row in rows}

    def replace_keyframe_modes(self, pid, counts, density):
        """重选时一起更新视频档位与旧星标，避免旧版逐帧覆盖使切档失效。"""
        with self.db.transaction() as c:
            c.executemany(
                "INSERT INTO project_videos(project_id, video, mode, frame_count, updated) "
                "VALUES(?,?,?,?,?) ON CONFLICT(project_id, video) DO UPDATE SET "
                "mode=excluded.mode, updated=excluded.updated",
                [(pid, name, density, count, _now()) for name, count in counts.items()])
            c.execute("DELETE FROM project_keyframe_overrides WHERE project_id=?", (pid,))

    def video_meta_set(self, pid, video, mode, frame_count):
        with self.db.transaction() as c:
            c.execute("INSERT INTO project_videos(project_id, video, mode, frame_count, updated) "
                      "VALUES(?,?,?,?,?) ON CONFLICT(project_id, video) DO UPDATE SET "
                      "mode=excluded.mode, frame_count=excluded.frame_count, updated=excluded.updated",
                      (pid, video, mode, int(frame_count), _now()))
    def video_keys_get(self, pid, video, thr, sig):
        rows = self.db.query(
            "SELECT thr, sig, path FROM project_video_keys "
            "WHERE project_id=? AND video=? ORDER BY position", (pid, video))
        if not rows:
            return None
        if abs(float(rows[0]["thr"]) - float(thr)) > 1e-9 or rows[0]["sig"] != sig:
            return None
        return [r["path"] for r in rows]
    def video_keys_save(self, pid, video, thr, sig, rel_paths):
        with self.db.transaction() as c:
            c.execute("DELETE FROM project_video_keys WHERE project_id=? AND video=?",
                      (pid, video))
            for i, rel in enumerate(rel_paths):
                c.execute("INSERT INTO project_video_keys"
                          "(project_id, video, thr, sig, position, path) VALUES(?,?,?,?,?,?)",
                          (pid, video, float(thr), sig, i, str(rel)))
    def keyframe_overrides(self, pid):
        rows = self.db.query(
            "SELECT path, is_key FROM project_keyframe_overrides WHERE project_id=?", (pid,))
        return {r["path"]: bool(r["is_key"]) for r in rows}
    def set_keyframe_override(self, pid, rel, is_key):
        self.db.execute(
            "INSERT INTO project_keyframe_overrides(project_id, path, is_key) VALUES(?,?,?) "
            "ON CONFLICT(project_id, path) DO UPDATE SET is_key=excluded.is_key",
            (pid, str(rel), 1 if is_key else 0))
    def clear_keyframe_override(self, pid, rel):
        self.db.execute(
            "DELETE FROM project_keyframe_overrides WHERE project_id=? AND path=?",
            (pid, str(rel)))
