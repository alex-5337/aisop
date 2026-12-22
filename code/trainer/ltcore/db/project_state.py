"""应用状态与盘点缓存仓储 Mixin。"""

import json

from ._common import _json_obj

class ProjectStateMixin:
    """应用状态与盘点缓存仓储。"""

    def get_app_state(self, key):
        row = self.db.query_one("SELECT value FROM app_state WHERE key=?", (key,))
        return row["value"] if row else None
    def set_app_state(self, key, value):
        self.db.execute(
            "INSERT INTO app_state(key, value) VALUES(?,?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, value))
    def delete_app_state(self, key):
        self.db.execute("DELETE FROM app_state WHERE key=?", (key,))
    def inv_cache_get(self, pid, path, sig):
        row = self.db.query_one(
            "SELECT sig, names, descr, meta FROM project_inventory_cache "
            "WHERE project_id=? AND path=?", (pid, str(path)))
        if row is None or row["sig"] != sig:
            return None
        return (json.loads(row["names"]), json.loads(row["descr"]),
                _json_obj(row["meta"]))
    def inv_cache_put(self, pid, path, sig, names, desc, meta=None):
        self.db.execute(
            "INSERT INTO project_inventory_cache(project_id, path, sig, names, descr, meta) "
            "VALUES(?,?,?,?,?,?) ON CONFLICT(project_id, path) DO UPDATE SET "
            "sig=excluded.sig, names=excluded.names, descr=excluded.descr, meta=excluded.meta",
            (pid, str(path), sig, json.dumps(names, ensure_ascii=False),
             json.dumps(desc, ensure_ascii=False),
             json.dumps(meta or {}, ensure_ascii=False)))
