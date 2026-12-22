"""项目品类词表读写 Mixin。"""

from ..config import ONTOLOGY_KIND_PRESETS

class ProjectKindVocabMixin:
    """项目品类词表读写。"""

    def kind_vocab(self, pid):
        rows = self.db.query(
            "SELECT name FROM project_kind_vocab WHERE project_id=? ORDER BY rowid", (pid,))
        if rows:
            return [r["name"] for r in rows]
        with self.db.transaction() as c:
            for k in ONTOLOGY_KIND_PRESETS:
                c.execute("INSERT OR IGNORE INTO project_kind_vocab(project_id, name) "
                          "VALUES(?,?)", (pid, k))
        return list(ONTOLOGY_KIND_PRESETS)
    def kind_vocab_add(self, pid, name):
        name = str(name or "").strip()
        if not name:
            return False
        self.kind_vocab(pid)  # 确保预设种子已落库
        cur = self.db.execute(
            "INSERT OR IGNORE INTO project_kind_vocab(project_id, name) VALUES(?,?)",
            (pid, name))
        return cur.rowcount > 0
    def kind_vocab_remove(self, pid, name):
        """删除品类词；兜底桶「其他」不可删。在用物料的 kind 改归「其他」。"""
        if name == "其他":
            return False
        self.kind_vocab(pid)
        with self.db.transaction() as c:
            cur = c.execute("DELETE FROM project_kind_vocab "
                            "WHERE project_id=? AND name=?", (pid, name))
            if cur.rowcount == 0:
                return False
            c.execute("UPDATE project_materials SET kind='其他' "
                      "WHERE project_id=? AND kind=?", (pid, name))
        return True
    def kind_vocab_prune(self, pid, used):
        """清理已无物料使用的品类词（预设与自建一视同仁），返回被删词列表。

        「其他」始终保留作兜底桶，因此词表不会变空、预设种子不会被重新播回。
        """
        self.kind_vocab(pid)  # 确保预设种子已落库
        keep = set(used or ()) | {"其他"}
        rows = self.db.query(
            "SELECT name FROM project_kind_vocab WHERE project_id=? ORDER BY rowid", (pid,))
        gone = [r["name"] for r in rows if r["name"] not in keep]
        if not gone:
            return []
        with self.db.transaction() as c:
            for w in gone:
                c.execute("DELETE FROM project_kind_vocab WHERE project_id=? AND name=?",
                          (pid, w))
        return gone
    def kind_vocab_rename(self, pid, old, new):
        """改品类词名；「其他」不可改。在用物料的 kind 同步改名。"""
        new = str(new or "").strip()
        if not new or old == new or old == "其他":
            return False
        self.kind_vocab(pid)
        with self.db.transaction() as c:
            if c.execute("SELECT 1 FROM project_kind_vocab "
                         "WHERE project_id=? AND name=?", (pid, old)).fetchone() is None:
                return False
            c.execute("INSERT OR IGNORE INTO project_kind_vocab(project_id, name) "
                      "VALUES(?,?)", (pid, new))
            c.execute("DELETE FROM project_kind_vocab WHERE project_id=? AND name=?",
                      (pid, old))
            c.execute("UPDATE project_materials SET kind=? WHERE project_id=? AND kind=?",
                      (new, pid, old))
        return True
    def kind_vocab_merge(self, pid, sources, target):
        """合并品类词到目标词：目标自动入表，源词删除，在用物料 kind 改归目标。"""
        target = str(target or "").strip()
        srcs = [str(s).strip() for s in sources
                if str(s).strip() and str(s).strip() != target]
        if not target or not srcs:
            return False
        self.kind_vocab(pid)
        with self.db.transaction() as c:
            c.execute("INSERT OR IGNORE INTO project_kind_vocab(project_id, name) "
                      "VALUES(?,?)", (pid, target))
            for s in srcs:
                c.execute("DELETE FROM project_kind_vocab WHERE project_id=? AND name=?",
                          (pid, s))
                c.execute("UPDATE project_materials SET kind=? "
                          "WHERE project_id=? AND kind=?", (target, pid, s))
        return True
