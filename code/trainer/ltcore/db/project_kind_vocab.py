"""项目品类词表读写 Mixin。

品类词表按项目隔离，不含兜底桶「其他」：预设种子也不含「其他」，
历史遗留的「其他」访问时自动清理，并把仍写着非法品类的物料置空待重新判定。
"""

from ..config import (
    KIND_INVALID_WORDS,
    ONTOLOGY_KIND_PRESETS,
    is_invalid_kind,
    is_valid_new_kind,
)


class ProjectKindVocabMixin:
    """项目品类词表读写。"""

    def _kind_seed_marker(self, pid):
        return "kind_vocab_seeded_%s" % pid

    def _clean_legacy_kinds(self, pid):
        """清理历史遗留的「其他」等非法品类词，并把对应物料 kind 置空待重判。"""
        rows = self.db.query(
            "SELECT name FROM project_kind_vocab WHERE project_id=? ORDER BY rowid", (pid,))
        bad = []
        for r in rows:
            n = str(r["name"] or "").strip()
            if not n or is_invalid_kind(n):
                bad.append(r["name"])
        invalid_vals = [w for w in KIND_INVALID_WORDS if w]
        placeholders = ",".join("?" for _ in invalid_vals)
        with self.db.transaction() as c:
            for w in bad:
                c.execute("DELETE FROM project_kind_vocab WHERE project_id=? AND name=?",
                          (pid, w))
            if invalid_vals:
                c.execute("UPDATE project_materials SET kind='' WHERE project_id=? "
                          "AND kind IN (%s)" % placeholders, [pid] + invalid_vals)

    def kind_vocab(self, pid):
        """项目品类词表：旧版兼容预设种子 + 项目物料导入/AI 识别动态登记的词。"""
        self._clean_legacy_kinds(pid)
        rows = self.db.query(
            "SELECT name FROM project_kind_vocab WHERE project_id=? ORDER BY rowid", (pid,))
        names = []
        for r in rows:
            n = str(r["name"] or "").strip()
            if n and not is_invalid_kind(n) and n not in names:
                names.append(n)
        marker = self._kind_seed_marker(pid)
        seeded = self.get_app_state(marker)
        if not names and not seeded:
            seed = [k for k in ONTOLOGY_KIND_PRESETS if not is_invalid_kind(k)]
            with self.db.transaction() as c:
                for k in seed:
                    c.execute("INSERT OR IGNORE INTO project_kind_vocab(project_id, name) "
                              "VALUES(?,?)", (pid, k))
            self.set_app_state(marker, "1")
            return seed
        if not seeded:
            self.set_app_state(marker, "1")
        return names

    def kind_vocab_add(self, pid, name):
        name = str(name or "").strip()
        if not name or is_invalid_kind(name):
            return False
        vocab = self.kind_vocab(pid)  # 确保预设种子已落库
        if (name not in vocab and name not in ONTOLOGY_KIND_PRESETS
                and not is_valid_new_kind(name)):
            # 非词表内的新词必须像具体品类词（2~4 汉字、非空泛词），拒绝“其他”等
            return False
        cur = self.db.execute(
            "INSERT OR IGNORE INTO project_kind_vocab(project_id, name) VALUES(?,?)",
            (pid, name))
        return cur.rowcount > 0

    def kind_vocab_remove(self, pid, name, migrate_to=None):
        """删除品类词：不在用时直接删除；在用物料必须提供明确迁移目标，否则阻止删除。"""
        name = str(name or "").strip()
        if not name or is_invalid_kind(name):
            return False
        self.kind_vocab(pid)
        row = self.db.query_one(
            "SELECT 1 AS x FROM project_kind_vocab WHERE project_id=? AND name=?",
            (pid, name))
        if row is None:
            return False
        used = self.db.query_one(
            "SELECT COUNT(*) AS c FROM project_materials WHERE project_id=? AND kind=?",
            (pid, name))
        in_use = bool(used and int(used["c"]) > 0)
        if in_use:
            target = str(migrate_to or "").strip()
            vocab = self.kind_vocab(pid)
            if (not target or target == name or is_invalid_kind(target)
                    or (target not in vocab and not is_valid_new_kind(target))):
                return False
            with self.db.transaction() as c:
                c.execute("INSERT OR IGNORE INTO project_kind_vocab(project_id, name) "
                          "VALUES(?,?)", (pid, target))
                c.execute("DELETE FROM project_kind_vocab WHERE project_id=? AND name=?",
                          (pid, name))
                c.execute("UPDATE project_materials SET kind=? WHERE project_id=? AND kind=?",
                          (target, pid, name))
            return True
        with self.db.transaction() as c:
            cur = c.execute("DELETE FROM project_kind_vocab WHERE project_id=? AND name=?",
                            (pid, name))
            return cur.rowcount > 0

    def kind_vocab_prune(self, pid, used):
        """清理已无物料使用的品类词（预设与自建一视同仁），返回被删词列表。

        不再保留「其他」兜底桶：全部词都可被清理，清理后不会重新播种预设。
        """
        self.kind_vocab(pid)
        keep = {str(x).strip() for x in (used or ())
                if str(x).strip() and not is_invalid_kind(str(x).strip())}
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
        """改品类词名：新词必须具体合法；在用物料的 kind 同步改名。"""
        old = str(old or "").strip()
        new = str(new or "").strip()
        if not old or not new or old == new or is_invalid_kind(old) or is_invalid_kind(new):
            return False
        vocab = self.kind_vocab(pid)
        if new not in vocab and not is_valid_new_kind(new):
            return False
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
        """合并品类词到目标词：目标必须具体合法且自动入表，源词删除，在用物料改归目标。"""
        target = str(target or "").strip()
        srcs = [str(s).strip() for s in sources
                if str(s).strip() and str(s).strip() != target
                and not is_invalid_kind(str(s).strip())]
        if not target or is_invalid_kind(target) or not srcs:
            return False
        vocab = self.kind_vocab(pid)
        if target not in vocab and not is_valid_new_kind(target):
            return False
        with self.db.transaction() as c:
            c.execute("INSERT OR IGNORE INTO project_kind_vocab(project_id, name) "
                      "VALUES(?,?)", (pid, target))
            for s in srcs:
                c.execute("DELETE FROM project_kind_vocab WHERE project_id=? AND name=?",
                          (pid, s))
                c.execute("UPDATE project_materials SET kind=? "
                          "WHERE project_id=? AND kind=?", (target, pid, s))
        return True