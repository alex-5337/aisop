"""UNSPSC® 离线码表与训练器中文索引。原始分类由联合国开发计划署发布。"""
import gzip
import re
from pathlib import Path

from ..config import is_valid_new_kind

VERSION = "UNv260801"
TOTAL = 158520
SELECTABLE = 76947
SEARCH_LIMIT = 12
QUERY_WORDS = 6
# 10～60 为产品，95 为土地及建筑。排除金融工具、服务、段和族。
GOODS = ("level IN (3,4) AND (code<'64000000' OR code LIKE '95%') "
         "AND title NOT LIKE 'other %' AND title NOT LIKE 'miscellaneous %' "
         "AND lower(title) NOT IN ('other','miscellaneous','unspecified') "
         "AND title NOT LIKE 'unspecified %'")


def _load_full_zh(conn):
    """补齐所有可选商品类的完整中文名和简短品类名（随包离线翻译数据）。"""
    path = Path(__file__).with_name("unspsc_zh.tsv.gz")
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as src:
        for line in src:
            code, short, full = line.rstrip("\n").split("\t")
            if not is_valid_new_kind(short) or not full or any(c in full for c in "\t\n\r"):
                raise ValueError("无效的 UNSPSC 中文译名 " + code)
            rows.append((short, full, code))
    if len(rows) != SELECTABLE:
        raise ValueError("UNSPSC 中文译名不完整，已取消升级")
    conn.executemany("UPDATE unspsc SET zh=?, zh_title=? WHERE code=? AND selectable=1", rows)
    missing = conn.execute(
        "SELECT count(*) FROM unspsc WHERE selectable=1 "
        "AND (zh IS NULL OR zh='' OR zh_title IS NULL OR zh_title='')").fetchone()[0]
    if missing:
        raise ValueError("UNSPSC 中文译名不完整，已取消升级")


def seed_unspsc(conn):
    """升级时一次性导入。原有物料、词表和标注均不参与建库。"""
    conn.execute("CREATE TABLE IF NOT EXISTS unspsc (code TEXT PRIMARY KEY, "
                 "level INTEGER NOT NULL, title TEXT NOT NULL, zh TEXT, zh_title TEXT, "
                 "selectable INTEGER NOT NULL DEFAULT 0) WITHOUT ROWID")
    conn.execute("CREATE TABLE IF NOT EXISTS unspsc_terms (word TEXT PRIMARY KEY, "
                 "code TEXT NOT NULL REFERENCES unspsc(code)) WITHOUT ROWID")
    conn.execute("CREATE TABLE IF NOT EXISTS project_unspsc ("
                 "project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE, "
                 "code TEXT NOT NULL REFERENCES unspsc(code), zh TEXT NOT NULL, "
                 "PRIMARY KEY(project_id,code), UNIQUE(project_id,zh))")
    cols = {r[1] for r in conn.execute("PRAGMA table_info(unspsc)")}
    if "zh_title" not in cols:
        conn.execute("ALTER TABLE unspsc ADD COLUMN zh_title TEXT")
    counts = conn.execute("SELECT count(*),coalesce(sum(selectable),0) FROM unspsc").fetchone()
    if tuple(counts) != (TOTAL, SELECTABLE):
        if counts[0] > 0:
            raise ValueError("UNSPSC 标准码表不完整，已取消升级")
        with gzip.open(Path(__file__).with_suffix(".tsv.gz"), "rt", encoding="utf-8") as src:
            conn.executemany("INSERT INTO unspsc(code,level,title) VALUES(?,?,?)",
                             (line.rstrip("\n").split("\t") for line in src))
        conn.execute("UPDATE unspsc SET selectable=1 WHERE " + GOODS)
        counts = conn.execute("SELECT count(*),sum(selectable) FROM unspsc").fetchone()
        if tuple(counts) != (TOTAL, SELECTABLE):
            raise ValueError("UNSPSC 标准码表不完整，已取消升级")
    missing = conn.execute(
        "SELECT count(*) FROM unspsc WHERE selectable=1 "
        "AND (zh IS NULL OR zh='' OR zh_title IS NULL OR zh_title='')").fetchone()[0]
    if missing:
        _load_full_zh(conn)
    for row in Path(__file__).with_name("unspsc_zh.txt").read_text("utf-8").splitlines():
        code, *words = row.split()
        cur = conn.execute("SELECT zh FROM unspsc WHERE code=? AND selectable=1",
                           (code,)).fetchone()
        if (not all(is_valid_new_kind(w) for w in words) or not cur
                or cur[0] != words[0]):
            raise ValueError("无效的 UNSPSC 中文索引 " + row)
        conn.executemany("INSERT OR IGNORE INTO unspsc_terms(word,code) VALUES(?,?)",
                         ((w, code) for w in words))


class UnspscMixin:
    """全局标准码表只读。模型补充的显示译名限定在项目内。"""

    def standard_counts(self):
        return tuple(self.db.query_one("SELECT count(*),sum(selectable) FROM unspsc"))

    def standard_terms(self, pid):
        rows = self.db.query(
            "SELECT t.word,u.code,u.zh FROM unspsc_terms t JOIN unspsc u ON u.code=t.code "
            "WHERE u.selectable=1 UNION ALL "
            "SELECT p.zh,u.code,p.zh FROM project_unspsc p JOIN unspsc u ON u.code=p.code "
            "WHERE p.project_id=? AND u.selectable=1", (pid,))
        return {w: (code, zh) for w, code, zh in rows}

    def standard_kind_names(self, codes):
        """编码 → 简短标准中文品类名（取随包预置译名）。"""
        codes = [str(c) for c in dict.fromkeys(codes or []) if c]
        out = {}
        for start in range(0, len(codes), 500):
            chunk = codes[start:start + 500]
            slots = ",".join("?" for _ in chunk)
            for code, zh in self.db.query(
                    f"SELECT code,coalesce(nullif(zh,''),zh_title,'') FROM unspsc "
                    f"WHERE selectable=1 AND code IN ({slots})", chunk):
                out[code] = zh
        return out

    def standard_search(self, query, limit=SEARCH_LIMIT):
        """返回可选标准编码、英文原名和中文标准名。避免把模型给的通配符当查询条件。"""
        text = query.strip()
        if not text:
            return []
        sql = ("SELECT code,title,coalesce(nullif(zh_title,''),zh,'') "
               "FROM unspsc WHERE selectable=1 AND ")
        args = []
        if text.isascii() and text.isdigit():
            sql += "code LIKE ? ORDER BY code"
            args.append(text + "%")
        elif not text.isascii():
            sql += ("code IN (SELECT code FROM unspsc_terms WHERE instr(word,?)>0 "
                    "UNION SELECT code FROM unspsc WHERE selectable=1 AND "
                    "(instr(coalesce(zh,''),?)>0 OR instr(coalesce(zh_title,''),?)>0)) "
                    "ORDER BY (zh=? OR zh_title=?) DESC, "
                    "(code IN (SELECT code FROM unspsc_terms WHERE word=?)) DESC, "
                    "length(coalesce(zh_title,zh)), code")
            args.extend((text, text, text, text, text, text))
        else:
            words = re.findall("[a-z0-9]+", text.lower())[:QUERY_WORDS]
            if not words:
                return []
            sql += " AND ".join("title LIKE ?" for _ in words)
            sql += " ORDER BY lower(title)=lower(?) DESC,length(title),code"
            args.extend("%" + w + "%" for w in words)
            args.append(text)
        return [tuple(r) for r in self.db.query(sql + " LIMIT ?", (*args, limit))]

    def standard_candidates(self, queries):
        """同时给出经数据库确认的具体类，避免只有细分商品可选时被迫猜规格。"""
        rows = {}
        for query in dict.fromkeys(queries):
            for code, title, zh in self.standard_search(query):
                rows[code] = (code, title, zh)
        parents = sorted({code[:6] + "00" for code in rows} - rows.keys())
        if parents:
            slots = ",".join("?" for _ in parents)
            for row in self.db.query(
                    f"SELECT code,title,coalesce(nullif(zh_title,''),zh,'') FROM unspsc "
                    f"WHERE level=3 AND selectable=1 AND code IN ({slots}) ORDER BY code",
                    parents):
                rows[row[0]] = tuple(row)
        if not rows:
            return []
        slots = ",".join("?" for _ in rows)
        paths = self.db.query(
            "SELECT u.code,f.title,c.title FROM unspsc u "
            "LEFT JOIN unspsc f ON f.level=2 AND f.code=substr(u.code,1,4)||'0000' "
            "LEFT JOIN unspsc c ON u.level=4 AND c.level=3 AND c.code=substr(u.code,1,6)||'00' "
            f"WHERE u.code IN ({slots})", list(rows))
        for code, family, parent in paths:
            _, title, zh = rows[code]
            rows[code] = (code, " / ".join(t for t in (family, parent, title) if t), zh)
        return list(rows.values())

    def save_standard_kinds(self, pid, codes):
        """只登记本轮实际使用的品类。已知中文名和不同编码不能互换。"""
        with self.db.transaction() as conn:
            for zh, code in codes.items():
                row = conn.execute("SELECT zh FROM unspsc WHERE code=? AND selectable=1",
                                   (code,)).fetchone()
                alias = conn.execute("SELECT code FROM unspsc_terms WHERE word=?",
                                     (zh,)).fetchone()
                if (not row or not is_valid_new_kind(zh) or (row[0] and row[0] != zh)
                        or (alias and alias[0] != code)):
                    raise ValueError(f"无效的 UNSPSC 品类 {code} {zh}")
                conn.execute("DELETE FROM project_unspsc WHERE project_id=? AND zh=? "
                             "AND code<>?", (pid, zh, code))
                conn.execute("INSERT OR REPLACE INTO project_unspsc(project_id,code,zh) "
                             "VALUES(?,?,?)", (pid, code, zh))
                match = conn.execute("SELECT zh FROM project_unspsc WHERE project_id=? "
                                     "AND code=?", (pid, code)).fetchone()
                if not match or match[0] != zh:
                    raise ValueError(f"UNSPSC 中文名冲突 {code} {zh}")
                conn.execute("INSERT OR IGNORE INTO project_kind_vocab(project_id,name) "
                             "VALUES(?,?)", (pid, zh))
