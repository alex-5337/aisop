"""持久化层：SQLite 连接管理、版本化迁移与仓储（LLM 配置 / 项目 / 导入记录 / 基准清单）。

设计约束（3NF）：
- projects.id 为 8 位 UUID，不可变主键；status 独立字段表示生命周期（active/archived/deleted），
  不再把归档状态编码进键名或布尔标记；
- 子表通过外键 project_id 引用 projects(id)，不冗余存储项目名/路径；
- 基准清单拆为条目表（物料名+描述）与关键帧表，不把 JSON 塞进单列。
"""
import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from .config import (CONSOLIDATE_PROMPT, DEFAULT_AI_PROMPT, DEFAULT_KEYFRAME_THR,
                     DEFAULT_LLM_BASE, DEFAULT_LLM_MODEL, DEFAULT_WORKERS,
                     INVENTORY_PROMPT, LOCATE_PROMPT, MAX_WORKERS, ONTOLOGY_FIELDS,
                     ONTOLOGY_KIND_PRESETS, TRACK_TUNING_DEFAULTS, UNLIMITED,
                     normalize_track_cfg)
from .security import decrypt_secret, encrypt_secret

SCHEMA_VERSION = 23


def _now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _json_obj(text):
    """把 JSON 文本安全解析为 dict；非法/空值返回 {}。"""
    if isinstance(text, dict):
        return text
    try:
        v = json.loads(text or "{}")
    except (ValueError, TypeError):
        return {}
    return v if isinstance(v, dict) else {}


class Database:
    """单连接、带锁的 SQLite 封装；建表与迁移按 PRAGMA user_version 版本化执行。"""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._migrate()
        self._conn.execute("PRAGMA foreign_keys=ON")

    # ---- 连接 / 事务 ----
    @contextmanager
    def transaction(self):
        with self._lock:
            try:
                yield self._conn
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def query(self, sql, args=()):
        with self._lock:
            return self._conn.execute(sql, args).fetchall()

    def query_one(self, sql, args=()):
        with self._lock:
            return self._conn.execute(sql, args).fetchone()

    def execute(self, sql, args=()):
        with self.transaction() as c:
            return c.execute(sql, args)

    def close(self):
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass

    # ---- 迁移 ----
    def _columns(self, table):
        return [r[1] for r in self._conn.execute(f"PRAGMA table_info({table})")]

    def _migrate(self):
        c = self._conn
        version = c.execute("PRAGMA user_version").fetchone()[0]
        if version >= SCHEMA_VERSION:
            return
        c.execute("PRAGMA foreign_keys=OFF")
        self._ensure_llm_config(c)
        self._ensure_projects(c)
        self._ensure_imports(c)
        self._ensure_manifests(c)
        self._ensure_materials(c)
        self._ensure_kind_vocab(c)
        self._ensure_video_keys(c)
        self._ensure_videos(c)
        self._ensure_keyframe_overrides(c)
        self._ensure_annotation_versions(c)
        self._ensure_inventory_cache(c)
        self._ensure_app_state(c)
        self._drop_orphans(c)
        c.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
        c.commit()

    @staticmethod
    def _ensure_llm_config(c):
        c.execute("CREATE TABLE IF NOT EXISTS llm_config ("
                  "id INTEGER PRIMARY KEY CHECK(id=1), base_url TEXT, model TEXT, api_key_enc TEXT)")
        cols = [r[1] for r in c.execute("PRAGMA table_info(llm_config)")]
        for col, ddl in (("prompt", "TEXT"),
                         ("inventory_prompt", "TEXT"),
                         ("consolidate_prompt", "TEXT"),
                         ("locate_prompt", "TEXT"),
                         ("workers", f"INTEGER DEFAULT {DEFAULT_WORKERS}"),
                         ("keyframe_thr", "REAL DEFAULT 0"),
                         ("auto_add", "INTEGER DEFAULT 1"),
                         ("anchor_sec", "REAL DEFAULT 0.25"),
                         ("track_cfg", "TEXT DEFAULT '{}'")):
            if col not in cols:
                c.execute(f"ALTER TABLE llm_config ADD COLUMN {col} {ddl}")
        # manifest_cap 为 TEXT：直接存 UNLIMITED 或正整数，不用 0/NULL 哨兵。
        # 旧表曾用 INTEGER/0/NULL/中文“不限”表示不限，这里读出旧值后重建为规范 TEXT 结构。
        old = c.execute("SELECT manifest_cap FROM llm_config WHERE id=1").fetchone() \
            if "manifest_cap" in cols else None
        if old is None or old[0] is None or str(old[0]) in (UNLIMITED, "不限") or int(old[0]) <= 0:
            cap_text = UNLIMITED
        else:
            cap_text = str(int(old[0]))
        c.execute("ALTER TABLE llm_config RENAME TO llm_config_old")
        c.execute("CREATE TABLE llm_config ("
                  "id INTEGER PRIMARY KEY CHECK(id=1), base_url TEXT, model TEXT, api_key_enc TEXT, "
                  "prompt TEXT, inventory_prompt TEXT, consolidate_prompt TEXT, locate_prompt TEXT, "
                  f"workers INTEGER DEFAULT {DEFAULT_WORKERS}, keyframe_thr REAL DEFAULT 0, "
                  "auto_add INTEGER DEFAULT 1, manifest_cap TEXT NOT NULL DEFAULT 'UNLIMITED', "
                  "anchor_sec REAL NOT NULL DEFAULT 0.25, track_cfg TEXT NOT NULL DEFAULT '{}')")
        c.execute("INSERT INTO llm_config(id, base_url, model, api_key_enc, prompt, "
                  "inventory_prompt, consolidate_prompt, locate_prompt, workers, "
                  "keyframe_thr, auto_add, manifest_cap, anchor_sec, track_cfg) "
                  "SELECT id, base_url, model, api_key_enc, prompt, "
                  "inventory_prompt, consolidate_prompt, COALESCE(locate_prompt, ''), workers, "
                  "keyframe_thr, auto_add, ?, COALESCE(anchor_sec, 0.25), COALESCE(track_cfg, '{}') "
                  "FROM llm_config_old",
                  (cap_text,))
        c.execute("DROP TABLE llm_config_old")

    @staticmethod
    def _ensure_projects(c):
        cols = [r[1] for r in c.execute("PRAGMA table_info(projects)")]
        if not cols:
            c.execute(
                "CREATE TABLE projects ("
                "id TEXT PRIMARY KEY, name TEXT NOT NULL, created_at TEXT NOT NULL, "
                "status TEXT NOT NULL DEFAULT 'active' "
                "CHECK(status IN ('active','archived','deleted')), "
                "archived_at TEXT, deleted_at TEXT)")
            return
        if "dir" in cols:  # v2：dir 主键（含 _archive/ 前缀）+ archived 标记
            c.execute("CREATE TABLE projects_new ("
                      "id TEXT PRIMARY KEY, name TEXT NOT NULL, created_at TEXT NOT NULL, "
                      "status TEXT NOT NULL DEFAULT 'active' "
                      "CHECK(status IN ('active','archived','deleted')), "
                      "archived_at TEXT, deleted_at TEXT)")
            for dir_, name, created, archived, archived_at, deleted_at in c.execute(
                    "SELECT dir, name, created, archived, archived_at, deleted_at "
                    "FROM projects").fetchall():
                status = ("deleted" if deleted_at
                          else "archived" if archived else "active")
                c.execute("INSERT OR REPLACE INTO projects_new "
                          "(id, name, created_at, status, archived_at, deleted_at) "
                          "VALUES(?,?,?,?,?,?)",
                          (dir_.split("/")[-1], name, created, status,
                           archived_at, deleted_at))
            c.execute("DROP TABLE projects")
            c.execute("ALTER TABLE projects_new RENAME TO projects")
            return
        if "deleted_at" not in cols:
            c.execute("ALTER TABLE projects ADD COLUMN deleted_at TEXT")
        if "archived_at" not in cols:
            c.execute("ALTER TABLE projects ADD COLUMN archived_at TEXT")

    @staticmethod
    def _ensure_imports(c):
        cols = [r[1] for r in c.execute("PRAGMA table_info(project_imports)")]
        if not cols:
            c.execute(
                "CREATE TABLE project_imports ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "project_id TEXT NOT NULL REFERENCES projects(id), "
                "kind TEXT, source TEXT, target TEXT, count INTEGER, time TEXT)")
            return
        if "project" in cols:  # 旧列名去归档前缀
            c.execute("UPDATE project_imports "
                      "SET project=replace(project, '_archive/', '')")
            c.execute("ALTER TABLE project_imports RENAME COLUMN project TO project_id")
        # 旧表缺少外键约束 → 重建为带 REFERENCES projects(id) 的规范结构
        if not c.execute("PRAGMA foreign_key_list(project_imports)").fetchall():
            c.execute("ALTER TABLE project_imports RENAME TO project_imports_old")
            c.execute("CREATE TABLE project_imports ("
                      "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                      "project_id TEXT NOT NULL REFERENCES projects(id), "
                      "kind TEXT, source TEXT, target TEXT, count INTEGER, time TEXT)")
            c.execute("INSERT INTO project_imports(id, project_id, kind, source, target, count, time) "
                      "SELECT id, project_id, kind, source, target, count, time "
                      "FROM project_imports_old")
            c.execute("DROP TABLE project_imports_old")

    def _ensure_manifests(self, c):
        cols = self._columns("project_manifests")
        if not cols:
            c.execute("CREATE TABLE project_manifests ("
                      "project_id TEXT PRIMARY KEY REFERENCES projects(id), updated TEXT)")
            c.execute("CREATE TABLE IF NOT EXISTS project_manifest_items ("
                      "project_id TEXT NOT NULL REFERENCES projects(id), "
                      "position INTEGER NOT NULL, name TEXT NOT NULL, descr TEXT, "
                      "PRIMARY KEY(project_id, position))")
            c.execute("CREATE TABLE IF NOT EXISTS project_manifest_keyframes ("
                      "project_id TEXT NOT NULL REFERENCES projects(id), "
                      "position INTEGER NOT NULL, path TEXT NOT NULL, "
                      "PRIMARY KEY(project_id, position))")
        elif "names" in cols or "descr" in cols or "keyframes" in cols:
            # 旧结构把 names/descr/keyframes 以 JSON 存单列 → 拆为规范化子表
            rows = c.execute("SELECT project_id, names, descr, keyframes, updated "
                             "FROM project_manifests").fetchall()
            c.execute("DROP TABLE project_manifests")
            c.execute("CREATE TABLE project_manifests ("
                      "project_id TEXT PRIMARY KEY REFERENCES projects(id), updated TEXT)")
            c.execute("CREATE TABLE IF NOT EXISTS project_manifest_items ("
                      "project_id TEXT NOT NULL REFERENCES projects(id), "
                      "position INTEGER NOT NULL, name TEXT NOT NULL, descr TEXT, "
                      "PRIMARY KEY(project_id, position))")
            c.execute("CREATE TABLE IF NOT EXISTS project_manifest_keyframes ("
                      "project_id TEXT NOT NULL REFERENCES projects(id), "
                      "position INTEGER NOT NULL, path TEXT NOT NULL, "
                      "PRIMARY KEY(project_id, position))")
            for pid, names_s, desc_s, keys_s, updated in rows:
                c.execute("INSERT OR REPLACE INTO project_manifests(project_id, updated) "
                          "VALUES(?,?)", (pid, updated))
                try:
                    descs = json.loads(desc_s or "{}") if isinstance(desc_s, str) else (desc_s or {})
                except ValueError:
                    descs = {}
                names = self._json_list(names_s)
                for i, name in enumerate(names):
                    c.execute("INSERT OR REPLACE INTO project_manifest_items"
                              "(project_id, position, name, descr) VALUES(?,?,?,?)",
                              (pid, i, name, descs.get(name, "") if isinstance(descs, dict) else ""))
                for i, path in enumerate(self._json_list(keys_s)):
                    c.execute("INSERT OR REPLACE INTO project_manifest_keyframes"
                              "(project_id, position, path) VALUES(?,?,?)", (pid, i, path))
        else:
            c.execute("CREATE TABLE IF NOT EXISTS project_manifest_items ("
                      "project_id TEXT NOT NULL REFERENCES projects(id), "
                      "position INTEGER NOT NULL, name TEXT NOT NULL, descr TEXT, "
                      "PRIMARY KEY(project_id, position))")
            c.execute("CREATE TABLE IF NOT EXISTS project_manifest_keyframes ("
                      "project_id TEXT NOT NULL REFERENCES projects(id), "
                      "position INTEGER NOT NULL, path TEXT NOT NULL, "
                      "PRIMARY KEY(project_id, position))")

    @staticmethod
    def _json_list(text):
        if isinstance(text, list):
            return text
        try:
            v = json.loads(text or "[]")
        except (ValueError, TypeError):
            return []
        return v if isinstance(v, list) else []

    @staticmethod
    def _json_obj(text):
        if isinstance(text, dict):
            return text
        try:
            v = json.loads(text or "{}")
        except (ValueError, TypeError):
            return {}
        return v if isinstance(v, dict) else {}

    @staticmethod
    def _ensure_materials(c):
        """统一物料清单：项目唯一权威物料表（名称顺序=标签索引）。
        本体元数据的五个本质属性各占一列（3NF：不把 JSON 塞进单列）：
        kind 品类 / material 材质 / form 形态 / structure 结构 / function 用途。"""
        c.execute("CREATE TABLE IF NOT EXISTS project_materials ("
                  "project_id TEXT NOT NULL REFERENCES projects(id), "
                  "position INTEGER NOT NULL, name TEXT NOT NULL, "
                  "descr TEXT DEFAULT '', kind TEXT DEFAULT '', material TEXT DEFAULT '', "
                  "form TEXT DEFAULT '', structure TEXT DEFAULT '', function TEXT DEFAULT '', "
                  "PRIMARY KEY(project_id, position))")
        cols = [r[1] for r in c.execute("PRAGMA table_info(project_materials)")]
        for col in ONTOLOGY_FIELDS:
            if col not in cols:
                c.execute(f"ALTER TABLE project_materials ADD COLUMN {col} TEXT DEFAULT ''")
        # 旧版 v17 曾把本体元数据存在单个 meta JSON 列：拆平到各本质属性列后删除该列
        if "meta" in cols:
            rows = c.execute(
                "SELECT project_id, position, meta, kind, material, form, structure, function "
                "FROM project_materials").fetchall()
            for pid, pos, meta, *vals in rows:
                obj = _json_obj(meta)
                sets, args = [], []
                for col, cur in zip(ONTOLOGY_FIELDS, vals):
                    v = str(obj.get(col, "") or "").strip()
                    if v and not (cur or "").strip():
                        sets.append(f"{col}=?")
                        args.append(v)
                if sets:
                    c.execute(f"UPDATE project_materials SET {', '.join(sets)} "
                              "WHERE project_id=? AND position=?", (*args, pid, pos))
            try:
                c.execute("ALTER TABLE project_materials DROP COLUMN meta")
            except sqlite3.OperationalError:
                pass
        # 物料别名（同物异名归并结果）：alias→canonical，供标注阶段名称归一复用
        c.execute("CREATE TABLE IF NOT EXISTS project_material_aliases ("
                  "project_id TEXT NOT NULL REFERENCES projects(id), "
                  "alias TEXT NOT NULL, canonical TEXT NOT NULL, "
                  "PRIMARY KEY(project_id, alias))")

    @staticmethod
    def _ensure_kind_vocab(c):
        """项目品类词表（is-a 层级父节点）：预设种子 + 自动/手动新增词，按项目隔离。"""
        c.execute("CREATE TABLE IF NOT EXISTS project_kind_vocab ("
                  "project_id TEXT NOT NULL REFERENCES projects(id), "
                  "name TEXT NOT NULL, PRIMARY KEY(project_id, name))")

    @staticmethod
    def _ensure_video_keys(c):
        """视频关键帧预选结果（导入时前置计算）：按(项目,视频,阈值,帧签名)缓存。"""
        c.execute("CREATE TABLE IF NOT EXISTS project_video_keys ("
                  "project_id TEXT NOT NULL REFERENCES projects(id), "
                  "video TEXT NOT NULL, thr REAL NOT NULL, sig TEXT NOT NULL, "
                  "position INTEGER NOT NULL, path TEXT NOT NULL, "
                  "PRIMARY KEY(project_id, video, position))")

    @staticmethod
    def _ensure_videos(c):
        """视频来源登记：抽帧方式（smart/uniform）等，决定复核选帧是否再过运动门。"""
        c.execute("CREATE TABLE IF NOT EXISTS project_videos ("
                  "project_id TEXT NOT NULL REFERENCES projects(id), "
                  "video TEXT NOT NULL, mode TEXT NOT NULL DEFAULT 'uniform', "
                  "frame_count INTEGER DEFAULT 0, updated TEXT, "
                  "PRIMARY KEY(project_id, video))")

    @staticmethod
    def _ensure_keyframe_overrides(c):
        """手动关键帧覆盖：用户在图片列表点星号设置/取消，优先于算法选帧。
        path 存相对 images 的路径；is_key=1 强制入选，0 强制排除。"""
        c.execute("CREATE TABLE IF NOT EXISTS project_keyframe_overrides ("
                  "project_id TEXT NOT NULL REFERENCES projects(id), "
                  "path TEXT NOT NULL, is_key INTEGER NOT NULL, "
                  "PRIMARY KEY(project_id, path))")

    @staticmethod
    def _ensure_annotation_versions(c):
        """标注版本：项目级不可变快照（标注文本+类别+元数据），图片不入库。"""
        c.execute("CREATE TABLE IF NOT EXISTS project_annotation_versions ("
                  "version_id INTEGER PRIMARY KEY AUTOINCREMENT, "
                  "project_id TEXT NOT NULL REFERENCES projects(id), "
                  "name TEXT NOT NULL, note TEXT DEFAULT '', created_at TEXT NOT NULL, "
                  "image_count INTEGER DEFAULT 0, box_count INTEGER DEFAULT 0, "
                  "class_count INTEGER DEFAULT 0, model_path TEXT DEFAULT '')")
        cols = [r[1] for r in c.execute("PRAGMA table_info(project_annotation_versions)")]
        if "model_path" not in cols:
            c.execute("ALTER TABLE project_annotation_versions ADD COLUMN model_path TEXT DEFAULT ''")
        c.execute("CREATE TABLE IF NOT EXISTS project_version_classes ("
                  "version_id INTEGER NOT NULL REFERENCES project_annotation_versions(version_id), "
                  "position INTEGER NOT NULL, name TEXT NOT NULL, descr TEXT DEFAULT '', "
                  "PRIMARY KEY(version_id, position))")
        c.execute("CREATE TABLE IF NOT EXISTS project_version_labels ("
                  "version_id INTEGER NOT NULL REFERENCES project_annotation_versions(version_id), "
                  "path TEXT NOT NULL, content TEXT NOT NULL, "
                  "PRIMARY KEY(version_id, path))")

    @staticmethod
    def _ensure_inventory_cache(c):
        """逐帧盘点缓存：按(项目,图片相对路径,签名)存盘点结果，重建基线时复用未变化帧。"""
        c.execute("CREATE TABLE IF NOT EXISTS project_inventory_cache ("
                  "project_id TEXT NOT NULL REFERENCES projects(id), "
                  "path TEXT NOT NULL, sig TEXT NOT NULL, "
                  "names TEXT NOT NULL, descr TEXT NOT NULL, meta TEXT DEFAULT '', "
                  "PRIMARY KEY(project_id, path))")
        cols = [r[1] for r in c.execute("PRAGMA table_info(project_inventory_cache)")]
        if "meta" not in cols:
            c.execute("ALTER TABLE project_inventory_cache ADD COLUMN meta TEXT DEFAULT ''")

    @staticmethod
    def _ensure_app_state(c):
        """应用级键值状态（如最后打开的项目），与项目无关、不级联。"""
        c.execute("CREATE TABLE IF NOT EXISTS app_state ("
                  "key TEXT PRIMARY KEY, value TEXT)")

    @staticmethod
    def _drop_orphans(c):
        c.execute("DELETE FROM project_imports WHERE project_id NOT IN (SELECT id FROM projects)")
        c.execute("DELETE FROM project_inventory_cache WHERE project_id NOT IN (SELECT id FROM projects)")
        c.execute("DELETE FROM project_material_aliases WHERE project_id NOT IN (SELECT id FROM projects)")
        c.execute("DELETE FROM project_kind_vocab WHERE project_id NOT IN (SELECT id FROM projects)")
        c.execute("DELETE FROM project_keyframe_overrides WHERE project_id NOT IN (SELECT id FROM projects)")
        c.execute("DELETE FROM project_version_labels WHERE version_id NOT IN "
                  "(SELECT version_id FROM project_annotation_versions)")
        c.execute("DELETE FROM project_version_classes WHERE version_id NOT IN "
                  "(SELECT version_id FROM project_annotation_versions)")
        c.execute("DELETE FROM project_annotation_versions WHERE project_id NOT IN (SELECT id FROM projects)")
        c.execute("DELETE FROM project_materials WHERE project_id NOT IN (SELECT id FROM projects)")
        c.execute("DELETE FROM project_video_keys WHERE project_id NOT IN (SELECT id FROM projects)")
        c.execute("DELETE FROM project_videos WHERE project_id NOT IN (SELECT id FROM projects)")
        c.execute("DELETE FROM project_manifests WHERE project_id NOT IN (SELECT id FROM projects)")
        c.execute("DELETE FROM project_manifest_items WHERE project_id NOT IN (SELECT id FROM projects)")
        c.execute("DELETE FROM project_manifest_keyframes WHERE project_id NOT IN (SELECT id FROM projects)")


class LlmConfigStore:
    """大模型接口配置（单行表）：API Key 以 DPAPI 加密存储。"""

    def __init__(self, db):
        self.db = db

    def load(self):
        row = self.db.query_one(
            "SELECT base_url, model, api_key_enc, prompt, inventory_prompt, consolidate_prompt, "
            "locate_prompt, workers, keyframe_thr, auto_add, manifest_cap, anchor_sec, track_cfg "
            "FROM llm_config WHERE id=1")
        if row is None:
            cfg = {"base_url": DEFAULT_LLM_BASE, "model": DEFAULT_LLM_MODEL,
                   "api_key": "", "prompt": DEFAULT_AI_PROMPT,
                   "inventory_prompt": INVENTORY_PROMPT,
                   "consolidate_prompt": CONSOLIDATE_PROMPT,
                   "locate_prompt": LOCATE_PROMPT, "workers": DEFAULT_WORKERS,
                   "keyframe_thr": DEFAULT_KEYFRAME_THR, "auto_add": True,
                   "manifest_cap": UNLIMITED, "anchor_sec": 0.25,
                   "track_cfg": dict(TRACK_TUNING_DEFAULTS)}
            self._insert(cfg["base_url"], cfg["model"], "", cfg["prompt"],
                         cfg["inventory_prompt"], cfg["consolidate_prompt"],
                         cfg["workers"], cfg["keyframe_thr"], 1, UNLIMITED, 0.25,
                         locate_prompt=LOCATE_PROMPT, track_cfg=cfg["track_cfg"])
            return cfg
        try:
            anchor_sec = float(row["anchor_sec"] if row["anchor_sec"] is not None else 0.25)
        except Exception:
            anchor_sec = 0.25
        if not (0.05 <= anchor_sec <= 10.0):
            anchor_sec = 0.25
        return {
            "base_url": row["base_url"] or DEFAULT_LLM_BASE,
            "model": row["model"] or DEFAULT_LLM_MODEL,
            "api_key": decrypt_secret(row["api_key_enc"] or ""),
            "prompt": (row["prompt"] or "").strip() or DEFAULT_AI_PROMPT,
            "inventory_prompt": (row["inventory_prompt"] or "").strip() or INVENTORY_PROMPT,
            "consolidate_prompt": (row["consolidate_prompt"] or "").strip() or CONSOLIDATE_PROMPT,
            "locate_prompt": (row["locate_prompt"] or "").strip() or LOCATE_PROMPT,
            "workers": int(row["workers"] or DEFAULT_WORKERS),
            "keyframe_thr": float(row["keyframe_thr"]
                                  if row["keyframe_thr"] is not None else DEFAULT_KEYFRAME_THR),
            "auto_add": bool(row["auto_add"] if row["auto_add"] is not None else 1),
            "manifest_cap": UNLIMITED if row["manifest_cap"] == UNLIMITED else int(row["manifest_cap"]),
            "anchor_sec": anchor_sec,
            "track_cfg": normalize_track_cfg(row["track_cfg"]),
        }

    def _insert(self, base_url, model, enc, prompt, inventory_prompt, consolidate_prompt,
                workers, thr, auto_add, cap, anchor_sec=0.25, locate_prompt="", track_cfg=None):
        cap_text = UNLIMITED if cap == UNLIMITED else str(max(1, int(cap)))
        locate_prompt = (locate_prompt or "").strip() or LOCATE_PROMPT
        track_json = json.dumps(normalize_track_cfg(track_cfg), ensure_ascii=False)
        with self.db.transaction() as c:
            c.execute(
                "INSERT INTO llm_config(id, base_url, model, api_key_enc, prompt, "
                "inventory_prompt, consolidate_prompt, locate_prompt, workers, "
                "keyframe_thr, auto_add, manifest_cap, anchor_sec, track_cfg) "
                "VALUES(1,?,?,?,?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(id) DO UPDATE SET base_url=excluded.base_url, "
                "model=excluded.model, api_key_enc=excluded.api_key_enc, "
                "prompt=excluded.prompt, inventory_prompt=excluded.inventory_prompt, "
                "consolidate_prompt=excluded.consolidate_prompt, locate_prompt=excluded.locate_prompt, "
                "workers=excluded.workers, keyframe_thr=excluded.keyframe_thr, "
                "auto_add=excluded.auto_add, manifest_cap=excluded.manifest_cap, "
                "anchor_sec=excluded.anchor_sec, track_cfg=excluded.track_cfg",
                (base_url.strip().rstrip("/"), model.strip(), enc, prompt, inventory_prompt,
                 consolidate_prompt, locate_prompt, workers, thr, 1 if auto_add else 0,
                 cap_text, float(anchor_sec), track_json))

    def save(self, base_url, model, api_key, prompt, workers, keyframe_thr, auto_add, manifest_cap,
             inventory_prompt=None, consolidate_prompt=None, anchor_sec=0.25,
             locate_prompt=None, track_cfg=None):
        """全字段必传，无哨兵值；manifest_cap 取 UNLIMITED 或正整数。
        盘点/归并/找框提示词留空时回落为内置预制提示词。anchor_sec 为 AI 锚点帧间隔（秒，默认 0.25）。
        track_cfg 为跨帧串轨迹/本地跟踪/归并等高级参数（缺省用内置默认值）。"""
        prompt = (prompt or "").strip() or DEFAULT_AI_PROMPT
        inventory_prompt = (inventory_prompt or "").strip() or INVENTORY_PROMPT
        consolidate_prompt = (consolidate_prompt or "").strip() or CONSOLIDATE_PROMPT
        locate_prompt = (locate_prompt or "").strip() or LOCATE_PROMPT
        workers = max(1, min(MAX_WORKERS, int(workers)))
        keyframe_thr = max(0.0, min(0.9, float(keyframe_thr)))
        try:
            anchor_sec = float(anchor_sec)
        except Exception:
            anchor_sec = 0.25
        anchor_sec = max(0.05, min(10.0, anchor_sec))
        if manifest_cap != UNLIMITED:
            manifest_cap = max(1, int(manifest_cap))
        if track_cfg is None:
            # 主设置窗口保存接口/提示词时未传高级参数 → 保留数据库里已有的值，不重置为默认
            try:
                track_cfg = self.load().get("track_cfg")
            except Exception:
                track_cfg = None
        self._insert(base_url, model, encrypt_secret(api_key), prompt, inventory_prompt,
                     consolidate_prompt, workers, keyframe_thr, bool(auto_add), manifest_cap,
                     anchor_sec, locate_prompt, track_cfg)

    def set_auto_add(self, enabled):
        """「自动新增物料」开关（勾选=抽帧盘点识别新物料；不勾选=按现有物料清单标注）。"""
        self.load()  # 确保配置行存在
        self.db.execute("UPDATE llm_config SET auto_add=? WHERE id=1",
                        (1 if enabled else 0,))

    def set_track_cfg(self, track_cfg):
        """只更新高级参数（跨帧/跟踪/归并阈值），不影响接口、提示词等其它配置；返回规范化后的值。"""
        self.load()  # 确保配置行存在
        data = normalize_track_cfg(track_cfg)
        self.db.execute("UPDATE llm_config SET track_cfg=? WHERE id=1",
                        (json.dumps(data, ensure_ascii=False),))
        return data


class ProjectStore:
    """项目注册表 + 导入记录 + 基准清单的仓储。"""

    def __init__(self, db):
        self.db = db

    # ---- 项目注册表 ----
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

    # ---- 导入记录 ----
    def add_import(self, pid, kind, source, target, count):
        self.db.execute(
            "INSERT INTO project_imports(project_id, kind, source, target, count, time) "
            "VALUES(?,?,?,?,?,?)", (pid, kind, str(source), str(target), int(count), _now()))

    def list_imports(self, pid):
        rows = self.db.query(
            "SELECT kind, source, target, count, time FROM project_imports "
            "WHERE project_id=? ORDER BY id", (pid,))
        return [dict(r) for r in rows]

    # ---- 统一物料清单（唯一权威表：名称顺序=标签索引，本质属性各占一列） ----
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

    # ---- 项目品类词表（is-a 层级父节点；首次访问用预设种子，增删改合并同步物料 kind） ----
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

    def legacy_manifest_items(self, pid):
        """旧版独立基准条目（仅用于首次迁移到统一物料清单）。"""
        try:
            rows = self.db.query(
                "SELECT name, descr FROM project_manifest_items "
                "WHERE project_id=? ORDER BY position", (pid,))
            return [(r["name"], r["descr"] or "") for r in rows]
        except sqlite3.OperationalError:
            return []

    # ---- 视频来源登记 ----
    def video_meta_get(self, pid, video):
        return self.db.query_one(
            "SELECT mode, frame_count FROM project_videos WHERE project_id=? AND video=?",
            (pid, video))

    def video_meta_set(self, pid, video, mode, frame_count):
        with self.db.transaction() as c:
            c.execute("INSERT INTO project_videos(project_id, video, mode, frame_count, updated) "
                      "VALUES(?,?,?,?,?) ON CONFLICT(project_id, video) DO UPDATE SET "
                      "mode=excluded.mode, frame_count=excluded.frame_count, updated=excluded.updated",
                      (pid, video, mode, int(frame_count), _now()))

    # ---- 视频关键帧预选缓存（path 存相对 images 的路径，项目移动后仍可复原） ----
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

    # ---- 手动关键帧覆盖（点星号设置，优先于算法） ----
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

    # ---- 标注版本（项目级不可变快照） ----
    def version_create(self, pid, name, note, classes, labels, image_count, box_count,
                       model_path=""):
        """classes=[(name,descr)…]（顺序=标签索引），labels={相对labels路径: 文本}。返回版本号。"""
        with self.db.transaction() as c:
            cur = c.execute(
                "INSERT INTO project_annotation_versions"
                "(project_id, name, note, created_at, image_count, box_count, class_count, model_path) "
                "VALUES(?,?,?,?,?,?,?,?)",
                (pid, name, note or "", _now(), int(image_count), int(box_count), len(classes),
                 model_path or ""))
            vid = cur.lastrowid
            for i, (n, d) in enumerate(classes):
                c.execute("INSERT INTO project_version_classes(version_id, position, name, descr) "
                          "VALUES(?,?,?,?)", (vid, i, n, d or ""))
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
        labels = {r["path"]: r["content"] for r in self.db.query(
            "SELECT path, content FROM project_version_labels WHERE version_id=?", (vid,))}
        return {"id": h["version_id"], "name": h["name"], "note": h["note"] or "",
                "created": h["created_at"], "image_count": h["image_count"],
                "box_count": h["box_count"], "class_count": h["class_count"],
                "model_path": h["model_path"] or "", "classes": classes, "labels": labels}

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

    # ---- 应用级状态 ----
    def get_app_state(self, key):
        row = self.db.query_one("SELECT value FROM app_state WHERE key=?", (key,))
        return row["value"] if row else None

    def set_app_state(self, key, value):
        self.db.execute(
            "INSERT INTO app_state(key, value) VALUES(?,?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, value))

    def delete_app_state(self, key):
        self.db.execute("DELETE FROM app_state WHERE key=?", (key,))

    # ---- 逐帧盘点缓存 ----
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

    # ---- 基准（统一后仅记录“上次盘点所用的关键帧”） ----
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
