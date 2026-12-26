"""SQLite 连接封装、版本化建表迁移与连接级工具。"""

import json
import sqlite3
import threading

from contextlib import contextmanager
from pathlib import Path
from ..config import DEFAULT_WORKERS, ONTOLOGY_FIELDS, UNLIMITED

from ._common import _json_obj
from .kind_migration import migrate_kind_paths
from .unspsc import seed_unspsc

SCHEMA_VERSION = 29
_KIND_PATH_VERSION = 27
_LEGACY_SCHEMA_VERSION = 26


class Database:
    """单连接、带锁的 SQLite 封装；建表与迁移按 PRAGMA user_version 版本化执行。"""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        try:
            self._migrate()
        except Exception:
            self._conn.close()
            raise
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
        if version < _LEGACY_SCHEMA_VERSION:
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
        with self.transaction() as conn:
            if version < _KIND_PATH_VERSION:
                migrate_kind_paths(conn)
            seed_unspsc(conn)
            conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")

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
                         ("track_cfg", "TEXT DEFAULT '{}'"),
                         ("occlusion_mode", "TEXT DEFAULT 'object'"),
                         ("ai_view_mode", "TEXT DEFAULT 'keyframes'"),
                         ("v2_detect_prompt", "TEXT DEFAULT ''"),
                         ("v2_miss_prompt", "TEXT DEFAULT ''"),
                         ("v2_track_name_prompt", "TEXT DEFAULT ''"),
                         ("v2_kind_merge_prompt", "TEXT DEFAULT ''")):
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
                  "anchor_sec REAL NOT NULL DEFAULT 0.25, track_cfg TEXT NOT NULL DEFAULT '{}', "
                  "occlusion_mode TEXT NOT NULL DEFAULT 'object', "
                  "ai_view_mode TEXT NOT NULL DEFAULT 'keyframes', "
                  "v2_detect_prompt TEXT NOT NULL DEFAULT '', "
                  "v2_miss_prompt TEXT NOT NULL DEFAULT '', "
                  "v2_track_name_prompt TEXT NOT NULL DEFAULT '', "
                  "v2_kind_merge_prompt TEXT NOT NULL DEFAULT '')")
        c.execute("INSERT INTO llm_config(id, base_url, model, api_key_enc, prompt, "
                  "inventory_prompt, consolidate_prompt, locate_prompt, workers, "
                  "keyframe_thr, auto_add, manifest_cap, anchor_sec, track_cfg, occlusion_mode, "
                  "ai_view_mode, v2_detect_prompt, v2_miss_prompt, v2_track_name_prompt, "
                  "v2_kind_merge_prompt) "
                  "SELECT id, base_url, model, api_key_enc, prompt, "
                  "inventory_prompt, consolidate_prompt, COALESCE(locate_prompt, ''), workers, "
                  "keyframe_thr, auto_add, ?, COALESCE(anchor_sec, 0.25), COALESCE(track_cfg, '{}'), "
                  "COALESCE(occlusion_mode, 'object'), COALESCE(ai_view_mode, 'keyframes'), "
                  "COALESCE(v2_detect_prompt, ''), COALESCE(v2_miss_prompt, ''), "
                  "COALESCE(v2_track_name_prompt, ''), COALESCE(v2_kind_merge_prompt, '') "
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
                  "meta TEXT DEFAULT '{}', "
                  "PRIMARY KEY(version_id, position))")
        vcols = [r[1] for r in c.execute("PRAGMA table_info(project_version_classes)")]
        if "meta" not in vcols:
            c.execute("ALTER TABLE project_version_classes ADD COLUMN meta TEXT DEFAULT '{}'")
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
