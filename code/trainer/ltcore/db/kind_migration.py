"""把旧项目的品类路径升级为单个品类词，历史版本保持只读。"""

import json

from ..config import single_kind
from ._common import _json_obj


def _flatten_state(state):
    meta = state.get("meta") or {}
    old = {}
    for name, attrs in meta.items():
        if isinstance(attrs, dict) and "-" in str(attrs.get("kind") or ""):
            old[name] = attrs["kind"]
            attrs["kind"] = single_kind(attrs["kind"])
    for item in state.get("dictionary") or []:
        if not isinstance(item, dict):
            continue
        kind = old.get(item.get("name"))
        definition = item.get("definition") or ""
        if kind and (definition == kind or definition.startswith(kind + "；")):
            item["definition"] = single_kind(kind) + definition[len(kind):]
    for item in state.get("video_inventory") or []:
        if isinstance(item, dict) and "kind" in item:
            item["kind"] = single_kind(item["kind"])
    hierarchy = state.get("hierarchy") or {}
    parent = hierarchy.get("parent") or {}
    if parent:
        groups = {}
        ungrouped = []
        for name, word in parent.items():
            kind = single_kind(word)
            parent[name] = kind
            if kind:
                groups.setdefault(kind, []).append(name)
            else:
                ungrouped.append(name)
        hierarchy.update(groups=groups, ungrouped=ungrouped)
        state["kinds"] = list(groups)
    elif "kinds" in state:
        state["kinds"] = list(dict.fromkeys(filter(None, map(single_kind, state["kinds"]))))
    if "kinds_new" in state:
        current = set(state.get("kinds") or [])
        state["kinds_new"] = list(dict.fromkeys(
            k for k in map(single_kind, state["kinds_new"]) if k in current))
        if isinstance(state.get("stats"), dict):
            state["stats"]["kinds_new"] = len(state["kinds_new"])


def migrate_kind_paths(conn):
    """只按项目合并重名品类，保留物料顺序、编号、框和轨迹。"""
    rows = conn.execute("SELECT project_id, name FROM project_kind_vocab WHERE name LIKE '%-%'").fetchall()
    for pid, word in rows:
        kind = single_kind(word)
        if kind:
            conn.execute("INSERT OR IGNORE INTO project_kind_vocab(project_id,name) VALUES(?,?)",
                         (pid, kind))
        conn.execute("DELETE FROM project_kind_vocab WHERE project_id=? AND name=?", (pid, word))
    rows = conn.execute(
        "SELECT project_id, position, kind FROM project_materials WHERE kind LIKE '%-%'").fetchall()
    for pid, pos, word in rows:
        kind = single_kind(word)
        conn.execute("UPDATE project_materials SET kind=? WHERE project_id=? AND position=?",
                     (kind, pid, pos))
        if kind:
            conn.execute("INSERT OR IGNORE INTO project_kind_vocab(project_id,name) VALUES(?,?)",
                         (pid, kind))
    for key, value in conn.execute("SELECT key,value FROM app_state WHERE key GLOB 'v2_state_*'"):
        state = _json_obj(value)
        if state.get("v2"):
            _flatten_state(state)
            conn.execute("UPDATE app_state SET value=? WHERE key=?",
                         (json.dumps(state, ensure_ascii=False), key))
