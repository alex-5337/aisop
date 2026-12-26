"""大模型接口配置仓储（单行表，API Key 以 DPAPI 加密存储）。"""

import hashlib
import json

from ..config import CONSOLIDATE_PROMPT, DEFAULT_AI_PROMPT, DEFAULT_KEYFRAME_THR, DEFAULT_LLM_BASE, DEFAULT_LLM_MODEL, DEFAULT_WORKERS, INVENTORY_PROMPT, LOCATE_PROMPT, MAX_WORKERS, TRACK_TUNING_DEFAULTS, UNLIMITED, normalize_track_cfg
from ..security import decrypt_secret, encrypt_secret

# 仅替换与上一版预设完全一致的正文，用户编辑过的提示词保留。
_OLD_PROMPT_HASHES = {
    "v2_detect_prompt": "7ce6f621da4b6e52e24fc0ca5cc6192f916a26561aa3340d7e9827914d1f39b2",
    "v2_miss_prompt": "d9767bef5b79f5ce1bedff816d6f53f21d46a1c9e6498bf5f7fa8fe503846652",
    "v2_track_name_prompt": "05d1fa7b1766a8a7e73a4f44bab6d688e0e8b2f894cab9eeb59f09880373e680",
    "v2_kind_merge_prompt": "da76c63b4e9ec6b09d0f8dd0343de3ecbb9cd7cf9586bb9230f561807fa6b5ed",
}


def _v2_prompt_defaults():
    """v2 四类当前生效提示词的代码内置默认（首次加载时写入数据库）。"""
    from ..llm_v2 import (
        DETECT_MISS_PROMPT,
        DETECT_PROMPT,
        KIND_GROUP_MERGE_PROMPT,
        TRACK_NAME_PROMPT,
    )
    return {
        "v2_detect_prompt": DETECT_PROMPT,
        "v2_miss_prompt": DETECT_MISS_PROMPT,
        "v2_track_name_prompt": TRACK_NAME_PROMPT,
        "v2_kind_merge_prompt": KIND_GROUP_MERGE_PROMPT,
    }


class LlmConfigStore:
    """大模型接口配置（单行表）：API Key 以 DPAPI 加密存储。"""

    def __init__(self, db):
        self.db = db

    def load(self):
        row = self.db.query_one(
            "SELECT base_url, model, api_key_enc, prompt, inventory_prompt, consolidate_prompt, "
            "locate_prompt, workers, keyframe_thr, auto_add, manifest_cap, anchor_sec, track_cfg, "
            "occlusion_mode, ai_view_mode, v2_detect_prompt, v2_miss_prompt, "
            "v2_track_name_prompt, v2_kind_merge_prompt FROM llm_config WHERE id=1")
        v2_defaults = _v2_prompt_defaults()
        if row is None:
            cfg = {"base_url": DEFAULT_LLM_BASE, "model": DEFAULT_LLM_MODEL,
                   "api_key": "", "prompt": DEFAULT_AI_PROMPT,
                   "inventory_prompt": INVENTORY_PROMPT,
                   "consolidate_prompt": CONSOLIDATE_PROMPT,
                   "locate_prompt": LOCATE_PROMPT, "workers": DEFAULT_WORKERS,
                   "keyframe_thr": DEFAULT_KEYFRAME_THR, "auto_add": True,
                   "manifest_cap": UNLIMITED, "anchor_sec": 0.25,
                   "track_cfg": dict(TRACK_TUNING_DEFAULTS),
                   "occlusion_mode": "object",
                   "ai_view_mode": "keyframes",
                   **v2_defaults}
            self._insert(cfg["base_url"], cfg["model"], "", cfg["prompt"],
                         cfg["inventory_prompt"], cfg["consolidate_prompt"],
                         cfg["workers"], cfg["keyframe_thr"], 1, UNLIMITED, 0.25,
                         locate_prompt=LOCATE_PROMPT, track_cfg=cfg["track_cfg"],
                         **v2_defaults)
            return cfg
        try:
            anchor_sec = float(row["anchor_sec"] if row["anchor_sec"] is not None else 0.25)
        except Exception:
            anchor_sec = 0.25
        if not (0.05 <= anchor_sec <= 10.0):
            anchor_sec = 0.25
        v2_vals = {k: str(row[k] or "").strip() for k in v2_defaults}
        missing = [k for k, v in v2_vals.items()
                   if not v or hashlib.sha256(v.encode("utf-8")).hexdigest() == _OLD_PROMPT_HASHES[k]]
        if missing:
            # v2 提示词以数据库为存放地：老库/空值首次加载时写入代码内置默认
            for k in missing:
                v2_vals[k] = v2_defaults[k]
            try:
                self.db.execute(
                    "UPDATE llm_config SET v2_detect_prompt=?, v2_miss_prompt=?, "
                    "v2_track_name_prompt=?, v2_kind_merge_prompt=? WHERE id=1",
                    (v2_vals["v2_detect_prompt"], v2_vals["v2_miss_prompt"],
                     v2_vals["v2_track_name_prompt"], v2_vals["v2_kind_merge_prompt"]))
            except Exception:
                pass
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
            "occlusion_mode": (str(row["occlusion_mode"] or "object").strip()
                               if str(row["occlusion_mode"] or "object").strip() in ("object", "frame", "keep")
                               else "object"),
            "ai_view_mode": (str(row["ai_view_mode"] or "keyframes").strip()
                             if str(row["ai_view_mode"] or "keyframes").strip() in ("keyframes", "all")
                             else "keyframes"),
            **v2_vals,
        }

    def _insert(self, base_url, model, enc, prompt, inventory_prompt, consolidate_prompt,
                workers, thr, auto_add, cap, anchor_sec=0.25, locate_prompt="", track_cfg=None,
                occlusion_mode="object", ai_view_mode="keyframes",
                v2_detect_prompt="", v2_miss_prompt="", v2_track_name_prompt="",
                v2_kind_merge_prompt=""):
        cap_text = UNLIMITED if cap == UNLIMITED else str(max(1, int(cap)))
        locate_prompt = (locate_prompt or "").strip() or LOCATE_PROMPT
        track_json = json.dumps(normalize_track_cfg(track_cfg), ensure_ascii=False)
        occl = occlusion_mode if occlusion_mode in ("object", "frame", "keep") else "object"
        view = ai_view_mode if ai_view_mode in ("keyframes", "all") else "keyframes"
        with self.db.transaction() as c:
            c.execute(
                "INSERT INTO llm_config(id, base_url, model, api_key_enc, prompt, "
                "inventory_prompt, consolidate_prompt, locate_prompt, workers, "
                "keyframe_thr, auto_add, manifest_cap, anchor_sec, track_cfg, occlusion_mode, "
                "ai_view_mode, v2_detect_prompt, v2_miss_prompt, v2_track_name_prompt, "
                "v2_kind_merge_prompt) "
                "VALUES(1,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(id) DO UPDATE SET base_url=excluded.base_url, "
                "model=excluded.model, api_key_enc=excluded.api_key_enc, "
                "prompt=excluded.prompt, inventory_prompt=excluded.inventory_prompt, "
                "consolidate_prompt=excluded.consolidate_prompt, locate_prompt=excluded.locate_prompt, "
                "workers=excluded.workers, keyframe_thr=excluded.keyframe_thr, "
                "auto_add=excluded.auto_add, manifest_cap=excluded.manifest_cap, "
                "anchor_sec=excluded.anchor_sec, track_cfg=excluded.track_cfg, "
                "occlusion_mode=excluded.occlusion_mode, ai_view_mode=excluded.ai_view_mode, "
                "v2_detect_prompt=excluded.v2_detect_prompt, v2_miss_prompt=excluded.v2_miss_prompt, "
                "v2_track_name_prompt=excluded.v2_track_name_prompt, "
                "v2_kind_merge_prompt=excluded.v2_kind_merge_prompt",
                (base_url.strip().rstrip("/"), model.strip(), enc, prompt, inventory_prompt,
                 consolidate_prompt, locate_prompt, workers, thr, 1 if auto_add else 0,
                 cap_text, float(anchor_sec), track_json, occl, view,
                 str(v2_detect_prompt or "").strip(), str(v2_miss_prompt or "").strip(),
                 str(v2_track_name_prompt or "").strip(), str(v2_kind_merge_prompt or "").strip()))

    def save(self, base_url, model, api_key, prompt, workers, keyframe_thr, auto_add, manifest_cap,
             inventory_prompt=None, consolidate_prompt=None, anchor_sec=0.25,
             locate_prompt=None, track_cfg=None, occlusion_mode=None, ai_view_mode=None,
             v2_detect_prompt=None, v2_miss_prompt=None, v2_track_name_prompt=None,
             v2_kind_merge_prompt=None):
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
        if occlusion_mode is None:
            try:
                occlusion_mode = self.load().get("occlusion_mode")
            except Exception:
                occlusion_mode = "object"
        if ai_view_mode is None:
            try:
                ai_view_mode = self.load().get("ai_view_mode")
            except Exception:
                ai_view_mode = "keyframes"
        v2_keys = ("v2_detect_prompt", "v2_miss_prompt",
                   "v2_track_name_prompt", "v2_kind_merge_prompt")
        v2_vals = [v2_detect_prompt, v2_miss_prompt, v2_track_name_prompt, v2_kind_merge_prompt]
        if any(v is None for v in v2_vals):
            try:
                old = self.load()
            except Exception:
                old = {}
            v2_vals = [old.get(k, "") if v is None else v for k, v in zip(v2_keys, v2_vals)]
        self._insert(base_url, model, encrypt_secret(api_key), prompt, inventory_prompt,
                     consolidate_prompt, workers, keyframe_thr, bool(auto_add), manifest_cap,
                     anchor_sec, locate_prompt, track_cfg, occlusion_mode, ai_view_mode,
                     *v2_vals)

    def set_auto_add(self, enabled):
        """「自动新增物料」开关（勾选=抽帧盘点识别新物料；不勾选=按现有物料清单标注）。"""
        self.load()  # 确保配置行存在
        self.db.execute("UPDATE llm_config SET auto_add=? WHERE id=1",
                        (1 if enabled else 0,))

    def set_ai_view_mode(self, mode):
        """AI 看图模式：keyframes=只看关键帧（其余本地跟踪补框）；all=全部帧逐帧找框。"""
        self.load()
        val = "all" if str(mode or "").strip() == "all" else "keyframes"
        self.db.execute("UPDATE llm_config SET ai_view_mode=? WHERE id=1", (val,))
        return val

    def set_occlusion_mode(self, mode):
        """只更新批量遮挡处理模式（object/frame/keep）；非法值回落默认 object。"""
        self.load()  # 确保配置行存在
        val = str(mode or "object").strip()
        if val not in ("object", "frame", "keep"):
            val = "object"
        self.db.execute("UPDATE llm_config SET occlusion_mode=? WHERE id=1", (val,))
        return val

    def set_track_cfg(self, track_cfg):
        """只更新高级参数（跨帧/跟踪/归并阈值），不影响接口、提示词等其它配置；返回规范化后的值。"""
        self.load()  # 确保配置行存在
        data = normalize_track_cfg(track_cfg)
        self.db.execute("UPDATE llm_config SET track_cfg=? WHERE id=1",
                        (json.dumps(data, ensure_ascii=False),))
        return data
