"""轨迹优先命名：跨帧实例轨迹（含单帧）的多视图集合喂大模型定名与本质属性。

每条轨迹先做外观纯度拆分（串号的异类视图分开命名），再采样跨帧差异最大的若干视图，
一次多图调用量身定制类名/属性/品类；命名只依据该轨迹自身的视图与属性，
轨迹间同名归并与跨类归并由后续阶段完成。结果按轨迹输入签名缓存，输入未变不再重问。
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter

from PIL import Image

from ..config import ONTOLOGY_FIELDS, is_valid_new_kind
from .prompts import TRACK_NAME_PROMPT, build_track_name_prompt
from .dictionary import normalize_kind, has_label_evidence
from .kindmerge import _image_clusters, obs_features, summarize_meta
from .classnorm import essence_conflict, suggest_existing_names
from .imaging import _obs_crop_im, _prep_llm_crop, CROP_MIN_SIDE, LABEL_CROP_MIN_SIDE
from ._shared import _match_class_name, _obs_sig_part, _pick_diverse_obs

TRACK_MAX_VIEWS = 8   # 单条轨迹一次命名最多喂给大模型的视图数


def build_track_units(valid_obs, obs_instances, obs_by_id, on_log=None):
    """实例轨迹 + 未归属单帧轨迹；多成员轨迹先按外观聚类做纯度拆分。"""
    covered = set()
    units = []
    splits = 0
    for members in obs_instances:
        ids = [i for i in members if i in obs_by_id]
        if not ids:
            continue
        covered.update(ids)
        if len(ids) >= 2:
            # 去掉实例归属再聚类，避免同一 inst_id 被强制并成一簇而掩盖串号
            copies = [dict(obs_by_id[i], inst_id=None) for i in ids]
            clusters = _image_clusters(copies)
            # 全单例簇说明没有任何外观相似证据（特征缺失），不拆，保留整条轨迹
            if len(clusters) > 1 and any(len(c) >= 2 for c in clusters):
                splits += 1
                for c in clusters:
                    units.append([o["id"] for o in c])
                continue
        units.append(ids)
    for o in valid_obs:
        if o["id"] not in covered:
            units.append([o["id"]])
    units.sort(key=lambda ids: min(ids))
    if on_log and splits:
        on_log("轨迹纯度拆分：%d 条轨迹混入异类视图，已按外观拆开分别命名" % splits)
    return units, splits


def _dominant_kind(objs):
    cnt = Counter(str(o.get("kind") or "") for o in objs if o.get("kind"))
    return cnt.most_common(1)[0][0] if cnt else ""


def _track_line(objs, dom_kind):
    frames = len({o.get("frame") for o in objs})
    agg = summarize_meta(objs)
    bits = []
    for field in ("material", "form", "structure", "function"):
        vals = agg.get(field) or []
        if vals:
            bits.append("%s=%s" % (field, "/".join(vals)))
    return ("该轨迹共 %d 框、出现于 %d 帧；初判品类：%s；属性摘要：%s"
            % (len(objs), frames, dom_kind or "未定", "；".join(bits) or "属性缺失"))


def _track_ref_names(dom_kind, auto_add, existing_names, existing_meta, kind_list):
    if auto_add:
        return [n for n in existing_names
                if normalize_kind((existing_meta.get(n) or {}).get("kind", ""),
                                  n, kind_list) == dom_kind]
    return list(existing_names)


def track_name_sig(ids, obs_by_id, ref_names, auto_add, cfg, rotations):
    payload = {"auto_add": bool(auto_add), "ref": list(ref_names),
               "model": cfg.get("model"), "rot": int(rotations),
               "prompt": TRACK_NAME_PROMPT,
               "crop_side": _crop_side(ids, obs_by_id),
               "obs": [_obs_sig_part(obs_by_id[i]) for i in ids if i in obs_by_id]}
    return hashlib.md5(json.dumps(payload, ensure_ascii=False, sort_keys=True,
                                  default=str).encode("utf-8")).hexdigest()


def _crop_side(ids, obs_by_id):
    """标签/手性证据轨迹的裁剪分辨率下限。"""
    if any(has_label_evidence("", obs_by_id[i].get("meta"))
           for i in ids if i in obs_by_id):
        return LABEL_CROP_MIN_SIDE
    return CROP_MIN_SIDE


def _is_content_audit_error(err):
    s = str(err).lower()
    return "data_inspection_failed" in s or "inappropriate content" in s


def _parse_track_obj(obj):
    if not isinstance(obj, dict):
        return None
    meta = obj.get("meta") if isinstance(obj.get("meta"), dict) else {}
    aliases = []
    for a in (obj.get("aliases") or []):
        a = str(a or "").strip()
        if a and a not in aliases:
            aliases.append(a)
    return {"usable": bool(obj.get("usable", True)),
            "name": str(obj.get("name") or "").strip(),
            "desc": str(obj.get("desc") or "").strip()[:500],
            "meta": {k: str(meta.get(k, "") or "").strip()[:60] for k in ONTOLOGY_FIELDS},
            "aliases": aliases,
            "reason": str(obj.get("reason") or "").strip()[:200]}


def name_track_job(ids, *, cfg, ask_json, obs_by_id, img_cache, project_root,
                   existing_names, existing_desc, existing_meta, auto_add, kind_list,
                   cache=None, pid=None, rotations=8):
    """单条轨迹：采样多视图 → 多图定名调用（审核失败退代表图重试）→ 解析。"""
    objs = [obs_by_id[i] for i in ids if i in obs_by_id]
    dom_kind = _dominant_kind(objs)
    ref_names = _track_ref_names(dom_kind, auto_add, existing_names, existing_meta, kind_list)
    if cache is not None and pid:
        sig = track_name_sig(ids, obs_by_id, ref_names, auto_add, cfg, rotations)
        try:
            hit = cache.inv_cache_get(pid, "v2track:%d" % min(ids), sig)
        except Exception:
            hit = None
        if hit is not None and isinstance(hit[2], dict) and isinstance(hit[2].get("parsed"), dict):
            return {"parsed": hit[2]["parsed"], "error": "", "retry_mode": "cache",
                    "dom_kind": dom_kind}
    views = _pick_diverse_obs(ids, obs_by_id, limit=min(TRACK_MAX_VIEWS, len(ids)))
    crop_side = _crop_side(ids, obs_by_id)
    prompt = build_track_name_prompt(
        len(views), _track_line(objs, dom_kind), ref_names,
        {n: existing_desc.get(n, "") for n in ref_names}, auto_add, kind_list)

    def _call(view_list):
        imgs = []
        for s in view_list:
            im = _obs_crop_im(s, img_cache, project_root)
            imgs.append(_prep_llm_crop(im, min_side=crop_side) if im is not None
                        else Image.new("RGB", (64, 64), (128, 128, 128)))
        return ask_json(cfg, prompt, imgs)

    retry_mode = ""
    try:
        obj = _call(views)
        err = ""
    except Exception as ex:
        err = str(ex)[:160]
        obj = None
        low = err.lower()
        if len(views) > 1 and (_is_content_audit_error(ex) or "inspection" in low
                               or "inappropriate" in low or "审核" in err):
            try:
                obj = _call(views[:1])
                retry_mode = "rep_only"
                err = ""
            except Exception as ex2:
                err = str(ex2)[:160]
    parsed = _parse_track_obj(obj)
    if cache is not None and pid and parsed is not None and not err:
        try:
            cache.inv_cache_put(pid, "v2track:%d" % min(ids), sig, [], {},
                                {"parsed": parsed})
        except Exception:
            pass
    return {"parsed": parsed, "error": err, "retry_mode": retry_mode,
            "dom_kind": dom_kind}


def track_entry(parsed, ids, obs_by_id, dom_kind, auto_add,
                existing_names, existing_desc, existing_meta, kind_list):
    """解析结果 → 类条目；无法定名时返回 (None, 复核原因)。"""
    objs = [obs_by_id[i] for i in ids if i in obs_by_id]
    if not parsed or not parsed.get("usable", True):
        return None, "轨迹主体非标注目标或无法判断（%s），待人工确认" % (
            (parsed or {}).get("reason") or "模型判为不可用")
    raw_name = parsed.get("name")
    name = _match_class_name(raw_name, dom_kind, auto_add, existing_names)
    feats = [obs_features(o) for o in objs]
    mat = Counter(f["mat"] for f in feats if f["mat"] != "unknown").most_common(1)
    shape = Counter(f["shape"] for f in feats if f["shape"] != "unknown").most_common(1)
    sig = (mat[0][0] if mat else "unknown", shape[0][0] if shape else "unknown", "any")
    cand = {"sig": sig, "meta_summary": summarize_meta(objs)}
    if not name:
        if auto_add:
            return None, "轨迹命名无效（%s），未获模型归类，待人工确认" % (raw_name or "空")
        sugs = suggest_existing_names(cand, existing_names, existing_meta, existing_desc)
        reason = ("闭集未匹配已有类别（最相近：%s），未自动归类，待人工确认"
                  % "、".join(sugs)) if sugs else \
            "闭集未匹配已有类别，未自动归类，待人工确认"
        return None, reason
    if not auto_add:
        em = dict((existing_meta or {}).get(name) or {})
        if em and essence_conflict(sig, em):
            sugs = suggest_existing_names(cand, existing_names, existing_meta, existing_desc)
            reason = ("闭集未匹配已有类别（最相近：%s），未自动归类，待人工确认"
                      % "、".join(sugs)) if sugs else \
                "闭集未匹配已有类别，未自动归类，待人工确认"
            return None, reason
    meta = {k: str((parsed.get("meta") or {}).get(k, "") or "").strip()
            for k in ONTOLOGY_FIELDS}
    raw_kind = meta.get("kind") or ""
    k = normalize_kind(raw_kind, name, kind_list)
    if not k and is_valid_new_kind(raw_kind):
        k = raw_kind
    if not k:
        k = dom_kind
    if k:
        meta["kind"] = k
    desc = str(parsed.get("desc") or "").strip()
    if not auto_add:
        for f, v in ((existing_meta or {}).get(name) or {}).items():
            if v:
                meta[f] = v
        desc = str((existing_desc or {}).get(name) or "") or desc
    ent = {"name": name, "desc": desc[:500], "meta": meta,
           "aliases": list(parsed.get("aliases") or []),
           "members": list(ids), "cand_members": [list(ids)],
           "fallback": False, "bucket_kind": dom_kind}
    return ent, ""


def review_track(ids, obs_by_id, reason):
    for oid in ids:
        o = obs_by_id.get(oid)
        if o is not None:
            o.setdefault("review", []).append(reason)
