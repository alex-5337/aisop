"""品类内合并：图片特征提取、样例图配额、混入样例拆分与桶内候选定类。"""
from __future__ import annotations

import re

from ..config import ONTOLOGY_FIELDS
from ..llm import _ahash, _crop_sharpness
from .geometry import _run_pool
from .imaging import _obs_crop_im
from .dictionary import _definition_of
from .kindmerge import _material_cat, _primary_shape, _hash_dist_safe, summarize_meta
from ._shared import MAX_MERGE_IMAGES, _match_class_name

KIND_SAMPLES_PER_GROUP = 3


def _center_luma(im):
    """裁剪图中心 50% 区域的平均亮度，用于区分白色件与深色件。"""
    try:
        w, h = im.size
        if w <= 0 or h <= 0:
            return None
        x1, y1 = int(w * 0.25), int(h * 0.25)
        x2, y2 = max(x1 + 1, int(w * 0.75)), max(y1 + 1, int(h * 0.75))
        g = im.crop((x1, y1, min(w, x2), min(h, y2))).convert("L").resize((8, 8))
        px = list(g.getdata())
        return round(sum(px) / float(len(px)), 1) if px else None
    except Exception:
        return None


def _load_obs_hashes(obs_list, project_root, img_cache, w, cancel, on_log, progress=None):
    if not obs_list:
        return
    if progress is not None:
        progress.update({"stage": "merge", "label": "按品类合并 · 图片特征", "done": 0,
                         "total": len(obs_list)})

    def _job(i):
        o = obs_list[i]
        try:
            im = _obs_crop_im(o, img_cache, project_root)
            if im is None:
                return None, 0.0, None
            return _ahash(im), float(_crop_sharpness(im)), _center_luma(im)
        except Exception:
            return None, 0.0, None

    res = _run_pool(list(range(len(obs_list))), _job, w, cancel, progress,
                    on_log, 50, "提取图片特征")
    for i, o in enumerate(obs_list):
        r = res.get(i)
        if isinstance(r, tuple) and len(r) >= 2:
            o["hash"], o["sharp"] = r[0], r[1]
            o["cluma"] = r[2] if len(r) >= 3 else None
        else:
            o["hash"], o["sharp"], o["cluma"] = None, 0.0, None


_SHAPE_CN = {"strip": "长条", "flat": "扁平", "block": "块状", "crumple": "团状",
             "curved": "弧形", "ring": "环形", "bag": "袋状"}
_MAT_CN = {"纸": "纸质", "塑料": "塑料", "金属": "金属", "泡沫": "泡沫",
           "玻璃": "玻璃", "布": "布质"}


def _fallback_class_name(cand, kind, used_names):
    sig = cand.get("sig") or ("unknown", "unknown", "unknown")
    mat, shape = sig[0], sig[1]
    parts = []
    if mat in _MAT_CN:
        parts.append(_MAT_CN[mat])
    if shape in _SHAPE_CN:
        parts.append(_SHAPE_CN[shape])
    parts.append(str(kind))
    name = "".join(parts)
    if len(name) < 2:
        name = "通用" + str(kind)
    if len(name) > 10:
        name = name[:10]
    base = name
    i = 2
    while name in used_names:
        suf = str(i)
        name = base[:10 - len(suf)] + suf
        i += 1
    return name


def _bg(text):
    s = re.sub(r"\W+", "", str(text or ""))
    return {s[i:i + 2] for i in range(len(s) - 1)} if len(s) >= 2 else set()


def _cand_class_score(cand, ent):
    sig = cand.get("sig") or ("unknown", "unknown", "unknown")
    meta = ent.get("meta") or {}
    score = 0.0
    if sig[0] != "unknown" and _material_cat(meta) == sig[0]:
        score += 3.0
    if sig[1] != "unknown" and _primary_shape(meta.get("form", "")) == sig[1]:
        score += 3.0
    cand_text = " ".join(v for vals in (cand.get("meta_summary") or {}).values() for v in vals)
    cl_text = " ".join([ent.get("name", ""), ent.get("desc", "")]
                       + [str(v) for v in meta.values()])
    a, b = _bg(cand_text), _bg(cl_text)
    if a and b:
        score += 5.0 * len(a & b) / float(len(a | b))
    return score


def _closest_existing_name(cand, existing_names, existing_meta):
    if not existing_names:
        return ""
    if len(existing_names) == 1:
        return existing_names[0]
    cand_text = " ".join(v for vals in (cand.get("meta_summary") or {}).values() for v in vals)
    a = _bg(cand_text) | set((cand.get("sig") or ()))
    best, best_score = existing_names[0], -1.0
    for n in existing_names:
        mt = (existing_meta or {}).get(n) or {}
        b = _bg(n) | _bg(" ".join(str(v) for v in mt.values()))
        score = len(a & b) / float(len(a | b)) if a and b else 0.0
        if score > best_score:
            best_score, best = score, n
    return best


def _allocate_sample_limits(cands, total=MAX_MERGE_IMAGES, max_each=KIND_SAMPLES_PER_GROUP):
    """在总图数上限内为每个候选组分配样例图数量：每组至少 1 张，余量按样本数轮转补到最多 3 张。"""
    n = len(cands)
    if n <= 0:
        return []
    limits = [1] * n
    remaining = max(0, int(total) - n)
    order = sorted(range(n), key=lambda i: (-int(cands[i].get("count") or 0), i))
    while remaining > 0:
        moved = False
        for i in order:
            if limits[i] >= max_each:
                continue
            limits[i] += 1
            remaining -= 1
            moved = True
            if remaining <= 0:
                break
        if not moved:
            break
    return limits


def _split_mixed_candidate(cand, flag, obs_by_id):
    """模型标记某候选组混入异常样例时，按图片哈希把异常成员从该组拆出。"""
    members = [i for i in (cand.get("members") or []) if i in obs_by_id]
    if not members:
        return [], []
    objs = [obs_by_id[i] for i in members]
    out_ids = {i for i in (flag.get("outlier_ids") or []) if i in obs_by_id}
    keep_seed_ids = [i for i in (flag.get("keep_ids") or []) if i in obs_by_id]
    out_seeds = [obs_by_id[i] for i in out_ids]
    keep_seeds = [obs_by_id[i] for i in keep_seed_ids]
    if not keep_seeds:
        rep_id = (cand.get("rep") or {}).get("id")
        if rep_id in obs_by_id and rep_id not in out_ids:
            keep_seeds = [obs_by_id[rep_id]]
        else:
            keep_seeds = [o for o in objs if o.get("id") not in out_ids][:1]
    if not keep_seeds or not out_seeds:
        return members, []
    keep_ids, removed = [], []
    for o in objs:
        oid = o.get("id")
        if oid in out_ids:
            removed.append(oid)
            continue
        d_out = min(_hash_dist_safe(o.get("hash"), s.get("hash")) for s in out_seeds)
        d_keep = min(_hash_dist_safe(o.get("hash"), s.get("hash")) for s in keep_seeds)
        if d_out < d_keep and d_out < 999:
            removed.append(oid)
        else:
            keep_ids.append(oid)
    if not keep_ids:
        return members, []
    return keep_ids, removed


def _finalize_kind_classes(kind, cands, parsed, obs_by_id, existing_names,
                           existing_desc, existing_meta, auto_add, used_names):
    n = len(cands)
    assign = [None] * n
    entries = []
    by_name = {}

    def _new_entry(name, desc="", meta=None, fallback=False):
        ent = {"name": name, "desc": str(desc or "")[:500],
               "meta": dict(meta or {}), "aliases": [], "members": [],
               "cand_members": [], "cand_idxs": set(), "fallback": fallback,
               "bucket_kind": kind}
        ent["meta"]["kind"] = kind
        entries.append(ent)
        by_name[name] = ent
        used_names.add(name)
        return ent

    def _existing_entry(name):
        ent = by_name.get(name)
        if ent is not None:
            return ent
        exm = dict((existing_meta or {}).get(name) or {})
        return _new_entry(name, (existing_desc or {}).get(name) or "", exm)

    def _fallback_entry(idx):
        cand = cands[idx]
        name = _fallback_class_name(cand, kind, used_names)
        ent = _new_entry(name, "", {}, fallback=True)
        ent["cand_idxs"].add(idx)
        assign[idx] = ent
        return ent

    for cl in parsed:
        name = _match_class_name(cl.get("name"), kind, auto_add, existing_names)
        if not name:
            continue
        if not auto_add:
            ent = _existing_entry(name)
            exm = dict((existing_meta or {}).get(name) or {})
            cm = dict(cl.get("meta") or {})
            cm.update({k: v for k, v in exm.items() if v})
            ent["meta"].update({k: v for k, v in cm.items() if v})
            ent["meta"]["kind"] = kind
            if not ent["desc"] and cl.get("desc"):
                ent["desc"] = cl.get("desc")
        else:
            ent = by_name.get(name)
            if ent is None:
                ent = _new_entry(name, cl.get("desc", ""), cl.get("meta") or {})
            else:
                if not ent["desc"] and cl.get("desc"):
                    ent["desc"] = cl.get("desc")
                for k, v in (cl.get("meta") or {}).items():
                    if v and not ent["meta"].get(k):
                        ent["meta"][k] = v
                ent["meta"]["kind"] = kind
        for a in cl.get("aliases") or []:
            if a and a not in ent["aliases"]:
                ent["aliases"].append(a)
        for gi in cl.get("groups") or []:
            idx = gi - 1
            if 0 <= idx < n and assign[idx] is None:
                assign[idx] = ent
                ent["cand_idxs"].add(idx)

    # 没有任何候选组的类别删掉，避免空类抢走未分组候选
    entries = [e for e in entries if e["cand_idxs"]]
    by_name = {e["name"]: e for e in entries}
    # 未分组候选：闭集模式归到最相近已有类；自动新增模式按属性签名分组回退，
    # 绝不把所有未归类候选塌缩进第一个 fallback 类，也不强行并入属性不兼容的已有类。
    if not auto_add and existing_names:
        for idx in range(n):
            if assign[idx] is not None:
                continue
            name = _closest_existing_name(cands[idx], existing_names, existing_meta)
            ent = _existing_entry(name)
            ent["cand_idxs"].add(idx)
            assign[idx] = ent
    else:
        sig_groups = {}
        for idx in range(n):
            if assign[idx] is not None:
                continue
            sig = tuple(cands[idx].get("sig") or ("unknown", "unknown", "unknown"))
            sig_groups.setdefault(sig, []).append(idx)
        for sig, idxs in sig_groups.items():
            ent = None
            cand0 = cands[idxs[0]]
            sig_mat = sig[0] if len(sig) > 0 else "unknown"
            sig_shape = sig[1] if len(sig) > 1 else "unknown"
            for e in entries:
                meta = e.get("meta") or {}
                mat_ok = (sig_mat == "unknown" or _material_cat(meta) == sig_mat)
                shape_ok = (sig_shape == "unknown"
                            or _primary_shape(meta.get("form", "")) == sig_shape)
                if mat_ok and shape_ok and _cand_class_score(cand0, e) >= 6.0:
                    ent = e
                    break
            if ent is None:
                ent = _new_entry(_fallback_class_name(cand0, kind, used_names),
                                 "", {}, fallback=True)
            for idx in idxs:
                assign[idx] = ent
                ent["cand_idxs"].add(idx)

    for ent in entries:
        idxs = sorted(ent["cand_idxs"])
        members = []
        cand_members = []
        for idx in idxs:
            ids = list(cands[idx].get("members") or [])
            cand_members.append(ids)
            for oid in ids:
                if oid not in members:
                    members.append(oid)
        ent["members"] = members
        ent["cand_members"] = cand_members
        meta = {k: str(ent["meta"].get(k, "") or "").strip() for k in ONTOLOGY_FIELDS}
        meta["kind"] = kind
        agg = summarize_meta([obs_by_id[i] for i in members if i in obs_by_id])
        for field in ("material", "form", "structure", "function"):
            if not meta.get(field):
                vals = agg.get(field) or []
                if vals:
                    meta[field] = vals[0][:40]
        ent["meta"] = meta
        if not ent["desc"]:
            ent["desc"] = _definition_of("", meta)
    return [e for e in entries if e.get("members")]
