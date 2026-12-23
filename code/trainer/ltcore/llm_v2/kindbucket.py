"""品类内合并：图片特征提取、样例图配额、混入样例拆分与桶内候选定类。"""
from __future__ import annotations

from ..config import ONTOLOGY_FIELDS
from ..llm import _ahash, _crop_sharpness
from .geometry import _run_pool
from .imaging import _obs_crop_im
from .dictionary import _definition_of
from .kindmerge import _hash_dist_safe, summarize_meta
from .classnorm import (essence_conflict, match_bucket_entry, match_existing_name,
                        suggest_existing_names)
from ._shared import MAX_MERGE_IMAGES, _append_unique, _match_class_name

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


def _review_unmatched_candidates(cands, idxs, obs_by_id, auto_add, existing_names,
                                 existing_meta, existing_desc):
    """未归类候选组：不建兜底类、不强行并类，逐框写入复核原因（通用机制）。"""
    for idx in idxs:
        cand = cands[idx]
        if auto_add:
            reason = "候选组未获模型归类，未自动建类，待人工确认"
        else:
            sugs = suggest_existing_names(cand, existing_names, existing_meta, existing_desc)
            reason = ("闭集未匹配已有类别（最相近：%s），未自动归类，待人工确认"
                      % "、".join(sugs)) if sugs else \
                "闭集未匹配已有类别，未自动归类，待人工确认"
        for oid in cand.get("members") or []:
            o = obs_by_id.get(oid)
            if o is not None:
                o.setdefault("review", []).append(reason)


def _reuse_existing_names(entries, existing_names, existing_desc, existing_meta):
    """自动新增模式：新类与既有词典证据充分一致时复用既有规范名，同名条目合并。"""
    ex = set(str(x) for x in (existing_names or []))
    by_name = {}
    out = []
    for ent in entries:
        name = ent["name"]
        if name not in ex:
            matched = match_existing_name(name, ent.get("meta") or {}, ent.get("desc") or "",
                                          existing_names, existing_meta, existing_desc)
            if matched:
                _append_unique(ent.setdefault("aliases", []), [name])
                ent["name"] = matched
                for k, v in ((existing_meta or {}).get(matched) or {}).items():
                    if v and not (ent.get("meta") or {}).get(k):
                        ent.setdefault("meta", {})[k] = v
                if not ent.get("desc"):
                    ent["desc"] = (existing_desc or {}).get(matched, "") or ""
                name = matched
        target = by_name.get(name)
        if target is not None:
            target["members"] = sorted(set(target.get("members") or [])
                                       | set(ent.get("members") or []))
            target["cand_idxs"] = set(target.get("cand_idxs") or set()) | set(
                ent.get("cand_idxs") or set())
            target["cand_members"] = list(target.get("cand_members") or []) + list(
                ent.get("cand_members") or [])
            _append_unique(target.setdefault("aliases", []), ent.get("aliases") or [])
            if not target.get("desc") and ent.get("desc"):
                target["desc"] = ent["desc"]
            for k, v in (ent.get("meta") or {}).items():
                if v and not (target.get("meta") or {}).get(k):
                    target.setdefault("meta", {})[k] = v
            continue
        by_name[name] = ent
        out.append(ent)
    entries[:] = out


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

    def _closed_candidate_ok(idx, name, ent):
        """闭集：候选组与目标既有类本质属性（材质/形态大类）冲突时不硬归。"""
        em = dict((existing_meta or {}).get(name) or {})
        if not em:
            em = dict(ent.get("meta") or {})
        return not essence_conflict(cands[idx].get("sig"), em)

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
                if not auto_add and not _closed_candidate_ok(idx, name, ent):
                    continue
                assign[idx] = ent
                ent["cand_idxs"].add(idx)

    # 没有任何候选组的类别删掉，避免空类抢走未分组候选
    entries = [e for e in entries if e["cand_idxs"]]
    by_name = {e["name"]: e for e in entries}
    # 未归类候选：闭集不强行并入最相近类；自动新增只允许并入同桶本质一致的已建类别，
    # 不新建属性兜底类；剩余候选逐框写入复核原因（含最相近类建议），由人工确认。
    unmatched = [idx for idx in range(n) if assign[idx] is None]
    if auto_add and unmatched:
        still = []
        for idx in unmatched:
            target = match_bucket_entry(cands[idx], entries)
            if target is not None:
                assign[idx] = target
                target["cand_idxs"].add(idx)
            else:
                still.append(idx)
        unmatched = still
    if unmatched:
        _review_unmatched_candidates(cands, unmatched, obs_by_id, auto_add,
                                     existing_names, existing_meta, existing_desc)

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
    if auto_add and existing_names:
        _reuse_existing_names(entries, existing_names, existing_desc, existing_meta)
    return [e for e in entries if e.get("members")]
