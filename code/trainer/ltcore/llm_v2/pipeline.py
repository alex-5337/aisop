"""大模型标注流程 v2 新主线（品类先行合并）。

流程（4 个阶段）：
1. 找框与品类确认：每帧找框（框 + 本质属性 + 裁剪）→ 过滤场景大框 → kind 强制校验
   （空 / “其他/未知/未分类”等触发定向 AI 修复，仍无效记复核不写标签）→ 修复结果回写缓存、同帧同品类去重；
2. 按品类合并成规范类别：按 kind 分桶，桶内用第一轮每个框自身的属性 + 裁剪图感知哈希聚类候选组，
   再把候选摘要与代表图交给大模型合并/拆分命名；每个品类一个任务内完成「聚类 → 多图调用 → 解析」；
3. 归并回写与复核：同名/近名跨品类归并、强制 kind、生成参考图与展示分组、写回标签、整理复核队列。
轨迹仅按最终类别把框整理成界面可浏览的分组，不参与任何命名/归类判断；
跨帧实例关联（几何连续性+外观特征）仅用于同一性取证与最终类别一致性校正，不参与 kind/命名判断。

本模块不依赖 Tk、不直接写数据库；数据库缓存的读写通过传入的 cache 对象完成。
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..config import (
    MAX_WORKERS,
    ONTOLOGY_FIELDS,
    effective_kind_vocab,
    is_invalid_kind,
    is_valid_new_kind,
    normalize_track_cfg,
)
from .prompts import (
    build_detect_prompt,
    build_miss_prompt,
    KIND_MERGE_PROMPT,
    CLASS_MERGE_PROMPT,
)
from .geometry import _safe_rel, _run_pool
from .dictionary import (
    _definition_of,
    validate_ontology,
    normalize_kind,
    build_hierarchy,
)
from .kindmerge import (
    MAX_KIND_CANDIDATES,
    build_candidates,
    reduce_candidates,
    summarize_meta,
)
from ._shared import (
    MAX_MERGE_IMAGES,
    _append_unique,
    _class_name_key,
    _rep_obs_of,
    _Cancelled,
    _NeverCancel,
)
from .detect import _dedupe_same_kind_obs, _parse_repair_response
from .confirm import (
    archive_frame_crops,
    build_obs,
    detect_frames,
    repair_kinds,
    writeback_repaired_kinds,
)
from .bucketjob import kind_bucket_job
from .kindbucket import (
    _finalize_kind_classes,
    _load_obs_hashes,
    _split_mixed_candidate,
)
from .globalmerge import (
    _apply_global_merge,
    _class_essence_conflict,
    _class_merge_job,
    _global_merge_groups,
    _merge_entries,
    _merge_strong_duplicate_entries,
)
from .diffusion import diffusion_merge
from .recheck import _rebalance_visual_outliers, _refine_confusable_classes
from .entity import _correct_instance_consistency, link_instances
from .prototype import _prototype_reassign_classes
from .visemb import load_obs_embeddings
from .writeback import (
    _build_tracks_and_review,
    _drop_multi_object_boxes,
    _save_material_refs,
)

MIN_CLASS_BOXES = 8
MIN_CLASS_FRAMES = 5
GLOBAL_SAMPLES_PER_CLASS = 3


def _obs_sig_part(o):
    """观测框的确定性签名片段：属性 + 框 + 感知哈希 + 实例归属（外观向量由方向数决定，单独入签）。"""
    h = o.get("hash")
    if h is not None:
        try:
            h = int.from_bytes(np.packbits(np.asarray(h, dtype=bool)).tobytes(), "big")
        except Exception:
            h = str(h)
    return [o.get("id"), o.get("meta"),
            [round(float(v), 4) for v in (o.get("box") or [])], h, o.get("inst_id")]


def _kind_merge_sig(kind, bucket, ref_names, auto_add, cfg, rotations):
    payload = {"kind": kind, "auto_add": bool(auto_add), "ref": list(ref_names),
               "model": cfg.get("model"), "rot": int(rotations),
               "prompt": KIND_MERGE_PROMPT,
               "obs": [_obs_sig_part(o) for o in bucket]}
    return hashlib.md5(json.dumps(payload, ensure_ascii=False, sort_keys=True,
                                  default=str).encode("utf-8")).hexdigest()


def _global_merge_sig(group_entries, cfg):
    payload = {"model": cfg.get("model"), "prompt": CLASS_MERGE_PROMPT,
               "classes": [[e.get("name"), sorted(e.get("members") or [])]
                           for e in group_entries]}
    return hashlib.md5(json.dumps(payload, ensure_ascii=False, sort_keys=True,
                                  default=str).encode("utf-8")).hexdigest()


def annotate_v2_pipeline(cfg, images, ask_json, project_root=None, display_name=None,
                         existing_classes=None, existing_desc=None, existing_meta=None,
                         auto_add=True, workers=None, cancel=None, on_log=None,
                         cache=None, pid=None, progress=None, kinds=None, scope_note=None):
    kinds_in = effective_kind_vocab(kinds)
    kind_list = list(kinds_in)
    kinds_new = []
    images = [Path(p) for p in images]
    existing_names = list(dict.fromkeys(
        [str(x).strip() for x in (existing_classes or []) if str(x).strip()]))
    existing_desc = dict(existing_desc or {})
    existing_meta = dict(existing_meta or {})
    if not images:
        return {"names": list(existing_names), "desc": {}, "meta": {}, "aliases": {},
                "v2": True, "track_group_v": 2, "frames": {}, "tracks": [], "dictionary": [],
                "review": [], "stats": {}, "keyframes": [], "kinds": kinds_in, "kinds_new": [],
                "hierarchy": build_hierarchy(existing_names, existing_meta, kinds_in)}
    if progress is not None:
        progress.clear()
        progress.update({"stage": "confirm", "label": "找框与品类确认 · 找框",
                         "done": 0, "total": len(images)})
    display_name = display_name or (lambda p: Path(p).name)
    w = max(1, min(MAX_WORKERS, int(workers or cfg.get("workers") or 32)))
    cancel = cancel or _NeverCancel()
    rel = {p: _safe_rel(display_name, p) for p in images}
    detect_prompt = build_detect_prompt(existing_classes, auto_add, existing_desc, kind_list,
                                        scope_note=scope_note)
    miss_prompt = build_miss_prompt(scope_note)
    img_cache = {}

    # ---------------- 阶段一：找框与品类确认 ----------------
    dets, failed, sigs, detect_calls = detect_frames(
        cfg, images, rel, detect_prompt, ask_json, cache, pid, w, cancel, on_log, progress,
        miss_prompt=miss_prompt)
    if cancel.is_set():
        raise _Cancelled()
    archive_frame_crops(images, dets, rel, project_root, img_cache, w, cancel,
                        on_log, progress)
    obs = build_obs(images, dets, rel)
    repaired_ok, repaired_fail = repair_kinds(
        cfg, obs, kind_list, kinds_new, ask_json, img_cache, project_root,
        w, cancel, on_log, progress)
    writeback_repaired_kinds(obs, dets, rel, sigs, cache, pid)

    # 同帧同品类重复框去重（不跨品类，避免把显示器上的线缆当重复）
    obs, dropped_dups = _dedupe_same_kind_obs(obs)
    obs_by_id = {o["id"]: o for o in obs}
    valid_obs = [o for o in obs if o.get("kind")]
    invalid_obs = [o for o in obs if not o.get("kind")]

    _load_obs_hashes(valid_obs, project_root, img_cache, w, cancel, on_log, progress)
    if cancel.is_set():
        raise _Cancelled()
    emb_rotations = normalize_track_cfg(cfg.get("track_cfg"))["emb_rotations"]
    load_obs_embeddings(valid_obs, project_root, img_cache, on_log=on_log,
                        progress=progress, cancel=cancel,
                        rotations=emb_rotations, workers=w)
    if cancel.is_set():
        raise _Cancelled()
    # 跨帧实例关联只用于多视图聚合与最终一致性校正，不作为 kind/命名特征
    obs_instances = []
    if valid_obs:
        try:
            obs_instances = link_instances(
                valid_obs, embed_fn=lambda o: o.get("emb"),
                project_root=project_root, img_cache=img_cache, on_log=on_log)
        except Exception as ex:
            if on_log:
                on_log("跨帧实例关联跳过：%s" % str(ex)[:120])
    for ii, members in enumerate(obs_instances):
        for oid in members:
            o = obs_by_id.get(oid)
            if o is not None:
                o["inst_id"] = ii

    # ---------------- 阶段二：按品类分桶 → 桶内候选聚类 → 多图合并 → 解析 ----------------
    buckets = defaultdict(list)
    for o in valid_obs:
        buckets[o["kind"]].append(o)
    if progress is not None:
        progress.update({"stage": "merge", "label": "按品类合并 · 合并命名",
                         "done": 0, "total": max(1, len(buckets))})
    if on_log:
        on_log("按品类分桶：%d 个品类，开始桶内候选聚类与多图合并…" % len(buckets))

    kind_results = {}
    kind_cache_hits = []
    if buckets:
        def _kind_job(kind):
            bucket = buckets[kind]
            if auto_add:
                ref_names = [n for n in existing_names
                             if normalize_kind((existing_meta.get(n) or {}).get("kind", ""),
                                               n, kind_list) == kind]
            else:
                ref_names = list(existing_names)
            sig = _kind_merge_sig(kind, bucket, ref_names, auto_add, cfg, emb_rotations)
            if cache is not None and pid:
                try:
                    hit = cache.inv_cache_get(pid, "v2kind:" + kind, sig)
                except Exception:
                    hit = None
                if (hit is not None and isinstance(hit[2], dict)
                        and isinstance(hit[2].get("parsed"), list)):
                    try:
                        cands = build_candidates(bucket)
                        cands = reduce_candidates(cands, obs_by_id, max_n=MAX_KIND_CANDIDATES)
                        mixed = {int(k): v for k, v in (hit[2].get("mixed") or {}).items()}
                        kind_cache_hits.append(kind)
                        return {"cands": cands, "parsed": hit[2]["parsed"], "mixed": mixed,
                                "error": "", "retry_mode": "cache", "cand_error": ""}
                    except Exception:
                        pass
            r = kind_bucket_job(
                kind, bucket, cfg=cfg, ask_json=ask_json, obs_by_id=obs_by_id,
                img_cache=img_cache, project_root=project_root,
                existing_names=existing_names, existing_desc=existing_desc,
                existing_meta=existing_meta, auto_add=auto_add, kind_list=kind_list)
            if (cache is not None and pid and isinstance(r, dict)
                    and not r.get("error") and r.get("parsed")):
                try:
                    cache.inv_cache_put(pid, "v2kind:" + kind, sig, [], {},
                                        {"parsed": r["parsed"],
                                         "mixed": {str(k): v for k, v in (r.get("mixed") or {}).items()}})
                except Exception:
                    pass
            return r
        kind_results = _run_pool(list(buckets.keys()), _kind_job, w, cancel,
                                 progress, on_log, 5, "按品类合并")
        if cancel.is_set():
            raise _Cancelled()
        if on_log and kind_cache_hits:
            on_log("按品类合并复用缓存：%d/%d 个品类（输入未变，不再重问大模型）"
                   % (len(kind_cache_hits), len(buckets)))

    used_names = set()
    all_entries = []
    total_cands = 0
    mixed_reviewed = 0
    for kind in buckets:
        r = kind_results.get(kind)
        if isinstance(r, Exception):
            if on_log:
                on_log("品类「%s」合并任务异常，按整桶回退：%s" % (kind, str(r)[:160]))
            bucket = buckets[kind]
            cands = [{"members": [o["id"] for o in bucket], "rep": bucket[0],
                      "sig": ("unknown", "unknown", "unknown"), "count": len(bucket),
                      "hash": bucket[0].get("hash"),
                      "meta_summary": summarize_meta(bucket), "aspect": 1.0}]
            parsed = []
        else:
            r = r or {}
            cands = r.get("cands") or []
            parsed = r.get("parsed") or []
            if r.get("retry_mode") and on_log:
                mode = {"rep_only": "代表图重试", "chunks": "候选分批重试",
                        "chunks_failed": "分批重试仍失败"}.get(r.get("retry_mode"), r.get("retry_mode"))
                on_log("品类「%s」合并调用审核失败，已按%s处理" % (kind, mode))
            if r.get("cand_error") and on_log:
                on_log("品类「%s」候选聚类失败，按整桶回退：%s" % (kind, r["cand_error"]))
            if not parsed and r.get("error"):
                if on_log:
                    on_log("品类「%s」合并调用失败，未归类候选转复核：%s" % (kind, r["error"]))
            elif not parsed and on_log:
                on_log("品类「%s」返回空结果，未归类候选转复核" % kind)
            mixed = r.get("mixed") or {}
            if mixed:
                for gi, flag in mixed.items():
                    if not isinstance(gi, int) or not (0 <= gi < len(cands)):
                        continue
                    keep_ids, out_ids = _split_mixed_candidate(cands[gi], flag, obs_by_id)
                    if not out_ids:
                        continue
                    cands[gi]["members"] = keep_ids
                    cands[gi]["count"] = len(keep_ids)
                    rep_id = (cands[gi].get("rep") or {}).get("id")
                    if rep_id not in keep_ids:
                        cands[gi]["rep"] = _rep_obs_of({"members": keep_ids}, obs_by_id)
                    for oid in out_ids:
                        o = obs_by_id.get(oid)
                        if o is not None:
                            o["review"].append(
                                "样例图显示与候选组主体不一致，已从品类「%s」剔出待确认" % kind)
                    mixed_reviewed += len(out_ids)
                    if on_log:
                        on_log("品类「%s」候选组 %d 样例混入其他物体，剔除 %d 框转复核"
                               % (kind, gi + 1, len(out_ids)))
        total_cands += len(cands)
        entries = _finalize_kind_classes(
            kind, cands, parsed, obs_by_id, existing_names, existing_desc,
            existing_meta, auto_add, used_names)
        all_entries.extend(entries)

    # ---------------- 阶段三：归并回写与复核 ----------------
    if progress is not None:
        progress.update({"stage": "writeback", "label": "归并回写与复核",
                         "done": 0, "total": 3})

    # 同名/近名（去掉“型”等变体）跨品类归并
    merged = []
    by_key = {}
    for ent in all_entries:
        key = _class_name_key(ent["name"])
        if key in by_key:
            _merge_entries(by_key[key], ent)
        else:
            by_key[key] = ent
            merged.append(ent)

    # 跨品类/跨视角全局归并：修复同物因 kind 或视角不同被拆成多类
    global_merge_groups = 0
    if auto_add and len(merged) > 1:
        groups = _global_merge_groups(merged, obs_by_id)
        global_merge_groups = len(groups)
        if groups:
            before_global = len(merged)
            if progress is not None:
                progress.update({"stage": "writeback",
                                 "label": "归并回写与复核 · 跨品类归并",
                                 "done": 0, "total": max(1, len(groups))})

            def _global_job(gi):
                g = groups[gi]
                samples_per = max(1, min(GLOBAL_SAMPLES_PER_CLASS,
                                         MAX_MERGE_IMAGES // max(1, len(g))))
                return _class_merge_job(cfg, g, merged, obs_by_id, samples_per,
                                        img_cache, project_root, ask_json)

            gres = _run_pool(list(range(len(groups))), _global_job, w, cancel,
                             progress, on_log, 5, "跨品类归并")
            if cancel.is_set():
                raise _Cancelled()
            merged = _apply_global_merge(
                merged, gres, groups, obs_by_id, kind_list, kinds_new, on_log)
            # 归并后可能产生同名类，再按规范名归并一次
            merged2 = []
            by_key = {}
            for ent in merged:
                key = _class_name_key(ent["name"])
                if key in by_key:
                    _merge_entries(by_key[key], ent)
                else:
                    by_key[key] = ent
                    merged2.append(ent)
            merged = merged2
            if on_log:
                on_log("跨品类归并：%d 组候选，%d 类 → %d 类" % (
                    len(groups), before_global, len(merged)))
            if progress is not None:
                progress.update({"stage": "writeback", "label": "归并回写与复核",
                                 "done": 0, "total": 3})

    if auto_add and len(merged) > 1:
        merged = _merge_strong_duplicate_entries(merged, obs_by_id, on_log)

    diffusion_merged, diffusion_tracks = 0, 0
    if auto_add and merged:
        try:
            merged, diffusion_merged, diffusion_tracks = diffusion_merge(
                merged, obs_by_id, on_log=on_log)
        except Exception as ex:
            if on_log:
                on_log("扩散聚类跳过：%s" % str(ex)[:120])

    tiny_entries = []
    tiny_unresolved = 0
    if not auto_add:
        by_name = {e["name"]: e for e in merged}
        final_entries = []
        for n in existing_names:
            e = by_name.get(n)
            if e is None:
                e = {"name": n, "desc": str(existing_desc.get(n, "") or ""),
                     "meta": dict(existing_meta.get(n) or {}), "aliases": [],
                     "members": [], "cand_members": [], "fallback": False,
                     "bucket_kind": ""}
            final_entries.append(e)
    else:
        final_entries = sorted(
            merged, key=lambda e: (min(e["members"]) if e.get("members") else 10 ** 9,
                                   e["name"]))
        # 长尾碎片治理：样本过少的类不自动建类，转入复核
        tiny_classes = []
        tiny_boxes = 0
        kept = []
        for e in final_entries:
            ms = [obs_by_id[i] for i in (e.get("members") or []) if i in obs_by_id]
            n_boxes = len(ms)
            if n_boxes == 0:
                continue
            n_frames = len({o.get("frame") for o in ms})
            if n_boxes < MIN_CLASS_BOXES or n_frames < MIN_CLASS_FRAMES:
                tiny_classes.append((e["name"], n_boxes, n_frames))
                tiny_boxes += n_boxes
                reason = ("小样本类「%s」（%d框/%d帧）未自动建类，需人工确认"
                          % (e["name"], n_boxes, n_frames))
                tiny_entries.append({
                    "name": e["name"], "members": list(e.get("members") or []),
                    "reason": reason,
                })
                for o in ms:
                    o["review_handled"] = True
            else:
                kept.append(e)
        final_entries = kept
        tiny_unresolved = tiny_boxes
        if tiny_classes and on_log:
            on_log("小样本类转复核：%d 类/%d 框（低于 %d 框或 %d 帧）"
                   % (len(tiny_classes), tiny_boxes, MIN_CLASS_BOXES, MIN_CLASS_FRAMES))

    # 多物体大框过滤（框内包含 ≥2 个不同类的独立框）
    dropped_multi = set()
    if final_entries:
        dropped_multi = _drop_multi_object_boxes(final_entries, obs_by_id)
        if dropped_multi:
            for e in final_entries:
                e["members"] = [i for i in (e.get("members") or [])
                                if i not in dropped_multi]
                newc = []
                for grp in (e.get("cand_members") or []):
                    ng = [i for i in grp if i not in dropped_multi]
                    if ng:
                        newc.append(ng)
                e["cand_members"] = newc
            final_entries = [e for e in final_entries if e.get("members")]
            for oid in dropped_multi:
                o = obs_by_id.get(oid)
                if o is not None:
                    o["suppressed"] = True
                    o["review"].append("多物体大框，已忽略")
            if on_log:
                on_log("多物体大框过滤：丢弃 %d 个框" % len(dropped_multi))

    proto_reassigned, proto_reviewed = 0, 0
    if final_entries:
        try:
            final_entries, proto_reassigned, proto_reviewed = _prototype_reassign_classes(
                final_entries, obs_by_id, drop_empty=auto_add, on_log=on_log)
        except Exception as ex:
            if on_log:
                on_log("视觉原型重分配跳过：%s" % str(ex)[:120])

    recheck_moved, recheck_reviewed = 0, 0
    recheck_rebalanced = 0
    if auto_add and final_entries:
        try:
            final_entries, recheck_moved, recheck_reviewed = _refine_confusable_classes(
                cfg, final_entries, obs_by_id, project_root, img_cache, ask_json,
                on_log=on_log, w=w, cancel=cancel, progress=progress)
        except Exception as ex:
            if on_log:
                on_log("样例图逐框复核跳过：%s" % str(ex)[:120])
        if progress is not None:
            progress.update({"label": "归并回写与复核", "done": 0, "total": 3})
        try:
            final_entries, recheck_rebalanced = _rebalance_visual_outliers(
                final_entries, obs_by_id, on_log=on_log)
        except Exception as ex:
            if on_log:
                on_log("视觉一致性校正跳过：%s" % str(ex)[:120])

    entity_reassigned, entity_reviewed = 0, 0
    if final_entries:
        try:
            final_entries, entity_reassigned, entity_reviewed = _correct_instance_consistency(
                final_entries, obs_by_id, drop_empty=auto_add, on_log=on_log,
                project_root=project_root, img_cache=img_cache,
                embed_fn=lambda o: o.get("emb"), instances=obs_instances)
        except Exception as ex:
            if on_log:
                on_log("跨帧实例一致性校正跳过：%s" % str(ex)[:120])

    final_names = [e["name"] for e in final_entries]
    final_name_set = set(final_names)

    # 品类词表补齐：本轮实际用到的合法品类 + 已有类别的合法品类
    used_kinds = []
    for e in final_entries:
        bk = str(e.get("bucket_kind") or "").strip()
        if bk and bk not in used_kinds:
            used_kinds.append(bk)
        mk = str((e.get("meta") or {}).get("kind") or "").strip()
        if mk and not is_invalid_kind(mk) and mk not in used_kinds:
            used_kinds.append(mk)
    kinds_final = effective_kind_vocab(kind_list + used_kinds)
    kinds_final = [k for k in kinds_final if not is_invalid_kind(k)]

    desc_out, meta_out, aliases_out, dict_defs = {}, {}, {}, []
    class_aliases = {}
    for e in final_entries:
        name = e["name"]
        members = [obs_by_id[i] for i in (e.get("members") or []) if i in obs_by_id]
        meta = {k: str((e.get("meta") or {}).get(k, "") or "").strip()
                for k in ONTOLOGY_FIELDS}
        raw_kind = meta.get("kind") or e.get("bucket_kind") or ""
        k = normalize_kind(raw_kind, name, kinds_final)
        if not k and is_valid_new_kind(raw_kind):
            k = str(raw_kind).strip()
            if k not in kinds_final:
                kinds_final.append(k)
        if not k:
            bk = str(e.get("bucket_kind") or "").strip()
            if bk and not is_invalid_kind(bk):
                k = bk
        if k:
            meta["kind"] = k
        elif meta.get("kind") and is_invalid_kind(meta.get("kind")):
            meta.pop("kind", None)
        if members:
            agg = summarize_meta(members)
            for field in ("material", "form", "structure", "function"):
                if not meta.get(field):
                    vals = agg.get(field) or []
                    if vals:
                        meta[field] = vals[0][:40]
        desc = str(e.get("desc") or "").strip()
        if not desc:
            desc = _definition_of("", meta)
        aliases = []
        _append_unique(aliases, e.get("aliases") or [])
        kind_words = set(kinds_final)
        for a in list(aliases):
            if (a == name or a in final_name_set or a in kind_words
                    or len(a) < 2):
                aliases.remove(a)
        class_aliases[name] = aliases
        desc_out[name] = desc
        meta_out[name] = meta
        dict_defs.append({
            "name": name,
            "definition": _definition_of(desc, meta),
            "aliases": list(aliases),
            "confusing": "",
        })
        for a in aliases:
            if a not in final_name_set:
                aliases_out.setdefault(a, name)
    if progress is not None:
        progress["done"] = 1

    # 写回每个框的最终类别
    for e in final_entries:
        for oid in e.get("members") or []:
            o = obs_by_id.get(oid)
            if o is not None:
                o["class"] = e["name"]
    for o in obs:
        if (o.get("kind") and not o.get("class") and not o.get("suppressed")
                and not o.get("review")):
            # 理论上不会发生；兜底避免静默丢框
            o["review"].append("按品类合并后未归类")
            o["class"] = None

    onto_issues = validate_ontology(final_names, desc_out, meta_out,
                                    baseline=existing_names, kinds=kinds_final)
    if on_log and onto_issues:
        on_log("本体校验：%d 个新增类有问题，记复核（不自动改名）" % len(onto_issues))

    # 物料参考图
    refs = _save_material_refs(final_entries, obs_by_id, project_root, img_cache,
                               on_log=on_log)
    if progress is not None:
        progress["done"] = 2

    failed_frames = [rel[p] for p in images if p in failed]
    tracks_out, review, unresolved = _build_tracks_and_review(
        final_entries, tiny_entries, tiny_unresolved, obs, obs_by_id,
        failed_frames, onto_issues)

    frames = {rel[p]: [] for p in images}
    assigned_boxes = 0
    for o in obs:
        cls = o.get("class")
        if not cls or cls not in final_name_set:
            continue
        frames[o["frame"]].append([cls] + [float(v) for v in o["box"]])
        assigned_boxes += 1

    # 只把最终保留类别实际使用的合法品类写入项目词表（被合并/转复核的候选 kind 不再落库）
    persist_kinds = [k for k in dict.fromkeys(used_kinds) if k and not is_invalid_kind(k)]
    final_kind_set = set(persist_kinds)
    final_kinds_new = [k for k in kinds_new if k in final_kind_set]
    if cache is not None and pid:
        for k in persist_kinds:
            try:
                cache.kind_vocab_add(pid, k)
            except Exception:
                pass

    stats = {
        "frames": len(images),
        "detect_calls": detect_calls,
        "tracks": len(tracks_out),
        "classes": len(final_names),
        "unresolved": unresolved,
        "review": len(review),
        "dropped_unusable": 0,
        "failed_frames": len(failed_frames),
        "gap_checks": 0,
        "gap_filled": 0,
        "repaired_kinds": repaired_ok,
        "repaired_failed": repaired_fail,
        "dropped_duplicate_boxes": dropped_dups,
        "kind_groups": len(buckets),
        "candidates": total_cands,
        "boxes": len(obs),
        "assigned_boxes": assigned_boxes,
        "kinds_new": len(final_kinds_new),
        "global_merge_groups": global_merge_groups,
        "tiny_reviewed": len(tiny_classes) if auto_add else 0,
        "tiny_boxes": tiny_boxes if auto_add else 0,
        "mixed_reviewed": mixed_reviewed,
        "proto_reassigned": proto_reassigned,
        "proto_reviewed": proto_reviewed,
        "diffusion_merged": diffusion_merged,
        "diffusion_tracks": diffusion_tracks,
        "recheck_reassigned": recheck_moved,
        "recheck_reviewed": recheck_reviewed,
        "recheck_rebalanced": recheck_rebalanced,
        "entity_reassigned": entity_reassigned,
        "entity_reviewed": entity_reviewed,
        "multi_object_dropped": len(dropped_multi),
    }
    if progress is not None:
        progress.update({"stage": "done", "label": "完成", "done": 1, "total": 1})
    if on_log:
        on_log("品类合并完成：%d 箱 → %d 类（品类 %d，候选组 %d，修复品类 %d，未定 %d，复核 %d）" % (
            assigned_boxes, len(final_names), len(buckets), total_cands,
            repaired_ok, unresolved, len(review)))
    return {
        "names": final_names,
        "desc": desc_out,
        "meta": meta_out,
        "aliases": aliases_out,
        "dictionary": dict_defs,
        "refs": refs,
        "frames": frames,
        "tracks": tracks_out,
        "review": review,
        "stats": stats,
        "v2": True,
        "track_group_v": 2,
        "keyframes": [],
        "kinds": kinds_final,
        "kinds_new": list(final_kinds_new),
        "hierarchy": build_hierarchy(final_names, meta_out, kinds_final),
    }