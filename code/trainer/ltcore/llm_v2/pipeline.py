"""大模型标注流程 v2 新主线（轨迹优先命名）。

流程（3 个阶段）：
1. 找框与品类确认：每帧找框（框 + 本质属性 + 裁剪）→ 过滤场景大框 → kind 强制校验
   （空 / “其他/未知/未分类”等触发定向 AI 修复，仍无效记复核不写标签）→ 修复结果回写缓存、同帧同品类去重；
2. 轨迹多视图命名：跨帧实例关联（几何连续性+旋转鲁棒外观特征）画出全部轨迹（含单帧），
   每条轨迹先按外观纯度拆分串号视图，再采样跨帧差异最大的多张裁剪图一次喂给大模型，
   量身定制类名/本质属性/品类；命名只依据该轨迹自身的视图与属性；
3. 归并回写与复核：轨迹间同名/近名归并、跨类全局归并、强制 kind、生成参考图与展示分组、
   写回标签、整理复核队列。

本模块不依赖 Tk、不直接写数据库；数据库缓存的读写通过传入的 cache 对象完成。
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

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
)
from .geometry import _safe_rel, _run_pool
from .dictionary import (
    _definition_of,
    validate_ontology,
    normalize_kind,
    build_hierarchy,
    handedness_of,
    label_content_of,
)
from .kindmerge import summarize_meta
from ._shared import (
    MAX_MERGE_IMAGES,
    _append_unique,
    _class_name_key,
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
from .kindbucket import _load_obs_hashes, _reuse_existing_names
from .trackname import (
    build_track_units,
    name_track_job,
    review_track,
    track_entry,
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

    # ---------------- 阶段二：轨迹多视图命名 ----------------
    buckets = defaultdict(list)
    for o in valid_obs:
        buckets[o["kind"]].append(o)
    units, track_splits = build_track_units(valid_obs, obs_instances, obs_by_id, on_log)
    if progress is not None:
        progress.update({"stage": "merge", "label": "轨迹命名 · 多视图定名",
                         "done": 0, "total": max(1, len(units))})
    if on_log:
        on_log("轨迹优先命名：%d 条轨迹（跨帧实例 %d，纯度拆分 %d），开始多视图定名…"
               % (len(units), len(obs_instances), track_splits))

    track_results = {}
    if units:
        def _track_job(ti):
            return name_track_job(
                units[ti], cfg=cfg, ask_json=ask_json, obs_by_id=obs_by_id,
                img_cache=img_cache, project_root=project_root,
                existing_names=existing_names, existing_desc=existing_desc,
                existing_meta=existing_meta, auto_add=auto_add, kind_list=kind_list,
                cache=cache, pid=pid, rotations=emb_rotations)
        track_results = _run_pool(list(range(len(units))), _track_job, w, cancel,
                                  progress, on_log, 5, "轨迹命名")
        if cancel.is_set():
            raise _Cancelled()
        cache_hits = sum(1 for r in track_results.values()
                         if isinstance(r, dict) and r.get("retry_mode") == "cache")
        if on_log and cache_hits:
            on_log("轨迹命名复用缓存：%d/%d 条轨迹（输入未变，不再重问大模型）"
                   % (cache_hits, len(units)))

    all_entries = []
    for ti, ids in enumerate(units):
        r = track_results.get(ti)
        if isinstance(r, Exception):
            if on_log:
                on_log("轨迹命名任务异常，整条轨迹转复核：%s" % str(r)[:160])
            review_track(ids, obs_by_id, "轨迹命名任务异常，未获模型归类，待人工确认")
            continue
        r = r or {}
        if r.get("retry_mode") == "rep_only" and on_log:
            on_log("轨迹命名多图调用审核失败，已按代表图重试")
        parsed = r.get("parsed")
        if parsed is None:
            if on_log:
                on_log("轨迹命名调用失败，未归类转复核：%s" % (r.get("error") or "返回空结果"))
            review_track(ids, obs_by_id, "轨迹命名调用失败，未获模型归类，待人工确认")
            continue
        ent, reason = track_entry(parsed, ids, obs_by_id, r.get("dom_kind") or "",
                                  auto_add, existing_names, existing_desc,
                                  existing_meta, kind_list)
        if ent is None:
            review_track(ids, obs_by_id, reason)
        else:
            all_entries.append(ent)
    if auto_add and existing_names and all_entries:
        _reuse_existing_names(all_entries, existing_names, existing_desc, existing_meta)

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
            # 标签内容/手性件是客户要求的细粒度物料，稀有也自动建类，不走小样本复核
            fine_grained = bool(label_content_of(e["name"], e.get("meta"))) or bool(
                handedness_of(e["name"], e.get("meta")))
            if not fine_grained and (n_boxes < MIN_CLASS_BOXES or n_frames < MIN_CLASS_FRAMES):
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
            o["review"].append("轨迹命名后未归类")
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
        "candidates": len(units),
        "track_splits": track_splits,
        "boxes": len(obs),
        "assigned_boxes": assigned_boxes,
        "kinds_new": len(final_kinds_new),
        "global_merge_groups": global_merge_groups,
        "tiny_reviewed": len(tiny_classes) if auto_add else 0,
        "tiny_boxes": tiny_boxes if auto_add else 0,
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
        on_log("轨迹命名完成：%d 箱 → %d 类（轨迹 %d，品类 %d，修复品类 %d，未定 %d，复核 %d）" % (
            assigned_boxes, len(final_names), len(units), len(buckets),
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