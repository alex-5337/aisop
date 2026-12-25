"""大模型标注流程 v2 新主线（轨迹优先命名）。

流程（3 个阶段）：
1. 找框与品类确认：视频帧按「AI 看图间隔」抽关键帧锚点送模型找框（框 + 本质属性 + 裁剪），
   其余帧本地 ViT 跟踪补框 → 过滤场景大框 → kind 强制校验
   （空 / “其他/未知/未分类”等触发定向 AI 修复，仍无效记复核不写标签）→ 修复结果回写缓存、同帧同品类去重；
2. 轨迹多视图命名：跨帧实例关联（几何连续性+旋转鲁棒外观特征）画出全部轨迹（含单帧），
   每条轨迹先按外观纯度拆分串号视图，再采样跨帧差异最大的多张裁剪图一次喂给大模型，
   量身定制类名/本质属性/品类；命名只依据该轨迹自身的视图与属性；
3. 归并回写与复核：轨迹间同名/近名归并、跨类全局归并（含强重复吸收）、扩散聚类、
   一致性校正（框级外观 → 易混类 LLM 复判 → 跨帧实例）、强制 kind、
   生成参考图与展示分组、写回标签、整理复核队列。

本模块不依赖 Tk、不直接写数据库；数据库缓存的读写通过传入的 cache 对象完成。
"""
from __future__ import annotations

from collections import Counter, defaultdict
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
    build_react_prompt,
    build_react_batch_prompt,
)
from .geometry import _safe_rel, _run_pool
from .dictionary import (
    _definition_of,
    validate_ontology,
    normalize_kind,
    build_hierarchy,
)
from .classnorm import strip_color_words
from .kindmerge import summarize_meta
from ._shared import (
    _append_unique,
    _Cancelled,
    _NeverCancel,
)
from .detect import _dedupe_same_kind_obs, _parse_repair_response
from .anchors import propagate_anchor_dets, select_anchor_frames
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
from .globalmerge import _merge_same_name, global_merge
from .diffusion import diffusion_merge
from .tinyresolve import resolve_tiny_classes
from .react import react_frames, react_frames_batch, REACT_MAX_TURNS
from .videoinv import video_inventory
from .consistency import run_consistency
from .entity import link_instances
from .visemb import load_obs_embeddings
from .writeback import (
    _build_tracks_and_review,
    _drop_multi_object_boxes,
    _save_material_refs,
)

MIN_CLASS_BOXES = 8
MIN_CLASS_FRAMES = 5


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
    # track=单发找框+轨迹命名（默认，写死流程）；react=ReAct 逐帧自主标注（可选）
    mode = str(cfg.get("annotate_mode") or "track")
    video_inv_mats = []
    anchor_info = {"total": len(images), "anchors": len(images), "sampled": False}
    prop_stats = {"propagated_frames": 0, "propagated_boxes": 0, "missed": 0}
    work_frames = images
    if mode == "react":
        # 阶段零（可选，默认关）：整段视频采样帧直发模型盘点全片物料，作为 ReAct 类别锚定词典
        if bool(cfg.get("video_inventory", False)):
            inv, _inv_cached = video_inventory(
                cfg, images, scope_note, kind_list, ask_json, cache, pid,
                on_log, progress)
            video_inv_mats = list(inv.get("materials") or [])
            for it in video_inv_mats:
                nm = it["name"]
                if nm in existing_names:
                    continue
                existing_names.append(nm)
                existing_desc.setdefault(nm, it.get("desc") or "")
                existing_meta[nm] = {"kind": it.get("kind") or ""}
        if bool(cfg.get("react_batch", False)):
            # 批量帧 ReAct（实验，默认关）：每批连续多帧一次多图调用，跨帧上下文保持命名一致
            dets, failed, detect_calls = react_frames_batch(
                cfg, images, rel,
                lambda n: build_react_batch_prompt(scope_note, n, kinds=kind_list,
                                                   existing_classes=existing_names),
                cache, pid, w, cancel, on_log, progress)
        else:
            react_prompt = build_react_prompt(scope_note, REACT_MAX_TURNS, kinds=kind_list,
                                              existing_classes=existing_names)
            dets, failed, detect_calls = react_frames(
                cfg, images, rel, react_prompt, cache, pid, w, cancel, on_log, progress)
        sigs = {}
    else:
        # 关键帧锚点找框：只把抽出的锚点帧送大模型找框/命名，其余视频帧等命名完成后
        # 用本地 ViT 跟踪把锚点框和类别名补过去（零 token，前后帧同名）
        anchors, anchor_info = select_anchor_frames(
            cfg, images, project_root, cache=cache, on_log=on_log)
        work_frames = anchors
        dets, failed, sigs, detect_calls = detect_frames(
            cfg, anchors, rel, detect_prompt, ask_json, cache, pid, w, cancel, on_log,
            progress, miss_prompt=miss_prompt)
    if cancel.is_set():
        raise _Cancelled()
    archive_frame_crops(work_frames, dets, rel, project_root, img_cache, w, cancel,
                        on_log, progress)
    obs = build_obs(work_frames, dets, rel)
    if mode == "react":
        # ReAct 逐帧命名先去偶发颜色词再跨帧组类（同类不同颜色收敛为一类）
        for o in obs:
            raw_name = str(dets[o["frame_path"]][o["det_box_index"]].get("name") or "")
            o["react_name"] = strip_color_words(raw_name)
    repaired_ok, repaired_fail = repair_kinds(
        cfg, obs, kind_list, kinds_new, ask_json, img_cache, project_root,
        w, cancel, on_log, progress)
    if mode != "react":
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
    all_entries = []
    if mode == "react":
        # ReAct 已逐帧命名：按名跨帧组类，直接进阶段三归并/一致性
        units, track_splits = [], 0
        if on_log:
            on_log("ReAct 命名：%d 框按帧内命名跨帧组类，进入归并…" % len(valid_obs))
        groups = defaultdict(list)
        for o in valid_obs:
            groups[str(o.get("react_name") or "").strip()].append(o["id"])
        for name, ids in groups.items():
            if not name:
                review_track(ids, obs_by_id, "ReAct 未给出类别名，待人工确认")
                continue
            objs = [obs_by_id[i] for i in ids]
            cnt = Counter(str(o.get("kind") or "") for o in objs if o.get("kind"))
            dom_kind = cnt.most_common(1)[0][0] if cnt else ""
            parsed = {"usable": True, "name": name, "desc": "", "aliases": [],
                      "meta": {"kind": dom_kind}}
            ent, reason = track_entry(parsed, ids, obs_by_id, dom_kind, auto_add,
                                      existing_names, existing_desc,
                                      existing_meta, kind_list)
            if ent is None:
                review_track(ids, obs_by_id, reason)
            else:
                all_entries.append(ent)
    else:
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
    merged = _merge_same_name(all_entries)

    # 跨品类/跨视角全局归并（LLM 分组 + 高置信强重复吸收）：
    # 修复同物因 kind 或视角不同被拆成多类
    global_merge_groups = 0
    if auto_add:
        merged, global_merge_groups = global_merge(
            cfg, merged, obs_by_id, kind_list, kinds_new, img_cache,
            project_root, ask_json, w, cancel, progress, on_log,
            cache=cache, pid=pid)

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
        # 长尾碎片治理：小样本类经 LLM 裁决（并入大类/保留稀有/剔除假类），仅假类留复核
        final_entries, dropped_tiny, tiny_boxes, n_tiny_drop = resolve_tiny_classes(
            cfg, final_entries, obs_by_id, img_cache, project_root, ask_json,
            MIN_CLASS_BOXES, MIN_CLASS_FRAMES, w, cancel, progress, on_log,
            cache=cache, pid=pid)
        tiny_entries.extend(dropped_tiny)
        tiny_classes = dropped_tiny
        tiny_unresolved = tiny_boxes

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

    # 一致性校正统一入口：框级外观一致性 → 易混类 LLM 复判 → 跨帧实例一致性
    cons = {}
    if final_entries:
        final_entries, cons = run_consistency(
            cfg, final_entries, obs_by_id, project_root=project_root,
            img_cache=img_cache, ask_json=ask_json, auto_add=auto_add,
            w=w, cancel=cancel, progress=progress, on_log=on_log,
            instances=obs_instances, cache=cache, pid=pid)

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

    failed_frames = [rel[p] for p in work_frames if p in failed]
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

    # 锚点命名完成后，本地 ViT 跟踪把锚点框与类别名补到其余视频帧（正/反向并集，零 token）
    if mode != "react" and len(work_frames) < len(images):
        prop_dets = {p: [] for p in work_frames}
        for o in obs:
            cls = o.get("class")
            if not cls or cls not in final_name_set or o.get("suppressed"):
                continue
            prop_dets.setdefault(o["frame_path"], []).append(
                {"box": list(o["box"]), "meta": dict(o.get("meta") or {}), "class": cls})
        anchor_set = set(work_frames)
        out_dets, pinfo = propagate_anchor_dets(
            work_frames, images, prop_dets, rel, cfg, on_log=on_log)
        missed_mids = set(pinfo.get("missed") or [])
        for p in images:
            if p in anchor_set:
                continue
            for d in out_dets.get(p) or []:
                cls = str(d.get("class") or "")
                if cls and cls in final_name_set:
                    frames[rel[p]].append([cls] + [float(v) for v in d["box"]])
                    assigned_boxes += 1
        prop_stats = {"propagated_frames": pinfo.get("propagated_frames", 0),
                      "propagated_boxes": pinfo.get("propagated_boxes", 0),
                      "missed": len(missed_mids)}
        if on_log and missed_mids:
            on_log("本地跟踪有 %d 帧未补出框（保持空白）" % len(missed_mids))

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
        "anchor_frames": anchor_info.get("anchors", len(images)),
        "propagated_frames": prop_stats.get("propagated_frames", 0),
        "propagated_boxes": prop_stats.get("propagated_boxes", 0),
        "propagated_missed_frames": prop_stats.get("missed", 0),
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
        "proto_reassigned": cons.get("proto_reassigned", 0),
        "proto_reviewed": cons.get("proto_reviewed", 0),
        "diffusion_merged": diffusion_merged,
        "diffusion_tracks": diffusion_tracks,
        "recheck_reassigned": cons.get("recheck_reassigned", 0),
        "recheck_reviewed": cons.get("recheck_reviewed", 0),
        "recheck_rebalanced": cons.get("recheck_rebalanced", 0),
        "entity_reassigned": cons.get("entity_reassigned", 0),
        "entity_reviewed": cons.get("entity_reviewed", 0),
        "multi_object_dropped": len(dropped_multi),
        "video_inventory_classes": len(video_inv_mats),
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
        "video_inventory": video_inv_mats,
    }