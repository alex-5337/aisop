"""大模型标注流程 v2 新主线（关键帧找框定类 → 轨迹 → 最佳6图定名 → 补非关键帧）。

流程（7 步）：
1. 关键帧找框并查标准品类维表定大类（kind/UNSPSC 编码；框+本质属性+裁剪，同帧同品类去重）；
2. 按大类分组，用框位置、帧顺序、几何连续性与外观特征把关键帧框聚合成轨迹；
3. 合并断裂轨迹（ReID 片段重连、遮挡续接、单帧碎片并入）；
4. 每条轨迹挑质量最佳的 6 张裁剪图喂给大模型定物料名与属性（只依据轨迹自身视图）；
5. 定名后再次合并轨迹（同名/近名归并 + 同品类合并 + 一致性校正）；
6. 检查关键帧标注是否遵循所属轨迹的物料，修正错配、未归属框转复核；
7. 只从最终通过校验的关键帧轨迹标注出发，给非关键帧本地跟踪补标注（零 token）。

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
    material_meta,
    normalize_track_cfg,
    single_kind,
)
from .prompts import (
    DETECT_MISS_PROMPT,
    DETECT_PROMPT,
    build_detect_prompt,
    build_react_prompt,
    build_react_batch_prompt,
    standard_prompt,
)
from .standard import StandardSelection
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
from .detect import _dedupe_same_kind_obs
from .occlusion import filter_occlusions
from .confirm import (
    archive_frame_crops,
    build_obs,
    detect_frames,
    merge_kinds,
    writeback_merged_kinds,
)
from .kindbucket import _load_obs_hashes, _reuse_existing_names
from .trackname import (
    build_track_units,
    name_track_job,
    review_track,
    track_entry,
)
from .globalmerge import _merge_same_name
from .kindgroups import merge_kind_groups
from .react import react_frames, react_frames_batch, REACT_MAX_TURNS
from .videoinv import video_inventory
from .consistency import run_deterministic_consistency
from .entity import link_instances
from .anchors import propagate_anchor_dets
from .visemb import load_obs_embeddings
from .writeback import (
    _build_tracks_and_review,
    _drop_multi_object_boxes,
    _save_material_refs,
)


def _link_keyframe_instances(valid_obs, anchors, on_log=None):
    """按大类分组，按关键帧顺序、位置连续性与外观把关键帧框聚合成跨帧实例。"""
    if not valid_obs:
        return []
    rank = {Path(p): i for i, p in enumerate(anchors)}
    groups = defaultdict(list)
    for o in valid_obs:
        groups[o.get("unspsc") or o.get("kind") or ""].append(o)
    instances = []
    for rows in groups.values():
        if len(rows) < 2:
            continue
        copies = []
        for o in rows:
            c = dict(o)
            t = rank.get(o.get("frame_path"))
            if t is not None:
                c["fi"] = t
            copies.append(c)
        try:
            instances.extend(link_instances(copies, embed_fn=lambda x: x.get("emb")))
        except Exception as ex:
            if on_log:
                on_log("跨帧实例关联跳过：%s" % str(ex)[:120])
    if on_log:
        on_log("关键帧轨迹关联：%d 个品类、%d 条跨帧实例"
               % (len(groups), len(instances)))
    return instances


def annotate_v2_pipeline(cfg, images, ask_json, project_root=None, display_name=None,
                         existing_classes=None, existing_desc=None, existing_meta=None,
                         auto_add=True, workers=None, cancel=None, on_log=None,
                         cache=None, pid=None, progress=None, kinds=None,
                         keyframes=None):
    standard = StandardSelection(cache, pid) if hasattr(cache, "standard_terms") else None
    kinds_in = effective_kind_vocab(kinds)
    if standard:
        kinds_in = list(dict.fromkeys(standard.terms[k][1] for k in (kinds or [])
                                      if k in standard.terms))
    kind_list = list(kinds_in)
    kinds_new = []
    images = [Path(p) for p in images]
    existing_names = list(dict.fromkeys(
        [str(x).strip() for x in (existing_classes or []) if str(x).strip()]))
    existing_desc = dict(existing_desc or {})
    existing_meta = {name: material_meta(mt) for name, mt in (existing_meta or {}).items()}
    if not images:
        hierarchy = build_hierarchy(existing_names, existing_meta, kinds_in)
        return {"names": list(existing_names), "desc": {}, "meta": {}, "aliases": {},
                "v2": True, "track_group_v": 2, "frames": {}, "tracks": [], "dictionary": [],
                "review": [], "stats": {}, "keyframes": [], "kinds": list(hierarchy["groups"]),
                "kinds_new": [], "kind_codes": {}, "hierarchy": hierarchy}
    if progress is not None:
        progress.clear()
        progress.update({"stage": "confirm", "label": "找框与品类确认 · 找框",
                         "done": 0, "total": len(images)})
    display_name = display_name or (lambda p: Path(p).name)
    w = max(1, min(MAX_WORKERS, int(workers or cfg.get("workers") or 32)))
    cancel = cancel or _NeverCancel()
    rel = {p: _safe_rel(display_name, p) for p in images}
    if keyframes is not None:
        key_set = set(Path(p) for p in keyframes)
        anchors = [p for p in images if p in key_set]
    else:
        anchors = list(images)
    if not anchors and keyframes is not None:
        anchors = list(images)
    if progress is not None:
        progress.update({
            "stage": "confirm",
            "label": ("找框与品类确认 · 关键帧找框" if len(anchors) < len(images)
                      else "找框与品类确认 · 找框"),
            "done": 0, "total": len(anchors)})
    anchor_set = set(anchors)
    prompt_kinds = list(standard.labels.values()) if standard else kind_list
    detect_prompt = build_detect_prompt(
        existing_classes, auto_add, existing_desc, prompt_kinds,
        base_prompt=(cfg.get("v2_detect_prompt") or "").strip() or DETECT_PROMPT)
    miss_prompt = (cfg.get("v2_miss_prompt") or "").strip() or DETECT_MISS_PROMPT
    if standard:
        detect_prompt = standard_prompt(detect_prompt, prompt_kinds)
        miss_prompt = standard_prompt(miss_prompt, prompt_kinds)
    img_cache = {}

    # ---------------- 阶段一：找框与品类确认 ----------------
    # track=单发找框+轨迹命名（默认，写死流程）；react=ReAct 逐帧自主标注（可选）
    mode = str(cfg.get("annotate_mode") or "track")
    video_inv_mats = []
    if mode == "react":
        # 阶段零（可选，默认关）：整段视频采样帧直发模型盘点全片物料，作为 ReAct 类别锚定词典
        if bool(cfg.get("video_inventory", False)):
            inv, _inv_cached = video_inventory(
                cfg, images, kind_list, ask_json, cache, pid,
                on_log, progress)
            video_inv_mats = list(inv.get("materials") or [])
            for it in video_inv_mats:
                if standard and it.get("kind") not in standard.terms:
                    continue
                nm = it["name"]
                if nm in existing_names:
                    continue
                existing_names.append(nm)
                existing_desc.setdefault(nm, it.get("desc") or "")
                existing_meta[nm] = {"kind": it.get("kind") or ""}
        if bool(cfg.get("react_batch", False)):
            def batch_prompt(n):
                text = build_react_batch_prompt(n, kinds=prompt_kinds,
                                               existing_classes=existing_names)
                return standard_prompt(text, prompt_kinds) if standard else text

            # 批量帧 ReAct（实验，默认关）：每批连续多帧一次多图调用，跨帧上下文保持命名一致
            dets, failed, detect_calls = react_frames_batch(
                cfg, images, rel,
                batch_prompt,
                cache, pid, w, cancel, on_log, progress)
        else:
            react_prompt = build_react_prompt(REACT_MAX_TURNS, kinds=prompt_kinds,
                                              existing_classes=existing_names)
            if standard:
                react_prompt = standard_prompt(react_prompt, prompt_kinds)
            dets, failed, detect_calls = react_frames(
                cfg, anchors, rel, react_prompt, cache, pid, w, cancel, on_log, progress)
        sigs = {}
    else:
        # 只让大模型看关键帧找框；非关键帧在轨迹定名与关键帧校验后用本地跟踪补标注（零 token）
        dets, failed, sigs, detect_calls = detect_frames(
            cfg, anchors, rel, detect_prompt, ask_json, cache, pid, w, cancel, on_log,
            progress, miss_prompt=miss_prompt)
    if cancel.is_set():
        raise _Cancelled()
    if len(anchors) < len(images) and on_log:
        on_log("关键帧找框：%d/%d 帧送大模型；其余 %d 帧待轨迹定名与关键帧校验后"
               "本地跟踪补标注" % (len(anchors), len(images), len(images) - len(anchors)))
    for p in images:
        dets.setdefault(p, [])
    archive_frame_crops(images, dets, rel, project_root, img_cache, w, cancel,
                        on_log, progress)
    obs = build_obs(images, dets, rel)
    if mode == "react":
        # ReAct 逐帧命名先去偶发颜色词再跨帧组类（同类不同颜色收敛为一类）
        for o in obs:
            raw_name = str(dets[o["frame_path"]][o["det_box_index"]].get("name") or "")
            o["react_name"] = strip_color_words(raw_name)
    if standard:
        merged_kinds_ok, merged_kinds_fail = standard.classify(
            obs, cfg, ask_json, kind_list, kinds_new, cancel, on_log, progress)
    else:
        merged_kinds_ok, merged_kinds_fail = merge_kinds(
            obs, kind_list, kinds_new, on_log=on_log)
    if mode != "react" and not standard:
        writeback_merged_kinds(obs, dets, rel, sigs, cache, pid)

    # 同帧同品类重复框去重（不跨品类，避免把显示器上的线缆当重复）
    obs, dropped_dups = _dedupe_same_kind_obs(obs)
    obs_by_id = {o["id"]: o for o in obs}
    valid_obs = [o for o in obs if o.get("kind")]

    _load_obs_hashes(valid_obs, project_root, img_cache, w, cancel, on_log, progress)
    if cancel.is_set():
        raise _Cancelled()
    emb_rotations = normalize_track_cfg(cfg.get("track_cfg"))["emb_rotations"]
    load_obs_embeddings(valid_obs, project_root, img_cache, on_log=on_log,
                        progress=progress, cancel=cancel,
                        rotations=emb_rotations, workers=w)
    if cancel.is_set():
        raise _Cancelled()
    # 跨帧实例关联只用于关键帧轨迹聚合与最终一致性校正，不作为 kind/命名特征
    obs_instances = _link_keyframe_instances(valid_obs, anchors, on_log=on_log)
    for ii, members in enumerate(obs_instances):
        for oid in members:
            o = obs_by_id.get(oid)
            if o is not None:
                o["inst_id"] = ii

    # 先固定物理实例编号再过滤，避免跳过少量框导致其他物体的命名缓存大面积失效。
    detected_boxes = len(obs)
    obs, occluded = filter_occlusions(
        obs, cfg.get("occlusion_mode"), img_cache, cancel, [(p, rel[p]) for p in images])
    skipped_boxes = detected_boxes - len(obs)
    occluded_boxes = sum(map(len, occluded.values()))
    if occluded:
        obs_by_id = {o["id"]: o for o in obs}
        valid_obs = [o for o in obs if o.get("kind")]
        obs_instances = [[i for i in group if i in obs_by_id] for group in obs_instances]
        obs_instances = [group for group in obs_instances if len(group) >= 2]
        if on_log:
            on_log("遮挡筛选：%d 帧发现 %d 处疑似遮挡，跳过 %d 个框"
                   % (len(occluded), occluded_boxes, skipped_boxes))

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
    if standard:
        for entry in all_entries:
            entry["meta"]["kind"] = entry["bucket_kind"]

    # ---------------- 阶段三：归并回写与复核 ----------------
    if progress is not None:
        progress.update({"stage": "writeback", "label": "归并回写与复核",
                         "done": 0, "total": 3})

    # 同名/近名（去掉“型”等变体、密封/纸种等附属修饰）先确定性归并
    merged = _merge_same_name(all_entries)

    tiny_entries = []
    tiny_unresolved = 0
    kg_stats = {"groups": 0, "calls": 0, "merged_groups": 0,
                "dropped_classes": 0, "dropped_boxes": 0}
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
        # 定名后当场合并：按 kind 分桶一次完成同类归并、规范命名与假类剔除，
        # 不再单设全局跨类归并 / 小样本裁决 / 易混类逐框复判
        merged, dropped_kg, kg_stats = merge_kind_groups(
            cfg, merged, obs_by_id, kind_list, kinds_new, img_cache,
            project_root, ask_json, w, cancel, progress, on_log,
            cache=cache, pid=pid)
        tiny_entries.extend(dropped_kg)
        tiny_unresolved = kg_stats.get("dropped_boxes", 0)
        final_entries = sorted(
            merged, key=lambda e: (min(e["members"]) if e.get("members") else 10 ** 9,
                                   e["name"]))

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

    # 确定性一致性兜底（零 token）：外观原型重分配 + 跨帧实例类别冲突处理
    cons = {}
    if final_entries:
        final_entries, cons = run_deterministic_consistency(
            final_entries, obs_by_id, auto_add=auto_add, on_log=on_log,
            project_root=project_root, img_cache=img_cache, instances=obs_instances)

    if standard:
        final_entries = standard.verify(final_entries, obs_by_id, existing_names, existing_meta)
    kind_codes = {e["meta"]["kind"]: e["unspsc"] for e in final_entries if e.get("unspsc")}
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
            bk = single_kind(e.get("bucket_kind"))
            if bk and not is_invalid_kind(bk):
                k = bk
        if k:
            meta["kind"] = k
        elif meta.get("kind"):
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

    # 关键帧标注校验：每个关键帧框的最终物料/大类必须与其所属轨迹一致
    owner = {}
    owner_kind = {}
    for e in final_entries:
        kind = str((e.get("meta") or {}).get("kind") or "").strip()
        for oid in e.get("members") or []:
            owner[oid] = e["name"]
            owner_kind[oid] = kind
    keyframe_checked = 0
    keyframe_fixed = 0
    for oid, o in obs_by_id.items():
        name = owner.get(oid)
        if name:
            keyframe_checked += 1
            if o.get("class") and o.get("class") != name:
                keyframe_fixed += 1
            o["class"] = name
            kind = owner_kind.get(oid)
            if kind and o.get("kind") and o["kind"] != kind:
                keyframe_fixed += 1
                o["kind"] = kind
        elif (o.get("kind") and not o.get("suppressed") and not o.get("review")):
            # 理论上不会发生；兜底避免静默丢框
            o["review"].append("关键帧标注未遵循任何物料轨迹，待人工确认")
            o["class"] = None
    if on_log:
        on_log("关键帧标注校验：%d 框遵循轨迹物料%s"
               % (keyframe_checked, ("（修正 %d 框错配/错类）" % keyframe_fixed)
                  if keyframe_fixed else ""))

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

    # 非关键帧补标注：只从最终通过校验的关键帧轨迹标注出发做本地跟踪
    propagated_frames = propagated_boxes = 0
    if len(anchors) < len(images):
        anchor_dets = {}
        for e in final_entries:
            name = e["name"]
            for oid in e.get("members") or []:
                o = obs_by_id.get(oid)
                if o is None or o.get("frame_path") not in anchor_set:
                    continue
                anchor_dets.setdefault(o["frame_path"], []).append({
                    "box": list(o["box"]), "confidence": o.get("confidence", "high"),
                    "meta": dict(o.get("meta") or {}), "class": name})
        if any(anchor_dets.values()):
            if progress is not None:
                progress.update({"label": "非关键帧补标注", "done": 0,
                                 "total": max(1, len(images) - len(anchors))})
            prop_out, _info = propagate_anchor_dets(
                anchors, images, anchor_dets, rel, cfg, on_log=on_log)
            for p in images:
                if p in anchor_set:
                    continue
                frame = rel[p]
                if frames.get(frame):
                    continue
                boxes = []
                for d in prop_out.get(p) or []:
                    cls = d.get("class")
                    if cls in final_name_set:
                        boxes.append([cls] + [float(v) for v in d.get("box") or []])
                if boxes:
                    frames[frame] = boxes
                    propagated_frames += 1
                    propagated_boxes += len(boxes)
        elif on_log:
            on_log("非关键帧本地跟踪补标注跳过：没有可用的关键帧轨迹标注")
    assigned_boxes += propagated_boxes

    # 只把最终保留类别实际使用的合法品类写入项目词表（被合并/转复核的候选 kind 不再落库）
    hierarchy = build_hierarchy(final_names, meta_out, kinds_final)
    persist_kinds = list(hierarchy["groups"])
    final_kind_set = set(persist_kinds)
    final_kinds_new = [k for k in kinds_new if k in final_kind_set]
    if standard and pid:
        cache.save_standard_kinds(pid, kind_codes)
    elif cache is not None and pid:
        for k in persist_kinds:
            try:
                cache.kind_vocab_add(pid, k)
            except Exception:
                pass

    pending = {o["frame"] for o in obs if o.get("standard_issue")}
    skipped_frames = [frame for frame in frames
                      if (frame in occluded or frame in pending) and not frames[frame]]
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
        "merged_kinds": merged_kinds_ok,
        "merged_failed": merged_kinds_fail,
        "dropped_duplicate_boxes": dropped_dups,
        "kind_groups": len(buckets),
        "candidates": len(units),
        "track_splits": track_splits,
        "boxes": detected_boxes,
        "occluded_boxes": occluded_boxes,
        "skipped_boxes": skipped_boxes,
        "skipped_frames": len(skipped_frames),
        "assigned_boxes": assigned_boxes,
        "keyframe_checked": keyframe_checked,
        "keyframe_fixed": keyframe_fixed,
        "propagated_frames": propagated_frames,
        "propagated_boxes": propagated_boxes,
        "kinds_new": len(final_kinds_new),
        "global_merge_groups": kg_stats.get("groups", 0) if auto_add else 0,
        "tiny_reviewed": kg_stats.get("dropped_classes", 0) if auto_add else 0,
        "tiny_boxes": kg_stats.get("dropped_boxes", 0) if auto_add else 0,
        "kind_merge_groups": kg_stats.get("groups", 0),
        "kind_merge_calls": kg_stats.get("calls", 0),
        "kind_merge_merged": kg_stats.get("merged_groups", 0),
        "proto_reassigned": cons.get("proto_reassigned", 0),
        "proto_reviewed": cons.get("proto_reviewed", 0),
        "diffusion_merged": 0,
        "diffusion_tracks": 0,
        "recheck_reassigned": 0,
        "recheck_reviewed": 0,
        "recheck_rebalanced": cons.get("recheck_rebalanced", 0),
        "entity_reassigned": cons.get("entity_reassigned", 0),
        "entity_reviewed": cons.get("entity_reviewed", 0),
        "multi_object_dropped": len(dropped_multi),
        "video_inventory_classes": len(video_inv_mats),
    }
    if progress is not None:
        progress.update({"stage": "done", "label": "完成", "done": 1, "total": 1})
    if on_log:
        on_log("轨迹命名完成：%d 箱 → %d 个物料（轨迹 %d，品类 %d，合并品类 %d，未定 %d，复核 %d）" % (
            assigned_boxes, len(final_names), len(units), len(buckets),
            merged_kinds_ok, unresolved, len(review)))
    return {
        "names": final_names,
        "desc": desc_out,
        "meta": meta_out,
        "aliases": aliases_out,
        "dictionary": dict_defs,
        "refs": refs,
        "frames": frames,
        "occluded": occluded,
        "skipped_frames": skipped_frames,
        "tracks": tracks_out,
        "review": review,
        "stats": stats,
        "v2": True,
        "track_group_v": 2,
        "keyframes": [rel[p] for p in anchors],
        "kinds": persist_kinds,
        "kind_codes": kind_codes,
        "kinds_new": list(final_kinds_new),
        "hierarchy": hierarchy,
        "video_inventory": video_inv_mats,
    }
