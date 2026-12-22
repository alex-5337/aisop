"""大模型标注流程 v2 新主线（品类先行合并）。

流程（4 个阶段）：
1. 找框与品类确认：每帧找框（框 + 本质属性 + 裁剪）→ 过滤场景大框 → kind 强制校验
   （空 / “其他/未知/未分类”等触发定向 AI 修复，仍无效记复核不写标签）→ 修复结果回写缓存、同帧同品类去重；
2. 按品类合并成规范类别：按 kind 分桶，桶内用第一轮每个框自身的属性 + 裁剪图感知哈希聚类候选组，
   再把候选摘要与代表图交给大模型合并/拆分命名；每个品类一个任务内完成「聚类 → 多图调用 → 解析」；
3. 归并回写与复核：同名/近名跨品类归并、强制 kind、生成参考图与展示分组、写回标签、整理复核队列。
轨迹仅按最终类别把框整理成界面可浏览的分组，不参与任何命名/归类判断。

本模块不依赖 Tk、不直接写数据库；数据库缓存的读写通过传入的 cache 对象完成。
"""
from __future__ import annotations

import shutil
from collections import defaultdict
from pathlib import Path
from PIL import Image

from ..config import (
    MAX_WORKERS,
    ONTOLOGY_FIELDS,
    effective_kind_vocab,
    is_invalid_kind,
    is_valid_new_kind,
)
from ..paths import safe_dir_name
from .prompts import (
    build_detect_prompt,
    build_kind_repair_prompt,
    build_kind_merge_prompt,
    build_class_merge_prompt,
)
from .geometry import _area, _v2_detect_sig, _safe_rel, _run_pool
from .imaging import _obs_crop_im, _prep_llm_crop, _save_frame_crops
from .dictionary import (
    _definition_of,
    validate_ontology,
    normalize_kind,
    build_hierarchy,
)
from .postprocess import filter_scene_boxes
from .kindmerge import (
    MAX_KIND_CANDIDATES,
    build_candidates,
    reduce_candidates,
    candidate_line,
    parse_kind_classes,
    parse_mixed_groups,
    summarize_meta,
)
from ._shared import (
    MAX_MERGE_IMAGES,
    _append_unique,
    _class_name_key,
    _entry_samples,
    _image_range_label,
    _pick_diverse_obs,
    _rep_obs_of,
)
from .detect import (
    _detect_frame,
    _dedupe_same_kind_obs,
    _parse_repair_response,
    _resolve_kind_snapshot,
    _resolve_kind_word,
)
from .kindbucket import (
    _allocate_sample_limits,
    _finalize_kind_classes,
    _load_obs_hashes,
    _split_mixed_candidate,
)
from .globalmerge import (
    _apply_global_merge,
    _class_essence_conflict,
    _class_prompt_line,
    _global_merge_groups,
    _merge_entries,
    _merge_strong_duplicate_entries,
)
from .paper import _rebalance_paper_outliers, _refine_paper_packaging
from .writeback import _drop_multi_object_boxes

MIN_CLASS_BOXES = 8
MIN_CLASS_FRAMES = 5
GLOBAL_SAMPLES_PER_CLASS = 3


class _Cancelled(Exception):
    pass


class _NeverCancel:
    def is_set(self):
        return False


def _is_content_audit_error(err):
    s = str(err).lower()
    return "data_inspection_failed" in s or "inappropriate content" in s


def annotate_v2_pipeline(cfg, images, ask_json, project_root=None, display_name=None,
                         existing_classes=None, existing_desc=None, existing_meta=None,
                         auto_add=True, workers=None, cancel=None, on_log=None,
                         cache=None, pid=None, progress=None, kinds=None):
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
                "v2": True, "frames": {}, "tracks": [], "dictionary": [], "review": [],
                "stats": {}, "keyframes": [], "kinds": kinds_in, "kinds_new": [],
                "hierarchy": build_hierarchy(existing_names, existing_meta, kinds_in)}
    if progress is not None:
        progress.clear()
        progress.update({"stage": "confirm", "label": "找框与品类确认 · 找框",
                         "done": 0, "total": len(images)})
    display_name = display_name or (lambda p: Path(p).name)
    w = max(1, min(MAX_WORKERS, int(workers or cfg.get("workers") or 32)))
    cancel = cancel or _NeverCancel()
    rel = {p: _safe_rel(display_name, p) for p in images}
    detect_prompt = build_detect_prompt(existing_classes, auto_add, existing_desc, kind_list)
    img_cache = {}
    sigs = {}

    # ---------------- 阶段一 A：全帧找框（每帧只调用一次） ----------------
    dets = {}
    pend = []
    failed = set()
    for p in images:
        dets[p] = []
        try:
            sig = _v2_detect_sig(p, cfg, detect_prompt)
            sigs[p] = sig
        except Exception:
            sigs[p] = ""
        if cache is not None and pid:
            try:
                hit = cache.inv_cache_get(pid, "v2detect:" + rel[p], sigs[p])
                if hit is not None and isinstance(hit[2], dict) and isinstance(hit[2].get("boxes"), list):
                    dets[p] = filter_scene_boxes(hit[2]["boxes"])
                    continue
            except Exception:
                pass
        pend.append(p)
    if progress is not None:
        progress["done"] = len(images) - len(pend)
    if on_log:
        on_log("找框：%d 帧（复用缓存 %d 帧）…" % (len(pend), len(images) - len(pend)))
    if pend:
        def _det_job(p):
            return _detect_frame(cfg, p, detect_prompt, ask_json)
        results = _run_pool(pend, _det_job, w, cancel, progress, on_log, 10, "找框")
        for p in pend:
            r = results.get(p)
            if isinstance(r, Exception):
                dets[p] = []
                failed.add(p)
                if on_log:
                    on_log("找框失败 %s：%s" % (rel[p], str(r)[:200]))
            elif r is not None:
                dets[p] = r
                if cache is not None and pid:
                    try:
                        boxes = [{k: v for k, v in d.items() if k != "crop"} for d in dets[p]]
                        cache.inv_cache_put(pid, "v2detect:" + rel[p], sigs[p], [], {}, {"boxes": boxes})
                    except Exception:
                        pass
        if cancel.is_set():
            raise _Cancelled()
    detect_calls = len(pend)
    if cancel.is_set():
        raise _Cancelled()

    # 切图存档前置：每个找框框即裁即存，供品类修复与代表图复用
    crop_frames = [p for p in images if dets[p]] if project_root is not None else []
    if crop_frames:
        if progress is not None:
            progress.update({"stage": "confirm", "label": "找框与品类确认 · 切图",
                             "done": 0, "total": len(crop_frames)})
        if on_log:
            on_log("切图存档：%d 帧检测框…" % len(crop_frames))

        def _crop_job(p):
            _save_frame_crops(p, rel[p], dets[p], project_root, img_cache)
        _run_pool(crop_frames, _crop_job, w, cancel, progress, on_log, 10, "切图存档")
        if cancel.is_set():
            raise _Cancelled()

    # ---------------- 阶段一 B：观测 = 每个框 + 属性 + 裁剪（不建轨迹） ----------------
    obs = []
    for fi, p in enumerate(images):
        for di, d in enumerate(dets[p]):
            mt = {k: str((d.get("meta") or {}).get(k, "") or "").strip() for k in ONTOLOGY_FIELDS}
            o = {"id": len(obs), "fi": fi, "frame": rel[p], "frame_path": p,
                 "det_box_index": di, "box": [float(v) for v in d["box"]],
                 "confidence": d.get("confidence", "high"), "meta": mt,
                 "crop": d.get("crop"), "kind": "", "hash": None, "sharp": 0.0,
                 "cluma": None, "review": [], "_feat": None}
            obs.append(o)

    # ---------------- 阶段一 C：kind 强制校验 / 条件 AI 修复 ----------------
    pending = []
    for o in obs:
        raw = o["meta"].get("kind", "")
        k = normalize_kind(raw, "", kind_list)
        if not k and is_valid_new_kind(raw):
            k = str(raw).strip()
            if k not in kind_list:
                kind_list.append(k)
            if k not in kinds_new:
                kinds_new.append(k)
        if k:
            o["kind"] = k
            o["meta"]["kind"] = k
        else:
            pending.append(o)

    repaired_ok = repaired_fail = 0
    if pending:
        if progress is not None:
            progress.update({"stage": "confirm", "label": "找框与品类确认 · 品类修复",
                             "done": 0, "total": len(pending)})
        by_frame = defaultdict(list)
        for o in pending:
            by_frame[o["frame_path"]].append(o)
        jobs = list(by_frame.keys())
        if on_log:
            on_log("品类修复：%d 个框 kind 缺失或为兜底词，按帧定向修复…" % len(pending))
        vocab_snapshot = list(effective_kind_vocab(kind_list))

        def _repair_job(fp):
            frame_obs = by_frame[fp]
            prompt = build_kind_repair_prompt(vocab_snapshot,
                                              [o["meta"] for o in frame_obs])
            imgs = []
            for o in frame_obs:
                im = _obs_crop_im(o, img_cache, project_root)
                imgs.append(_prep_llm_crop(im) if im is not None
                            else Image.new("RGB", (64, 64), (128, 128, 128)))
            try:
                obj = ask_json(cfg, prompt, imgs)
                parsed = _parse_repair_response(obj, len(frame_obs))
            except Exception:
                parsed = {}
            out = {}
            for i, o in enumerate(frame_obs):
                wd = str(parsed.get(i, "") or "").strip()
                if not _resolve_kind_snapshot(wd, vocab_snapshot):
                    try:
                        p1 = build_kind_repair_prompt(vocab_snapshot, [o["meta"]])
                        obj1 = ask_json(cfg, p1, [imgs[i]])
                        d1 = _parse_repair_response(obj1, 1)
                        wd = str(d1.get(0, "") or "").strip()
                    except Exception:
                        wd = ""
                out[o["id"]] = wd
            return out

        res = _run_pool(jobs, _repair_job, w, cancel, progress, None, 10, "品类修复")
        for fp in jobs:
            frame_obs = by_frame[fp]
            r = res.get(fp)
            if isinstance(r, Exception):
                for o in frame_obs:
                    o["review"].append("品类修复失败：" + str(r)[:120])
                    repaired_fail += 1
                continue
            r = r or {}
            for o in frame_obs:
                k = _resolve_kind_word(r.get(o["id"], ""), kind_list, kinds_new)
                if k:
                    o["kind"] = k
                    o["meta"]["kind"] = k
                    repaired_ok += 1
                else:
                    o["review"].append("品类无法判定（修复失败）")
                    repaired_fail += 1
        if on_log:
            on_log("品类修复完成：成功 %d 框，失败 %d 框" % (repaired_ok, repaired_fail))
        if cancel.is_set():
            raise _Cancelled()

    # 回写缓存里已修复/归一的 kind（下次复用缓存不再重复修复）
    if cache is not None and pid:
        changed = set()
        for o in obs:
            if not o.get("kind"):
                continue
            try:
                d = dets[o["frame_path"]][o["det_box_index"]]
            except Exception:
                continue
            if str((d.get("meta") or {}).get("kind", "") or "").strip() != o["kind"]:
                mt = dict(d.get("meta") or {})
                mt["kind"] = o["kind"]
                d["meta"] = mt
                changed.add(o["frame_path"])
        for fp in changed:
            try:
                boxes = [{k: v for k, v in d.items() if k != "crop"}
                         for d in dets[fp]]
                cache.inv_cache_put(pid, "v2detect:" + rel[fp], sigs.get(fp, ""),
                                    [], {}, {"boxes": boxes})
            except Exception:
                pass

    # 同帧同品类重复框去重（不跨品类，避免把显示器上的线缆当重复）
    obs, dropped_dups = _dedupe_same_kind_obs(obs)
    obs_by_id = {o["id"]: o for o in obs}
    valid_obs = [o for o in obs if o.get("kind")]
    invalid_obs = [o for o in obs if not o.get("kind")]

    _load_obs_hashes(valid_obs, project_root, img_cache, w, cancel, on_log, progress)
    if cancel.is_set():
        raise _Cancelled()

    # ---------------- 阶段二：按品类分桶 → 桶内候选聚类 → 多图合并 → 解析 ----------------
    buckets = defaultdict(list)
    for o in valid_obs:
        buckets[o["kind"]].append(o)
    if progress is not None:
        progress.update({"stage": "merge", "label": "按品类合并 · 合并命名",
                         "done": 0, "total": max(1, len(buckets))})
    if on_log:
        on_log("按品类分桶：%d 个品类，开始桶内候选聚类与多图合并…" % len(buckets))

    def _kind_job(kind):
        """单品类任务：属性/图片候选聚类 → 多张样例图合并调用 → 解析（每品类一次同步）。"""
        bucket = buckets[kind]
        cand_err = ""
        try:
            cands = build_candidates(bucket)
            cands = reduce_candidates(cands, obs_by_id, max_n=MAX_KIND_CANDIDATES)
        except Exception as ex:
            cand_err = str(ex)[:160]
            cands = [{"members": [o["id"] for o in bucket], "rep": bucket[0],
                      "sig": ("unknown", "unknown", "unknown"), "count": len(bucket),
                      "hash": bucket[0].get("hash"),
                      "meta_summary": summarize_meta(bucket), "aspect": 1.0}]
        sample_limits = _allocate_sample_limits(cands)
        sample_lists = []
        for i, c in enumerate(cands):
            rep = obs_by_id.get(c.get("rep", {}).get("id")) if isinstance(c.get("rep"), dict) else None
            samples = _pick_diverse_obs(c.get("members") or [], obs_by_id, sample_limits[i], rep=rep)
            sample_lists.append(samples)
        if auto_add:
            # 自动新增模式只给同品类的旧类名作参考，避免其它品类/旧兜底类名干扰
            ref_names = []
            for n in existing_names:
                mk = normalize_kind((existing_meta.get(n) or {}).get("kind", ""),
                                    n, kind_list)
                if mk == kind:
                    ref_names.append(n)
            ref_desc = {n: existing_desc.get(n, "") for n in ref_names}
        else:
            ref_names, ref_desc = existing_names, existing_desc

        def _call_subset(indices, sample_limit, allow_mixed=True):
            lines = []
            sub_samples = []
            imgs = []
            img_no = 1
            for li, ci in enumerate(indices):
                c = cands[ci]
                cap = (sample_limit[ci] if isinstance(sample_limit, (list, tuple, dict))
                       else sample_limit)
                samples = list((sample_lists[ci] or [])[:cap])
                sub_samples.append(samples)
                n_imgs = max(1, len(samples))
                lines.append(candidate_line(li + 1, c)
                             + "；样例图=" + _image_range_label(img_no, n_imgs))
                img_no += n_imgs
                if not samples:
                    imgs.append(Image.new("RGB", (64, 64), (128, 128, 128)))
                    continue
                for s in samples:
                    im = _obs_crop_im(s, img_cache, project_root)
                    imgs.append(_prep_llm_crop(im) if im is not None
                                else Image.new("RGB", (64, 64), (128, 128, 128)))
            prompt = build_kind_merge_prompt(kind, lines, ref_names, ref_desc, auto_add,
                                             img_count=max(1, img_no - 1))
            obj = ask_json(cfg, prompt, imgs)
            parsed_local = parse_kind_classes(obj, len(indices))
            parsed_global = []
            for cl in parsed_local:
                if not isinstance(cl, dict):
                    continue
                gs = []
                for g in cl.get("groups") or []:
                    try:
                        li = int(g) - 1
                    except Exception:
                        continue
                    if 0 <= li < len(indices):
                        gi = indices[li] + 1
                        if gi not in gs:
                            gs.append(gi)
                if gs:
                    cl2 = dict(cl)
                    cl2["groups"] = gs
                    parsed_global.append(cl2)
            mixed_out = {}
            if allow_mixed:
                mixed_parsed = parse_mixed_groups(
                    obj, len(indices), [len(s) for s in sub_samples])
                for li, out_ords in mixed_parsed.items():
                    if not (0 <= li < len(indices)):
                        continue
                    ss = sub_samples[li]
                    out_ids = [ss[j]["id"] for j in out_ords if 0 <= j < len(ss)]
                    keep_ids = [o["id"] for j, o in enumerate(ss) if j not in out_ords]
                    if out_ids:
                        mixed_out[indices[li]] = {
                            "outlier_ids": out_ids, "keep_ids": keep_ids}
            return parsed_global, mixed_out

        retry_mode = ""
        try:
            parsed, mixed = _call_subset(list(range(len(cands))), sample_limits)
            err = ""
        except Exception as ex:
            err = str(ex)[:160]
            parsed, mixed = [], {}
            low = err.lower()
            audit_fail = (_is_content_audit_error(ex) or "inspection" in low
                          or "inappropriate" in low or "审核" in err)
            if audit_fail:
                # 1) 每组仅传代表图重试；2) 拆小批次；3) 单候选重试，只让真正失败的候选回退
                try:
                    parsed, mixed = _call_subset(list(range(len(cands))), 1)
                    retry_mode = "rep_only"
                    err = ""
                except Exception as ex2:
                    err = str(ex2)[:160]
                    idxs = list(range(len(cands)))
                    chunks = [idxs[i:i + 4] for i in range(0, len(idxs), 4)]
                    parsed, mixed = [], {}
                    any_ok = False
                    failed = []
                    for ch in chunks:
                        done = False
                        for lim, allow_mixed in ((2, True), (1, False)):
                            try:
                                p2, m2 = _call_subset(ch, lim, allow_mixed=allow_mixed)
                                parsed.extend(p2)
                                mixed.update(m2)
                                done = True
                                any_ok = True
                                break
                            except Exception as ex3:
                                err = str(ex3)[:160]
                        if not done:
                            for ci in ch:
                                try:
                                    p3, m3 = _call_subset([ci], 1, allow_mixed=False)
                                    parsed.extend(p3)
                                    mixed.update(m3)
                                    any_ok = True
                                except Exception:
                                    failed.append(ci)
                    if any_ok:
                        retry_mode = "chunks"
                        if failed:
                            err = "部分候选组审核失败，按属性组回退"
                        else:
                            err = ""
                    else:
                        parsed, mixed = [], {}
                        retry_mode = "chunks_failed"
        return {"cands": cands, "parsed": parsed, "mixed": mixed,
                "error": err, "retry_mode": retry_mode, "cand_error": cand_err}

    used_names = set()
    all_entries = []
    total_cands = 0
    mixed_reviewed = 0
    kind_results = {}
    if buckets:
        kind_results = _run_pool(list(buckets.keys()), _kind_job, w, cancel,
                                 progress, on_log, 5, "按品类合并")
        if cancel.is_set():
            raise _Cancelled()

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
                    on_log("品类「%s」合并调用失败，按属性组回退：%s" % (kind, r["error"]))
            elif not parsed and on_log:
                on_log("品类「%s」返回空结果，按属性组回退" % kind)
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
        if on_log and any(e.get("fallback") for e in entries):
            on_log("品类「%s」部分候选组未获模型归类，已按属性组命名" % kind)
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
                sample_lists = []
                lines = []
                img_no = 1
                for k, idx in enumerate(g):
                    ent = merged[idx]
                    samples = _entry_samples(ent, obs_by_id, samples_per)
                    sample_lists.append(samples)
                    n_imgs = max(1, len(samples))
                    lines.append(_class_prompt_line(k + 1, ent, obs_by_id)
                                 + "；样例图=" + _image_range_label(img_no, n_imgs))
                    img_no += n_imgs
                prompt = build_class_merge_prompt(lines, img_count=max(1, img_no - 1))
                imgs = []
                for samples in sample_lists:
                    if not samples:
                        imgs.append(Image.new("RGB", (64, 64), (128, 128, 128)))
                        continue
                    for s in samples:
                        im = _obs_crop_im(s, img_cache, project_root)
                        imgs.append(_prep_llm_crop(im) if im is not None
                                    else Image.new("RGB", (64, 64), (128, 128, 128)))
                return ask_json(cfg, prompt, imgs)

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

    paper_moved, paper_reviewed = 0, 0
    paper_rebalanced = 0
    if auto_add and final_entries:
        try:
            final_entries, paper_moved, paper_reviewed = _refine_paper_packaging(
                cfg, final_entries, obs_by_id, project_root, img_cache, ask_json,
                on_log=on_log, w=w, cancel=cancel, progress=progress)
        except Exception as ex:
            if on_log:
                on_log("样例图逐框归位跳过：%s" % str(ex)[:120])
        try:
            final_entries, paper_rebalanced = _rebalance_paper_outliers(
                final_entries, obs_by_id, on_log=on_log)
        except Exception as ex:
            if on_log:
                on_log("纸包视觉一致性校正跳过：%s" % str(ex)[:120])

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
    refs = {}
    ref_dir = Path(project_root) / "material_refs" if project_root is not None else None
    if ref_dir is not None:
        ref_dir.mkdir(parents=True, exist_ok=True)
        for e in final_entries:
            name = e["name"]
            members = [obs_by_id[i] for i in (e.get("members") or []) if i in obs_by_id]
            if not members:
                continue
            rep = max(members, key=lambda o: (
                str(o.get("confidence") or "high").lower() == "high",
                float(o.get("sharp") or 0.0), _area(o["box"])))
            dst = ref_dir / (safe_dir_name(name) + ".jpg")
            done = False
            cp = rep.get("crop")
            if cp:
                sp = Path(project_root) / str(cp)
                if sp.exists():
                    try:
                        shutil.copyfile(sp, dst)
                        done = True
                    except Exception:
                        done = False
            if not done:
                im = _obs_crop_im(rep, img_cache, project_root)
                if im is not None:
                    try:
                        im.save(dst, quality=88)
                        done = True
                    except Exception:
                        done = False
            if done:
                refs[name] = str(dst.relative_to(Path(project_root))).replace("\\", "/")
        if on_log:
            on_log("物料参考图：%d 类已存图" % len(refs))
    if progress is not None:
        progress["done"] = 2

    # 界面兼容的 tracks：只按最终类别把候选组整理成分组展示，不参与任何判断
    tracks_out = []
    review = []
    tid = 0
    for e in final_entries:
        name = e["name"]
        for gids in (e.get("cand_members") or ([e["members"]] if e.get("members") else [])):
            objs = [obs_by_id[i] for i in gids if i in obs_by_id]
            if not objs:
                continue
            objs.sort(key=lambda o: (o["fi"], o["box"][0], o["box"][1]))
            tid += 1
            members = [{"frame": o["frame"], "box": list(o["box"]),
                        "confidence": o.get("confidence", "high")} for o in objs]
            picked, seen_frames = [], set()
            for o in sorted(objs, key=lambda o: (
                    str(o.get("confidence") or "high").lower() == "high",
                    float(o.get("sharp") or 0.0), _area(o["box"])), reverse=True):
                if len(picked) >= 3:
                    break
                if o["frame"] in seen_frames:
                    continue
                picked.append(o)
                seen_frames.add(o["frame"])
            if not picked:
                picked = objs[:1]
            views = [{"frame": o["frame"], "box": list(o["box"]),
                      "crop": o.get("crop")} for o in picked]
            tracks_out.append({"track_id": tid, "class": name, "members": members,
                               "views": views, "review": [], "links": []})

    # 小样本类按类聚合为一条复核轨迹（不再每框一条）
    for te in tiny_entries:
        objs = [obs_by_id[i] for i in (te.get("members") or []) if i in obs_by_id]
        if not objs:
            continue
        objs.sort(key=lambda o: (o["fi"], o["box"][0], o["box"][1]))
        tid += 1
        members = [{"frame": o["frame"], "box": list(o["box"]),
                    "confidence": o.get("confidence", "high")} for o in objs]
        picked, seen_frames = [], set()
        for o in sorted(objs, key=lambda o: (
                str(o.get("confidence") or "high").lower() == "high",
                float(o.get("sharp") or 0.0), _area(o["box"])), reverse=True):
            if len(picked) >= 3:
                break
            if o["frame"] in seen_frames:
                continue
            picked.append(o)
            seen_frames.add(o["frame"])
        if not picked:
            picked = objs[:1]
        views = [{"frame": o["frame"], "box": list(o["box"]),
                  "crop": o.get("crop")} for o in picked]
        reasons = [te["reason"]]
        tracks_out.append({"track_id": tid, "class": None, "members": members,
                           "views": views, "review": reasons, "links": []})
        review.append({"track_id": tid, "kind": "track", "reasons": reasons, "views": views})

    unresolved = tiny_unresolved
    for o in obs:
        if o.get("class") or o.get("suppressed") or o.get("review_handled"):
            continue
        unresolved += 1
        tid += 1
        reasons = list(dict.fromkeys(o.get("review") or ["品类无法判定（修复失败）"]))
        v = [{"frame": o["frame"], "box": list(o["box"]), "crop": o.get("crop")}]
        tracks_out.append({
            "track_id": tid, "class": None,
            "members": [{"frame": o["frame"], "box": list(o["box"]),
                         "confidence": o.get("confidence", "high")}],
            "views": v, "review": reasons, "links": []})
        review.append({"track_id": tid, "kind": "track", "reasons": reasons, "views": v})

    failed_frames = [rel[p] for p in images if p in failed]
    for nm in failed_frames:
        review.append({"track_id": None, "kind": "failed_frame", "frame": nm,
                       "reasons": ["找框失败，需人工补标"], "views": []})
    for oi in onto_issues:
        review.append({"track_id": None, "kind": "ontology", "name": oi["name"],
                       "reasons": oi["issues"], "views": []})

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
        "paper_reassigned": paper_moved,
        "paper_reviewed": paper_reviewed,
        "paper_rebalanced": paper_rebalanced,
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
        "keyframes": [],
        "kinds": kinds_final,
        "kinds_new": list(final_kinds_new),
        "hierarchy": build_hierarchy(final_names, meta_out, kinds_final),
    }
