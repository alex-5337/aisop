"""大模型标注流程 v2（找框即写属性+切图 · 词典闭集定类 方案）。

主线：全帧只读一次找框 + 本质属性初判 + 切图存档（无类别名）→ 相邻帧几何短轨
→ 缺口定向补查 → 最佳视角+候选描述 → 全项目词典 → 逐轨迹闭集定类
→ 人工抽检（只处理低置信/未定类/本体校验）。同类一致性由词典归并与闭集定类保证，
不做 ReID/大模型仲裁身份合并。

本模块不依赖 Tk，也不直接写数据库；由界面层批量标注入口（trainer_ui/mixins/ai_mixin.py）调用并负责落库。
"""

from __future__ import annotations

import shutil
import time

from PIL import Image
from pathlib import Path
from .. import llm as _llm
from ..config import MAX_WORKERS, ONTOLOGY_FIELDS, ONTOLOGY_KIND_PRESETS
from ..llm import _crop_rect, _iou, _padded_rect, extract_json, image_data_url, llm_chat
from ..paths import safe_dir_name

from .prompts import (
    V2_SYSTEM,
    GEOM_GAP_FRAMES,
    MAX_VIEWS,
    ZOOM_MAX_ROUNDS,
    MAX_GAP_CHECKS,
    DETECT_PROMPT,
    build_detect_prompt,
    DETECT_MISS_PROMPT,
    DESCRIBE_PROMPT,
    LEXICON_PROMPT,
    CLASSIFY_PROMPT,
    CLASS_CONFIRM_PROMPT,
    GAP_CHECK_PROMPT,
    pipeline_signature_v2,
)
from .geometry import (
    _norm_xywh_from_xyxy,
    _parse_detections,
    _draw_detect_boxes,
    _v2_detect_sig,
    _bbox_center,
    _bbox_area,
    _geom_score,
    _predict_box,
    _hungarian_pairs,
    build_geometry_tracklets,
    _median_area,
    _track_initial_meta,
    _group_sequences,
    _safe_rel,
    _run_pool,
)
from .imaging import (
    _IMG_CACHE_CAP,
    _open_image,
    _member_crop,
    select_views,
    _view_images,
    _save_frame_crops,
    archive_manual_crops,
)
from .dictionary import (
    _definition_of,
    _candidate_line,
    ONTOLOGY_ACCIDENTAL_WORDS,
    ONTOLOGY_LABEL_CONTENT_WORDS,
    validate_ontology,
    normalize_kind,
    build_hierarchy,
    propose_new_kinds,
)
from .postprocess import (
    canonical_class_name,
    filter_scene_boxes,
    is_compound_class_name,
    postprocess_v2_result,
    split_tracks_on_jumps,
)

def _is_content_audit_error(err):
    s = str(err).lower()
    return "data_inspection_failed" in s or "inappropriate content" in s


def _ask_json(cfg, prompt, images, timeout=120, temperature=None):
    """发多图问答并解析 JSON；格式错/内容审核误判会重发（最多各 3 轮）。"""
    content = []
    for im in images:
        url, _ = image_data_url(im, max_side=1280)
        content.append({"type": "image_url", "image_url": {"url": url}})
    content.append({"type": "text", "text": prompt})
    msgs = [{"role": "system", "content": V2_SYSTEM},
            {"role": "user", "content": content}]
    last_err = None
    parse_attempts = 0
    audit_retries = 0
    while parse_attempts < 3:
        try:
            text = llm_chat(cfg, msgs, timeout=timeout, temperature=temperature)
        except Exception as e:
            # 云服务图片内容审核偶发误判：等待后原样再次提交，不能一次 400 就当失败。
            if _is_content_audit_error(e) and audit_retries < 2:
                audit_retries += 1
                time.sleep(1.5 * audit_retries)
                continue
            if _is_content_audit_error(e):
                raise RuntimeError("内容审核连续拒绝（已重试 %d 次）：%s"
                                   % (audit_retries, str(e))) from e
            raise
        try:
            return extract_json(text)
        except Exception as e:
            last_err = e
            parse_attempts += 1
            if parse_attempts >= 3:
                break
            msgs = msgs + [
                {"role": "assistant", "content": str(text)[:4000]},
                {"role": "user", "content": "上一条回复不是合法 JSON（%s）。请完整重发同一问题的答案，"
                                            "只输出合法 JSON，不要 Markdown、不要解释。" % str(e)[:120]},
            ]
    raise last_err


def _detect_frame_once(cfg, path, prompt=None):
    with Image.open(path) as src:
        im = src.convert("RGB")
    obj = _ask_json(cfg, prompt or DETECT_PROMPT, [im])
    dets = filter_scene_boxes(_parse_detections(obj, im.width, im.height))
    # 二次补漏：画上一遍的框问遗漏，交叉去重后合并；补漏失败保留一遍结果。
    try:
        obj2 = _ask_json(cfg, DETECT_MISS_PROMPT, [_draw_detect_boxes(im.copy(), dets)])
        for d in filter_scene_boxes(_parse_detections(obj2, im.width, im.height)):
            if not any(_iou(d["box"], k["box"]) >= 0.6 for k in dets):
                dets.append(d)
    except Exception:
        pass
    return dets


def _gap_check(cfg, frame_path, views, im_target=None):
    """缺口帧定向补查：给参考裁剪 + 缺口原图，问该物体是否可见/框在哪。"""
    if im_target is None:
        im_target = Image.open(frame_path).convert("RGB")
    ims = list(views) + [im_target]
    obj = _ask_json(cfg, GAP_CHECK_PROMPT.replace("{nr}", str(len(views))), ims)
    if isinstance(obj, list):  # 模型偶发返回数组：取首个 dict 元素，其余视为不可见
        obj = obj[0] if obj and isinstance(obj[0], dict) else {}
    if not isinstance(obj, dict) or not obj.get("present"):
        return None
    raw = obj.get("box") or obj.get("bbox")
    box = _norm_xywh_from_xyxy(raw, im_target.width, im_target.height) if raw else None
    if not box:
        return None
    conf = str(obj.get("confidence") or "high").lower()
    if conf not in ("high", "medium", "mid", "normal"):
        return None
    return {"box": box, "confidence": "high"}


def _describe_candidate(cfg, views, prompt=None):
    obj = _ask_json(cfg, prompt or DESCRIBE_PROMPT, views)
    usable = bool(obj.get("usable", True))
    name = str(obj.get("name") or "").strip()
    if not name:
        # usable=false 或没给出名字：保留“非标注目标/不可用”判定供上层剔除并复核，不再无声跳过。
        return {"name": "", "desc": "", "meta": {}, "distinguish": "", "usable": False}
    meta = obj.get("meta") if isinstance(obj.get("meta"), dict) else {}
    return {"name": name, "desc": str(obj.get("desc") or "")[:500],
            "meta": {k: str(meta.get(k, "") or "").strip() for k in ONTOLOGY_FIELDS},
            "distinguish": str(obj.get("distinguish") or "")[:500],
            "usable": usable}


def build_dictionary(cfg, candidates, existing_names=None, existing_desc=None,
                     existing_meta=None, auto_add=True, on_log=None):
    """把候选名归并成规范词典。返回 (names, desc, meta, aliases, defs)。
    existing_names 顺序保持在最前（不破坏既有标签索引）。auto_add=False 时只用现有清单。
    """
    existing_names = list(dict.fromkeys([str(x).strip() for x in (existing_names or []) if str(x).strip()]))
    existing_desc = dict(existing_desc or {})
    existing_meta = dict(existing_meta or {})
    candidate_names = []
    for c in candidates:
        n = str(c.get("name") or "").strip()
        if n and n not in candidate_names:
            candidate_names.append(n)
    if not auto_add or not candidate_names:
        names = list(existing_names)
        desc = {n: str(existing_desc.get(n, "") or "") for n in names}
        meta = {n: dict(existing_meta.get(n) or {}) for n in names if existing_meta.get(n)}
        defs = [{"name": n, "definition": _definition_of(desc.get(n, ""), meta.get(n)),
                 "aliases": [], "confusing": ""} for n in names]
        return names, desc, meta, {n: n for n in names}, defs

    payload = []
    seen = set()
    for c in candidates:
        n = str(c.get("name") or "").strip()
        if not n or n in seen:
            continue
        seen.add(n)
        payload.append(_candidate_line(c))
    lines = list(payload)
    if existing_names:
        lines.append("已有类别（可按规则合并、改名或删除）：")
        for n in existing_names:
            d = _definition_of(existing_desc.get(n, ""), existing_meta.get(n))
            lines.append("- " + n + ("：" + d if d else ""))
    prompt = LEXICON_PROMPT + "\n\n" + "\n".join(lines)
    obj = _ask_json(cfg, prompt, [])
    classes = obj.get("classes") if isinstance(obj, dict) else None
    if not isinstance(classes, list):
        classes = []
    by_name = {}
    for cl in classes:
        if not isinstance(cl, dict):
            continue
        nm = str(cl.get("name") or "").strip()
        if not nm:
            continue
        aliases = [str(a).strip() for a in (cl.get("aliases") or []) if str(a).strip()]
        by_name[nm] = {"name": nm, "definition": str(cl.get("definition") or "")[:1000],
                       "aliases": aliases, "confusing": str(cl.get("confusing") or "")[:500]}
    final_defs = []
    used = set()
    llm_alias_owner = {}
    for _nm, _cl in by_name.items():
        for a in _cl.get("aliases", []):
            llm_alias_owner.setdefault(a, _nm)
    merged_existing = {}
    for n in existing_names:
        if n in by_name:
            d = by_name[n]
        elif n in llm_alias_owner and llm_alias_owner[n] != n:
            # 词典按新规则把已有类合并进另一个规范名：不重建旧名，保留别名映射
            merged_existing[n] = llm_alias_owner[n]
            continue
        else:
            d = {"name": n, "definition": _definition_of(
                existing_desc.get(n, ""), existing_meta.get(n)), "aliases": [], "confusing": ""}
        if not d.get("definition"):
            d["definition"] = _definition_of(existing_desc.get(n, ""), existing_meta.get(n))
        final_defs.append(d); used.add(n)
    for nm, cl in by_name.items():
        if nm not in used:
            final_defs.append(cl); used.add(nm)
    names = [d["name"] for d in final_defs]
    name_set = set(names)
    alias_to_canon = {}
    for d in final_defs:
        alias_to_canon.setdefault(d["name"], d["name"])
        for a in d.get("aliases", []):
            if a and a not in name_set:
                alias_to_canon[a] = d["name"]
    for old, new in merged_existing.items():
        if new in name_set:
            alias_to_canon[old] = new
    for c in candidates:
        n = str(c.get("name") or "").strip()
        if n and n not in alias_to_canon and n not in name_set:
            final_defs.append({"name": n, "definition": _definition_of(
                c.get("desc", ""), c.get("meta"), c.get("distinguish", "")),
                "aliases": [], "confusing": ""})
            names.append(n); name_set.add(n); alias_to_canon[n] = n
            if on_log:
                on_log("词典提示词未覆盖候选名，按候选名补入：" + n)
    desc = {}; meta = {}
    for d in final_defs:
        nm = d["name"]
        c = next((x for x in candidates if x.get("name") == nm), None)
        merged_from = [old for old, new in merged_existing.items() if new == nm]
        ex_desc = existing_desc.get(nm) or next(
            (existing_desc.get(old) for old in merged_from if existing_desc.get(old)), "")
        ex_meta = dict(existing_meta.get(nm) or {})
        for old in merged_from:
            for k, v in (existing_meta.get(old) or {}).items():
                if v and not ex_meta.get(k):
                    ex_meta[k] = v
        desc[nm] = ex_desc or (c or {}).get("desc", "")
        meta[nm] = ex_meta or dict((c or {}).get("meta") or {})
    return names, desc, meta, alias_to_canon, final_defs


def _classify_track(cfg, views, final_defs, class_names):
    """闭集分类一条轨迹 → {"class": name or "", "confidence": ...}。"""
    lines = []
    for d in final_defs:
        lines.append("- " + d["name"] + ("：" + d.get("definition", "") if d.get("definition") else ""))
    prompt = CLASSIFY_PROMPT + "\n\n" + "\n".join(lines)
    obj = _ask_json(cfg, prompt, views)
    cls = str(obj.get("class") or "").strip()
    if cls in class_names:
        return {"class": cls, "confidence": str(obj.get("confidence") or "high").lower(),
                "reason": str(obj.get("reason") or "")[:200]}
    return {"class": "", "confidence": "low", "reason": str(obj.get("reason") or "")[:200]}


def annotate_v2(cfg, images, project_root=None, display_name=None,
                existing_classes=None, existing_desc=None, existing_meta=None,
                auto_add=True, workers=None, cancel=None, on_log=None,
                cache=None, pid=None, progress=None, kinds=None):
    """执行大模型标注流程 v2，返回 manifest（含 tracks / dictionary / review / feedback）。

    对所有传入 images 做“每帧一次找框”；调用方决定最终写哪些帧。
    cache 是 ProjectStore（用 inv_cache_* 做找框缓存），可为 None。
    kinds 为本项目品类词表（默认预设）；词表未覆盖的类自动提案新词并收录（有 cache/pid 时落库）。
    """
    kinds = list(kinds) if kinds else list(ONTOLOGY_KIND_PRESETS)
    images = [Path(p) for p in images]
    if not images:
        return {"names": list(existing_classes or []), "desc": {}, "meta": {}, "aliases": {},
                "v2": True, "frames": {}, "tracks": [], "dictionary": [], "review": [],
                "stats": {}, "keyframes": [],
                "kinds": kinds, "kinds_new": [],
                "hierarchy": build_hierarchy(existing_classes or [], existing_meta or {}, kinds)}
    if progress is not None:
        progress.clear()
        progress.update({"stage": "detect", "label": "找框", "done": 0, "total": len(images)})
    display_name = display_name or (lambda p: Path(p).name)
    w = max(1, min(MAX_WORKERS, int(workers or cfg.get("workers") or 32)))
    cancel = cancel or _NeverCancel()
    seqs = _group_sequences(images, project_root)
    rel = {p: _safe_rel(display_name, p) for p in images}
    detect_prompt = build_detect_prompt(existing_classes, auto_add, existing_desc, kinds)
    img_cache = {}

    # ---------------- 1) 全帧找框（每帧只调用一次） ----------------
    dets = {}
    pend = []
    failed = set()
    for p in images:
        dets[p] = []
        if cache is not None and pid:
            try:
                sig = _v2_detect_sig(p, cfg, detect_prompt)
                hit = cache.inv_cache_get(pid, "v2detect:" + rel[p], sig)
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
            return _detect_frame_once(cfg, p, detect_prompt)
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
                        sig = _v2_detect_sig(p, cfg, detect_prompt)
                        cache.inv_cache_put(pid, "v2detect:" + rel[p], sig, [], {}, {"boxes": dets[p]})
                    except Exception:
                        pass
        if cancel.is_set():
            raise _Cancelled()
    detect_calls = len(pend)

    # 切图存档前置到框框环节：检测框即裁即存，后续轨迹/描述/定类直接复用存档裁剪
    crop_frames = [p for p in images if dets[p]] if project_root is not None else []
    if crop_frames:
        if progress is not None:
            progress.update({"stage": "crop", "label": "切图存档", "done": 0,
                             "total": len(crop_frames)})
        if on_log:
            on_log("切图存档：%d 帧检测框…" % len(crop_frames))

        def _crop_job(p):
            _save_frame_crops(p, rel[p], dets[p], project_root, img_cache)
        _run_pool(crop_frames, _crop_job, w, cancel, progress, on_log, 10, "切图存档")
        if cancel.is_set():
            raise _Cancelled()

    # ---------------- 2) 几何短轨 + 全局 track_id ----------------
    if progress is not None:
        progress.update({"stage": "track", "label": "几何短轨", "done": 0,
                         "total": max(1, len(seqs))})
    all_tracks = []
    for si, seq in enumerate(seqs):
        fds = [dets[p] for p in seq]
        tks = build_geometry_tracklets(fds)
        for tr in tks:
            tr["seq"] = seq
        all_tracks.extend(tks)
        if progress is not None:
            progress["done"] = si + 1
    before_split = len(all_tracks)
    all_tracks = split_tracks_on_jumps(all_tracks)
    for ti, tr in enumerate(all_tracks):
        tr["track_id"] = ti + 1
        tr["review"] = list(tr.get("review") or [])
    # 找框失败帧记入复核（不再静默丢数据）
    failed_frames = [rel[p] for p in images if p in failed]
    if on_log:
        on_log("几何短轨：%d 条（跳变拆分 %d 条，找框失败 %d 帧）" % (
            len(all_tracks), len(all_tracks) - before_split, len(failed)))
    if cancel.is_set():
        raise _Cancelled()

    # 短轨即轨迹：同物异名/跨片段 identity 交给词典归并 + 闭集定类保证，不做 ReID/仲裁合并
    if on_log:
        on_log("轨迹：%d 条短轨（同类一致性由词典与闭集定类保证）" % len(all_tracks))
    if cancel.is_set():
        raise _Cancelled()

    # ---------------- 4) 缺口定向补查（并发 + 预算上限 + 进度日志） ----------------
    # 预收集所有缺口任务：轨内缺帧 + 相邻未合并短轨间缺帧（用前轨参考视图，身份已由参考确认）。
    if on_log:
        on_log("缺口定向补查：扫描轨内/轨间缺口帧…")
    gap_jobs = []  # (tr, fi, views, seq)
    for tr in all_tracks:
        seq = tr["seq"]
        seen = {m["fi"] for m in tr["members"]}
        missing = [i for i in range(tr["start"] + 1, tr["end"]) if i not in seen]
        if missing:
            views = _view_images(seq, select_views(seq, tr, img_cache=img_cache,
                                                   crop_root=project_root),
                                 img_cache, project_root)
            if views:
                for fi in missing:
                    gap_jobs.append((tr, fi, views, seq))
    for seq in seqs:
        seq_tracks = sorted([t for t in all_tracks if t["seq"] is seq],
                            key=lambda t: (t["start"], t["end"]))
        for a, b in zip(seq_tracks, seq_tracks[1:]):
            if b["start"] <= a["end"] + 1:
                continue
            if min(_median_area(a), _median_area(b)) / max(_median_area(a), _median_area(b)) < 0.2:
                continue
            seq_views = _view_images(seq, select_views(seq, a, img_cache=img_cache,
                                                       crop_root=project_root),
                                     img_cache, project_root)
            if not seq_views:
                continue
            for fi in range(a["end"] + 1, b["start"]):
                gap_jobs.append((a, fi, seq_views, seq))
    if len(gap_jobs) > MAX_GAP_CHECKS:
        if on_log:
            on_log("缺口补查 %d 帧超预算，仅查前 %d 帧" % (len(gap_jobs), MAX_GAP_CHECKS))
        gap_jobs = gap_jobs[:MAX_GAP_CHECKS]
    elif on_log:
        on_log("缺口补查：%d 帧" % len(gap_jobs))
    gap_checks = len(gap_jobs)
    if progress is not None:
        progress.update({"stage": "gap", "label": "缺口补查", "done": 0,
                         "total": max(1, gap_checks)})

    def _gap_job(j):
        tr, fi, views, seq = gap_jobs[j]
        return _gap_check(cfg, seq[fi], views)
    gap_res = _run_pool(list(range(gap_checks)), _gap_job, w, cancel,
                        progress, on_log, 10, "缺口补查")
    gap_filled = 0
    for j, r in gap_res.items():
        tr, fi, views, seq = gap_jobs[j]
        if isinstance(r, Exception):
            if on_log:
                on_log("缺口补查失败 %s：%s" % (rel[seq[fi]], str(r)[:160]))
            continue
        if r:
            tr["members"].append({"fi": fi, "box": list(r["box"]),
                                  "confidence": r.get("confidence", "high"),
                                  "gap_check": True})
            gap_filled += 1
    for tr in all_tracks:
        tr["members"].sort(key=lambda m: m["fi"])
        if tr["members"]:
            tr["end"] = tr["members"][-1]["fi"]
            tr["last_t"] = tr["members"][-1]["fi"]
            tr["last_box"] = list(tr["members"][-1]["box"])
    if on_log:
        on_log("缺口定向补查：检查 %d 帧，补回 %d 个框" % (gap_checks, gap_filled))
    if cancel.is_set():
        raise _Cancelled()

    # ---------------- 5) 最佳视角 + 候选描述 ----------------
    if progress is not None:
        progress.update({"stage": "describe", "label": "候选描述", "done": 0,
                         "total": max(1, len(all_tracks))})
    if on_log:
        on_log("候选描述：%d 条轨迹，选最佳视角并描述…" % len(all_tracks))
    view_specs = {}
    crop_dir = Path(project_root) / "crops" if project_root is not None else None
    if crop_dir is not None:
        crop_dir.mkdir(parents=True, exist_ok=True)
    for ti, tr in enumerate(all_tracks):
        vs = select_views(tr["seq"], tr, img_cache=img_cache, crop_root=project_root)
        view_specs[ti] = vs
        tr["views"] = [{"frame": rel[tr["seq"][v["fi"]]], "box": v["box"]} for v in vs]
        # 视角存档：优先引用框框环节已存的裁剪；缺口补查等无存档的框才现裁补存
        if crop_dir is not None:
            for k, v in enumerate(vs):
                src = v.get("crop")
                if src and (Path(project_root) / src).exists():
                    tr["views"][k]["crop"] = src
                    continue
                try:
                    im = _open_image(tr["seq"][v["fi"]], img_cache)
                    if im is None:
                        continue
                    cp = crop_dir / ("t%d_v%d.jpg" % (tr["track_id"], k))
                    _crop_rect(im, _padded_rect(v["box"], 0.05)).save(cp, quality=88)
                    tr["views"][k]["crop"] = str(cp.relative_to(Path(project_root)))
                except Exception:
                    continue
    candidates = []
    describes = {}
    describe_prompt = (DESCRIBE_PROMPT
                       + "\n本项目当前品类词表（kind 优先从中选，都不属于才自判 2~4 字新词）："
                       + "、".join(kinds))

    def _desc_job(i):
        tr = all_tracks[i]
        init = _track_initial_meta(tr)
        prompt = describe_prompt
        if init:
            prompt += ("\n找框阶段初判属性（仅供参考，以本次精看为准，可修正）："
                       + "；".join("%s：%s" % (k, v) for k, v in init.items()))

        def _fill(r):
            # 精看留空的属性用找框初判回填（精看优先，初判补缺）
            if init and r.get("usable", True) and r.get("name"):
                for k in ONTOLOGY_FIELDS:
                    if not r["meta"].get(k) and init.get(k):
                        r["meta"][k] = init[k]
            return r

        ims = _view_images(tr["seq"], view_specs[i], img_cache, project_root)
        r = _fill(_describe_candidate(cfg, ims, prompt))
        if r.get("usable", True) and r.get("name"):
            return r
        # 多视图合判可能被个别坏视图拖成非目标：逐视图兜底，任一视图认定即采纳。
        for im in ims:
            r1 = _describe_candidate(cfg, [im], prompt)
            if r1.get("usable", True) and r1.get("name"):
                r1["rescued"] = True
                return _fill(r1)
        return r
    desc_res = _run_pool(list(range(len(all_tracks))), _desc_job, w, cancel,
                         progress, on_log, 10, "候选描述")
    for i in range(len(all_tracks)):
        r = desc_res.get(i)
        if isinstance(r, Exception):
            if on_log:
                on_log("候选描述失败（轨迹 %d）：%s" % (i + 1, str(r)[:160]))
            all_tracks[i]["review"].append("候选描述失败")
            continue
        if r is None:
            continue
        describes[i] = r
        if not r.get("usable", True) or not r.get("name"):
            all_tracks[i]["review"].append("描述判定为非标注目标")
        else:
            if r.get("rescued"):
                all_tracks[i]["review"].append("多视图描述不一致，按单视图采纳")
            candidates.append(r)
    if cancel.is_set():
        raise _Cancelled()
    unusable = {i for i, d in describes.items() if not d.get("usable", True) or not d.get("name")}

    # ---------------- 6) 词典 ----------------
    if progress is not None:
        progress.update({"stage": "dictionary", "label": "词典", "done": 0, "total": 1})
    if on_log:
        on_log("词典整编：候选 %d 个 + 已有 %d 类，调用大模型…" % (
            len(candidates), len(existing_classes or [])))
    class_names, cdesc, cmeta, alias_map, final_defs = build_dictionary(
        cfg, candidates, existing_classes or [], existing_desc or {}, existing_meta or {},
        auto_add=auto_add, on_log=on_log)
    name_set = set(class_names)
    if on_log:
        on_log("词典：%d 类（候选 %d 个）" % (len(class_names), len(candidates)))
    # 词表未覆盖 → 自主判定新品类词并收录（确定性规则；有项目库时落库供后续复用）
    new_kinds = propose_new_kinds(class_names, cmeta, kinds)
    if new_kinds:
        if cache is not None and pid:
            for k in new_kinds:
                try:
                    cache.kind_vocab_add(pid, k)
                except Exception:
                    pass
        kinds = kinds + new_kinds
        if on_log:
            on_log("品类词表新增：%s" % "、".join(new_kinds))
    onto_issues = validate_ontology(class_names, cdesc, cmeta, existing_classes or [], kinds)
    if on_log and onto_issues:
        on_log("本体校验：%d 个新增类有问题，记复核（不自动改名）" % len(onto_issues))

    # ---------------- 7) 逐轨迹闭集定类 ----------------
    if progress is not None:
        progress.update({"stage": "classify", "label": "轨迹定类", "done": 0,
                         "total": max(1, len(all_tracks))})
    if on_log:
        on_log("轨迹定类：%d 条轨迹（闭集词典 %d 类）…" % (len(all_tracks), len(class_names)))

    def _class_job(i):
        if i in unusable:
            return {"class": "", "confidence": "low", "reason": "描述判定为非标注目标"}
        tr = all_tracks[i]
        ims = _view_images(tr["seq"], view_specs[i], img_cache, project_root)
        return _classify_track(cfg, ims, final_defs, name_set)
    cls_res = _run_pool(list(range(len(all_tracks))), _class_job, w, cancel,
                        progress, on_log, 10, "轨迹定类")
    cls_out = {}
    for i in range(len(all_tracks)):
        r = cls_res.get(i)
        if isinstance(r, Exception):
            r = {"class": "", "confidence": "low", "reason": "分类失败: " + str(r)[:120]}
        cls_out[i] = r or {}
    if cancel.is_set():
        raise _Cancelled()

    # ---------------- 7.5) 物料参考图 + 视觉复核 ----------------
    # 每类选一条最可信轨迹（高置信 > 非单视图兜底 > 有存图）的最佳视图作为参考图存入物料清单。
    refs = {}
    ref_dir = Path(project_root) / "material_refs" if project_root is not None else None
    # 有效类（与下方复核循环同逻辑：闭集命中，否则候选名别名兜底）
    eff_class, fallback = {}, set()
    for i, tr in enumerate(all_tracks):
        if i in unusable:
            continue
        cls = (cls_out.get(i) or {}).get("class") or ""
        if not cls:
            cand = describes.get(i)
            if cand:
                cls = alias_map.get(cand["name"], "") or ""
            if cls:
                fallback.add(i)
        if cls in name_set:
            eff_class[i] = cls
    if ref_dir is not None:
        ref_dir.mkdir(parents=True, exist_ok=True)
        by_class = {}
        for i, tr in enumerate(all_tracks):
            c = eff_class.get(i)
            if not c or not tr.get("views"):
                continue
            r = cls_out.get(i) or {}
            key = (str(r.get("confidence") or "").lower() == "high",
                   not (describes.get(i) or {}).get("rescued"),
                   bool(tr["views"][0].get("crop")))
            if c not in by_class or key > by_class[c][0]:
                by_class[c] = (key, i)
        for c, (_k, i) in by_class.items():
            src = all_tracks[i]["views"][0].get("crop")
            if not src:
                continue
            srcp = Path(project_root) / src
            if not srcp.exists():
                continue
            dst = ref_dir / (safe_dir_name(c) + ".jpg")
            shutil.copyfile(srcp, dst)
            refs[c] = str(dst.relative_to(Path(project_root)))
        if on_log:
            on_log("物料参考图：%d 类已存图" % len(refs))

    # 低置信/兜底/单视图采纳的定类 → 用参考图做同类视觉复核（图像证据）
    confirm_jobs = []
    if ref_dir is not None:
        for i, tr in enumerate(all_tracks):
            c = eff_class.get(i)
            if not c or c not in refs or not tr.get("views"):
                continue
            r = cls_out.get(i) or {}
            if (str(r.get("confidence") or "").lower() == "low"
                    or (describes.get(i) or {}).get("rescued")
                    or i in fallback):
                confirm_jobs.append(i)
    if confirm_jobs:
        if on_log:
            on_log("视觉复核：%d 条低置信/兜底轨迹，用物料参考图确认同类…" % len(confirm_jobs))

        def _confirm_job(i):
            tr = all_tracks[i]
            cname = eff_class[i]
            with Image.open(Path(project_root) / refs[cname]) as src:
                ref_im = src.convert("RGB")
            ims = _view_images(tr["seq"], view_specs[i], img_cache, project_root)
            if not ims:
                return {"same_kind": True, "reason": "无视图"}
            return _ask_json(cfg, CLASS_CONFIRM_PROMPT.replace("{name}", cname),
                             [ims[0], ref_im])
        conf_res = _run_pool(confirm_jobs, _confirm_job, w, cancel,
                             None, on_log, 10, "视觉复核")
        for i in confirm_jobs:
            r = conf_res.get(i)
            if isinstance(r, Exception) or not isinstance(r, dict):
                continue
            if not r.get("same_kind", True):
                all_tracks[i]["review"].append("视觉复核与参考图不符")
        if cancel.is_set():
            raise _Cancelled()

    # ---------------- 7.6) zoom 精看回接（v1 能力）：低置信/兜底轨迹自主放大读标 ----------------
    # 复用 v1 的 zoom_region ReAct：模型自己决定放大哪块/几次（≤ZOOM_MAX_ROUNDS），
    # 读出的标签文字多视图投票（冲突留空），一致改判才改类；高置信轨迹不启用。
    zoom_jobs = []
    for i, tr in enumerate(all_tracks):
        c = eff_class.get(i)
        if not c or not tr.get("views"):
            continue
        r = cls_out.get(i) or {}
        if (str(r.get("confidence") or "").lower() == "low"
                or (describes.get(i) or {}).get("rescued")
                or i in fallback):
            zoom_jobs.append(i)
    zoom_labels = {}
    zoom_err = {}
    if zoom_jobs:
        if on_log:
            on_log("zoom 精看：%d 条低置信/兜底轨迹，自主放大读标（每视图≤%d 轮）…"
                   % (len(zoom_jobs), ZOOM_MAX_ROUNDS))

        def _zoom_job(i):
            tr = all_tracks[i]
            reads = []
            for v in view_specs[i][:2]:
                im = _open_image(tr["seq"][v["fi"]], img_cache)
                if im is None:
                    continue
                try:
                    res = _llm._focus_one(cfg, im, _padded_rect(v["box"], 0.05),
                                          aspect=v["box"][2] / max(v["box"][3], 1e-6),
                                          retries=1, max_zooms=ZOOM_MAX_ROUNDS)
                except Exception as e:
                    zoom_err[i] = str(e)[:120]
                    continue
                cand = str(res.get("name") or "").strip()
                cls = cand if cand in name_set else (alias_map.get(cand) or "")
                lab = str((res.get("label") or {}).get("text") or "").strip()
                reads.append((cls, lab))
            return reads

        zoom_res = _run_pool(zoom_jobs, _zoom_job, w, cancel, None, on_log, 10, "zoom 精看")
        zoom_labeled = zoom_changed = 0
        for i in zoom_jobs:
            reads = zoom_res.get(i)
            if not isinstance(reads, list) or not reads:
                all_tracks[i]["review"].append("zoom 精看失败：" + zoom_err.get(i, "原因未记录"))
                continue
            labs = [t for _c, t in reads if t]
            lab = labs[0] if labs and len(set(labs)) == 1 else ""
            votes = {}
            for c, _t in reads:
                if c:
                    votes[c] = votes.get(c, 0) + 1
            cur = (cls_out.get(i) or {}).get("class") or ""
            if lab:
                zoom_labels[i] = lab
                zoom_labeled += 1
                all_tracks[i]["review"].append("zoom 读标：" + lab)
            if (votes and cur and len(votes) == 1
                    and next(iter(votes)) != cur):
                cls_out[i] = dict(cls_out.get(i) or {}, **{"class": next(iter(votes))})
                all_tracks[i]["review"].append("zoom 精看改判")
                zoom_changed += 1
        if on_log:
            on_log("zoom 精看完成：读标 %d 条，改判 %d 条" % (zoom_labeled, zoom_changed))
        if cancel.is_set():
            raise _Cancelled()

    review = []
    unresolved = 0
    for i, tr in enumerate(all_tracks):
        if i in unusable:
            tr["class"] = None
            unresolved += 1
            if tr["review"]:
                review.append({"track_id": tr["track_id"], "kind": "unusable",
                               "reasons": list(dict.fromkeys(tr["review"])),
                               "views": tr.get("views", [])})
            continue
        r = cls_out.get(i) or {}
        cls = r.get("class") or ""
        if not cls:
            cand = describes.get(i)
            if cand:
                cls = alias_map.get(cand["name"], "") or ""
            if cls:
                tr["review"].append("闭集定类未命中，按候选名兜底")
        if cls in name_set:
            tr["class"] = cls
        else:
            tr["class"] = None
            unresolved += 1
            tr["review"].append("未定类")
        if str(r.get("confidence") or "").lower() == "low" and tr.get("class"):
            tr["review"].append("低置信")
        if tr["review"]:
            review.append({"track_id": tr["track_id"], "kind": "track",
                           "reasons": list(dict.fromkeys(tr["review"])),
                           "views": tr.get("views", [])})
    # 找框失败帧 → 复核条目
    for nm in failed_frames:
        review.append({"track_id": None, "kind": "failed_frame", "frame": nm,
                       "reasons": ["找框失败，需人工补标"], "views": []})
    # 本体程序化校验问题 → 复核条目（人工决定是否改名/补属性）
    for oi in onto_issues:
        review.append({"track_id": None, "kind": "ontology", "name": oi["name"],
                       "reasons": oi["issues"], "views": []})
    if on_log:
        on_log("轨迹定类完成：%d 条轨迹，待复核 %d 条" % (len(all_tracks), len(review)))

    # ---------------- 8) 收尾输出 ----------------
    frames = {rel[p]: [] for p in images}
    for tr in all_tracks:
        cls = tr.get("class")
        if not cls:
            continue
        for m in tr["members"]:
            nm = rel[tr["seq"][m["fi"]]]
            x, y, ww, hh = m["box"]
            frames[nm].append([cls, x, y, ww, hh])

    desc_out = dict(cdesc)
    # zoom 读标证据写入类定义，物料清单可见（同类只写一次）；
    # 仅在类描述本身有效且该轨迹不是“多视图不一致兜底”时补充，避免坏轨迹污染类定义。
    for i, lab in zoom_labels.items():
        c = (cls_out.get(i) or {}).get("class") or eff_class.get(i)
        tr_i = all_tracks[i] if 0 <= i < len(all_tracks) else {}
        reasons_i = tr_i.get("review") or []
        if (c and lab and desc_out.get(c, "")
                and "标签：" not in desc_out.get(c, "")
                and "多视图描述不一致，按单视图采纳" not in reasons_i):
            desc_out[c] = (desc_out.get(c, "") + "；标签：" + lab).strip("；")
    meta_out = {n: m for n, m in cmeta.items() if m}
    tracks_out = []
    for tr in all_tracks:
        tracks_out.append({
            "track_id": tr["track_id"], "class": tr.get("class"),
            "members": [{"frame": rel[tr["seq"][m["fi"]]], "box": m["box"],
                         "confidence": m.get("confidence", "high")} for m in tr["members"]],
            "views": tr.get("views", []), "review": tr.get("review", []),
            "links": tr.get("links", []),
        })
    stats = {"frames": len(images), "detect_calls": detect_calls,
             "tracks": len(all_tracks),
             "gap_checks": gap_checks, "gap_filled": gap_filled,
             "classes": len(class_names), "unresolved": unresolved, "review": len(review),
             "dropped_unusable": len(unusable), "failed_frames": len(failed_frames)}
    if progress is not None:
        progress.update({"stage": "done", "label": "完成", "done": len(all_tracks),
                         "total": max(1, len(all_tracks))})
    result = {"names": class_names, "desc": desc_out, "meta": meta_out,
              "aliases": alias_map, "dictionary": final_defs, "refs": refs,
              "frames": frames, "tracks": tracks_out, "review": review, "stats": stats,
              "v2": True, "keyframes": [],
              "kinds": kinds, "kinds_new": new_kinds,
              "hierarchy": build_hierarchy(class_names, meta_out, kinds)}
    pre_boxes = sum(len(v) for v in frames.values())
    cleaned = postprocess_v2_result(
        result, project_root=project_root, protected_names=existing_classes or [])
    if on_log:
        st = cleaned.get("stats") or {}
        on_log("质量后处理：框 %d→%d（同帧去重 %d），轨迹 %d→%d（合并 %d/拆分 %d），"
               "词典 %d→%d（清理 %d 类，复合类移除 %d 条轨迹）" % (
                   pre_boxes, sum(len(v) for v in cleaned.get("frames", {}).values()),
                   st.get("dropped_duplicate_boxes", 0),
                   len(tracks_out), st.get("tracks", len(tracks_out)),
                   st.get("merged_tracks", 0), st.get("split_tracks", 0),
                   len(class_names), st.get("classes", len(class_names)),
                   st.get("pruned_classes", 0), st.get("dropped_compound_tracks", 0)))
    return cleaned


class _Cancelled(Exception):
    pass


class _NeverCancel:
    def is_set(self):
        return False

__all__ = [
    "_is_content_audit_error",
    "_ask_json",
    "_detect_frame_once",
    "_gap_check",
    "_describe_candidate",
    "build_dictionary",
    "_classify_track",
    "annotate_v2",
    "_Cancelled",
    "_NeverCancel",
    "V2_SYSTEM",
    "GEOM_GAP_FRAMES",
    "MAX_VIEWS",
    "ZOOM_MAX_ROUNDS",
    "MAX_GAP_CHECKS",
    "DETECT_PROMPT",
    "build_detect_prompt",
    "DETECT_MISS_PROMPT",
    "DESCRIBE_PROMPT",
    "LEXICON_PROMPT",
    "CLASSIFY_PROMPT",
    "CLASS_CONFIRM_PROMPT",
    "GAP_CHECK_PROMPT",
    "pipeline_signature_v2",
    "_norm_xywh_from_xyxy",
    "_parse_detections",
    "_draw_detect_boxes",
    "_v2_detect_sig",
    "_bbox_center",
    "_bbox_area",
    "_geom_score",
    "_predict_box",
    "_hungarian_pairs",
    "build_geometry_tracklets",
    "_median_area",
    "_track_initial_meta",
    "_group_sequences",
    "_safe_rel",
    "_run_pool",
    "_IMG_CACHE_CAP",
    "_open_image",
    "_member_crop",
    "select_views",
    "_view_images",
    "_save_frame_crops",
    "archive_manual_crops",
    "_definition_of",
    "_candidate_line",
    "ONTOLOGY_ACCIDENTAL_WORDS",
    "ONTOLOGY_LABEL_CONTENT_WORDS",
    "validate_ontology",
    "normalize_kind",
    "build_hierarchy",
    "propose_new_kinds",
    "canonical_class_name",
    "is_compound_class_name",
    "filter_scene_boxes",
    "split_tracks_on_jumps",
    "postprocess_v2_result",
]
