"""大模型标注流程 v2（第一轮找框属性+切图 · 轨迹优先命名 方案）。

主线：每帧找框（框 + 本质属性 + 裁剪）→ kind 强制校验与定向 AI 修复
→ 跨帧实例关联画出全部轨迹（含单帧）→ 每条轨迹多视图集合喂大模型量身定制类名/属性/品类
→ 轨迹间同名归并、跨类全局归并 → 把类别写回每个框。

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
    KIND_REPAIR_PROMPT,
    TRACK_NAME_PROMPT,
    CLASS_MERGE_PROMPT,
    RECHECK_BOX_PROMPT,
    build_kind_repair_prompt,
    build_track_name_prompt,
    pipeline_signature_v2,
    wants_thinking,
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
    KIND_INVALID_WORDS,
    KIND_GENERIC_WORDS,
    is_invalid_kind,
    is_valid_new_kind,
    effective_kind_vocab,
    validate_ontology,
    normalize_kind,
    build_hierarchy,
    propose_new_kinds,
    handedness_of,
    label_content_of,
    fine_grained_conflict,
)
from .postprocess import (
    canonical_class_name,
    filter_scene_boxes,
    is_compound_class_name,
    postprocess_v2_result,
    split_tracks_on_jumps,
)
from .detect import _parse_drop_indices

THINKING_TIMEOUT = 240   # 关键阶段开 thinking 后的超时放宽（秒）


def _drop_multi_object_boxes(entries, obs_by_id):
    """暴露给测试/诊断：多物体大框过滤。"""
    from . import pipeline as _pipeline
    return _pipeline._drop_multi_object_boxes(entries, obs_by_id)


def _is_content_audit_error(err):
    s = str(err).lower()
    return "data_inspection_failed" in s or "inappropriate content" in s


def _degrade_msgs(prompt, images, level):
    """按审核重试级别组装多图消息：逐级缩小分辨率，末次转灰度；文本与图片数不变。"""
    max_side = 1280 if level <= 0 else (768 if level == 1 else 512)
    grayscale = level >= 2
    content = []
    for im in images:
        src = im.convert("L").convert("RGB") if grayscale else im
        url, _ = image_data_url(src, max_side=max_side)
        content.append({"type": "image_url", "image_url": {"url": url}})
    content.append({"type": "text", "text": prompt})
    return [{"role": "system", "content": V2_SYSTEM},
            {"role": "user", "content": content}]


def _ask_json(cfg, prompt, images, timeout=120, temperature=None):
    """发多图问答并解析 JSON；格式错/内容审核误判会重发（最多各 3 轮，审核重试逐级降级图片）。"""
    if wants_thinking(prompt):
        cfg = dict(cfg, enable_thinking=True)
        timeout = max(timeout, THINKING_TIMEOUT)
    last_err = None
    parse_attempts = 0
    audit_retries = 0
    extra = []
    msgs = _degrade_msgs(prompt, images, 0)
    while parse_attempts < 3:
        try:
            text = llm_chat(cfg, msgs, timeout=timeout, temperature=temperature)
        except Exception as e:
            # 云服务图片内容审核偶发误判：重试并逐级降级图片（缩小 → 灰度），避免一次 400 就失败。
            if _is_content_audit_error(e) and audit_retries < 2:
                audit_retries += 1
                time.sleep(1.5 * audit_retries)
                msgs = _degrade_msgs(prompt, images, audit_retries) + extra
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
            extra = extra + [
                {"role": "assistant", "content": str(text)[:4000]},
                {"role": "user", "content": "上一条回复不是合法 JSON（%s）。请完整重发同一问题的答案，"
                                            "只输出合法 JSON，不要 Markdown、不要解释。" % str(e)[:120]},
            ]
            msgs = _degrade_msgs(prompt, images, audit_retries) + extra
    raise last_err


def _detect_frame_once(cfg, path, prompt=None):
    with Image.open(path) as src:
        im = src.convert("RGB")
    obj = _ask_json(cfg, prompt or DETECT_PROMPT, [im])
    dets = filter_scene_boxes(_parse_detections(obj, im.width, im.height))
    # 二次补漏：画上一遍的框问遗漏，交叉去重后合并；补漏失败保留一遍结果。
    try:
        obj2 = _ask_json(cfg, DETECT_MISS_PROMPT, [_draw_detect_boxes(im.copy(), dets)])
        drop = _parse_drop_indices(obj2, len(dets))
        if drop:
            dets = [d for i, d in enumerate(dets, 1) if i not in drop]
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


class _Cancelled(Exception):
    pass


class _NeverCancel:
    def is_set(self):
        return False


def annotate_v2(cfg, images, project_root=None, display_name=None,
                existing_classes=None, existing_desc=None, existing_meta=None,
                auto_add=True, workers=None, cancel=None, on_log=None,
                cache=None, pid=None, progress=None, kinds=None, scope_note=None):
    """执行大模型标注流程 v2（轨迹优先命名主线），返回 manifest。

    每帧第一轮找框（框 + 本质属性 + 裁剪）→ kind 必填/无效修复 → 跨帧实例轨迹
    → 每条轨迹多视图集合定名/属性/品类 → 归并写回每个框。
    scope_note 为项目级标注范围说明，注入找框与补漏提示词以圈定目标范围。
    """
    from . import pipeline as _pipeline
    try:
        return _pipeline.annotate_v2_pipeline(
            cfg, images, _ask_json, project_root=project_root, display_name=display_name,
            existing_classes=existing_classes, existing_desc=existing_desc,
            existing_meta=existing_meta, auto_add=auto_add, workers=workers,
            cancel=cancel, on_log=on_log, cache=cache, pid=pid, progress=progress,
            kinds=kinds, scope_note=scope_note)
    except _pipeline._Cancelled:
        raise _Cancelled()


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
    "KIND_REPAIR_PROMPT",
    "TRACK_NAME_PROMPT",
    "CLASS_MERGE_PROMPT",
    "RECHECK_BOX_PROMPT",
    "build_kind_repair_prompt",
    "build_track_name_prompt",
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
    "KIND_INVALID_WORDS",
    "KIND_GENERIC_WORDS",
    "is_invalid_kind",
    "is_valid_new_kind",
    "effective_kind_vocab",
    "validate_ontology",
    "normalize_kind",
    "build_hierarchy",
    "propose_new_kinds",
    "handedness_of",
    "label_content_of",
    "fine_grained_conflict",
    "canonical_class_name",
    "is_compound_class_name",
    "filter_scene_boxes",
    "split_tracks_on_jumps",
    "postprocess_v2_result",
]
