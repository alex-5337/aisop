"""找框与品类确认阶段：关键帧找框与缓存、切图存档、观测构建、品类合并与回写。

本模块只负责阶段一（找框 + 本质属性 + 裁剪 + 品类词合并），不改类别名。
"""
from __future__ import annotations

from ..config import ONTOLOGY_FIELDS, is_valid_new_kind
from .geometry import _v2_detect_sig, _run_pool
from .imaging import _save_frame_crops
from .postprocess import filter_scene_boxes
from .detect import _detect_frame
from .dictionary import normalize_kind
from ._shared import _Cancelled


def detect_frames(cfg, images, rel, detect_prompt, ask_json, cache, pid, w, cancel,
                  on_log, progress=None, miss_prompt=None):
    """阶段一 A：关键帧找框（缓存命中直接复用，否则并发调用模型并回写缓存）。"""
    dets = {}
    pend = []
    failed = set()
    sigs = {}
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
            return _detect_frame(cfg, p, detect_prompt, ask_json, miss_prompt=miss_prompt)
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
                        cache.inv_cache_put(pid, "v2detect:" + rel[p], sigs[p], [], {},
                                            {"boxes": boxes})
                    except Exception:
                        pass
        if cancel.is_set():
            raise _Cancelled()
    return dets, failed, sigs, len(pend)


def archive_frame_crops(images, dets, rel, project_root, img_cache, w, cancel,
                        on_log, progress=None):
    """切图存档前置：每个找框框即裁即存，供品类合并与代表图复用。"""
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


def build_obs(images, dets, rel):
    """阶段一 B：观测 = 每个框 + 属性 + 裁剪（不建轨迹）。"""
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
    return obs


def merge_kinds(obs, kind_list, kinds_new, on_log=None):
    """阶段一 C：合并品类——把模型给的品类词归并到统一品类词表。

    同义词/包含关系按词表归一（如 包裹→包、塑料件→配件），新的 2~8 字具体品类词
    自动收录；无法归并的记复核，不再二次调用模型。返回 (归并成功框数, 无法归并框数)。
    """
    merged_ok = merged_fail = 0
    for o in obs:
        raw = o["meta"].get("kind", "")
        k = normalize_kind(raw, "", kind_list)
        if not k and is_valid_new_kind(raw):
            k = str(raw).strip()
        if k:
            if k not in kind_list:
                kind_list.append(k)
                if k not in kinds_new:
                    kinds_new.append(k)
            o["kind"] = k
            o["meta"]["kind"] = k
            merged_ok += 1
        else:
            o["review"].append(
                "品类无法归并（原值：%s），待人工确认" % (str(raw or "").strip() or "空"))
            merged_fail += 1
    if on_log and (merged_ok or merged_fail):
        on_log("合并品类：%d 框归入统一品类词表，%d 框无法归并转复核"
               % (merged_ok, merged_fail))
    return merged_ok, merged_fail


def writeback_merged_kinds(obs, dets, rel, sigs, cache, pid):
    """回写缓存里已合并/归一的 kind（下次复用缓存不再重复归并）。"""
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
            if fp not in sigs:
                continue
            try:
                boxes = [{k: v for k, v in d.items() if k != "crop"}
                         for d in dets[fp]]
                cache.inv_cache_put(pid, "v2detect:" + rel[fp], sigs[fp],
                                    [], {}, {"boxes": boxes})
            except Exception:
                pass
