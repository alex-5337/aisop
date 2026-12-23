"""找框与品类确认阶段：全帧找框与缓存、切图存档、观测构建、品类修复与回写。

本模块只负责阶段一（找框 + 本质属性 + 裁剪 + kind 强制校验/修复），不改类别名。
"""
from __future__ import annotations

from collections import defaultdict
from PIL import Image

from ..config import ONTOLOGY_FIELDS, effective_kind_vocab, is_valid_new_kind
from .prompts import build_kind_repair_prompt
from .geometry import _v2_detect_sig, _run_pool
from .imaging import _obs_crop_im, _prep_llm_crop, _save_frame_crops
from .postprocess import filter_scene_boxes
from .detect import (
    _detect_frame,
    _parse_repair_response,
    _resolve_kind_snapshot,
    _resolve_kind_word,
)
from .dictionary import normalize_kind
from ._shared import _Cancelled


def detect_frames(cfg, images, rel, detect_prompt, ask_json, cache, pid, w, cancel,
                  on_log, progress=None, miss_prompt=None):
    """阶段一 A：全帧找框（缓存命中直接复用，否则并发调用模型并回写缓存）。"""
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
                        cache.inv_cache_put(pid, "v2detect:" + rel[p], sigs[p], [], {}, {"boxes": boxes})
                    except Exception:
                        pass
        if cancel.is_set():
            raise _Cancelled()
    return dets, failed, sigs, len(pend)


def archive_frame_crops(images, dets, rel, project_root, img_cache, w, cancel,
                        on_log, progress=None):
    """切图存档前置：每个找框框即裁即存，供品类修复与代表图复用。"""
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


def repair_kinds(cfg, obs, kind_list, kinds_new, ask_json, img_cache, project_root,
                 w, cancel, on_log, progress=None):
    """阶段一 C：kind 强制校验 / 条件 AI 修复；成功与失败数返回给统计。"""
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
            return {o["id"]: str(parsed.get(i, "") or "").strip()
                    for i, o in enumerate(frame_obs)}

        res = _run_pool(jobs, _repair_job, w, cancel, progress, None, 10, "品类修复")
        words = {}
        frame_failed = {}
        for fp in jobs:
            r = res.get(fp)
            if isinstance(r, Exception):
                frame_failed[fp] = r
                continue
            r = r or {}
            for o in by_frame[fp]:
                words[o["id"]] = str(r.get(o["id"], "") or "").strip()

        # 批量修复结果无效的框跨帧合并为一次并发池单独重试，不再逐框串行等待
        obs_by_id = {o["id"]: o for o in pending}
        retry_ids = [o["id"] for o in pending
                     if o["id"] in words
                     and not _resolve_kind_snapshot(words[o["id"]], vocab_snapshot)]
        if retry_ids:
            def _single_job(oid):
                o = obs_by_id[oid]
                im = _obs_crop_im(o, img_cache, project_root)
                img = _prep_llm_crop(im) if im is not None \
                    else Image.new("RGB", (64, 64), (128, 128, 128))
                try:
                    p1 = build_kind_repair_prompt(vocab_snapshot, [o["meta"]])
                    obj1 = ask_json(cfg, p1, [img])
                    d1 = _parse_repair_response(obj1, 1)
                    return str(d1.get(0, "") or "").strip()
                except Exception:
                    return ""

            sres = _run_pool(retry_ids, _single_job, w, cancel, None, None, 10, "品类修复")
            for oid in retry_ids:
                r = sres.get(oid)
                words[oid] = "" if isinstance(r, Exception) else str(r or "").strip()

        for fp in jobs:
            frame_obs = by_frame[fp]
            if fp in frame_failed:
                err = str(frame_failed[fp])[:120]
                for o in frame_obs:
                    o["review"].append("品类修复失败：" + err)
                    repaired_fail += 1
                continue
            for o in frame_obs:
                k = _resolve_kind_word(words.get(o["id"], ""), kind_list, kinds_new)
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
    return repaired_ok, repaired_fail


def writeback_repaired_kinds(obs, dets, rel, sigs, cache, pid):
    """回写缓存里已修复/归一的 kind（下次复用缓存不再重复修复）。"""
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