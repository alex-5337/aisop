# -*- coding: utf-8 -*-
"""ReAct 主标注：每帧工具循环（zoom 自主验证 / done 交框+命名），结果入缓存。

替代单发找框+轨迹命名：模型先看帧、存疑放大读标签/确认轮廓，再交紧贴框与类别名，
把「看-想-验证」循环交给模型自己，补单发快答的范式差距。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from PIL import Image

from ..llm import llm_chat, extract_json, image_data_url
from .prompts import build_react_prompt
from .geometry import _run_pool, _norm_xywh_from_xyxy
from ._shared import _Cancelled, _NeverCancel

REACT_MAX_TURNS = 6
REACT_FRAME_SIDE = 0       # 0=发原始分辨率原帧（不缩放，保留标签细节）
REACT_ZOOM_SIDE = 0        # 0=zoom 裁剪也按原始分辨率
REACT_JPEG_QUALITY = 95    # 原始帧 JPEG 质量（避免二次压缩损失）
REACT_TIMEOUT = 120
REACT_RETRIES = 1  # 单帧/单批失败（超时/解析失败/异常）后再试次数，避免整帧漏标
REACT_BATCH_FRAMES = 8      # 批量帧 ReAct：每批连续帧数（一次多图调用，跨帧上下文）
REACT_BATCH_TIMEOUT = 180   # 批量多帧 thinking 调用超时（秒）


def _react_sig(path, cfg, prompt):
    st = Path(path).stat()
    raw = "%s|%s|%s|%d|%d" % (prompt, cfg.get("model", ""), cfg.get("base_url", ""),
                             st.st_size, st.st_mtime_ns)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def _react_box(raw, W, H):
    """ReAct 约定 0~1 [x,y,w,h]；像素坐标或非法宽高才走 xyxy 转换。"""
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    try:
        v = [float(x) for x in raw]
    except Exception:
        return None
    if max(v) <= 1.5 and v[2] > 0 and v[3] > 0:
        x, y, w, h = v
        x = max(0.0, min(1.0, x)); y = max(0.0, min(1.0, y))
        return [x, y, max(0.01, min(1.0 - x, w)), max(0.01, min(1.0 - y, h))]
    return _norm_xywh_from_xyxy(v, W, H)


def _parse_objects(obj, W, H):
    out = []
    for it in (obj or {}).get("objects") or []:
        if not isinstance(it, dict):
            continue
        box = _react_box(it.get("box") or it.get("bbox"), W, H)
        name = str(it.get("name") or "").strip()
        if not box or not name:
            continue
        meta = {k: str(it.get(k) or "").strip() for k in ("kind", "structure", "function")
                if k == "kind" or it.get(k)}
        out.append({"box": box, "confidence": "high", "name": name, "meta": meta})
    return out


def react_annotate_frame(cfg, path, prompt):
    """单帧 ReAct 循环；返回 [{box,name,meta.kind}]，超轮未 done 返回 None。"""
    with Image.open(path) as src:
        im = src.convert("RGB")
    url, _ = image_data_url(im, max_side=REACT_FRAME_SIDE, quality=REACT_JPEG_QUALITY)
    msgs = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": url}},
        {"type": "text", "text": prompt}]}]
    call_cfg = dict(cfg, enable_thinking=False)
    turns = 0
    for _ in range(REACT_MAX_TURNS + 1):
        text = llm_chat(call_cfg, msgs, timeout=REACT_TIMEOUT)
        try:
            act = extract_json(text)
        except Exception:
            return None
        if not isinstance(act, dict):
            return None
        if act.get("tool") == "done":
            return _parse_objects(act, im.width, im.height)
        if act.get("tool") == "zoom" and turns < REACT_MAX_TURNS:
            turns += 1
            raw = act.get("box") or [0, 0, 1, 1]
            box = _react_box(raw, im.width, im.height) or [0, 0, 1, 1]
            x, y, w, h = box
            crop = im.crop((int(x * im.width), int(y * im.height),
                            int((x + w) * im.width), int((y + h) * im.height)))
            cu, _ = image_data_url(crop, max_side=REACT_ZOOM_SIDE, quality=REACT_JPEG_QUALITY)
            msgs.append({"role": "assistant", "content": text})
            msgs.append({"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": cu}},
                {"type": "text", "text": "zoom 结果。继续。"}]})
            continue
        return None
    return None


def react_frames(cfg, images, rel, prompt, cache, pid, w, cancel, on_log, progress):
    """并发跑全帧 ReAct（带缓存）；返回 (dets, failed, 调用帧数)。"""
    cancel = cancel or _NeverCancel()
    # 每帧预置空列表：失败帧也要可被下游按帧取键（与 detect_frames 约定一致）
    dets = {p: [] for p in images}
    failed, sigs = set(), {}
    pend = []
    for p in images:
        sigs[p] = _react_sig(p, cfg, prompt)
        if cache is not None and pid:
            try:
                hit = cache.inv_cache_get(pid, "v2react:" + rel[p], sigs[p])
            except Exception:
                hit = None
            if hit is not None and isinstance(hit[2], dict) \
                    and isinstance(hit[2].get("objects"), list):
                dets[p] = hit[2]["objects"]
                continue
        pend.append(p)
    if progress is not None:
        progress.update({"label": "ReAct 逐帧标注", "done": 0, "total": len(images)})
    if on_log:
        on_log("ReAct 标注：%d 帧（复用缓存 %d 帧）…" % (len(pend), len(images) - len(pend)))

    def _job(i):
        p = pend[i]
        objs = None
        for attempt in range(REACT_RETRIES + 1):
            try:
                objs = react_annotate_frame(cfg, p, prompt)
            except Exception as ex:
                objs = None
                if on_log and attempt < REACT_RETRIES:
                    on_log("ReAct 帧异常重试 %s：%s" % (rel[p], str(ex)[:120]))
            if objs is not None:
                break
        if objs is None:
            failed.add(p)
            if on_log:
                on_log("ReAct 帧失败 %s" % rel[p])
            return
        dets[p] = objs
        if cache is not None and pid:
            try:
                cache.inv_cache_put(pid, "v2react:" + rel[p], sigs[p], [], {},
                                    {"objects": objs})
            except Exception:
                pass

    _run_pool(list(range(len(pend))), _job, max(1, int(w)), cancel,
              progress, on_log, 5, "ReAct 标注")
    if cancel.is_set():
        raise _Cancelled()
    return dets, failed, len(pend)


def _react_batch_sig(paths, cfg, prompt):
    parts = [prompt, str(cfg.get("model", "")), str(cfg.get("base_url", ""))]
    for p in paths:
        try:
            st = Path(p).stat()
            parts.append("%d:%d" % (st.st_size, st.st_mtime_ns))
        except Exception:
            parts.append(str(p))
    return hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()[:16]


def react_annotate_batch(cfg, paths, prompt):
    """单批多帧 ReAct：一次把连续 N 帧发给模型，按帧号解析每帧 objects。

    返回与 paths 对齐的 [[obj...], ...]；调用/解析失败返回 None（由上层重试）。
    """
    urls, sizes = [], []
    for p in paths:
        with Image.open(p) as src:
            im = src.convert("RGB")
        url, _ = image_data_url(im, max_side=REACT_FRAME_SIDE, quality=REACT_JPEG_QUALITY)
        urls.append(url)
        sizes.append((im.width, im.height))
    content = [{"type": "image_url", "image_url": {"url": u}} for u in urls]
    content.append({"type": "text", "text": prompt})
    msgs = [{"role": "user", "content": content}]
    call_cfg = dict(cfg, enable_thinking=False)
    try:
        text = llm_chat(call_cfg, msgs, timeout=REACT_BATCH_TIMEOUT)
        act = extract_json(text)
    except Exception:
        return None
    if not isinstance(act, dict) or not isinstance(act.get("frames"), list):
        return None
    n = len(paths)
    out = [[] for _ in range(n)]
    got = set()
    for fr in act.get("frames") or []:
        if not isinstance(fr, dict):
            continue
        try:
            idx = int(str(fr.get("frame")).strip()) - 1
        except Exception:
            continue
        if not (0 <= idx < n) or idx in got:
            continue
        got.add(idx)
        W, H = sizes[idx]
        out[idx] = _parse_objects(fr, W, H)
    # 一帧都没解析出来视为整批失败（避免把解析坏当成"无目标"）
    if not got:
        return None
    return out


def react_frames_batch(cfg, images, rel, build_prompt, cache, pid, w, cancel,
                       on_log, progress):
    """批量帧 ReAct（每批连续 REACT_BATCH_FRAMES 帧一次多图调用，带批缓存与失败重试）。

    build_prompt(n_frames) 生成该批提示词；返回 (dets, failed, 处理帧数)。
    """
    cancel = cancel or _NeverCancel()
    dets = {p: [] for p in images}
    failed = set()
    batches = [images[i:i + REACT_BATCH_FRAMES]
               for i in range(0, len(images), REACT_BATCH_FRAMES)]
    pend, batch_sig, cached_frames = [], {}, 0
    for bi, batch in enumerate(batches):
        prompt = build_prompt(len(batch))
        sig = _react_batch_sig(batch, cfg, prompt)
        key = "v2reactb:%d:%s" % (bi, rel[batch[0]])
        batch_sig[bi] = (key, sig)
        hit = None
        if cache is not None and pid:
            try:
                hit = cache.inv_cache_get(pid, key, sig)
            except Exception:
                hit = None
        saved = hit[2].get("frames") if hit is not None and isinstance(hit[2], dict) else None
        if isinstance(saved, dict) and all(rel[p] in saved for p in batch):
            for p in batch:
                dets[p] = saved[rel[p]]
            cached_frames += len(batch)
            continue
        pend.append(bi)
    if progress is not None:
        progress.update({"label": "ReAct 批量帧标注", "done": 0, "total": max(1, len(batches))})
    if on_log:
        on_log("ReAct 批量标注：%d 批（每批最多 %d 帧，复用缓存 %d 帧）…"
               % (len(pend), REACT_BATCH_FRAMES, cached_frames))

    def _job(k):
        bi = pend[k]
        batch = batches[bi]
        prompt = build_prompt(len(batch))
        out = None
        for attempt in range(REACT_RETRIES + 1):
            try:
                out = react_annotate_batch(cfg, batch, prompt)
            except Exception as ex:
                out = None
                if on_log and attempt < REACT_RETRIES:
                    on_log("ReAct 批量异常重试 第%d批：%s" % (bi + 1, str(ex)[:120]))
            if out is not None:
                break
        if out is None:
            for p in batch:
                failed.add(p)
            if on_log:
                on_log("ReAct 批量失败 第%d批（%d 帧）" % (bi + 1, len(batch)))
            return
        for p, objs in zip(batch, out):
            dets[p] = objs or []
        if cache is not None and pid:
            key, sig = batch_sig[bi]
            try:
                cache.inv_cache_put(pid, key, sig, [], {},
                                    {"frames": {rel[p]: dets[p] for p in batch}})
            except Exception:
                pass

    _run_pool(list(range(len(pend))), _job, max(1, int(w)), cancel,
              progress, on_log, 5, "ReAct 批量标注")
    if cancel.is_set():
        raise _Cancelled()
    processed = sum(len(batches[bi]) for bi in pend)
    return dets, failed, processed
