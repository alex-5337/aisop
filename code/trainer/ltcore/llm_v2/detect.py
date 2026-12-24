"""找框与品类确认：单帧找框、品类修复响应解析与 kind 归一、同帧同品类去重。"""
from __future__ import annotations

from collections import defaultdict
from PIL import Image

from ..config import is_valid_new_kind
from ..llm import _iou
from .prompts import DETECT_PROMPT, DETECT_MISS_PROMPT
from .geometry import _area, _contain, _parse_detections, _draw_detect_boxes
from .dictionary import normalize_kind
from .postprocess import filter_scene_boxes

SAME_FRAME_DUP_IOU = 0.45
SAME_FRAME_DUP_CONTAIN = 0.75


def _parse_drop_indices(obj, n):
    """解析自检删除编号（1 起）；越界/非数字忽略，边界处防御模型输出。"""
    if not isinstance(obj, dict):
        return set()
    drop = set()
    for v in obj.get("drop") or []:
        try:
            i = int(str(v).strip())
        except Exception:
            continue
        if 1 <= i <= n:
            drop.add(i)
    return drop


def _detect_frame(cfg, path, prompt, ask_json, miss_prompt=None):
    with Image.open(path) as src:
        im = src.convert("RGB")
    obj = ask_json(cfg, prompt or DETECT_PROMPT, [im])
    dets = filter_scene_boxes(_parse_detections(obj, im.width, im.height))
    try:
        obj2 = ask_json(cfg, miss_prompt or DETECT_MISS_PROMPT,
                        [_draw_detect_boxes(im.copy(), dets)])
        drop = _parse_drop_indices(obj2, len(dets))
        if drop:
            dets = [d for i, d in enumerate(dets, 1) if i not in drop]
        for d in filter_scene_boxes(_parse_detections(obj2, im.width, im.height)):
            if not any(_iou(d["box"], k["box"]) >= 0.6 for k in dets):
                dets.append(d)
    except Exception:
        pass
    return dets


def _parse_repair_response(obj, n):
    """解析品类修复返回，支持 {"kinds":[...]} / 列表 / {"1":"包"} 映射。"""
    raw = None
    if isinstance(obj, dict):
        for key in ("kinds", "results", "items"):
            if key in obj:
                raw = obj[key]
                break
        if raw is None and isinstance(obj.get("kind"), str):
            raw = [obj.get("kind")]
        if raw is None:
            raw = obj  # 兼容 {"1":"包","2":"线缆"} 下标映射
    elif isinstance(obj, list):
        raw = obj
    out = {}
    if isinstance(raw, list):
        dict_items = [it for it in raw if isinstance(it, dict)]
        for i, it in enumerate(raw[:n]):
            if isinstance(it, str):
                out[i] = it.strip()
            elif isinstance(it, dict):
                w = it.get("kind") or it.get("category") or it.get("class") or ""
                idx = it.get("index") if "index" in it else None
                if idx is None and it.get("i") is not None:
                    idx = it.get("i")
                pos = i
                if idx is not None and dict_items:
                    try:
                        ii = int(str(idx).strip())
                        pos = ii - 1 if 1 <= ii <= n and not any(
                            str(x.get("index")) == "0" for x in dict_items) else ii
                    except Exception:
                        pos = i
                if 0 <= pos < n:
                    out[pos] = str(w or "").strip()
    elif isinstance(raw, dict):
        entries = {}
        for k, v in raw.items():
            try:
                ki = int(str(k).strip())
            except Exception:
                continue
            w = v if isinstance(v, str) else (v.get("kind") if isinstance(v, dict) else "")
            entries[ki] = str(w or "").strip()
        if entries:
            one_based = (0 not in entries and 1 in entries)
            for ki, w in entries.items():
                pos = ki - 1 if one_based else ki
                if 0 <= pos < n:
                    out[pos] = w
    return out


def _resolve_kind_snapshot(word, vocab):
    k = normalize_kind(word, "", vocab)
    if k:
        return k
    w = str(word or "").strip()
    if is_valid_new_kind(w):
        return w
    return ""


def _resolve_kind_word(word, kind_list, kinds_new):
    k = normalize_kind(word, "", kind_list)
    if k:
        return k
    w = str(word or "").strip()
    if is_valid_new_kind(w):
        if w not in kind_list:
            kind_list.append(w)
        if w not in kinds_new:
            kinds_new.append(w)
        return w
    return ""


def _dedupe_same_kind_obs(obs):
    for o in obs:
        o["_feat"] = None
    drop_ids = set()
    groups = defaultdict(list)
    for o in obs:
        if o.get("kind"):
            groups[(o["frame"], o["kind"])].append(o)
    for lst in groups.values():
        if len(lst) < 2:
            continue
        lst_sorted = sorted(
            lst, key=lambda o: (str(o.get("confidence") or "high").lower() == "high",
                                _area(o["box"])), reverse=True)
        kept = []
        for o in lst_sorted:
            dup = False
            for q in kept:
                if (_iou(o["box"], q["box"]) >= SAME_FRAME_DUP_IOU
                        or _contain(o["box"], q["box"]) >= SAME_FRAME_DUP_CONTAIN):
                    dup = True
                    break
            if dup:
                drop_ids.add(o["id"])
            else:
                kept.append(o)
    out = [o for o in obs if o["id"] not in drop_ids]
    return out, len(drop_ids)
