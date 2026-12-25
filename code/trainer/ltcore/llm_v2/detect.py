"""找框与品类确认：单帧找框、找框补漏自检、同帧同品类去重。"""
from __future__ import annotations

from collections import defaultdict
from PIL import Image

from ..llm import _iou
from .prompts import DETECT_PROMPT, DETECT_MISS_PROMPT
from .geometry import _area, _contain, _parse_detections, _draw_detect_boxes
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
