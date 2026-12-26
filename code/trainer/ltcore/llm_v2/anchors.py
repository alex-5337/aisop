"""关键帧本地补标注：轨迹定名与关键帧校验完成后，从最终关键帧轨迹标注向非关键帧
正/反向跟踪补框（零 token）。

补出的框继承源关键帧框的物料类名、属性（meta/kind 等）。
"""
from __future__ import annotations

import time
from pathlib import Path

from ..config import normalize_track_cfg
from ..llm import propagate_local_boxes

TRACK_DEDUPE_IOU = 0.45  # 正/反向跟踪补出同一目标时的去重阈值


def _rel_of(rel, p):
    try:
        r = rel.get(p)
    except Exception:
        r = None
    if r is None:
        r = rel.get(Path(p), str(p))
    return str(r)


def _iou4(a, b):
    ax, ay, aw, ah = [float(v) for v in a[:4]]
    bx, by, bw, bh = [float(v) for v in b[:4]]
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    return inter / max(1e-12, aw * ah + bw * bh - inter)


def propagate_anchor_dets(anchors, images, dets, rel, cfg, on_log=None):
    """关键帧框 → 其余帧本地跟踪补框（正/反向并集），返回 (dets, info)。
    补出的框继承源关键帧框的 meta/kind 等字段；info["missed"] 为跟踪未覆盖的帧。"""
    info = {"propagated_frames": 0, "propagated_boxes": 0, "missed": [], "elapsed": 0.0}
    anchor_set = set(anchors)
    mids = [p for p in images if p not in anchor_set]
    if not mids:
        return dets, info
    score_thr = normalize_track_cfg(cfg.get("track_cfg"))["tracker_score_thr"]
    frames_f, meta_by_token = {}, {}
    for ai, p in enumerate(anchors):
        r = _rel_of(rel, p)
        frames_f.setdefault(r, [])
        dets.setdefault(p, [])
        for bi, d in enumerate(dets.get(p) or []):
            box = d.get("box") if isinstance(d, dict) else None
            if not isinstance(box, (list, tuple)) or len(box) < 4:
                continue
            tok = "a%d:%d" % (ai, bi)
            meta_by_token[tok] = d
            cx, cy, bw, bh = [float(v) for v in box[:4]]
            # 标注框是中心点格式，本地跟踪器用左上角格式
            frames_f[r].append([tok, cx - bw / 2.0, cy - bh / 2.0, bw, bh])
    frames_b = {k: list(v) for k, v in frames_f.items()}
    t0 = time.time()
    try:
        out_f, _, _ = propagate_local_boxes(
            anchors, frames_f, images, lambda p: _rel_of(rel, p),
            on_log=None, score_thr=score_thr)
        out_b, _, _ = propagate_local_boxes(
            list(reversed(anchors)), frames_b, list(reversed(images)),
            lambda p: _rel_of(rel, p), on_log=None, score_thr=score_thr)
    except Exception as ex:
        info["missed"] = mids
        info["elapsed"] = time.time() - t0
        if on_log:
            on_log("本地跟踪补框不可用，非关键帧跳过：%s" % str(ex)[:120])
        return dets, info
    for p in mids:
        r = _rel_of(rel, p)
        if r not in out_f and r not in out_b:
            info["missed"].append(p)
            dets[p] = []
            continue
        merged = []
        for item in list(out_f.get(r) or []) + list(out_b.get(r) or []):
            if not isinstance(item, (list, tuple)) or len(item) < 5:
                continue
            src = meta_by_token.get(str(item[0]))
            if src is None:
                continue
            tx, ty, tw, th = [float(v) for v in item[1:5]]
            box = [tx + tw / 2.0, ty + th / 2.0, tw, th]  # 跟踪器左上角 → 标注中心点
            if any(_iou4(box, m["box"]) >= TRACK_DEDUPE_IOU for m in merged):
                continue
            nd = dict(src)
            nd["box"] = box
            nd.pop("crop", None)
            nd["propagated"] = True
            merged.append(nd)
        dets[p] = merged
        if merged:
            info["propagated_frames"] += 1
            info["propagated_boxes"] += len(merged)
    info["elapsed"] = time.time() - t0
    if on_log:
        tail = (f"，%d 帧未覆盖保持空" % len(info["missed"])) if info["missed"] else ""
        on_log("非关键帧本地跟踪补框：%d 帧补出 %d 框（零 token，耗时 %.1f 秒）%s"
               % (info["propagated_frames"], info["propagated_boxes"], info["elapsed"], tail))
    return dets, info
