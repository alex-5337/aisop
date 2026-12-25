"""关键帧锚点找框与本地补框：AI 只看关键帧，其余视频帧用本地 ViT 跟踪补齐（零 token）。

- 锚点选取：按已抽好的视频帧序列，每 ANCHOR_EVERY_FRAMES 张取 1 张关键帧（并保留首尾帧），
  不再用原始视频 fps×秒数推算；独立图片、小视频段（≤60 帧）与非项目目录全部直接作为锚点。
- 本地补框：相邻关键帧之间用现成轻量 ViT 跟踪器正/反向各跟一遍取并集（提高召回），
  每个补出的框继承源关键帧框的元数据与类别名（命名完成后调用），保证前后帧同名一致。
"""
from __future__ import annotations

import time
from pathlib import Path

from ..config import ANCHOR_EVERY_FRAMES, normalize_track_cfg
from ..keyframes import split_images_by_source
from ..llm import propagate_local_boxes

ANCHOR_MIN_VIDEO_FRAMES = 60   # 视频帧数不超过此值不抽锚点，避免小段跟踪补框误差
TRACK_DEDUPE_IOU = 0.45        # 正/反向跟踪补出同一目标时的去重阈值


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


def select_anchor_frames(cfg, images, project_root=None, on_log=None):
    """在已抽好的视频帧里每 ANCHOR_EVERY_FRAMES 张取 1 张关键帧；独立图片与非项目目录全保留。"""
    images = list(images)
    info = {"total": len(images), "anchors": len(images), "sampled": False, "videos": {}}
    if project_root is None or len(images) <= ANCHOR_MIN_VIDEO_FRAMES:
        return images, info
    video_groups, photos = split_images_by_source(images, project_root)
    picked = set(photos)
    for name, grp in video_groups.items():
        if not name:
            picked.update(grp)  # 未按项目视频目录组织的旧数据不抽样
            continue
        grp_sorted = sorted(grp)
        if len(grp_sorted) <= ANCHOR_MIN_VIDEO_FRAMES:
            picked.update(grp_sorted)
            info["videos"][name] = {"frames": len(grp_sorted), "anchors": len(grp_sorted),
                                    "every": 1}
            continue
        keys = set(grp_sorted[::ANCHOR_EVERY_FRAMES])
        # 首尾帧必作锚点：避免开头/结尾帧无锚点可跟、本地补框漏帧
        keys.add(grp_sorted[0])
        keys.add(grp_sorted[-1])
        picked.update(keys)
        info["videos"][name] = {"frames": len(grp_sorted), "anchors": len(keys),
                                "every": ANCHOR_EVERY_FRAMES}
    anchors = [p for p in images if p in picked]
    if not anchors:
        anchors = images
    info["anchors"] = len(anchors)
    info["sampled"] = len(anchors) < len(images)
    if on_log and info["sampled"]:
        on_log("关键帧找框：每 %d 张已抽帧取 1 张关键帧，%d/%d 帧送大模型找框/命名，"
               "其余 %d 帧本地跟踪补框" % (ANCHOR_EVERY_FRAMES, len(anchors), len(images),
                                         len(images) - len(anchors)))
    return anchors, info


def propagate_anchor_dets(anchors, images, dets, rel, cfg, on_log=None):
    """锚点框 → 中间视频帧本地跟踪补框（正/反向并集），返回 (dets, info)。

    dets 中每个锚点帧的框需含 [x,y,w,h] 归一化 box、meta 与可选的 class（命名结果）；
    补出的框继承源锚点的 meta 与 class，写入中间帧的 dets。
    info["missed"] 为本地跟踪未覆盖（如跟踪器不可用）的帧。
    """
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
            meta_by_token[tok] = (r, bi, d)
            frames_f[r].append([tok] + [float(v) for v in box[:4]])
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
            on_log("本地跟踪补框不可用，回退模型补框：%s" % str(ex)[:120])
        return dets, info
    for p in mids:
        r = _rel_of(rel, p)
        if r not in out_f and r not in out_b:
            info["missed"].append(p)
            dets.setdefault(p, [])
            continue
        merged = []
        for item in list(out_f.get(r) or []) + list(out_b.get(r) or []):
            if not isinstance(item, (list, tuple)) or len(item) < 5:
                continue
            src = meta_by_token.get(str(item[0]))
            if src is None:
                continue
            box = [float(v) for v in item[1:5]]
            if any(_iou4(box, m["box"]) >= TRACK_DEDUPE_IOU for m in merged):
                continue
            _src_rel, _bi, sd = src
            merged.append({"box": box, "meta": dict(sd.get("meta") or {}),
                           "class": str(sd.get("class") or "")})
        dets[p] = merged
        if merged:
            info["propagated_frames"] += 1
            info["propagated_boxes"] += len(merged)
    info["elapsed"] = time.time() - t0
    if on_log:
        on_log("本地跟踪补框：%d 帧补出 %d 框（零 token，耗时 %.1f 秒）"
               % (info["propagated_frames"], info["propagated_boxes"], info["elapsed"]))
    return dets, info
