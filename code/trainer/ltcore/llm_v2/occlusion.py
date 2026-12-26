"""用固定机位的重复视图检查从框外伸入的遮挡，不推断物料类别。"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from PIL import Image

from ..llm import _iou
from ._shared import _Cancelled
from .imaging import _open_image

OCCLUSION_MODES = {"跳过被挡物体": "object", "跳过整帧": "frame", "全部保留": "keep"}
MIN_FRAMES = 7
REFERENCE_FRAMES = 11
WINDOW_FRAMES = 48
STATIONARY_IOU = 0.78
MIN_SIDE_PX = 40
PATCH_SIDE = 48
MARGIN = 10
MAX_STABLE_DELTA = 24
MIN_CHANGE = 45
CHANGE_MARGIN = 8
MIN_STABLE_SHARE = 0.22
MIN_STABLE_BORDER = 0.25
HEAVY_COVER = 0.55
MAX_MISSING_FRAMES = 1
MIN_COVER = 0.18
MIN_OUTSIDE = 0.025
MIN_CENTER = 0.12
SAME_TEXTURE = 0.65
MIN_CHROMA_DELTA = 80
MIN_CHROMA_SHARE = 0.15
BRIDGE_SIZE = 3


def _patch(im, box):
    x, y, w, h = box
    x, w = x * im.width, w * im.width
    y, h = y * im.height, h * im.height
    if min(w, h) < MIN_SIDE_PX:
        return None
    dx, dy = w * MARGIN / PATCH_SIDE, h * MARGIN / PATCH_SIDE
    rect = (round(x - dx), round(y - dy), round(x + w + dx), round(y + h + dy))
    side = PATCH_SIDE + 2 * MARGIN
    return np.asarray(im.crop(rect).resize((side, side), Image.Resampling.BILINEAR))


def _intrusion(patch, reference, spread):
    import cv2

    diff = patch - reference
    delta = np.max(np.abs(diff), axis=2)
    inside = np.s_[MARGIN:-MARGIN, MARGIN:-MARGIN]
    changed = (delta >= MIN_CHANGE) & (delta >= spread + CHANGE_MARGIN)
    if np.mean(changed[inside]) < MIN_COVER:
        return False
    # 工件几乎被盖满时，要求框外仍有稳定背景，避免把换场当遮挡。
    stable = delta <= MAX_STABLE_DELTA
    if np.mean(stable[inside]) < MIN_STABLE_SHARE:
        border = stable.size - stable[inside].size
        stable_outside = np.count_nonzero(stable) - np.count_nonzero(stable[inside])
        if stable_outside < border * MIN_STABLE_BORDER or np.mean(changed[inside]) < HEAVY_COVER:
            return False
    mask = cv2.morphologyEx(changed.astype(np.uint8), cv2.MORPH_CLOSE,
                            np.ones((BRIDGE_SIZE, BRIDGE_SIZE), np.uint8))
    _, labels = cv2.connectedComponents(mask)
    core = labels[inside]
    inset = PATCH_SIDE // 4
    center = core[inset:-inset, inset:-inset]
    for label in np.unique(center):
        if not label or np.mean(center == label) < MIN_CENTER:
            continue
        covered = np.count_nonzero(core == label)
        outside = np.count_nonzero(labels == label) - covered
        if covered >= core.size * MIN_COVER and outside >= core.size * MIN_OUTSIDE:
            # 有色软管可能只挡住部分表面，剩余纹理仍和原物体高度相似。
            chroma = np.ptp(diff[inside], axis=2)
            if np.mean((core == label) & (chroma > MIN_CHROMA_DELTA)) > MIN_CHROMA_SHARE:
                return True
            # 反光、阴影或轻微挪动仍能在邻域内匹配原轮廓，保留这类画面。
            match = cv2.matchTemplate(reference, patch[inside], cv2.TM_CCOEFF_NORMED)
            if float(match.max()) < SAME_TEXTURE:
                return True
    return False


def _window_occlusions(rows, img_cache, cancel, frames, by_frame):
    # 以同一位置的首框为基准，禁止跟着相邻帧逐步漂移到另一个物体上。
    groups = []
    for o in rows:
        for group in groups:
            if (group[-1]["fi"] != o["fi"]
                    and _iou(group[0]["box"], o["box"]) >= STATIONARY_IOU):
                group.append(o)
                break
        else:
            groups.append([o])
    needed = {o["id"]: group[0]["box"] for group in groups if len(group) >= MIN_FRAMES
              for o in group}
    patches = {}
    for o in rows:
        if cancel.is_set():
            raise _Cancelled()
        if o["id"] in needed:
            im = _open_image(o["frame_path"], img_cache)
            if im is not None:
                patches[o["id"]] = _patch(im, needed[o["id"]])
    hidden = set()
    for group in groups:
        views = [o for o in group if patches.get(o["id"]) is not None]
        if len(views) < MIN_FRAMES:
            continue
        stack = np.stack([patches[o["id"]] for o in views]).astype(np.float32)
        previous = None
        for j, (o, patch) in enumerate(zip(views, stack)):
            # 取相邻的重复观测，避免较晚的装配状态反过来干扰开头的工件。
            start = max(0, min(j - REFERENCE_FRAMES // 2, len(views) - REFERENCE_FRAMES))
            if start != previous:
                nearby = stack[start:start + REFERENCE_FRAMES]
                reference = np.median(nearby, axis=0)
                spread = np.median(np.max(np.abs(nearby - reference), axis=3), axis=0)
                previous = start
            if _intrusion(patch, reference, spread):
                hidden.add(o["id"])
            # 整帧模式下只回查前后都有框的短缺口，不补框，也不参与物料归类。
            if not frames or not j:
                continue
            gap = o["fi"] - views[j - 1]["fi"] - 1
            if not 0 < gap <= MAX_MISSING_FRAMES:
                continue
            for fi in range(o["fi"] - gap, o["fi"]):
                if cancel.is_set():
                    raise _Cancelled()
                path, frame = frames[fi]
                if (path.parent != o["frame_path"].parent
                        or frame.rpartition("/")[0] != o["frame"].rpartition("/")[0]):
                    continue
                im = _open_image(path, img_cache)
                box = group[0]["box"]
                missing = _patch(im, box) if im is not None else None
                if missing is not None and _intrusion(missing.astype(np.float32), reference, spread):
                    by_frame.setdefault(frame, []).append(box)
    return hidden


def filter_occlusions(obs, mode, img_cache, cancel, frames=()):
    """返回保留的观测和遮挡框清单。无足够重复视图时不猜测遮挡。"""
    if mode not in ("object", "frame"):
        return obs, {}
    windows = defaultdict(list)
    first = {}
    for o in obs:
        src = (o["frame_path"].parent, o["frame"].rpartition("/")[0])
        offset = o["fi"] - first.setdefault(src, o["fi"])
        windows[src, offset // WINDOW_FRAMES].append(o)
    hidden = set()
    by_frame = {}
    checks = frames if mode == "frame" else ()
    for rows in windows.values():
        if len(rows) >= MIN_FRAMES:
            hidden.update(_window_occlusions(rows, img_cache, cancel, checks, by_frame))
    for o in obs:
        if o["id"] in hidden:
            by_frame.setdefault(o["frame"], []).append(o["box"])
    if mode == "frame":
        return [o for o in obs if o["frame"] not in by_frame], by_frame
    return [o for o in obs if o["id"] not in hidden], by_frame
