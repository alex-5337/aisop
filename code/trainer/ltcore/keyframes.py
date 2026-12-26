"""关键帧选取（变化驱动选帧），并按来源区分视频帧与独立图片。"""
import os
import zlib
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .config import AUTO_KEYFRAME_FLOOR


class FramePreset(NamedTuple):
    title: str
    fps: int | None
    gap: int
    candidates: int


DEFAULT_DENSITY = "standard"
MIN_LABELED_FRAMES = 100
MIN_CLASS_FRAMES = 20
FRAME_PRESETS = {
    DEFAULT_DENSITY: FramePreset("标准", 8, 4, 150),
    "dense": FramePreset("密集", None, 2, 200),
    "sparse": FramePreset("稀疏", 2, 8, MIN_LABELED_FRAMES),
}
_LEVELS = sorted(FRAME_PRESETS.values(), key=lambda p: -p.gap)
_CHANGE_THRESHOLD = 40
_DETAIL_WEIGHT = 0.30
_BLUR_RATIO = 0.65
_SHARP_RADIUS = 4
_CACHE_SIZE = 8
_KF_CACHE = {}


def _images_signature(images):
    sig = []
    for p in images:
        try:
            st = os.stat(p)
            sig.append((str(p), st.st_size, st.st_mtime_ns))
        except OSError:
            sig.append((str(p), -1, -1))
    return tuple(sig)


def _truncate(keys, sharp, max_keys, n):
    if max_keys is not None and len(keys) > max_keys:
        keep = set()
        for i in (0, n - 1):
            if i in keys and len(keep) < max_keys:
                keep.add(i)
        for i in sorted(keys - keep, key=lambda k: sharp[k], reverse=True):
            if len(keep) >= max_keys:
                break
            keep.add(i)
        keys = keep
    return sorted(keys)


@lru_cache(maxsize=_CACHE_SIZE)
def _frame_metrics(signature):
    """切档复用变化和清晰度分数，扫描长视频时只保留相邻两张缩略图。"""
    import cv2
    frac, sharp, details, fingerprints = [], [], [], []
    prev = None
    for path, _, _ in signature:
        gray = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        g = cv2.resize(gray, (320, 180)) if gray is not None else np.zeros((180, 320), np.uint8)
        changed = cv2.absdiff(g, prev) > _CHANGE_THRESHOLD if prev is not None else None
        frac.append(0.0 if changed is None else float(changed.mean()))
        # 小零件的出现可能只影响局部，整帧平均变化量会掩盖这些细节。
        details.append(0.0 if changed is None else float(changed.reshape(6, 30, 8, 40).mean((1, 3)).max()))
        fingerprints.append(zlib.crc32(g))
        sharp.append(float(cv2.Laplacian(g, cv2.CV_64F).var()))
        prev = g
    return frac, sharp, details, fingerprints


def select_keyframes(images, max_keys=None, thr=None, prevalidated=False, density=DEFAULT_DENSITY,
                     labels=None):
    """内容变化驱动选帧：相邻帧显著变化像素占比划分稳定段，段内取代表帧。
    稳定态优先（卷帘门相机运动时有拖尾/残影）：代表帧优先选“至少一侧相邻
    无突变”且不低于清晰基线的帧中最清晰者；整段运动的过渡残影跳过；
    仅单帧且足够清晰的瞬态段保留，保证一闪而过的稳定状态不被漏选。
    thr 为突变阈值（相邻帧显著变化像素占比下限），0/None 表示自动。"""
    if not images:
        return []
    if len(images) == 1:
        return [images[0]]
    frac, sharp, details, fingerprints = _frame_metrics(_images_signature(images))
    indexed = {i: labels[p] for i, p in enumerate(images) if labels and p in labels}
    return [images[i] for i in select_indices_from_metrics(
        frac, sharp, thr=thr, max_keys=max_keys, prevalidated=prevalidated, density=density,
        labels=indexed, details=details, fingerprints=fingerprints)]


def _select_continuous_groups(frac, sharp, max_keys=None):
    """连续变化序列按累计变化量分组取清晰帧，各档再共用间隔约束。"""
    n = len(frac)
    if n <= 1:
        return list(range(n))
    target = max(2, int(round(n / _LEVELS[0].gap)))
    if max_keys is not None:
        target = max(1, min(target, int(max_keys)))
    total = float(sum(max(0.0, f) for f in frac[1:]))
    if total <= 0:
        return [max(range(n), key=lambda i: sharp[i])]
    budget = total / float(target)
    keys = []
    start = 0
    acc = 0.0
    for i in range(1, n):
        acc += max(0.0, frac[i])
        if acc >= budget and i > start:
            keys.append(max(range(start, i), key=lambda j: sharp[j]))
            start = i
            acc = 0.0
    if start < n:
        k = max(range(start, n), key=lambda j: sharp[j])
        if not keys or k != keys[-1]:
            keys.append(k)
    keys = sorted(set(keys))
    if max_keys is not None and len(keys) > max_keys:
        keys = _truncate(set(keys), sharp, max_keys, n)
    return keys


def _cover_samples(keys, pool, target, scores, fingerprints):
    """按时间分段取样。相同缩略图只占一个训练名额，跟踪用的首尾帧仍可保留。"""
    seen = {fingerprints[i] for i in pool if i in keys}
    need = target - len(seen)
    if need <= 0:
        return
    unique = {}
    for i in pool:
        fp = fingerprints[i]
        if fp not in seen and (fp not in unique or scores[i] > scores[unique[fp]]):
            unique[fp] = i
    candidates = sorted(unique.values())
    if len(candidates) <= need:
        keys.update(candidates)
        return
    for part in range(need):
        left = part * len(candidates) // need
        right = (part + 1) * len(candidates) // need
        keys.add(max(candidates[left:right], key=scores.__getitem__))


def _select_candidates(keys, sharp, density, max_keys, labels, details, fingerprints):
    """先保证少数类和有效图片覆盖，再逐档加密并填满训练候选名额。"""
    n = len(sharp)
    if fingerprints is None:
        fingerprints = range(n)
    # 局部对比清晰度，防止零件取走后背景纹理减少而被全段中位数误判为模糊。
    padded = np.pad(np.asarray(sharp, dtype=float), _SHARP_RADIUS, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, 2 * _SHARP_RADIUS + 1)
    baseline = np.median(windows, axis=1) * _BLUR_RATIO
    scores = [s * (1.0 + _DETAIL_WEIGHT * details[i]) for i, s in enumerate(sharp)]
    keys = set(keys) | {0, n - 1}
    eligible = [i for i, s in enumerate(sharp) if s >= baseline[i] and s > 0]
    if labels:
        by_class = defaultdict(list)
        positive = []
        for i in range(n):
            if labels.get(i):
                positive.append(i)
                for cls in labels[i]:
                    by_class[cls].append(i)
        for pool in sorted(by_class.values(), key=len):
            _cover_samples(keys, pool, MIN_CLASS_FRAMES, scores, fingerprints)
        _cover_samples(keys, positive, MIN_LABELED_FRAMES, scores, fingerprints)
    for level in _LEVELS:
        gap = level.gap
        ordered = sorted(keys)
        for start, end in zip(ordered, ordered[1:]):
            segments = (end - start + gap - 1) // gap
            prev = start
            for part in range(1, segments):
                lo = max(prev + 1, end - (segments - part) * gap)
                hi = min(prev + gap, end - 1)
                center = start + (end - start) * part / segments
                prev = max(range(lo, hi + 1), key=lambda i: (scores[i], -abs(i - center)))
                keys.add(prev)
        _cover_samples(keys, eligible, level.candidates, scores, fingerprints)
        if level == FRAME_PRESETS[density]:
            break
    return _truncate(keys, sharp, max_keys, n)


def select_indices_from_metrics(frac, sharp, thr=None, max_keys=None, prevalidated=False,
                                density=DEFAULT_DENSITY, labels=None, details=None, fingerprints=None):
    """选帧核心：输入相邻帧变化占比 frac 与清晰度 sharp，返回入选下标。
    在变化代表帧之间按档位补选，显式 max_keys 优先于密度约束。
    prevalidated=True 表示输入已是稳定态代表（智能抽帧产物），不再过运动门。
    两种输入模式：
    - 密帧视频（相邻帧大多几乎不变、偶发突变）：按突变分段，每段稳定态取最清晰一帧；
    - 稀疏/连续变化帧（绝大多数相邻帧都有明显变化）：按累计变化分组，
      每组取最清晰一帧，避免整段被并成一个状态而只剩几帧关键帧。"""
    n = len(frac)
    if n == 0:
        return []
    if n == 1:
        return [0]
    if details is None:
        details = frac
    if prevalidated:
        # 智能抽帧产物已是稳定态代表；稀疏代表两两相邻差异大，
        # 再过运动门会被误判为过渡而丢弃，这里只按上限截断
        return _truncate(set(range(n)), sharp, max_keys, n)
    if thr is None or float(thr) <= 0:
        vals = frac[1:]
        high_ratio = float(np.mean([f >= AUTO_KEYFRAME_FLOOR for f in vals])) if vals else 0.0
        if high_ratio >= 0.5:
            # 稀疏抽帧/连续运动：旧“突变点分段”会把整段并成一个状态（只剩 3 帧），
            # 改用累计变化分组覆盖各状态
            keys = _select_continuous_groups(frac, sharp, max_keys=max_keys)
            return _select_candidates(keys, sharp, density, max_keys, labels, details, fingerprints)
        med = float(np.median(vals)) if vals else 0.0
        thr = max(AUTO_KEYFRAME_FLOOR, med * 2.5)
    thr = max(0.01, min(0.9, float(thr)))
    changes = [i for i in range(1, len(frac)) if frac[i] >= thr]
    bounds = [0] + changes + [n]
    # 运动评分：前后相邻差都大=曝光期间正在运动（残影/拖尾风险）；
    # 只有一侧大=突变后的已稳定帧，可以入选
    m = [min(frac[i], frac[i + 1]) if 0 < i < n - 1
         else (frac[1] if i == 0 else frac[-1]) for i in range(n)]
    stable_sharp = [sharp[i] for i in range(n) if m[i] < thr]
    base = float(np.median(stable_sharp)) if stable_sharp else float(np.median(sharp))
    out = frac[1:] + [0.0]  # out[i]=与下一帧的差异
    half = 0.5 * thr
    keys = set()
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b <= a:
            continue
        # 候选池：完全静止 / 突变后已稳定且清晰 / 清晰度显著高于基线；
        # 慢速运动平台（两侧中等差异、清晰度偏低）不算稳定态
        pool = [i for i in range(a, b)
                if max(frac[i], out[i]) < half
                or (out[i] < thr <= frac[i] and sharp[i] >= 0.85 * base)
                or (m[i] < thr and sharp[i] >= 1.1 * base)]
        if pool:
            keys.add(max(pool, key=lambda i: sharp[i]))
        elif b - a == 1 and m[a] < thr and sharp[a] >= 0.85 * base:
            keys.add(a)  # 单帧瞬态且足够清晰=一闪而过的稳定状态，保留
        # 无候选=过渡残影/失焦段，不是状态，跳过
    if not keys:  # 全程运动的极端视频：退而每段取最清晰，保证有覆盖
        for a, b in zip(bounds[:-1], bounds[1:]):
            if b > a:
                keys.add(max(range(a, b), key=lambda i: sharp[i]))
    return _select_candidates(keys, sharp, density, max_keys, labels, details, fingerprints)


def split_images_by_source(images, project_root=None):
    """按来源拆分图片：返回 ({视频名: [帧…]}, [独立图片…])。
    标准化项目下 images/video/<视频名>/ 为连续帧，images/photo/ 为独立图片（三视图/六视图等）；
    非项目目录（旧数据）仍全部按单一视频序列处理。"""
    video_groups, photos = {}, []
    root = Path(project_root) if project_root else None
    for p in images:
        p = Path(p)
        if root is not None:
            try:
                rel = p.relative_to(root / "images")
            except ValueError:
                rel = None
            if rel is not None and rel.parts:
                if rel.parts[0] == "video" and len(rel.parts) >= 3:
                    video_groups.setdefault(rel.parts[1], []).append(p)
                    continue
                if rel.parts[0] == "photo":
                    photos.append(p)
                    continue
        video_groups.setdefault("", []).append(p)
    return video_groups, photos


def select_keyframes_for_project(images, project_root=None, max_keys=None, thr=None,
                                 density=DEFAULT_DENSITY, video_modes=None, labels=None):
    """按来源选关键帧：视频帧走突变筛选（每个视频最多 max_keys 张），
    独立图片/三视图/六视图每个视角都有意义，不参与筛选、不去重，全部保留。
    结果按图片签名缓存，图片与阈值不变时直接复用，避免重复读图计算。"""
    modes = video_modes or {}
    label_sig = tuple((labels or {}).items())
    sig = (_images_signature(images), str(project_root), max_keys, thr, density,
           tuple(sorted(modes.items())), label_sig)
    hit = _KF_CACHE.get(sig)
    if hit is not None:
        return list(hit)
    video_groups, photos = split_images_by_source(images, project_root)
    keys = []
    for name in sorted(video_groups):
        grp = sorted(video_groups[name])
        mode = modes.get(name, density)
        picked = set(select_keyframes(grp, max_keys=max_keys, thr=thr, labels=labels,
                                      density=mode if mode in FRAME_PRESETS else density))
        if picked:
            # 首尾帧纳入关键帧：保证两端非关键帧都有前后关键帧可跟踪补框
            picked.add(grp[0])
            picked.add(grp[-1])
        keys.extend(p for p in grp if p in picked)
    keys.extend(sorted(photos))
    if len(_KF_CACHE) >= _CACHE_SIZE:
        _KF_CACHE.clear()
    _KF_CACHE[sig] = list(keys)
    return keys
