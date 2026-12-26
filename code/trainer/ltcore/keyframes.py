"""关键帧选取（变化驱动选帧），并按来源区分视频帧与独立图片。"""
import os
from pathlib import Path

import numpy as np

from .config import AUTO_KEYFRAME_FLOOR

# 选帧结果缓存：签名=(图片路径+大小+mtime, 项目根, max_keys, thr)，图片/阈值不变即复用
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


def select_keyframes(images, max_keys=None, thr=None, prevalidated=False):
    """内容变化驱动选帧：相邻帧显著变化像素占比划分稳定段，段内取代表帧。
    稳定态优先（卷帘门相机运动时有拖尾/残影）：代表帧优先选“至少一侧相邻
    无突变”且不低于清晰基线的帧中最清晰者；整段运动的过渡残影跳过；
    仅单帧且足够清晰的瞬态段保留，保证一闪而过的稳定状态不被漏选。
    thr 为突变阈值（相邻帧显著变化像素占比下限），0/None 表示自动。"""
    import cv2
    if not images:
        return []
    if len(images) == 1:
        return [images[0]]
    gs = []
    for p in images:
        g = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if g is None:
            g = np.zeros((180, 320), np.uint8)
        gs.append(cv2.resize(g, (320, 180)).astype(np.float32))
    frac = [0.0] + [float(np.mean(np.abs(gs[i] - gs[i - 1]) > 40))
                    for i in range(1, len(gs))]
    sharp = [cv2.Laplacian(g.astype(np.uint8), cv2.CV_64F).var() for g in gs]
    return [images[i] for i in select_indices_from_metrics(
        frac, sharp, thr=thr, max_keys=max_keys, prevalidated=prevalidated)]


def _select_continuous_groups(frac, sharp, max_keys=None):
    """连续变化 / 已稀疏抽帧序列的选帧：按累计画面变化量分组，每组取最清晰一帧。
    默认约每 3 帧保留 1 帧（绝不只剩寥寥几帧），保证各画面状态都有代表。"""
    n = len(frac)
    if n <= 1:
        return list(range(n))
    target = max(2, int(round(n / 3.0)))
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


def select_indices_from_metrics(frac, sharp, thr=None, max_keys=None, prevalidated=False):
    """选帧核心：输入相邻帧变化占比 frac 与清晰度 sharp，返回入选下标。
    max_keys=None 表示不设上限（智能抽帧用：每个稳定状态保留一帧）。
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
            return _select_continuous_groups(frac, sharp, max_keys=max_keys)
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
    # 首尾兜底：本身处于运动中且所在段另有代表时不单独入选
    if m[0] < thr or bounds[1] <= 1:
        keys.add(0)
    if m[n - 1] < thr or bounds[-2] >= n - 1:
        keys.add(n - 1)
    return _truncate(keys, sharp, max_keys, n)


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


def select_keyframes_for_project(images, project_root=None, max_keys=None, thr=None):
    """按来源选关键帧：视频帧走突变筛选（每个视频最多 max_keys 张），
    独立图片/三视图/六视图每个视角都有意义，不参与筛选、不去重，全部保留。
    结果按图片签名缓存，图片与阈值不变时直接复用，避免重复读图计算。"""
    sig = (_images_signature(images), str(project_root), max_keys, thr)
    hit = _KF_CACHE.get(sig)
    if hit is not None:
        return list(hit)
    video_groups, photos = split_images_by_source(images, project_root)
    keys = []
    for name in sorted(video_groups):
        grp = sorted(video_groups[name])
        picked = set(select_keyframes(grp, max_keys=max_keys, thr=thr))
        if picked:
            # 首尾帧纳入关键帧：保证两端非关键帧都有前后关键帧可跟踪补框
            picked.add(grp[0])
            picked.add(grp[-1])
        keys.extend(p for p in grp if p in picked)
    keys.extend(sorted(photos))
    if len(_KF_CACHE) > 8:
        _KF_CACHE.clear()
    _KF_CACHE[sig] = list(keys)
    return keys
