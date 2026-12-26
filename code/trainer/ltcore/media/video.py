"""视频探测与智能抽帧。"""

import ctypes
import math
import os
from fractions import Fraction

from pathlib import Path
from ..keyframes import FRAME_PRESETS
from ..paths import unique_dir


def _sample_stride(fps, density, total):
    """短片提高采样频率，未知片长或帧率时保留原帧，避免导入阶段损失候选。"""
    preset = FRAME_PRESETS[density]
    if not preset.fps or not math.isfinite(fps) or fps <= preset.fps or total <= preset.candidates:
        return Fraction(1)
    return min(Fraction(str(fps)) / preset.fps, Fraction(total - 1, preset.candidates - 1))


def sample_fps(fps, density, total):
    if not math.isfinite(fps) or fps <= 0:
        return 0.0
    return float(fps / _sample_stride(fps, density, total))


def sample_count(total, fps, density):
    """与实际取帧共用时间基准，末帧未命中时额外保留。"""
    if total <= 0:
        return 0
    return math.ceil((total - 1) / _sample_stride(fps, density, total)) + 1


def sample_video_frames(frames, fps, density, total, cancel=None):
    """按绝对时间取样，避免 29.97 等非整倍帧率逐步累积误差。"""
    stride = _sample_stride(fps, density, total)
    next_index = count = 0
    tail = None
    for i, frame in enumerate(frames):
        if cancel is not None and cancel.is_set():
            return
        if i == next_index:
            yield frame
            count += 1
            next_index = count * stride.numerator // stride.denominator
            tail = None
        else:
            tail = frame
    if tail is not None and not (cancel is not None and cancel.is_set()):
        yield tail

def win_short_path(p):
    """Windows 下取 8.3 短路径，规避 OpenCV VideoCapture 对中文路径支持不佳的问题。"""
    if os.name != "nt":
        return str(p)
    try:
        buf = ctypes.create_unicode_buffer(1024)
        n = ctypes.windll.kernel32.GetShortPathNameW(str(p), buf, 1024)
        return buf.value if 0 < n < 1024 else str(p)
    except Exception:
        return str(p)


def probe_video(path):
    import cv2
    cap = cv2.VideoCapture(win_short_path(path))
    try:
        if not cap.isOpened():
            return None
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        return {"fps": fps, "total": total, "w": w, "h": h}
    finally:
        cap.release()


def smart_extract_frames(video, dest, thr=None, cancel=None, on_progress=None):
    """变化驱动智能抽帧：两遍扫描。

    第一遍只算灰度指标（不存图），用稳定态优先选帧逻辑确定“每个稳定状态
    最清晰的一帧”（不设数量上限）；第二遍只把选中帧写盘。静止重复帧与
    运动残影帧都被跳过。返回 (保存帧数, 稳定状态数)。
    on_progress(0~1 进度, 已保存数) 可选回调。"""
    import cv2
    import numpy as np

    from ..keyframes import select_indices_from_metrics
    cap = cv2.VideoCapture(win_short_path(video))
    if not cap.isOpened():
        raise RuntimeError("无法打开视频文件")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    try:
        gs = []
        idx = 0
        while True:
            if cancel is not None and cancel.is_set():
                break
            ok, fr = cap.read()
            if not ok:
                break
            g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
            gs.append(cv2.resize(g, (320, 180)).astype(np.float32))
            idx += 1
            if on_progress is not None and idx % 30 == 0:
                on_progress(0.5 * idx / max(1, total), 0)
        if not gs:
            return 0, 0
        frac = [0.0] + [float(np.mean(np.abs(gs[i] - gs[i - 1]) > 40))
                        for i in range(1, len(gs))]
        sharp = [cv2.Laplacian(g.astype(np.uint8), cv2.CV_64F).var() for g in gs]
        picked = set(select_indices_from_metrics(frac, sharp, thr=thr, max_keys=None))
        # 第二遍：只写选中帧
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        dest = Path(dest)
        dest.mkdir(parents=True, exist_ok=True)
        saved = 0
        idx = 0
        while True:
            if cancel is not None and cancel.is_set():
                break
            ok, fr = cap.read()
            if not ok:
                break
            if idx in picked:
                ok_enc, buf = cv2.imencode(
                    ".jpg", fr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                if ok_enc:
                    saved += 1
                    (dest / f"{saved:05d}.jpg").write_bytes(buf.tobytes())
            idx += 1
            if on_progress is not None and idx % 30 == 0:
                on_progress(0.5 + 0.5 * idx / max(1, total), saved)
        return saved, len(picked)
    finally:
        cap.release()


def video_frames_dir(video_path, project_root):
    """抽帧输出目录：固定标准化到 <项目>/images/video/<视频名>，重名自动加序号。"""
    parent = Path(project_root) / "images" / "video"
    return unique_dir(parent, Path(video_path).stem)
