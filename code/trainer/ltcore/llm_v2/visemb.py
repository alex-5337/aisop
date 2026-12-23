"""通用视觉外观特征：复用本地 ReID 模型，对裁剪图做多方向旋转特征平均。

单方向 ReID 特征对旋转很敏感（实测同图旋转 90° 余弦仅约 0.63）；
按 45° 步长做 8 向旋转平均后，对 45° 倍数的旋转完全不变，任意角度实测余弦约 0.89，
可作为候选聚类与类别原型匹配的主特征。模型不可用时全部返回 None，调用方退回哈希/几何。
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
from PIL import Image

from .imaging import _obs_crop_im

VISEMB_ROTATIONS = 8  # 45° 步长 8 向旋转平均（默认值，前端「高级参数」可调）
VISEMB_WORKERS = 4    # 本地推理线程上限：实测 4 线程最优，线程再多因推理争用反而变慢；
                      # 实际并发 = min(前端大模型并发数, 该上限)，不另设并发开关


def _unit(vec):
    if vec is None:
        return None
    try:
        a = np.asarray(vec, dtype="float32").reshape(-1)
    except Exception:
        return None
    if a.size == 0 or not np.all(np.isfinite(a)):
        return None
    n = float(np.linalg.norm(a))
    if n <= 1e-6:
        return None
    return a / n


def _rotate_image(im, angle):
    if not angle:
        return im
    return im.rotate(angle, resample=Image.BILINEAR, expand=True)


def embed_crop_rotation_avg(im, embed_fn, rotations=VISEMB_ROTATIONS):
    """对裁剪图按等角步长旋转后分别提取特征并求单位均值；embed_fn(im)->向量或 None。"""
    k = max(1, int(rotations))
    vecs = []
    for i in range(k):
        view = im if i == 0 else _rotate_image(im, 360.0 * i / k)
        try:
            v = embed_fn(view)
        except Exception:
            v = None
        u = _unit(v)
        if u is not None:
            vecs.append(u)
    if not vecs:
        return None
    return _unit(np.sum(vecs, axis=0))


def load_obs_embeddings(obs_list, project_root=None, img_cache=None, on_log=None,
                        progress=None, cancel=None, rotations=None, workers=None):
    """为每个观测框提取旋转鲁棒外观向量存入 o['emb']；模型不可用时返回 False。

    rotations 为旋转平均方向数（前端高级参数可调，缺省 8）；
    workers 复用前端大模型并发数，本地推理按实测最优线程数封顶。
    """
    k = max(1, int(rotations or VISEMB_ROTATIONS))
    for o in obs_list:
        o["emb"] = None
    if not obs_list:
        return True
    try:
        from ..llm.tracking import _reid_embed, _reid_session
        sess = _reid_session()
    except Exception:
        sess = None
    if sess is None:
        if on_log:
            on_log("外观模型不可用，跳过视觉原型特征（退回几何/哈希）")
        return False
    if progress is not None:
        progress.update({"stage": "merge", "label": "按品类合并 · 外观特征",
                         "done": 0, "total": len(obs_list)})

    def _embed_im(im):
        # 裁剪图已含 5% 留边，这里不再二次扩边
        return _reid_embed(im, [0.0, 0.0, 1.0, 1.0], sess, pad=0.0)

    n_ok = 0
    total = len(obs_list)
    t0 = time.time()

    def _job(o):
        if cancel is not None and cancel.is_set():
            return False
        try:
            im = _obs_crop_im(o, img_cache, project_root)
            if im is None:
                return False
            o["emb"] = embed_crop_rotation_avg(im, _embed_im, rotations=k)
            return o["emb"] is not None
        except Exception:
            o["emb"] = None
            return False

    n_threads = max(1, min(int(workers or VISEMB_WORKERS), VISEMB_WORKERS, total))
    with ThreadPoolExecutor(max_workers=n_threads) as ex:
        futs = [ex.submit(_job, o) for o in obs_list]
        done = 0
        for fut in as_completed(futs):
            try:
                if fut.result():
                    n_ok += 1
            except Exception:
                pass
            done += 1
            if progress is not None and (done % 10 == 0 or done == total):
                progress["done"] = done
    if on_log:
        on_log("外观特征：%d/%d 框（ReID %d 向旋转平均，用时 %.1fs）"
               % (n_ok, total, k, time.time() - t0))
    return True