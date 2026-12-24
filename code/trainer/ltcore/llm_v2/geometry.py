"""检测框几何工具、匈牙利匹配与几何短轨构建。"""

from __future__ import annotations

import hashlib
import math
import numpy as np

from PIL import ImageDraw
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from ..config import ONTOLOGY_FIELDS
from ..keyframes import split_images_by_source
from ..llm import _iou

from .prompts import DETECT_MISS_PROMPT, DETECT_PROMPT, GEOM_GAP_FRAMES

def _norm_xywh_from_xyxy(vals, im_w=None, im_h=None):
    """接受 0~1000 / 0~1 / 原图像素坐标的 xyxy，统一成归一化 x,y,w,h。

    提示词约定模型输出 0~1000 归一化整数：mx 在 (1.5, 1000] 一律按 /1000；
    mx>1000 才视为原图像素（必须给 im_w/im_h 才能换算，否则无法判定，按 /1000 兜底再 clamp）。
    """
    try:
        x1, y1, x2, y2 = [float(v) for v in vals[:4]]
    except Exception:
        return None
    mx = max(x1, y1, x2, y2)
    if mx > 1.5:
        if mx > 1000.0 and im_w and im_h:
            x1, x2 = x1 / float(im_w), x2 / float(im_w)
            y1, y2 = y1 / float(im_h), y2 / float(im_h)
        else:
            x1, y1, x2, y2 = x1 / 1000.0, y1 / 1000.0, x2 / 1000.0, y2 / 1000.0
    x1, x2 = sorted((max(0.0, min(1.0, x1)), max(0.0, min(1.0, x2))))
    y1, y2 = sorted((max(0.0, min(1.0, y1)), max(0.0, min(1.0, y2))))
    w, h = x2 - x1, y2 - y1
    if w < 0.003 or h < 0.003:
        return None
    return [x1, y1, w, h]


def _parse_detections(obj, im_w, im_h):
    """解析找框响应为 [{box:[x,y,w,h], confidence:high|low, meta:{本质属性}}]。"""
    if isinstance(obj, dict):
        items = obj.get("objects") or obj.get("detections") or obj.get("boxes") or []
    elif isinstance(obj, list):
        items = obj
    else:
        items = []
    out = []
    for it in items if isinstance(items, list) else []:
        if not isinstance(it, dict):
            continue
        raw = it.get("box") or it.get("bbox") or it.get("bbox_2d")
        if not isinstance(raw, (list, tuple)) or len(raw) != 4:
            continue
        box = _norm_xywh_from_xyxy(raw, im_w, im_h)
        if not box:
            continue
        conf = str(it.get("confidence") or "high").strip().lower()
        if conf not in ("high", "low"):
            conf = "high" if conf in ("medium", "mid", "normal") else "low"
        mt = it.get("meta") if isinstance(it.get("meta"), dict) else {}
        meta = {k: str(mt.get(k, "") or "").strip()[:40] for k in ONTOLOGY_FIELDS}
        out.append({"box": box, "confidence": conf,
                    "meta": {k: v for k, v in meta.items() if v}})
    # 只清理同一次输出内部几乎完全重叠的重复框（不跨两次读取做并集）。
    keep = []
    for d in out:
        if any(_iou(d["box"], k["box"]) >= 0.85 for k in keep):
            continue
        keep.append(d)
    return keep


def _draw_detect_boxes(im, dets):
    d = ImageDraw.Draw(im)
    W, H = im.size
    for i, b in enumerate(dets, 1):
        x, y, w, h = b["box"]
        d.rectangle([x * W, y * H, (x + w) * W, (y + h) * H], outline=(255, 0, 0), width=3)
        d.text((x * W + 4, y * H + 4), str(i), fill=(255, 255, 0))
    return im


def _v2_detect_sig(path, cfg, prompt=None):
    st = Path(path).stat()
    raw = "%s|%s|%s|%s|%d|%d" % (prompt or DETECT_PROMPT, DETECT_MISS_PROMPT,
                                 cfg.get("model", ""), cfg.get("base_url", ""),
                                 st.st_size, st.st_mtime_ns)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def _bbox_center(b):
    return b[0] + b[2] / 2.0, b[1] + b[3] / 2.0


def _bbox_area(b):
    return max(1e-12, float(b[2]) * float(b[3]))


def _geom_score(pred, cand):
    """相邻帧匹配分：IoU、中心距/尺度、面积比。不合格返回 None。"""
    iou = _iou(pred, cand)
    a1, a2 = _bbox_area(pred), _bbox_area(cand)
    sim = min(a1, a2) / max(a1, a2)
    if sim < 0.35:
        return None
    asp1 = float(pred[2]) / max(float(pred[3]), 1e-6)
    asp2 = float(cand[2]) / max(float(cand[3]), 1e-6)
    if max(asp1, asp2) / max(min(asp1, asp2), 1e-6) > 2.5:
        return None
    cx1, cy1 = _bbox_center(pred)
    cx2, cy2 = _bbox_center(cand)
    d = math.hypot(cx1 - cx2, cy1 - cy2)
    scale = max(math.sqrt(a1), math.sqrt(a2), 1e-6)
    nd = d / scale
    if nd > 1.2:
        return None
    if iou < 0.02:
        return None
    if iou < 0.05 and nd > 0.6:
        return None
    return 0.55 * iou + 0.30 * max(0.0, 1.0 - nd) + 0.15 * sim


def _predict_box(tr, t):
    """按最后位置 + 匀速速度外推 t 帧的框（归一化 x,y,w,h，clamp 到画面内）。"""
    b = tr["last_box"]
    dt = max(0, t - tr["last_t"])
    vx, vy = tr.get("vel", (0.0, 0.0))
    x = max(0.0, min(1.0 - b[2], b[0] + vx * dt))
    y = max(0.0, min(1.0 - b[3], b[1] + vy * dt))
    return [x, y, b[2], b[3]]


def _hungarian_pairs(scores):
    """scores: list[list[float]] (0 表示不可配)。返回 [(ri,ci)] 且 score>0。"""
    n = len(scores)
    m = len(scores[0]) if n else 0
    if not n or not m:
        return []
    try:
        from scipy.optimize import linear_sum_assignment
        cost = np.array([[-s for s in row] for row in scores], dtype=float)
        ri, ci = linear_sum_assignment(cost)
        return [(int(i), int(j)) for i, j in zip(ri, ci) if scores[int(i)][int(j)] > 0]
    except Exception:
        pairs = []
        used_r, used_c = set(), set()
        cand = sorted(((scores[i][j], i, j) for i in range(n) for j in range(m)
                       if scores[i][j] > 0), reverse=True)
        for s, i, j in cand:
            if i in used_r or j in used_c:
                continue
            used_r.add(i); used_c.add(j); pairs.append((i, j))
        return pairs


def build_geometry_tracklets(frame_dets, geom_gap=GEOM_GAP_FRAMES):
    """逐帧框 → 短轨：相邻帧/短缺口的几何 1:1 匹配（匈牙利）。纯函数。

    frame_dets: list[list[{box,confidence}]] 按序列帧序。
    返回 track 列表，每条 {uid,members:[{fi,box,confidence}],start,end...}。
    匹配不看类名。几何歧义（最佳与次佳接近）不做匹配，各自成轨，同类一致性交给词典。
    """
    tracks = []
    next_uid = 0

    def new_track(t, det):
        nonlocal next_uid
        tr = {"uid": next_uid, "members": [{"fi": t, "box": list(det["box"]),
                                             "confidence": det.get("confidence", "high"),
                                             "crop": det.get("crop"),
                                             "meta": dict(det.get("meta") or {})}],
              "last_t": t, "last_box": list(det["box"]), "vel": (0.0, 0.0),
              "links": []}
        next_uid += 1
        tracks.append(tr)
        return tr

    for t, dets in enumerate(frame_dets):
        dets = dets or []
        cand_idx = [i for i, tr in enumerate(tracks)
                    if 0 < t - tr["last_t"] <= geom_gap]
        scores = [[0.0] * len(dets) for _ in cand_idx]
        for ii, ti in enumerate(cand_idx):
            tr = tracks[ti]
            pred = _predict_box(tr, t)
            for j, d in enumerate(dets):
                s = _geom_score(pred, d["box"])
                if s is not None:
                    scores[ii][j] = s
        pairs = _hungarian_pairs(scores)
        # 几何歧义：该轨迹有另一个分数接近的候选框 → 此次不配，各自成轨
        ambig = set()
        for ii, j in pairs:
            row = scores[ii]
            best = row[j]
            alts = sorted((s for k, s in enumerate(row) if k != j and s > 0), reverse=True)
            if alts and alts[0] >= best * 0.9:
                ambig.add((ii, j))
        pairs = [(ii, j) for ii, j in pairs if (ii, j) not in ambig]
        matched_j = set()
        for ii, j in pairs:
            tr = tracks[cand_idx[ii]]
            det = dets[j]
            old = tr["last_box"]
            dt = t - tr["last_t"]
            if dt > 0:
                oc = _bbox_center(old); nc = _bbox_center(det["box"])
                vx = (nc[0] - oc[0]) / dt; vy = (nc[1] - oc[1]) / dt
                tr["vel"] = (0.5 * tr["vel"][0] + 0.5 * vx, 0.5 * tr["vel"][1] + 0.5 * vy)
            tr["members"].append({"fi": t, "box": list(det["box"]),
                                  "confidence": det.get("confidence", "high"),
                                  "crop": det.get("crop"),
                                  "meta": dict(det.get("meta") or {})})
            tr["last_t"] = t; tr["last_box"] = list(det["box"])
            matched_j.add(j)
        for j, det in enumerate(dets):
            if j not in matched_j:
                new_track(t, det)
    for tr in tracks:
        tr["start"] = tr["members"][0]["fi"]
        tr["end"] = tr["members"][-1]["fi"]
    return tracks


def _median_area(tr):
    a = sorted(_bbox_area(m["box"]) for m in tr["members"])
    return a[len(a) // 2] if a else 1e-12


def _track_initial_meta(tr):
    """轨迹的找框初判属性：取框面积最大（细节最可见）且带属性的成员 meta。确定性。"""
    best, best_area = {}, -1.0
    for m in tr["members"]:
        mt = m.get("meta") or {}
        if not mt:
            continue
        a = _bbox_area(m["box"])
        if a > best_area:
            best, best_area = mt, a
    return dict(best)


def _group_sequences(images, project_root):
    vg, photos = split_images_by_source(images, project_root)
    seqs = [sorted(v) for v in vg.values() if v]
    seqs += [[p] for p in photos]
    return seqs


def _safe_rel(display_name, p):
    try:
        return str(display_name(p))
    except Exception:
        return Path(p).name


def _run_pool(jobs, fn, w, cancel, progress=None, on_log=None, log_every=10, label=""):
    """并发跑 jobs（fn(job)->result），统一进度/取消/异常隔离。

    取消用 shutdown(wait=False, cancel_futures=True)，不等在跑的长请求；返回 {job: result|Exception}。
    """
    out = {}
    if not jobs:
        return out
    ex = ThreadPoolExecutor(max_workers=w)
    try:
        futs = {ex.submit(fn, j): j for j in jobs}
        done = 0
        for fut in as_completed(futs):
            j = futs[fut]; done += 1
            if progress is not None:
                progress["done"] = done
            if cancel.is_set():
                break
            try:
                out[j] = fut.result()
            except Exception as e:
                out[j] = e
            if on_log and log_every and (done % log_every == 0 or done == len(futs)):
                on_log("%s %d/%d" % (label, done, len(futs)))
    finally:
        ex.shutdown(wait=False, cancel_futures=True)
    return out


def _area(box):
    try:
        return max(1e-12, float(box[2]) * float(box[3]))
    except Exception:
        return 1e-12


def _contain(a, b):
    """交集 / 较小框面积。"""
    ax, ay, aw, ah = [float(v) for v in a[:4]]
    bx, by, bw, bh = [float(v) for v in b[:4]]
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    smaller = min(aw * ah, bw * bh)
    return inter / smaller if smaller > 0 else 0.0
