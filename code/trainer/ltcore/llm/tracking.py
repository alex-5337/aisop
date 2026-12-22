"""ReID / 光流 / ViT 跟踪与轨迹聚合。"""

import numpy as np
import time

from PIL import Image
from pathlib import Path
from ..config import normalize_track_cfg
from ..paths import MODELS_DIR

from .parsing import _iou

_REID_TRIED = False


_REID_SESS = None


_REID_BACKEND = ""


_REID_INPUT = ""


_REID_OUTPUT = ""


_REID_MEAN = np.array([0.485, 0.456, 0.406], dtype="float32")


_REID_STD = np.array([0.229, 0.224, 0.225], dtype="float32")


def _reid_session():
    """加载 OpenCV Zoo 的 YouTu ReID 外观模型（models/person_reid_youtu.onnx）：
    给每个候选框算外观指纹，跨帧判断“是不是同一件东西”。
    优先 ONNX Runtime CUDA（4080 加速），不行退 CPU，再不行退 OpenCV DNN；模型缺失返回 None。"""
    global _REID_TRIED, _REID_SESS, _REID_BACKEND, _REID_INPUT, _REID_OUTPUT
    if _REID_TRIED:
        return _REID_SESS
    _REID_TRIED = True
    p = MODELS_DIR / "person_reid_youtu.onnx"
    if not p.exists():
        return None
    try:
        _add_cuda_dlls()
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.log_severity_level = 3
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = ort.InferenceSession(str(p), sess_options=so, providers=[
            "CUDAExecutionProvider", "CPUExecutionProvider"])
        _REID_INPUT = sess.get_inputs()[0].name
        _REID_OUTPUT = sess.get_outputs()[0].name
        _REID_BACKEND = "GPU 加速" if "CUDAExecutionProvider" in sess.get_providers() else "CPU"
        _REID_SESS = ("ort", sess)
        return _REID_SESS
    except Exception:
        pass
    try:
        import cv2
        _REID_SESS = ("cv2", cv2.dnn.readNetFromONNX(str(p)))
        _REID_BACKEND = "CPU（OpenCV DNN）"
        return _REID_SESS
    except Exception:
        _REID_SESS = None
        return None


def _reid_embed(im, bbox, sess_info, pad=0.05):
    """裁出候选框（四周略留边）→ 128×256 → 归一化 → 模型输出外观指纹（单位向量，余弦相似度=像不像）。"""
    W, H = im.size
    x, y, w, h = bbox
    x1 = int(max(0, (x - pad * w) * W))
    y1 = int(max(0, (y - pad * h) * H))
    x2 = int(min(W, (x + w + pad * w) * W))
    y2 = int(min(H, (y + h + pad * h) * H))
    crop = im.crop((x1, y1, max(x1 + 2, x2), max(y1 + 2, y2))).resize((128, 256), Image.BILINEAR)
    arr = (np.asarray(crop, dtype="float32") / 255.0 - _REID_MEAN) / _REID_STD
    arr = np.ascontiguousarray(arr.transpose(2, 0, 1)[None, ...])
    kind, obj = sess_info
    if kind == "ort":
        f = obj.run([_REID_OUTPUT], {_REID_INPUT: arr})[0].reshape(-1)
    else:
        obj.setInput(arr)
        f = obj.forward().reshape(-1)
    f = np.asarray(f, dtype="float32")
    return f / (float(np.linalg.norm(f)) + 1e-9)


def _reid_frame_embeddings(keys, frame_boxes, on_log=None):
    """为所有锚点帧的定位框提取外观指纹；返回与 frame_boxes 同结构的 [[vec, ...], ...]。
    模型不可用/出错返回 None（调用方退回纯位置规则）。"""
    sess_info = _reid_session()
    if sess_info is None:
        return None
    t0 = time.time()
    out, done = [], 0
    total = sum(len(b or []) for b in frame_boxes)
    try:
        for k, boxes in zip(keys, frame_boxes):
            if not boxes:
                out.append([])
                continue
            im = Image.open(k).convert("RGB")
            embs = []
            for b in boxes:
                try:
                    embs.append(_reid_embed(im, b["bbox"], sess_info))
                except Exception:
                    embs.append(np.zeros(768, dtype="float32"))
                done += 1
            out.append(embs)
    except Exception:
        return None
    if on_log:
        on_log(f"外观特征提取完成：{total} 个候选框，用时 {time.time() - t0:.1f}s（{_REID_BACKEND}）")
    return out


def _aggregate_tracks_geom(frame_boxes, max_gap=None, tuning=None):
    """纯位置规则的跨帧聚合（外观模型不可用时的兜底）：位置/大小高度一致才续上。
    max_gap 为 None 表示不限（轨迹一直留在内存里）。"""
    tt = normalize_track_cfg(tuning)
    iou_thr = tt["iou_thr"]
    dist_thr = tt["dist_thr"]
    area_max = tt["area_max"]
    near_max = 1.0 + (area_max - 1.0) * 0.35
    tracks, active = [], []
    for fi, boxes in enumerate(frame_boxes):
        if max_gap is not None:
            active = [ti for ti in active if fi - tracks[ti]["last"] <= max_gap]
        used = set()
        for b in boxes or []:
            bx, by, bw, bh = b["bbox"]
            bcx, bcy = bx + bw / 2.0, by + bh / 2.0
            barea = max(1e-6, bw * bh)
            best, best_sc = None, 0.0
            for ti in active:
                if ti in used:
                    continue
                t = tracks[ti]
                lx, ly, lw, lh = t["last_box"]
                larea = max(1e-6, lw * lh)
                iou = _iou(b["bbox"], t["last_box"])
                area_r = max(barea / larea, larea / barea)
                dist = ((bcx - (lx + lw / 2.0)) ** 2 + (bcy - (ly + lh / 2.0)) ** 2) ** 0.5
                sc = 0.0
                if iou >= iou_thr and area_r <= area_max:
                    sc = 1.0 + iou
                elif dist <= dist_thr and area_r <= near_max:
                    sc = 0.6 - dist
                if sc > best_sc:
                    best, best_sc = ti, sc
            if best is None:
                tracks.append({"members": [(fi, b)], "last": fi, "last_box": b["bbox"]})
                active.append(len(tracks) - 1)
                used.add(len(tracks) - 1)
            else:
                t = tracks[best]
                t["members"].append((fi, b))
                t["last"] = fi
                t["last_box"] = b["bbox"]
                used.add(best)
    return tracks


def aggregate_tracks(frame_boxes, max_gap=None, images=None, on_log=None, tuning=None):
    """阶段2 跨帧实例聚合：把逐帧定位框串成实例轨迹（同一件物品跨帧只算一个实例）。
    外观模型（OpenCV Zoo YouTu ReID）可用时：给每个框算 768 维外观指纹，
    用「外观相似度 + 运动预测/位置重合」算配对得分，匈牙利算法做全局最优分配：
    同一件物品被遮挡/看漏后再出现，或位置有位移（拿起/移动/镜头晃），外观像就能续上；
    同帧两个长得一模一样的相邻物品，则由位置预测区分，避免认错。
    模型不可用时退回纯位置规则（IoU/中心位移阈值）。
    max_gap 为 None 表示不限：所有轨迹一直留在内存里，随时可被外观模型认回；
    长间隔（超过 4 个锚点）时位置判断只认框重合（IoU），不再用中心距离硬凑，且运动外推只用近期速度。"""
    tt = normalize_track_cfg(tuning)
    embs_all = _reid_frame_embeddings(images, frame_boxes, on_log=on_log) if images else None
    if embs_all is None:
        if on_log and images:
            on_log("跨帧聚合：外观模型不可用，改回位置匹配")
        return _aggregate_tracks_geom(frame_boxes, max_gap=max_gap, tuning=tt)
    try:
        from scipy.optimize import linear_sum_assignment
    except Exception:
        return _aggregate_tracks_geom(frame_boxes, max_gap=max_gap, tuning=tt)

    def _predict_box(t, fi):
        """按最后两帧的中心速度外推当前位置（只对短间隔外推，长间隔直接用最后位置，避免速度外推跑飞）。"""
        lx, ly, lw, lh = t["last_box"]
        cx, cy = lx + lw / 2.0, ly + lh / 2.0
        hist = t["hist"]
        if len(hist) >= 2:
            f1, x1, y1 = hist[-1]
            f2, x2, y2 = hist[-2]
            df = f1 - f2
            gap = fi - f1
            if df > 0 and gap <= 4:
                cx += (x1 - x2) / df * gap
                cy += (y1 - y2) / df * gap
        return [cx - lw / 2.0, cy - lh / 2.0, lw, lh]

    W_APP, APP_ONLY_MIN, BIG = tt["reid_weight"], tt["reid_match_thr"], 1e6
    iou_thr, dist_thr = tt["iou_thr"], tt["dist_thr"]
    area_max = tt["area_max"]
    near_max = 1.0 + (area_max - 1.0) * 0.35
    dist_scale = max(0.02, dist_thr)
    tracks, active = [], []
    for fi, boxes in enumerate(frame_boxes):
        boxes = boxes or []
        if max_gap is not None:
            active = [ti for ti in active if fi - tracks[ti]["last"] <= max_gap]
        nT, nD = len(active), len(boxes)
        if not nD:
            continue
        det_embs = embs_all[fi]
        geom_ok = np.zeros((nT, nD), bool)
        shape_ok = np.zeros((nT, nD), bool)
        gscore = np.zeros((nT, nD), dtype="float32")
        appsim = np.zeros((nT, nD), dtype="float32")
        for r, ti in enumerate(active):
            t = tracks[ti]
            gap = fi - t["last"]
            pred = _predict_box(t, fi)
            lx, ly, lw, lh = t["last_box"]
            larea = max(1e-9, lw * lh)
            laspect = max(1e-6, lw / max(1e-6, lh))
            lcx, lcy = lx + lw / 2.0, ly + lh / 2.0
            pcx, pcy = pred[0] + pred[2] / 2.0, pred[1] + pred[3] / 2.0
            for c, b in enumerate(boxes):
                bb = b["bbox"]
                barea = max(1e-9, bb[2] * bb[3])
                size_r = max(barea / larea, larea / barea)
                baspect = max(1e-6, bb[2] / max(1e-6, bb[3]))
                aspect_r = max(baspect / laspect, laspect / baspect)
                # 只凭外观认回时也要求框大小/长宽比接近，避免把整箱/手/大框认成小包装
                shape_ok[r, c] = (size_r <= area_max and aspect_r <= 1.8)
                iou = max(_iou(bb, t["last_box"]), _iou(bb, pred))
                bcx, bcy = bb[0] + bb[2] / 2.0, bb[1] + bb[3] / 2.0
                dist = min(((bcx - lcx) ** 2 + (bcy - lcy) ** 2) ** 0.5,
                           ((bcx - pcx) ** 2 + (bcy - pcy) ** 2) ** 0.5)
                if gap <= 4:
                    geom_ok[r, c] = ((iou >= iou_thr and size_r <= area_max)
                                     or (dist <= dist_thr and size_r <= near_max))
                else:
                    # 隔得久（遮挡/离场后重认）：位置只认框基本重合，不靠中心距离硬凑；
                    # 位置变了则只走下面的外观认回
                    geom_ok[r, c] = (iou >= iou_thr and size_r <= area_max)
                gscore[r, c] = max(iou, 0.8 * float(np.exp(-(dist / dist_scale) ** 2)))
                appsim[r, c] = float(np.dot(det_embs[c], t["emb"]))
        # 已被某条轨迹在位置上“认领”的框，别的轨迹不能再只凭外观抢走（防止相邻同款件串号）
        claimed = geom_ok.any(axis=0) if nT else np.zeros(nD, bool)
        cost = np.full((nT, nD), BIG, dtype="float64")
        for r in range(nT):
            gap = fi - tracks[active[r]]["last"]
            for c in range(nD):
                if geom_ok[r, c]:
                    cost[r, c] = -(W_APP * appsim[r, c] + (1.0 - W_APP) * float(gscore[r, c]))
                elif (not claimed[c]) and shape_ok[r, c] and appsim[r, c] >= APP_ONLY_MIN:
                    # 位置对不上但外观明显是同款：允许续上，间隔越久越谨慎
                    cost[r, c] = -(0.55 * float(appsim[r, c]) * (0.85 if gap > 1 else 1.0))
        assigned_d = set()
        if nT:
            rd, cd = linear_sum_assignment(cost)
            for r, c in zip(rd, cd):
                if cost[r, c] >= BIG / 2.0:
                    continue
                ti = active[r]
                t = tracks[ti]
                b = boxes[c]
                bb = b["bbox"]
                t["members"].append((fi, b))
                t["last"] = fi
                t["last_box"] = bb
                cx, cy = bb[0] + bb[2] / 2.0, bb[1] + bb[3] / 2.0
                t["hist"].append((fi, cx, cy))
                t["emb"] = t["emb"] * 0.7 + det_embs[c] * 0.3
                t["emb"] = t["emb"] / (float(np.linalg.norm(t["emb"])) + 1e-9)
                assigned_d.add(c)
        for c, b in enumerate(boxes):
            if c in assigned_d:
                continue
            bb = b["bbox"]
            cx, cy = bb[0] + bb[2] / 2.0, bb[1] + bb[3] / 2.0
            tracks.append({"members": [(fi, b)], "last": fi, "last_box": bb,
                           "hist": [(fi, cx, cy)], "emb": det_embs[c].copy()})
            active.append(len(tracks) - 1)
    return tracks


def _gray_small(path, max_side=640):
    """读灰度图并缩到长边 ≤ max_side（本地跟踪用，纯 CPU、零 token）。"""
    import cv2
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if g is None:
        return None
    h, w = g.shape[:2]
    s = max_side / float(max(w, h))
    if s < 1.0:
        g = cv2.resize(g, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    return g


def _crop_points(gray, box):
    """在框内提角点（供 LK 光流跟踪）。"""
    import cv2
    H, W = gray.shape[:2]
    x, y, w, h = box
    x1, y1 = max(0, int(x * W)), max(0, int(y * H))
    x2, y2 = min(W, int((x + w) * W)), min(H, int((y + h) * H))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    pts = cv2.goodFeaturesToTrack(gray[y1:y2, x1:x2], maxCorners=60,
                                  qualityLevel=0.01, minDistance=3)
    if pts is None or len(pts) < 4:
        return None
    return pts.reshape(-1, 2).astype("float32") + np.array([x1, y1], dtype="float32")


def _lk_step(prev_g, next_g, box, pts):
    """LK 光流推一帧：返回 (新框, 新特征点, 是否仍可信)。"""
    import cv2
    H, W = prev_g.shape[:2]
    p0 = pts.reshape(-1, 1, 2).astype("float32")
    nxt, st, _err = cv2.calcOpticalFlowPyrLK(prev_g, next_g, p0, None,
                                             winSize=(21, 21), maxLevel=3)
    back, st2, _e2 = cv2.calcOpticalFlowPyrLK(next_g, prev_g, nxt, None,
                                              winSize=(21, 21), maxLevel=3)
    ok = (st.ravel() == 1) & (st2.ravel() == 1)
    fb = np.abs(back.reshape(-1, 2) - pts).max(axis=1)
    ok &= fb < 1.5
    if ok.sum() < 3 or ok.mean() < 0.35:
        return None, pts, False
    d = (nxt.reshape(-1, 2)[ok] - pts[ok]).mean(axis=0)
    dx, dy = float(d[0]) / W, float(d[1]) / H
    x, y, w, h = box
    if abs(dx) > 0.12 or abs(dy) > 0.12:
        return None, pts, False
    nb = [x + dx, y + dy, w, h]
    if nb[0] < -0.08 or nb[1] < -0.08 or nb[0] + w > 1.08 or nb[1] + h > 1.08:
        return None, pts, False
    return nb, nxt.reshape(-1, 2)[ok].astype("float32"), True


def _vit_net():
    """加载 ViT 跟踪模型（vitTracker.onnx，0.7MB，随程序放在 trainer/models/）；不可用返回 None。"""
    global _VIT_NET, _VIT_TRIED
    if _VIT_TRIED:
        return _VIT_NET
    _VIT_TRIED = True
    try:
        import cv2
        p = MODELS_DIR / "vitTracker.onnx"
        if p.exists():
            _VIT_NET = cv2.dnn.readNetFromONNX(str(p))
    except Exception:
        _VIT_NET = None
    return _VIT_NET


_VIT_TRIED = False


_VIT_NET = None


_VIT_GPU_TRIED = False


_VIT_GPU_SESS = None


_VIT_GPU_NAME = ""


def _add_cuda_dlls():
    """把 PyTorch 自带的 CUDA/cuDNN 运行库目录加进搜索路径，ONNX Runtime 才能加载 CUDA 加速。"""
    import os
    try:
        import torch
        lib = Path(torch.__file__).resolve().parent / "lib"
        if lib.exists():
            try:
                os.add_dll_directory(str(lib))
            except Exception:
                pass
            os.environ["PATH"] = str(lib) + os.pathsep + os.environ.get("PATH", "")
    except Exception:
        pass


def _vit_gpu_session():
    """加载 ViT 跟踪模型的 GPU 版会话（ONNX Runtime CUDA，走 4080）；不可用返回 None。"""
    global _VIT_GPU_TRIED, _VIT_GPU_SESS, _VIT_GPU_NAME
    if _VIT_GPU_TRIED:
        return _VIT_GPU_SESS
    _VIT_GPU_TRIED = True
    try:
        p = MODELS_DIR / "vitTracker.onnx"
        if not p.exists():
            return None
        _add_cuda_dlls()
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = ort.InferenceSession(str(p), sess_options=so, providers=[
            "CUDAExecutionProvider", "CPUExecutionProvider"])
        if "CUDAExecutionProvider" not in sess.get_providers():
            return None
        try:
            import torch
            if torch.cuda.is_available():
                _VIT_GPU_NAME = torch.cuda.get_device_name(0)
        except Exception:
            pass
        _VIT_GPU_SESS = sess
    except Exception:
        _VIT_GPU_SESS = None
    return _VIT_GPU_SESS


def _vit_blob(img_bgr, size, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
    """剪裁图 → 128/256 见方 → 按 OpenCV TrackerVit 同样方式归一化成 NCHW。"""
    import cv2
    im = cv2.resize(img_bgr, size, interpolation=cv2.INTER_LINEAR).astype("float32")
    m = np.array(mean, dtype="float32") * 255.0
    s = np.array(std, dtype="float32") * 255.0
    im = (im - m) / s
    return np.ascontiguousarray(im.transpose(2, 0, 1)[None, ...])


def _vit_crop(src, box, factor):
    """按 OpenCV 实现裁出以框中心为中心的正方形（四周黑边补齐）。"""
    import cv2
    import math
    x, y, w, h = box
    crop_sz = int(math.ceil(math.sqrt(w * h) * factor))
    x1 = x + int((w - crop_sz) / 2)
    x2 = x1 + crop_sz
    y1 = y + int((h - crop_sz) / 2)
    y2 = y1 + crop_sz
    H, W = src.shape[:2]
    x1_pad, y1_pad = max(0, -x1), max(0, -y1)
    x2_pad, y2_pad = max(0, x2 - W + 1), max(0, y2 - H + 1)
    roi = src[y1 + y1_pad:y2 - y2_pad, x1 + x1_pad:x2 - x2_pad]
    dst = cv2.copyMakeBorder(roi, y1_pad, y2_pad, x1_pad, x2_pad,
                             cv2.BORDER_CONSTANT, value=0)
    return dst, crop_sz


class _VitTrackerGPU:
    """ViT 跟踪器（GPU 推理版）：逻辑与 OpenCV TrackerVit 完全一致，只是把网络放到 ONNX Runtime CUDA 上跑。
    接口与 cv2.TrackerVit 对齐：init(img, rect) / update(img) -> (ok, rect) / getTrackingScore()。"""

    def __init__(self, sess, score_thr=0.20):
        import math
        self.sess = sess
        self.score_thr = float(score_thr)
        i = np.arange(1, 17, dtype="float32")
        v = 0.5 * (1 - np.cos(2 * math.pi / 17.0 * i))
        self.hann = v[:, None] * v[None, :]
        self.template = None
        self.rect = [0, 0, 1, 1]
        self.score = 0.0

    def init(self, img, rect):
        crop, _ = _vit_crop(img, rect, 2)
        self.template = _vit_blob(crop, (128, 128))
        self.rect = [int(v) for v in rect]
        return True

    def update(self, img):
        import math
        crop, crop_size = _vit_crop(img, self.rect, 4)
        search = _vit_blob(crop, (256, 256))
        outs = self.sess.run(None, {"template": self.template, "search": search})
        conf = outs[0].reshape(16, 16) * self.hann
        size_map = outs[1].reshape(2, 16, 16)
        off_map = outs[2].reshape(2, 16, 16)
        idx = int(np.argmax(conf))
        my, mx = divmod(idx, 16)
        self.score = float(conf[my, mx])
        if self.score < self.score_thr:
            return False, tuple(self.rect)
        cx = (mx + float(off_map[0, my, mx])) / 16.0
        cy = (my + float(off_map[1, my, mx])) / 16.0
        w = float(size_map[0, my, mx])
        h = float(size_map[1, my, mx])
        x0 = self.rect[0] + int((self.rect[2] - crop_size) / 2)
        y0 = self.rect[1] + int((self.rect[3] - crop_size) / 2)
        rect = [math.floor((cx - w / 2.0) * crop_size + x0),
                math.floor((cy - h / 2.0) * crop_size + y0),
                math.floor(w * crop_size), math.floor(h * crop_size)]
        H, W = img.shape[:2]
        mx_, my_ = min(10, W), min(10, H)
        x1 = min(max(0, rect[0]), W - mx_)
        y1 = min(max(0, rect[1]), H - my_)
        x2 = min(max(mx_, rect[0] + rect[2]), W)
        y2 = min(max(my_, rect[1] + rect[3]), H)
        self.rect = [x1, y1, max(mx_, x2 - x1), max(my_, y2 - y1)]
        return True, tuple(self.rect)

    def getTrackingScore(self):
        return self.score


def propagate_local_boxes(keys, frames, images, display_name, on_log=None, score_thr=0.20):
    """方法2：AI 只看锚点帧，锚点之间的帧由本地跟踪把框补上（零 token）。
    默认用 OpenCV ViT 跟踪器（TrackerVit，带置信度，外观变了也能跟住）；模型缺失时退回 LK 光流。
    score_thr 为跟踪置信度阈值（低于它就当跟丢，来自界面「高级参数」）。
    返回 (frames, 跟出框帧数, 跟丢/空帧数)；跟丢的帧保持空，标注阶段补标兜底。"""
    score_thr = float(score_thr)
    try:
        import cv2
    except Exception:
        if on_log:
            on_log("本地跟踪跳过：未安装 OpenCV")
        return frames, 0, 0
    gpu_sess = _vit_gpu_session()
    net = None if gpu_sess is not None else _vit_net()
    if on_log:
        if gpu_sess is not None:
            ginfo = f"（GPU 加速：{_VIT_GPU_NAME or 'CUDA'}）"
            on_log(f"本地跟踪器：ViT 跟踪模型{ginfo}（OpenCV TrackerVit 同款算法，推理走 ONNX Runtime CUDA）")
        elif net is not None:
            on_log("本地跟踪器：OpenCV TrackerVit（ViT 模型，CPU 推理）")
        else:
            on_log("本地跟踪器：LK 光流（未找到 vitTracker.onnx）")
    idx_of = {p: i for i, p in enumerate(images)}
    groups = {}
    for k in keys:
        i = idx_of.get(k)
        if i is not None:
            groups.setdefault(str(Path(k).parent), []).append((i, k))
    filled_ok = filled_empty = 0
    for parent, items in groups.items():
        norm_parent = parent.replace("\\", "/") + "/"
        if "/images/video/" not in norm_parent:
            continue  # 独立照片之间不做跟踪
        items.sort()
        for gi in range(len(items) - 1):
            ia, ka = items[gi]
            ib, _kb = items[gi + 1]
            if ib - ia <= 1:
                continue
            mids = list(range(ia + 1, ib))
            boxes_a = frames.get(display_name(ka), [])
            if not boxes_a:
                for fi in mids:
                    frames[display_name(images[fi])] = []
                    filled_empty += 1
                continue
            if gpu_sess is not None or net is not None:
                # ---- ViT 跟踪：每个框一个跟踪器，从锚点帧顺推到下个锚点前 ----
                base = cv2.imread(str(ka))
                trackers = []
                if base is not None:
                    H0, W0 = base.shape[:2]
                    for b in boxes_a:
                        if not isinstance(b, (list, tuple)) or len(b) != 5:
                            continue
                        x, y, w, h = [float(v) for v in b[1:5]]
                        rx, ry = max(0, int(round(x * W0))), max(0, int(round(y * H0)))
                        rw, rh = int(round(w * W0)), int(round(h * H0))
                        rw, rh = min(W0 - rx, rw), min(H0 - ry, rh)
                        if rw < 8 or rh < 8:
                            continue  # 太小（几个像素）没法用模板跟踪
                        try:
                            if gpu_sess is not None:
                                tr = _VitTrackerGPU(gpu_sess, score_thr=score_thr)
                            else:
                                tr = cv2.TrackerVit_create(model=net)
                            tr.init(base, (rx, ry, rw, rh))
                            trackers.append({"name": b[0], "tr": tr,
                                             "box": [x, y, w, h], "alive": True})
                        except Exception:
                            continue
                for fi in mids:
                    nm = display_name(images[fi])
                    img = cv2.imread(str(images[fi])) if base is not None else None
                    if img is None:
                        for t in trackers:
                            t["alive"] = False
                        frames[nm] = []
                        filled_empty += 1
                        continue
                    H, W = img.shape[:2]
                    out = []
                    for t in trackers:
                        if not t["alive"]:
                            continue
                        try:
                            ok, r = t["tr"].update(img)
                            score = float(t["tr"].getTrackingScore())
                        except Exception:
                            t["alive"] = False
                            continue
                        # 置信度低于阈值 / 返回失败 → 认为跟丢（ViT 的置信度掉下去就是目标丢了）
                        if not ok or score < score_thr:
                            t["alive"] = False
                            continue
                        rx, ry, rw, rh = [float(v) for v in r]
                        nb = [rx / W, ry / H, rw / W, rh / H]
                        ocx = t["box"][0] + t["box"][2] / 2.0
                        ocy = t["box"][1] + t["box"][3] / 2.0
                        ncx = nb[0] + nb[2] / 2.0
                        ncy = nb[1] + nb[3] / 2.0
                        if abs(ncx - ocx) > 0.15 or abs(ncy - ocy) > 0.15:
                            t["alive"] = False  # 单帧瞬移异常大，防跳错目标
                            continue
                        t["box"] = nb
                        out.append([t["name"], nb[0], nb[1], nb[2], nb[3]])
                    frames[nm] = out
                    if out:
                        filled_ok += 1
                    else:
                        filled_empty += 1
                continue
            # ---- 兜底：LK 光流（模型不可用时） ----
            prev_g = _gray_small(ka)
            tracks = []
            if prev_g is not None:
                for b in boxes_a:
                    if not isinstance(b, (list, tuple)) or len(b) != 5:
                        continue
                    bb = [float(v) for v in b[1:5]]
                    pts = _crop_points(prev_g, bb)
                    tracks.append({"name": b[0], "box": bb, "pts": pts,
                                   "alive": pts is not None})
            for fi in mids:
                nm = display_name(images[fi])
                nxt_g = _gray_small(images[fi]) if prev_g is not None else None
                if nxt_g is None or prev_g is None:
                    for t in tracks:
                        t["alive"] = False
                    frames[nm] = []
                    filled_empty += 1
                    continue
                out = []
                for t in tracks:
                    if not t["alive"]:
                        continue
                    nbox, npts, ok = _lk_step(prev_g, nxt_g, t["box"], t["pts"])
                    if not ok:
                        t["alive"] = False
                        continue
                    t["box"], t["pts"] = nbox, npts
                    if len(t["pts"]) < 10:  # 特征点少了在框内补提，防止后面跟丢
                        re = _crop_points(nxt_g, nbox)
                        if re is not None:
                            t["pts"] = re
                    out.append([t["name"], nbox[0], nbox[1], nbox[2], nbox[3]])
                frames[nm] = out
                if out:
                    filled_ok += 1
                else:
                    filled_empty += 1
                prev_g = nxt_g
    return frames, filled_ok, filled_empty
