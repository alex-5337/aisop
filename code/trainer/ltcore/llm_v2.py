"""大模型标注流程 v2（PRD §10）。

主线：全帧只读一次找框（无类别）→ 相邻帧几何短轨 → 全序列短轨拼接（LLM 重认）
→ 缺口定向补查 → 全项目词典 → 逐轨迹闭集定类 → 复核标记。

本模块不依赖 Tk，也不直接写数据库；由 label_trainer.py 的批量入口调用并负责落库。
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image

from .config import MAX_WORKERS, ONTOLOGY_FIELDS
from .keyframes import split_images_by_source
from .llm import (_ahash, _crop_rect, _crop_sharpness, _hash_dist, _iou,
                  _padded_rect, extract_json, image_data_url, llm_chat)

V2_SYSTEM = "你是严谨的视觉标注引擎，只输出合法 JSON，不要解释或 Markdown。"

# 相邻帧几何续接允许跨过的最大空帧数（短缺口）。更长缺口由“短轨拼接”处理。
GEOM_GAP_FRAMES = 2
MAX_VIEWS = 3

DETECT_PROMPT = (
    "你是目标检测标注员。请找出图中所有可独立计数的标注目标（物料/实体物品），只输出检测框，不要命名或分类。\n"
    "什么算目标：独立存在的实体物品，例如包装物、零部件、工具、电子设备、线缆、日用品等。\n"
    "什么不算：人体和身体部位、衣物鞋帽等穿戴物、桌面/地面/墙面/门窗等固定结构、家具和场景设施、灯光、阴影、反光、残影。\n"
    "要求：\n"
    "1. 每个独立目标单独一个框，框紧贴其可见轮廓（可见部分的最小外接矩形）。"
    "并排、紧挨、堆叠或部分遮挡的多个目标要分别成框，严禁合并成一个大框。\n"
    "2. 不要框大片背景、非目标的固定结构表面、设备光源、阴影、反光或残影。\n"
    "3. 部分可见的物体也按可见部分框出；不要因为颜色深、尺寸小或被遮挡就忽略。\n"
    "4. 同一个物体不要重复输出多个框。\n"
    "5. box 用 0~1000 的归一化整数坐标 [x1,y1,x2,y2]（左上到右下）。\n"
    "只输出 JSON：{\"objects\":[{\"box\":[x1,y1,x2,y2],\"confidence\":\"high|low\"}]}；"
    "没有目标输出 {\"objects\":[]}。confidence 只表示你对“这是一个独立物体”的把握。"
)

def build_detect_prompt(existing_classes=None, auto_add=True, existing_desc=None):
    """在通用找框提示词后附上已有类别范围提示（只用于圈定目标，不要求本步输出类名）。"""
    names = [str(x).strip() for x in (existing_classes or []) if str(x).strip()]
    if not names:
        return DETECT_PROMPT
    desc = existing_desc or {}
    lines = []
    for n in names:
        d = str(desc.get(n, "") or "").strip().replace("\n", " ")[:160]
        lines.append("- " + n + ("：" + d if d else ""))
    listing = "\n".join(lines)
    if auto_add:
        return (DETECT_PROMPT
                + "\n补充：本项目已有标注类别及其定义如下（只用于帮助判断目标范围，本步不要输出类别名）：\n"
                + listing
                + "\n画面中若存在清单之外、但确属独立实体物料的物体，也照常框出。")
    return (DETECT_PROMPT
            + "\n补充：本项目要标注的目标类别只有以下类别及其定义（仅用于判断目标范围，"
              "本步不要输出类别名）：\n" + listing
            + "\n只框属于以上类别的独立物体；不属于以上类别的（人员衣物、家具、场景设施等）不要框。")


DESCRIBE_PROMPT = (
    "下面是一个目标物体同一实例在若干帧的裁剪图。请为它确定一个候选类别名，并描述它的本质属性。\n"
    "先判断裁剪主体是不是标注目标：必须是独立存在的实体物料。"
    "若主体是人体/身体部位、衣物鞋帽等穿戴物、门窗/桌面/墙面等场景结构、家具设施、灯光/阴影/反光，"
    "或严重模糊、遮挡看不清，则 usable 填 false，name 留空，直接输出 JSON，不要命名。\n"
    "要求：\n"
    "1. 名称 2~10 个汉字（可含字母数字），格式为[最显著且稳定的区分特征]+[品类词]。"
    "必须有区分度，不能只用笼统词。\n"
    "2. 依据本质属性：品类、材质、形态、结构、用途。比例、厚薄、部件、开合/连接方式、"
    "标签文字等稳定特征可写入名称；颜色、画面位置、大小估计、姿态、数量、遮挡、光照、背景等偶然属性"
    "不能用于命名。\n"
    "3. 同一类的所有实例必须同名；不同类别不能共用一个笼统名。若这几张图属于同一件物品，一个候选名即可。"
    "若清楚看出是多件不同类物品，按最清晰视角给出主类并在 reason 里说明。\n"
    "4. 看不清的属性留空，不猜。标签/小字只有在图中能辨认时才写。\n"
    "5. 只输出 JSON：{\"usable\":true,\"name\":\"类别名\",\"desc\":\"一句话补充\","
    "\"meta\":{\"kind\":\"\",\"material\":\"\",\"form\":\"\",\"structure\":\"\",\"function\":\"\"},"
    "\"distinguish\":\"与相似类别的区别\"}" 
)

LEXICON_PROMPT = (
    "下面是从同一项目的实例观察中得到的候选类别（每条含候选名、定义、易混区别）。"
    "请把它们整编成本项目的规范类别词典。\n"
    "规则：\n"
    "1. 是否同一类看本质属性（品类、材质、形态、结构、用途）；本质属性一致或等价的同义名称合并，"
    "上述任一项明确不同则分开。颜色、位置、数量、姿态、遮挡、光照等偶然差异不能作为拆分依据。\n"
    "2. 规范名 2~10 字，保留区分性特征，不要用偶然属性词命名。\n"
    "3. 每个候选名都必须且只能出现在一个结果类的 aliases 中（同名可同时作规范名）。不得新增没有依据的类。\n"
    "4. 下面的“已有类别”必须原样保留其名称和定义：不得改名、不得删除、不得合并；候选若明显属于它，"
    "把候选名列入它的 aliases。\n"
    "5. 只输出 JSON：{\"classes\":[{\"name\":\"规范名\",\"definition\":\"本质定义\","
    "\"aliases\":[\"别名\"],\"confusing\":\"与易混类的区别\"}]}" 
)

CLASSIFY_PROMPT = (
    "下面是本项目的规范类别词典，每行是 类别名：本质定义。\n"
    "再下面给你同一个目标物体在 1~3 个帧的裁剪图。请从词典中选出最匹配的唯一类别。\n"
    "要求：必须且只能从词典中选一个 name，逐字原样输出；按本质属性匹配，"
    "不能因为颜色、大小、位置、姿态、数量等偶然差异选错；如果确实都不属于，class 留空并在 reason 说明。\n"
    "如果裁剪主体是人体部位、衣物鞋帽、场景结构、家具或背景，或者看不清，class 留空并在 reason 说明。\n"
    "只输出 JSON：{\"class\":\"词典中的规范名或空字符串\",\"confidence\":\"high|low\",\"reason\":\"...\"}" 
)

REID_PROMPT = (
    "前 {na} 张图是轨迹 A 的最佳裁剪；后 {nb} 张图是候选轨迹 B 的裁剪。"
    "它们都来自同一序列。请判断这两组是否同一件物理对象。\n"
    "只依据个体身份的稳定特征（部件、结构、标签/文字、纹路、污损等）；"
    "同一种类或外形相似不等于同一件物体。只回答 JSON：\n"
    "{\"same\":true|false,\"confidence\":\"high|medium|low\",\"reason\":\"...\"}\n"
    "无法确认时 same 填 false。"
)

GAP_CHECK_PROMPT = (
    "前 {nr} 张图是同一个目标物体的参考裁剪；最后 1 张是待检查帧的原图。"
    "请确认参考中的同一个物体是否在待检查帧中可见。\n"
    "可见：给它在该帧中的框 [x1,y1,x2,y2]，0~1000 归一化整数坐标（相对待检查帧原图）；"
    "不可见：present=false。只找参考中的同一个物体，不要找其他同类。\n"
    "只输出 JSON：{\"present\":true|false,\"box\":[x1,y1,x2,y2],\"confidence\":\"high|low\"}"
)


# ---------- 基础工具 ----------

def _is_content_audit_error(err):
    s = str(err).lower()
    return "data_inspection_failed" in s or "inappropriate content" in s


def _ask_json(cfg, prompt, images, timeout=120):
    """发多图问答并解析 JSON；格式错/内容审核误判会重发（最多各 3 轮）。"""
    content = []
    for im in images:
        url, _ = image_data_url(im, max_side=1280)
        content.append({"type": "image_url", "image_url": {"url": url}})
    content.append({"type": "text", "text": prompt})
    msgs = [{"role": "system", "content": V2_SYSTEM},
            {"role": "user", "content": content}]
    last_err = None
    parse_attempts = 0
    audit_retries = 0
    while parse_attempts < 3:
        try:
            text = llm_chat(cfg, msgs, timeout=timeout)
        except Exception as e:
            # 云服务图片内容审核偶发误判：等待后原样再次提交，不能一次 400 就当失败。
            if _is_content_audit_error(e) and audit_retries < 2:
                audit_retries += 1
                time.sleep(1.5 * audit_retries)
                continue
            if _is_content_audit_error(e):
                raise RuntimeError("内容审核连续拒绝（已重试 %d 次）：%s"
                                   % (audit_retries, str(e))) from e
            raise
        try:
            return extract_json(text)
        except Exception as e:
            last_err = e
            parse_attempts += 1
            if parse_attempts >= 3:
                break
            msgs = msgs + [
                {"role": "assistant", "content": str(text)[:4000]},
                {"role": "user", "content": "上一条回复不是合法 JSON（%s）。请完整重发同一问题的答案，"
                                            "只输出合法 JSON，不要 Markdown、不要解释。" % str(e)[:120]},
            ]
    raise last_err


def _norm_xywh_from_xyxy(vals, im_w=None, im_h=None):
    """接受 0~1000 / 0~1 / 原图像素坐标的 xyxy，统一成归一化 x,y,w,h。"""
    try:
        x1, y1, x2, y2 = [float(v) for v in vals[:4]]
    except Exception:
        return None
    mx = max(x1, y1, x2, y2)
    if mx > 1.5:
        if im_w and im_h and mx > 1000.0:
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
    """解析找框响应为 [{box:[x,y,w,h], confidence:high|low}]。"""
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
        out.append({"box": box, "confidence": conf})
    # 只清理同一次输出内部几乎完全重叠的重复框（不跨两次读取做并集）。
    # 注意：真实数据里不同物料的两框可能互相包含（前后层叠），不能一律按包含去重。
    keep = []
    for d in out:
        if any(_iou(d["box"], k["box"]) >= 0.85 for k in keep):
            continue
        keep.append(d)
    return keep


def _detect_frame_once(cfg, path, prompt=None):
    im = Image.open(path).convert("RGB")
    obj = _ask_json(cfg, prompt or DETECT_PROMPT, [im])
    return _parse_detections(obj, im.width, im.height)


def _v2_detect_sig(path, cfg, prompt=None):
    st = Path(path).stat()
    raw = "%s|%s|%s|%d|%d" % (prompt or DETECT_PROMPT, cfg.get("model", ""), cfg.get("base_url", ""),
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
    if sim < 0.2:
        return None
    cx1, cy1 = _bbox_center(pred)
    cx2, cy2 = _bbox_center(cand)
    d = math.hypot(cx1 - cx2, cy1 - cy2)
    scale = max(math.sqrt(a1), math.sqrt(a2), 1e-6)
    nd = d / scale
    if nd > 1.6:
        return None
    if iou < 0.05 and nd > 0.9:
        return None
    return 0.55 * iou + 0.30 * max(0.0, 1.0 - nd) + 0.15 * sim


def _predict_box(tr, t):
    """按最后位置 + 匀速速度外推 t 帧的框（归一化 x,y,w,h）。"""
    b = tr["last_box"]
    dt = max(0, t - tr["last_t"])
    vx, vy = tr.get("vel", (0.0, 0.0))
    return [max(0.0, b[0] + vx * dt), max(0.0, b[1] + vy * dt), b[2], b[3]]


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
    匹配不看类名。几何歧义（最佳与次佳接近）不做匹配，留给后面的 LLM 短轨重认。
    """
    tracks = []
    next_uid = 0

    def new_track(t, det):
        nonlocal next_uid
        tr = {"uid": next_uid, "members": [{"fi": t, "box": list(det["box"]),
                                             "confidence": det.get("confidence", "high")}],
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
        # 几何歧义：该轨迹有另一个分数接近的候选框 → 此次不配，交给短轨重认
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
                                  "confidence": det.get("confidence", "high")})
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


def select_views(frames, tr, max_views=MAX_VIEWS):
    """挑 1~3 张最佳视角（清晰度 × 尺度；去近似重复）。返回 [{fi,box}]。"""
    cands = []
    for m in tr["members"]:
        try:
            im = Image.open(frames[m["fi"]]).convert("RGB")
            crop = _crop_rect(im, _padded_rect(m["box"], 0.05))
            if crop.width < 8 or crop.height < 8:
                continue
            sharp = _crop_sharpness(crop)
            score = sharp * math.sqrt(min(crop.size))
            cands.append((score, m, _ahash(crop)))
        except Exception:
            continue
    cands.sort(key=lambda x: x[0], reverse=True)
    picked = []
    picked_hash = []
    for score, m, h in cands:
        if len(picked) >= max_views:
            break
        if any(m["fi"] == p["fi"] for p in picked):
            continue
        if any(_hash_dist(h, ph) < 3 for ph in picked_hash):
            continue
        picked.append({"fi": m["fi"], "box": list(m["box"])})
        picked_hash.append(h)
    return picked


def _view_images(frames, specs):
    out = []
    for sp in specs:
        try:
            im = Image.open(frames[sp["fi"]]).convert("RGB")
            crop = _crop_rect(im, _padded_rect(sp["box"], 0.05)).copy()
            if min(crop.size) < 320:
                s = min(4.0, 320.0 / max(1, min(crop.size)))
                crop = crop.resize((max(1, int(round(crop.width * s))),
                                    max(1, int(round(crop.height * s)))), Image.LANCZOS)
            out.append(crop)
        except Exception:
            pass
    return out


def _reid_tracklets(cfg, frames, a, b, views_cache):
    """用最佳裁剪让 LLM 判断两条短轨是否同一物理对象。"""
    va = views_cache.get(a["uid"])
    vb = views_cache.get(b["uid"])
    if va is None:
        va = select_views(frames, a); views_cache[a["uid"]] = va
    if vb is None:
        vb = select_views(frames, b); views_cache[b["uid"]] = vb
    ims = _view_images(frames, va) + _view_images(frames, vb)
    if len(ims) < 2:
        return {"same": False, "confidence": "low", "reason": "没有可用视图"}
    prompt = REID_PROMPT.replace("{na}", str(len(va))).replace("{nb}", str(len(vb)))
    obj = _ask_json(cfg, prompt, ims)
    same = bool(obj.get("same"))
    conf = str(obj.get("confidence") or "").lower()
    return {"same": same and conf not in ("low", "uncertain"), "confidence": conf or "low",
            "reason": str(obj.get("reason") or "")[:200]}


def _reid_view_sig(frames, va, vb):
    """给本次重认的图片/框取稳定签名，用作跨点击重认缓存键。"""
    h = hashlib.sha1()
    h.update(REID_PROMPT.encode("utf-8"))
    h.update(("|%d|%d|" % (len(va), len(vb))).encode("utf-8"))
    for sp in list(va) + list(vb):
        try:
            p = Path(frames[sp["fi"]])
            st = p.stat()
            h.update(("%s|%d|%d|%s;" % (str(p), st.st_size, st.st_mtime_ns,
                                          ",".join("%.5f" % float(v) for v in sp["box"])))
                     .encode("utf-8"))
        except Exception:
            return None
    return h.hexdigest()[:24]


def stitch_tracklets(cfg, frames, tracks, on_log=None, cancel=None, cache=None, pid=None,
                     progress=None):
    """全序列短轨拼接：候选时间不重叠/面积相近 → LLM 重认 → union 合并。"""
    tracks = list(tracks)
    if len(tracks) < 2:
        return tracks, 0
    tried = set()
    views_cache = {}
    merges = 0
    reid_cache_hits = 0
    consecutive_failures = 0
    if progress is not None:
        progress.update({"total": max(1, len(tracks)), "done": 0,
                         "detail": "短轨 %d 条，已试 0 对，合并 0 次" % len(tracks)})
    while True:
        if cancel is not None and cancel.is_set():
            raise _Cancelled()
        best = None
        for ai, a in enumerate(tracks):
            for bi, b in enumerate(tracks):
                if ai == bi or b["start"] <= a["end"]:
                    continue
                if (a["uid"], b["uid"]) in tried:
                    continue
                aa, bb = _median_area(a), _median_area(b)
                sim = min(aa, bb) / max(aa, bb)
                if sim < 0.2:
                    continue
                gap = b["start"] - a["end"]
                ac = _bbox_center(a["members"][-1]["box"])
                bc = _bbox_center(b["members"][0]["box"])
                nd = math.hypot(ac[0] - bc[0], ac[1] - bc[1]) / max(math.sqrt(max(aa, bb)), 1e-6)
                score = 0.55 * sim + 0.30 / (1.0 + gap) + 0.15 * max(0.0, 1.0 - nd)
                if best is None or score > best[0]:
                    best = (score, ai, bi)
        if best is None:
            break
        _, ai, bi = best
        a, b = tracks[ai], tracks[bi]
        tried.add((a["uid"], b["uid"]))
        if progress is not None:
            progress.update({"done": len(tried),
                             "detail": "重认已试 %d 对，合并 %d 次" % (len(tried), merges)})
        res = None
        reid_sig = None
        if cache is not None and pid:
            try:
                va = views_cache.get(a["uid"])
                if va is None:
                    va = select_views(frames, a); views_cache[a["uid"]] = va
                vb = views_cache.get(b["uid"])
                if vb is None:
                    vb = select_views(frames, b); views_cache[b["uid"]] = vb
                reid_sig = _reid_view_sig(frames, va, vb)
                if reid_sig:
                    hit = cache.inv_cache_get(pid, "v2reid:" + reid_sig, "reid-v1")
                    if (hit is not None and isinstance(hit[2], dict)
                            and isinstance(hit[2].get("result"), dict)):
                        res = hit[2]["result"]; reid_cache_hits += 1
            except Exception:
                res = None
        if res is None:
            try:
                res = _reid_tracklets(cfg, frames, a, b, views_cache)
            except Exception as e:
                # 单对重认失败（如云端内容审核 HTTP 400）不能把整批任务炸掉：
                # 跳过这一对、保留两条短轨，并标待复核；其余候选继续。
                msg = str(e)
                reason = ("重认被服务内容审核拒绝" if "data_inspection_failed" in msg
                          else "重认请求失败")
                for tt in (a, b):
                    tt.setdefault("review", []).append(reason + "，未合并")
                consecutive_failures += 1
                if consecutive_failures >= 3:
                    # 连续失败多半是代理/网络断开或审核持续拦截，不能把成百上千个候选
                    # 都等一遍才发现。停下这一轮，已问过的结果留在缓存，点击可继续。
                    raise RuntimeError(
                        "连续 3 次轨迹重认失败，已停止本轮（进度已保存，可再次点击批量标注继续）："
                        + reason + "：" + msg[:200]) from e
                if on_log:
                    on_log("轨迹重认失败，跳过该候选（%s）：%s" % (reason, msg[:240]))
                continue
            # 成功的重认结果本地留存；中断后再点，已问过的候选直接复用，不重头问。
            if cache is not None and pid and reid_sig:
                try:
                    cache.inv_cache_put(pid, "v2reid:" + reid_sig, "reid-v1", [], {},
                                        {"result": res})
                except Exception:
                    pass
        consecutive_failures = 0
        if res["same"]:
            gap = b["start"] - a["end"]
            a["members"] = sorted(a["members"] + b["members"], key=lambda m: m["fi"])
            a["end"] = b["end"]; a["start"] = a["members"][0]["fi"]
            a["last_t"] = a["members"][-1]["fi"]
            a["last_box"] = list(a["members"][-1]["box"])
            if len(a["members"]) >= 2:
                m1, m2 = a["members"][-2], a["members"][-1]
                ddt = m2["fi"] - m1["fi"]
                if ddt > 0:
                    c1, c2 = _bbox_center(m1["box"]), _bbox_center(m2["box"])
                    a["vel"] = ((c2[0] - c1[0]) / ddt, (c2[1] - c1[1]) / ddt)
            a["links"].append({"to": b["uid"], "gap": gap, "evidence": res.get("reason", "")})
            views_cache.pop(a["uid"], None)
            tracks.pop(bi)
            merges += 1
            if progress is not None:
                progress.update({"merges": merges, "done": len(tried),
                                 "detail": "重认已试 %d 对，合并 %d 次" % (len(tried), merges)})
            if on_log:
                on_log("轨迹重认通过：两条短轨合并为同一 track（缺口 %d 帧）" % gap)
        elif (res.get("confidence") == "low"
              or "没有可用视图" in str(res.get("reason", ""))):
            a.setdefault("review", []).append("短轨重认不确定")
            b.setdefault("review", []).append("短轨重认不确定")
    tracks.sort(key=lambda t: (t["start"], t["end"]))
    if reid_cache_hits and on_log:
        on_log("轨迹重认缓存命中 %d 次（上次进度复用）" % reid_cache_hits)
    return tracks, merges


def _gap_check(cfg, frame_path, views, im_target=None):
    """缺口帧定向补查：给参考裁剪 + 缺口原图，问该物体是否可见/框在哪。"""
    if im_target is None:
        im_target = Image.open(frame_path).convert("RGB")
    ims = list(views) + [im_target]
    obj = _ask_json(cfg, GAP_CHECK_PROMPT.replace("{nr}", str(len(views))), ims)
    if not obj.get("present"):
        return None
    raw = obj.get("box") or obj.get("bbox")
    box = _norm_xywh_from_xyxy(raw, im_target.width, im_target.height) if raw else None
    if not box:
        return None
    conf = str(obj.get("confidence") or "high").lower()
    if conf == "low":
        return None
    return {"box": box, "confidence": conf or "high"}


def _describe_candidate(cfg, views):
    obj = _ask_json(cfg, DESCRIBE_PROMPT, views)
    usable = bool(obj.get("usable", True))
    name = str(obj.get("name") or "").strip()
    if not name:
        # usable=false 时按提示词 name 会留空；要保留“非标注目标”的判定供上层剔除。
        return {"name": "", "desc": "", "meta": {}, "distinguish": "", "usable": False} if not usable else None
    meta = obj.get("meta") if isinstance(obj.get("meta"), dict) else {}
    return {"name": name, "desc": str(obj.get("desc") or "")[:500],
            "meta": {k: str(meta.get(k, "") or "").strip() for k in ONTOLOGY_FIELDS},
            "distinguish": str(obj.get("distinguish") or "")[:500],
            "usable": usable}


def _definition_of(desc="", meta=None, distinguish=""):
    parts = []
    m = meta or {}
    for k in ONTOLOGY_FIELDS:
        v = str(m.get(k, "") or "").strip()
        if v and v not in parts:
            parts.append(v)
    if desc:
        parts.append(str(desc))
    if distinguish:
        parts.append("区别：" + str(distinguish))
    return "；".join(parts)[:1000]


def _candidate_line(rec):
    d = _definition_of(rec.get("desc", ""), rec.get("meta"), rec.get("distinguish", ""))
    return "- " + rec["name"] + ("：" + d if d else "")


def build_dictionary(cfg, candidates, existing_names=None, existing_desc=None,
                     existing_meta=None, auto_add=True, on_log=None):
    """把候选名归并成规范词典。返回 (names, desc, meta, aliases, defs)。
    existing_names 顺序保持在最前（不破坏既有标签索引）。auto_add=False 时只用现有清单。
    """
    existing_names = list(dict.fromkeys([str(x).strip() for x in (existing_names or []) if str(x).strip()]))
    existing_desc = dict(existing_desc or {})
    existing_meta = dict(existing_meta or {})
    candidate_names = []
    for c in candidates:
        n = str(c.get("name") or "").strip()
        if n and n not in candidate_names:
            candidate_names.append(n)
    if not auto_add or not candidate_names:
        names = list(existing_names)
        desc = {n: str(existing_desc.get(n, "") or "") for n in names}
        meta = {n: dict(existing_meta.get(n) or {}) for n in names if existing_meta.get(n)}
        defs = [{"name": n, "definition": _definition_of(desc.get(n, ""), meta.get(n)),
                 "aliases": [], "confusing": ""} for n in names]
        return names, desc, meta, {n: n for n in names}, defs

    # 候选列表带上定义供归并
    payload = []
    seen = set()
    for c in candidates:
        n = str(c.get("name") or "").strip()
        if not n or n in seen:
            continue
        seen.add(n)
        payload.append(_candidate_line(c))
    lines = list(payload)
    if existing_names:
        lines.append("已有类别（必须保留原名和原义）：")
        for n in existing_names:
            d = _definition_of(existing_desc.get(n, ""), existing_meta.get(n))
            lines.append("- " + n + ("：" + d if d else ""))
    prompt = LEXICON_PROMPT + "\n\n" + "\n".join(lines)
    obj = _ask_json(cfg, prompt, [])
    classes = obj.get("classes") if isinstance(obj, dict) else None
    if not isinstance(classes, list):
        classes = []
    # 收集 LLM 结果；已有类名必须保留原来的名与顺序
    by_name = {}
    for cl in classes:
        if not isinstance(cl, dict):
            continue
        nm = str(cl.get("name") or "").strip()
        if not nm:
            continue
        aliases = [str(a).strip() for a in (cl.get("aliases") or []) if str(a).strip()]
        by_name[nm] = {"name": nm, "definition": str(cl.get("definition") or "")[:1000],
                       "aliases": aliases, "confusing": str(cl.get("confusing") or "")[:500]}
    final_defs = []
    used = set()
    for n in existing_names:
        d = by_name.get(n) or {"name": n, "definition": _definition_of(
            existing_desc.get(n, ""), existing_meta.get(n)), "aliases": [], "confusing": ""}
        # 已有类名不许丢失；definition 用已有的补全（LLM 若返回也可用但保留原义）
        if not d.get("definition"):
            d["definition"] = _definition_of(existing_desc.get(n, ""), existing_meta.get(n))
        final_defs.append(d); used.add(n)
    for nm, cl in by_name.items():
        if nm not in used:
            final_defs.append(cl); used.add(nm)
    names = [d["name"] for d in final_defs]
    name_set = set(names)
    # 别名 → 规范名（只用来映射候选名）
    alias_to_canon = {}
    for d in final_defs:
        alias_to_canon.setdefault(d["name"], d["name"])
        for a in d.get("aliases", []):
            if a and a not in name_set:
                alias_to_canon[a] = d["name"]
    # 每个候选名都要有归宿；LLM 漏掉的兜底： candidate 名另立一类
    for c in candidates:
        n = str(c.get("name") or "").strip()
        if n and n not in alias_to_canon and n not in name_set:
            final_defs.append({"name": n, "definition": _definition_of(
                c.get("desc", ""), c.get("meta"), c.get("distinguish", "")),
                "aliases": [], "confusing": ""})
            names.append(n); name_set.add(n); alias_to_canon[n] = n
            if on_log:
                on_log("词典提示词未覆盖候选名，按候选名补入：" + n)
    desc = {}; meta = {}
    for d in final_defs:
        nm = d["name"]
        c = next((x for x in candidates if x.get("name") == nm), None)
        desc[nm] = existing_desc.get(nm) or (c or {}).get("desc", "")
        meta[nm] = dict(existing_meta.get(nm) or (c or {}).get("meta") or {})
    # 只为生成提示词用的词典定义（不写 material_descs；由调用方整理）
    return names, desc, meta, alias_to_canon, final_defs


def _classify_track(cfg, views, final_defs, class_names):
    """闭集分类一条轨迹 → {"class": name or "", "confidence": ...}。"""
    lines = []
    for d in final_defs:
        lines.append("- " + d["name"] + ("：" + d.get("definition", "") if d.get("definition") else ""))
    prompt = CLASSIFY_PROMPT + "\n\n" + "\n".join(lines)
    obj = _ask_json(cfg, prompt, views)
    cls = str(obj.get("class") or "").strip()
    if cls in class_names:
        return {"class": cls, "confidence": str(obj.get("confidence") or "high").lower(),
                "reason": str(obj.get("reason") or "")[:200]}
    return {"class": "", "confidence": "low", "reason": str(obj.get("reason") or "")[:200]}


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


def annotate_v2(cfg, images, project_root=None, display_name=None,
                existing_classes=None, existing_desc=None, existing_meta=None,
                auto_add=True, workers=None, cancel=None, on_log=None,
                cache=None, pid=None, progress=None):
    """执行大模型标注流程 v2，返回 manifest（含 tracks / dictionary / review）。

    说明：本函数会对所有传入 images 做“每帧一次找框”；调用方决定最终写哪些帧。
    cache 是 ProjectStore（用 inv_cache_* 做找框缓存），可为 None。
    """
    images = [Path(p) for p in images]
    if not images:
        return {"names": list(existing_classes or []), "desc": {}, "meta": {}, "aliases": {},
                "v2": True, "frames": {}, "tracks": [], "dictionary": [], "review": [], "stats": {},
                "keyframes": []}
    if progress is not None:
        progress.clear()
        progress.update({"stage": "detect", "label": "找框", "done": 0, "total": len(images)})
    display_name = display_name or (lambda p: Path(p).name)
    w = max(1, min(MAX_WORKERS, int(workers or cfg.get("workers") or 32)))
    cancel = cancel or _NeverCancel()
    seqs = _group_sequences(images, project_root)
    rel = {p: _safe_rel(display_name, p) for p in images}
    detect_prompt = build_detect_prompt(existing_classes, auto_add, existing_desc)

    # ---------------- 1) 全帧找框（每帧只调用一次） ----------------
    dets = {}
    pend = []
    failed = set()
    for p in images:
        dets[p] = []
        if cache is not None and pid:
            try:
                sig = _v2_detect_sig(p, cfg, detect_prompt)
                hit = cache.inv_cache_get(pid, "v2detect:" + rel[p], sig)
                if hit is not None and isinstance(hit[2], dict) and isinstance(hit[2].get("boxes"), list):
                    dets[p] = hit[2]["boxes"]
                    continue
            except Exception:
                pass
        pend.append(p)
    if progress is not None:
        progress["done"] = len(images) - len(pend)
    if on_log:
        on_log("找框：%d 帧（复用缓存 %d 帧）…" % (len(pend), len(images) - len(pend)))
    if pend:
        with ThreadPoolExecutor(max_workers=w) as ex:
            futs = {ex.submit(_detect_frame_once, cfg, p, detect_prompt): p for p in pend}
            done = 0
            for fut in as_completed(futs):
                p = futs[fut]; done += 1
                if progress is not None:
                    progress["done"] = len(images) - len(pend) + done
                if cancel.is_set():
                    for f in futs:
                        f.cancel()
                    break
                try:
                    dets[p] = fut.result()
                except Exception as e:
                    dets[p] = []
                    failed.add(p)
                    if on_log:
                        on_log("找框失败 %s：%s" % (rel[p], str(e)[:200]))
                if cache is not None and pid and p not in failed:
                    try:
                        sig = _v2_detect_sig(p, cfg, detect_prompt)
                        cache.inv_cache_put(pid, "v2detect:" + rel[p], sig, [], {}, {"boxes": dets[p]})
                    except Exception:
                        pass
                if on_log and (done % 10 == 0 or done == len(futs)):
                    on_log("找框 %d/%d：%s → %d 个框" % (done, len(futs), rel[p], len(dets[p])))
        if cancel.is_set():
            raise _Cancelled()
    detect_calls = len(pend)
    if progress is not None:
        progress.update({"stage": "stitch", "label": "轨迹重认", "done": 0,
                         "total": max(1, len(seqs))})

    # ---------------- 2) 几何短轨 + 漏读拼接 ----------------
    all_tracks = []
    total_initial_tracklets = 0
    total_merges = 0
    for si, seq in enumerate(seqs):
        fds = [dets[p] for p in seq]
        tks = build_geometry_tracklets(fds)
        total_initial_tracklets += len(tks)
        tks, merges = stitch_tracklets(cfg, seq, tks, on_log=on_log, cancel=cancel,
                                         cache=cache, pid=pid, progress=progress)
        total_merges += merges
        for tr in tks:
            tr["seq"] = seq
        all_tracks.extend(tks)
        if progress is not None:
            progress["done"] = si + 1
    if on_log:
        on_log("轨迹：短轨 %d 条 → 拼接后 %d 条（LLM 重认通过 %d 次）" % (
            total_initial_tracklets, len(all_tracks), total_merges))
    if cancel.is_set():
        raise _Cancelled()
    if progress is not None:
        progress.update({"stage": "gap", "label": "缺口补查", "done": 0,
                         "total": max(1, len(all_tracks))})

    # ---------------- 3) 缺口定向补查 ----------------
    gap_checks = 0; gap_filled = 0
    for tr in all_tracks:
        if cancel.is_set():
            raise _Cancelled()
        seq = tr["seq"]
        seen = {m["fi"] for m in tr["members"]}
        missing = [i for i in range(tr["start"] + 1, tr["end"]) if i not in seen]
        if not missing:
            continue
        views_spec = select_views(seq, tr)
        views = _view_images(seq, views_spec)
        if not views:
            continue
        for fi in missing:
            gap_checks += 1
            try:
                res = _gap_check(cfg, seq[fi], views)
            except Exception as e:
                if on_log:
                    on_log("缺口补查失败 %s：%s" % (rel[seq[fi]], str(e)[:160]))
                continue
            if res:
                tr["members"].append({"fi": fi, "box": list(res["box"]),
                                      "confidence": res.get("confidence", "high"),
                                      "gap_check": True})
                gap_filled += 1
                if on_log:
                    on_log("缺口补查：%s → 找到该物体" % rel[seq[fi]])
        tr["members"].sort(key=lambda m: m["fi"])
    # 未合并的同一序列相邻短轨之间，也可能只是中间漏读（重认未通过/没有视图时）。
    # 用前一条短轨的参考视图对缺口帧做定向补查：找回就补到前一条短轨，不强行合并身份。
    for seq in seqs:
        seq_tracks = [t for t in all_tracks if t["seq"] is seq]
        seq_tracks.sort(key=lambda t: (t["start"], t["end"]))
        for a, b in zip(seq_tracks, seq_tracks[1:]):
            if b["start"] <= a["end"] + 1:
                continue
            aa, bb = _median_area(a), _median_area(b)
            if min(aa, bb) / max(aa, bb) < 0.2:
                continue
            seq_views = _view_images(seq, select_views(seq, a))
            if not seq_views:
                continue
            for fi in range(a["end"] + 1, b["start"]):
                if cancel.is_set():
                    raise _Cancelled()
                gap_checks += 1
                try:
                    res = _gap_check(cfg, seq[fi], seq_views)
                except Exception as e:
                    if on_log:
                        on_log("缺口补查失败 %s：%s" % (rel[seq[fi]], str(e)[:160]))
                    continue
                if res:
                    a["members"].append({"fi": fi, "box": list(res["box"]),
                                          "confidence": res.get("confidence", "high"),
                                          "gap_check": True})
                    a["end"] = max(a["end"], fi)
                    gap_filled += 1
                    if on_log:
                        on_log("缺口补查（续接前轨）：%s → 找到该物体" % rel[seq[fi]])
            a["members"].sort(key=lambda m: m["fi"])
    if on_log:
        on_log("缺口定向补查：检查 %d 帧，补回 %d 个框" % (gap_checks, gap_filled))
    if cancel.is_set():
        raise _Cancelled()
    if progress is not None:
        progress.update({"stage": "describe", "label": "候选描述", "done": 0,
                         "total": max(1, len(all_tracks))})

    # ---------------- 4) 最佳视角 + 候选描述 ----------------
    view_specs = {}
    candidates = []
    for ti, tr in enumerate(all_tracks):
        tr["track_id"] = ti + 1
        vs = select_views(tr["seq"], tr)
        view_specs[ti] = vs
        tr["views"] = [{"frame": rel[tr["seq"][v["fi"]]], "box": v["box"]} for v in vs]
        tr["review"] = list(tr.get("review") or [])
    describes = {}
    def _desc_job(i):
        ims = _view_images(all_tracks[i]["seq"], view_specs[i])
        return i, _describe_candidate(cfg, ims)
    with ThreadPoolExecutor(max_workers=w) as ex:
        futs = {ex.submit(_desc_job, i): i for i in range(len(all_tracks))}
        done = 0
        for fut in as_completed(futs):
            i = futs[fut]; done += 1
            if progress is not None:
                progress["done"] = done
            if cancel.is_set():
                for f in futs: f.cancel()
                break
            try:
                _, res = fut.result()
            except Exception as e:
                res = None
                if on_log:
                    on_log("候选描述失败（轨迹 %d）：%s" % (i + 1, str(e)[:160]))
            if res:
                describes[i] = res
                if not res.get("usable", True):
                    all_tracks[i].setdefault("review", []).append("描述判定为非标注目标")
                else:
                    candidates.append(res)
            if on_log and (done % 10 == 0 or done == len(futs)):
                on_log("候选描述 %d/%d" % (done, len(futs)))
    if cancel.is_set():
        raise _Cancelled()
    unusable = {i for i, d in describes.items() if not d.get("usable", True)}

    # ---------------- 5) 词典 ----------------
    if progress is not None:
        progress.update({"stage": "dictionary", "label": "词典", "done": 0, "total": 1})
    class_names, cdesc, cmeta, alias_map, final_defs = build_dictionary(
        cfg, candidates, existing_classes or [], existing_desc or {}, existing_meta or {},
        auto_add=auto_add, on_log=on_log)
    name_set = set(class_names)
    if progress is not None:
        progress.update({"stage": "classify", "label": "轨迹定类", "done": 0,
                         "total": max(1, len(all_tracks))})
    if on_log:
        on_log("词典：%d 类（候选 %d 个）" % (len(class_names), len(candidates)))

    # ---------------- 6) 逐轨迹闭集定类 ----------------
    def _class_job(i):
        if i in unusable:
            return i, {"class": "", "confidence": "low", "reason": "描述判定为非标注目标"}
        tr = all_tracks[i]
        ims = _view_images(tr["seq"], view_specs[i])
        return i, _classify_track(cfg, ims, final_defs, name_set)
    cls_out = {}
    if all_tracks:
        with ThreadPoolExecutor(max_workers=w) as ex:
            futs = {ex.submit(_class_job, i): i for i in range(len(all_tracks))}
            done = 0
            for fut in as_completed(futs):
                i = futs[fut]; done += 1
                if progress is not None:
                    progress["done"] = done
                if cancel.is_set():
                    for f in futs: f.cancel()
                    break
                try:
                    _, r = fut.result()
                except Exception as e:
                    r = {"class": "", "confidence": "low", "reason": "分类失败: " + str(e)[:120]}
                cls_out[i] = r
                if on_log and (done % 10 == 0 or done == len(futs)):
                    on_log("轨迹定类 %d/%d" % (done, len(futs)))
    if cancel.is_set():
        raise _Cancelled()

    review = []
    unresolved = 0
    for i, tr in enumerate(all_tracks):
        if i in unusable:
            tr["class"] = None
            unresolved += 1
            if tr["review"]:
                review.append({"track_id": tr["track_id"], "reasons": list(dict.fromkeys(tr["review"]))})
            continue
        r = cls_out.get(i) or {}
        cls = r.get("class") or ""
        if not cls:
            # 词典来自候选时，用该轨迹候选名映射的规范名兜底；但记待复核
            cand = describes.get(i)
            if cand:
                cls = alias_map.get(cand["name"], "") or ""
            if cls:
                tr["review"].append("闭集定类未命中，按候选名兜底")
        if cls in name_set:
            tr["class"] = cls
        else:
            tr["class"] = None
            unresolved += 1
            tr["review"].append("未定类")
        if str(r.get("confidence") or "").lower() == "low" and tr.get("class"):
            tr["review"].append("低置信")
        if tr["review"]:
            review.append({"track_id": tr["track_id"], "reasons": list(dict.fromkeys(tr["review"]))})
    if on_log:
        on_log("轨迹定类完成：%d 条轨迹，待复核 %d 条" % (len(all_tracks), len(review)))

    # ---------------- 7) 收尾输出 ----------------
    frames = {rel[p]: [] for p in images}
    for tr in all_tracks:
        cls = tr.get("class")
        if not cls:
            continue
        for m in tr["members"]:
            nm = rel[tr["seq"][m["fi"]]]
            x, y, ww, hh = m["box"]
            frames[nm].append([cls, x, y, ww, hh])

    desc_out = dict(cdesc)
    meta_out = {n: m for n, m in cmeta.items() if m}
    tracks_out = []
    for tr in all_tracks:
        tracks_out.append({
            "track_id": tr["track_id"], "class": tr.get("class"),
            "members": [{"frame": rel[tr["seq"][m["fi"]]], "box": m["box"],
                         "confidence": m.get("confidence", "high")} for m in tr["members"]],
            "views": tr.get("views", []), "review": tr.get("review", []),
            "links": tr.get("links", []),
        })
    stats = {"frames": len(images), "detect_calls": detect_calls,
             "tracklets_initial": total_initial_tracklets, "tracks": len(all_tracks),
             "merges": total_merges, "gap_checks": gap_checks, "gap_filled": gap_filled,
             "classes": len(class_names), "unresolved": unresolved, "review": len(review),
             "dropped_unusable": len(unusable)}
    if progress is not None:
        progress.update({"stage": "done", "label": "完成", "done": len(all_tracks),
                         "total": max(1, len(all_tracks))})
    return {"names": class_names, "desc": desc_out, "meta": meta_out,
            "aliases": alias_map, "dictionary": final_defs,
            "frames": frames, "tracks": tracks_out, "review": review, "stats": stats, "v2": True,
            "keyframes": []}


def _dedupe_named_boxes(boxes):
    """同帧同类 IoU 很高的框去重，保留面积较大者。"""
    if not boxes:
        return boxes
    order = sorted(range(len(boxes)), key=lambda i: boxes[i][3] * boxes[i][4], reverse=True)
    keep = []
    for i in order:
        ok = True
        for j in keep:
            if boxes[i][0] == boxes[j][0] and _iou(boxes[i][1:], boxes[j][1:]) >= 0.85:
                ok = False; break
        if ok:
            keep.append(i)
    return [boxes[i] for i in sorted(keep)]


class _Cancelled(Exception):
    pass


class _NeverCancel:
    def is_set(self):
        return False


def pipeline_signature_v2(cfg=None):
    """v2 提示词/流程指纹（用于识别旧状态）。"""
    raw = "\n".join([DETECT_PROMPT, DESCRIBE_PROMPT, LEXICON_PROMPT, CLASSIFY_PROMPT,
                      REID_PROMPT, GAP_CHECK_PROMPT, str((cfg or {}).get("model", ""))])
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]
