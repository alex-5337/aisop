"""名称/焦点解析、裁剪与定位（zoom）逻辑。"""

import json
import numpy as np
import re
import time

from PIL import Image
from ..config import INVENTORY_PROMPT, LOCATE_PROMPT, ONTOLOGY_FIELDS, SYSTEM_PROMPT

from .parsing import _iou, extract_json, parse_llm_boxes
from .transport import _message_text, image_data_url, llm_chat, llm_chat_raw

def _norm_label_text(text):
    """规范化标签内容：看不清/无 → 空串；叉形符号统一为“叉号”；字母数字原样（大写）；
    同一字形的不同说法统一（∩/倒U/马蹄形 → U，打印方向倒置的 U 仍是 U）。"""
    t = str(text or "").strip()
    t = re.sub(r"^[\s\"'“”‘’：:]+|[\s\"'“”‘’]+$", "", t)
    t = re.sub(r"^(标签内容|内容|图案|符号|标记|标识|text)\s*[:：]\s*", "", t, flags=re.I).strip()
    low = t.lower().replace("。", "").replace(".", "")
    if low in ("", "无", "没有", "无标签", "看不清", "模糊", "不确定", "无法辨认", "unknown",
               "none", "null", "n/a", "空", "空白", "-", "—", "/"):
        return ""
    compact = re.sub(r"\s+", "", t)
    if compact in ("∩", "∪", "U形", "倒U", "倒U形", "倒U型", "倒U形符号", "马蹄形",
                   "马蹄形（倒U型）", "马蹄形(倒U型)", "倒u", "倒u形"):
        return "U"
    if re.search(r"倒\s*[Uu]", compact) or "马蹄" in compact:
        return "U"
    if t in ("×", "✗", "✘", "✕", "╳", "叉", "叉形", "叉号", "x符号", "X符号", "x", "X"):
        return "叉号"
    if t in ("√", "✓", "✔", "对勾", "勾号"):
        return "对勾"
    if t in ("↑", "→", "←", "↓", "箭头"):
        return "箭头"
    if re.fullmatch(r"[A-Za-z0-9]{1,6}", t):
        return t.upper()
    return t[:12]


def _parse_label(raw):
    """解析模型返回的 label 结构；bbox 转为裁剪图内 0~1 相对框 [x,y,w,h] 或 None。"""
    out = {"present": False, "shape": "", "bg": "", "fg": "", "text": "", "bbox": None}
    if not isinstance(raw, dict):
        return out
    out["shape"] = str(raw.get("shape", raw.get("形状", "")) or "").strip()[:8]
    out["bg"] = str(raw.get("bg", raw.get("底色", "")) or "").strip()[:8]
    out["fg"] = str(raw.get("fg", raw.get("字色", raw.get("颜色", ""))) or "").strip()[:8]
    out["text"] = _norm_label_text(raw.get("text", raw.get("content", raw.get("内容", ""))))
    out["present"] = bool(raw.get("present", raw.get("有", False))) or bool(out["text"])
    bbox = raw.get("bbox")
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        try:
            x1, y1, x2, y2 = [float(v) for v in bbox]
        except Exception:
            x1 = y1 = x2 = y2 = 0.0
        if max(x1, y1, x2, y2) > 1.5:
            x1, y1, x2, y2 = x1 / 1000.0, y1 / 1000.0, x2 / 1000.0, y2 / 1000.0
        x1, x2 = sorted((max(0.0, min(1.0, x1)), max(0.0, min(1.0, x2))))
        y1, y2 = sorted((max(0.0, min(1.0, y1)), max(0.0, min(1.0, y2))))
        w, h = x2 - x1, y2 - y1
        if 0.0005 <= w * h <= 0.6 and w > 0 and h > 0:
            out["bbox"] = [x1, y1, w, h]
            out["present"] = True
    return out


_FOCUS_KEY_ALIASES = {"kind": ("kind", "品类", "类别"), "material": ("material", "材质"),
                      "form": ("form", "形态", "形状"), "structure": ("structure", "结构"),
                      "function": ("function", "用途", "功能")}


def _parse_focus(obj):
    """解析单物体精看结果：规范名 + 本体属性 + 标签信息。"""
    if not isinstance(obj, dict):
        raise ValueError("精看返回不是对象")
    name = str(obj.get("name", obj.get("名称", "")) or "").strip()
    name = name.split("（")[0].split("(")[0].strip()
    if not name:
        raise ValueError("精看缺少规范名")
    raw_usable = obj.get("usable", obj.get("可用", True))
    if isinstance(raw_usable, str):
        usable = raw_usable.strip().lower() not in ("false", "0", "no", "否", "不可用", "不能", "看不清")
    else:
        usable = True if raw_usable is None else bool(raw_usable)
    res = {"name": name, "desc": str(obj.get("desc", obj.get("描述", "")) or "").strip(),
           "usable": usable,
           "clarity": str(obj.get("clarity", obj.get("清晰度", "")) or "").strip()[:12],
           "label": _parse_label(obj.get("label")),
           "thought": str(obj.get("thought", obj.get("思考", "")) or "").strip()[:120]}
    attrs = {}
    for k in ONTOLOGY_FIELDS:
        v = ""
        for alias in _FOCUS_KEY_ALIASES.get(k, (k,)):
            v = str(obj.get(alias, "") or "").strip()
            if v:
                break
        if v:
            attrs[k] = v
    res["meta"] = attrs
    return res


def _locate_one(cfg, path, timeout=120, retries=1, delay=1.0):
    """阶段1 逐帧定位：整帧只找候选物料并给框（不看细节）；返回 [{"name","bbox":[x,y,w,h]}]（归一化）。"""
    im = Image.open(path).convert("RGB")
    url, (sw, sh) = image_data_url(im)
    locate_prompt = (cfg.get("locate_prompt") or "").strip() or LOCATE_PROMPT
    msgs = [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": url}},
                {"type": "text", "text": locate_prompt}]}]
    last = None
    for attempt in range(max(0, int(retries)) + 1):
        try:
            text = llm_chat(cfg, msgs, timeout=timeout)
            boxes = parse_llm_boxes(text, [], sw, sh)
            out = []
            for name, x, y, w, h in boxes:
                if w * h > 0.6 or min(w, h) < 0.006:
                    continue  # 整个场景/容器本体或极小噪点
                out.append({"name": (name or "").strip()[:8], "bbox": [x, y, w, h]})
            out.sort(key=lambda b: b["bbox"][2] * b["bbox"][3], reverse=True)
            return out[:24]
        except Exception as e:
            last = e
            if attempt < retries:
                time.sleep(delay)
    raise last


def _merge_locate_boxes(first, second, iou_thr=0.45, limit=24):
    """合并同一帧的两遍定位结果：保留第一遍全部框，第二遍只补充与已有框不重叠的新框
    （单次定位偶发漏掉深色/小件物品，两遍取并集降低漏检，同时不产生重复框）。"""
    out = list(first or [])
    for nb in second or []:
        if any(_iou(nb["bbox"], ex["bbox"]) >= iou_thr for ex in out):
            continue
        out.append(nb)
    out.sort(key=lambda b: b["bbox"][2] * b["bbox"][3], reverse=True)
    return out[:limit]


def _crop_sharpness(crop):
    """裁剪图清晰度（边缘梯度均值，越大越清晰）。"""
    g = np.asarray(crop.convert("L"), dtype=np.float32)
    if g.shape[0] < 3 or g.shape[1] < 3:
        return 0.0
    return float(np.abs(np.diff(g, axis=1)).mean() + np.abs(np.diff(g, axis=0)).mean())


def _ahash(crop):
    """16×16 均值哈希，用于跳过同一实例近乎重复的裁剪帧。"""
    g = np.asarray(crop.convert("L").resize((16, 16), Image.BILINEAR), dtype=np.float32)
    return g > float(g.mean())


def _hash_dist(a, b):
    return int(np.sum(a != b))


ZOOM_TOOL = [{
    "type": "function",
    "function": {
        "name": "zoom_region",
        "description": "把当前看到的图像中的某块区域从原图重新裁剪并放大，返回放大图后再继续看"
                       "（用于看清小标签、小字、封装细节）。可多次调用。",
        "parameters": {
            "type": "object",
            "properties": {
                "x1": {"type": "number", "description": "区域左上角 x（0~1000 归一化，相对当前所见图像）"},
                "y1": {"type": "number", "description": "区域左上角 y（0~1000 归一化，相对当前所见图像）"},
                "x2": {"type": "number", "description": "区域右下角 x（0~1000 归一化，相对当前所见图像）"},
                "y2": {"type": "number", "description": "区域右下角 y（0~1000 归一化，相对当前所见图像）"},
                "reason": {"type": "string", "description": "为什么要放大这块区域（可省略）"},
            },
            "required": ["x1", "y1", "x2", "y2"],
        },
    },
}]


def _padded_rect(bbox, pad=0.08):
    """定位框（归一化 x,y,w,h）四周留出边距并裁到画面内；返回 rect(x,y,w,h)。"""
    x, y, w, h = bbox
    x1, y1 = max(0.0, x - pad * w), max(0.0, y - pad * h)
    x2, y2 = min(1.0, x + w + pad * w), min(1.0, y + h + pad * h)
    if x2 <= x1 or y2 <= y1:
        raise ValueError("空裁剪框")
    return [x1, y1, x2 - x1, y2 - y1]


def _crop_rect(im, rect):
    """按归一化 rect(x,y,w,h) 从原图裁出原生分辨率的裁剪图。"""
    W, H = im.size
    x, y, w, h = rect
    px1, py1 = int(round(x * W)), int(round(y * H))
    px2 = max(px1 + 1, min(W, int(round((x + w) * W))))
    py2 = max(py1 + 1, min(H, int(round((y + h) * H))))
    return im.crop((px1, py1, px2, py2))


def _apply_zoom(im, base_rect, coords, min_orig_px=16, min_side=320, max_side=768, max_zoom=24.0):
    """执行模型的 zoom_region 请求：把“当前视图”内的 0~1000 归一化区域映射回原图，
    从原图重新裁剪并放大（每次回到原图取原始像素，避免在放大图上反复插值糊掉）；
    返回 (放大后的视图, 新视图对应的原图 rect)。"""
    x1, y1, x2, y2 = [float(v) for v in coords]
    if max(x1, y1, x2, y2) <= 1.5:
        x1, y1, x2, y2 = x1 * 1000.0, y1 * 1000.0, x2 * 1000.0, y2 * 1000.0
    x1, x2 = sorted((max(0.0, min(1000.0, x1)), max(0.0, min(1000.0, x2))))
    y1, y2 = sorted((max(0.0, min(1000.0, y1)), max(0.0, min(1000.0, y2))))
    if x2 - x1 < 2 or y2 - y1 < 2:
        raise ValueError("放大区域过小")
    bx, by, bw, bh = base_rect
    ox = bx + (x1 / 1000.0) * bw
    oy = by + (y1 / 1000.0) * bh
    ow = ((x2 - x1) / 1000.0) * bw
    oh = ((y2 - y1) / 1000.0) * bh
    W, H = im.size
    min_w, min_h = min_orig_px / float(W), min_orig_px / float(H)
    if ow < min_w:  # 区域太小（不足 min_orig_px 像素）时以中心向外扩到最小可裁尺寸
        cx = ox + ow / 2.0
        ox, ow = cx - min_w / 2.0, min_w
    if oh < min_h:
        cy = oy + oh / 2.0
        oy, oh = cy - min_h / 2.0, min_h
    ow, oh = min(ow, 1.0), min(oh, 1.0)
    ox = max(0.0, min(1.0 - ow, ox))
    oy = max(0.0, min(1.0 - oh, oy))
    new_rect = [ox, oy, ow, oh]
    sub = _crop_rect(im, new_rect)
    sw, sh = sub.size
    zoom = min(max_zoom, max(1.0, min_side / float(max(1, min(sw, sh)))))
    if max(sw, sh) * zoom > max_side:
        zoom = max_side / float(max(sw, sh))
    if zoom != 1.0:
        sub = sub.resize((max(1, int(round(sw * zoom))), max(1, int(round(sh * zoom)))),
                         Image.LANCZOS)
    return sub, new_rect


def _zoom_args(tc):
    """解析工具调用参数为 [x1,y1,x2,y2]；非法返回 None。"""
    fn = tc.get("function") or {}
    try:
        args = json.loads(fn.get("arguments") or "{}")
        return [float(args.get(k)) for k in ("x1", "y1", "x2", "y2")]
    except Exception:
        return None


def _focus_one(cfg, frame_img, rect, aspect=1.0, timeout=120, retries=1, delay=1.0, max_zooms=4):
    """阶段3 单物体精看（ReAct：思考→调用 zoom_region 放大→观察放大图→再思考）：
    先给模型看该物体的裁剪图，是否放大、放大哪块、放大几次由模型自己决定；
    每轮记录它的 Thought（正文一句话）与 Action（放大区域/原因）到 trace，看清后输出最终 JSON。
    返回 {"name","desc","meta","label","thought","zooms","trace"}；失败自动重试一次。"""
    base_prompt = (cfg.get("inventory_prompt") or "").strip() or INVENTORY_PROMPT
    last = None
    for attempt in range(max(0, int(retries)) + 1):
        try:
            view = _crop_rect(frame_img, rect)
            url, (vw, vh) = image_data_url(view, max_side=768)
            hint = (f"\n补充信息：当前裁剪图对应原图框选区域，宽高比约 {aspect:.2f}:1（宽:高），"
                    f"四周留有少量边距；当前视图像素约 {vw}×{vh}。")
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": url}},
                    {"type": "text", "text": base_prompt + hint}]}]
            zooms, cur_rect, trace = 0, rect, []
            for _step in range(max_zooms + 2):
                allow_tools = zooms < max_zooms
                raw = llm_chat_raw(cfg, messages, timeout=timeout,
                                   tools=ZOOM_TOOL if allow_tools else None)
                tcs = raw.get("tool_calls") or []
                if not tcs:
                    res = _parse_focus(extract_json(_message_text(raw)))
                    res["zooms"] = zooms
                    res["trace"] = trace
                    return res
                if not allow_tools:
                    break
                thought = _message_text(raw)[:120]  # 显式 ReAct 的 Thought
                messages.append({"role": "assistant", "content": raw.get("content") or "",
                                 "tool_calls": tcs})
                new_urls, actions = [], []
                for tc in tcs:
                    fn = (tc.get("function") or {}).get("name")
                    tc_id = tc.get("id") or ""
                    coords = _zoom_args(tc) if fn == "zoom_region" else None
                    if coords is None:
                        messages.append({
                            "role": "tool", "tool_call_id": tc_id,
                            "content": "工具调用失败：只支持 zoom_region(x1,y1,x2,y2)，坐标为 0~1000 归一化。"})
                        continue
                    reason = ""
                    try:
                        reason = str(json.loads((tc.get("function") or {}).get("arguments") or "{}")
                                     .get("reason", ""))[:60]
                    except Exception:
                        pass
                    sub, cur_rect = _apply_zoom(frame_img, cur_rect, coords)
                    zooms += 1
                    actions.append({"coords": [int(v) for v in coords], "reason": reason})
                    u, _ = image_data_url(sub, max_side=768)
                    new_urls.append(u)
                    messages.append({"role": "tool", "tool_call_id": tc_id,
                                     "content": "已放大该区域，放大后的图像见下一条消息。"})
                trace.append({"step": _step, "thought": thought, "actions": actions})
                if new_urls:
                    content = [{"type": "image_url", "image_url": {"url": u}} for u in new_urls]
                    content.append({"type": "text", "text":
                                    "这是放大后的图像（当前视图已更新）。请先写一句简短思考，再决定继续调用 "
                                    "zoom_region 或直接输出最终 JSON。"})
                    messages.append({"role": "user", "content": content})
                else:
                    messages.append({"role": "user", "content": "请根据当前图像直接输出最终 JSON。"})
            # 放大轮次用尽：不带工具再要一次最终结论
            raw = llm_chat_raw(cfg, messages, timeout=timeout)
            res = _parse_focus(extract_json(_message_text(raw)))
            res["zooms"] = zooms
            res["trace"] = trace
            return res
        except Exception as e:
            last = e
            if attempt < retries:
                time.sleep(delay)
    raise last
