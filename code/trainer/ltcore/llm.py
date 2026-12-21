"""大模型自动标注领域逻辑：OpenAI 兼容调用、响应解析、提示词构建、基准盘点与并发检测。

不依赖 Tk；进度通过回调上报，由界面层转成队列消息。
"""
import base64
import difflib
import hashlib
import io
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image

from .config import (CONSOLIDATE_PROMPT, DEFAULT_AI_PROMPT, DEFAULT_WORKERS,
                     INVENTORY_PROMPT, LOCATE_PROMPT, MAX_WORKERS,
                     ONTOLOGY_FIELDS, OUTPUT_FORMAT_RULES, SYSTEM_PROMPT,
                     normalize_track_cfg)
from .keyframes import select_keyframes_for_project, split_images_by_source


# ---- 传输 ----
def llm_chat_raw(cfg, messages, timeout=90, tools=None, tool_choice=None, temperature=None):
    """调用 OpenAI 兼容接口，返回 assistant message（含 content / tool_calls），供工具调用循环使用。
    temperature 缺省 0（最稳定）；仲裁等需要少量多样性的场景可显式传 0.1。"""
    import urllib.error
    import urllib.request
    url = cfg["base_url"].rstrip("/") + "/chat/completions"
    # enable_thinking=false：关闭混合思考模型的思考模式，提速并避免思考文本混入输出；
    # cfg["enable_thinking"]=True 时打开思考模式（推理内容走 reasoning_content，不进正文）
    payload = {"model": cfg["model"], "messages": messages,
               "temperature": 0 if temperature is None else float(temperature),
               "enable_thinking": bool(cfg.get("enable_thinking"))}
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = tool_choice or "auto"
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, method="POST", headers={
        "Content-Type": "application/json",
        "Authorization": "Bearer " + cfg["api_key"]})
    try:
        # 大模型请求直连，不继承系统里可能残留的 VPN/代理环境变量
        # （HTTP_PROXY/HTTPS_PROXY 指向已退出的本地代理时会被 WinError 10061 拒绝）。
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as e:
        detail = ""
        try:
            detail = e.read().decode("utf-8", "replace")[:300]
        except Exception:
            pass
        raise RuntimeError(f"HTTP {e.code} {detail}".strip())
    except Exception as e:
        raise RuntimeError(str(e))
    try:
        return data["choices"][0]["message"]
    except Exception:
        raise RuntimeError("返回格式异常：" + json.dumps(data, ensure_ascii=False)[:300])


def _message_text(msg):
    """取 assistant message 的文本内容（兼容 content 为字符串或分段列表）。"""
    c = (msg or {}).get("content")
    if isinstance(c, list):
        return "".join(p.get("text", "") for p in c if isinstance(p, dict)).strip()
    return (c or "").strip()


def llm_chat(cfg, messages, timeout=90, temperature=None):
    return _message_text(llm_chat_raw(cfg, messages, timeout=timeout, temperature=temperature))


def image_data_url(pil_img, max_side=1280):
    im = pil_img.convert("RGB")
    w, h = im.size
    scale = min(1.0, max_side / max(w, h))
    if scale < 1.0:
        im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii"), im.size


# ---- 响应解析 ----
def extract_json(text):
    """健壮提取模型输出中的 JSON：兼容 fenced、裸数组、多段/尾部解释。"""
    s = text.strip()
    if "```" in s:
        parts = s.split("```")
        if len(parts) >= 2:
            s = parts[1]
        if s.lstrip().startswith("json"):
            s = s.lstrip()[4:]
    s = s.strip()
    try:
        return json.loads(s)
    except Exception:
        pass
    a = s.find("{")
    if a < 0:
        raise ValueError("模型输出中没有 JSON")
    depth = 0
    in_str = False
    esc = False
    for i in range(a, len(s)):
        c = s[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return json.loads(s[a:i + 1])
    raise ValueError("模型输出中没有 JSON")


def parse_llm_boxes(text, classes, img_w, img_h):
    obj = extract_json(text)
    if isinstance(obj, dict):
        items = obj.get("objects") or obj.get("boxes") or []
    else:
        items = obj or []
    out = []
    for it in items:
        if not isinstance(it, dict):
            continue
        name = str(it.get("class", it.get("label", it.get("name", ""))) or "").strip()
        if not name:
            name = classes[0] if len(classes) == 1 else "目标"
        bbox = it.get("bbox") or it.get("box") or it.get("bbox_2d")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            continue
        try:
            x1, y1, x2, y2 = [float(v) for v in bbox]
        except Exception:
            continue
        mx = max(x1, y1, x2, y2)
        if mx > 1.5:
            if mx <= 1000.0:  # Qwen VL 常用的 0~1000 相对坐标
                x1, y1, x2, y2 = x1 / 1000.0, y1 / 1000.0, x2 / 1000.0, y2 / 1000.0
            else:  # 原图像素坐标
                x1, x2 = x1 / max(1, img_w), x2 / max(1, img_w)
                y1, y2 = y1 / max(1, img_h), y2 / max(1, img_h)
        x1, x2 = sorted((max(0.0, min(1.0, x1)), max(0.0, min(1.0, x2))))
        y1, y2 = sorted((max(0.0, min(1.0, y1)), max(0.0, min(1.0, y2))))
        w, h = x2 - x1, y2 - y1
        if w < 0.005 or h < 0.005:
            continue
        out.append((name, x1, y1, w, h))  # 返回 (类别名, x, y, w, h)，类别由主线程补入
    return out


def _iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def dedupe_boxes(named, iou_thr=0.7):
    """同类且 IoU>阈值 的框视为同一物体的重复输出，保留面积较大者；
    不同类的嵌套框（外箱+内隔板）不受影响。"""
    order = sorted(range(len(named)),
                   key=lambda i: named[i][3] * named[i][4], reverse=True)
    keep = []
    for i in order:
        if any(named[i][0] == named[j][0]
               and _iou(named[i][1:], named[j][1:]) > iou_thr for j in keep):
            continue
        keep.append(i)
    return [named[i] for i in sorted(keep)]


def normalize_name(name, names, aliases=None):
    """把模型输出的名称归一到基准清单中的规范名；无法匹配返回 None。
    顺序：完全一致 → 别名表 → 包含关系（唯一/最长）→ 高相似度模糊匹配（须明显领先第二名）。"""
    n = (name or "").strip()
    if not n:
        return None
    if n in names:
        return n
    probes = [n]
    # 去掉模型常带的括号注释，如“纸包（方形）”
    base = n.split("（")[0].split("(")[0].strip()
    if base and base != n:
        probes.append(base)
        if base in names:
            return base
    aliases = aliases or {}
    for p in probes:
        can = aliases.get(p)
        if can and can in names:
            return can
    # 包含/模糊匹配不得跨标签编号（如无编号的“方形纸包”不能认成“V标方形纸包”，
    # T/U 等不同编号也不能互认）：只允许找标签区分词完全相同的规范名
    def _same_lab(p, x):
        return _name_label_tokens(p) == _name_label_tokens(x)

    for p in probes:
        hits = [x for x in names if _same_lab(p, x) and (x in p or p in x)]
        if hits:
            # 多个候选时取长度最接近的一个（通常是最具体的那个）
            return max(hits, key=lambda x: len(x))
    for p in probes:
        scores = sorted(((difflib.SequenceMatcher(None, p, x).ratio(), x)
                         for x in names if _same_lab(p, x)), reverse=True)
        if not scores:
            continue
        best, best_name = scores[0]
        second = scores[1][0] if len(scores) > 1 else 0.0
        # 阈值收紧并要求领先：避免“小纸包”被随机归到“方形包裹”或“纸质包装件”
        if best >= 0.66 and best - second >= 0.08:
            return best_name
    return None


# ---- 提示词 ----
def _manifest_descriptor(name, desc, meta):
    """把物料的本质属性（品类/材质/形态/结构/用途）与描述拼成一句，供闭集提示词区分相近类。
    标明“本质属性/外观描述”，提醒模型以本质属性为准、忽略描述里的位置/大小等偶然信息。"""
    attrs = (meta or {}).get(name) or {}
    parts = []
    for k in ONTOLOGY_FIELDS:
        v = str(attrs.get(k, "") or "").strip()
        if v and v not in parts:
            parts.append(v)
    d = str((desc or {}).get(name, "") or "").strip()
    if parts:
        # 有本体本质属性时不再拼接自由描述，避免旧描述里的位置/大小等偶然信息干扰分类
        return "本质属性：" + "；".join(parts)
    return d


def closed_set_prompt(manifest):
    names = manifest.get("names", [])
    desc = manifest.get("desc", {}) or {}
    meta = manifest.get("meta", {}) or {}
    lines = []
    for n in names:
        d = _manifest_descriptor(n, desc, meta)
        lines.append(f"{n}（{d}）" if d else n)
    return (
        "本场景标准物料清单（只允许使用这些名称，class 字段必须逐字原样输出）：\n" + "\n".join(lines) + "\n"
        "检测要求：\n"
        "1. 每个独立个体单独一个框；互相包含、嵌套或紧挨的不同物料（如外包装与其内部物品）必须分开；\n"
        "2. class 字段必须逐字等于清单中的某个名称，禁止同义词、别称、缩写，"
        "禁止加颜色/大小/方位/动作等修饰词；清单里没有的名称一律不要输出；\n"
        "3. 同一物料在所有图片、所有框中必须始终使用同一个清单名称；"
        "清单中不同名称代表不同物料，严禁混用；\n"
        "4. 仅按本质属性（品类、材质、形态、结构、用途）匹配名称，并仔细比对属性细节：长宽比/厚薄/轮廓、"
        "有无盖/隔层/提手、封口方式等，选择最接近的一类；外观描述里的位置（左/右/上/下/中间/角落）、"
        "绝对大小、数量、颜色、持有人动作等绝不能作为归类依据；\n"
        "5. 品类/形态不同的相近名称严禁混用（“袋”与“包”、“盒”与“箱”、“板”与“片”等），"
        "同品类但比例/厚薄/结构不同的名称也必须按属性细节区分；"
        "标签/贴纸/标牌等标识载体必须按标签上的实际内容选择对应名称（叉号/对勾/箭头等符号形状、"
        "字母/文字、数字、条码、二维码、图案），不得按形状/材质选，也不得全部归为泛称标签；\n"
        "6. 括号里的信息只用于判断“是不是这个物料”，不要写进 class 字段；\n"
        "7. 同一物体不要输出重复或高度重叠的框；清单中没有的名称一律不输出。\n"
        "只输出 JSON，不要任何解释或 Markdown，格式：\n"
        '{"objects":[{"class":"名称","bbox":[x1,y1,x2,y2]}]}\n'
        "bbox 使用 0~1000 的归一化坐标（整数，x1,y1 为左上角，x2,y2 为右下角）；"
        '没有物料时输出 {"objects":[]}。')


def build_task_prompt(cfg_prompt, classes):
    """自由命名模式提示词：用户提示词 + 已有物料说明 + 固定 JSON 格式约束。"""
    if classes:
        cls_note = ("已有物料名称：" + "、".join(classes) +
                    "。图中属于这些物料的目标必须使用对应的已有名称；"
                    "其他种类的物料请用新的具体名称。")
    else:
        cls_note = "当前还没有已有物料名称，请为每种物料起一个具体的名称。"
    task = (cfg_prompt or DEFAULT_AI_PROMPT).strip()
    if "{classes}" in task:
        task = task.replace("{classes}", cls_note)
    else:
        task = task + "\n" + cls_note
    return task + "\n" + OUTPUT_FORMAT_RULES


def _vision_messages(pil_img, prompt):
    url, size = image_data_url(pil_img)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": url}},
            {"type": "text", "text": prompt}]}]
    return messages, size


# ---- 检测 ----
def detect_boxes(cfg, img_path, classes, manifest=None, timeout=120):
    """对单张图调用大模型检测，返回 [(规范名, x, y, w, h), …]。"""
    if not cfg.get("api_key"):
        raise RuntimeError("未配置 API Key，请先在「接口设置」中填写")
    im = Image.open(img_path).convert("RGB")
    if manifest and manifest.get("names"):
        prompt = closed_set_prompt(manifest)
    else:
        prompt = build_task_prompt(cfg.get("prompt"), classes)
    messages, (sw, sh) = _vision_messages(im, prompt)
    text = llm_chat(cfg, messages, timeout=timeout)
    named = parse_llm_boxes(text, classes, sw, sh)
    if manifest and manifest.get("names"):
        names = manifest["names"]
        aliases = manifest.get("aliases") or {}
        normed = []
        for name, x, y, w, h in named:
            n2 = normalize_name(name, names, aliases)
            if n2:
                normed.append((n2, x, y, w, h))
        named = normed
    return dedupe_boxes(named)


def detect_with_retry(cfg, img_path, classes, manifest=None, retries=1, delay=1.0):
    """失败重试一次；返回 (boxes, elapsed, error)。"""
    t0 = time.time()
    last = None
    for attempt in range(retries + 1):
        try:
            return detect_boxes(cfg, img_path, classes, manifest), time.time() - t0, None
        except Exception as e:
            last = e
            if attempt < retries:
                time.sleep(delay)
    return None, time.time() - t0, str(last)


# ---- 阶段A：基准清单 ----
def _prompt_fingerprint(cfg):
    """盘点工作流提示词（定位/精看/归并）指纹：任一提示词一改，旧基准与缓存全部失效。"""
    inv = (cfg.get("inventory_prompt") or "").strip() or INVENTORY_PROMPT
    cons = (cfg.get("consolidate_prompt") or "").strip() or CONSOLIDATE_PROMPT
    loc = (cfg.get("locate_prompt") or "").strip() or LOCATE_PROMPT
    raw = "refine-v6-react\n" + loc + "\n" + inv + "\n" + cons
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def prompt_signature(cfg):
    """盘点基准清单指纹：提示词、归并工作流或界面「高级参数」（跨帧/跟踪/归并阈值）一改，
    旧基准清单自动失效重建（定位/精看逐裁剪缓存仍按提示词指纹复用，不会全部重算）。"""
    track = normalize_track_cfg((cfg or {}).get("track_cfg"))
    raw = ("workflow-v16-max-box-filter\n" + _prompt_fingerprint(cfg)
           + "\n" + json.dumps(track, sort_keys=True))
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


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


# 精看阶段交给模型的工具：把当前视图中的一块区域从原图重新裁剪并放大后回喂（是否放大由模型自己决定）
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
    p = Path(__file__).resolve().parent.parent / "models" / "person_reid_youtu.onnx"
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
        p = Path(__file__).resolve().parent.parent / "models" / "vitTracker.onnx"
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
        p = Path(__file__).resolve().parent.parent / "models" / "vitTracker.onnx"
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


_SYMBOL_WORDS = ("叉号", "对勾", "箭头", "星形", "菱形", "三角形", "波浪", "十字", "圆形")


def _label_token(text):
    """把标签内容转成可放进规范名的区分词（V→V标、LL→LL标、叉号→叉号标）；无法表达返回空。"""
    t = re.sub(r"\s+", "", str(text or ""))
    if not t:
        return ""
    if re.fullmatch(r"[A-Za-z0-9]{1,4}", t):
        return t.upper() + "标"
    if "图案" in t:
        return "图案标"
    for w in _SYMBOL_WORDS:
        if w in t:
            return w + "标"
    if re.fullmatch(r"[\u4e00-\u9fff]{1,2}", t):
        return t + "标"
    return ""


def _compose_name(base, label_text):
    """规范名 = 标签区分词 + 精看基础名；超过 10 字时依次去掉材质长词、结构修饰，最后保留品类尾部。"""
    base = re.sub(r"\s+", "", str(base or ""))
    tok = _label_token(label_text)
    if not tok or tok in base:
        return base
    if len(tok) + len(base) <= 10:
        return tok + base
    b = base
    for mat in ("牛皮纸", "瓦楞纸板", "瓦楞纸", "牛皮", "塑料", "金属"):
        if mat in b and len(tok) + len(b) - len(mat) <= 10:
            return tok + b.replace(mat, "")
    for pre in ("双道胶带", "十字胶带", "井字胶带", "井字形胶带", "井字形", "十字形",
                "横向胶带", "竖向胶带", "多道胶带", "露瓦楞边", "扁平"):
        if pre in b and len(tok) + len(b) - len(pre) <= 10:
            return tok + b.replace(pre, "")
    tail = b[-5:] if len(tok) + 5 <= 10 else b[-4:]
    return tok + tail


def merge_inventories(inventories):
    """以物料最全的一帧为基准，其余帧只补充“真正新出现”的类别，避免同义重复。
    inventories 每项为 (names, desc, meta)；返回同样三元组。"""
    names, desc, meta = [], {}, {}
    if not inventories:
        return names, desc, meta
    base_n, base_d, base_m = max(inventories, key=lambda t: len(t[0]))
    names, desc, meta = list(base_n), dict(base_d), dict(base_m or {})
    for inv in inventories:
        nk, dk = inv[0], inv[1]
        mk = inv[2] if len(inv) > 2 else {}
        for n in nk:
            if normalize_name(n, names) is None:
                names.append(n)
                desc[n] = dk.get(n, "")
                if mk.get(n):
                    meta[n] = mk[n]
    return names, desc, meta


_SHAPE_GROUPS = {
    "方": ("方", "扁"),
    "小长方": ("小长方", "小号长方"),
    "大长方": ("大长方", "大号长方"),
    "长条": ("长条", "细长", "条形", "条状", "长形"),
    "软皱": ("软皱", "揉皱", "软质", "皱褶"),
    "瓦楞": ("瓦楞",),
    "圆": ("圆", "柱", "卷", "球"),
    "袋": ("袋",),
    "盒": ("盒",),
    "箱": ("箱",),
    "板": ("板", "片", "隔挡", "格挡"),
    "杆": ("杆", "管", "棒", "轴"),
    "架": ("架", "钩"),
    "线": ("线", "缆"),
}

# 品类族：名称/品类属性 → 粗品类，用于抵抗各帧 kind 用词不一致（屏/显示器/电子设备等）
# 顺序重要：先判“线缆/显示器”等更具体的品类词，避免“显示器线缆”被当成显示器
_KIND_FAMILY_RULES = (
    ("线缆", ("线缆", "线材", "电缆", "导线", "连接线", "数据线", "线束", "电源线")),
    ("标签", ("标签", "贴纸", "标牌", "标识", "铭牌")),
    ("显示器", ("显示器", "显示屏", "屏幕", "显示设备", "液晶屏")),
    ("工具", ("工具", "刀")),
    ("支架", ("支架", "架", "钩")),
    ("筒卷", ("卷筒", "卷", "筒")),
    ("管", ("管",)),
    ("箱", ("箱",)),
    ("盒", ("盒",)),
    ("袋", ("袋",)),
    ("包", ("包", "包裹")),
    ("板", ("板", "片", "隔层", "内衬")),
    ("杆", ("杆", "棒", "轴", "棍")),
    ("块", ("块",)),
    ("纸", ("纸", "卡纸")),
)


def _shape_tokens(name):
    """名称里的形状/结构特征标签，用于阻止归并把不同形状的物料混为一类。
    先剥离“纸板箱/木板盒/塑料盒”里的材质词（板是材质不是形状），避免误判形状冲突；
    “小长方形/大长方形”单独成词（同时保留“长条”），避免大小不同的长方形被当成同一形状。"""
    t = re.sub(r"(?:瓦楞)?(?:纸板|木板|塑料|金属)(?=箱|盒|袋|包)", "", name or "")
    t = t.replace("平板", "").replace("面板", "")  # “平板显示器/面板”里的板不是形状特征
    t = t.replace("小长方形", "小长方").replace("大长方形", "大长方").replace("长方形", "长条")
    tokens = {k for k, kws in _SHAPE_GROUPS.items() if any(w in t for w in kws)}
    if tokens & {"小长方", "大长方"}:
        tokens.add("长条")
    return tokens


_LABEL_NAME_WORDS = ("叉号标", "对勾标", "箭头标", "图案标", "文字标", "数字标", "条码标",
                     "二维码标", "符号标")


def _name_label_tokens(name):
    """名称里的标签区分词（如 V标、LL标、叉号标），标签内容不同的物料不得合并。"""
    s = str(name or "")
    out = {m.group(1).upper() + "标" for m in re.finditer(r"([A-Za-z0-9]{1,4})标", s)}
    out |= {w for w in _LABEL_NAME_WORDS if w in s}
    return out


def _norm_attr(v):
    return re.sub(r"\s+", "", str(v or "")).strip()


# 材质大类词表（通用）：仅用于判断“材质明显不同”（如纸质 vs 金属），同族或未知不判冲突
_MATERIAL_FAMILIES = (
    ("纸", ("纸",)),
    ("塑", ("塑料", "塑胶", "pvc", "亚克力", "树脂", "泡沫", "海绵", "尼龙", "橡胶", "硅胶")),
    ("金属", ("金属", "铁", "钢", "铝", "铜", "合金", "镀锌", "不锈钢")),
    ("木", ("木", "密度板", "胶合板")),
    ("玻璃", ("玻璃",)),
    ("布", ("布", "织物", "棉", "麻", "帆布", "无纺布")),
    ("陶瓷", ("陶瓷", "瓷")),
    ("皮革", ("皮革", "皮")),
)


def _material_family(v):
    s = _norm_attr(v).lower()
    if not s:
        return ""
    for fam, kws in _MATERIAL_FAMILIES:
        if any(k in s for k in kws):
            return fam
    return ""


# 标识载体类（标签/贴纸/标牌等）：按承载内容类型区分，内容类型不同不得合并
_LABEL_CUES = ("标签", "贴纸", "标牌", "标识", "铭牌", "二维码", "条码")
_LABEL_CONTENT_GROUPS = (
    ("叉号", ("叉号", "叉形", "叉", "×", "✗", "✘", "x符号", "x形")),
    ("对勾", ("对勾", "勾号", "√", "✓")),
    ("箭头", ("箭头", "指向")),
    ("文字", ("文字", "文本", "字母", "汉字", "手写", "代号")),
    ("数字", ("数字", "编号", "序号")),
    ("条码", ("条码", "条形码", "barcode")),
    ("二维码", ("二维码", "qr")),
    ("图案", ("图案", "logo", "图标", "图形", "图片")),
    ("符号", ("符号",)),
    ("空白", ("空白", "无内容")),
)


def _is_label_like(name, attrs):
    s = ((name or "") + " " + str((attrs or {}).get("kind", "")) + " "
         + str((attrs or {}).get("function", ""))).lower()
    return any(w in s for w in _LABEL_CUES)


def _label_content_tokens(name, attrs):
    """提取标识载体的内容类型标签（文字/数字/条码/二维码/图案/符号/空白）。"""
    s = ((name or "") + " " + str((attrs or {}).get("structure", ""))).lower()
    return {label for label, kws in _LABEL_CONTENT_GROUPS if any(k in s for k in kws)}


def _form_tokens(v):
    """形态细节的基础形状标签：取括号前的核心词，并剔除“长宽比”等比例词干扰。"""
    s = re.split(r"[（(]", str(v or ""))[0]
    s = re.sub(r"长宽比|高宽比|长宽|厚薄|轮廓|边角|扁平|细长", "", s)
    return _shape_tokens(s)


_RATIO_RE = re.compile(r"(\d+(?:\.\d+)?)\s*[:：]\s*(\d+(?:\.\d+)?)")


def _aspect_ratios(attrs):
    """从形态/结构细节中提取长宽比（如“长宽比约 2:1”→ 2.0），用于区分比例明显不同的相近物料。"""
    s = " ".join(str((attrs or {}).get(k, "") or "") for k in ("form", "structure"))
    out = []
    for a, b in _RATIO_RE.findall(s):
        try:
            va, vb = float(a), float(b)
            if va > 0 and vb > 0:
                out.append(va / vb)
        except ValueError:
            pass
    return out


def _shape_sig(name):
    """名称里的“主形状”签名（方/小长方/大长方/长方/圆），只用于阻止形状明显不同的物料合并。
    像“瓦楞”“线”“板”等次要特征不参与冲突判定，避免互相抵消导致方形和长方形混并。"""
    return _shape_tokens(name) & {"方", "小长方", "大长方", "长条", "圆"}


def _kind_family(name, attrs):
    """品类族：先按名称里的具体品类词判定，再看 kind 属性，容忍各帧 kind 用词不一致。
    “显示器线缆”按名称含“线缆”归到线缆而不是显示器；“带线黑框显示器”归显示器。"""
    n = (name or "").lower()
    k = str((attrs or {}).get("kind", "") or "").lower()
    for src in (n, k):
        if not src:
            continue
        for fam, kws in _KIND_FAMILY_RULES:
            if any(w in src for w in kws):
                return fam
    return ""


def _material_family_soft(v):
    """容错版材质大类：描述里同时含多种材质/不确定（桌面边框+玻璃屏幕、塑料或金属、疑似…）
    时不判为明确材质，避免把同一件物品的不同描述误判成材质冲突。"""
    s = str(v or "").strip().lower()
    if not s:
        return ""
    if any(w in s for w in ("或", "/", "、", "边框", "屏幕", "玻璃", "疑似", "未知")):
        return ""
    return _material_family(s)


def _attrs_conflict(m1, m2, meta):
    """本体论本质属性冲突判定（只认稳定物理/功能属性，避免描述噪声误杀合并）：
    - 材质大类明显不同（纸/塑/金属/木/布/玻璃…）→ 冲突；
    - 品类族明显不同（箱/盒/袋/包/板/杆/管/卷筒/标签/显示器/线缆/支架…）→ 冲突；
    - 标识载体（标签/贴纸/标牌等）：承载内容类型不同 → 冲突（不合并）。"""
    a = (meta or {}).get(m1) or {}
    b = (meta or {}).get(m2) or {}
    fa, fb = _material_family_soft(a.get("material")), _material_family_soft(b.get("material"))
    if fa and fb and fa != fb:
        return True
    ka, kb = _kind_family(m1, a), _kind_family(m2, b)
    if ka and kb and ka != kb:
        return True
    if _is_label_like(m1, a) and _is_label_like(m2, b):
        ca = _label_content_tokens(m1, a)
        cb = _label_content_tokens(m2, b)
        if ca and cb and not (ca & cb):
            return True
    return False


def _merge_conflict(m1, m2, meta):
    """合并前的整对冲突判定：本质属性冲突，或主形状明显不同/标签内容不同。"""
    if _attrs_conflict(m1, m2, meta):
        return True
    a, b = _shape_sig(m1), _shape_sig(m2)
    if a and b and a != b:
        return True
    la, lb = _name_label_tokens(m1), _name_label_tokens(m2)
    if la != lb:
        return True  # 标签/编号不同的物料（含“有编号 vs 无编号”）不得合并，T/U/R 是不同零件
    return False


def _compatible_components(members, meta):
    """组内成员按“两两不冲突”划成相容子组（连通分量），只返回成员数≥2 的子组。"""
    parent = {m: m for m in members}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, m1 in enumerate(members):
        for m2 in members[i + 1:]:
            if not _merge_conflict(m1, m2, meta):
                r1, r2 = find(m1), find(m2)
                if r1 != r2:
                    parent[r2] = r1
    comps = {}
    for m in members:
        comps.setdefault(find(m), []).append(m)
    return [c for c in comps.values() if len(c) >= 2]


def _apply_name_mapping(names, desc, meta, mapping):
    """按 名称→规范名 映射重建清单（保持出现顺序，丢弃被并掉的别名）。"""
    out_names, out_desc, out_meta, seen = [], {}, {}, set()
    for n in names:
        can = mapping.get(n, n)
        if can in seen:
            continue
        seen.add(can)
        out_names.append(can)
        if can == n:
            out_desc[can] = desc.get(n, "")
            if n in meta:
                out_meta[can] = meta[n]
        else:
            out_desc[can] = desc.get(can) or desc.get(n, "")
            out_meta[can] = meta.get(can) or meta.get(n) or {}
    return out_names, out_desc, out_meta


def _family_canonical(family, members):
    """为一整个品类族选最通用的规范名（优先族名本身，如 显示器 / 线缆）。"""
    if any(family in m for m in members):
        return family
    kws = next((kws for f, kws in _KIND_FAMILY_RULES if f == family), ())
    cand = []
    for w in kws:
        cnt = sum(1 for m in members if w in m)
        if cnt:
            cand.append((cnt, len(w), w))
    return max(cand)[2] if cand else members[0]


def _consolidate_ai_once(cfg, names, desc, meta):
    """调一次大模型归并；返回 (out_names, out_desc, out_meta, alias_of) 或 None（失败）。"""
    lines = []
    for i, n in enumerate(names):
        attrs = meta.get(n) or {}
        cells = [str(attrs.get(k, "") or "") for k in ONTOLOGY_FIELDS]
        lines.append(f"{i + 1}. {n} | " + " | ".join(cells) + f" | {desc.get(n, '')}")
    cons_prompt = (cfg.get("consolidate_prompt") or "").strip() or CONSOLIDATE_PROMPT
    msgs = [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": cons_prompt + "\n" + "\n".join(lines)}]
    obj, last_err = None, None
    for attempt in range(2):
        try:
            obj = extract_json(llm_chat(cfg, msgs, timeout=120))
            last_err = None
            break
        except Exception as e:
            last_err = e
            if attempt == 0:
                time.sleep(1.0)
    if last_err is not None:
        return None, last_err
    groups = obj.get("groups", []) if isinstance(obj, dict) else (obj or [])
    alias_of, new_desc, new_meta = {}, {}, {}
    for g in groups if isinstance(groups, list) else []:
        if not isinstance(g, dict):
            continue
        can = str(g.get("canonical", "")).strip()
        if not can:
            continue
        raw = [str(a).strip() for a in (g.get("aliases", []) or [])]
        members = ([can] if can in names else []) + [a for a in raw if a in names and a != can]
        members = list(dict.fromkeys(members))
        if len(members) < 2:
            continue
        for comp in _compatible_components(members, meta):
            comp_can = can if can in comp else ""
            is_label_group = any(_is_label_like(m, (meta or {}).get(m) or {}) for m in comp)
            if is_label_group:
                if not comp_can or not _label_content_tokens(comp_can, {"structure": comp_can}):
                    comp_can = ""
            # 规范名若与组内某成员冲突、或不在组内，则改用组内最短名称，避免整组被丢弃
            if comp_can and any(_merge_conflict(comp_can, m, meta) for m in comp if m != comp_can):
                comp_can = ""
            if not comp_can:
                comp_can = sorted(comp, key=len)[0]
            others = [m for m in comp if m != comp_can]
            if not others:
                continue
            for m in others:
                alias_of[m] = comp_can
            if comp_can not in names:
                new_desc[comp_can] = next((desc.get(m, "") for m in others if desc.get(m)), "")
                attrs = {}
                for m in comp:
                    for k in ONTOLOGY_FIELDS:
                        v = str(((meta.get(m) or {}).get(k)) or "").strip()
                        if v and k not in attrs:
                            attrs[k] = v
                if attrs:
                    new_meta[comp_can] = attrs
    if not alias_of:
        return names, desc, {}, meta
    out_names, out_desc, out_meta, emitted = [], {}, {}, set()
    for n in names:
        if n in alias_of:
            can = alias_of[n]
            if can in new_desc and can not in emitted:
                out_names.append(can)
                out_desc[can] = new_desc[can]
                if can in new_meta:
                    out_meta[can] = new_meta[can]
                emitted.add(can)
            continue
        out_names.append(n)
        out_desc[n] = desc.get(n, "")
        if n in meta:
            out_meta[n] = meta[n]
    for a, can in alias_of.items():
        if can in out_desc and not out_desc.get(can):
            out_desc[can] = desc.get(a, "")
    return out_names, out_desc, out_meta, alias_of


def _auto_merge_names(names, desc, meta, sim_thr=0.80):
    """代码侧兜底归并（不花 token）：解决模型归并不彻底导致同一物品被拆成很多类。
    1) 显示器、线缆整族合一：边框颜色/有无连线/角度/反光只是偶然，都是同一品类；
    2) 同品类族内名称高度相似（≥sim_thr，默认 0.80）且本质属性不冲突的合并为更短规范名。
    返回 (out_names, out_desc, out_meta, [step_mapping, ...])。"""
    cur_names, cur_desc, cur_meta = list(names), dict(desc), dict(meta)
    steps = []
    for fam in ("显示器", "线缆"):
        by_label = {}
        for n in cur_names:
            if _kind_family(n, cur_meta.get(n)) != fam:
                continue
            # 同品类里按标签/编号分组：无编号的整族合一，带编号的仅同编号合并
            sig = tuple(sorted(_name_label_tokens(n)))
            by_label.setdefault(sig, []).append(n)
        for sig, members in by_label.items():
            if len(members) < 2:
                continue
            if sig:
                can = sorted(members, key=len)[0]
            else:
                can = _family_canonical(fam, members)
            if can not in cur_names:
                cur_desc[can] = cur_desc.get(members[0], "")
                cur_meta[can] = cur_meta.get(members[0], {})
            mp = {m: can for m in members if m != can}
            if mp:
                steps.append(mp)
                cur_names, cur_desc, cur_meta = _apply_name_mapping(cur_names, cur_desc, cur_meta, mp)
    for _ in range(3):
        parent = {n: n for n in cur_names}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for i, a in enumerate(cur_names):
            fa = _kind_family(a, cur_meta.get(a))
            for b in cur_names[i + 1:]:
                fb = _kind_family(b, cur_meta.get(b))
                if not fa or fa != fb or fa in ("显示器", "线缆"):
                    continue
                if _is_label_like(a, cur_meta.get(a) or {}) or _is_label_like(b, cur_meta.get(b) or {}):
                    continue
                if _merge_conflict(a, b, cur_meta):
                    continue
                if difflib.SequenceMatcher(None, a, b).ratio() < sim_thr:
                    continue
                r1, r2 = find(a), find(b)
                if r1 != r2:
                    parent[r2] = r1
        comps = {}
        for n in cur_names:
            comps.setdefault(find(n), []).append(n)
        groups = [c for c in comps.values() if len(c) >= 2]
        if not groups:
            break
        mp = {}
        for comp in groups:
            can = sorted(comp, key=lambda x: (len(x), cur_names.index(x)))[0]
            for m in comp:
                if m != can:
                    mp[m] = can
        if not mp:
            break
        steps.append(mp)
        cur_names, cur_desc, cur_meta = _apply_name_mapping(cur_names, cur_desc, cur_meta, mp)
    return cur_names, cur_desc, cur_meta, steps


def consolidate_names(cfg, names, desc, meta=None, on_log=None):
    """按“目标检测类别”粒度归并同物异名：
    AI 归并最多两轮 + 代码侧兜底归并（显示器/线缆整族合一、同族高相似名称合并）。
    返回 (names, desc, aliases, meta)；aliases 为 任意原始名 → 最终规范名 的映射。"""
    meta = dict(meta or {})
    orig_names = list(names)
    if len(names) < 2:
        return names, desc, {}, meta
    cur_names, cur_desc, cur_meta = list(names), dict(desc), dict(meta)
    steps = []
    for _pass in range(2):
        res = _consolidate_ai_once(cfg, cur_names, cur_desc, cur_meta)
        out_names, out_desc, out_meta, step_alias = res if res[0] is not None else (None, None, None, None)
        if not out_names or len(out_names) >= len(cur_names):
            if res[0] is None and on_log and _pass == 0 and len(cur_names) > 2:
                on_log(f"盘点结果归并跳过（{res[1]}）：改由代码规则兜底归并")
            break
        steps.append(step_alias)
        cur_names, cur_desc, cur_meta = out_names, out_desc, out_meta
        if len(cur_names) < 2:
            break
    tt = normalize_track_cfg((cfg or {}).get("track_cfg"))
    cur_names, cur_desc, cur_meta, auto_steps = _auto_merge_names(
        cur_names, cur_desc, cur_meta, sim_thr=tt["merge_sim_thr"])
    steps.extend(auto_steps)
    final_alias = {}
    for o in orig_names:
        c = o
        for mp in steps:
            c = mp.get(c, c)
        if c != o and c in cur_names:
            final_alias[o] = c
    if on_log and len(cur_names) != len(orig_names):
        on_log(f"盘点结果归并：{len(orig_names)} 类 → {len(cur_names)} 类（合并别名 {len(final_alias)} 个）")
    return cur_names, cur_desc, final_alias, cur_meta


def _base_without_label(name):
    """去掉名称里的标签区分词（V标/叉号标等），只留下物品本身的基础名。"""
    s = re.sub(r"(?:[A-Za-z0-9]{1,4}|叉号|对勾|箭头|图案|文字|数字|条码|二维码|符号)标", "",
               str(name or ""))
    return s.strip(" -_·")


def _merge_same_frame_label_dupes(names, desc, aliases, meta_out, track_recs, tracks):
    """同一件物品被两种标签读法拆成两类时（如模糊帧把叉号读成 V）：
    特征：双方都带标签、标签不同、基础名相似、品类相同；两类从不同时出现在同一帧
    （不是并排摆放的两件实物，如 T/U 镜像件），且在不同时段里框反复落在同一个位置（同一格/同一件实物），
    并且有效轨迹票数不等。满足则票少的一类并入票多的一类。"""
    from collections import Counter
    from difflib import SequenceMatcher
    if len(names) < 2:
        return names, desc, aliases, meta_out
    votes = Counter()
    boxes = {}
    frames_of = {}
    names_set = set(names)

    def _canon(n):
        if n in names_set:
            return n
        c = aliases.get(n)
        if c in names_set:
            return c
        return normalize_name(n, names, aliases)

    for rec in track_recs:
        cn = _canon(rec.get("name"))
        if not cn or cn not in names_set:
            continue
        votes[cn] += 1
        by_fi = boxes.setdefault(cn, {})
        for fi, b in rec.get("members") or []:
            by_fi.setdefault(fi, []).append(b)
            frames_of.setdefault(cn, set()).add(fi)

    def _slot_overlap_frames(na, nb):
        """A 类框与 B 类框（不限同一帧、跨时段）落在同一位置（IoU≥0.5）涉及的帧数。"""
        ba, bb = boxes.get(na) or {}, boxes.get(nb) or {}
        all_a = [(fi, b) for fi, lst in ba.items() for b in lst]
        all_b = [(fi, b) for fi, lst in bb.items() for b in lst]
        hit_frames = set()
        for fa, a in all_a:
            aa = max(1e-9, a[2] * a[3])
            for fb, b in all_b:
                x1, y1 = max(a[0], b[0]), max(a[1], b[1])
                x2, y2 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
                if x2 <= x1 or y2 <= y1:
                    continue
                inter = (x2 - x1) * (y2 - y1)
                ab = max(1e-9, b[2] * b[3])
                iou = inter / max(1e-9, aa + ab - inter)
                if iou >= 0.5:
                    hit_frames.add(fa)
                    hit_frames.add(fb)
        return len(hit_frames)

    to_loser = {}
    cur = [n for n in names if _name_label_tokens(n)]
    for i in range(len(cur)):
        na = cur[i]
        if na in to_loser:
            continue
        la = _name_label_tokens(na)
        ba = _base_without_label(na)
        ka = _norm_attr((meta_out.get(na) or {}).get("kind"))
        for nb in cur[i + 1:]:
            if nb in to_loser:
                continue
            lb = _name_label_tokens(nb)
            if not la or not lb or la == lb:
                continue
            bb = _base_without_label(nb)
            if not ba or not bb or SequenceMatcher(None, ba, bb).ratio() < 0.8:
                continue
            kb = _norm_attr((meta_out.get(nb) or {}).get("kind"))
            if ka and kb and ka != kb:
                continue
            if votes.get(na, 0) == votes.get(nb, 0):
                continue
            fa, fb = frames_of.get(na, set()), frames_of.get(nb, set())
            if not fa or not fb:
                continue
            # 两类必须几乎从不同帧同时出现（并排的两件不同零件会长期同框，不合并）
            if len(fa & fb) > 0.1 * min(len(fa), len(fb)):
                continue
            of = _slot_overlap_frames(na, nb)
            if of < 3:
                continue
            loser, winner = (na, nb) if votes.get(na, 0) < votes.get(nb, 0) else (nb, na)
            to_loser[loser] = (winner, of)
    if not to_loser:
        return names, desc, aliases, meta_out
    for loser, (winner, of) in to_loser.items():
        aliases[loser] = winner
        for k, v in list(aliases.items()):
            if v == loser:
                aliases[k] = winner
    out_names = [n for n in names if n not in to_loser]
    out_desc = {k: v for k, v in desc.items() if k not in to_loser}
    out_meta = {k: v for k, v in meta_out.items() if k not in to_loser}
    return out_names, out_desc, aliases, out_meta


_NON_MATERIAL_NAMES = {"手", "手指", "手臂", "人体", "人", "人物", "背景", "看不清", "非物料",
                       "未知物品", "未知物体", "未知", "空背景", "无"}
_CLARITY_BAD_RE = re.compile(r"模糊|过暗|太暗|极暗|过亮|欠曝|被遮挡|遮挡|非物料|看不清|无法")


def _weak_read(res):
    """读数是否不可靠：以 AI 在精看结果里给出的 usable / clarity 为准
    （看不清、过暗、被遮挡、非独立物料等都不算有效读数），不再由程序按像素阈值或描述关键词猜测。"""
    if res.get("usable") is False:
        return True
    name = re.sub(r"\s+", "", str(res.get("name", "") or ""))
    if not name or name in _NON_MATERIAL_NAMES:
        return True
    clarity = str(res.get("clarity", "") or "")
    return bool(_CLARITY_BAD_RE.search(clarity))


def _vote_label(read_items):
    """标签内容多路投票：归一化后所有读数只认同一个标签时直接采用（哪怕只有次裁剪看到）；
    出现多个不同标签时，主裁剪读数 2 分、次裁剪 1 分，最高分需 ≥2 且严格领先第二名，
    否则视为看不清（返回空串，宁缺勿猜）。"""
    tally = {}
    for rank, res, _job in read_items:
        txt = _norm_label_text((res.get("label") or {}).get("text") or "")
        if txt:
            tally[txt] = tally.get(txt, 0) + (2 if rank == 0 else 1)
    if not tally:
        return ""
    if len(tally) == 1:
        return next(iter(tally))
    ranked = sorted(tally.items(), key=lambda kv: kv[1], reverse=True)
    best_t, best_w = ranked[0]
    second_w = ranked[1][1] if len(ranked) > 1 else 0
    return best_t if best_w >= 2 and best_w > second_w else ""


def _track_box_rel(members_a, members_b, gap=12):
    """两段轨迹在时间相近（|Δ锚点|≤gap）时的最大框重合度：
    返回 (score, iou, contain_a)；contain_a 是 A 的框被 B 覆盖的比例（A 为局部框时接近 1）。"""
    best = (0.0, 0.0, 0.0)
    for fa, ba in members_a:
        for fb, bb in members_b:
            if abs(fa - fb) > gap:
                continue
            x1, y1 = max(ba[0], bb[0]), max(ba[1], bb[1])
            x2 = min(ba[0] + ba[2], bb[0] + bb[2])
            y2 = min(ba[1] + ba[3], bb[1] + bb[3])
            if x2 <= x1 or y2 <= y1:
                continue
            inter = (x2 - x1) * (y2 - y1)
            aa = max(1e-9, ba[2] * ba[3])
            ab = max(1e-9, bb[2] * bb[3])
            if max(aa / ab, ab / aa) > 5.0:
                continue  # 大小差太多（如小框被整箱大框包住）不算同一件
            iou = inter / max(1e-9, aa + ab - inter)
            ca = inter / aa
            if ca >= 0.6 or iou >= 0.35:
                sc = max(iou, ca * 0.9)
                if sc > best[0]:
                    best = (sc, iou, ca)
    return best


def _consensus_track_names(recs):
    """同一件实物被拆成多段轨迹时，按“标签编号”统一身份：
    1) 带标签的轨迹按标签区分词（T标/U标/R标/叉号标…）归组，全组统一用票数最高的基础名+标签；
    2) 不带标签的轨迹若在相近帧里明显落在某标签组的框内（局部框常只看一角，容易读偏名字/漏标签），
       跟着该组走。
    这样同一个白色支架不会因为某几帧读到 ∩/U/图案 或只看到“挂孔/盖板/配件”就拆成多个类；
    而 T/U 等不同编号（镜像件）仍各自成组、互不合并。"""
    from collections import Counter
    groups = {}
    for r in recs:
        tok = r.get("label_tok") or ""
        if tok:
            groups.setdefault(tok, []).append(r)
    group_canon = {}
    for tok, members in groups.items():
        base_votes, label_votes = Counter(), Counter()
        for r in members:
            for g in r.get("goods") or []:
                nm = re.sub(r"\s+", "", g["name"])
                if tok in nm:
                    nm = nm.replace(tok, "")
                if not nm:
                    continue
                w = 2 if g["rank"] == 0 else 1
                base_votes[nm] += w
                if g.get("label"):
                    label_votes[g["label"]] += w
        if not base_votes:
            canon = members[0]["name"]
        else:
            best_base = base_votes.most_common(1)[0][0]
            lab_text = next((lab for lab, _w in label_votes.most_common()
                             if _label_token(lab) == tok), "") or tok.replace("标", "")
            canon = _compose_name(best_base, lab_text)
        group_canon[tok] = canon
        for r in members:
            r["name"] = canon
    # 未带标签的轨迹：挂靠到空间/时间上重合度最高的标签组
    labeled = {tok: [m for r in members for m in r["members"]]
               for tok, members in groups.items()
               if sum(len(r["members"]) for r in members) >= 3}
    for r in recs:
        if r.get("label_tok") or not labeled:
            continue
        scored = []
        for tok, boxes in labeled.items():
            sc, _iou, _ca = _track_box_rel(r["members"], boxes)
            if sc > 0:
                scored.append((sc, tok))
        if scored:
            scored.sort(key=lambda x: x[0], reverse=True)
            r["name"] = group_canon[scored[0][1]]
    return recs


def build_manifest(cfg, images, project_root, thr=None, display_name=None, on_log=None,
                   keyframes=None, cache=None):
    """阶段A：多帧精读工作流（把“人眼读图”的方法固化进代码）：
    1) 逐帧定位：整帧只找候选物料框（不看细节，手/背景/箱体隔板排除）；
    2) 跨帧聚合：把同一件物品在各帧的框串成实例轨迹（外观模型算外观指纹 + 运动预测/位置重合，匈牙利全局配对）；
    3) 单物体精看（模型自主放大）：每条轨迹取最清晰 1~2 帧的裁剪图给模型看，并给它 zoom_region 工具，
       是否放大、放大哪块、放大几次由模型自己决定，看清后输出规范名/属性/标签；
    4) 实例归纳：逐轨迹多帧读数投票（标签内容平票/冲突留空），标签区分词 + 基础名拼规范名，再归并。
    keyframes 可由调用方传入导入时预选并入库的结果，避免重复读图计算。
    返回 {"names", "desc", "aliases", "meta", "keyframes"}；日志经 on_log 回调上报。"""
    display_name = display_name or (lambda p: p.name)
    keys = keyframes if keyframes is not None else select_keyframes_for_project(
        images, project_root, thr=thr)
    _, photos = split_images_by_source(images, project_root)
    n_video = len(keys) - len(photos)
    scope = "全量图片" if len(keys) == len(images) else "关键帧"
    if on_log:
        on_log(f"盘点范围（{scope}）：{len(keys)} 张"
               f"（视频帧 {n_video} 张 + 独立图片 {len(photos)} 张）")
    pid = Path(project_root).name if project_root else None
    img_root = Path(project_root) / "images" if project_root else None
    # 定位/精看/标签/归并提示词（含用户在接口设置里改过的版本）指纹并入缓存签名：
    # 提示词一改，旧缓存自动失效重盘
    prompt_tag = f"{cfg.get('model', '')}:{_prompt_fingerprint(cfg)[:8]}"
    workers = max(1, min(MAX_WORKERS, int(cfg.get("workers", DEFAULT_WORKERS) or DEFAULT_WORKERS)))

    def _cache_get(key, sig):
        if cache is None or not pid:
            return None
        try:
            return cache.inv_cache_get(pid, key, sig)
        except Exception:
            return None

    def _cache_put(key, sig, names, desc, meta):
        if cache is None or not pid:
            return
        try:
            cache.inv_cache_put(pid, key, sig, names, desc, meta)
        except Exception:
            pass

    # ---- 1) 逐帧定位 ----
    def _locate_task(k):
        rel = str(Path(k).relative_to(img_root)) if img_root else str(k)
        try:
            st = Path(k).stat()
            sig = f"locate:{st.st_size}:{st.st_mtime_ns}:{prompt_tag}"
        except OSError:
            sig = f"locate:-1:-1:{prompt_tag}"
        hit = _cache_get(rel, sig)
        if hit is not None:
            meta = hit[2] if len(hit) > 2 else {}
            boxes = meta.get("locate") if isinstance(meta, dict) else None
            if isinstance(boxes, list):
                return boxes, True
        boxes = _locate_one(cfg, k)
        try:
            # 定位跑两遍并合并：单次调用偶发漏掉深色/小件物品，两遍取并集降低漏检
            boxes = _merge_locate_boxes(boxes, _locate_one(cfg, k))
        except Exception:
            pass  # 第二遍失败不影响本帧已有候选
        _cache_put(rel, sig, [], {}, {"locate": boxes})
        return boxes, False

    locate_boxes = [[] for _ in keys]
    reused, done = 0, 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_locate_task, k): i for i, k in enumerate(keys)}
        for fut in as_completed(futs):
            i = futs[fut]
            done += 1
            try:
                boxes, was_cached = fut.result()
            except Exception as e:
                if on_log:
                    on_log(f"定位 {done}/{len(keys)} 失败（{display_name(keys[i])}）：{e}")
                continue
            locate_boxes[i] = boxes
            if was_cached:
                reused += 1
            if on_log:
                tag = "复用缓存" if was_cached else "新定位"
                on_log(f"定位 {done}/{len(keys)}：{display_name(keys[i])} "
                       f"→ {len(boxes)} 个候选（{tag}）")
    _tune0 = normalize_track_cfg(cfg.get("track_cfg"))
    max_box_area = float(_tune0["max_box_area"])
    dropped_big = 0
    for i, bl in enumerate(locate_boxes):
        kept = []
        for b in bl:
            bb = b.get("bbox") if isinstance(b, dict) else None
            if (isinstance(bb, (list, tuple)) and len(bb) == 4
                    and float(bb[2]) * float(bb[3]) > max_box_area):
                dropped_big += 1
                continue
            kept.append(b)
        locate_boxes[i] = kept
    total_boxes = sum(len(b) for b in locate_boxes)
    if on_log:
        on_log(f"定位完成：{len(keys)} 张共 {total_boxes} 个候选框（复用缓存 {reused} 张）"
               + (f"；过滤整箱/背景大框 {dropped_big} 个" if dropped_big else ""))

    # ---- 2) 跨帧聚合成实例轨迹，并为每条轨迹挑最清晰的 1~2 个裁剪 ----
    tune = normalize_track_cfg(cfg.get("track_cfg"))
    try:
        anchor_sec = max(0.05, float(cfg.get("anchor_sec", 0.25) or 0.25))
    except Exception:
        anchor_sec = 0.25
    gap_sec = float(tune["track_gap_sec"])
    if gap_sec <= 0:
        max_gap = None  # 0=不限：所有轨迹一直留在内存里，随时可被外观认回
        gap_desc = "不限（轨迹常驻内存）"
    else:
        max_gap = max(1, int(round(gap_sec / anchor_sec)))
        gap_desc = f"{gap_sec:g}s≈{max_gap} 个锚点"
    tracks = aggregate_tracks(locate_boxes, max_gap=max_gap, images=keys,
                              on_log=on_log, tuning=tune)
    if on_log:
        on_log(f"跨帧聚合：{total_boxes} 个候选框 → {len(tracks)} 个实例轨迹"
               f"（跨帧容忍 {gap_desc}，"
               f"外观权重 {tune['reid_weight']:g}，仅外观认回相似度≥{tune['reid_match_thr']:g}）")
    focus_jobs = []
    img_cache = {}
    for ti, t in enumerate(tracks):
        cands = []
        for fi, b in t["members"]:
            k = keys[fi]
            try:
                im = img_cache.get(k)
                if im is None:
                    if len(img_cache) > 16:
                        img_cache.clear()
                    im = Image.open(k).convert("RGB")
                    img_cache[k] = im
                rect = _padded_rect(b["bbox"])
                aspect = (b["bbox"][2] * im.size[0]) / max(1.0, b["bbox"][3] * im.size[1])
                native = _crop_rect(im, rect)
                # 清晰度在“短边统一到约 320px”的尺度上计算，不同大小目标的模糊判定才可比
                sc = max(1.0, 320.0 / float(max(1, min(native.size))))
                probe = native if sc == 1.0 else native.resize(
                    (max(1, int(native.width * sc)), max(1, int(native.height * sc))), Image.LANCZOS)
                sharp = _crop_sharpness(probe)
                if sharp <= 0:
                    continue
                score = sharp * (min(native.size) ** 0.5)
                cands.append((score, fi, rect, aspect, _ahash(native), sharp, native))
            except Exception:
                continue
        if not cands:
            continue
        cands.sort(key=lambda c: c[0], reverse=True)
        # 不再按程序清晰度阈值提前跳过候选：模糊/过暗/非物料统一交给 AI 在精看时判断（usable/clarity），
        # 保证换视频、换场景不用调阈值；清晰度只用于给同一实例挑最清楚的 1~2 帧来精看。
        picked = [cands[0]]
        for c in cands[1:]:
            if c[1] != picked[0][1] and _hash_dist(picked[0][4], c[4]) >= 3:
                picked.append(c)
                break
        for rank, (score, fi, rect, aspect, _h, _sh, native) in enumerate(picked):
            try:
                digest = hashlib.sha1(native.tobytes() + prompt_tag.encode()).hexdigest()[:16]
            except Exception:
                digest = f"{ti}-{fi}-{rank}"
            focus_jobs.append({"track": ti, "rank": rank, "rect": rect, "aspect": aspect,
                               "key": f"~crop/{digest}", "sig": f"focus:{prompt_tag}",
                               "frame": fi, "score": score, "path": keys[fi]})
    img_cache.clear()

    # ---- 3) 单物体精看（并发；模型自带 zoom_region 工具，是否放大由它自己决定） ----
    def _focus_task(job):
        hit = _cache_get(job["key"], job["sig"])
        if hit is not None:
            meta = hit[2] if len(hit) > 2 else {}
            res = meta.get("focus") if isinstance(meta, dict) else None
            if isinstance(res, dict) and res.get("name"):
                return res, True
        im = Image.open(job["path"]).convert("RGB")
        res = _focus_one(cfg, im, job["rect"], job["aspect"])
        _cache_put(job["key"], job["sig"], [res["name"]],
                   {res["name"]: res.get("desc", "")}, {"focus": res})
        return res, False

    focus_results = [[] for _ in tracks]
    done = 0
    if focus_jobs:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_focus_task, j): idx for idx, j in enumerate(focus_jobs)}
            for fut in as_completed(futs):
                idx = futs[fut]
                job = focus_jobs[idx]
                done += 1
                try:
                    res, was_cached = fut.result()
                except Exception as e:
                    if on_log:
                        on_log(f"精看 {done}/{len(focus_jobs)} 失败（实例 {job['track'] + 1}）：{e}")
                    continue
                focus_results[job["track"]].append((job["rank"], res, job))
                if on_log:
                    lab = (res.get("label") or {}).get("text") or ""
                    tag = f"，标签:{lab}" if lab else ""
                    if _weak_read(res):
                        why = res.get("clarity") or ("非独立物料" if res.get("usable") is False else "看不清")
                        tag += f"，AI判定不可用:{why}"
                    zm = int(res.get("zooms") or 0)
                    ztag = f"，自主放大{zm}次" if zm else "，未放大"
                    th = re.sub(r"\s+", "", str(res.get("thought") or ""))[:18]
                    ttag = f"，想法:{th}" if th else ""
                    on_log(f"精看 {done}/{len(focus_jobs)}：{display_name(keys[job['frame']])} "
                           f"实例{job['track'] + 1} → {res['name']}{tag}{ztag}{ttag}"
                           f"{'（复用缓存）' if was_cached else ''}")

    # ---- 4) 逐轨迹汇总结论：多路读数投票 + 标签区分词拼名 ----
    track_recs = []
    dropped_unusable = 0
    for ti, items in enumerate(focus_results):
        if not items:
            continue
        items_sorted = sorted(items, key=lambda it: it[0])
        goods = [it for it in items_sorted if not _weak_read(it[1])]
        if not goods:
            dropped_unusable += 1
            continue
        label_text = _vote_label(goods)
        primary = goods[0][1]
        if label_text:
            for _rank, res, _job in goods:
                if _norm_label_text((res.get("label") or {}).get("text") or "") == label_text:
                    primary = res
                    break
        base_name = primary["name"]
        # 标签/编号是物料身份的一部分（如镜像件 T/U、R 编号）：照旧拼进类别名，
        # 后续归并时标签不同的名称不会被合并
        final_name = _compose_name(base_name, label_text)
        attrs = dict(primary.get("meta") or {})
        if label_text:
            lab = primary.get("label") or {}
            shape = lab.get("shape") or "标签"
            fg = lab.get("fg") or ""
            note = f"贴{shape}标签，内容{label_text}" + (f"（{fg}）" if fg else "")
            old_s = str(attrs.get("structure", "") or "").strip()
            attrs["structure"] = (old_s + "；" + note if old_s else note)[:60]
        desc = primary.get("desc") or ""
        if label_text and label_text not in desc:
            desc = (desc + f"；标签：{label_text}").strip("；")
        alts = [r["name"] for _rk, r, _jb in goods
                if r.get("name") and r["name"] != base_name]
        vote_goods = [{"rank": rk, "name": r.get("name", ""),
                       "label": _norm_label_text((r.get("label") or {}).get("text") or "")}
                      for rk, r, _jb in goods]
        track_recs.append({"name": final_name, "desc": desc, "meta": attrs, "alts": alts,
                           "score": goods[0][2]["score"], "track": ti,
                           "base": base_name, "label_text": label_text,
                           "label_tok": _label_token(label_text),
                           "members": [(fi, b["bbox"]) for fi, b in tracks[ti]["members"]],
                           "goods": vote_goods})
    if on_log:
        on_log(f"实例归纳：{len(tracks)} 条轨迹 → {len(track_recs)} 条有效实例记录"
               + (f"；AI 判定看不清/非物料 {dropped_unusable} 条（未建类）" if dropped_unusable else ""))
    # 同一件实物被拆成多段轨迹时，按标签编号统一身份（同一编号合为一类，不同编号如 T/U 镜像件不合并）
    track_recs = _consensus_track_names(track_recs)
    if on_log and any(r.get("label_tok") for r in track_recs):
        uniq = len({r["name"] for r in track_recs})
        on_log(f"标签编号统一：带编号轨迹按编号归组并统一基础名（候选名 {uniq} 个）")

    names, desc, meta_in, extra_aliases = [], {}, {}, {}
    for rec in sorted(track_recs, key=lambda r: r["score"], reverse=True):
        n = rec["name"]
        if n in desc:
            m0 = meta_in.get(n) or {}
            for k, v in rec["meta"].items():
                if v and not m0.get(k):
                    m0[k] = v
            if m0:
                meta_in[n] = m0
            if rec["desc"] and not desc.get(n):
                desc[n] = rec["desc"]
            continue
        names.append(n)
        desc[n] = rec["desc"]
        if rec["meta"]:
            meta_in[n] = rec["meta"]
        for alt in rec["alts"]:
            if alt and alt != n and not _merge_conflict(alt, n, meta_in):
                extra_aliases.setdefault(alt, n)
    if not names:
        if on_log:
            on_log("未定位到任何物料：场景基准清单为空")
        return {"names": [], "desc": {}, "aliases": {}, "meta": {},
                "keyframes": [display_name(k) for k in keys], "frames": {}, "refill": []}
    if on_log:
        on_log(f"实例归纳去重：{len(track_recs)} 条实例 → {len(names)} 类候选"
               f"（{'、'.join(names)}）")
    names, desc, aliases, meta_out = consolidate_names(cfg, names, desc, meta=meta_in,
                                                       on_log=on_log)
    for alt, can in extra_aliases.items():
        if can in names and alt not in names and alt != can:
            aliases.setdefault(alt, can)
    n_before = len(names)
    names, desc, aliases, meta_out = _merge_same_frame_label_dupes(
        names, desc, aliases, meta_out, track_recs, tracks)
    if on_log and len(names) != n_before:
        merged = [f"{k}→{v}" for k, v in aliases.items()
                  if k not in names and k in desc]
        on_log(f"同物重读归并：{n_before} 类 → {len(names)} 类（同帧同位置重叠，判定是同一件物品被读成不同标签）")
    # 边认边标：每条轨迹的规范名直接写成逐帧标注框（定位框 + 识别结果合并），
    # 标注阶段可直接落盘；定位漏掉的帧（空列表或不在表里）再由闭集检测补标。
    frames = {display_name(k): [] for k in keys}
    covered = [[] for _ in keys]
    for rec in track_recs:
        canon = rec["name"]
        if canon not in names:
            canon = aliases.get(canon) or normalize_name(canon, names, aliases)
        if not canon or canon not in names:
            continue
        for fi, b in tracks[rec["track"]]["members"]:
            if 0 <= fi < len(keys):
                bx, by, bw, bh = b["bbox"]
                covered[fi].append(b["bbox"])
                frames.setdefault(display_name(keys[fi]), []).append(
                    (canon, bx, by, bw, bh))
    for nm, boxes in list(frames.items()):
        frames[nm] = [[n, x, y, w, h] for n, x, y, w, h in dedupe_boxes(boxes)]
    # 方法2：AI 只看锚点帧，锚点之间的帧用本地光流跟踪把框补上（零 token），
    # 这样导入全帧（上千帧）时 token 只按锚点数花，标注仍覆盖每一帧。
    if len(images) > len(keys):
        frames, local_ok, local_empty = propagate_local_boxes(
            keys, frames, images, display_name, on_log=on_log,
            score_thr=tune["tracker_score_thr"])
        if on_log:
            on_log(f"本地跟踪补全帧：AI 只看 {len(keys)} 个锚点帧，其余 {len(images) - len(keys)} 帧本地跟踪"
                   f"（跟出框 {local_ok} 帧，跟丢/空 {local_empty} 帧；空的标注时补标）")
    # 可疑遗漏帧：定位阶段在这帧找到过框，但有些框没归入任何物料（单帧模糊被跳过、精看失败、
    # 读数太弱被丢弃）——标注阶段对这些帧整帧用清单补标一次，避免漏标（如最后一帧的深色长条）。
    refill = []
    for fi in range(len(keys)):
        for lb in locate_boxes[fi]:
            if any(_iou(lb["bbox"], cb) >= 0.35 for cb in covered[fi]):
                continue
            refill.append(display_name(keys[fi]))
            break
    manifest = {"names": names, "desc": desc, "aliases": aliases, "meta": meta_out,
                "keyframes": [display_name(k) for k in keys], "frames": frames,
                "refill": refill}
    if on_log:
        n_ok = sum(1 for b in frames.values() if b)
        tail = f"；{len(refill)} 帧有未归类对象，标注时整帧补标" if refill else ""
        on_log(f"场景基准清单建立：{len(names)} 类物料（{'、'.join(names)}）；"
               f"边认边标已生成 {n_ok}/{len(frames)} 帧标注框{tail}")
    return manifest


def manifest_frame_boxes(manifest, frame_name):
    """取盘点阶段为某帧直接生成的标注框 [(规范名,x,y,w,h)]；
    返回 None 表示该帧没有可直接用的结果（空帧、可疑遗漏帧，或清单里找不到该名称），
    需要走闭集检测补标。"""
    if not manifest or not isinstance(manifest.get("frames"), dict):
        return None
    if frame_name in set(manifest.get("refill") or []):
        return None
    raw = manifest["frames"].get(frame_name)
    if not raw:
        return None
    names = manifest.get("names") or []
    aliases = manifest.get("aliases") or {}
    out = []
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 5:
            continue
        name = str(item[0])
        try:
            x, y, w, h = [float(v) for v in item[1:]]
        except Exception:
            continue
        if name not in names:
            name = aliases.get(name) or normalize_name(name, names, aliases)
        if name and name in names:
            out.append((name, x, y, w, h))
    return dedupe_boxes(out) if out else None


def annotate_batch(cfg, targets, classes, manifest, workers, cancel=None,
                   on_log=None, on_saved=None, on_error=None):
    """并发批量标注：按 workers 并发调用，每完成一张回调 on_saved(path, boxes, dt)。

    返回 (成功数, 总数, 是否中断, 成功耗时合计)。"""
    okc, total_time, cancelled = 0, 0.0, False
    with ThreadPoolExecutor(max_workers=max(1, min(MAX_WORKERS, workers))) as ex:
        futs = {ex.submit(detect_with_retry, cfg, p, classes, manifest): p
                for p in targets}
        for fut in as_completed(futs):
            if cancel is not None and cancel.is_set():
                cancelled = True
                ex.shutdown(wait=False, cancel_futures=True)
                break
            path = futs[fut]
            try:
                boxes, elapsed, err = fut.result()
            except Exception as e:  # pragma: no cover - 防御
                boxes, elapsed, err = None, 0.0, str(e)
            if err:
                if on_error:
                    on_error(path, err, elapsed)
            else:
                total_time += elapsed
                okc += 1
                if on_saved:
                    on_saved(path, boxes, elapsed)
    return okc, len(targets), cancelled, total_time
