"""响应解析、框去重、提示词构建与并发检测封装。"""

import difflib
import hashlib
import json
import re
import time

from PIL import Image
from ..config import CONSOLIDATE_PROMPT, DEFAULT_AI_PROMPT, INVENTORY_PROMPT, LOCATE_PROMPT, ONTOLOGY_FIELDS, OUTPUT_FORMAT_RULES, SYSTEM_PROMPT, normalize_track_cfg

from .transport import image_data_url, llm_chat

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


_LABEL_NAME_WORDS = ("叉号标", "对勾标", "箭头标", "图案标", "文字标", "数字标", "条码标",
                     "二维码标", "符号标")


def _name_label_tokens(name):
    """名称里的标签区分词（如 V标、LL标、叉号标），标签内容不同的物料不得合并。"""
    s = str(name or "")
    out = {m.group(1).upper() + "标" for m in re.finditer(r"([A-Za-z0-9]{1,4})标", s)}
    out |= {w for w in _LABEL_NAME_WORDS if w in s}
    return out
