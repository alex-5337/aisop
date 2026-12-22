"""大模型标注流程 v2（智能抽帧 + ReID 粗筛 + 大模型仲裁 方案）。

主线：全帧只读一次找框 + 本质属性初判 + 切图存档（无类别名）→ 相邻帧几何短轨 → ReID 外观指纹粗筛 + 置信度分流
（高相似自动合并 / 中相似送大模型仲裁 / 低相似保留）→ 大模型批量仲裁 → 缺口定向补查
→ 全项目词典 → 逐轨迹闭集定类 → 人工抽检（只处理冲突/低置信）→ 数据回流权重。

本模块不依赖 Tk，也不直接写数据库；由 label_trainer.py 的批量入口调用并负责落库。
"""
from __future__ import annotations

import hashlib
import math
import shutil
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from . import llm as _llm
from .config import (MAX_WORKERS, ONTOLOGY_FIELDS, ONTOLOGY_GUIDE,
                     ONTOLOGY_KIND_PRESETS, ONTOLOGY_KIND_SYNONYMS)
from .paths import safe_dir_name
from .keyframes import split_images_by_source
from .llm import (_ahash, _crop_rect, _crop_sharpness, _hash_dist, _iou,
                  _padded_rect, extract_json, image_data_url, llm_chat)

V2_SYSTEM = "你是严谨的视觉标注引擎，只输出合法 JSON，不要解释或 Markdown。"

# 相邻帧几何续接允许跨过的最大空帧数（短缺口）。更长缺口由“置信度分流 + 仲裁”处理。
GEOM_GAP_FRAMES = 2
MAX_VIEWS = 3

# ---- 置信度分流 / 仲裁参数（方案关键参数速查表） ----
HIGH_CONF = 0.85      # ReID 余弦相似度 ≥ 此值：高置信，自动合并
LOW_CONF = 0.60       # ReID 余弦相似度 < 此值：低置信，不合并（几何强相容才送人工）
VLM_CONF = 0.80       # 大模型仲裁 confidence ≥ 此值且判同一：自动通过
VLM_BATCH = 4         # 大模型每批处理的对数
VLM_TEMP = 0.1        # 仲裁低温度，保证输出稳定
MAX_ARB_PAIRS = 120   # 单序列仲裁预算上限：超出只仲裁相似度最高的这些对，其余按独立轨迹处理
ZOOM_MAX_ROUNDS = 2   # zoom 精看每视图自主放大轮数上限（仅低置信/兜底轨迹启用，控制成本）
MAX_GAP_CHECKS = 200  # 缺口补查预算上限：超出只查前这些帧，避免碎片轨迹触发大量串行补查
# 数据回流质量权重（人工最可信，大模型次之，ReID 自动量大但权重低）
FEEDBACK_WEIGHTS = {"human": 1.0, "vlm": 0.7, "auto": 0.3}

DETECT_PROMPT = (
    "你是目标检测标注员。请找出图中所有可独立计数的标注目标（物料/实体物品），"
    "输出检测框和本质属性初判，不要命名。\n"
    "什么算目标：独立存在的实体物品，例如包装物、零部件、工具、电子设备、线缆、日用品等。\n"
    "什么不算：人体和身体部位、衣物鞋帽等穿戴物、桌面/地面/墙面/门窗等固定结构、家具和场景设施、灯光、阴影、反光、残影。\n"
    "要求：\n"
    "1. 每个独立目标单独一个框，框紧贴其可见轮廓（可见部分的最小外接矩形）。"
    "并排、紧挨、堆叠或部分遮挡的多个目标要分别成框，严禁合并成一个大框。\n"
    "2. 不要框大片背景、非目标的固定结构表面、设备光源、阴影、反光或残影。\n"
    "3. 部分可见的物体也按可见部分框出；不要因为颜色深、尺寸小或被遮挡就忽略。\n"
    "4. 同一个物体不要重复输出多个框。\n"
    "5. 可独立取出的衬垫/护角（泡沫、珍珠棉、纸垫等）是独立目标，单独成框；"
    "即使颜色与背景相近、被产品部分压住，也要框出可见部分。"
    "与箱体一体成型的隔板/隔层/内衬属于箱体结构，不单独成框。\n"
    "6. box 用 0~1000 的归一化整数坐标 [x1,y1,x2,y2]（左上到右下）。\n"
    "7. 每个目标同时初判本体本质属性 meta（跨照片稳定的固有属性，各≤20字，看不清留空不猜）：\n"
    "   kind 品类（上位品类词）、material 材质（种类+质感）、form 形态（几何+比例+厚薄+轮廓）、"
    "structure 结构（部件/开合/连接/封装；标签类写承载内容）、function 用途（作用+对象）。\n"
    "   颜色/绝对大小/方位/姿态/数量/遮挡/光照等偶然属性不得写入 meta。\n"
    "只输出 JSON：{\"objects\":[{\"box\":[x1,y1,x2,y2],\"confidence\":\"high|low\","
    "\"meta\":{\"kind\":\"\",\"material\":\"\",\"form\":\"\",\"structure\":\"\",\"function\":\"\"}}]}；"
    "没有目标输出 {\"objects\":[]}。confidence 只表示你对“这是一个独立物体”的把握。"
)


def build_detect_prompt(existing_classes=None, auto_add=True, existing_desc=None, kinds=None):
    """在通用找框提示词后附上已有类别范围提示（只用于圈定目标，不要求本步输出类名）
    与本项目品类词表（供 meta.kind 初判选词）。"""
    base = DETECT_PROMPT
    if kinds:
        base += "\nmeta.kind 品类词优先从本项目词表选：" + "、".join(kinds) + "。"
    names = [str(x).strip() for x in (existing_classes or []) if str(x).strip()]
    if not names:
        return base
    desc = existing_desc or {}
    lines = []
    for n in names:
        d = str(desc.get(n, "") or "").strip().replace("\n", " ")[:160]
        lines.append("- " + n + ("：" + d if d else ""))
    listing = "\n".join(lines)
    if auto_add:
        return (base
                + "\n补充：本项目已有标注类别及其定义如下（只用于帮助判断目标范围，本步不要输出类别名）：\n"
                + listing
                + "\n画面中若存在清单之外、但确属独立实体物料的物体，也照常框出。")
    return (base
            + "\n补充：本项目要标注的目标类别只有以下类别及其定义（仅用于判断目标范围，"
              "本步不要输出类别名）：\n" + listing
            + "\n只框属于以上类别的独立物体；不属于以上类别的（人员衣物、家具、场景设施等）不要框。")


DETECT_MISS_PROMPT = (
    "图中红框是已标注的目标。请检查还有哪些独立存在的实体物品没有被框到。\n"
    "范围：零部件、工具、电子设备、线缆、日用品，以及包装辅材（纸包包裹、纸板、折叠纸板、泡沫、珍珠棉、"
    "衬垫、气泡膜、塑料袋、护角、纸袋等）；纸箱里的包装辅材与隔间底部的衬垫也算目标。\n"
    "不算：人体/衣物、家具、桌面/地面/墙面等固定结构、灯光/阴影/反光、与箱体一体成型的隔板/隔层。\n"
    "只输出漏掉的目标，每个独立目标一个框，框紧贴可见轮廓；并排/堆叠的多个物体分别成框；已框过的不要重复输出。\n"
    "box 用 0~1000 归一化整数坐标 [x1,y1,x2,y2]（相对原图）。\n"
    "每个目标同时初判本质属性 meta（kind/material/form/structure/function，各≤20字，看不清留空，"
    "不写颜色/大小/方位等偶然属性），不要命名。\n"
    "只输出 JSON：{\"objects\":[{\"box\":[x1,y1,x2,y2],\"confidence\":\"high|low\","
    "\"meta\":{\"kind\":\"\",\"material\":\"\",\"form\":\"\",\"structure\":\"\",\"function\":\"\"}}]}；"
    "没有遗漏输出 {\"objects\":[]}。"
)

DESCRIBE_PROMPT = (
    "下面是一个目标物体同一实例在若干帧的裁剪图。请为它确定一个候选类别名，并描述它的本质属性。\n"
    "先判断裁剪主体是不是标注目标：独立存在的实体物料，包括产品/零部件/工具/电子设备/线缆/日用品，"
    "以及包装辅材（纸包包裹、纸板/折叠纸板、泡沫/珍珠棉/衬垫、护角、塑料袋、纸袋等）。"
    "包装辅材是标注目标，usable 填 true 正常命名，不得当作背景或场景结构。\n"
    "只有主体是人体/身体部位、衣物鞋帽等穿戴物、门窗/桌面/墙面等固定结构、家具设施、灯光/阴影/反光、"
    "与箱体一体成型的隔板/隔层（属箱体结构），"
    "或严重模糊、遮挡看不清时，才 usable 填 false，name 留空，直接输出 JSON，不要命名。"
    "可独立取出的衬垫/护角是标注目标，不得判为非目标。\n"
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
# 本体论规范全文接入：本质/偶然属性细则与本体关系（标签按内容命名、整体与部分分开等）
DESCRIBE_PROMPT = DESCRIBE_PROMPT + "\n本体论规范：\n" + ONTOLOGY_GUIDE
LEXICON_PROMPT = LEXICON_PROMPT + "\n本体论规范：\n" + ONTOLOGY_GUIDE

CLASSIFY_PROMPT = (
    "下面是本项目的规范类别词典，每行是 类别名：本质定义。\n"
    "再下面给你同一个目标物体在 1~3 个帧的裁剪图。请从词典中选出最匹配的唯一类别。\n"
    "要求：必须且只能从词典中选一个 name，逐字原样输出；按本质属性匹配，"
    "不能因为颜色、大小、位置、姿态、数量等偶然差异选错；如果确实都不属于，class 留空并在 reason 说明。\n"
    "包装辅材（纸包包裹、纸板、泡沫/珍珠棉/衬垫、护角、塑料袋等）属于目标，按词典中最匹配的类选择，"
    "不得因是包装而留空。\n"
    "如果裁剪主体是人体部位、衣物鞋帽、门窗/桌面/墙面等固定结构、家具或背景，或者看不清，class 留空并在 reason 说明。\n"
    "只输出 JSON：{\"class\":\"词典中的规范名或空字符串\",\"confidence\":\"high|low\",\"reason\":\"...\"}"
)

# 视觉复核：低置信/兜底/单视图采纳的定类，用该类参考图做同类确认（图像证据，不靠描述猜）
CLASS_CONFIRM_PROMPT = (
    "第 1 张图是待定类轨迹的裁剪，第 2 张是词典中物料类「{name}」的参考图。"
    "请判断是否同一种物料：按本质属性（品类/材质/形态/结构/用途）匹配，"
    "允许颜色/大小/姿态/遮挡等个体差异；本质属性明确不同则不同类。\n"
    "只输出 JSON：{\"same_kind\":true|false,\"reason\":\"...\"}"
)

# 大模型仲裁（模块4）：单对，结构化属性 + 是否同一 + 数值置信度
ARBITRATE_PROMPT = (
    "你是物料重识别专家。第 1 张图是轨迹 A 的最佳裁剪，第 2 张图是轨迹 B 的裁剪，来自同一序列。"
    "请判断这两组是否同一件物理物体。\n"
    "只依据个体身份的稳定特征（部件、结构、标签/文字、纹路、磨损、封装方式）；"
    "同一种类或外形相似不等于同一件物体。无法确认时 is_same 填 false 并给低 confidence。\n"
    "只输出 JSON：{\"is_same\":true|false,\"confidence\":0.0~1.0,\"reason\":\"判断理由\"}"
)

# 大模型仲裁批量（每批 VLM_BATCH 对，每对 2 张：第 1 张 A、第 2 张 B）
ARBITRATE_BATCH_PROMPT = (
    "你是物料重识别专家。下面按顺序给出 {n} 对物料裁剪图（每对 2 张：第 1 张是轨迹 A，第 2 张是轨迹 B），"
    "均来自同一序列。请逐对判断是否同一件物理物体。\n"
    "只依据个体身份的稳定特征（部件、结构、标签/文字、纹路、磨损、封装方式）；"
    "同一种类或外形相似不等于同一件物体。无法确认时 is_same 填 false 并给低 confidence。\n"
    "只输出 JSON：{{\"results\":[{{\"pair\":1,\"is_same\":true|false,\"confidence\":0.0~1.0,"
    "\"reason\":\"判断理由\"}}]}}，results 长度必须等于 {n}，pair 从 1 开始按输入顺序。"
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


def _ask_json(cfg, prompt, images, timeout=120, temperature=None):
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
            text = llm_chat(cfg, msgs, timeout=timeout, temperature=temperature)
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
    for b in dets:
        x, y, w, h = b["box"]
        d.rectangle([x * W, y * H, (x + w) * W, (y + h) * H], outline=(255, 0, 0), width=3)
    return im


def _detect_frame_once(cfg, path, prompt=None):
    with Image.open(path) as src:
        im = src.convert("RGB")
    obj = _ask_json(cfg, prompt or DETECT_PROMPT, [im])
    dets = _parse_detections(obj, im.width, im.height)
    # 二次补漏：画上一遍的框问遗漏，交叉去重后合并；补漏失败保留一遍结果。
    try:
        obj2 = _ask_json(cfg, DETECT_MISS_PROMPT, [_draw_detect_boxes(im.copy(), dets)])
        for d in _parse_detections(obj2, im.width, im.height):
            if not any(_iou(d["box"], k["box"]) >= 0.85 for k in dets):
                dets.append(d)
    except Exception:
        pass
    return dets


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
    匹配不看类名。几何歧义（最佳与次佳接近）不做匹配，留给后面的置信度分流/仲裁。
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
        # 几何歧义：该轨迹有另一个分数接近的候选框 → 此次不配，交给分流/仲裁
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


# ---------- 图像缓存（避免同一帧反复开图裁剪） ----------

_IMG_CACHE_CAP = 64


def _open_image(path, cache=None):
    """开图并转 RGB；带一个有界缓存（cache 为 dict 时复用，超过上限清最旧）。"""
    key = str(path)
    if cache is not None and key in cache:
        return cache[key]
    try:
        # with 上下文确保读完即关文件句柄（缓存只持有像素数据，不占文件，避免 Windows 删图被锁）
        with Image.open(path) as src:
            im = src.convert("RGB")
    except Exception:
        return None
    if cache is not None:
        if len(cache) >= _IMG_CACHE_CAP:
            cache.clear()
        cache[key] = im
    return im


def _member_crop(frames, m, img_cache=None, crop_root=None):
    """取成员框裁剪：优先复用框框环节存档的裁剪图（crop_root 下 m["crop"]），
    存档缺失时回退整帧现裁。返回 PIL 图或 None。"""
    cp = m.get("crop")
    if cp and crop_root is not None:
        try:
            fp = Path(crop_root) / cp
            if fp.exists():
                with Image.open(fp) as im:
                    return im.convert("RGB")
        except Exception:
            pass
    im = _open_image(frames[m["fi"]], img_cache)
    if im is None:
        return None
    return _crop_rect(im, _padded_rect(m["box"], 0.05))


def select_views(frames, tr, max_views=MAX_VIEWS, img_cache=None, crop_root=None):
    """挑 1~3 张最佳视角（清晰度 × 尺度；去近似重复）。返回 [{fi,box,crop}]。"""
    cands = []
    for m in tr["members"]:
        try:
            crop = _member_crop(frames, m, img_cache, crop_root)
            if crop is None or crop.width < 8 or crop.height < 8:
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
        picked.append({"fi": m["fi"], "box": list(m["box"]), "crop": m.get("crop")})
        picked_hash.append(h)
    return picked


def _view_images(frames, specs, img_cache=None, crop_root=None):
    out = []
    for sp in specs:
        try:
            crop = _member_crop(frames, sp, img_cache, crop_root)
            if crop is None:
                continue
            crop = crop.copy()
            if min(crop.size) < 320:
                s = min(4.0, 320.0 / max(1, min(crop.size)))
                crop = crop.resize((max(1, int(round(crop.width * s))),
                                    max(1, int(round(crop.height * s)))), Image.LANCZOS)
            out.append(crop)
        except Exception:
            continue
    return out


# ---------- 模块2：ReID 外观指纹 ----------

def _compute_track_embeddings(frames, tracks, img_cache=None, on_log=None):
    """给每条短轨算外观指纹（成员框 YouTu ReID 768 维向量的均值，单位化）。

    模型不可用返回 False（调用方退回几何/仲裁路径）；可用则把向量挂到 tr["emb"]。
    按帧分组开图，每帧只开一次。
    """
    sess = _llm._reid_session()
    if sess is None:
        if on_log:
            on_log("ReID 外观模型不可用，置信度分流退回几何 + 大模型仲裁路径")
        return False
    if on_log:
        on_log("ReID 外观指纹：计算 %d 个框、%d 条轨迹…" % (
            sum(len(tr["members"]) for tr in tracks), len(tracks)))
    by_frame = defaultdict(list)
    for tr in tracks:
        for m in tr["members"]:
            by_frame[m["fi"]].append((tr, m))
    vecs = {tr["track_id"]: [] for tr in tracks}
    t0 = time.time()
    n = 0
    for fi, items in by_frame.items():
        im = _open_image(frames[fi], img_cache)
        if im is None:
            continue
        for tr, m in items:
            try:
                v = _llm._reid_embed(im, m["box"], sess)
                vecs[tr["track_id"]].append(v)
                n += 1
            except Exception:
                continue
    for tr in tracks:
        vs = vecs.get(tr["track_id"]) or []
        if vs:
            e = np.mean(vs, axis=0)
            tr["emb"] = e / (float(np.linalg.norm(e)) + 1e-9)
    if on_log:
        on_log("ReID 外观指纹：%d 个框，%d 条轨迹，用时 %.1fs（%s）"
               % (n, len(tracks), time.time() - t0, _llm._REID_BACKEND))
    return True


def _cosine(a, b):
    return float(np.dot(a, b))


def has_reid_any(tracks):
    return any("emb" in tr for tr in tracks)


# ---------- 模块3：置信度分流 + 模块4：大模型仲裁 ----------

def _parse_arbitrate(r):
    """规整仲裁结果为 {is_same, confidence(0~1), reason}。"""
    if not isinstance(r, dict):
        return {"is_same": False, "confidence": 0.0, "reason": ""}
    same = bool(r.get("is_same"))
    c = r.get("confidence")
    if isinstance(c, str):
        c = {"high": 0.9, "medium": 0.6, "mid": 0.6, "normal": 0.6,
             "low": 0.3, "uncertain": 0.2}.get(c.strip().lower(), 0.0)
    try:
        c = float(c)
    except Exception:
        c = 0.0
    c = max(0.0, min(1.0, c))
    return {"is_same": same, "confidence": c, "reason": str(r.get("reason") or "")[:200]}


def _arb_view_sig(frames, va, vb):
    """仲裁缓存键：参考视图的文件特征 + 框 + 提示词指纹。"""
    h = hashlib.sha1()
    h.update(ARBITRATE_PROMPT.encode("utf-8"))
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


def _vlm_arbitrate_one(cfg, va, vb, frames, img_cache=None, crop_root=None):
    """单对仲裁：A/B 各 1 张最佳裁剪 → 结构化是否同一 + 置信度。"""
    ims = (_view_images(frames, va, img_cache, crop_root)
           + _view_images(frames, vb, img_cache, crop_root))
    if len(ims) < 2:
        return {"is_same": False, "confidence": 0.0, "reason": "没有可用视图"}
    obj = _ask_json(cfg, ARBITRATE_PROMPT, ims, temperature=VLM_TEMP)
    return _parse_arbitrate(obj)


def _vlm_arbitrate_batch(cfg, batch, frames, img_cache=None, crop_root=None):
    """一批（≤VLM_BATCH 对）仲裁：每对 2 张图打包一次请求。结果数不符则抛错退回逐对。"""
    imgs = []
    for _i, _p, va, vb, _sig in batch:
        ia = _view_images(frames, va, img_cache, crop_root)
        ib = _view_images(frames, vb, img_cache, crop_root)
        if not ia or not ib:
            raise ValueError("仲裁批量存在无视图候选")
        imgs += ia[:1] + ib[:1]
    prompt = ARBITRATE_BATCH_PROMPT.format(n=len(batch))
    obj = _ask_json(cfg, prompt, imgs, temperature=VLM_TEMP)
    results = obj.get("results") if isinstance(obj, dict) else None
    if not isinstance(results, list) or len(results) != len(batch):
        raise ValueError("仲裁批量结果数量不符（期望 %d）" % len(batch))
    return [_parse_arbitrate(r) for r in results]


def _vlm_arbitrate_pairs(cfg, pairs, by_id, frames, img_cache=None, on_log=None,
                         cancel=None, cache=None, pid=None, progress=None,
                         crop_root=None):
    """对中置信度候选对做批量仲裁；缓存复用、失败隔离、连续 3 次失败熔断。

    pairs: [{a,b,sim,...}]（a/b 为 track_id）。返回与 pairs 等长的结果列表。
    """
    results = [None] * len(pairs)
    views_cache = {}

    def views_of(tid):
        if tid not in views_cache:
            views_cache[tid] = select_views(frames, by_id[tid], max_views=1,
                                            img_cache=img_cache, crop_root=crop_root)
        return views_cache[tid]

    pending = []
    for i, p in enumerate(pairs):
        if cancel is not None and cancel.is_set():
            raise _Cancelled()
        va, vb = views_of(p["a"]), views_of(p["b"])
        if not va or not vb:
            results[i] = {"is_same": False, "confidence": 0.0, "reason": "没有可用视图"}
            continue
        sig = _arb_view_sig(frames, va, vb)
        hit = None
        if cache is not None and pid and sig:
            try:
                h = cache.inv_cache_get(pid, "v2arb:" + sig, "arb-v1")
                if h is not None and isinstance(h[2], dict) and isinstance(h[2].get("result"), dict):
                    hit = h[2]["result"]
            except Exception:
                hit = None
        if hit is not None:
            results[i] = _parse_arbitrate(hit)
        else:
            pending.append((i, p, va, vb, sig))

    def _store(i, sig, r):
        results[i] = r
        if cache is not None and pid and sig and "error" not in r:
            try:
                cache.inv_cache_put(pid, "v2arb:" + sig, "arb-v1", [], {}, {"result": r})
            except Exception:
                pass

    consecutive_failures = 0
    idx = 0
    resolved = len(pairs) - len(pending)
    if on_log:
        on_log("大模型仲裁：%d 对（复用缓存 %d / 待仲裁 %d，每批 %d 对）…" % (
            len(pairs), resolved, len(pending), VLM_BATCH))
    while idx < len(pending):
        if cancel is not None and cancel.is_set():
            raise _Cancelled()
        batch = pending[idx:idx + VLM_BATCH]
        idx += VLM_BATCH
        try:
            batch_res = _vlm_arbitrate_batch(cfg, batch, frames, img_cache, crop_root)
        except Exception as e:
            batch_res = None
            if on_log:
                on_log("仲裁批量请求失败，退回逐对：%s" % str(e)[:200])
        if batch_res is not None:
            consecutive_failures = 0
            for (i, p, va, vb, sig), r in zip(batch, batch_res):
                _store(i, sig, r)
                resolved += 1
        else:
            for i, p, va, vb, sig in batch:
                if cancel is not None and cancel.is_set():
                    raise _Cancelled()
                try:
                    r = _vlm_arbitrate_one(cfg, va, vb, frames, img_cache, crop_root)
                    consecutive_failures = 0
                except Exception as e:
                    r = {"is_same": False, "confidence": 0.0,
                         "reason": "仲裁请求失败", "error": str(e)[:160]}
                    consecutive_failures += 1
                    if on_log:
                        on_log("仲裁失败，跳过该候选：%s" % str(e)[:200])
                    if consecutive_failures >= 3:
                        raise RuntimeError(
                            "连续 3 次轨迹仲裁失败，已停止本轮（进度已保存，可再次点击批量标注继续）："
                            + str(e)[:200]) from e
                _store(i, sig, r)
                resolved += 1
        if progress is not None:
            progress["done"] = resolved
            progress["detail"] = "仲裁已决 %d/%d 对" % (resolved, len(pairs))
        if on_log:
            on_log("仲裁进度：%d/%d 对已决（每批 %d 对）" % (resolved, len(pairs), VLM_BATCH))
    return results


def _pair_candidates(tracks, has_reid=False):
    """每条轨迹只取最相似的一个相容匹配（文档模块3：max_sim_idx），避免全对组合爆炸。

    相容 = 时间不重叠 + 面积相近。返回去重后的最佳匹配对 [{a,b,area,gap,nd,sim}]。
    全对相似度仍 O(N²) 计算（点积很便宜），但每条轨迹只保留一个最佳匹配，候选数 ≤ 轨迹数。
    """
    areas = {t["track_id"]: _median_area(t) for t in tracks}
    pair_info = {}
    for i, a in enumerate(tracks):
        aid = a["track_id"]; aa = areas[aid]
        for b in tracks[i + 1:]:
            bid = b["track_id"]; bb = areas[bid]
            if not (b["start"] > a["end"] or a["start"] > b["end"]):
                continue
            area = min(aa, bb) / max(aa, bb)
            if area < 0.2:
                continue
            x, y = (a, b) if a["start"] <= b["start"] else (b, a)
            sim = None
            if has_reid and "emb" in x and "emb" in y:
                sim = _cosine(x["emb"], y["emb"])
            gap = y["start"] - x["end"]
            xc = _bbox_center(x["members"][-1]["box"])
            yc = _bbox_center(y["members"][0]["box"])
            nd = math.hypot(xc[0] - yc[0], xc[1] - yc[1]) / max(math.sqrt(max(aa, bb)), 1e-6)
            pair_info[(x["track_id"], y["track_id"])] = {
                "a": x["track_id"], "b": y["track_id"], "area": area,
                "gap": gap, "nd": nd, "sim": sim}
    # 每条轨迹保留得分最高的一个匹配（ReID 相似度优先；无 ReID 用几何相容度排序）
    best_score, chosen = {}, {}
    for key, p in pair_info.items():
        score = p["sim"] if p["sim"] is not None else (p["area"] * 0.5 + max(0.0, 1.0 - p["nd"]) * 0.5)
        for tid in key:
            if tid not in best_score or score > best_score[tid]:
                best_score[tid] = score; chosen[tid] = key
    seen, out = set(), []
    for tid, key in chosen.items():
        if key in seen:
            continue
        seen.add(key); out.append(pair_info[key])
    return out


def route_and_merge_tracks(cfg, frames, tracks, on_log=None, cancel=None,
                           cache=None, pid=None, progress=None, img_cache=None,
                           crop_root=None):
    """模块3+4：ReID 粗筛分流 → 高相似自动合并 / 中相似批量仲裁 / 低相似保留。

    返回 (合并后轨迹列表, 自动合并次数, 分流日志, 仲裁日志, 待人工复核的对列表)。
    用 union-find 一次性处理候选对（按相似度优先），避免每合并一次全量重扫。
    """
    tracks = list(tracks)
    if len(tracks) < 2:
        return tracks, 0, [], [], []
    by_id = {tr["track_id"]: tr for tr in tracks}
    has_reid = _compute_track_embeddings(frames, tracks, img_cache, on_log)

    cands = _pair_candidates(tracks, has_reid)
    pairs = []
    for c in cands:
        sim = c.get("sim")
        if sim is None:
            c["route"] = "vlm"          # 无 ReID：几何相容候选直接送仲裁（精度优先）
        elif sim >= HIGH_CONF:
            c["route"] = "auto"
        elif sim > LOW_CONF:
            c["route"] = "vlm"
        else:
            # 低相似：外观明显不同。仅当几何强相容（外观与位置矛盾）才值得人工看一眼
            c["route"] = "human" if (c["area"] >= 0.5 and c["nd"] <= 0.6) else "separate"
        pairs.append(c)

    # 仲裁预算上限：候选过多时只仲裁相似度最高的 MAX_ARB_PAIRS 对，其余按独立轨迹处理，
    # 避免碎片化短轨触发成百上千次大模型调用把任务拖死。
    vlm_pairs_all = [p for p in pairs if p["route"] == "vlm"]
    if len(vlm_pairs_all) > MAX_ARB_PAIRS:
        keep = set(id(p) for p in sorted(
            vlm_pairs_all, key=lambda x: -(x["sim"] if x["sim"] is not None else 0.0))[:MAX_ARB_PAIRS])
        for p in vlm_pairs_all:
            if id(p) not in keep:
                p["route"] = "separate"
        if on_log:
            on_log("仲裁候选 %d 对超预算，仅仲裁相似度最高的 %d 对，其余按独立轨迹处理"
                   % (len(vlm_pairs_all), MAX_ARB_PAIRS))
    if on_log:
        on_log("置信度分流：候选 %d 对（自动 %d / 仲裁 %d / 人工 %d / 保留 %d）" % (
            len(pairs),
            sum(1 for p in pairs if p["route"] == "auto"),
            sum(1 for p in pairs if p["route"] == "vlm"),
            sum(1 for p in pairs if p["route"] == "human"),
            sum(1 for p in pairs if p["route"] == "separate")))

    if progress is not None:
        progress.update({"total": max(1, len(pairs)), "done": 0,
                         "detail": "候选 %d 对（自动 %d / 仲裁 %d / 人工 %d）" % (
                             len(pairs),
                             sum(1 for p in pairs if p["route"] == "auto"),
                             sum(1 for p in pairs if p["route"] == "vlm"),
                             sum(1 for p in pairs if p["route"] == "human"))})

    parent = {tid: tid for tid in by_id}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def spans_overlap(t1, t2):
        return not (t2["start"] > t1["end"] or t1["start"] > t2["end"])

    def do_merge(a_id, b_id, evidence, route):
        ra, rb = find(a_id), find(b_id)
        if ra == rb:
            return False
        ta, tb = by_id[ra], by_id[rb]
        if spans_overlap(ta, tb):
            return False
        gap = tb["start"] - ta["end"]
        # 把 rb 并入 ra（保持 ra 的 track_id）
        ta["members"] = sorted(ta["members"] + tb["members"], key=lambda m: m["fi"])
        ta["start"] = ta["members"][0]["fi"]
        ta["end"] = ta["members"][-1]["fi"]
        ta["last_t"] = ta["members"][-1]["fi"]
        ta["last_box"] = list(ta["members"][-1]["box"])
        if len(ta["members"]) >= 2:
            m1, m2 = ta["members"][-2], ta["members"][-1]
            ddt = m2["fi"] - m1["fi"]
            if ddt > 0:
                c1, c2 = _bbox_center(m1["box"]), _bbox_center(m2["box"])
                ta["vel"] = ((c2[0] - c1[0]) / ddt, (c2[1] - c1[1]) / ddt)
        if "emb" in ta and "emb" in tb:
            e = ta["emb"] * 0.7 + tb["emb"] * 0.3
            ta["emb"] = e / (float(np.linalg.norm(e)) + 1e-9)
        ta.setdefault("links", []).append(
            {"to": tb["track_id"], "gap": gap, "evidence": evidence, "route": route})
        parent[rb] = ra
        return True

    routing_log = []
    arbitration_log = []
    review_pairs = []
    merges = 0
    done = 0

    def _tick():
        nonlocal done
        done += 1
        if progress is not None:
            progress["done"] = done

    # 1) 高置信自动合并（按相似度降序）
    auto_pairs = sorted([p for p in pairs if p["route"] == "auto"],
                        key=lambda x: -(x["sim"] or 0.0))
    for p in auto_pairs:
        if cancel is not None and cancel.is_set():
            raise _Cancelled()
        ok = do_merge(p["a"], p["b"], "ReID 自动合并 sim=%.3f" % (p["sim"] or 0.0), "auto")
        merges += 1 if ok else 0
        routing_log.append({"a": p["a"], "b": p["b"], "sim": p["sim"],
                            "route": "auto", "merged": ok})
        _tick()

    # 2) 中置信批量仲裁
    vlm_pairs = [p for p in pairs if p["route"] == "vlm"]
    if vlm_pairs:
        arb = _vlm_arbitrate_pairs(cfg, vlm_pairs, by_id, frames, img_cache, on_log,
                                   cancel, cache, pid, progress=None, crop_root=crop_root)
        for p, r in zip(vlm_pairs, arb):
            if cancel is not None and cancel.is_set():
                raise _Cancelled()
            sim = p["sim"]
            vlm_same = bool(r.get("is_same"))
            conf = float(r.get("confidence") or 0.0)
            # ReID  firm 倾向：sim>LOW_CONF 视为倾向同一（中置信区都属此）；
            # 与 VLM 结论相反即冲突，交人工。无 ReID（sim=None）不构成冲突。
            reid_lean_same = (sim is not None and sim > LOW_CONF)
            conflict = (sim is not None) and (reid_lean_same != vlm_same)
            merged = False
            if vlm_same and conf >= VLM_CONF and not conflict:
                merged = do_merge(p["a"], p["b"],
                                  "仲裁同一 conf=%.2f" % conf, "vlm_auto")
                merges += 1 if merged else 0
            arbitration_log.append({"a": p["a"], "b": p["b"], "sim": sim,
                                    "is_same": vlm_same, "confidence": conf,
                                    "conflict": conflict, "merged": merged,
                                    "reason": r.get("reason", "")})
            routing_log.append({"a": p["a"], "b": p["b"], "sim": sim,
                                "route": "vlm", "merged": merged})
            if not merged:
                kind = "conflict" if conflict else "low_conf"
                review_pairs.append({
                    "a": p["a"], "b": p["b"], "sim": sim, "route": "vlm",
                    "kind": kind, "vlm_is_same": vlm_same, "vlm_confidence": conf,
                    "vlm_reason": r.get("reason", ""), "conflict": conflict})
                reason = ("ReID 与大模型结论冲突" if conflict else "大模型仲裁不确定")
                for tid in (p["a"], p["b"]):
                    by_id[tid].setdefault("review", []).append(reason)
            _tick()

    # 3) 低置信 / 保留
    for p in pairs:
        if p["route"] == "human":
            review_pairs.append({"a": p["a"], "b": p["b"], "sim": p["sim"],
                                 "route": "human", "kind": "low_sim",
                                 "vlm_is_same": None, "vlm_confidence": None,
                                 "vlm_reason": "", "conflict": False})
            for tid in (p["a"], p["b"]):
                by_id[tid].setdefault("review", []).append("低相似度待人工")
            routing_log.append({"a": p["a"], "b": p["b"], "sim": p["sim"],
                                "route": "human", "merged": False})
            _tick()
        elif p["route"] == "separate":
            routing_log.append({"a": p["a"], "b": p["b"], "sim": p["sim"],
                                "route": "separate", "merged": False})
            _tick()

    out = [by_id[tid] for tid in parent if find(tid) == tid]
    out.sort(key=lambda t: (t["start"], t["end"]))
    if on_log:
        na = sum(1 for r in routing_log if r["route"] == "auto" and r["merged"])
        nv = sum(1 for r in routing_log if r["route"] == "vlm" and r["merged"])
        on_log("置信度分流：候选 %d 对 → 自动合并 %d / 仲裁通过 %d / 待人工 %d"
               % (len(pairs), na, nv, len(review_pairs)))
    return out, merges, routing_log, arbitration_log, review_pairs


# ---------- 缺口定向补查 ----------

def _gap_check(cfg, frame_path, views, im_target=None):
    """缺口帧定向补查：给参考裁剪 + 缺口原图，问该物体是否可见/框在哪。"""
    if im_target is None:
        im_target = Image.open(frame_path).convert("RGB")
    ims = list(views) + [im_target]
    obj = _ask_json(cfg, GAP_CHECK_PROMPT.replace("{nr}", str(len(views))), ims)
    if isinstance(obj, list):  # 模型偶发返回数组：取首个 dict 元素，其余视为不可见
        obj = obj[0] if obj and isinstance(obj[0], dict) else {}
    if not isinstance(obj, dict) or not obj.get("present"):
        return None
    raw = obj.get("box") or obj.get("bbox")
    box = _norm_xywh_from_xyxy(raw, im_target.width, im_target.height) if raw else None
    if not box:
        return None
    conf = str(obj.get("confidence") or "high").lower()
    if conf not in ("high", "medium", "mid", "normal"):
        return None
    return {"box": box, "confidence": "high"}


def _describe_candidate(cfg, views, prompt=None):
    obj = _ask_json(cfg, prompt or DESCRIBE_PROMPT, views)
    usable = bool(obj.get("usable", True))
    name = str(obj.get("name") or "").strip()
    if not name:
        # usable=false 或没给出名字：保留“非标注目标/不可用”判定供上层剔除并复核，不再无声跳过。
        return {"name": "", "desc": "", "meta": {}, "distinguish": "", "usable": False}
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
        if not d.get("definition"):
            d["definition"] = _definition_of(existing_desc.get(n, ""), existing_meta.get(n))
        final_defs.append(d); used.add(n)
    for nm, cl in by_name.items():
        if nm not in used:
            final_defs.append(cl); used.add(nm)
    names = [d["name"] for d in final_defs]
    name_set = set(names)
    alias_to_canon = {}
    for d in final_defs:
        alias_to_canon.setdefault(d["name"], d["name"])
        for a in d.get("aliases", []):
            if a and a not in name_set:
                alias_to_canon[a] = d["name"]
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


# 偶然属性词（本体论规范：颜色/方位/绝对尺寸不得用于命名）；程序化校验只记复核，不自动改名
ONTOLOGY_ACCIDENTAL_WORDS = ("红", "橙", "黄", "绿", "青", "蓝", "紫", "白", "黑", "灰", "棕", "褐", "粉",
                             "左", "右", "上", "下", "厘米", "毫米", "cm", "mm")
ONTOLOGY_LABEL_CONTENT_WORDS = ("叉号", "对勾", "箭头", "字母", "文字", "数字", "条码", "二维码", "图案")


def validate_ontology(names, desc, meta, baseline=(), kinds=None):
    """程序化本体校验（仅新增类；基线类为用户/历史认可，不重复挑刺）。

    检查：名称长度 2~10、名称含偶然属性词、标签载体未按承载内容命名、本质属性五元组全空。
    返回 [{"name", "issues":[…]}]，供复核队列展示，不自动改名。
    """
    base = set(baseline or ())
    out = []
    for n in names:
        if n in base:
            continue
        issues = []
        if not 2 <= len(n) <= 10:
            issues.append("名称长度不在2~10字")
        hit = [w for w in ONTOLOGY_ACCIDENTAL_WORDS if w in n]
        if hit:
            issues.append("名称含偶然属性词：" + "/".join(hit))
        mt = meta.get(n) or {}
        blob = n + str(desc.get(n, "") or "") + str(mt.get("structure", "") or "")
        if "标签" in n and any(t in blob for t in ("标签", "贴纸", "标牌")):
            if not any(t in n for t in ONTOLOGY_LABEL_CONTENT_WORDS):
                issues.append("标签类未按承载内容命名")
        if not any(str(mt.get(k, "") or "").strip() for k in ONTOLOGY_FIELDS):
            issues.append("本质属性五元组全空")
        k = str(mt.get("kind", "") or "").strip()
        if not k:
            issues.append("缺上位品类词(kind)，未入层级")
        elif k == n:
            issues.append("kind 与类名相同，未上位抽象")
        elif k not in (kinds or ONTOLOGY_KIND_PRESETS):
            issues.append("kind 不在品类词表（层级按归一值落桶）")
        if issues:
            out.append({"name": n, "issues": issues})
    return out


def normalize_kind(raw, name="", kinds=None):
    """把自由文本 kind 确定性归一到品类词表（无 LLM、无随机）。

    kinds 为本项目有效词表（默认预设闭集）。优先级：原值已在词表 → 同义词 →
    类名后缀品类词（命名规则保证 name 含品类词）→ 原值子串（多字词优先）→
    类名子串 → 「其他」。历史复合值（如"包装辅材/建材"）由此稳定落桶。
    """
    vocab = tuple(kinds) if kinds else ONTOLOGY_KIND_PRESETS
    r = str(raw or "").strip()
    if r in vocab:
        return r
    for syn, tgt in ONTOLOGY_KIND_SYNONYMS.items():
        if tgt in vocab and (name.endswith(syn) or syn in r):
            return tgt
    ordered = sorted((p for p in vocab if p != "其他"), key=len, reverse=True)
    for p in ordered:
        if name.endswith(p):
            return p
    for p in ordered:
        if p in r:
            return p
    for p in ordered:
        if p in name:
            return p
    return "其他"


def build_hierarchy(names, meta, kinds=None):
    """is-a 层级：物料 → 品类 → 类。确定性构建，零额外 LLM 成本。

    返回 {"parent": {类: 品类}, "groups": {品类: [类…]}, "ungrouped": [类…]}；
    归一后仍为「其他」（未匹配词表）的进 ungrouped；kind 缺失/越级由 validate_ontology 记复核。
    """
    parent, groups, ungrouped = {}, {}, []
    for n in names:
        raw = str((meta.get(n) or {}).get("kind", "") or "").strip()
        k = normalize_kind(raw, n, kinds)
        parent[n] = k
        if k == "其他":
            ungrouped.append(n)
            continue
        groups.setdefault(k, []).append(n)
    return {"parent": parent, "groups": groups, "ungrouped": ungrouped}


def propose_new_kinds(names, meta, kinds=None):
    """词表未覆盖时自主判定新品类词（确定性规则，无 LLM、无随机）。

    对归一后仍落「其他」的类：优先取模型原始 kind（2~4 字、无斜杠、非类名、非空词），
    否则取类名末 2 字（命名规则保证 name 以品类词结尾）。返回去重后的新词列表。
    """
    vocab = set(kinds) if kinds else set(ONTOLOGY_KIND_PRESETS)
    out = []
    for n in names:
        raw = str((meta.get(n) or {}).get("kind", "") or "").strip()
        if normalize_kind(raw, n, kinds) != "其他":
            continue
        cand = raw if (2 <= len(raw) <= 4 and "/" not in raw and "\\" not in raw
                       and raw != n and raw not in ("物料", "物体", "物品")) else n[-2:]
        if (2 <= len(cand) <= 4 and cand != "其他" and cand != n
                and cand not in vocab and cand not in out):
            out.append(cand)
    return out


def _save_frame_crops(frame_path, rel_name, dets, project_root, img_cache=None):
    """框框环节切图存档：每个检测框即裁即存 crops/d_<rel指纹>_<序>.jpg，
    相对路径写回 det["crop"]，供后续轨迹/描述/定类直接复用，避免反复开整帧重裁。
    已存在的存档跳过（缓存复用/重跑幂等）；存档失败不阻断，下游回退现裁。"""
    if not dets or project_root is None:
        return
    crop_dir = Path(project_root) / "crops"
    crop_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha1(str(rel_name).encode("utf-8")).hexdigest()[:10]
    im = None
    for i, d in enumerate(dets):
        cp = crop_dir / ("d_%s_%d.jpg" % (key, i))
        d["crop"] = "crops/" + cp.name
        if cp.exists():
            continue
        try:
            if im is None:
                im = _open_image(frame_path, img_cache)
            if im is None:
                continue
            _crop_rect(im, _padded_rect(d["box"], 0.05)).save(cp, quality=88)
        except Exception:
            continue


def archive_manual_crops(project_root, img_path, entries):
    """手工补框保存时切图存档：crops/manual_<图名>_<序号>.jpg；该类缺参考图时补 material_refs。

    entries=[(类名, [x,y,w,h])…]（归一化框）。不覆盖已有参考图（自动选图更可信）。
    返回 (切图数, 补参考图数)。
    """
    if project_root is None or not entries:
        return 0, 0
    root = Path(project_root)
    crop_dir = root / "crops"
    ref_dir = root / "material_refs"
    crop_dir.mkdir(parents=True, exist_ok=True)
    ref_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(img_path).stem
    n_crop = n_ref = 0
    with Image.open(img_path) as src:
        im = src.convert("RGB")
        for i, (name, box) in enumerate(entries):
            if not name:
                continue
            try:
                cp = crop_dir / ("manual_%s_%d.jpg" % (stem, i))
                _crop_rect(im, _padded_rect(box, 0.05)).save(cp, quality=88)
                n_crop += 1
                dst = ref_dir / (safe_dir_name(name) + ".jpg")
                if not dst.exists():
                    shutil.copyfile(cp, dst)
                    n_ref += 1
            except Exception:
                continue
    return n_crop, n_ref


def annotate_v2(cfg, images, project_root=None, display_name=None,
                existing_classes=None, existing_desc=None, existing_meta=None,
                auto_add=True, workers=None, cancel=None, on_log=None,
                cache=None, pid=None, progress=None, kinds=None):
    """执行大模型标注流程 v2，返回 manifest（含 tracks / dictionary / review / feedback）。

    对所有传入 images 做“每帧一次找框”；调用方决定最终写哪些帧。
    cache 是 ProjectStore（用 inv_cache_* 做找框/仲裁缓存），可为 None。
    kinds 为本项目品类词表（默认预设）；词表未覆盖的类自动提案新词并收录（有 cache/pid 时落库）。
    """
    kinds = list(kinds) if kinds else list(ONTOLOGY_KIND_PRESETS)
    images = [Path(p) for p in images]
    if not images:
        return {"names": list(existing_classes or []), "desc": {}, "meta": {}, "aliases": {},
                "v2": True, "frames": {}, "tracks": [], "dictionary": [], "review": [],
                "stats": {}, "feedback": {}, "keyframes": [],
                "kinds": kinds, "kinds_new": [],
                "hierarchy": build_hierarchy(existing_classes or [], existing_meta or {}, kinds)}
    if progress is not None:
        progress.clear()
        progress.update({"stage": "detect", "label": "找框", "done": 0, "total": len(images)})
    display_name = display_name or (lambda p: Path(p).name)
    w = max(1, min(MAX_WORKERS, int(workers or cfg.get("workers") or 32)))
    cancel = cancel or _NeverCancel()
    seqs = _group_sequences(images, project_root)
    rel = {p: _safe_rel(display_name, p) for p in images}
    detect_prompt = build_detect_prompt(existing_classes, auto_add, existing_desc, kinds)
    img_cache = {}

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
        def _det_job(p):
            return _detect_frame_once(cfg, p, detect_prompt)
        results = _run_pool(pend, _det_job, w, cancel, progress, on_log, 10, "找框")
        for p in pend:
            r = results.get(p)
            if isinstance(r, Exception):
                dets[p] = []
                failed.add(p)
                if on_log:
                    on_log("找框失败 %s：%s" % (rel[p], str(r)[:200]))
            elif r is not None:
                dets[p] = r
                if cache is not None and pid:
                    try:
                        sig = _v2_detect_sig(p, cfg, detect_prompt)
                        cache.inv_cache_put(pid, "v2detect:" + rel[p], sig, [], {}, {"boxes": dets[p]})
                    except Exception:
                        pass
        if cancel.is_set():
            raise _Cancelled()
    detect_calls = len(pend)

    # 切图存档前置到框框环节：检测框即裁即存，后续轨迹/描述/定类直接复用存档裁剪
    crop_frames = [p for p in images if dets[p]] if project_root is not None else []
    if crop_frames:
        if progress is not None:
            progress.update({"stage": "crop", "label": "切图存档", "done": 0,
                             "total": len(crop_frames)})
        if on_log:
            on_log("切图存档：%d 帧检测框…" % len(crop_frames))

        def _crop_job(p):
            _save_frame_crops(p, rel[p], dets[p], project_root, img_cache)
        _run_pool(crop_frames, _crop_job, w, cancel, progress, on_log, 10, "切图存档")
        if cancel.is_set():
            raise _Cancelled()

    # ---------------- 2) 几何短轨 + 全局 track_id ----------------
    if progress is not None:
        progress.update({"stage": "track", "label": "几何短轨", "done": 0,
                         "total": max(1, len(seqs))})
    all_tracks = []
    total_initial_tracklets = 0
    for si, seq in enumerate(seqs):
        fds = [dets[p] for p in seq]
        tks = build_geometry_tracklets(fds)
        total_initial_tracklets += len(tks)
        for tr in tks:
            tr["seq"] = seq
        all_tracks.extend(tks)
        if progress is not None:
            progress["done"] = si + 1
    for ti, tr in enumerate(all_tracks):
        tr["track_id"] = ti + 1
        tr["review"] = list(tr.get("review") or [])
    # 找框失败帧记入复核（不再静默丢数据）
    failed_frames = [rel[p] for p in images if p in failed]
    if on_log:
        on_log("几何短轨：%d 条（找框失败 %d 帧）" % (len(all_tracks), len(failed)))
    if cancel.is_set():
        raise _Cancelled()

    # ---------------- 3) ReID 粗筛 + 置信度分流 + 大模型仲裁 ----------------
    if progress is not None:
        progress.update({"stage": "route", "label": "置信度分流", "done": 0, "total": 1})
    total_merges = 0
    routing_log = []
    arbitration_log = []
    review_pairs = []
    seq_groups = {}
    for tr in all_tracks:
        seq_groups.setdefault(id(tr["seq"]), []).append(tr)
    merged_tracks = []
    for seq in seqs:
        grp = seq_groups.get(id(seq), [])
        if not grp:
            continue
        tks, merges, rlog, alog, rpairs = route_and_merge_tracks(
            cfg, seq, grp, on_log=on_log, cancel=cancel, cache=cache, pid=pid,
            progress=progress, img_cache=img_cache, crop_root=project_root)
        total_merges += merges
        routing_log.extend(rlog)
        arbitration_log.extend(alog)
        review_pairs.extend(rpairs)
        merged_tracks.extend(tks)
    all_tracks = merged_tracks
    # 合并后重排 track_id（保持稳定输出顺序）
    all_tracks.sort(key=lambda t: (id(t["seq"]), t["start"], t["end"]))
    for ti, tr in enumerate(all_tracks):
        tr["track_id"] = ti + 1
    if on_log:
        on_log("轨迹：短轨 %d 条 → 分流合并后 %d 条（合并 %d 次）"
               % (total_initial_tracklets, len(all_tracks), total_merges))
    if cancel.is_set():
        raise _Cancelled()

    # ---------------- 4) 缺口定向补查（并发 + 预算上限 + 进度日志） ----------------
    # 预收集所有缺口任务：轨内缺帧 + 相邻未合并短轨间缺帧（用前轨参考视图，身份已由参考确认）。
    if on_log:
        on_log("缺口定向补查：扫描轨内/轨间缺口帧…")
    gap_jobs = []  # (tr, fi, views, seq)
    for tr in all_tracks:
        seq = tr["seq"]
        seen = {m["fi"] for m in tr["members"]}
        missing = [i for i in range(tr["start"] + 1, tr["end"]) if i not in seen]
        if missing:
            views = _view_images(seq, select_views(seq, tr, img_cache=img_cache,
                                                   crop_root=project_root),
                                 img_cache, project_root)
            if views:
                for fi in missing:
                    gap_jobs.append((tr, fi, views, seq))
    for seq in seqs:
        seq_tracks = sorted([t for t in all_tracks if t["seq"] is seq],
                            key=lambda t: (t["start"], t["end"]))
        for a, b in zip(seq_tracks, seq_tracks[1:]):
            if b["start"] <= a["end"] + 1:
                continue
            if min(_median_area(a), _median_area(b)) / max(_median_area(a), _median_area(b)) < 0.2:
                continue
            seq_views = _view_images(seq, select_views(seq, a, img_cache=img_cache,
                                                       crop_root=project_root),
                                     img_cache, project_root)
            if not seq_views:
                continue
            for fi in range(a["end"] + 1, b["start"]):
                gap_jobs.append((a, fi, seq_views, seq))
    if len(gap_jobs) > MAX_GAP_CHECKS:
        if on_log:
            on_log("缺口补查 %d 帧超预算，仅查前 %d 帧" % (len(gap_jobs), MAX_GAP_CHECKS))
        gap_jobs = gap_jobs[:MAX_GAP_CHECKS]
    elif on_log:
        on_log("缺口补查：%d 帧" % len(gap_jobs))
    gap_checks = len(gap_jobs)
    if progress is not None:
        progress.update({"stage": "gap", "label": "缺口补查", "done": 0,
                         "total": max(1, gap_checks)})

    def _gap_job(j):
        tr, fi, views, seq = gap_jobs[j]
        return _gap_check(cfg, seq[fi], views)
    gap_res = _run_pool(list(range(gap_checks)), _gap_job, w, cancel,
                        progress, on_log, 10, "缺口补查")
    gap_filled = 0
    for j, r in gap_res.items():
        tr, fi, views, seq = gap_jobs[j]
        if isinstance(r, Exception):
            if on_log:
                on_log("缺口补查失败 %s：%s" % (rel[seq[fi]], str(r)[:160]))
            continue
        if r:
            tr["members"].append({"fi": fi, "box": list(r["box"]),
                                  "confidence": r.get("confidence", "high"),
                                  "gap_check": True})
            gap_filled += 1
    for tr in all_tracks:
        tr["members"].sort(key=lambda m: m["fi"])
        if tr["members"]:
            tr["end"] = tr["members"][-1]["fi"]
            tr["last_t"] = tr["members"][-1]["fi"]
            tr["last_box"] = list(tr["members"][-1]["box"])
    if on_log:
        on_log("缺口定向补查：检查 %d 帧，补回 %d 个框" % (gap_checks, gap_filled))
    if cancel.is_set():
        raise _Cancelled()

    # ---------------- 5) 最佳视角 + 候选描述 ----------------
    if progress is not None:
        progress.update({"stage": "describe", "label": "候选描述", "done": 0,
                         "total": max(1, len(all_tracks))})
    if on_log:
        on_log("候选描述：%d 条轨迹，选最佳视角并描述…" % len(all_tracks))
    view_specs = {}
    crop_dir = Path(project_root) / "crops" if project_root is not None else None
    if crop_dir is not None:
        crop_dir.mkdir(parents=True, exist_ok=True)
    for ti, tr in enumerate(all_tracks):
        vs = select_views(tr["seq"], tr, img_cache=img_cache, crop_root=project_root)
        view_specs[ti] = vs
        tr["views"] = [{"frame": rel[tr["seq"][v["fi"]]], "box": v["box"]} for v in vs]
        # 视角存档：优先引用框框环节已存的裁剪；缺口补查等无存档的框才现裁补存
        if crop_dir is not None:
            for k, v in enumerate(vs):
                src = v.get("crop")
                if src and (Path(project_root) / src).exists():
                    tr["views"][k]["crop"] = src
                    continue
                try:
                    im = _open_image(tr["seq"][v["fi"]], img_cache)
                    if im is None:
                        continue
                    cp = crop_dir / ("t%d_v%d.jpg" % (tr["track_id"], k))
                    _crop_rect(im, _padded_rect(v["box"], 0.05)).save(cp, quality=88)
                    tr["views"][k]["crop"] = str(cp.relative_to(Path(project_root)))
                except Exception:
                    continue
    candidates = []
    describes = {}
    describe_prompt = (DESCRIBE_PROMPT
                       + "\n本项目当前品类词表（kind 优先从中选，都不属于才自判 2~4 字新词）："
                       + "、".join(kinds))

    def _desc_job(i):
        tr = all_tracks[i]
        init = _track_initial_meta(tr)
        prompt = describe_prompt
        if init:
            prompt += ("\n找框阶段初判属性（仅供参考，以本次精看为准，可修正）："
                       + "；".join("%s：%s" % (k, v) for k, v in init.items()))

        def _fill(r):
            # 精看留空的属性用找框初判回填（精看优先，初判补缺）
            if init and r.get("usable", True) and r.get("name"):
                for k in ONTOLOGY_FIELDS:
                    if not r["meta"].get(k) and init.get(k):
                        r["meta"][k] = init[k]
            return r

        ims = _view_images(tr["seq"], view_specs[i], img_cache, project_root)
        r = _fill(_describe_candidate(cfg, ims, prompt))
        if r.get("usable", True) and r.get("name"):
            return r
        # 多视图合判可能被个别坏视图拖成非目标：逐视图兜底，任一视图认定即采纳。
        for im in ims:
            r1 = _describe_candidate(cfg, [im], prompt)
            if r1.get("usable", True) and r1.get("name"):
                r1["rescued"] = True
                return _fill(r1)
        return r
    desc_res = _run_pool(list(range(len(all_tracks))), _desc_job, w, cancel,
                         progress, on_log, 10, "候选描述")
    for i in range(len(all_tracks)):
        r = desc_res.get(i)
        if isinstance(r, Exception):
            if on_log:
                on_log("候选描述失败（轨迹 %d）：%s" % (i + 1, str(r)[:160]))
            all_tracks[i]["review"].append("候选描述失败")
            continue
        if r is None:
            continue
        describes[i] = r
        if not r.get("usable", True) or not r.get("name"):
            all_tracks[i]["review"].append("描述判定为非标注目标")
        else:
            if r.get("rescued"):
                all_tracks[i]["review"].append("多视图描述不一致，按单视图采纳")
            candidates.append(r)
    if cancel.is_set():
        raise _Cancelled()
    unusable = {i for i, d in describes.items() if not d.get("usable", True) or not d.get("name")}

    # ---------------- 6) 词典 ----------------
    if progress is not None:
        progress.update({"stage": "dictionary", "label": "词典", "done": 0, "total": 1})
    if on_log:
        on_log("词典整编：候选 %d 个 + 已有 %d 类，调用大模型…" % (
            len(candidates), len(existing_classes or [])))
    class_names, cdesc, cmeta, alias_map, final_defs = build_dictionary(
        cfg, candidates, existing_classes or [], existing_desc or {}, existing_meta or {},
        auto_add=auto_add, on_log=on_log)
    name_set = set(class_names)
    if on_log:
        on_log("词典：%d 类（候选 %d 个）" % (len(class_names), len(candidates)))
    # 词表未覆盖 → 自主判定新品类词并收录（确定性规则；有项目库时落库供后续复用）
    new_kinds = propose_new_kinds(class_names, cmeta, kinds)
    if new_kinds:
        if cache is not None and pid:
            for k in new_kinds:
                try:
                    cache.kind_vocab_add(pid, k)
                except Exception:
                    pass
        kinds = kinds + new_kinds
        if on_log:
            on_log("品类词表新增：%s" % "、".join(new_kinds))
    onto_issues = validate_ontology(class_names, cdesc, cmeta, existing_classes or [], kinds)
    if on_log and onto_issues:
        on_log("本体校验：%d 个新增类有问题，记复核（不自动改名）" % len(onto_issues))

    # ---------------- 7) 逐轨迹闭集定类 ----------------
    if progress is not None:
        progress.update({"stage": "classify", "label": "轨迹定类", "done": 0,
                         "total": max(1, len(all_tracks))})
    if on_log:
        on_log("轨迹定类：%d 条轨迹（闭集词典 %d 类）…" % (len(all_tracks), len(class_names)))

    def _class_job(i):
        if i in unusable:
            return {"class": "", "confidence": "low", "reason": "描述判定为非标注目标"}
        tr = all_tracks[i]
        ims = _view_images(tr["seq"], view_specs[i], img_cache, project_root)
        return _classify_track(cfg, ims, final_defs, name_set)
    cls_res = _run_pool(list(range(len(all_tracks))), _class_job, w, cancel,
                        progress, on_log, 10, "轨迹定类")
    cls_out = {}
    for i in range(len(all_tracks)):
        r = cls_res.get(i)
        if isinstance(r, Exception):
            r = {"class": "", "confidence": "low", "reason": "分类失败: " + str(r)[:120]}
        cls_out[i] = r or {}
    if cancel.is_set():
        raise _Cancelled()

    # ---------------- 7.5) 物料参考图 + 视觉复核 ----------------
    # 每类选一条最可信轨迹（高置信 > 非单视图兜底 > 有存图）的最佳视图作为参考图存入物料清单。
    refs = {}
    ref_dir = Path(project_root) / "material_refs" if project_root is not None else None
    # 有效类（与下方复核循环同逻辑：闭集命中，否则候选名别名兜底）
    eff_class, fallback = {}, set()
    for i, tr in enumerate(all_tracks):
        if i in unusable:
            continue
        cls = (cls_out.get(i) or {}).get("class") or ""
        if not cls:
            cand = describes.get(i)
            if cand:
                cls = alias_map.get(cand["name"], "") or ""
            if cls:
                fallback.add(i)
        if cls in name_set:
            eff_class[i] = cls
    if ref_dir is not None:
        ref_dir.mkdir(parents=True, exist_ok=True)
        by_class = {}
        for i, tr in enumerate(all_tracks):
            c = eff_class.get(i)
            if not c or not tr.get("views"):
                continue
            r = cls_out.get(i) or {}
            key = (str(r.get("confidence") or "").lower() == "high",
                   not (describes.get(i) or {}).get("rescued"),
                   bool(tr["views"][0].get("crop")))
            if c not in by_class or key > by_class[c][0]:
                by_class[c] = (key, i)
        for c, (_k, i) in by_class.items():
            src = all_tracks[i]["views"][0].get("crop")
            if not src:
                continue
            srcp = Path(project_root) / src
            if not srcp.exists():
                continue
            dst = ref_dir / (safe_dir_name(c) + ".jpg")
            shutil.copyfile(srcp, dst)
            refs[c] = str(dst.relative_to(Path(project_root)))
        if on_log:
            on_log("物料参考图：%d 类已存图" % len(refs))

    # 低置信/兜底/单视图采纳的定类 → 用参考图做同类视觉复核（图像证据）
    confirm_jobs = []
    if ref_dir is not None:
        for i, tr in enumerate(all_tracks):
            c = eff_class.get(i)
            if not c or c not in refs or not tr.get("views"):
                continue
            r = cls_out.get(i) or {}
            if (str(r.get("confidence") or "").lower() == "low"
                    or (describes.get(i) or {}).get("rescued")
                    or i in fallback):
                confirm_jobs.append(i)
    if confirm_jobs:
        if on_log:
            on_log("视觉复核：%d 条低置信/兜底轨迹，用物料参考图确认同类…" % len(confirm_jobs))

        def _confirm_job(i):
            tr = all_tracks[i]
            cname = eff_class[i]
            with Image.open(Path(project_root) / refs[cname]) as src:
                ref_im = src.convert("RGB")
            ims = _view_images(tr["seq"], view_specs[i], img_cache, project_root)
            if not ims:
                return {"same_kind": True, "reason": "无视图"}
            return _ask_json(cfg, CLASS_CONFIRM_PROMPT.replace("{name}", cname),
                             [ims[0], ref_im])
        conf_res = _run_pool(confirm_jobs, _confirm_job, w, cancel,
                             None, on_log, 10, "视觉复核")
        for i in confirm_jobs:
            r = conf_res.get(i)
            if isinstance(r, Exception) or not isinstance(r, dict):
                continue
            if not r.get("same_kind", True):
                all_tracks[i]["review"].append("视觉复核与参考图不符")
        if cancel.is_set():
            raise _Cancelled()

    # ---------------- 7.6) zoom 精看回接（v1 能力）：低置信/兜底轨迹自主放大读标 ----------------
    # 复用 v1 的 zoom_region ReAct：模型自己决定放大哪块/几次（≤ZOOM_MAX_ROUNDS），
    # 读出的标签文字多视图投票（冲突留空），一致改判才改类；高置信轨迹不启用。
    zoom_jobs = []
    for i, tr in enumerate(all_tracks):
        c = eff_class.get(i)
        if not c or not tr.get("views"):
            continue
        r = cls_out.get(i) or {}
        if (str(r.get("confidence") or "").lower() == "low"
                or (describes.get(i) or {}).get("rescued")
                or i in fallback):
            zoom_jobs.append(i)
    zoom_labels = {}
    zoom_err = {}
    if zoom_jobs:
        if on_log:
            on_log("zoom 精看：%d 条低置信/兜底轨迹，自主放大读标（每视图≤%d 轮）…"
                   % (len(zoom_jobs), ZOOM_MAX_ROUNDS))

        def _zoom_job(i):
            tr = all_tracks[i]
            reads = []
            for v in view_specs[i][:2]:
                im = _open_image(tr["seq"][v["fi"]], img_cache)
                if im is None:
                    continue
                try:
                    res = _llm._focus_one(cfg, im, _padded_rect(v["box"], 0.05),
                                          aspect=v["box"][2] / max(v["box"][3], 1e-6),
                                          retries=1, max_zooms=ZOOM_MAX_ROUNDS)
                except Exception as e:
                    zoom_err[i] = str(e)[:120]
                    continue
                cand = str(res.get("name") or "").strip()
                cls = cand if cand in name_set else (alias_map.get(cand) or "")
                lab = str((res.get("label") or {}).get("text") or "").strip()
                reads.append((cls, lab))
            return reads

        zoom_res = _run_pool(zoom_jobs, _zoom_job, w, cancel, None, on_log, 10, "zoom 精看")
        zoom_labeled = zoom_changed = 0
        for i in zoom_jobs:
            reads = zoom_res.get(i)
            if not isinstance(reads, list) or not reads:
                all_tracks[i]["review"].append("zoom 精看失败：" + zoom_err.get(i, "原因未记录"))
                continue
            labs = [t for _c, t in reads if t]
            lab = labs[0] if labs and len(set(labs)) == 1 else ""
            votes = {}
            for c, _t in reads:
                if c:
                    votes[c] = votes.get(c, 0) + 1
            cur = (cls_out.get(i) or {}).get("class") or ""
            if lab:
                zoom_labels[i] = lab
                zoom_labeled += 1
                all_tracks[i]["review"].append("zoom 读标：" + lab)
            if (votes and cur and len(votes) == 1
                    and next(iter(votes)) != cur):
                cls_out[i] = dict(cls_out.get(i) or {}, **{"class": next(iter(votes))})
                all_tracks[i]["review"].append("zoom 精看改判")
                zoom_changed += 1
        if on_log:
            on_log("zoom 精看完成：读标 %d 条，改判 %d 条" % (zoom_labeled, zoom_changed))
        if cancel.is_set():
            raise _Cancelled()

    review = []
    unresolved = 0
    for i, tr in enumerate(all_tracks):
        if i in unusable:
            tr["class"] = None
            unresolved += 1
            if tr["review"]:
                review.append({"track_id": tr["track_id"], "kind": "unusable",
                               "reasons": list(dict.fromkeys(tr["review"])),
                               "views": tr.get("views", [])})
            continue
        r = cls_out.get(i) or {}
        cls = r.get("class") or ""
        if not cls:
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
            review.append({"track_id": tr["track_id"], "kind": "track",
                           "reasons": list(dict.fromkeys(tr["review"])),
                           "views": tr.get("views", [])})
    # 找框失败帧 → 复核条目
    for nm in failed_frames:
        review.append({"track_id": None, "kind": "failed_frame", "frame": nm,
                       "reasons": ["找框失败，需人工补标"], "views": []})
    # 本体程序化校验问题 → 复核条目（人工决定是否改名/补属性）
    for oi in onto_issues:
        review.append({"track_id": None, "kind": "ontology", "name": oi["name"],
                       "reasons": oi["issues"], "views": []})
    # 冲突/低置信对 → 复核条目（带双方裁剪与结论，供人工抽检界面并排展示）
    id_to_track = {tr["track_id"]: tr for tr in all_tracks}
    for rp in review_pairs:
        ta, tb = id_to_track.get(rp["a"]), id_to_track.get(rp["b"])
        if ta is None or tb is None:
            continue  # 已被自动合并的对不再复核
        review.append({
            "track_id": rp["a"], "kind": "pair", "pair_kind": rp["kind"],
            "reasons": [("ReID 与大模型结论冲突" if rp["conflict"] else
                         "大模型仲裁不确定" if rp["kind"] == "low_conf" else "低相似度待人工")],
            "views": ta.get("views", []),
            "pair": {"other_track_id": rp["b"], "other_views": tb.get("views", []),
                     "reid_sim": rp["sim"], "reid_route": rp["route"],
                     "vlm_is_same": rp["vlm_is_same"], "vlm_confidence": rp["vlm_confidence"],
                     "vlm_reason": rp["vlm_reason"], "conflict": rp["conflict"]}})
    if on_log:
        on_log("轨迹定类完成：%d 条轨迹，待复核 %d 条" % (len(all_tracks), len(review)))

    # ---------------- 8) 收尾输出 + 数据回流 ----------------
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
    # zoom 读标证据写入类定义，物料清单可见（同类只写一次）
    for i, lab in zoom_labels.items():
        c = (cls_out.get(i) or {}).get("class") or eff_class.get(i)
        if c and lab and "标签：" not in desc_out.get(c, ""):
            desc_out[c] = (desc_out.get(c, "") + "；标签：" + lab).strip("；")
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
    n_auto = sum(1 for r in routing_log if r["route"] == "auto" and r["merged"])
    n_vlm = sum(1 for r in routing_log if r["route"] == "vlm" and r["merged"])
    n_human = len(review_pairs)
    feedback = {
        "weights": dict(FEEDBACK_WEIGHTS),
        "counts": {"auto_merges": n_auto, "vlm_approved": n_vlm,
                   "human_review": n_human,
                   "separate": sum(1 for r in routing_log if r["route"] == "separate")},
        "routing": routing_log,
        "arbitration": arbitration_log,
    }
    stats = {"frames": len(images), "detect_calls": detect_calls,
             "tracklets_initial": total_initial_tracklets, "tracks": len(all_tracks),
             "merges": total_merges, "auto_merges": n_auto, "vlm_approved": n_vlm,
             "gap_checks": gap_checks, "gap_filled": gap_filled,
             "classes": len(class_names), "unresolved": unresolved, "review": len(review),
             "dropped_unusable": len(unusable), "failed_frames": len(failed_frames),
             "reid_available": bool(has_reid_any(all_tracks))}
    if progress is not None:
        progress.update({"stage": "done", "label": "完成", "done": len(all_tracks),
                         "total": max(1, len(all_tracks))})
    return {"names": class_names, "desc": desc_out, "meta": meta_out,
            "aliases": alias_map, "dictionary": final_defs, "refs": refs,
            "frames": frames, "tracks": tracks_out, "review": review, "stats": stats,
            "feedback": feedback, "v2": True, "keyframes": [],
            "kinds": kinds, "kinds_new": new_kinds,
            "hierarchy": build_hierarchy(class_names, meta_out, kinds)}


class _Cancelled(Exception):
    pass


class _NeverCancel:
    def is_set(self):
        return False


def pipeline_signature_v2(cfg=None):
    """v2 提示词/流程指纹（用于识别旧状态）。含分流/仲裁阈值，调参即失效旧状态。"""
    raw = "\n".join([DETECT_PROMPT, DESCRIBE_PROMPT, LEXICON_PROMPT, CLASSIFY_PROMPT,
                      ARBITRATE_PROMPT, ARBITRATE_BATCH_PROMPT, GAP_CHECK_PROMPT,
                      "HIGH=%g;LOW=%g;VLM=%g;BATCH=%d;TEMP=%g"
                      % (HIGH_CONF, LOW_CONF, VLM_CONF, VLM_BATCH, VLM_TEMP),
                      str((cfg or {}).get("model", ""))])
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]
