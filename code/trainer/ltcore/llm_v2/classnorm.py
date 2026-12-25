"""类别命名归一与闭集证据校验（通用规则，不写死任何场景词）。

三件事：
1. 新类名复用项目词典既有规范名（本质属性 + 名称/描述文本相似度 + 明显差距门槛）；
2. 闭集模式下校验候选组本质属性与已有类是否冲突（材质/形态大类），冲突不硬归；
3. 未匹配候选给出最相近的已有类建议（写入复核原因，供人工确认）。
"""
from __future__ import annotations

import re

from .dictionary import same_identity_marks
from .kindmerge import attr_similarity, _material_cat, _primary_shape

REUSE_MIN_SCORE = 0.30        # 新类复用既有规范名的最低综合分
REUSE_SCORE_MARGIN = 0.05     # 最佳与次佳同为有效候选时的最小分差，避免歧义误并
REUSE_ATTR_MIN = 0.55         # 名称有重叠时的最低属性相似度
REUSE_NAME_JAC_MIN = 0.25     # 名称字二元组 Jaccard 下限
REUSE_ATTR_STRONG = 0.70      # 名称不重叠但属性高度一致时的直接通过线

# 命名去颜色词：颜色属偶然属性不得进类名（如「黑色塑料支架」→「塑料支架」），
# 同类不同颜色必须收敛到同一规范名，避免碎片类与复核。
NAME_COLOR_WORDS = ("黑色", "白色", "灰色", "蓝色", "棕色", "米色", "红色", "绿色",
                    "黄色", "粉色", "紫色", "褐色", "青色", "橙色", "透明")
_NAME_COLOR_RE = re.compile("|".join(NAME_COLOR_WORDS))


def strip_color_words(name):
    """去掉类名里的颜色词；去后不足 2 字或未变化时原样返回。"""
    raw = str(name or "").strip()
    if not raw:
        return raw
    cleaned = _NAME_COLOR_RE.sub("", raw).strip()
    if cleaned == raw or len(cleaned) < 2:
        return raw
    return cleaned


def _bg(text):
    s = re.sub(r"\W+", "", str(text or ""))
    return {s[i:i + 2] for i in range(len(s) - 1)} if len(s) >= 2 else set()


def _jac(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / float(len(a | b))


def essence_conflict(sig, meta):
    """候选组属性签名 (材质大类, 形态大类, …) 与既有类元数据是否本质冲突。

    只把“材质大类不同”当硬冲突：形态分类受表单措辞影响大（矩形/板状/块状互相串），
    仅按形态判冲突会误杀同一物体的不同角度/描述，故形态只在命名复用打分中使用。
    """
    sig = tuple(sig or ())
    if len(sig) < 1:
        return False
    mat = sig[0] if sig[0] not in (None, "unknown", "any") else "unknown"
    meta = meta or {}
    em = _material_cat(meta)
    return mat != "unknown" and em != "unknown" and mat != em


def match_existing_name(name, meta, desc, existing_names, existing_meta, existing_desc):
    """为新类在既有词典中找应复用的规范名；无足够证据或存在歧义返回空串。"""
    name = str(name or "").strip()
    if not name or not existing_names:
        return ""
    meta = meta or {}
    ex_meta = existing_meta or {}
    ex_desc = existing_desc or {}
    mat_new = _material_cat(meta)
    shape_new = _primary_shape(meta.get("form", ""))
    rows = []
    for en in existing_names:
        en = str(en or "").strip()
        if not en or en == name:
            continue
        em = ex_meta.get(en) or {}
        if not same_identity_marks(name, meta, en, em):
            continue
        mat_ex = _material_cat(em)
        shape_ex = _primary_shape(em.get("form", ""))
        if mat_new != "unknown" and mat_ex != "unknown" and mat_new != mat_ex:
            continue
        if shape_new != "unknown" and shape_ex != "unknown" and shape_new != shape_ex:
            continue
        attr = attr_similarity({"meta": meta}, {"meta": em})
        nm = _jac(_bg(name), _bg(en))
        txt = _jac(_bg(name + str(desc or "")),
                   _bg(en + str(ex_desc.get(en, "") or "")))
        kind_bonus = 1.0 if (meta.get("kind") and meta.get("kind") == em.get("kind")) else 0.0
        score = 0.45 * attr + 0.30 * nm + 0.15 * txt + 0.10 * kind_bonus
        valid = (attr >= REUSE_ATTR_MIN and nm >= REUSE_NAME_JAC_MIN) or attr >= REUSE_ATTR_STRONG
        rows.append((valid, score, en))
    rows.sort(key=lambda t: (-t[1], t[2]))
    if not rows or not rows[0][0] or rows[0][1] < REUSE_MIN_SCORE:
        return ""
    if len(rows) > 1 and rows[1][0] and rows[0][1] - rows[1][1] < REUSE_SCORE_MARGIN:
        return ""
    return rows[0][2]


def _cand_class_score(cand, name, meta, desc):
    sig = cand.get("sig") or ("unknown", "unknown", "unknown")
    meta = meta or {}
    score = 0.0
    if sig[0] not in ("unknown", "any") and _material_cat(meta) == sig[0]:
        score += 3.0
    if sig[1] not in ("unknown", "any") and _primary_shape(meta.get("form", "")) == sig[1]:
        score += 3.0
    cand_text = " ".join(v for vals in (cand.get("meta_summary") or {}).values() for v in vals)
    cl_text = " ".join([str(name or ""), str(desc or "")] + [str(v) for v in meta.values()])
    a, b = _bg(cand_text), _bg(cl_text)
    if a and b:
        score += 5.0 * len(a & b) / float(len(a | b))
    return score


def suggest_existing_names(cand, existing_names, existing_meta, existing_desc, top_n=2):
    """未匹配候选 → 按属性签名 + 文本重叠给出最相近的已有类名建议。"""
    rows = []
    for en in existing_names or []:
        meta = (existing_meta or {}).get(en) or {}
        desc = (existing_desc or {}).get(en) or ""
        rows.append((_cand_class_score(cand, en, meta, desc), en))
    rows.sort(key=lambda t: (-t[0], t[1]))
    return [en for sc, en in rows[:max(1, int(top_n))] if sc > 0]
