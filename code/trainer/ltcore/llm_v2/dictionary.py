"""本体校验、品类归一与层级构建。

品类硬规则：kind 不允许为空或「其他/未知/未分类」等兜底词；
归一不命中时返回空字符串（由调用方触发 AI 修复或记复核），绝不返回「其他」。
"""

from __future__ import annotations

import re

from ..config import (
    KIND_GENERIC_WORDS,
    KIND_INVALID_WORDS,
    ONTOLOGY_FIELDS,
    ONTOLOGY_KIND_PRESETS,
    ONTOLOGY_KIND_SYNONYMS,
    effective_kind_vocab,
    is_invalid_kind,
    is_valid_new_kind,
)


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


ONTOLOGY_ACCIDENTAL_WORDS = ("红", "橙", "黄", "绿", "青", "蓝", "紫", "白", "黑", "灰", "棕", "褐", "粉",
                             "左", "右", "上", "下", "厘米", "毫米", "cm", "mm")


ONTOLOGY_LABEL_CONTENT_WORDS = ("叉号", "对勾", "箭头", "字母", "文字", "数字", "条码", "二维码", "图案")

GENERIC_CLASS_NAMES = ("包装", "支架", "配件", "零件", "部件", "组件", "器件", "物品", "物料", "物体")

_PACKAGE_KINDS = ("包", "包装")
_PACKAGE_WORDS = ("包裹", "纸包", "包装包", "包装袋", "纸袋", "软包")


def is_package_material(name, meta=None):
    """软包装/包裹类物料：表面标签/数字/符号只是附属标记，不作为拆类依据。"""
    kind = str((meta or {}).get("kind") or "").strip()
    if kind in _PACKAGE_KINDS:
        return True
    n = str(name or "")
    return any(w in n for w in _PACKAGE_WORDS)


def handedness_of(name, meta=None):
    """手性件左右判别：返回 'left'/'right'/''。左右镜像不可重合的不对称件须分为两类。"""
    blob = str(name or "") + " " + str((meta or {}).get("structure") or "")
    left = any(w in blob for w in ("左向", "左手", "左件", "左型", "左侧"))
    right = any(w in blob for w in ("右向", "右手", "右件", "右型", "右侧"))
    if not left and not right and any(w in blob for w in ("手性", "镜像")):
        left = "左" in blob
        right = "右" in blob
    if left and not right:
        return "left"
    if right and not left:
        return "right"
    return ""


def has_label_evidence(name, meta=None):
    """标签承载内容或手性证据：此类裁剪需更高分辨率读小字。"""
    return bool(label_content_of(name, meta)) or bool(handedness_of(name, meta))


def label_content_of(name, meta=None):
    """标签/标识承载内容归一：标签/贴纸/标牌及表面带不同字母/数字/二维码/条码
    标记的物料须分为不同物料；无承载内容返回 ''。
    """
    n = str(name or "")
    blob = n + " " + str((meta or {}).get("structure") or "")
    for t in ("二维码", "条码", "叉号", "对勾", "箭头", "图案"):
        if t in blob:
            return t
    m = re.search(r"([A-Za-z0-9]+)(?:字母|数字)?(?:标识|标签|贴纸|标牌|标)", blob)
    if m:
        return m.group(1).upper()
    for t in ("字母", "数字", "文字"):
        if t in blob:
            return t
    if any(t in n for t in ("标签", "贴纸", "标牌")):
        return "标签"
    return ""


def same_identity_marks(name_a, meta_a, name_b, meta_b):
    """复用名称时不能丢掉或凭空添加手性、标识。软包装的表面标记除外。"""
    if handedness_of(name_a, meta_a) != handedness_of(name_b, meta_b):
        return False
    if is_package_material(name_a, meta_a) and is_package_material(name_b, meta_b):
        return True
    return label_content_of(name_a, meta_a) == label_content_of(name_b, meta_b)


def fine_grained_conflict(name_a, meta_a, name_b, meta_b):
    """细粒度物料归并/改类否决：双方均已判定且手性/标签内容不同即 True。

    镜像件与不同内容标记必须始终是两个物料；未判定一侧可并入已判定类
    （同一物体部分视图看不到标记），保覆盖率。
    软包装物（包裹/纸包等）表面标签只是附属标记，不构成冲突。
    """
    if is_package_material(name_a, meta_a) and is_package_material(name_b, meta_b):
        return False
    ha = handedness_of(name_a, meta_a)
    hb = handedness_of(name_b, meta_b)
    if ha and hb and ha != hb:
        return True
    la = label_content_of(name_a, meta_a)
    lb = label_content_of(name_b, meta_b)
    return bool(la and lb and la != lb)


def validate_ontology(names, desc, meta, baseline=(), kinds=None):
    """程序化本体校验（仅新增类；基线类为用户/历史认可，不重复挑刺）。

    检查：名称长度 2~10、名称含偶然属性词、标签载体未按承载内容命名、
    本质属性五元组全空、kind 为空/兜底词/不在词表。返回 [{"name", "issues":[…}]】。
    """
    base = set(baseline or ())
    vocab = set(effective_kind_vocab(kinds))
    out = []
    for n in names:
        if n in base:
            continue
        issues = []
        if not 2 <= len(n) <= 10:
            issues.append("名称长度不在2~10字")
        mt = meta.get(n) or {}
        hit = [w for w in ONTOLOGY_ACCIDENTAL_WORDS if w in n]
        if handedness_of(n, mt):
            # 手性件的左/右是本质区分特征，不算偶然方位词
            hit = [w for w in hit if w not in ("左", "右")]
        if hit:
            issues.append("名称含偶然属性词：" + "/".join(hit))
        if n in GENERIC_CLASS_NAMES:
            issues.append("名称过于宽泛，缺少本质区分特征")
        blob = n + str(desc.get(n, "") or "") + str(mt.get("structure", "") or "")
        if "标签" in n and any(t in blob for t in ("标签", "贴纸", "标牌")):
            if not any(t in n for t in ONTOLOGY_LABEL_CONTENT_WORDS):
                issues.append("标签类未按承载内容命名")
        if not any(str(mt.get(k, "") or "").strip() for k in ONTOLOGY_FIELDS):
            issues.append("本质属性五元组全空")
        raw = str(mt.get("kind", "") or "").strip()
        if is_invalid_kind(raw):
            issues.append("缺上位品类词(kind)，未入层级")
        elif raw == n and raw not in ONTOLOGY_KIND_PRESETS:
            issues.append("kind 与类名相同，未上位抽象")
        elif raw not in vocab:
            issues.append("kind 不在品类词表（层级按归一值落桶）")
        if issues:
            out.append({"name": n, "issues": issues})
    return out


def normalize_kind(raw, name="", kinds=None):
    """把自由文本 kind 确定性归一到可用品类词表（无 LLM、无随机）。

    「其他/未知/未分类」等兜底词、空值或含糊词直接视为无效返回 ""；
    其余按：词表原值 → 同义词 → 类名后缀/子串 → 原值子串 → 类名子串 归一。
    仍不命中返回 ""（不再造「其他」兜底桶），调用方据此触发 AI 修复或复核。
    """
    vocab = effective_kind_vocab(kinds)
    r = str(raw or "").strip()
    if not r or is_invalid_kind(r):
        return ""
    if r in vocab:
        return r
    # 四级命名的品类路径（大类-中类-小类）整体保留，不能被单段预设子串拆回单层
    if "-" in r:
        return r if is_valid_new_kind(r) else ""
    for syn, tgt in ONTOLOGY_KIND_SYNONYMS.items():
        if tgt in vocab and (syn in r or (name and name.endswith(syn))):
            return tgt
    ordered = sorted(vocab, key=len, reverse=True)
    for p in ordered:
        if name and name.endswith(p):
            return p
    for p in ordered:
        if p in r:
            return p
    for p in ordered:
        if name and p in name:
            return p
    return ""


def build_hierarchy(names, meta, kinds=None):
    """is-a 层级：物料 → 品类 → 类。确定性构建，零额外 LLM 成本。

    返回 {"parent": {类: 品类}, "groups": {品类: [类…]}, "ungrouped": [类…]}；
    归一不命中（kind 为空/兜底词/不在词表）的类进 ungrouped，等待修复或复核。
    """
    parent, groups, ungrouped = {}, {}, []
    for n in names:
        raw = str((meta.get(n) or {}).get("kind", "") or "").strip()
        k = normalize_kind(raw, n, kinds)
        parent[n] = k
        if not k:
            ungrouped.append(n)
            continue
        groups.setdefault(k, []).append(n)
    return {"parent": parent, "groups": groups, "ungrouped": ungrouped}


def propose_new_kinds(names, meta, kinds=None):
    """词表未覆盖时自主判定新品类词（确定性规则，无 LLM、无随机）。

    对归一不命中的类：优先取模型原始 kind（2~4 字、具体、非类名），
    否则取类名末 2 字（命名规则保证 name 以品类词结尾）。返回去重后的新词列表。
    """
    vocab = set(effective_kind_vocab(kinds))
    out = []
    for n in names:
        raw = str((meta.get(n) or {}).get("kind", "") or "").strip()
        if normalize_kind(raw, n, kinds):
            continue
        cand = raw if (is_valid_new_kind(raw) and raw != n) else n[-2:]
        if (is_valid_new_kind(cand) and cand != n and cand != "其他"
                and cand not in vocab and cand not in out):
            out.append(cand)
    return out


__all__ = [
    "_definition_of",
    "_candidate_line",
    "ONTOLOGY_ACCIDENTAL_WORDS",
    "ONTOLOGY_LABEL_CONTENT_WORDS",
    "is_package_material",
    "handedness_of",
    "label_content_of",
    "fine_grained_conflict",
    "KIND_INVALID_WORDS",
    "KIND_GENERIC_WORDS",
    "is_invalid_kind",
    "is_valid_new_kind",
    "effective_kind_vocab",
    "validate_ontology",
    "normalize_kind",
    "build_hierarchy",
    "propose_new_kinds",
]
