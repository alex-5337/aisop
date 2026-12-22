"""本体校验、品类归一与层级构建。

品类硬规则：kind 不允许为空或「其他/未知/未分类」等兜底词；
归一不命中时返回空字符串（由调用方触发 AI 修复或记复核），绝不返回「其他」。
"""

from __future__ import annotations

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
        hit = [w for w in ONTOLOGY_ACCIDENTAL_WORDS if w in n]
        if hit:
            issues.append("名称含偶然属性词：" + "/".join(hit))
        if n in GENERIC_CLASS_NAMES:
            issues.append("名称过于宽泛，缺少本质区分特征")
        mt = meta.get(n) or {}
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