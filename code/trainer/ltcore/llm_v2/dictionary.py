"""本体校验、类别规范化与层级构建。"""

from __future__ import annotations

from ..config import ONTOLOGY_FIELDS, ONTOLOGY_KIND_PRESETS, ONTOLOGY_KIND_SYNONYMS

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
