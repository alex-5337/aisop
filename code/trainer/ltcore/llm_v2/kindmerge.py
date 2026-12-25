"""外观与属性特征工具：旋转鲁棒外观聚类（ReID 旋转平均向量，缺失时退回感知哈希）、
本质属性相似度与摘要，供轨迹纯度拆分、全局归并、扩散聚类与逐框复判使用。

外观分组只使用每个框自身的属性与裁剪图特征。
长宽比按旋转不变的「长短边比」比较，非刚性/不规则形态不做长宽比硬门控。
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict

import numpy as np

from ..config import ONTOLOGY_FIELDS
from ..llm import _hash_dist

IMG_HASH_THR = 34            # 16x16 均值哈希汉明距离：同簇图片相似阈值
ASPECT_NARROW_MAX = 0.34      # 长短边比 ≥ 2.94 视为细长（如长条纸包、支架）
ASPECT_WIDE_MIN = 0.62        # 长短边比 ≤ 1.61 视为扁宽/方正（如扁平纸包、包装袋）
ASPECT_MATCH_RATIO = 1.7      # 同候选/同类的框长短边比相差超过该倍数视为形态冲突
EMB_CLUSTER_SIM = 0.80        # ReID 旋转平均特征：同候选组余弦相似度下限
EMB_MATCH_MIN = 0.78          # 小簇并入大簇 / 候选合并的余弦下限
_NONRIGID_WORDS = ("不规则", "揉皱", "褶皱", "皱", "团", "蓬松", "软", "变形",
                   "扭曲", "挤压", "蜷曲", "揉成", "异形")

_STRUCT_WORDS = ("胶带", "缠绕", "多股", "线束", "单根", "单条", "折叠", "揉皱", "褶皱",
                 "孔", "提手", "盖", "标签", "字母", "二维码", "接头", "插头", "凹槽",
                 "中空", "边框", "条纹", "弯曲", "束", "卷", "充气")
_FUNC_GROUPS = (
    ("包装防护", ("包装", "包裹", "保护", "缓冲", "填充", "防尘")),
    ("支撑固定", ("固定", "支撑", "安装")),
    ("连接传输", ("连接", "传输", "供电", "导电")),
    ("显示", ("显示",)),
    ("标识", ("标识", "标记")),
    ("散热", ("散热", "导热")),
    ("照明", ("照明", "发光")),
    ("控制存储", ("控制", "存储", "处理")),
    ("容纳分隔", ("承载", "分隔", "容纳")),
    ("开合转动", ("转动", "开合", "铰接")),
    ("锁紧", ("锁扣", "卡紧", "锁紧")),
)
_PUNCT_RE = re.compile(r"[，,。；;、\s（）()/]+")
_FUNC_WORDS = tuple(dict.fromkeys(
    [w for _n, ws in _FUNC_GROUPS for w in ws]
    + ["包装", "包裹", "保护", "缓冲", "填充", "固定", "支撑", "连接", "传输",
       "显示", "标识", "散热", "照明", "承载", "分隔", "转动", "锁扣", "控制", "存储"]))


def _primary_shape(form):
    f = str(form or "")
    if any(w in f for w in ("团", "揉皱", "褶皱", "蓬松")):
        return "crumple"
    if any(w in f for w in ("长条", "圆柱", "柱状", "细长", "线状", "细条", "杆", "管", "条状")):
        return "strip"
    if any(w in f for w in ("扁平", "片状", "薄片", "板状", "平板", "薄板", "板", "片")):
        return "flat"
    if any(w in f for w in ("环", "圈")):
        return "ring"
    if any(w in f for w in ("弧形", "弯曲", "弯", "弧")):
        return "curved"
    if any(w in f for w in ("块", "方", "矩形", "长方", "盒状", "立方")):
        return "block"
    if "袋" in f:
        return "bag"
    return "unknown"


# 材质大类依据 GB/T 4754—2017《国民经济行业分类》制造业大类映射：
# 29 橡胶和塑料制品、22 造纸和纸制品、20 木材加工制品、33 金属制品、
# 30 非金属矿物制品（玻璃/陶瓷/石）、17 纺织制品、其他
_MATERIAL_PREFIX = {
    "橡胶和塑料制品": "橡胶和塑料制品", "塑料": "橡胶和塑料制品",
    "橡胶": "橡胶和塑料制品", "泡沫": "橡胶和塑料制品",
    "硅胶": "橡胶和塑料制品", "珍珠棉": "橡胶和塑料制品",
    "造纸和纸制品": "造纸和纸制品", "纸和纤维板": "造纸和纸制品",
    "纸": "造纸和纸制品", "纤维板": "造纸和纸制品",
    "木材加工制品": "木材加工制品", "木材": "木材加工制品", "木": "木材加工制品",
    "金属制品": "金属制品", "金属": "金属制品",
    "非金属矿物制品": "非金属矿物制品", "玻璃陶瓷石制品": "非金属矿物制品",
    "玻璃": "非金属矿物制品", "玻璃、瓷器、陶瓷、石制品": "非金属矿物制品",
    "陶瓷": "非金属矿物制品", "石制品": "非金属矿物制品",
    "纺织制品": "纺织制品", "纺织品": "纺织制品", "纺织": "纺织制品", "布": "纺织制品",
    "其他": "unknown", "其他或未列明": "unknown", "其他制品": "unknown",
}
_MATERIAL_GROUPS = (
    ("非金属矿物制品", ("玻璃", "液晶", "屏幕", "陶瓷", "瓷器", "石制品", "石材", "大理石")),
    ("橡胶和塑料制品", ("塑料", "塑胶", "橡胶", "硅胶", "亚克力", "树脂", "ABS", "PVC",
                     "外皮", "泡沫", "发泡", "海绵", "珍珠棉", "EVA", "聚丙烯", "PE", "PP")),
    ("造纸和纸制品", ("牛皮纸", "瓦楞纸", "纸板", "纸质", "包装纸", "纸张", "硬纸", "纤维板", "纸")),
    ("木材加工制品", ("木", "木材", "木质", "实木", "木方")),
    ("金属制品", ("金属", "钢", "铝", "铁", "铜", "银灰", "合金")),
    ("纺织制品", ("布", "织物", "编织", "棉", "麻", "纺织")),
)


def _material_cat(meta):
    """材质大类：按 GB/T 4754 制造业大类映射；优先读「大类|具体材质」前缀，旧数据按关键词兜底。"""
    t = str((meta or {}).get("material", "") or "").strip()
    if t:
        head = re.split(r"[|｜/／:：]", t, 1)[0].strip()
        head = re.sub(r"^\s*[0-9]+\s*[.、:：\-]?\s*", "", head).strip()
        if head:
            if head in _MATERIAL_PREFIX:
                return _MATERIAL_PREFIX[head]
            for cat, words in _MATERIAL_GROUPS:
                if head == cat or head in words:
                    return cat
        for cat, words in _MATERIAL_GROUPS:
            if any(w in t for w in words):
                return cat
    return "unknown"


def material_cats(*texts):
    """返回文本涉及的全部材质大类集合（如「塑料/金属」→ {塑料, 金属}），供软兼容判断。"""
    t = " ".join(str(x or "") for x in texts)
    return {cat for cat, words in _MATERIAL_GROUPS if any(w in t for w in words)}


def _func_group(meta):
    t = " ".join(str((meta or {}).get(k, "") or "")
                 for k in ("function", "structure", "form"))
    for name, words in _FUNC_GROUPS:
        if any(w in t for w in words):
            return name
    return "unknown"


def is_nonrigid_form(*texts):
    t = " ".join(str(x or "") for x in texts)
    return any(w in t for w in _NONRIGID_WORDS)


def _obs_nonrigid(obs):
    return bool(obs_features(obs).get("nonrigid"))


def obs_features(obs):
    """提取确定性属性特征（材质大类、形态大类、用途大类、结构/用途词集合、形态bigram）。"""
    cached = obs.get("_feat")
    if cached is not None:
        return cached
    m = obs.get("meta") or {}
    form = str(m.get("form", "") or "")
    text = _PUNCT_RE.sub("", form)
    bigrams = {text[i:i + 2] for i in range(len(text) - 1)} if len(text) >= 2 else set()
    st_text = str(m.get("structure", "") or "") + " " + form
    feat = {
        "mat": _material_cat(m),
        "shape": _primary_shape(form),
        "fg": _func_group(m),
        "st": {w for w in _STRUCT_WORDS if w in st_text},
        "fu": {w for w in _FUNC_WORDS if w in str(m.get("function", "") or "")},
        "form_bigrams": bigrams,
        "nonrigid": is_nonrigid_form(form, m.get("structure"), m.get("material")),
    }
    obs["_feat"] = feat
    return feat


def _jac(a, b):
    if not a and not b:
        return 0.5
    if not a or not b:
        return 0.0
    return len(a & b) / float(len(a | b))


def attr_similarity(a, b):
    """两个框的本质属性相似度（0~1）：材质/形态大类一致 + 结构/用途词 + 形态bigram。"""
    fa, fb = obs_features(a), obs_features(b)
    if fa["mat"] != "unknown" and fb["mat"] != "unknown" and fa["mat"] != fb["mat"]:
        return 0.0
    if fa["shape"] != "unknown" and fb["shape"] != "unknown" and fa["shape"] != fb["shape"]:
        return 0.0
    score = 0.0
    weight = 0.0
    if fa["mat"] != "unknown" or fb["mat"] != "unknown":
        score += 0.25 * (fa["mat"] == fb["mat"])
        weight += 0.25
    if fa["shape"] != "unknown" or fb["shape"] != "unknown":
        score += 0.25 * (fa["shape"] == fb["shape"])
        weight += 0.25
    score += 0.20 * _jac(fa["st"], fb["st"])
    weight += 0.20
    score += 0.20 * _jac(fa["fu"], fb["fu"])
    weight += 0.20
    score += 0.30 * _jac(fa["form_bigrams"], fb["form_bigrams"])
    weight += 0.30
    return score / weight if weight else 0.0


def _hash_dist_safe(a, b):
    if a is None or b is None:
        return 999
    try:
        return int(_hash_dist(a, b))
    except Exception:
        return 999


def _box_aspect(box):
    try:
        return max(1e-6, float(box[2]) / max(float(box[3]), 1e-6))
    except Exception:
        return 1.0


def _aspect_elongation(asp):
    """旋转不变长短边比：w/h 与 h/w 映射到同一值。"""
    try:
        a = float(asp)
    except Exception:
        return 1.0
    if a <= 0:
        return 1.0
    return max(a, 1.0 / a)


def _aspect_bin_value(asp):
    try:
        a = float(asp)
    except Exception:
        return "mid"
    e = _aspect_elongation(a)
    if e >= 1.0 / ASPECT_NARROW_MAX:
        return "narrow"
    if e <= 1.0 / ASPECT_WIDE_MIN:
        return "wide"
    return "mid"


def _aspects_compatible(a, b, max_ratio=ASPECT_MATCH_RATIO):
    try:
        a, b = float(a), float(b)
    except Exception:
        return True
    if a <= 0 or b <= 0:
        return True
    ea, eb = _aspect_elongation(a), _aspect_elongation(b)
    return max(ea, eb) / max(min(ea, eb), 1e-6) <= max_ratio


def _unit_vec(v):
    if v is None:
        return None
    try:
        a = np.asarray(v, dtype="float32").reshape(-1)
    except Exception:
        return None
    if a.size == 0 or not np.all(np.isfinite(a)):
        return None
    nrm = float(np.linalg.norm(a))
    if nrm <= 1e-6:
        return None
    return a / nrm


def _obs_emb(obs):
    return _unit_vec(obs.get("emb"))


def summarize_meta(members):
    out = {}
    for field in ONTOLOGY_FIELDS:
        vals = Counter()
        for o in members:
            v = str(((o.get("meta") or {}).get(field, "")) or "").strip()
            if v:
                vals[v] += 1
        out[field] = [v for v, _n in vals.most_common(3)]
    return out


def _mean_emb(members):
    vecs = [_obs_emb(o) for o in members]
    vecs = [v for v in vecs if v is not None]
    if not vecs:
        return None
    return _unit_vec(np.sum(vecs, axis=0))


def _image_clusters(group, thr=IMG_HASH_THR):
    """外观聚类：有 ReID 旋转平均向量时按余弦构图并用簇质心护栏合并，
    避免单链把两类串在一起；无特征时退回感知哈希连通。"""
    n = len(group)
    parent = list(range(n))
    comp_sum = [None] * n
    comp_n = [0] * n

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _combine(ra, rb):
        if comp_sum[ra] is None:
            comp_sum[ra] = comp_sum[rb]
        elif comp_sum[rb] is not None:
            comp_sum[ra] = comp_sum[ra] + comp_sum[rb]
        comp_n[ra] += comp_n[rb]
        parent[rb] = ra

    def union_plain(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            _combine(ra, rb)

    def union_guarded(a, b):
        ra, rb = find(a), find(b)
        if ra == rb:
            return True
        if comp_sum[ra] is not None and comp_sum[rb] is not None:
            ca, cb = _unit_vec(comp_sum[ra]), _unit_vec(comp_sum[rb])
            if ca is not None and cb is not None and float(np.dot(ca, cb)) < EMB_CLUSTER_SIM:
                return False
        _combine(ra, rb)
        return True

    hashes = [o.get("hash") for o in group]
    frames = [str(o.get("frame") or "") for o in group]
    aspects = [_box_aspect(o.get("box") or [0, 0, 1, 1]) for o in group]
    embs = [_obs_emb(o) for o in group]
    for i, e in enumerate(embs):
        if e is not None:
            comp_sum[i] = e.copy()
            comp_n[i] = 1
    # 同一跨帧实例的多个视图先归为同组（多视图聚合，不引入轨迹特征参与命名）
    by_inst = defaultdict(list)
    for i, o in enumerate(group):
        inst = o.get("inst_id")
        if inst is not None:
            by_inst[inst].append(i)
    for idxs in by_inst.values():
        for j in idxs[1:]:
            union_plain(idxs[0], j)

    def _aspect_ok(i, j):
        if _obs_nonrigid(group[i]) or _obs_nonrigid(group[j]):
            return True
        return _aspects_compatible(aspects[i], aspects[j])

    if sum(1 for e in embs if e is not None) >= 2:
        edges = []
        for i in range(n):
            for j in range(i + 1, n):
                if frames[i] == frames[j] or not _aspect_ok(i, j):
                    continue
                if embs[i] is not None and embs[j] is not None:
                    sim = float(np.dot(embs[i], embs[j]))
                    if sim < EMB_CLUSTER_SIM:
                        continue
                else:
                    if hashes[i] is None or hashes[j] is None:
                        continue
                    d = _hash_dist_safe(hashes[i], hashes[j])
                    if d > thr:
                        continue
                    sim = 1.0 - d / 256.0
                edges.append((sim, i, j))
        edges.sort(key=lambda x: (-x[0], x[1], x[2]))
        for _sim, i, j in edges:
            union_guarded(i, j)
    else:
        for i in range(n):
            if hashes[i] is None:
                continue
            for j in range(i + 1, n):
                if hashes[j] is None or frames[i] == frames[j]:
                    continue
                if not _aspect_ok(i, j):
                    continue
                if _hash_dist_safe(hashes[i], hashes[j]) <= thr:
                    union_plain(i, j)
    buckets = defaultdict(list)
    for i, o in enumerate(group):
        buckets[find(i)].append(o)
    return sorted(buckets.values(), key=len, reverse=True)


def parse_kind_classes(obj, n_candidates):
    """解析品类合并提示词返回：{"classes":[{name,desc,meta,groups,aliases}]}。"""
    if isinstance(obj, dict):
        raw = obj.get("classes")
        if raw is None:
            raw = obj.get("groups") or obj.get("results")
    elif isinstance(obj, list):
        raw = obj
    else:
        raw = None
    if not isinstance(raw, list):
        return []
    out = []
    for cl in raw:
        if not isinstance(cl, dict):
            continue
        name = str(cl.get("name") or cl.get("class") or "").strip()
        if not name:
            continue
        raw_groups = None
        for gkey in ("groups", "sources", "source_ids", "class_ids", "candidates", "ids"):
            if cl.get(gkey) is not None:
                raw_groups = cl.get(gkey)
                break
        if raw_groups is None:
            raw_groups = []
        if isinstance(raw_groups, (int, float, str)):
            raw_groups = [raw_groups]
        gids = []
        if isinstance(raw_groups, list):
            for g in raw_groups:
                try:
                    gi = int(str(g).strip())
                except Exception:
                    continue
                if 1 <= gi <= n_candidates and gi not in gids:
                    gids.append(gi)
        mt = cl.get("meta") if isinstance(cl.get("meta"), dict) else {}
        aliases = []
        for a in (cl.get("aliases") or []):
            a = str(a or "").strip()
            if a and a not in aliases:
                aliases.append(a)
        out.append({
            "name": name,
            "desc": str(cl.get("desc") or "").strip()[:500],
            "meta": {k: str(mt.get(k, "") or "").strip()[:60] for k in ONTOLOGY_FIELDS},
            "groups": gids,
            "aliases": aliases,
        })
    return out