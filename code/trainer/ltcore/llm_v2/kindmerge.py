"""品类先行合并：第一轮找框结果（框 + 本质属性 + 裁剪图）按品类分桶后，
在品类内按本质属性与旋转鲁棒外观特征（ReID 旋转平均向量，缺失时退回感知哈希）
聚类成候选组，供大模型按组命名与合并。

外观分组只使用每个框自身的属性与裁剪图特征；跨帧实例关联仅用于多视图聚合。
长宽比按旋转不变的「长短边比」比较，非刚性/不规则形态不做长宽比硬门控。
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

import numpy as np

from ..config import ONTOLOGY_FIELDS
from ..llm import _hash_dist

MAX_KIND_CANDIDATES = 16     # 单品类一次交给大模型的候选组上限（每组至少 1 张、最多 3 张样例图，总图数≤16）
IMG_HASH_THR = 34            # 16x16 均值哈希汉明距离：同候选组图片相似阈值
ABSORB_HASH_MAX = 48         # 小簇并入显著簇的最大图片距离；超过则单独成候选组，避免混入异类
COLOR_LUMA_MAX = 65          # 中心亮度差上限：避免深色件与白色件被归并到同一候选
ORPHAN_LUMA_GAP = 45         # 零散候选按中心亮度分组时的相邻间隔阈值
MAJOR_CLUSTER_RATIO = 0.08   # 属性组内达到该占比（且≥3个）才算一个独立视觉候选
MAJOR_CLUSTER_MIN = 3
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


_MATERIAL_GROUPS = (
    ("玻璃", ("玻璃", "液晶", "屏幕")),
    ("泡沫", ("泡沫", "发泡", "海绵", "珍珠棉")),
    ("纸", ("牛皮纸", "瓦楞纸", "纸板", "纸质", "包装纸", "纸张", "硬纸", "纸")),
    ("塑料", ("塑料", "橡胶", "硅胶", "亚克力", "树脂", "ABS", "PVC", "外皮")),
    ("金属", ("金属", "钢", "铝", "铁", "铜", "银灰", "合金")),
    ("布", ("布", "织物", "编织", "棉")),
)


def _material_cat(meta):
    t = str((meta or {}).get("material", "") or "")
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


def _box_area(box):
    try:
        return max(1e-12, float(box[2]) * float(box[3]))
    except Exception:
        return 1e-12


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


def _rep_key(obs):
    conf = 1 if str(obs.get("confidence") or "high").lower() == "high" else 0
    return (conf, float(obs.get("sharp") or 0.0), _box_area(obs.get("box") or [0, 0, 1, 1]))


def _choose_rep(members):
    return max(members, key=_rep_key)


def _median_aspect(members):
    vals = sorted(_box_aspect(o.get("box") or [0, 0, 1, 1]) for o in members)
    return vals[len(vals) // 2] if vals else 1.0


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


def _make_candidate(members, sig):
    members = sorted(members, key=lambda o: (str(o.get("frame")), str(o.get("id"))))
    rep = _choose_rep(members)
    lumas = sorted(float(o["cluma"]) for o in members if o.get("cluma") is not None)
    cluma = lumas[len(lumas) // 2] if lumas else None
    return {
        "members": [o["id"] for o in members],
        "rep": rep,
        "sig": sig,
        "count": len(members),
        "hash": rep.get("hash"),
        "cluma": cluma,
        "meta_summary": summarize_meta(members),
        "aspect": _median_aspect(members),
        "emb": _mean_emb(members),
        "nonrigid": any(_obs_nonrigid(o) for o in members),
    }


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


def _split_orphans_by_color(orphans, sig):
    """零散小簇按中心亮度 + 框长宽比分段成候选，避免白色/深色或细长/扁宽异类被塞进同一候选组。"""
    if not orphans:
        return []
    ors = sorted(orphans, key=lambda o: (
        float(o["cluma"]) if o.get("cluma") is not None else 128.0,
        str(o.get("frame")), str(o.get("id"))))
    groups = []
    for o in ors:
        oc = o.get("cluma")
        oa = _box_aspect(o.get("box") or [0, 0, 1, 1])
        placed = False
        for g in groups:
            cs = sorted(float(x["cluma"]) for x in g if x.get("cluma") is not None)
            gc = cs[len(cs) // 2] if cs else None
            if oc is not None and gc is not None and abs(float(oc) - gc) > ORPHAN_LUMA_GAP:
                continue
            aps = sorted(_box_aspect(x.get("box") or [0, 0, 1, 1]) for x in g)
            ga = aps[len(aps) // 2]
            if not (_obs_nonrigid(o) or any(_obs_nonrigid(x) for x in g)):
                if not _aspects_compatible(oa, ga):
                    continue
            eo = _obs_emb(o)
            if eo is not None:
                sims = [float(np.dot(eo, _obs_emb(x))) for x in g if _obs_emb(x) is not None]
                if sims and max(sims) < EMB_MATCH_MIN:
                    continue
            g.append(o)
            placed = True
            break
        if not placed:
            groups.append([o])
    return [_make_candidate(g, sig) for g in groups]


def build_candidates(obs_list, img_thr=IMG_HASH_THR):
    """同品类内：先按材质/形态大类分属性组，组内按图片哈希聚成候选组。

    不再把易受描述措辞影响的功能词/粗长宽比分组当作硬切分条件；
    属性组内没有显著视觉分簇时按图片簇拆分；零散小簇先尝试并入图片相近的显著簇，
    无法并入的按中心亮度分段成候选（防止白色/深色异类被合并）。返回候选列表（未做数量裁剪）。
    """
    obs_list = [o for o in (obs_list or []) if o.get("id") is not None]
    sigs = defaultdict(list)
    for o in obs_list:
        f = obs_features(o)
        sigs[(f["mat"], f["shape"], "any")].append(o)
    candidates = []
    for sig, group in sigs.items():
        clusters = _image_clusters(group, img_thr)
        n = len(group)
        threshold = max(MAJOR_CLUSTER_MIN, int(math.ceil(MAJOR_CLUSTER_RATIO * n)))
        major = [c for c in clusters if len(c) >= threshold]
        if not major:
            # 没有显著大簇时保留各图片簇（含长宽比不兼容的簇），不能整组混成一个候选
            for c in clusters:
                candidates.append(_make_candidate(c, sig))
            continue
        # 小簇：外观相近的观测并入显著簇；明显不同（如深色件混入白色支架）则单独成候选
        orphans = []
        for c in clusters:
            if len(c) >= threshold:
                continue
            for o in c:
                best_i, best_score = 0, None
                oa = _box_aspect(o.get("box") or [0, 0, 1, 1])
                eo = _obs_emb(o)
                for i, m in enumerate(major):
                    for q in m:
                        if not (_obs_nonrigid(o) or _obs_nonrigid(q)):
                            if not _aspects_compatible(oa, _box_aspect(q.get("box") or [0, 0, 1, 1])):
                                continue
                        eq = _obs_emb(q)
                        if eo is not None and eq is not None:
                            sim = float(np.dot(eo, eq))
                            if sim < EMB_MATCH_MIN:
                                continue
                            sc = sim
                        else:
                            d = _hash_dist_safe(o.get("hash"), q.get("hash"))
                            if d > ABSORB_HASH_MAX:
                                continue
                            sc = 1.0 - d / 256.0
                        if best_score is None or sc > best_score:
                            best_score, best_i = sc, i
                if best_score is not None:
                    major[best_i].append(o)
                else:
                    orphans.append(o)
        for m in major:
            candidates.append(_make_candidate(m, sig))
        candidates.extend(_split_orphans_by_color(orphans, sig))
    candidates.sort(key=lambda c: (-c["count"], c["sig"]))
    return candidates


def _compat_score(a, b):
    if not (a.get("nonrigid") or b.get("nonrigid")):
        if not _aspects_compatible(a.get("aspect") or 0, b.get("aspect") or 0):
            return None
    score = 0.0
    for fa, fb in zip(a.get("sig") or (), b.get("sig") or ()):
        if fa and fb and fa not in ("unknown", "any") and fb not in ("unknown", "any"):
            if fa != fb:
                return None
            score += 10.0
    ca, cb = a.get("cluma"), b.get("cluma")
    if ca is not None and cb is not None:
        ca, cb = float(ca), float(cb)
        if abs(ca - cb) > COLOR_LUMA_MAX:
            return None
        score -= abs(ca - cb) / 20.0
    ea, eb = _unit_vec(a.get("emb")), _unit_vec(b.get("emb"))
    if ea is not None and eb is not None:
        sim = float(np.dot(ea, eb))
        if sim < EMB_MATCH_MIN:
            return None
        score += sim * 50.0
    else:
        score -= _hash_dist_safe(a.get("hash"), b.get("hash")) / 10.0
    return score


def reduce_candidates(candidates, obs_by_id, max_n=MAX_KIND_CANDIDATES):
    """候选组超过上限时，把最小的候选并入最兼容的候选；没有兼容目标时宁可不并。

    这样超过上限且与任何候选都不兼容的零散小簇会被排除出本轮自动归类（后续转复核），
    不会被硬塞进形态/颜色不兼容的大类里造成混类。
    """
    cands = list(candidates or [])
    while len(cands) > max_n:
        cands.sort(key=lambda c: (-c["count"], str(c["sig"])))
        small = cands.pop()
        best_i, best_score = None, -1e18
        for i, c in enumerate(cands):
            sc = _compat_score(small, c)
            if sc is not None and sc > best_score:
                best_score, best_i = sc, i
        if best_i is None:
            continue
        target = cands[best_i]
        members_ids = list(dict.fromkeys(list(target["members"]) + list(small["members"])))
        members = [obs_by_id[i] for i in members_ids if i in obs_by_id]
        merged = _make_candidate(members, target["sig"])
        cands[best_i] = merged
    cands.sort(key=lambda c: (-c["count"], str(c["sig"])))
    return cands


def candidate_line(idx, cand):
    """候选组摘要行（供大模型分组命名提示词）。idx 从 1 开始。"""
    bits = []
    for field in ONTOLOGY_FIELDS:
        vals = (cand.get("meta_summary") or {}).get(field) or []
        if vals:
            bits.append("%s=%s" % (field, "/".join(vals)))
    extra = ""
    asp = cand.get("aspect")
    if asp and asp > 0:
        e = _aspect_elongation(asp)
        hint = "偏细长" if e >= 2.5 else "较方正/扁宽" if e <= 1.6 else "中等"
        extra = "；外框长短边比≈%.2f（%s，旋转不影响）" % (e, hint)
    return "- 组%d：样本 %d 个；%s%s" % (idx, int(cand.get("count") or 0),
                                         "；".join(bits) or "属性缺失", extra)


def parse_mixed_groups(obj, n_groups, sample_counts=None):
    """解析模型返回的 mixed_groups：{组下标0based: {异常样例下标0based}}。

    支持 [{"group":1,"outliers":[2]}]、{"1":[2]}、[{"group":1,"sample":2}] 等写法；
    超出 groups/样例数量范围的编号忽略。
    """
    if not isinstance(obj, dict):
        return {}
    raw = obj.get("mixed_groups")
    if raw is None:
        raw = obj.get("outlier_groups")
    if raw is None:
        raw = obj.get("outliers")
    if raw is None:
        return {}
    out = defaultdict(set)

    def add(group, vals):
        try:
            gi = int(str(group).strip()) - 1
        except Exception:
            return
        if gi < 0 or gi >= n_groups:
            return
        if isinstance(vals, (int, float, str)):
            vals = [vals]
        if not isinstance(vals, (list, tuple, set)):
            return
        limit = sample_counts[gi] if sample_counts and gi < len(sample_counts) else None
        for v in vals:
            if isinstance(v, dict):
                v = v.get("sample") or v.get("index") or v.get("id")
            try:
                oi = int(str(v).strip()) - 1
            except Exception:
                continue
            if oi < 0:
                continue
            if limit is not None and oi >= limit:
                continue
            out[gi].add(oi)

    if isinstance(raw, dict):
        for g, vals in raw.items():
            add(g, vals)
    elif isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                continue
            g = item.get("group") or item.get("group_id") or item.get("id")
            if g is None:
                continue
            vals = item.get("outliers")
            if vals is None:
                vals = item.get("samples")
            if vals is None:
                vals = item.get("sample")
            add(g, vals)
    return {gi: sorted(vals) for gi, vals in out.items() if vals}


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