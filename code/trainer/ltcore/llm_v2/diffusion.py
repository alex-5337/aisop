"""扩散算法：在候选轨迹片段图上扩散亲和力，续接轨迹碎片并合并物料类。

节点 = 各类目下的候选轨迹片段（cand_members）；边由旋转平均外观余弦 + 软属性亲和
+ 时空连续性构建（跨类先过材质/形态/结构软兼容，不因单帧「塑料/金属」等模糊属性硬否决）。
做对称归一化图扩散（I + αP + α²P² + …），用扩散相似度：
1) 跨类强连接（外观≥阈值、扩散相似≥阈值、软兼容）→ 合并物料类（如管/杆）；
2) 同最终类内部片段扩散相近 → 合成一条展示轨迹（修复遮挡断轨/碎片）。
结果只影响类别归并与展示轨迹分组，不改变框自身的 kind/属性命名证据。
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from .geometry import _area
from .dictionary import fine_grained_conflict
from .globalmerge import _merge_entries
from .kindmerge import (
    _aspects_compatible,
    _box_aspect,
    _func_group,
    _obs_emb,
    _primary_shape,
    is_nonrigid_form,
    material_cats,
    summarize_meta,
)

DIFF_MAX_GAP_FRAMES = 12     # 片段间允许续接的最大帧间隔
DIFF_EDGE_SIM = 0.78         # 建图边的最低旋转平均外观余弦相似度
DIFF_MERGE_SIM = 0.80        # 跨类合并所需的最低直接外观相似度
DIFF_ALPHA = 0.6             # 扩散衰减系数
DIFF_STEPS = 3               # 扩散步数
DIFF_MERGE_AFFINITY = 0.45   # 跨类合并所需的扩散归一相似度
DIFF_TRACK_AFFINITY = 0.35   # 同最终类内续接轨迹所需的扩散归一相似度
DIFF_MAX_CLASS_GROUP = 4     # 单次扩散合并的物料类数上限

_BUNDLE_WORDS = ("多股", "线束", "线缆束", "成束", "缠绕成束", "盘绕")
_SINGLE_WORDS = ("单根", "单条", "单线", "单芯", "单股")
_CONNECTOR_WORDS = ("带接头", "接头", "插头", "连接头")


def _bigrams(text):
    s = "".join(str(text or "").split())
    return {s[i:i + 2] for i in range(len(s) - 1)} if len(s) >= 2 else set()


def _jac(a, b):
    if not a and not b:
        return 0.5
    if not a or not b:
        return 0.0
    return len(a & b) / float(len(a | b))


def _meta_text(info):
    return " ".join([str(info.get(k) or "") for k in ("name", "desc", "material",
                                                      "form", "structure", "function")])


def _entry_shape(info):
    s = _primary_shape(info.get("form"))
    return s if s != "unknown" else _primary_shape(info.get("name"))


def _entry_nonrigid(info):
    return is_nonrigid_form(info.get("name"), info.get("desc"), info.get("form"),
                            info.get("structure"), info.get("material"))


def _entries_compatible(a, b):
    """跨类软兼容：材质大类无交集才否决（混合/不确定材质不硬否决），形态/单多股/接头冲突否决。"""
    if fine_grained_conflict(a.get("name"), {"structure": a.get("structure")},
                             b.get("name"), {"structure": b.get("structure")}):
        return False
    ca = material_cats(a.get("material"), a.get("name"))
    cb = material_cats(b.get("material"), b.get("name"))
    if ca and cb and not (ca & cb):
        return False
    na, nb = _entry_nonrigid(a), _entry_nonrigid(b)
    if not na and not nb:
        sa, sb = _entry_shape(a), _entry_shape(b)
        if sa != "unknown" and sb != "unknown" and sa != sb:
            return False
        if sa != "strip" and sb != "strip":
            aa, ab = a.get("aspect"), b.get("aspect")
            if aa and ab and not _aspects_compatible(aa, ab):
                return False
    ta, tb = _meta_text(a), _meta_text(b)
    ba = any(w in ta for w in _BUNDLE_WORDS) and not any(w in ta for w in _SINGLE_WORDS)
    bb = any(w in tb for w in _BUNDLE_WORDS) and not any(w in tb for w in _SINGLE_WORDS)
    sa = any(w in ta for w in _SINGLE_WORDS) and not any(w in ta for w in _BUNDLE_WORDS)
    sb = any(w in tb for w in _SINGLE_WORDS) and not any(w in tb for w in _BUNDLE_WORDS)
    if (ba and sb) or (sa and bb):
        return False
    # 接头是结构部件差异：一侧带接头另一侧不带（无论单根/成束/未注明）都不得合并
    ka = any(w in ta for w in _CONNECTOR_WORDS)
    kb = any(w in tb for w in _CONNECTOR_WORDS)
    if ka != kb:
        return False
    fa = _func_group({"function": a.get("function"), "structure": a.get("structure"),
                      "form": a.get("form")})
    fb = _func_group({"function": b.get("function"), "structure": b.get("structure"),
                      "form": b.get("form")})
    if fa != "unknown" and fb != "unknown" and fa != fb:
        return False
    return True


def _attr_affinity(a, b):
    ca = material_cats(a.get("material"), a.get("name"))
    cb = material_cats(b.get("material"), b.get("name"))
    if not ca or not cb:
        mat = 0.5
    elif ca & cb:
        mat = 1.0
    else:
        mat = 0.0
    sa, sb = _entry_shape(a), _entry_shape(b)
    shape = 1.0 if (sa != "unknown" and sa == sb) else 0.5
    txt = _jac(_bigrams(a.get("form", "") + a.get("structure", "")),
               _bigrams(b.get("form", "") + b.get("structure", "")))
    fun = _jac(_bigrams(a.get("function", "")), _bigrams(b.get("function", "")))
    return 0.4 * mat + 0.25 * shape + 0.2 * txt + 0.15 * fun


def _geom_bonus(a, b, obs_by_id):
    if a["first_fi"] < b["first_fi"]:
        early, late = a, b
    else:
        early, late = b, a
    if early["last_box"] is None or late["first_box"] is None:
        return 0.0
    ba, bb = early["last_box"], late["first_box"]
    dx = (ba[0] + ba[2] / 2.0) - (bb[0] + bb[2] / 2.0)
    dy = (ba[1] + ba[3] / 2.0) - (bb[1] + bb[3] / 2.0)
    scale = max(1e-6, ((_area(ba) + _area(bb)) / 2.0) ** 0.5)
    dist = (dx * dx + dy * dy) ** 0.5 / scale
    return max(0.0, 1.0 - dist / 3.0)


def _build_tracklets(entries, obs_by_id):
    out = []
    for ei, e in enumerate(entries):
        meta = dict(e.get("meta") or {})
        groups = [[i for i in (g or []) if i in obs_by_id] for g in (e.get("cand_members") or [])]
        groups = [g for g in groups if g]
        if not groups:
            groups = [[i for i in (e.get("members") or []) if i in obs_by_id]]
        covered = {i for g in groups for i in g}
        rest = [i for i in (e.get("members") or []) if i in obs_by_id and i not in covered]
        if rest:
            groups.append(rest)
        for grp in groups:
            if not grp:
                continue
            ms = [obs_by_id[i] for i in grp if obs_by_id.get(i) is not None]
            if not ms:
                continue
            agg = summarize_meta(ms)
            for field in ("material", "form", "structure", "function"):
                if not meta.get(field):
                    vals = agg.get(field) or []
                    if vals:
                        meta[field] = vals[0][:40]
            info = {
                "name": e.get("name", ""), "desc": e.get("desc", ""),
                "material": str(meta.get("material", "") or ""),
                "form": str(meta.get("form", "") or ""),
                "structure": str(meta.get("structure", "") or ""),
                "function": str(meta.get("function", "") or ""),
            }
            boxes = []
            for o in ms:
                b = o.get("box")
                fi = o.get("fi")
                if b and fi is not None:
                    boxes.append((int(fi), b))
            if not boxes:
                continue
            boxes.sort(key=lambda x: x[0])
            vecs = [_obs_emb(o) for o in ms]
            vecs = [v for v in vecs if v is not None]
            emb = None
            if vecs:
                s = np.sum(vecs, axis=0)
                n = float(np.linalg.norm(s))
                if n > 1e-6:
                    emb = s / n
            area_box = sorted((b for _fi, b in boxes), key=_area)[len(boxes) // 2]
            info["aspect"] = _box_aspect(area_box)
            out.append({
                "entry": ei, "members": [o["id"] for o in ms], "info": info,
                "frames": {fi for fi, _b in boxes},
                "first_fi": boxes[0][0], "last_fi": boxes[-1][0],
                "first_box": boxes[0][1], "last_box": boxes[-1][1],
                "emb": emb,
            })
    return out


def _diffusion_similarity(W):
    n = W.shape[0]
    deg = W.sum(axis=1)
    inv = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0).astype("float32")
    P = W * inv[:, None] * inv[None, :]
    K = np.eye(n, dtype="float32")
    Pk = np.eye(n, dtype="float32")
    for step in range(1, DIFF_STEPS + 1):
        Pk = Pk @ P
        K += (DIFF_ALPHA ** step) * Pk
    d = np.sqrt(np.maximum(np.diag(K), 1e-9))
    return K / (d[:, None] * d[None, :])


def diffusion_merge(entries, obs_by_id, on_log=None):
    """图扩散合并物料与续接展示轨迹；返回 (entries, 合并类数, 连接轨迹数)。"""
    entries = list(entries or [])
    if not entries:
        return entries, 0, 0
    tracklets = _build_tracklets(entries, obs_by_id)
    n = len(tracklets)
    if n == 0:
        return entries, 0, 0
    entry_infos = {tr["entry"]: tr["info"] for tr in tracklets}
    W = np.zeros((n, n), dtype="float32")
    edges = []
    for i in range(n):
        ti = tracklets[i]
        for j in range(i + 1, n):
            tj = tracklets[j]
            if ti["frames"] & tj["frames"]:
                continue
            gap = (tj["first_fi"] - ti["last_fi"]) if ti["last_fi"] < tj["first_fi"] \
                else (ti["first_fi"] - tj["last_fi"])
            if gap > DIFF_MAX_GAP_FRAMES:
                continue
            same_entry = ti["entry"] == tj["entry"]
            if not same_entry and not _entries_compatible(ti["info"], tj["info"]):
                continue
            if ti["emb"] is None or tj["emb"] is None:
                continue
            if ti["emb"].shape != tj["emb"].shape:
                continue
            sim = float(np.dot(ti["emb"], tj["emb"]))
            if sim < DIFF_EDGE_SIM:
                continue
            attr = 1.0 if same_entry else _attr_affinity(ti["info"], tj["info"])
            geom = _geom_bonus(ti, tj, obs_by_id)
            w = max(0.02, sim - DIFF_EDGE_SIM + 0.15) * (0.55 + 0.45 * attr) + 0.08 * geom
            W[i, j] = W[j, i] = w
            edges.append((i, j, sim, same_entry))
    if not edges:
        return entries, 0, 0
    Dsim = _diffusion_similarity(W)

    # 1) 跨类扩散强连接 → 合并物料
    cparent = list(range(len(entries)))
    csize = [1] * len(entries)
    cmembers = {i: [i] for i in range(len(entries))}

    def cfind(x):
        while cparent[x] != x:
            cparent[x] = cparent[cparent[x]]
            x = cparent[x]
        return x

    class_edges = []
    for i, j, sim, same in edges:
        if same or sim < DIFF_MERGE_SIM:
            continue
        if float(Dsim[i, j]) >= DIFF_MERGE_AFFINITY:
            class_edges.append((float(Dsim[i, j]), sim, i, j))
    class_edges.sort(key=lambda x: (-x[0], -x[1], x[2], x[3]))
    merged_classes = 0
    for _ds, _sim, i, j in class_edges:
        ra, rb = cfind(tracklets[i]["entry"]), cfind(tracklets[j]["entry"])
        if ra == rb:
            continue
        if csize[ra] + csize[rb] > DIFF_MAX_CLASS_GROUP:
            continue
        # 防止通过混合材质类链式把两个互不兼容的类串成一组
        bad = False
        for x in cmembers[ra]:
            for y in cmembers[rb]:
                ix, iy = entry_infos.get(x), entry_infos.get(y)
                if ix is not None and iy is not None and not _entries_compatible(ix, iy):
                    bad = True
                    break
            if bad:
                break
        if bad:
            continue
        cparent[rb] = ra
        csize[ra] += csize[rb]
        cmembers[ra].extend(cmembers.pop(rb, []))
        merged_classes += 1

    # 2) 同最终类内部扩散连接 → 续接展示轨迹
    tparent = list(range(n))

    def tfind(x):
        while tparent[x] != x:
            tparent[x] = tparent[tparent[x]]
            x = tparent[x]
        return x

    linked_tracks = 0
    for i, j, _sim, _same in edges:
        if cfind(tracklets[i]["entry"]) != cfind(tracklets[j]["entry"]):
            continue
        if float(Dsim[i, j]) < DIFF_TRACK_AFFINITY:
            continue
        ri, rj = tfind(i), tfind(j)
        if ri != rj:
            tparent[rj] = ri
            linked_tracks += 1

    # 3) 合并条目并重建展示分组
    root_entries = defaultdict(list)
    for ei in range(len(entries)):
        root_entries[cfind(ei)].append(ei)
    root_tracklets = defaultdict(list)
    for ti, tr in enumerate(tracklets):
        root_tracklets[cfind(tr["entry"])].append(ti)
    new_entries = []
    merged_groups = []
    for root, eidxs in root_entries.items():
        if len(eidxs) > 1:
            merged_groups.append("/".join(str(entries[i].get("name", "")) for i in eidxs))
        primary_idx = sorted(eidxs, key=lambda i: (-len(entries[i].get("members") or []), i))[0]
        target = entries[primary_idx]
        for other_idx in eidxs:
            if other_idx != primary_idx:
                _merge_entries(target, entries[other_idx])
        tids = root_tracklets.get(root) or []
        comp = defaultdict(list)
        for ti in tids:
            comp[tfind(ti)].append(ti)
        groups = []
        for tis in comp.values():
            mem = set()
            for ti in tis:
                mem.update(tracklets[ti]["members"])
            if mem:
                groups.append(sorted(mem, key=lambda oid: (
                    (obs_by_id.get(oid) or {}).get("fi", 0), oid)))
        if groups:
            groups.sort(key=lambda g: min((obs_by_id.get(i) or {}).get("fi", 0) for i in g))
            target["cand_members"] = groups
            target["members"] = sorted(set().union(*[set(g) for g in groups]))
        new_entries.append((primary_idx, target))
    new_entries.sort(key=lambda x: x[0])
    out = [e for _idx, e in new_entries]
    if on_log and (merged_classes or linked_tracks):
        names_txt = ("：" + "、".join(merged_groups[:4])) if merged_groups else ""
        on_log("扩散聚类：合并 %d 组物料%s，续接 %d 处轨迹片段"
               % (merged_classes, names_txt, linked_tracks))
    return out, merged_classes, linked_tracks