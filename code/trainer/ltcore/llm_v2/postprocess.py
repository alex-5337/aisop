"""v2 标注结果的质量后处理（确定性、不调用大模型）。

覆盖四项优化：
1. 找框阶段过滤整箱/整场景巨框，并收紧框与框之间的几何关联；
2. 轨迹内跳变拆分、同类轨迹重复/相邻片段归并；
3. 帧内同类重复框去重（含轨迹合并后的重叠成员）；
4. 词典规范化：去掉颜色/印刷字母/标签/胶带缠绕方式等偶发词并合并同类，
   清理多物体复合类与零框类，保持别名和描述可用。
"""
from __future__ import annotations

import copy
import math
import re
from collections import defaultdict
from pathlib import Path

from ..config import ONTOLOGY_KIND_PRESETS
from ..llm import _ahash, _hash_dist, _iou
from .dictionary import _definition_of, build_hierarchy, normalize_kind
from .imaging import _open_image

MAX_SCENE_BOX_AREA = 0.40
SPLIT_AREA_RATIO = 2.2
SPLIT_ASPECT_RATIO = 2.2
DUP_TRACK_IOU = 0.30
DUP_TRACK_CONTAIN = 0.55
TRACK_MERGE_GAP = 8
SAME_FRAME_IOU = 0.50
SAME_FRAME_CONTAIN = 0.80
CROSS_CLASS_IOU = 0.65
MAX_VIEWS_KEEP = 3

_ACCIDENTAL_COLORS = ("红", "橙", "黄", "绿", "青", "蓝", "紫", "白", "黑", "灰", "棕", "褐", "粉")
_PACK_MODIFIERS = ("胶带封装", "胶带封口", "胶带捆扎", "胶带缠绕", "胶带封合",
                   "牛皮纸胶带", "牛皮纸包装", "牛皮纸", "条纹",
                   "密封", "封口", "封合", "封边", "折叠", "揉皱", "压皱", "压扁", "敞口")
_PAPER_MATERIALS = ("牛皮纸", "瓦楞纸", "纸质", "白纸", "黄纸")
_COMPOUND_RE = re.compile(r"(?:内物品|内含物|内部物品|箱内物品|组合场景)")
_PACKAGE_NOUNS = ("包裹", "纸包", "包装包", "包装袋", "纸袋", "软包")
_PACKAGE_LABEL_RE = re.compile(
    r"(?:带)?(?:(?:[A-Za-z0-9]+|叉号|对勾|箭头|字母|数字|文字|图案|二维码|条码)"
    r"(?:字母|数字)?(?:标签|标识|标|贴纸)|标签|标识|贴纸|二维码|条码|叉号|对勾|箭头)")


def _area(box):
    try:
        return max(1e-12, float(box[2]) * float(box[3]))
    except Exception:
        return 1e-12


def _aspect(box):
    try:
        return max(1e-6, float(box[2]) / max(float(box[3]), 1e-6))
    except Exception:
        return 1.0


def _center(box):
    return (float(box[0]) + float(box[2]) / 2.0, float(box[1]) + float(box[3]) / 2.0)


def _overlap_metrics(a, b):
    """返回 (IoU, 交集/较小框面积)。"""
    ax, ay, aw, ah = [float(v) for v in a[:4]]
    bx, by, bw, bh = [float(v) for v in b[:4]]
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0, 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    ua = aw * ah + bw * bh - inter
    iou = inter / ua if ua > 0 else 0.0
    smaller = min(aw * ah, bw * bh)
    return iou, (inter / smaller if smaller > 0 else 0.0)


def filter_scene_boxes(dets, max_area=MAX_SCENE_BOX_AREA):
    """过滤覆盖画面主体区域的整箱/整桌面/整场景误框。"""
    out = []
    for d in dets or []:
        if not isinstance(d, dict):
            continue
        box = d.get("box")
        if not isinstance(box, (list, tuple)) or len(box) < 4:
            continue
        if _area(box) > max_area:
            continue
        out.append(d)
    return out


def _split_members(members, frame_key, area_ratio=SPLIT_AREA_RATIO,
                   aspect_ratio=SPLIT_ASPECT_RATIO):
    ms = sorted([m for m in (members or []) if m.get("box")], key=lambda m: m.get(frame_key))
    if not ms:
        return []
    segs = [[ms[0]]]
    for prev, cur in zip(ms, ms[1:]):
        a1, a2 = _area(prev["box"]), _area(cur["box"])
        r1, r2 = _aspect(prev["box"]), _aspect(cur["box"])
        jump = (max(a1, a2) / max(min(a1, a2), 1e-12) >= area_ratio
                or max(r1, r2) / max(min(r1, r2), 1e-12) >= aspect_ratio)
        if jump:
            segs.append([cur])
        else:
            segs[-1].append(cur)
    return segs


def split_tracks_on_jumps(tracks, area_ratio=SPLIT_AREA_RATIO,
                          aspect_ratio=SPLIT_ASPECT_RATIO):
    """几何短轨按面积/宽高比突变拆开，避免把相邻的不同物体串成一条轨迹。"""
    tracks = list(tracks or [])
    next_uid = max((int(t.get("uid", -1)) for t in tracks), default=-1) + 1
    out = []
    for tr in tracks:
        segs = _split_members(tr.get("members") or [], "fi", area_ratio, aspect_ratio)
        if len(segs) <= 1:
            out.append(tr)
            continue
        for seg in segs:
            nt = copy.deepcopy(tr)
            nt["members"] = seg
            nt["uid"] = next_uid
            next_uid += 1
            nt["start"] = seg[0].get("fi", 0)
            nt["end"] = seg[-1].get("fi", 0)
            nt["last_t"] = nt["end"]
            nt["last_box"] = list(seg[-1]["box"])
            nt["links"] = []
            out.append(nt)
    return out


def canonical_class_name(name):
    """规范类名：只剥离颜色、胶带/牛皮纸等缠绕修饰等偶然词。

    标签/标识承载内容（字母/数字/二维码/条码，含物料表面「带U标识」类标记）
    与左向/右向手性词是本质区分特征，原样保留，不得剥离。
    """
    n = str(name or "").strip()
    if not n:
        return n
    orig = n
    for c in _ACCIDENTAL_COLORS:
        if n.startswith(c) and len(n) > len(c) + 1:
            idx = len(c) + (1 if n[len(c):len(c) + 1] == "色" else 0)
            rest = n[idx:]
            if len(rest) >= 2:
                n = rest
            break
    base = n
    for tok in _PACK_MODIFIERS:
        n = n.replace(tok, "")
    n = n.strip()
    if len(n) < 2:
        # 整串修饰词剥完过短时，只剥一个修饰词，保留核心品类词（如 牛皮纸胶带封口包装 → 牛皮纸包装）
        for tok in _PACK_MODIFIERS:
            if tok not in base:
                continue
            cand = base.replace(tok, "").strip()
            if len(cand) >= 2:
                n = cand
                break
    if len(n) < 2:
        # 材质前缀 + 单字品类词（如 牛皮纸包）→ 保留「纸+品类」的简洁名（纸包）
        for mat in _PAPER_MATERIALS:
            if base.startswith(mat) and len(base) > len(mat):
                rest = base[len(mat):].strip()
                cand = ("纸" + rest) if len(rest) == 1 else rest
                if len(cand) >= 2:
                    n = cand
                break
    # 软包装物表面的标签/数字/符号只是附属标记：剥掉标识片段，保留材质/形态区分
    if any(w in n for w in _PACKAGE_NOUNS) or n.endswith(("包", "袋")):
        cleaned = _PACKAGE_LABEL_RE.sub("", n).strip("的-_ ")
        if cleaned.startswith("带") and len(cleaned) > 2:
            cleaned = cleaned[1:]
        if cleaned != n:
            if len(cleaned) < 2:
                return "包装袋" if "袋" in n else "包裹"
            return cleaned
    return n if len(n) >= 2 else orig


def is_compound_class_name(name):
    return bool(_COMPOUND_RE.search(str(name or "")))


def _desc_rank(s):
    s = str(s or "").strip()
    if not s:
        return (-2, 0)
    bad = s.startswith("标签：") or s in ("标签", "无", "未知")
    return (0 if bad else 1, len(s))


def _build_class_map(old_names, protected_names):
    protected = [str(x).strip() for x in (protected_names or []) if str(x).strip()]
    protected_keys = {}
    for p in protected:
        protected_keys[p] = p
        protected_keys[canonical_class_name(p)] = p
    name_map = {}
    targets = []
    compound = []
    for n in old_names:
        if n in protected:
            t = n
        else:
            if is_compound_class_name(n):
                t = None
                compound.append(n)
            else:
                t = protected_keys.get(canonical_class_name(n), canonical_class_name(n))
        name_map[n] = t
        if t and t not in targets:
            targets.append(t)
    # 保护类即使不在旧 names 中也不动（由调用方保证 existing 已在前）
    return name_map, targets, compound


def _rebuild_class_meta(res, old_names, name_map, targets, protected_names, kinds):
    old_desc = dict(res.get("desc") or {})
    old_meta = dict(res.get("meta") or {})
    old_aliases = dict(res.get("aliases") or {})
    old_refs = dict(res.get("refs") or {})
    old_dict = [d for d in (res.get("dictionary") or []) if isinstance(d, dict)]
    protected = set(protected_names or [])
    old_def_by_name = {str(d.get("name") or ""): d for d in old_dict if d.get("name")}

    new_desc, new_meta, new_defs, new_refs = {}, {}, [], {}
    target_set = set(targets)
    for t in targets:
        members = [n for n in old_names if name_map.get(n) == t]
        # 描述：保护类保留原文；否则选“非标签残留 + 最长”的描述
        if t in protected and old_desc.get(t):
            desc = str(old_desc.get(t) or "")
        else:
            cands = [str(old_desc.get(n) or "") for n in members if old_desc.get(n)]
            desc = max(cands, key=_desc_rank) if cands else ""
        # 元数据：优先目标同名，再用组内补充，最后规范 kind
        meta = {}
        order_names = ([t] + members) if t in old_names else members
        for n in order_names:
            m = old_meta.get(n) or {}
            if not isinstance(m, dict):
                continue
            if not meta:
                meta = dict(m)
            else:
                for k, v in m.items():
                    if v and not meta.get(k):
                        meta[k] = v
        meta["kind"] = normalize_kind(meta.get("kind", ""), t, kinds)
        if not str(desc or "").strip():
            desc = _definition_of("", meta)
        new_desc[t] = desc
        new_meta[t] = meta
        # 词典定义
        defs = [old_def_by_name[n] for n in members if n in old_def_by_name]
        defs_text = [str(d.get("definition") or "") for d in defs]
        definition = max(defs_text, key=_desc_rank) if defs_text else ""
        if _desc_rank(definition)[0] < 0:
            definition = _definition_of(desc, meta)
        aliases = []
        for d in defs:
            for a in (d.get("aliases") or []):
                a = str(a).strip()
                if a and a not in aliases:
                    aliases.append(a)
        for n in members:
            if n != t and n not in aliases:
                aliases.append(n)
        conflicting = max((str(d.get("confusing") or "") for d in defs), key=len, default="")
        new_defs.append({"name": t, "definition": definition[:1000],
                         "aliases": aliases, "confusing": conflicting[:500]})
        # 参考图
        ref = old_refs.get(t)
        if not ref:
            ref = next((old_refs.get(n) for n in members if old_refs.get(n)), None)
        if ref:
            new_refs[t] = ref

    new_aliases = {}
    for a, c in old_aliases.items():
        a = str(a).strip()
        c = str(c).strip()
        if not a or a in target_set:
            continue
        nc = name_map.get(c, c)
        if nc in target_set:
            new_aliases[a] = nc
    for old, new in name_map.items():
        if new and old != new and old not in target_set:
            new_aliases[old] = new
    return new_desc, new_meta, new_defs, new_aliases, new_refs


def _track_quality(tr):
    members = tr.get("members") or []
    high = sum(1 for m in members if str(m.get("confidence") or "high").lower() == "high")
    return (len(members), high)


def _crop_hash(tr, project_root):
    if project_root is None:
        return None
    for v in (tr.get("views") or []):
        cp = v.get("crop")
        if not cp:
            continue
        try:
            im = _open_image(Path(project_root) / cp)
        except Exception:
            im = None
        if im is not None:
            try:
                return _ahash(im)
            except Exception:
                return None
    return None


def _tracks_match(a, b, frame_index, project_root, max_gap=TRACK_MERGE_GAP):
    fa = {m.get("frame"): m.get("box") for m in (a.get("members") or []) if m.get("box")}
    fb = {m.get("frame"): m.get("box") for m in (b.get("members") or []) if m.get("box")}
    if not fa or not fb:
        return False
    shared = [f for f in fa if f in fb]
    if shared:
        min_len = min(len(fa), len(fb))
        if len(shared) < min(2, min_len) or len(shared) < 2:
            return False
        good = 0
        for f in shared:
            iou, contain = _overlap_metrics(fa[f], fb[f])
            if iou >= DUP_TRACK_IOU or contain >= DUP_TRACK_CONTAIN:
                good += 1
        return good >= max(1, int(math.ceil(0.5 * min_len))) and good >= 1
    # 时间不重叠：只合并中间仅隔少量帧、位置/尺度连续且外观一致的片段
    def idx_of(f):
        return frame_index.get(f)
    ia = [idx_of(f) for f in fa if idx_of(f) is not None]
    ib = [idx_of(f) for f in fb if idx_of(f) is not None]
    if not ia or not ib:
        return False
    if min(ia) <= max(ib):
        early, late = fa, fb
        early_end, late_start = max(ia), min(ib)
    else:
        early, late = fb, fa
        early_end, late_start = max(ib), min(ia)
    gap = late_start - early_end
    if gap < 1 or gap > max_gap:
        return False
    e_key = max(early, key=lambda f: idx_of(f))
    l_key = min(late, key=lambda f: idx_of(f))
    eb, lb = early[e_key], late[l_key]
    a1, a2 = _area(eb), _area(lb)
    if max(a1, a2) / max(min(a1, a2), 1e-12) > 2.0:
        return False
    if max(_aspect(eb), _aspect(lb)) / max(min(_aspect(eb), _aspect(lb)), 1e-12) > 2.2:
        return False
    c1, c2 = _center(eb), _center(lb)
    d = math.hypot(c1[0] - c2[0], c1[1] - c2[1])
    scale = max(math.sqrt(a1), math.sqrt(a2), 1e-6)
    if d / scale > 0.9 and _iou(eb, lb) < 0.05:
        return False
    h1, h2 = _crop_hash(a, project_root), _crop_hash(b, project_root)
    if h1 is not None and h2 is not None and _hash_dist(h1, h2) > 10:
        return False
    return True


def _merge_track_into(rep, other):
    members = (rep.get("members") or []) + (other.get("members") or [])
    members.sort(key=lambda m: str(m.get("frame") or ""))
    rep["members"] = members
    views = list(rep.get("views") or [])
    seen = {v.get("frame") for v in views if isinstance(v, dict)}
    for v in (other.get("views") or []):
        if len(views) >= MAX_VIEWS_KEEP:
            break
        if not isinstance(v, dict) or v.get("frame") in seen:
            continue
        views.append(v)
        seen.add(v.get("frame"))
    rep["views"] = views
    reasons = list(rep.get("review") or [])
    for r in (other.get("review") or []):
        if r not in reasons:
            reasons.append(r)
    rep["review"] = reasons
    links = list(rep.get("links") or [])
    for l in (other.get("links") or []):
        if l not in links:
            links.append(l)
    rep["links"] = links


def _consolidate_tracks(tracks, frame_index, project_root):
    tracks = list(tracks or [])
    for tr in tracks:
        if tr.get("members"):
            tr["members"] = sorted(tr["members"], key=lambda m: str(m.get("frame") or ""))
    total_before = len(tracks)
    by_class = defaultdict(list)
    for tr in tracks:
        if tr.get("class") and tr.get("members"):
            by_class[tr["class"]].append(tr)
    removed = set()
    merged_count = 0
    for cls, lst in by_class.items():
        lst.sort(key=_track_quality, reverse=True)
        reps = []
        for tr in lst:
            rep = next((r for r in reps if _tracks_match(r, tr, frame_index, project_root)), None)
            if rep is not None:
                _merge_track_into(rep, tr)
                removed.add(id(tr))
                merged_count += 1
            else:
                reps.append(tr)
    tracks = [t for t in tracks if id(t) not in removed and t.get("members")]
    return tracks, merged_count, total_before


def _dedupe_frame_tracks(tracks, iou_thr=SAME_FRAME_IOU, contain_thr=SAME_FRAME_CONTAIN):
    """同帧同类重叠框去重（含合并后同一轨迹里的重复成员）。返回 (tracks, dropped_boxes)。"""
    by_frame = defaultdict(list)
    for tr in tracks:
        cls = tr.get("class")
        if not cls:
            continue
        for m in (tr.get("members") or []):
            box = m.get("box")
            if isinstance(box, (list, tuple)) and len(box) >= 4:
                by_frame[m.get("frame")].append((tr, m, box))
    drop_members = set()
    for frame, items in by_frame.items():
        by_cls = defaultdict(list)
        for tr, m, box in items:
            by_cls[tr.get("class")].append((tr, m, box))
        for cls, lst in by_cls.items():
            if len(lst) < 2:
                continue
            lst.sort(key=lambda it: (_track_quality(it[0])[0],
                                     str(it[1].get("confidence") or "high").lower() == "high",
                                     _area(it[2])), reverse=True)
            kept = []
            for tr, m, box in lst:
                dup = False
                for _ktr, _km, kbox in kept:
                    iou, contain = _overlap_metrics(box, kbox)
                    if iou >= iou_thr or contain >= contain_thr:
                        dup = True
                        break
                if dup:
                    drop_members.add(id(m))
                else:
                    kept.append((tr, m, box))
    dropped = 0
    out = []
    for tr in tracks:
        ms = []
        for m in (tr.get("members") or []):
            if id(m) in drop_members:
                dropped += 1
            else:
                ms.append(m)
        if ms:
            tr["members"] = ms
            out.append(tr)
    return out, dropped


def _flag_cross_class(tracks, iou_thr=CROSS_CLASS_IOU):
    """跨类高度重叠不直接删框，记到轨迹复核里交由人工/参考图确认。"""
    by_frame = defaultdict(list)
    for tr in tracks:
        cls = tr.get("class")
        if not cls:
            continue
        for m in (tr.get("members") or []):
            by_frame[m.get("frame")].append((tr, m, cls, m.get("box")))
    pairs = 0
    reasons = defaultdict(list)
    for frame, items in by_frame.items():
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                t1, _m1, c1, b1 = items[i]
                t2, _m2, c2, b2 = items[j]
                if t1 is t2 or c1 == c2:
                    continue
                iou, _contain = _overlap_metrics(b1, b2)
                if iou >= iou_thr:
                    pairs += 1
                    r1 = "同帧与%s框重叠" % c2
                    r2 = "同帧与%s框重叠" % c1
                    if r1 not in reasons[t1.get("track_id")]:
                        reasons[t1.get("track_id")].append(r1)
                    if r2 not in reasons[t2.get("track_id")]:
                        reasons[t2.get("track_id")].append(r2)
    for tr in tracks:
        for r in reasons.get(tr.get("track_id"), []):
            if r not in tr.setdefault("review", []):
                tr["review"].append(r)
    return pairs


def postprocess_v2_result(result, project_root=None, protected_names=None,
                          max_scene_area=MAX_SCENE_BOX_AREA):
    """对 annotate_v2 返回结构做确定性清洗，返回清洗后的新字典。"""
    res = copy.deepcopy(result or {})
    old_names = [str(x).strip() for x in (res.get("names") or []) if str(x).strip()]
    protected = [str(x).strip() for x in (protected_names or []) if str(x).strip()]
    kinds = list(res.get("kinds") or ONTOLOGY_KIND_PRESETS)
    old_frames = dict(res.get("frames") or {})
    frame_index = {str(k): i for i, k in enumerate(old_frames.keys())}
    tracks = list(res.get("tracks") or [])
    if not frame_index:
        # 兜底：从轨迹成员收集帧序
        seen = []
        for tr in tracks:
            for m in tr.get("members") or []:
                f = m.get("frame")
                if f and f not in seen:
                    seen.append(f)
        frame_index = {f: i for i, f in enumerate(seen)}

    # --- 0) 结果里若还有轨迹内面积/宽高比跳变，拆分 ---
    next_id = max([int(t.get("track_id") or 0) for t in tracks], default=0) + 1
    split_count = 0
    split_tracks = []
    for tr in tracks:
        cls = tr.get("class")
        segs = _split_members(tr.get("members") or [], "frame") if cls else []
        if len(segs) <= 1:
            split_tracks.append(tr)
            continue
        split_count += len(segs) - 1
        for i, seg in enumerate(segs):
            nt = copy.deepcopy(tr)
            nt["members"] = seg
            if i > 0:
                nt["track_id"] = next_id
                next_id += 1
                rs = list(nt.get("review") or [])
                if "轨迹跳变已自动拆分" not in rs:
                    rs.append("轨迹跳变已自动拆分")
                nt["review"] = rs
            frames_set = {m.get("frame") for m in seg}
            nt["views"] = [v for v in (tr.get("views") or []) if v.get("frame") in frames_set][:MAX_VIEWS_KEEP]
            split_tracks.append(nt)
    tracks = split_tracks

    # --- 1) 词典规范化 + 合并 + 删除多物体复合类 ---
    name_map, targets, _compound_old = _build_class_map(old_names, protected)
    new_desc, new_meta, new_defs, new_aliases, new_refs = _rebuild_class_meta(
        res, old_names, name_map, targets, protected, kinds)
    compound_tracks = 0
    for tr in tracks:
        c = tr.get("class")
        if not c:
            continue
        t = name_map.get(c, c)
        if t is None:
            tr["class"] = None
            compound_tracks += 1
            rs = list(tr.get("review") or [])
            if "多物体复合类已移除，需重新标注" not in rs:
                rs.append("多物体复合类已移除，需重新标注")
            tr["review"] = rs
        elif t != c:
            tr["class"] = t

    # --- 2) 同类轨迹合并（重叠重复轨迹 + 相邻碎片轨迹） ---
    tracks, merged_tracks, _before_tracks = _consolidate_tracks(tracks, frame_index, project_root)

    # --- 3) 帧内同类重复框去重 ---
    tracks, dropped_boxes = _dedupe_frame_tracks(tracks)

    # --- 4) 跨类高度重叠记复核（不直接删框） ---
    cross_pairs = _flag_cross_class(tracks)

    # --- 5) 剪掉未使用的自动类（保护既有类） ---
    used = {tr.get("class") for tr in tracks if tr.get("class") and tr.get("members")}
    final_names = [n for n in targets if n in used or n in protected]
    for tr in tracks:
        c = tr.get("class")
        if c and c not in final_names:
            final_names.append(c)
            used.add(c)
    pruned = [n for n in targets if n not in final_names]
    final_set = set(final_names)
    res["names"] = final_names
    res["desc"] = {n: new_desc.get(n, "") for n in final_names}
    res["meta"] = {n: new_meta.get(n, {}) for n in final_names if new_meta.get(n)}
    res["refs"] = {n: new_refs[n] for n in final_names if n in new_refs}
    res["aliases"] = {a: c for a, c in new_aliases.items() if c in final_set and a not in final_set}
    def_by_name = {d["name"]: d for d in new_defs}
    res["dictionary"] = [def_by_name.get(n, {"name": n, "definition": _definition_of(
        res["desc"].get(n, ""), res["meta"].get(n)), "aliases": [], "confusing": ""})
        for n in final_names]

    # --- 6) 重建 frames ---
    frames = {k: [] for k in old_frames.keys()}
    for tr in tracks:
        cls = tr.get("class")
        if not cls or cls not in final_set:
            continue
        for m in (tr.get("members") or []):
            f = m.get("frame")
            box = m.get("box")
            if not f or not isinstance(box, (list, tuple)) or len(box) < 4:
                continue
            if f not in frames:
                frames[f] = []
            frames[f].append([cls, float(box[0]), float(box[1]), float(box[2]), float(box[3])])
    res["frames"] = frames
    res["tracks"] = tracks

    # --- 7) 重建 review（轨迹原因 + 本体问题 + 失败帧） ---
    old_review = list(res.get("review") or [])
    review_out = []
    for r in old_review:
        if isinstance(r, dict) and r.get("kind") == "failed_frame":
            review_out.append(r)
    onto_map = {}
    for r in old_review:
        if not isinstance(r, dict) or r.get("kind") != "ontology":
            continue
        nm = name_map.get(r.get("name"), r.get("name"))
        if not nm or nm not in final_set:
            continue
        entry = onto_map.setdefault(nm, {"track_id": None, "kind": "ontology", "name": nm,
                                         "reasons": [], "views": []})
        for reason in (r.get("reasons") or []):
            if reason not in entry["reasons"]:
                entry["reasons"].append(reason)
    review_out.extend(onto_map.values())
    for tr in tracks:
        reasons = list(dict.fromkeys(tr.get("review") or []))
        if not reasons:
            continue
        kind = "unusable" if (not tr.get("class") and "描述判定为非标注目标" in reasons) else "track"
        review_out.append({"track_id": tr.get("track_id"), "kind": kind, "reasons": reasons,
                           "views": tr.get("views", [])})
    res["review"] = review_out

    # --- 8) 层级与统计 ---
    res["hierarchy"] = build_hierarchy(final_names, res["meta"], kinds)
    stats = dict(res.get("stats") or {})
    stats.update({
        "tracks": len(tracks),
        "classes": len(final_names),
        "unresolved": sum(1 for tr in tracks if not tr.get("class")),
        "review": len(review_out),
        "split_tracks": split_count,
        "merged_tracks": merged_tracks,
        "dropped_duplicate_boxes": dropped_boxes,
        "dropped_compound_tracks": compound_tracks,
        "pruned_classes": len(pruned),
        "cross_class_conflicts": cross_pairs,
    })
    res["stats"] = stats
    return res