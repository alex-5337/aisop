"""跨帧实例聚合与类别一致性校正。

两级关联：
1. 短段关联：同一视频源内相邻帧按几何连续性（IoU/尺度/位移）+ 外观感知哈希相近
   做 1:1 匹配，形成初始片段；
2. 片段重连：手遮挡/漏检会把同一物体切成多段。对时间不重叠的片段，用多张清晰
   裁剪的 ReID 外观原型（复用 ltcore.llm.tracking 的 YouTu ReID 模型）余弦相似度
   做续接，要求尺寸/长宽比兼容、相似度达标且明显高于次佳（互最佳 + margin），
   合并后更新原型再迭代；模型不可用时自动退回仅短段关联。

实例关联结果用于候选多视图聚合（轨迹优先命名的视图集合）与最终类别一致性校正
（同实例多框归类冲突时并入主导类或转复核）；品类 kind 与类名判定仍只依据每个框
自身的视图与属性（见 AGENTS.md 第 4.5 条）。
"""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from .dictionary import fine_grained_conflict
from .geometry import _area, _geom_score, _hungarian_pairs, _predict_box
from .imaging import _obs_crop_im
from .kindmerge import _box_aspect, _hash_dist_safe
from .recheck import _apply_member_changes

ENTITY_MAX_GAP_FRAMES = 2       # 短段关联允许跨过的最大帧间隔
ENTITY_MIN_GEOM_SCORE = 0.25    # 几何匹配最低分，低于该值不视为同实例
ENTITY_HASH_MAX_DIST = 64       # 外观感知哈希距离上限（放宽轻微模糊/位移造成的哈希漂移）
ENTITY_MIN_FRAMES = 3           # 触发一致性校正所需的最少实例成员帧数
ENTITY_DOMINANT_SHARE = 0.7     # 主导类别占比达到该值才把少数框并入主导类
ENTITY_CONFLICT_MIN_MEMBERS = 3  # 无主导类且成员数达到该值时整实例转复核

REID_MIN_SIM = 0.85             # 片段重连的 ReID 外观余弦相似度下限（实测 0.75 冲突增多，0.85 更稳）
REID_SCORE_MARGIN = 0.08        # 最佳与次佳候选片段得分的最小差距，避免串号
REID_SHAPE_AREA_MAX = 2.0       # 片段间框面积比上限
REID_SHAPE_ASPECT_MAX = 1.8     # 片段间框长宽比差异上限
REID_MAX_VIEWS = 3              # 每个片段取多少张清晰裁剪提取外观原型
REID_LONG_GAP = 4               # 超过该帧间隔视为长间隔：位置不要求重合，只做加分
REID_GEOM_BONUS = 0.2           # 短间隔位置连续性的加分权重
REID_MAX_ROUNDS = 3             # 合并后更新原型再迭代的最大轮数
SINGLETON_ATTACH_SIM = 0.78     # 单帧碎片并入多帧轨迹的外观相似度下限（仅单框→轨迹）
SINGLETON_ATTACH_MARGIN = 0.05  # 最佳与次佳轨迹相似度差距不足则保守不并
REID_OCCLUSION_MAX_GAP = 8      # 遮挡断轨允许的最大帧间隔
REID_OCCLUSION_MIN_SIM = 0.76   # 遮挡重连的外观下限（比常规 0.85 宽松，需配合几何位置校验）
REID_OCCLUSION_AREA_MAX = 3.2   # 遮挡后局部可见导致的框面积变化上限
REID_OCCLUSION_ASPECT_MAX = 2.8  # 遮挡后局部可见导致的框长宽比变化上限
REID_OCCLUSION_MIN_GEOM = 0.10  # 遮挡重连的最低几何连续性分


def _source_key(obs):
    f = str(obs.get("frame") or "")
    return f.rsplit("/", 1)[0] if "/" in f else ""


def _build_tracklets(obs, max_gap, min_score, hash_max_dist):
    """短段关联：同视频源相邻帧几何连续且外观哈希相近才 1:1 配对。"""
    by_source = defaultdict(lambda: defaultdict(list))
    for o in obs:
        if not o.get("box") or o.get("hash") is None:
            continue
        by_source[_source_key(o)][o.get("fi")].append(o)
    tracklets = []
    for src, frames_map in by_source.items():
        tracks = []

        def _new_track(o, fi):
            tr = {"source": src, "first_t": fi, "first_box": list(o["box"]),
                  "last_t": fi, "last_box": list(o["box"]), "vel": (0.0, 0.0),
                  "hash": o.get("hash"), "members": [o["id"]]}
            tracks.append(tr)
            return tr

        for fi in sorted(frames_map):
            frame_obs = frames_map[fi]
            cand_idx = [i for i, tr in enumerate(tracks)
                        if 0 < fi - tr["last_t"] <= max_gap]
            scores = [[0.0] * len(frame_obs) for _ in cand_idx]
            for ii, ti in enumerate(cand_idx):
                tr = tracks[ti]
                pred = _predict_box(tr, fi)
                for j, o in enumerate(frame_obs):
                    if _hash_dist_safe(tr.get("hash"), o.get("hash")) > hash_max_dist:
                        continue
                    s = _geom_score(pred, o["box"])
                    if s is not None and s >= min_score:
                        scores[ii][j] = s
            pairs = _hungarian_pairs(scores)
            # 几何歧义：该轨迹有另一个分数接近的候选框 → 此次不配，各自成轨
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
                o = frame_obs[j]
                dt = fi - tr["last_t"]
                if dt > 0:
                    old = tr["last_box"]
                    oc = (old[0] + old[2] / 2.0, old[1] + old[3] / 2.0)
                    nc = (o["box"][0] + o["box"][2] / 2.0, o["box"][1] + o["box"][3] / 2.0)
                    vx = (nc[0] - oc[0]) / dt
                    vy = (nc[1] - oc[1]) / dt
                    tr["vel"] = (0.5 * tr["vel"][0] + 0.5 * vx, 0.5 * tr["vel"][1] + 0.5 * vy)
                tr["members"].append(o["id"])
                tr["last_t"] = fi
                tr["last_box"] = list(o["box"])
                tr["hash"] = o.get("hash")
                matched_j.add(j)
            for j, o in enumerate(frame_obs):
                if j not in matched_j:
                    _new_track(o, fi)
        tracklets.extend(tracks)
    return tracklets


def _default_reid_embed_fn(obs, project_root=None, img_cache=None):
    """默认外观特征函数：复用 YouTu ReID 模型给裁剪图算单位向量。

    合成数据/无图像字段时直接返回 None（不加载模型）；模型缺失或加载失败也返回 None，
    调用方自动退回仅短段关联。
    """
    if not any(o.get("frame_path") or (project_root is not None and o.get("crop"))
               for o in obs):
        return None
    try:
        from ..llm.tracking import _reid_embed, _reid_session
        sess = _reid_session()
    except Exception:
        return None
    if sess is None:
        return None

    def _embed(o):
        try:
            im = _obs_crop_im(o, img_cache, project_root)
            if im is None:
                return None
            # 裁剪图本身已含 5% 留边，这里不再二次扩边
            return _reid_embed(im, [0.0, 0.0, 1.0, 1.0], sess, pad=0.0)
        except Exception:
            return None
    return _embed


def _member_sort_key(obs_map):
    def _key(oid):
        o = obs_map.get(oid) or {}
        return (o.get("fi", 0), o.get("id", oid))
    return _key


def _segment_shape(members, obs_map):
    boxes = [obs_map[i].get("box") for i in members
             if i in obs_map and obs_map[i].get("box")]
    if not boxes:
        return None, None
    areas = sorted(_area(b) for b in boxes)
    asps = sorted(_box_aspect(b) for b in boxes)
    return areas[len(areas) // 2], asps[len(asps) // 2]


def _segment_embedding(members, obs_map, embed_fn):
    """片段外观原型：取清晰度/面积最好的若干张裁剪，返回均值原型与多视图向量列表。"""
    objs = [obs_map[i] for i in members if i in obs_map]
    objs.sort(key=lambda o: (str(o.get("confidence") or "high").lower() == "high",
                             float(o.get("sharp") or 0.0),
                             _area(o.get("box") or [0, 0, 1, 1])), reverse=True)
    parts = []
    for o in objs[:REID_MAX_VIEWS]:
        try:
            v = embed_fn(o)
        except Exception:
            v = None
        if v is None:
            continue
        a = np.asarray(v, dtype="float32").reshape(-1)
        nrm = float(np.linalg.norm(a))
        if a.size == 0 or nrm <= 1e-6:
            continue
        parts.append(a / nrm)
    if not parts:
        return None, None, []
    s = np.sum(parts, axis=0)
    nrm = float(np.linalg.norm(s))
    if nrm <= 1e-6:
        return None, None, []
    return s, s / nrm, parts


def _shape_compatible_occluded(a, b):
    """遮挡后局部可见的宽松形状校验：面积/长宽比允许更大变化。"""
    if not a.get("area") or not b.get("area"):
        return False
    area_ratio = max(a["area"], b["area"]) / max(min(a["area"], b["area"]), 1e-12)
    if area_ratio > REID_OCCLUSION_AREA_MAX:
        return False
    asp_a = max(float(a.get("aspect") or 1.0), 1e-6)
    asp_b = max(float(b.get("aspect") or 1.0), 1e-6)
    return max(asp_a, asp_b) / min(asp_a, asp_b) <= REID_OCCLUSION_ASPECT_MAX


def _shape_compatible(a, b):
    if not a.get("area") or not b.get("area"):
        return False
    area_ratio = max(a["area"], b["area"]) / max(min(a["area"], b["area"]), 1e-12)
    if area_ratio > REID_SHAPE_AREA_MAX:
        return False
    asp_a = max(float(a.get("aspect") or 1.0), 1e-6)
    asp_b = max(float(b.get("aspect") or 1.0), 1e-6)
    return max(asp_a, asp_b) / min(asp_a, asp_b) <= REID_SHAPE_ASPECT_MAX


def _short_gap_geom(early, late):
    """短间隔位置连续性得分（0~1）；长间隔不参与判断。"""
    tr = {"last_box": early["last_box"], "last_t": early["last_t"],
          "vel": early.get("vel", (0.0, 0.0))}
    pred = _predict_box(tr, late["first_t"])
    s = _geom_score(pred, late["first_box"])
    if s is None:
        return 0.0
    return max(0.0, min(1.0, float(s)))


def _build_segment(tr, obs_map, embed_fn):
    emb_sum, emb, emb_list = _segment_embedding(tr["members"], obs_map, embed_fn)
    area, aspect = _segment_shape(tr["members"], obs_map)
    members = sorted(tr["members"], key=_member_sort_key(obs_map))
    return {"source": tr["source"], "members": members,
            "first_t": tr["first_t"], "first_box": list(tr["first_box"]),
            "last_t": tr["last_t"], "last_box": list(tr["last_box"]),
            "vel": tr.get("vel", (0.0, 0.0)),
            "emb_sum": emb_sum, "emb": emb, "emb_list": list(emb_list),
            "area": area, "aspect": aspect}


def _merge_segments(a, b, obs_map):
    early, late = (a, b) if a["first_t"] <= b["first_t"] else (b, a)
    members = sorted(list(a["members"]) + list(b["members"]), key=_member_sort_key(obs_map))
    emb_sum = emb = None
    if a.get("emb_sum") is not None and b.get("emb_sum") is not None:
        s = a["emb_sum"] + b["emb_sum"]
        nrm = float(np.linalg.norm(s))
        if nrm > 1e-6:
            emb_sum = s
            emb = s / nrm
    area, aspect = _segment_shape(members, obs_map)
    emb_list = (list(a.get("emb_list") or []) + list(b.get("emb_list") or []))[-6:]
    return {"source": a["source"], "members": members,
            "first_t": early["first_t"], "first_box": list(early["first_box"]),
            "last_t": late["last_t"], "last_box": list(late["last_box"]),
            "vel": late.get("vel", (0.0, 0.0)),
            "emb_sum": emb_sum, "emb": emb, "emb_list": emb_list,
            "area": area, "aspect": aspect}


def _stitch_fragments(tracklets, obs_map, embed_fn):
    """片段重连：外观原型相似 + 形状兼容 + 时间不重叠，互最佳且带 margin 才合并。"""
    segments = [_build_segment(tr, obs_map, embed_fn) for tr in tracklets]
    links = 0
    for _round in range(REID_MAX_ROUNDS):
        edges = []
        n = len(segments)
        for i in range(n):
            a = segments[i]
            if a.get("emb") is None:
                continue
            for j in range(i + 1, n):
                b = segments[j]
                if b.get("emb") is None or a["source"] != b["source"]:
                    continue
                # 时间不重叠且不交错；同帧共存的两个框必是不同实例，禁止合并
                if a["last_t"] < b["first_t"]:
                    early, late = a, b
                elif b["last_t"] < a["first_t"]:
                    early, late = b, a
                else:
                    continue
                if a["emb"].shape != b["emb"].shape:
                    continue
                gap = late["first_t"] - early["last_t"]
                shape_ok = _shape_compatible(a, b)
                shape_occl = shape_ok or (gap <= REID_OCCLUSION_MAX_GAP
                                          and _shape_compatible_occluded(a, b))
                ea_list = a.get("emb_list") or [a["emb"]]
                eb_list = b.get("emb_list") or [b["emb"]]
                sim_mean = float(np.dot(a["emb"], b["emb"]))
                sim_max = sim_mean
                for va in ea_list:
                    for vb in eb_list:
                        d = float(np.dot(va, vb))
                        if d > sim_max:
                            sim_max = d
                # 均值原型稳、最佳视图对能抗遮挡/局部污染
                sim = 0.5 * sim_mean + 0.5 * sim_max
                geom = _short_gap_geom(early, late) if gap <= REID_OCCLUSION_MAX_GAP else 0.0
                if sim >= REID_MIN_SIM and shape_ok:
                    score = sim + (REID_GEOM_BONUS * geom if gap <= REID_LONG_GAP else 0.0)
                elif (gap <= REID_OCCLUSION_MAX_GAP and sim >= REID_OCCLUSION_MIN_SIM
                      and shape_occl):
                    # 遮挡断轨：外观略降 + 局部可见导致形状变化，需几何位置仍连续
                    if geom < REID_OCCLUSION_MIN_GEOM:
                        c1 = (early["last_box"][0] + early["last_box"][2] / 2.0,
                              early["last_box"][1] + early["last_box"][3] / 2.0)
                        c2 = (late["first_box"][0] + late["first_box"][2] / 2.0,
                              late["first_box"][1] + late["first_box"][3] / 2.0)
                        ref = max(0.05, (max(a.get("area") or 0.0, b.get("area") or 0.0)) ** 0.5)
                        if ((c1[0] - c2[0]) ** 2 + (c1[1] - c2[1]) ** 2) ** 0.5 > 1.6 * ref:
                            continue
                        geom = REID_OCCLUSION_MIN_GEOM
                    score = sim * 0.92 + 0.25 * geom + (0.08 if shape_ok else 0.0)
                else:
                    continue
                edges.append((score, i, j))
        if not edges:
            break
        edges.sort(key=lambda x: (-x[0], x[1], x[2]))
        # 每个片段的最佳与次佳候选得分，用于互最佳 + margin 校验
        best, second = {}, {}
        for score, i, j in edges:
            for a_idx, b_idx in ((i, j), (j, i)):
                cur = best.get(a_idx)
                if cur is None or score > cur[0] + 1e-9:
                    if cur is not None:
                        second[a_idx] = max(second.get(a_idx, -1e9), cur[0])
                    best[a_idx] = (score, b_idx)
                else:
                    second[a_idx] = max(second.get(a_idx, -1e9), score)
        merge_pairs = []
        used = set()
        for score, i, j in edges:
            if i in used or j in used:
                continue
            if best.get(i, (None, None))[1] != j or best.get(j, (None, None))[1] != i:
                continue
            if second.get(i) is not None and score - second[i] < REID_SCORE_MARGIN:
                continue
            if second.get(j) is not None and score - second[j] < REID_SCORE_MARGIN:
                continue
            merge_pairs.append((i, j))
            used.add(i)
            used.add(j)
        if not merge_pairs:
            break
        partner = {i: j for i, j in merge_pairs}
        new_segments = []
        for idx, seg in enumerate(segments):
            if idx in used:
                if idx in partner:
                    new_segments.append(_merge_segments(seg, segments[partner[idx]], obs_map))
                continue
            new_segments.append(seg)
        segments = new_segments
        links += len(merge_pairs)
    return segments, links


def _attach_singletons(segments, obs_map):
    """把单帧碎片并入外观最相近的多帧轨迹（仅单框→轨迹，不合并两条多帧轨迹）。"""
    multi = [s for s in segments if len(s["members"]) >= 2 and s.get("emb") is not None]
    if not multi:
        return segments, 0
    kept = [s for s in segments if len(s["members"]) >= 2 and s.get("emb") is None]
    attached = 0
    for seg in segments:
        if len(seg["members"]) != 1:
            continue
        if seg.get("emb") is None:
            kept.append(seg)
            continue
        fi = (obs_map.get(seg["members"][0]) or {}).get("fi")
        cands = []
        for mi, ms in enumerate(multi):
            if ms["source"] != seg["source"]:
                continue
            if any((obs_map.get(m) or {}).get("fi") == fi for m in ms["members"]):
                continue
            if not _shape_compatible(seg, ms) or ms["emb"].shape != seg["emb"].shape:
                continue
            sim = float(np.dot(seg["emb"], ms["emb"]))
            if sim >= SINGLETON_ATTACH_SIM:
                cands.append((sim, mi))
        if not cands:
            kept.append(seg)
            continue
        cands.sort(reverse=True)
        if len(cands) > 1 and cands[0][0] - cands[1][0] < SINGLETON_ATTACH_MARGIN:
            kept.append(seg)
            continue
        mi = cands[0][1]
        multi[mi].update(_merge_segments(multi[mi], seg, obs_map))
        attached += 1
    return multi + kept, attached


def link_instances(obs, max_gap=ENTITY_MAX_GAP_FRAMES, min_score=ENTITY_MIN_GEOM_SCORE,
                   hash_max_dist=ENTITY_HASH_MAX_DIST, embed_fn=None,
                   project_root=None, img_cache=None, on_log=None):
    """关联跨帧检测框为同一物理实例，返回成员 id 列表（仅含 ≥2 帧的实例）。

    先做短段关联；再用 ReID 外观原型跨遮挡/漏检断口做片段重连；最后把剩余单帧碎片
    按高置信外观相似度并入多帧轨迹（模型不可用时跳过）。
    """
    obs_map = {o["id"]: o for o in obs if o.get("id") is not None}
    tracklets = _build_tracklets(obs, max_gap, min_score, hash_max_dist)
    if not tracklets:
        return []
    if embed_fn is None:
        embed_fn = _default_reid_embed_fn(obs, project_root, img_cache)
    links = 0
    if embed_fn is not None and len(tracklets) >= 2:
        segments, links = _stitch_fragments(tracklets, obs_map, embed_fn)
        segments, attached = _attach_singletons(segments, obs_map)
        if on_log and attached:
            on_log("单帧碎片并入轨迹：%d 处" % attached)
        tracklets = segments
    if on_log and links:
        on_log("跨帧实例片段重连：合并 %d 处断轨" % links)
    return [tr["members"] for tr in tracklets if len(tr["members"]) >= 2]


def _correct_instance_consistency(entries, obs_by_id, drop_empty=True, on_log=None,
                                  project_root=None, img_cache=None, embed_fn=None,
                                  instances=None):
    """跨帧同一实例被分到多个类别时：多数主导则并入主导类，否则整实例转复核。

    只统一最终类别，不改变任何 kind 与命名判断；instances 可由调用方传入
    （与候选多视图聚合复用同一份实例关联结果，避免重复计算）。
    """
    cls_of = {}
    meta_of = {}
    code_of = {}
    for e in entries:
        meta_of[e["name"]] = e.get("meta") or {}
        entries_members = e.get("members") or []
        code_of[e["name"]] = {
            obs_by_id[i].get("unspsc") for i in entries_members
            if i in obs_by_id and obs_by_id[i].get("unspsc")}
        for oid in entries_members:
            cls_of[oid] = e["name"]
    if not cls_of:
        return entries, 0, 0
    if instances is None:
        obs_list = [o for o in obs_by_id.values() if o.get("box")]
        instances = link_instances(obs_list, embed_fn=embed_fn, project_root=project_root,
                                   img_cache=img_cache, on_log=on_log)
    moved_out, moved_in = defaultdict(set), defaultdict(set)
    reassigned = 0
    reviewed = 0
    for members in instances:
        if len(members) < ENTITY_MIN_FRAMES:
            continue
        assigned = [(oid, cls_of[oid]) for oid in members if oid in cls_of]
        if len(assigned) < 2:
            continue
        counts = Counter(c for _oid, c in assigned)
        if len(counts) < 2:
            continue
        dominant, dom_n = counts.most_common(1)[0]
        share = dom_n / float(len(assigned))
        if share >= ENTITY_DOMINANT_SHARE and dom_n >= 2:
            dom_codes = code_of.get(dominant) or set()
            for oid, c in assigned:
                if c != dominant:
                    o = obs_by_id.get(oid)
                    o_code = o.get("unspsc") if o is not None else None
                    if o_code and dom_codes and o_code not in dom_codes:
                        moved_out[c].add(oid)
                        if o is not None:
                            o["standard_issue"] = "标准品类冲突"
                            o.setdefault("review", []).append(
                                "同实例但标准品类与主导类不同，待人工确认")
                        reviewed += 1
                        continue
                    if fine_grained_conflict(c, meta_of.get(c),
                                             dominant, meta_of.get(dominant)):
                        # 手性/标识内容与主导类不同：不并入，转人工复核
                        moved_out[c].add(oid)
                        o = obs_by_id.get(oid)
                        if o is not None:
                            o.setdefault("review", []).append(
                                "同实例但手性/标签内容与主导类不同，待人工确认")
                        reviewed += 1
                        continue
                    moved_out[c].add(oid)
                    moved_in[dominant].add(oid)
                    reassigned += 1
        elif len(assigned) >= ENTITY_CONFLICT_MIN_MEMBERS:
            top = "、".join("%s×%d" % (n, k) for n, k in counts.most_common(2))
            reason = "跨帧同一实例类别不一致（%s），待人工确认" % top
            for oid, c in assigned:
                moved_out[c].add(oid)
                o = obs_by_id.get(oid)
                if o is not None:
                    o.setdefault("review", []).append(reason)
                reviewed += 1
    if reassigned or reviewed:
        _apply_member_changes(entries, moved_out, moved_in)
        if on_log:
            on_log("跨帧实例一致性校正：并入主导类 %d 框，转复核 %d 框" % (reassigned, reviewed))
    if drop_empty:
        entries = [e for e in entries if e.get("members")]
    return entries, reassigned, reviewed