"""跨帧实例聚合与类别一致性校正。

按「同一视频源、相邻帧几何连续（IoU/尺度/位移）+ 外观感知哈希相近」把帧间检测框关联成
同一物理实例；实例关联结果只用于同一性取证与最终类别一致性校正（同实例多框归类冲突时
并入主导类或转复核），不参与品类 kind 判定与类别命名（见 AGENTS.md 第 4.5 条）。
"""
from __future__ import annotations

from collections import Counter, defaultdict

from .geometry import _geom_score, _hungarian_pairs, _predict_box
from .kindmerge import _hash_dist_safe
from .recheck import _apply_member_changes

ENTITY_MAX_GAP_FRAMES = 2       # 实例关联允许跨过的最大帧间隔
ENTITY_MIN_GEOM_SCORE = 0.25    # 几何匹配最低分，低于该值不视为同实例
ENTITY_HASH_MAX_DIST = 48       # 外观感知哈希距离上限，超过视为不同实例
ENTITY_MIN_FRAMES = 3           # 触发一致性校正所需的最少实例成员帧数
ENTITY_DOMINANT_SHARE = 0.7     # 主导类别占比达到该值才把少数框并入主导类
ENTITY_CONFLICT_MIN_MEMBERS = 3  # 无主导类且成员数达到该值时整实例转复核


def _source_key(obs):
    f = str(obs.get("frame") or "")
    return f.rsplit("/", 1)[0] if "/" in f else ""


def link_instances(obs, max_gap=ENTITY_MAX_GAP_FRAMES, min_score=ENTITY_MIN_GEOM_SCORE,
                   hash_max_dist=ENTITY_HASH_MAX_DIST):
    """关联跨帧检测框为同一物理实例，返回成员 id 列表（仅含 ≥2 帧的实例）。

    同一视频源内逐帧做 1:1 匈牙利匹配：几何连续且外观哈希相近才可配对；
    几何歧义（次佳接近最佳）不配对，避免把并排的同类物体串成同一个实例。
    """
    by_source = defaultdict(lambda: defaultdict(list))
    for o in obs:
        if not o.get("box") or o.get("hash") is None:
            continue
        by_source[_source_key(o)][o.get("fi")].append(o)
    instances = []
    for frames_map in by_source.values():
        tracks = []

        def _new_track(o):
            tr = {"last_t": o.get("fi"), "last_box": list(o["box"]), "vel": (0.0, 0.0),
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
                    _new_track(o)
        for tr in tracks:
            if len(tr["members"]) >= 2:
                instances.append(tr["members"])
    return instances


def _correct_instance_consistency(entries, obs_by_id, drop_empty=True, on_log=None):
    """跨帧同一实例被分到多个类别时：多数主导则并入主导类，否则整实例转复核。

    只统一最终类别，不改变任何 kind 与命名判断。
    """
    cls_of = {}
    for e in entries:
        for oid in e.get("members") or []:
            cls_of[oid] = e["name"]
    if not cls_of:
        return entries, 0, 0
    obs_list = [o for o in obs_by_id.values() if o.get("box")]
    instances = link_instances(obs_list)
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
            for oid, c in assigned:
                if c != dominant:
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