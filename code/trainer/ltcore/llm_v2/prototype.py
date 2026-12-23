"""基于视觉原型的类别重分配与外观离群复核。

命名完成后，用每个类成员的旋转鲁棒 ReID 外观向量均值建立类别原型：
- 框与某类原型余弦高、且明显高于次佳：直接改类；
- 明显更像别类但次佳接近（归属不明确）：转人工复核；
- 与所属类原型相似度过低（外观离群）：转人工复核。
迭代重算原型 1~2 轮，专门治理异形纸包等旋转/揉皱后混入其他类别的问题。
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from .dictionary import fine_grained_conflict
from .kindmerge import _obs_emb, _unit_vec
from .recheck import _apply_member_changes

PROTO_MIN_MEMBERS = 2       # 建类原型所需的最少带外观特征成员框数
PROTO_ROUNDS = 2            # 改类后重算原型的最大迭代轮数
PROTO_MATCH_SIM = 0.85      # 高置信改类的最低余弦相似度（收紧，避免原型污染连锁改错）
PROTO_MATCH_MARGIN = 0.10   # 最佳与次佳类原型的最小差距（收紧）
PROTO_FLAG_SIM = 0.78       # 归属不明转复核的最低最佳相似度
PROTO_FLAG_DELTA = 0.10     # 与当前类原型至少相差该值才转复核
PROTO_OUTLIER_SIM = 0.50    # 与所属类原型相似度低于该值视为外观离群
PROTO_OUTLIER_MIN_BOXES = 4  # 类内带特征框达到该数量才做离群复核


def _class_prototypes(entries, obs_by_id):
    protos = {}
    for e in entries:
        vecs = []
        for oid in e.get("members") or []:
            o = obs_by_id.get(oid)
            if o is None:
                continue
            v = _obs_emb(o)
            if v is not None:
                vecs.append(v)
        if len(vecs) < PROTO_MIN_MEMBERS:
            continue
        u = _unit_vec(np.sum(vecs, axis=0))
        if u is not None:
            protos[e["name"]] = {"vec": u, "n": len(vecs)}
    return protos


def _prototype_reassign_classes(entries, obs_by_id, rounds=PROTO_ROUNDS,
                                drop_empty=True, on_log=None):
    entries = list(entries or [])
    total_moved = 0
    total_flagged = 0
    total_outlier = 0
    for _round in range(max(1, int(rounds))):
        protos = _class_prototypes(entries, obs_by_id)
        if len(protos) < 2:
            break
        meta_of = {e["name"]: e.get("meta") or {} for e in entries}
        names = list(protos)
        idx_of = {n: i for i, n in enumerate(names)}
        mat = np.stack([protos[n]["vec"] for n in names], axis=0)
        moves_out, moves_in = defaultdict(set), defaultdict(set)
        flagged_out, outlier_out = defaultdict(set), defaultdict(set)
        round_moved = round_flagged = round_outlier = 0
        for e in entries:
            cur = e["name"]
            if cur not in protos:
                continue
            cur_idx = idx_of[cur]
            for oid in e.get("members") or []:
                o = obs_by_id.get(oid)
                if o is None:
                    continue
                v = _obs_emb(o)
                if v is None:
                    continue
                sims = mat @ v
                order = np.argsort(-sims)
                best_idx = int(order[0])
                best = names[best_idx]
                best_sim = float(sims[best_idx])
                second_idx = int(order[1])
                second_sim = float(sims[second_idx])
                cur_sim = float(sims[cur_idx])
                if best != cur:
                    margin = best_sim - second_sim
                    gap = best_sim - cur_sim
                    if best_sim >= PROTO_MATCH_SIM and margin >= PROTO_MATCH_MARGIN:
                        if fine_grained_conflict(cur, meta_of.get(cur),
                                                 best, meta_of.get(best)):
                            # 手性/标识内容不同：不得改类，转人工复核
                            flagged_out[cur].add(oid)
                            o.setdefault("review", []).append(
                                "手性/标签内容与目标类不同，待人工确认")
                            round_flagged += 1
                            continue
                        moves_out[cur].add(oid)
                        moves_in[best].add(oid)
                        round_moved += 1
                        continue
                    if (best_sim >= PROTO_FLAG_SIM and gap >= PROTO_FLAG_DELTA
                            and margin < PROTO_MATCH_MARGIN):
                        flagged_out[cur].add(oid)
                        o.setdefault("review", []).append(
                            "视觉原型匹配不明确（最相近：%s、%s），待人工确认"
                            % (best, names[second_idx]))
                        round_flagged += 1
                        continue
                if (cur_sim < PROTO_OUTLIER_SIM
                        and protos[cur]["n"] >= PROTO_OUTLIER_MIN_BOXES):
                    outlier_out[cur].add(oid)
                    o.setdefault("review", []).append("与所属类别视觉差异过大，待人工确认")
                    round_outlier += 1
        if not (round_moved or round_flagged or round_outlier):
            break
        all_out = defaultdict(set)
        for d in (moves_out, flagged_out, outlier_out):
            for n, ids in d.items():
                all_out[n] |= ids
        _apply_member_changes(entries, all_out, moves_in)
        total_moved += round_moved
        total_flagged += round_flagged
        total_outlier += round_outlier
        if round_moved == 0:
            break
    if drop_empty:
        entries = [e for e in entries if e.get("members")]
    if on_log and (total_moved or total_flagged or total_outlier):
        on_log("视觉原型重分配：改类 %d 框，归属不明转复核 %d 框，外观离群转复核 %d 框"
               % (total_moved, total_flagged, total_outlier))
    return entries, total_moved, total_flagged + total_outlier