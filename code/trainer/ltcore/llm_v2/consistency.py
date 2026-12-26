# -*- coding: utf-8 -*-
"""框级外观一致性与阶段三一致性统一编排。

命名/归并完成后的一致性校正集中在本模块编排：
1. 框级外观一致性（确定性，单次迭代 pass）：以各类成员的旋转鲁棒 ReID 外观
   原型（余弦 + margin）为主证据做高置信改类/归属不明与外观离群转复核；
   外观未表态的框再用易混组内中心亮度 + 旋转不变长短边比原型做补充校正。
   手性/标签内容冲突（fine_grained_conflict）在所有改类路径上一律否决；
2. 易混类 LLM 逐框复判（recheck._refine_confusable_classes）；
3. 跨帧实例一致性校正（entity._correct_instance_consistency）。
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from .dictionary import fine_grained_conflict, same_identity_marks
from .kindmerge import _aspect_elongation, _box_aspect, _obs_emb, _primary_shape, _unit_vec
from .recheck import (
    _apply_member_changes,
    _confusable_groups,
    _entry_nonrigid,
    _refine_confusable_classes,
)
from .entity import _correct_instance_consistency

PROTO_MIN_MEMBERS = 2       # 建类原型所需的最少带外观特征成员框数
PROTO_ROUNDS = 2            # 改类后重算原型的最大迭代轮数
PROTO_MATCH_SIM = 0.85      # 高置信改类的最低余弦相似度（收紧，避免原型污染连锁改错）
PROTO_MATCH_MARGIN = 0.10   # 最佳与次佳类原型的最小差距（收紧）
PROTO_FLAG_SIM = 0.78       # 归属不明转复核的最低最佳相似度
PROTO_FLAG_DELTA = 0.10     # 与当前类原型至少相差该值才转复核
PROTO_OUTLIER_SIM = 0.50    # 与所属类原型相似度低于该值视为外观离群
PROTO_OUTLIER_MIN_BOXES = 4  # 类内带特征框达到该数量才做离群复核

REBALANCE_LUMA_SCALE = 60.0
REBALANCE_MIN_SAMPLES = 2    # 单个异常框不能成为全组亮度校正的依据
REBALANCE_ASPECT_SCALE = 0.35
REBALANCE_MOVE_FAR = 1.35
REBALANCE_MOVE_NEAR = 0.9
REBALANCE_MOVE_RATIO = 2.0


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


def _elongation(obs):
    # 归一化坐标的宽高分别除过帧宽、帧高，非正方形画面上不能直接比较旋转前后比例。
    return _aspect_elongation(obs.get("crop_aspect") or _box_aspect(obs.get("box")))


def _luma_prototypes(entries, obs_by_id):
    """易混组内按中心亮度 + 旋转不变长短边比中位数建原型。

    返回 {类名: (组内类名列表, 原型表, 非刚性表)}；易混组是连通分量、互不相交。
    """
    out = {}
    for group in _confusable_groups(entries, obs_by_id):
        proto, nonrigid = {}, {}
        for e in group:
            nonrigid[e["name"]] = _entry_nonrigid(e)
            ms = [obs_by_id[i] for i in (e.get("members") or []) if i in obs_by_id]
            cs = sorted(float(m["cluma"]) for m in ms if m.get("cluma") is not None)
            aps = sorted(_elongation(m) for m in ms)
            if len(cs) >= REBALANCE_MIN_SAMPLES:
                proto[e["name"]] = (cs[len(cs) // 2], aps[len(aps) // 2])
        if len(proto) < 2:
            continue
        names = list(proto)
        for n in names:
            out[n] = (names, proto, nonrigid)
    return out


def _appearance_consistency(entries, obs_by_id, rounds=PROTO_ROUNDS,
                            drop_empty=True, on_log=None):
    """框级外观一致性：ReID 外观原型改类/复核为主，亮度/长短边比原型校正为辅。

    返回 (entries, 改类框数, 转复核框数, 亮度/形状校正框数)。
    """
    entries = list(entries or [])
    total_moved = total_flagged = total_outlier = total_rebalanced = 0
    for _round in range(max(1, int(rounds))):
        protos = _class_prototypes(entries, obs_by_id)
        luma_of = _luma_prototypes(entries, obs_by_id)
        if len(protos) < 2 and not luma_of:
            break
        meta_of = {e["name"]: e.get("meta") or {} for e in entries}
        code_of = {}
        for e in entries:
            code_of[e["name"]] = {
                obs_by_id[i].get("unspsc")
                for i in e.get("members") or []
                if i in obs_by_id and obs_by_id[i].get("unspsc")}
        shape_of = {n: _primary_shape(meta.get("form")) for n, meta in meta_of.items()}
        names = list(protos)
        idx_of = {n: i for i, n in enumerate(names)}
        mat = (np.stack([protos[n]["vec"] for n in names], axis=0)
               if len(names) >= 2 else None)
        moves_out, moves_in = defaultdict(set), defaultdict(set)
        flagged_out, outlier_out = defaultdict(set), defaultdict(set)
        reb_out, reb_in = defaultdict(set), defaultdict(set)
        round_moved = round_flagged = round_outlier = round_reb = 0
        for e in entries:
            cur = e["name"]
            for oid in e.get("members") or []:
                o = obs_by_id.get(oid)
                if o is None:
                    continue
                handled = False
                sims = None
                v = _obs_emb(o)
                if mat is not None and cur in protos and v is not None:
                    cur_idx = idx_of[cur]
                    sims = mat @ v
                    order = np.argsort(-sims)
                    best_idx = int(order[0])
                    best = names[best_idx]
                    best_sim = float(sims[best_idx])
                    second_idx = int(order[1])
                    second_sim = float(sims[second_idx])
                    cur_sim = float(sims[cur_idx])
                    if best == cur and cur_sim - second_sim >= PROTO_MATCH_MARGIN:
                        handled = cur_sim >= PROTO_MATCH_SIM
                    if best != cur:
                        margin = best_sim - second_sim
                        gap = best_sim - cur_sim
                        if best_sim >= PROTO_MATCH_SIM and margin >= PROTO_MATCH_MARGIN:
                            best_codes = code_of.get(best) or set()
                            if (o.get("unspsc") and best_codes
                                    and o["unspsc"] not in best_codes):
                                handled = True
                            elif fine_grained_conflict(cur, meta_of.get(cur),
                                                       best, meta_of.get(best)):
                                # 手性/标识内容不同：不得改类，转人工复核
                                flagged_out[cur].add(oid)
                                o.setdefault("review", []).append(
                                    "手性/标签内容与目标类不同，待人工确认")
                                round_flagged += 1
                                handled = True
                            else:
                                moves_out[cur].add(oid)
                                moves_in[best].add(oid)
                                round_moved += 1
                                handled = True
                        elif (best_sim >= PROTO_FLAG_SIM and gap >= PROTO_FLAG_DELTA
                                and margin < PROTO_MATCH_MARGIN):
                            flagged_out[cur].add(oid)
                            o.setdefault("review", []).append(
                                "视觉原型匹配不明确（最相近：%s、%s），待人工确认"
                                % (best, names[second_idx]))
                            round_flagged += 1
                            handled = True
                    if not handled and (cur_sim < PROTO_OUTLIER_SIM
                                        and protos[cur]["n"] >= PROTO_OUTLIER_MIN_BOXES):
                        outlier_out[cur].add(oid)
                        o.setdefault("review", []).append("与所属类别视觉差异过大，待人工确认")
                        round_outlier += 1
                        handled = True
                if handled:
                    continue
                # 外观未表态：亮度/长短边比补充校正，只处理差距悬殊的明显离群框；
                # 非刚性/不规则类忽略长短边比，避免旋转/揉皱造成误移
                if cur in luma_of and o.get("cluma") is not None:
                    gnames, proto, nonrigid = luma_of[cur]
                    cl = float(o["cluma"])
                    le = math.log(_elongation(o))
                    ds = {}
                    for n in gnames:
                        luma_part = abs(cl - proto[n][0]) / REBALANCE_LUMA_SCALE
                        if nonrigid.get(cur) or nonrigid.get(n):
                            asp_part = 0.0
                        else:
                            asp_part = abs(le - math.log(max(proto[n][1], 1e-6))) / REBALANCE_ASPECT_SCALE
                        ds[n] = luma_part + asp_part
                    luma_susp = ds[cur] > REBALANCE_MOVE_FAR
                    others = sorted((n for n in gnames if n != cur), key=lambda n: ds[n])
                    if others:
                        best = others[0]
                        # 亮度不足以推翻形态证据，跨品类移动还须得到原框品类支持。
                        if (o.get("kind") and meta_of[cur].get("kind") != meta_of[best].get("kind")
                                and o["kind"] != meta_of[best].get("kind")):
                            continue
                        best_codes = code_of.get(best) or set()
                        if (o.get("unspsc") and best_codes
                                and o["unspsc"] not in best_codes):
                            continue
                        shape = _primary_shape((o.get("meta") or {}).get("form"))
                        if shape != "unknown" and shape == shape_of[cur] and shape != shape_of[best]:
                            continue
                        if sims is not None and best in protos and sims[idx_of[best]] < cur_sim:
                            continue
                        if (luma_susp and ds[best] < REBALANCE_MOVE_NEAR
                                and ds[best] * REBALANCE_MOVE_RATIO < ds[cur]
                                and same_identity_marks(cur, meta_of[cur], best, meta_of[best])):
                            reb_out[cur].add(oid)
                            reb_in[best].add(oid)
                            round_reb += 1
        if not (round_moved or round_flagged or round_outlier or round_reb):
            break
        all_out, all_in = defaultdict(set), defaultdict(set)
        for d in (moves_out, flagged_out, outlier_out, reb_out):
            for n, ids in d.items():
                all_out[n] |= ids
        for d in (moves_in, reb_in):
            for n, ids in d.items():
                all_in[n] |= ids
        _apply_member_changes(entries, all_out, all_in)
        total_moved += round_moved
        total_flagged += round_flagged
        total_outlier += round_outlier
        total_rebalanced += round_reb
        if not (round_moved or round_reb):
            break
    if drop_empty:
        entries = [e for e in entries if e.get("members")]
    if on_log and (total_moved or total_flagged or total_outlier):
        on_log("视觉原型重分配：改类 %d 框，归属不明转复核 %d 框，外观离群转复核 %d 框"
               % (total_moved, total_flagged, total_outlier))
    if on_log and total_rebalanced:
        on_log("视觉一致性校正：移动 %d 框" % total_rebalanced)
    return entries, total_moved, total_flagged + total_outlier, total_rebalanced


def run_deterministic_consistency(entries, obs_by_id, auto_add=True, on_log=None,
                                  project_root=None, img_cache=None, instances=None):
    """确定性一致性兜底（零 token）：外观原型重分配/离群转复核 + 跨帧实例类别冲突处理。"""
    stats = {"proto_reassigned": 0, "proto_reviewed": 0, "recheck_rebalanced": 0,
             "entity_reassigned": 0, "entity_reviewed": 0}
    if not entries:
        return entries, stats
    try:
        entries, moved, reviewed, rebalanced = _appearance_consistency(
            entries, obs_by_id, drop_empty=auto_add, on_log=on_log)
        stats["proto_reassigned"] = moved
        stats["proto_reviewed"] = reviewed
        stats["recheck_rebalanced"] = rebalanced
    except Exception as ex:
        if on_log:
            on_log("框级外观一致性跳过：%s" % str(ex)[:120])
    if entries:
        try:
            entries, reassigned, reviewed = _correct_instance_consistency(
                entries, obs_by_id, drop_empty=auto_add, on_log=on_log,
                project_root=project_root, img_cache=img_cache,
                embed_fn=lambda o: o.get("emb"), instances=instances)
            stats["entity_reassigned"] = reassigned
            stats["entity_reviewed"] = reviewed
        except Exception as ex:
            if on_log:
                on_log("跨帧实例一致性校正跳过：%s" % str(ex)[:120])
    return entries, stats


def run_consistency(cfg, entries, obs_by_id, project_root=None, img_cache=None,
                    ask_json=None, auto_add=True, w=8, cancel=None, progress=None,
                    on_log=None, instances=None, cache=None, pid=None):
    """阶段三一致性统一入口：框级外观一致性 → 易混类 LLM 复判 → 跨帧实例一致性。

    返回 (entries, 统计字典)；统计键与旧版分段 pass 保持一致，便于评测对比。
    易混类复判与全局归并一样复用缓存，输入不变时不再重问大模型以省 token。
    """
    stats = {"proto_reassigned": 0, "proto_reviewed": 0,
             "recheck_reassigned": 0, "recheck_reviewed": 0, "recheck_rebalanced": 0,
             "entity_reassigned": 0, "entity_reviewed": 0}
    if entries:
        try:
            entries, moved, reviewed, rebalanced = _appearance_consistency(
                entries, obs_by_id, drop_empty=auto_add, on_log=on_log)
            stats["proto_reassigned"] = moved
            stats["proto_reviewed"] = reviewed
            stats["recheck_rebalanced"] = rebalanced
        except Exception as ex:
            if on_log:
                on_log("框级外观一致性跳过：%s" % str(ex)[:120])
    if auto_add and entries:
        try:
            entries, moved, reviewed = _refine_confusable_classes(
                cfg, entries, obs_by_id, project_root, img_cache, ask_json,
                on_log=on_log, w=w, cancel=cancel, progress=progress,
                cache=cache, pid=pid)
            stats["recheck_reassigned"] = moved
            stats["recheck_reviewed"] = reviewed
        except Exception as ex:
            if on_log:
                on_log("样例图逐框复核跳过：%s" % str(ex)[:120])
        if progress is not None:
            progress.update({"label": "归并回写与复核", "done": 0, "total": 3})
    if entries:
        try:
            entries, reassigned, reviewed = _correct_instance_consistency(
                entries, obs_by_id, drop_empty=auto_add, on_log=on_log,
                project_root=project_root, img_cache=img_cache,
                embed_fn=lambda o: o.get("emb"), instances=instances)
            stats["entity_reassigned"] = reassigned
            stats["entity_reviewed"] = reviewed
        except Exception as ex:
            if on_log:
                on_log("跨帧实例一致性校正跳过：%s" % str(ex)[:120])
    return entries, stats
