"""归并回写阶段：多物体大框过滤、物料参考图落盘、展示分组与复核队列整理。"""
from __future__ import annotations

import math
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..paths import safe_dir_name
from .geometry import _area, _contain
from .imaging import _obs_crop_im

MULTI_OBJ_MIN_AREA = 0.06
REF_ASPECT_WEIGHT = 0.15     # 参考图代表框选择时，形态偏离中位的惩罚权重
REF_FALLBACK_AREA_WEIGHT = 0.5  # 无外观特征时，面积偏离中位的惩罚权重


def _elongation(box):
    try:
        a = max(1e-6, float(box[2]) / max(float(box[3]), 1e-6))
    except Exception:
        return 1.0
    return max(a, 1.0 / a)


def _unit_vec(v):
    if v is None:
        return None
    try:
        a = np.asarray(v, dtype="float32").reshape(-1)
    except Exception:
        return None
    if a.size == 0 or not np.all(np.isfinite(a)):
        return None
    n = float(np.linalg.norm(a))
    return a / n if n > 1e-6 else None


def _pick_ref_rep(members):
    """选类别参考图代表框：靠拢类外观原型/中位形态，避免单个离群尖框当代表。"""
    cands = [o for o in members if o.get("box") and o["box"][2] > 0 and o["box"][3] > 0]
    if not cands:
        return members[0] if members else None
    elong = sorted(_elongation(o["box"]) for o in cands)
    med_e = elong[len(elong) // 2]
    areas = sorted(_area(o["box"]) for o in cands)
    med_a = areas[len(areas) // 2]

    def _quality(o):
        return (str(o.get("confidence") or "high").lower() == "high",
                float(o.get("sharp") or 0.0), _area(o["box"]))

    with_emb = [(o, _unit_vec(o.get("emb"))) for o in cands]
    with_emb = [(o, v) for o, v in with_emb if v is not None]
    if len(with_emb) >= 2:
        proto = _unit_vec(np.sum([v for _o, v in with_emb], axis=0))
        if proto is not None:
            def _score(item):
                o, v = item
                dev = abs(math.log(max(_elongation(o["box"]), 1e-6) / max(med_e, 1e-6)))
                return (float(np.dot(v, proto)) - REF_ASPECT_WEIGHT * dev,) + _quality(o)
            return max(with_emb, key=_score)[0]

    def _fallback_score(o):
        dev_e = abs(math.log(max(_elongation(o["box"]), 1e-6) / max(med_e, 1e-6)))
        dev_a = abs(math.log(max(_area(o["box"]), 1e-12) / max(med_a, 1e-12)))
        return (-dev_e - REF_FALLBACK_AREA_WEIGHT * dev_a,) + _quality(o)

    return max(cands, key=_fallback_score)


def _build_tracks_and_review(final_entries, tiny_entries, tiny_unresolved, obs,
                             obs_by_id, failed_frames, onto_issues):
    """界面兼容的 tracks：只按最终类别把候选组整理成分组展示，不参与任何判断。"""
    tracks_out = []
    review = []
    tid = 0
    for e in final_entries:
        name = e["name"]
        for gids in (e.get("cand_members") or ([e["members"]] if e.get("members") else [])):
            objs = [obs_by_id[i] for i in gids if i in obs_by_id]
            if not objs:
                continue
            objs.sort(key=lambda o: (o["fi"], o["box"][0], o["box"][1]))
            tid += 1
            members = [{"frame": o["frame"], "box": list(o["box"]),
                        "confidence": o.get("confidence", "high")} for o in objs]
            picked, seen_frames = [], set()
            for o in sorted(objs, key=lambda o: (
                    str(o.get("confidence") or "high").lower() == "high",
                    float(o.get("sharp") or 0.0), _area(o["box"])), reverse=True):
                if len(picked) >= 3:
                    break
                if o["frame"] in seen_frames:
                    continue
                picked.append(o)
                seen_frames.add(o["frame"])
            if not picked:
                picked = objs[:1]
            views = [{"frame": o["frame"], "box": list(o["box"]),
                      "crop": o.get("crop")} for o in picked]
            tracks_out.append({"track_id": tid, "class": name, "members": members,
                               "views": views, "review": [], "links": []})

    # 小样本类按类聚合为一条复核轨迹（不再每框一条）
    for te in tiny_entries:
        objs = [obs_by_id[i] for i in (te.get("members") or []) if i in obs_by_id]
        if not objs:
            continue
        objs.sort(key=lambda o: (o["fi"], o["box"][0], o["box"][1]))
        tid += 1
        members = [{"frame": o["frame"], "box": list(o["box"]),
                    "confidence": o.get("confidence", "high")} for o in objs]
        picked, seen_frames = [], set()
        for o in sorted(objs, key=lambda o: (
                str(o.get("confidence") or "high").lower() == "high",
                float(o.get("sharp") or 0.0), _area(o["box"])), reverse=True):
            if len(picked) >= 3:
                break
            if o["frame"] in seen_frames:
                continue
            picked.append(o)
            seen_frames.add(o["frame"])
        if not picked:
            picked = objs[:1]
        views = [{"frame": o["frame"], "box": list(o["box"]),
                  "crop": o.get("crop")} for o in picked]
        reasons = [te["reason"]]
        tracks_out.append({"track_id": tid, "class": None, "members": members,
                           "views": views, "review": reasons, "links": []})
        review.append({"track_id": tid, "kind": "track", "reasons": reasons, "views": views})

    unresolved = tiny_unresolved
    for o in obs:
        if o.get("class") or o.get("suppressed") or o.get("review_handled"):
            continue
        unresolved += 1
        tid += 1
        reasons = list(dict.fromkeys(o.get("review") or ["品类无法判定（修复失败）"]))
        v = [{"frame": o["frame"], "box": list(o["box"]), "crop": o.get("crop")}]
        tracks_out.append({
            "track_id": tid, "class": None,
            "members": [{"frame": o["frame"], "box": list(o["box"]),
                         "confidence": o.get("confidence", "high")}],
            "views": v, "review": reasons, "links": []})
        review.append({"track_id": tid, "kind": "track", "reasons": reasons, "views": v})

    for nm in failed_frames:
        review.append({"track_id": None, "kind": "failed_frame", "frame": nm,
                       "reasons": ["找框失败，需人工补标"], "views": []})
    for oi in onto_issues:
        review.append({"track_id": None, "kind": "ontology", "name": oi["name"],
                       "reasons": oi["issues"], "views": []})
    return tracks_out, review, unresolved


def _save_material_refs(final_entries, obs_by_id, project_root, img_cache, on_log=None):
    """物料参考图：每个最终类别选一张代表裁剪存到项目 material_refs。"""
    refs = {}
    ref_dir = Path(project_root) / "material_refs" if project_root is not None else None
    if ref_dir is not None:
        ref_dir.mkdir(parents=True, exist_ok=True)
        for e in final_entries:
            name = e["name"]
            members = [obs_by_id[i] for i in (e.get("members") or []) if i in obs_by_id]
            if not members:
                continue
            rep = _pick_ref_rep(members)
            if rep is None:
                continue
            dst = ref_dir / (safe_dir_name(name) + ".jpg")
            done = False
            cp = rep.get("crop")
            if cp:
                sp = Path(project_root) / str(cp)
                if sp.exists():
                    try:
                        shutil.copyfile(sp, dst)
                        done = True
                    except Exception:
                        done = False
            if not done:
                im = _obs_crop_im(rep, img_cache, project_root)
                if im is not None:
                    try:
                        im.save(dst, quality=88)
                        done = True
                    except Exception:
                        done = False
            if done:
                refs[name] = str(dst.relative_to(Path(project_root))).replace("\\", "/")
        if on_log:
            on_log("物料参考图：%d 类已存图" % len(refs))
    return refs


def _drop_multi_object_boxes(entries, obs_by_id):
    """低支持度类的超大框若内含 ≥2 个不同类的独立框，判为多物体合并框丢弃。"""
    total_frames = len({o.get("frame") for o in obs_by_id.values() if o.get("frame")})
    support = {e["name"]: len(e.get("members") or []) for e in entries}
    max_stable = max(30, int(0.2 * total_frames))
    by_frame = defaultdict(list)
    for e in entries:
        for oid in e.get("members") or []:
            o = obs_by_id.get(oid)
            if o is not None and o.get("box"):
                by_frame[o.get("frame")].append((oid, e["name"], o["box"]))
    dropped = set()
    for items in by_frame.values():
        for oid, cls, box in items:
            if _area(box) < MULTI_OBJ_MIN_AREA:
                continue
            if support.get(cls, 0) > max_stable:
                continue
            inside = set()
            for oid2, cls2, box2 in items:
                if cls2 == cls or oid2 == oid:
                    continue
                if _area(box2) > 0.6 * _area(box):
                    continue
                if _contain(box, box2) >= 0.6:
                    inside.add(cls2)
                    if len(inside) >= 2:
                        break
            if len(inside) >= 2:
                dropped.add(oid)
    return dropped
