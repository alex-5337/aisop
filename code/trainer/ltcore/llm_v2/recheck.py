"""通用易混类复判：同材质/同用途的多个外观相近类别间逐框重判，并按视觉原型校正离群框。

不依赖任何场景专用词：易混类组由类别本质属性（材质大类 + 品类/用途）自动圈定，
提示词中动态列出实际类别名与示例图，因此类别改名或换场景后机制仍然成立。
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from PIL import Image

from .prompts import build_recheck_box_prompt
from .geometry import _run_pool
from .imaging import _obs_crop_im, _prep_llm_crop
from .dictionary import fine_grained_conflict
from .kindmerge import (
    _material_cat,
    _func_group,
    _box_aspect,
    _aspect_elongation,
    _aspects_compatible,
    is_nonrigid_form,
)
from ._shared import (
    _class_name_key,
    _entry_samples,
    _image_range_label,
    _median_box,
    _rep_obs_of,
)

RECHECK_BATCH_SIZE = 8
RECHECK_MAX_CLASSES = 6
RECHECK_ASPECT_RATIO_MAX = 1.45
RECHECK_LUMA_DIFF_MAX = 45.0
REBALANCE_LUMA_SCALE = 60.0
REBALANCE_ASPECT_SCALE = 0.35
REBALANCE_MOVE_FAR = 1.35
REBALANCE_MOVE_NEAR = 0.9
REBALANCE_MOVE_RATIO = 2.0


def _class_brief(entry):
    m = entry.get("meta") or {}
    parts = []
    if entry.get("desc"):
        parts.append(str(entry.get("desc"))[:80])
    for f in ("material", "form", "structure", "function"):
        v = str(m.get(f) or "").strip()
        if v:
            parts.append("%s=%s" % (f, v[:40]))
    return "；".join(parts) or str(entry.get("name") or "")


def _parse_box_assignments(obj, n):
    out = {}
    if not isinstance(obj, dict):
        return out
    raw = obj.get("assignments")
    if raw is None:
        raw = obj.get("results")
    if raw is None:
        raw = obj.get("items")
    if isinstance(raw, dict):
        iterable = []
        for k, v in raw.items():
            try:
                idx = int(k)
            except Exception:
                continue
            if isinstance(v, dict):
                cls = v.get("class") or v.get("label") or v.get("name") or v.get("category")
            else:
                cls = v
            if 1 <= idx <= n and str(cls or "").strip():
                iterable.append((idx, str(cls).strip()))
        for idx, cls in iterable:
            out[idx] = cls
    elif isinstance(raw, list):
        for i, item in enumerate(raw):
            if not isinstance(item, dict):
                continue
            idx = item.get("id", item.get("index", i + 1))
            try:
                idx = int(idx)
            except Exception:
                continue
            cls = (item.get("class") or item.get("label") or item.get("name")
                   or item.get("category") or "")
            cls = str(cls).strip()
            if 1 <= idx <= n and cls:
                out[idx] = cls
    return out


def _entry_nonrigid(entry):
    m = entry.get("meta") or {}
    return is_nonrigid_form(entry.get("name"), entry.get("desc"), m.get("form"),
                            m.get("structure"), m.get("material"))


def _entry_material_cat(entry, obs_by_id):
    members = [obs_by_id[i] for i in (entry.get("members") or []) if i in obs_by_id]
    if not members:
        return "unknown"
    meta = entry.get("meta") or {}
    mat = _material_cat(meta)
    if mat == "unknown":
        cats = Counter(_material_cat(o.get("meta") or {}) for o in members)
        mat = cats.most_common(1)[0][0] if cats else "unknown"
    return mat


def _confusable_groups(entries, obs_by_id):
    """按材质大类 + 品类/用途把可能互混的类别聚成易混组，只返回 ≥2 类的组。"""
    live = [e for e in entries if e.get("members")]
    n = len(live)
    if n < 2:
        return []
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    info = []
    for e in live:
        meta = e.get("meta") or {}
        info.append({
            "mat": _entry_material_cat(e, obs_by_id),
            "kind": str(meta.get("kind") or e.get("bucket_kind") or "").strip(),
            "fg": _func_group(meta),
        })
    for i in range(n):
        if info[i]["mat"] == "unknown":
            continue
        for j in range(i + 1, n):
            if info[j]["mat"] == "unknown" or info[i]["mat"] != info[j]["mat"]:
                continue
            same_kind = bool(info[i]["kind"]) and info[i]["kind"] == info[j]["kind"]
            same_fg = info[i]["fg"] != "unknown" and info[i]["fg"] == info[j]["fg"]
            if same_kind or same_fg:
                union(i, j)
    groups = defaultdict(list)
    for i in range(n):
        if info[i]["mat"] != "unknown":
            groups[find(i)].append(live[i])
    out = []
    for g in groups.values():
        if len(g) < 2:
            continue
        g = sorted(g, key=lambda e: (-len(e.get("members") or []), e.get("name", "")))[:RECHECK_MAX_CLASSES]
        if len(g) >= 2:
            out.append(g)
    return out


def _apply_member_changes(entries, moved_out, moved_in):
    """按移出/移入集合更新类别成员与候选组成员列表。

    移入的框保留其原来所在候选组的分组关系，避免不同来源的框被合成一条展示轨迹/示例组。
    """
    source_key = {}
    for e in entries:
        for grp in e.get("cand_members") or []:
            gid = id(grp)
            for oid in grp:
                source_key.setdefault(oid, gid)
    by_name = {e["name"]: e for e in entries}
    for name, e in by_name.items():
        out_set = moved_out.get(name, set())
        in_set = moved_in.get(name, set())
        if not out_set and not in_set:
            continue
        new_members = [i for i in (e.get("members") or []) if i not in out_set]
        for i in sorted(in_set):
            if i not in new_members:
                new_members.append(i)
        e["members"] = new_members
        mset = set(new_members)
        seen, newc = set(), []
        for grp in e.get("cand_members") or []:
            ng = [i for i in grp if i in mset and i not in seen]
            if ng:
                newc.append(ng)
                seen.update(ng)
        incoming = defaultdict(list)
        for i in sorted(in_set):
            if i not in mset or i in seen:
                continue
            key = source_key.get(i)
            incoming[key if key is not None else ("solo", i)].append(i)
        for key in sorted(incoming, key=lambda k: (isinstance(k, tuple), str(k))):
            ids = [i for i in incoming[key] if i not in seen]
            if ids:
                newc.append(ids)
                seen.update(ids)
        rest = [i for i in new_members if i not in seen]
        if rest:
            newc.append(rest)
        e["cand_members"] = newc


def _refine_confusable_classes(cfg, entries, obs_by_id, project_root, img_cache, ask_json,
                               on_log=None, w=8, cancel=None, progress=None):
    """样例图逐框复核：易混类组按类别示例图逐框重判，改类或转复核。

    各易混组由类别连通分量划分、互不相交，组间无依赖：把所有组的批次合并成一份
    任务一次性并发提交（并发度 w），完成后按组回放改类/复核结果。
    """
    groups = _confusable_groups(entries, obs_by_id)
    if not groups:
        return entries, 0, 0
    plans = []
    jobs = []
    for group in groups:
        base_imgs = []
        class_lines = []
        name_map = {}
        class_geom = {}
        for e in group:
            ms = [obs_by_id[i] for i in (e.get("members") or []) if i in obs_by_id]
            if ms:
                box = _median_box([m.get("box") for m in ms])
                cs = sorted(float(m["cluma"]) for m in ms if m.get("cluma") is not None)
                class_geom[e["name"]] = (
                    _box_aspect(box), cs[len(cs) // 2] if cs else None)
        img_no = 1
        for ci, e in enumerate(group, 1):
            samples = _entry_samples(e, obs_by_id, 2 if len(group) <= 4 else 1)
            if not samples:
                rep = _rep_obs_of(e, obs_by_id)
                samples = [rep] if rep else []
            imgs = []
            for s in samples:
                im = _obs_crop_im(s, img_cache, project_root)
                imgs.append(_prep_llm_crop(im) if im is not None
                            else Image.new("RGB", (64, 64), (128, 128, 128)))
            if not imgs:
                imgs = [Image.new("RGB", (64, 64), (128, 128, 128))]
            class_lines.append("- 类别%d：「%s」：%s；示例图=%s" % (
                ci, e["name"], _class_brief(e), _image_range_label(img_no, len(imgs))))
            base_imgs.extend(imgs)
            img_no += len(imgs)
            name_map[e["name"]] = e
            name_map.setdefault("__canon__" + _class_name_key(e["name"]), e)
        tasks = []
        for e in group:
            for oid in e.get("members") or []:
                o = obs_by_id.get(oid)
                if o is not None:
                    tasks.append((oid, e["name"], o))
        if not tasks:
            continue
        batches = [tasks[i:i + RECHECK_BATCH_SIZE]
                   for i in range(0, len(tasks), RECHECK_BATCH_SIZE)]
        gi = len(plans)
        plans.append({"base_imgs": base_imgs, "class_lines": class_lines,
                      "name_map": name_map, "class_geom": class_geom, "batches": batches})
        for bi in range(len(batches)):
            jobs.append((gi, bi))
    if not jobs:
        return entries, 0, 0
    if progress is not None:
        progress.update({"label": "归并回写与复核 · 易混类复判",
                         "done": 0, "total": len(jobs)})

    def _job(job):
        gi, bi = job
        plan = plans[gi]
        batch = plan["batches"][bi]
        test_lines = []
        imgs = list(plan["base_imgs"])
        cur = len(imgs) + 1
        for k, (oid, old_name, o) in enumerate(batch, 1):
            im = _obs_crop_im(o, img_cache, project_root)
            imgs.append(_prep_llm_crop(im) if im is not None
                        else Image.new("RGB", (64, 64), (128, 128, 128)))
            asp = _box_aspect(o.get("box") or [0, 0, 1, 1])
            test_lines.append("- 待判定 %d：原类别=%s；外框长短边比=%.2f；样例图=%s" % (
                k, old_name, _aspect_elongation(asp), _image_range_label(cur, 1)))
            cur += 1
        prompt = build_recheck_box_prompt(plan["class_lines"], test_lines, len(batch))
        try:
            obj = ask_json(cfg, prompt, imgs)
            return _parse_box_assignments(obj, len(batch))
        except Exception:
            return None

    res = _run_pool(jobs, _job, max(1, int(w)), cancel, progress, on_log, 10,
                    "易混类逐框复核")
    total_moves = 0
    total_reviews = 0
    total_failed = 0
    for gi, plan in enumerate(plans):
        name_map = plan["name_map"]
        class_geom = plan["class_geom"]
        moved_out, moved_in = defaultdict(set), defaultdict(set)
        moves = []
        reviews = []
        failed = 0
        for bi, batch in enumerate(plan["batches"]):
            r = res.get((gi, bi))
            if not isinstance(r, dict):
                failed += len(batch)
                continue
            for k, (oid, old_name, o) in enumerate(batch, 1):
                target = r.get(k)
                if not target:
                    failed += 1
                    continue
                target = str(target).strip()
                if target in ("待复核", "复核", "不确定", "unknown", "Unknown"):
                    reviews.append((oid, old_name))
                    continue
                te = name_map.get(target) or name_map.get(
                    "__canon__" + _class_name_key(target))
                if te is None:
                    failed += 1
                    continue
                if te["name"] != old_name:
                    old_e = name_map.get(old_name) or name_map.get(
                        "__canon__" + _class_name_key(old_name))
                    if old_e is not None and fine_grained_conflict(
                            old_name, old_e.get("meta"), te["name"], te.get("meta")):
                        # 手性/标识内容不同：不得改类，转复核
                        reviews.append((oid, old_name))
                        continue
                    # 形态/亮度硬校验：长短边比按旋转不变口径比较；非刚性/不规则类
                    # （如异形纸包揉皱/旋转后轮廓变化）取消长宽比门控，避免正确改类被拦下。
                    ga = class_geom.get(te["name"]) or (None, None)
                    oa = _box_aspect(o.get("box") or [0, 0, 1, 1])
                    oc = o.get("cluma")
                    skip_aspect = _entry_nonrigid(te) or (
                        old_e is not None and _entry_nonrigid(old_e))
                    if ga[0] is not None and not skip_aspect and not _aspects_compatible(
                            oa, ga[0], RECHECK_ASPECT_RATIO_MAX):
                        failed += 1
                        continue
                    if (oc is not None and ga[1] is not None
                            and abs(float(oc) - float(ga[1])) > RECHECK_LUMA_DIFF_MAX):
                        failed += 1
                        continue
                    moves.append((oid, old_name, te["name"]))
        for oid, old_name, new_name in moves:
            moved_out[old_name].add(oid)
            moved_in[new_name].add(oid)
        for oid, old_name in reviews:
            moved_out[old_name].add(oid)
            o = obs_by_id.get(oid)
            if o is not None:
                o["review"].append("样例图逐框复核无法确认类别，待复核")
        _apply_member_changes(entries, moved_out, moved_in)
        total_moves += len(moves)
        total_reviews += len(reviews)
        total_failed += failed
    new_entries = [e for e in entries if e.get("members")]
    if on_log and (total_moves or total_reviews or total_failed):
        on_log("样例图逐框复核：改类 %d 框，转复核 %d 框，保留原类 %d 框"
               % (total_moves, total_reviews, total_failed))
    return new_entries, total_moves, total_reviews


def _rebalance_visual_outliers(entries, obs_by_id, on_log=None):
    """易混类视觉一致性校正：按各类中心亮度+旋转不变长短边比原型，把明显离群的框归回更接近的类。

    只处理差距悬殊的明显离群框；非刚性/不规则类忽略长短边比，避免旋转/揉皱造成误移。
    """
    groups = _confusable_groups(entries, obs_by_id)
    if not groups:
        return entries, 0
    total_moved = 0
    for group in groups:
        proto = {}
        nonrigid_map = {}
        meta_of = {e["name"]: e.get("meta") or {} for e in group}
        for e in group:
            nonrigid_map[e["name"]] = _entry_nonrigid(e)
            ms = [obs_by_id[i] for i in (e.get("members") or []) if i in obs_by_id]
            cs = sorted(float(m["cluma"]) for m in ms if m.get("cluma") is not None)
            aps = sorted(_aspect_elongation(_box_aspect(m.get("box") or [0, 0, 1, 1]))
                         for m in ms)
            if cs and aps:
                proto[e["name"]] = (cs[len(cs) // 2], aps[len(aps) // 2])
        if len(proto) < 2:
            continue
        names = list(proto)
        moves = []
        for e in group:
            cur = e["name"]
            if cur not in proto:
                continue
            for oid in e.get("members") or []:
                o = obs_by_id.get(oid)
                if o is None or o.get("cluma") is None:
                    continue
                cl = float(o["cluma"])
                le = math.log(max(_aspect_elongation(
                    _box_aspect(o.get("box") or [0, 0, 1, 1])), 1e-6))
                ds = {}
                for n in names:
                    luma_part = abs(cl - proto[n][0]) / REBALANCE_LUMA_SCALE
                    if nonrigid_map.get(cur) or nonrigid_map.get(n):
                        asp_part = 0.0
                    else:
                        asp_part = abs(le - math.log(max(proto[n][1], 1e-6))) / REBALANCE_ASPECT_SCALE
                    ds[n] = luma_part + asp_part
                others = sorted((n for n in names if n != cur), key=lambda n: ds[n])
                if not others:
                    continue
                best = others[0]
                if (ds[cur] > REBALANCE_MOVE_FAR and ds[best] < REBALANCE_MOVE_NEAR
                        and ds[best] * REBALANCE_MOVE_RATIO < ds[cur]
                        and not fine_grained_conflict(cur, meta_of.get(cur),
                                                      best, meta_of.get(best))):
                    moves.append((oid, cur, best))
        if not moves:
            continue
        moved_out, moved_in = defaultdict(set), defaultdict(set)
        for oid, a, b in moves:
            moved_out[a].add(oid)
            moved_in[b].add(oid)
        _apply_member_changes(entries, moved_out, moved_in)
        total_moved += len(moves)
    if on_log and total_moved:
        on_log("视觉一致性校正：移动 %d 框" % total_moved)
    return [e for e in entries if e.get("members")], total_moved