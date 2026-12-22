"""纸包归位与校正：易混纸包类按样例图逐框重判，并按亮度/长宽比原型校正离群框。"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from PIL import Image

from .prompts import build_box_classify_prompt
from .geometry import _run_pool
from .imaging import _obs_crop_im, _prep_llm_crop
from .kindmerge import _material_cat, _box_aspect, _aspects_compatible
from ._shared import (
    _class_name_key,
    _entry_samples,
    _image_range_label,
    _median_box,
    _rep_obs_of,
)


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


def _is_paper_packaging_entry(entry, obs_by_id):
    members = [obs_by_id[i] for i in (entry.get("members") or []) if i in obs_by_id]
    if not members:
        return False
    meta = entry.get("meta") or {}
    mat = _material_cat(meta)
    if mat == "unknown":
        cats = Counter(_material_cat(o.get("meta") or {}) for o in members)
        mat = cats.most_common(1)[0][0] if cats else "unknown"
    if mat != "纸":
        return False
    text = " ".join([
        str(entry.get("name") or ""), str(entry.get("desc") or ""),
        str(meta.get("form") or ""), str(meta.get("function") or ""),
    ])
    return any(w in text for w in ("包", "袋", "包装", "衬垫", "包裹"))


def _refine_paper_packaging(cfg, entries, obs_by_id, project_root, img_cache, ask_json,
                            on_log=None, w=8, cancel=None, progress=None):
    """样例图逐框归位：易混纸包类按类别示例图逐框重判，改类或转复核。"""
    paper = [e for e in entries if _is_paper_packaging_entry(e, obs_by_id)]
    if len(paper) < 2:
        return entries, 0, 0
    base_imgs = []
    class_lines = []
    name_map = {}
    class_geom = {}
    for e in paper:
        ms = [obs_by_id[i] for i in (e.get("members") or []) if i in obs_by_id]
        if ms:
            box = _median_box([m.get("box") for m in ms])
            cs = sorted(float(m["cluma"]) for m in ms if m.get("cluma") is not None)
            class_geom[e["name"]] = (
                _box_aspect(box), cs[len(cs) // 2] if cs else None)
    img_no = 1
    for ci, e in enumerate(paper, 1):
        samples = _entry_samples(e, obs_by_id, 2 if len(paper) <= 4 else 1)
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
    for e in paper:
        for oid in e.get("members") or []:
            o = obs_by_id.get(oid)
            if o is not None:
                tasks.append((oid, e["name"], o))
    if not tasks:
        return entries, 0, 0
    batch_size = 8
    batches = [tasks[i:i + batch_size] for i in range(0, len(tasks), batch_size)]

    def _job(bi):
        batch = batches[bi]
        test_lines = []
        imgs = list(base_imgs)
        cur = len(base_imgs) + 1
        for k, (oid, old_name, o) in enumerate(batch, 1):
            im = _obs_crop_im(o, img_cache, project_root)
            imgs.append(_prep_llm_crop(im) if im is not None
                        else Image.new("RGB", (64, 64), (128, 128, 128)))
            asp = _box_aspect(o.get("box") or [0, 0, 1, 1])
            test_lines.append("- 待判定 %d：原类别=%s；框长宽比=%.2f；样例图=%s" % (
                k, old_name, asp, _image_range_label(cur, 1)))
            cur += 1
        prompt = build_box_classify_prompt(class_lines, test_lines, len(batch))
        try:
            obj = ask_json(cfg, prompt, imgs)
            return _parse_box_assignments(obj, len(batch))
        except Exception:
            return None

    res = _run_pool(list(range(len(batches))), _job, min(max(1, int(w)), 8),
                    cancel, progress, on_log, 10, "样例图逐框归位")
    moves = []
    reviews = []
    failed = 0
    for bi, batch in enumerate(batches):
        r = res.get(bi)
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
                # 形态/亮度硬校验：长条包与扁平包、深色揉皱袋与亮色扁平包长宽比或亮度相差过大，
                # 即使模型判错也不允许改类，避免归位阶段把整类箱子换乱。
                ga = class_geom.get(te["name"]) or (None, None)
                oa = _box_aspect(o.get("box") or [0, 0, 1, 1])
                oc = o.get("cluma")
                if ga[0] is not None and not _aspects_compatible(oa, ga[0], 1.45):
                    failed += 1
                    continue
                if (oc is not None and ga[1] is not None
                        and abs(float(oc) - float(ga[1])) > 45):
                    failed += 1
                    continue
                moves.append((oid, old_name, te["name"]))
    by_name = {e["name"]: e for e in entries}
    moved_out, moved_in = {}, {}
    for oid, old_name, new_name in moves:
        moved_out.setdefault(old_name, set()).add(oid)
        moved_in.setdefault(new_name, set()).add(oid)
    for oid, old_name in reviews:
        moved_out.setdefault(old_name, set()).add(oid)
        o = obs_by_id.get(oid)
        if o is not None:
            o["review"].append("样例图逐框归位无法确认纸包类别，待复核")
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
        rest = [i for i in new_members if i not in seen]
        if rest:
            newc.append(rest)
        e["cand_members"] = newc
    # 归位后可能把某些纸包类全部移空，必须连带清掉空类（否则会残留 0 框的类别名）
    new_entries = [e for e in entries if e.get("members")]
    if on_log and (moves or reviews or failed):
        on_log("样例图逐框归位：改类 %d 框，转复核 %d 框，保留原类 %d 框"
               % (len(moves), len(reviews), failed))
    return new_entries, len(moves), len(reviews)


def _rebalance_paper_outliers(entries, obs_by_id, on_log=None):
    """纸包类视觉一致性校正：按各类中心亮度+长宽比原型，把明显离群的框归回更接近的纸包类。

    只处理差距悬殊的明显离群框（如深色揉皱袋整框落在亮色扁平纸包类里），避免大模型偶发误分组残留。
    """
    paper = [e for e in entries if _is_paper_packaging_entry(e, obs_by_id)]
    if len(paper) < 2:
        return entries, 0
    proto = {}
    for e in paper:
        ms = [obs_by_id[i] for i in (e.get("members") or []) if i in obs_by_id]
        cs = sorted(float(m["cluma"]) for m in ms if m.get("cluma") is not None)
        aps = sorted(_box_aspect(m.get("box") or [0, 0, 1, 1]) for m in ms)
        if cs and aps:
            proto[e["name"]] = (cs[len(cs) // 2], aps[len(aps) // 2])
    if len(proto) < 2:
        return entries, 0
    names = list(proto)
    by_name = {e["name"]: e for e in paper}
    moves = []
    for e in paper:
        for oid in e.get("members") or []:
            o = obs_by_id.get(oid)
            if o is None or o.get("cluma") is None:
                continue
            cl = float(o["cluma"])
            la = math.log(max(_box_aspect(o.get("box") or [0, 0, 1, 1]), 1e-6))
            ds = {n: abs(cl - proto[n][0]) / 60.0
                  + abs(la - math.log(max(proto[n][1], 1e-6))) / 0.35 for n in names}
            cur = e["name"]
            others = sorted((n for n in names if n != cur), key=lambda n: ds[n])
            if not others:
                continue
            best = others[0]
            if ds[cur] > 1.35 and ds[best] < 0.9 and ds[best] * 2.0 < ds[cur]:
                moves.append((oid, cur, best))
    if not moves:
        return entries, 0
    moved_out, moved_in = defaultdict(set), defaultdict(set)
    for oid, a, b in moves:
        moved_out[a].add(oid)
        moved_in[b].add(oid)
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
        rest = [i for i in new_members if i not in seen]
        if rest:
            newc.append(rest)
        e["cand_members"] = newc
    if on_log:
        on_log("纸包视觉一致性校正：移动 %d 框" % len(moves))
    return [e for e in entries if e.get("members")], len(moves)
