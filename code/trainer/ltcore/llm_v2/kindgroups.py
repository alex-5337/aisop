# -*- coding: utf-8 -*-
"""定名后当场合并：按相似度/同标识跨品类分组一次完成归并、规范命名与假类剔除。

替代「逐轨迹命名 → 全局跨类归并 → 小样本单独裁决 → 易混类逐框复判」的多段串联：
命名完成后把可能同物的候选类分组（可跨初判品类，组上限 12 类、样例图上限 16 张），
一次调用完成同物合并、统一命名与假类剔除；之后只做确定性的外观/实例一致性兜底。
"""
from __future__ import annotations

import hashlib
import json
import re

from PIL import Image

from ._shared import MAX_MERGE_IMAGES, _entry_samples, _image_range_label, _obs_sig_part
from .dictionary import (handedness_of, is_package_material, label_content_of,
                         normalize_kind)
from .geometry import _run_pool
from .globalmerge import (
    GLOBAL_BOX_IOU,
    GLOBAL_IMG_DIST,
    MAX_GLOBAL_MERGE_GROUP,
    _apply_global_merge,
    _class_prompt_line,
    _class_summary,
    _merge_same_name,
    merge_marked_variants,
)
from .imaging import _obs_crop_im, _prep_llm_crop
from .kindmerge import EMB_MATCH_MIN, _hash_dist_safe, parse_kind_classes
from .prompts import KIND_GROUP_MERGE_PROMPT, build_kind_group_prompt


def _name_bigrams(name):
    s = re.sub(r"[\s\-_/]+", "", str(name or ""))
    return {s[i:i + 2] for i in range(len(s) - 1)} if len(s) >= 2 else set()


def _name_similar(a, b):
    A, B = _name_bigrams(a), _name_bigrams(b)
    if not A or not B:
        return 0.0
    return len(A & B) / float(len(A | B))


def _labels_compatible(ea, eb):
    """同标识或组合标识（T / T、H / T与U）兼容；清晰不同字母/内容不兼容。

    软包装物表面标签只是附属标记，彼此一律兼容，便于进入同一归并组。
    """
    if (is_package_material(ea.get("name"), ea.get("meta"))
            and is_package_material(eb.get("name"), eb.get("meta"))):
        return True
    la = label_content_of(ea.get("name"), ea.get("meta"))
    lb = label_content_of(eb.get("name"), eb.get("meta"))
    if not la or not lb:
        return False
    if la == lb:
        return True
    ba = str(ea.get("name") or "") + " " + str((ea.get("meta") or {}).get("structure") or "")
    bb = str(eb.get("name") or "") + " " + str((eb.get("meta") or {}).get("structure") or "")
    return la in bb or lb in ba


def _iou_xywh(a, b):
    ax, ay, aw, ah = [float(v) for v in a[:4]]
    bx, by, bw, bh = [float(v) for v in b[:4]]
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    return inter / max(1e-12, aw * ah + bw * bh - inter)


def _cross_groups(entries, obs_by_id, max_group=MAX_GLOBAL_MERGE_GROUP):
    """跨初判品类找可能同物的候选组：外观/位置/属性相近，或同标识/组合标识，或名称高度相似。"""
    n = len(entries)
    if n < 2:
        return []
    sums = [_class_summary(e, obs_by_id) for e in entries]
    edges = []
    for i in range(n):
        si = sums[i]
        ei = entries[i]
        for j in range(i + 1, n):
            sj = sums[j]
            ej = entries[j]
            left = obs_by_id[ei["members"][0]].get("unspsc") if ei.get("members") else None
            right = obs_by_id[ej["members"][0]].get("unspsc") if ej.get("members") else None
            if left and right and left != right:
                continue
            mat_compat = (si["mat"] == "unknown" or sj["mat"] == "unknown"
                          or si["mat"] == sj["mat"])
            if not mat_compat:
                continue
            hd = _hash_dist_safe(si["hash"], sj["hash"])
            iv = _iou_xywh(si["box"], sj["box"])
            score = 0.0
            ok = False
            if hd <= GLOBAL_IMG_DIST:
                ok = True
                score += float(GLOBAL_IMG_DIST - hd)
            if iv >= GLOBAL_BOX_IOU:
                ok = True
                score += iv * 30.0
            ea, eb = si.get("emb"), sj.get("emb")
            if ea is not None and eb is not None:
                sim = float(sum(float(x) * float(y) for x, y in zip(ea, eb)))
                if sim >= EMB_MATCH_MIN:
                    ok = True
                    score += sim * 20.0
            mat_ok = si["mat"] != "unknown" and si["mat"] == sj["mat"]
            fg_ok = si["fg"] != "unknown" and si["fg"] == sj["fg"]
            shape_ok = (si["shape"] == "unknown" or sj["shape"] == "unknown"
                        or si["shape"] == sj["shape"] or si.get("nonrigid") or sj.get("nonrigid"))
            if mat_ok and fg_ok and shape_ok:
                ok = True
                score += 12.0
            if mat_compat and _labels_compatible(ei, ej):
                ok = True
                score += 18.0
            nj = _name_similar(ei.get("name"), ej.get("name"))
            if mat_compat and nj >= 0.34:
                ok = True
                score += nj * 15.0
            if ok:
                edges.append((score, i, j))
    edges.sort(key=lambda x: -x[0])
    parent = list(range(n))
    size = [1] * n

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for _score, i, j in edges:
        ri, rj = find(i), find(j)
        if ri == rj or size[ri] + size[rj] > max_group:
            continue
        parent[rj] = ri
        size[ri] += size[rj]
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return sorted([sorted(g) for g in groups.values() if len(g) > 1], key=lambda g: g[0])


def _kind_of(entry, kind_list):
    meta = entry.get("meta") or {}
    k = normalize_kind(meta.get("kind", ""), entry.get("name", ""), kind_list)
    return k or str(entry.get("bucket_kind") or "").strip() or "未定"


def _samples_per(n_group):
    for per, cap in ((3, 5), (2, 8)):
        if n_group <= cap and n_group * per <= MAX_MERGE_IMAGES:
            return per
    return 1


def _kg_sig(cfg, group, entries, obs_by_id, samples_per, kind_label):
    parts = []
    for idx in group:
        ent = entries[idx]
        samples = _entry_samples(ent, obs_by_id, samples_per)
        parts.append({"name": ent.get("name"), "meta": ent.get("meta"),
                      "aliases": ent.get("aliases"), "members": ent.get("members"),
                      "samples": [_obs_sig_part(s) for s in samples]})
    payload = {"model": cfg.get("model"),
               "prompt": (cfg.get("v2_kind_merge_prompt") or "").strip() or KIND_GROUP_MERGE_PROMPT,
               "kind": kind_label, "samples_per": samples_per, "classes": parts}
    return hashlib.md5(json.dumps(payload, ensure_ascii=False, sort_keys=True,
                                  default=str).encode("utf-8")).hexdigest()


def _kg_job(cfg, kind_label, group, entries, obs_by_id, samples_per, img_cache,
            project_root, ask_json, cache=None, pid=None):
    sig = key = None
    if cache is not None and pid:
        sig = _kg_sig(cfg, group, entries, obs_by_id, samples_per, kind_label)
        all_ids = [i for idx in group for i in (entries[idx].get("members") or [])]
        key = "v2kgroup:%d" % (min(all_ids) if all_ids else 0)
        try:
            hit = cache.inv_cache_get(pid, key, sig)
        except Exception:
            hit = None
        if hit is not None and isinstance(hit[2], dict) and isinstance(hit[2].get("obj"), dict):
            return hit[2]["obj"]
    lines, sample_lists, img_no = [], [], 1
    for k, idx in enumerate(group):
        ent = entries[idx]
        samples = _entry_samples(ent, obs_by_id, samples_per)
        sample_lists.append(samples)
        n_imgs = max(1, len(samples))
        lines.append(_class_prompt_line(k + 1, ent, obs_by_id)
                     + "；样例图=" + _image_range_label(img_no, n_imgs))
        img_no += n_imgs
    prompt = build_kind_group_prompt(
        kind_label, lines, img_count=max(1, img_no - 1), total_candidates=len(group),
        base_prompt=(cfg.get("v2_kind_merge_prompt") or "").strip() or KIND_GROUP_MERGE_PROMPT)
    imgs = []
    for samples in sample_lists:
        if not samples:
            imgs.append(Image.new("RGB", (64, 64), (128, 128, 128)))
            continue
        for s in samples:
            im = _obs_crop_im(s, img_cache, project_root)
            imgs.append(_prep_llm_crop(im) if im is not None
                        else Image.new("RGB", (64, 64), (128, 128, 128)))
    obj = ask_json(cfg, prompt, imgs)
    if cache is not None and pid and isinstance(obj, dict):
        try:
            cache.inv_cache_put(pid, key, sig, [], {}, {"obj": obj})
        except Exception:
            pass
    return obj


def _is_fine_grained(entry):
    return bool(label_content_of(entry.get("name"), entry.get("meta"))) or bool(
        handedness_of(entry.get("name"), entry.get("meta")))


def _can_drop(entry, obs_by_id, min_boxes=8, min_frames=5):
    """只允许剔除「非标签/手性特征的小样本」假类；大样本或标签/手性类不得被模型误删。"""
    if _is_fine_grained(entry):
        return False
    ms = [obs_by_id[i] for i in (entry.get("members") or []) if i in obs_by_id]
    nf = len({o.get("frame") for o in ms})
    return not (len(ms) >= min_boxes and nf >= min_frames)


def _apply_kind_group(group, obj, entries, obs_by_id, kind_list, kinds_new,
                      dropped_out, on_log=None):
    """应用一组同品类合并结果：返回 (替换条目列表, 是否变化)；无效结果保留原类。"""
    if not isinstance(obj, dict):
        return [entries[i] for i in group], False
    parsed = parse_kind_classes(obj, len(group))
    if not parsed:
        return [entries[i] for i in group], False
    in_class = set()
    for cl in parsed:
        for gid in cl.get("groups") or []:
            try:
                si = int(gid) - 1
            except Exception:
                continue
            if 0 <= si < len(group):
                in_class.add(si)
    drop_ids = set()
    raw_drop = obj.get("dropped") or []
    if not isinstance(raw_drop, list):
        raw_drop = [raw_drop]
    for x in raw_drop:
        try:
            si = int(str(x).strip()) - 1
        except Exception:
            continue
        if (0 <= si < len(group) and si not in in_class
                and _can_drop(entries[group[si]], obs_by_id)):
            drop_ids.add(si)
    reason = str(obj.get("drop_reason") or "样例像假类或无法确认").strip()[:100]
    dropped_any = False
    for si in sorted(drop_ids):
        ent = entries[group[si]]
        ms = [obs_by_id[i] for i in (ent.get("members") or []) if i in obs_by_id]
        dropped_out.append({
            "name": ent.get("name") or "", "members": list(ent.get("members") or []),
            "reason": "同品类合并剔除「%s」（%s），需人工确认" % (ent.get("name") or "", reason),
        })
        for o in ms:
            o["review_handled"] = True
        dropped_any = True
    kept_local = [si for si in range(len(group)) if si not in drop_ids]
    if not kept_local:
        return [], dropped_any
    remap = {si: ni + 1 for ni, si in enumerate(kept_local)}
    out_classes = []
    for cl in parsed:
        srcs = []
        for gid in cl.get("groups") or []:
            si = int(gid) - 1
            if si in remap and remap[si] not in srcs:
                srcs.append(remap[si])
        if srcs:
            # 解析后的标准字段是 groups。另写 sources 会让二次解析仍读到剔除前的旧编号。
            out_classes.append({**cl, "groups": srcs})
    if not out_classes:
        return [entries[i] for i in group], dropped_any
    kept_entries = [entries[group[si]] for si in kept_local]
    new_entries = _apply_global_merge(
        kept_entries, {0: {"classes": out_classes}}, [list(range(len(kept_entries)))],
        obs_by_id, kind_list, kinds_new, on_log=on_log, log_prefix="同品类合并",
        enforce_essence=False)
    changed = dropped_any or len(new_entries) < len(group) or any(
        str(e.get("name") or "") != str(entries[group[kept_local[j]]].get("name") or "")
        for j, e in enumerate(new_entries) if j < len(kept_local))
    return new_entries, changed


def merge_kind_groups(cfg, entries, obs_by_id, kind_list, kinds_new, img_cache,
                      project_root, ask_json, w, cancel, progress=None, on_log=None,
                      cache=None, pid=None):
    """按 kind 分桶做同品类合并/规范命名/假类剔除，返回 (条目列表, 剔除条目, 统计)。"""
    stats = {"groups": 0, "calls": 0, "merged_groups": 0,
             "dropped_classes": 0, "dropped_boxes": 0}
    dropped_out = []
    entries = _merge_same_name(list(entries or []))
    input_classes = len(entries)
    if len(entries) > 1:
        for _round in range(2):
            job_groups = _cross_groups(entries, obs_by_id)
            job_kinds = []
            for g in job_groups:
                ks = sorted({_kind_of(entries[i], kind_list) for i in g})
                job_kinds.append("、".join(ks))
            if not job_groups:
                break
            if progress is not None:
                progress.update({"stage": "writeback",
                                 "label": "定名并合并 · 同类归并",
                                 "done": 0, "total": len(job_groups)})
            if on_log:
                on_log("定名后合并：%d 组候选（可跨初判品类），开始归并…" % len(job_groups))
            stats["groups"] += len(job_groups)

            def _job(gi):
                g = job_groups[gi]
                per = _samples_per(len(g))
                return _kg_job(cfg, job_kinds[gi], g, entries, obs_by_id, per,
                               img_cache, project_root, ask_json, cache=cache, pid=pid)

            gres = _run_pool(list(range(len(job_groups))), _job, max(1, int(w)), cancel,
                             progress, on_log, 5, "同品类归并")
            if cancel is not None and cancel.is_set():
                raise _Cancelled()
            stats["calls"] += len(job_groups)
            repl_by_first, skip_by_first = {}, {}
            any_change = False
            for gi, g in enumerate(job_groups):
                r = gres.get(gi)
                if isinstance(r, Exception):
                    if on_log:
                        on_log("同品类合并调用失败，保留原类：%s" % str(r)[:120])
                    continue
                new_list, changed = _apply_kind_group(
                    g, r, entries, obs_by_id, kind_list, kinds_new, dropped_out,
                    on_log=on_log)
                if changed:
                    stats["merged_groups"] += 1
                    any_change = True
                repl_by_first[g[0]] = new_list
                skip_by_first[g[0]] = set(g)
            out = []
            for idx, ent in enumerate(entries):
                if idx in repl_by_first:
                    out.extend(repl_by_first[idx])
                    continue
                if any(idx in s and idx != min(s) for s in skip_by_first.values()):
                    continue
                out.append(ent)
            entries = _merge_same_name([e for e in out if e.get("members")])
            if not any_change:
                break
    for de in dropped_out:
        stats["dropped_classes"] += 1
        stats["dropped_boxes"] += len(de.get("members") or [])
    entries = _merge_same_name([e for e in entries if e.get("members")])
    entries = merge_marked_variants(entries, obs_by_id, on_log)
    if on_log and (stats["groups"] or stats["dropped_classes"]):
        on_log("定名后合并完成：%d 组调用，%d 类 → %d 类（剔除假类 %d 类/%d 框）"
               % (stats["calls"], input_classes, len(entries),
                  stats["dropped_classes"], stats["dropped_boxes"]))
    return entries, dropped_out, stats
