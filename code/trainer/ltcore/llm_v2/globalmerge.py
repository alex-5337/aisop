"""跨品类归并：同名/近名合并、全局重复分组、强重复类归并与归并结果落地。"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from statistics import median

import numpy as np
from PIL import Image

from ..config import ONTOLOGY_FIELDS, is_invalid_kind, is_valid_new_kind
from ..llm import _iou
from .geometry import _run_pool
from .prompts import CLASS_MERGE_PROMPT, build_class_merge_prompt
from .imaging import _obs_crop_im, _prep_llm_crop
from .dictionary import (_definition_of, normalize_kind, fine_grained_conflict,
                         handedness_of, is_package_material, label_content_of,
                         same_identity_marks)
from .kindmerge import (
    EMB_MATCH_MIN,
    parse_kind_classes,
    summarize_meta,
    _material_cat,
    _primary_shape,
    _func_group,
    _hash_dist_safe,
    _box_aspect,
    _aspect_bin_value,
    _aspects_compatible,
    _aspect_elongation,
    _mean_emb,
    is_nonrigid_form,
    material_cats,
)
from ._shared import (
    MAX_MERGE_IMAGES,
    _append_unique,
    _Cancelled,
    _class_name_key,
    _entry_samples,
    _image_range_label,
    _match_class_name,
    _median_box,
    _obs_sig_part,
    _rep_obs_of,
)

GLOBAL_IMG_DIST = 45
GLOBAL_BOX_IOU = 0.35
MAX_GLOBAL_MERGE_GROUP = 12
GLOBAL_SAMPLES_PER_CLASS = 3
MARK_MIN_SIM = 0.92
MARK_MIN_VIEWS = 2
PRINT_MIN_SIM = 0.96
PRINT_MAX_HASH_DIST = 32
PRINT_TYPES = ("二维码", "条码")
STRUCTURE_MIN_FRAMES = 8
STRUCTURE_MIN_SHARE = 0.70
STRUCTURE_MAX_OTHER_SHARE = 0.30
STRUCTURE_FEATURES = (
    ("接头", "插头", "接口", "连接头", "端子", "磁环", "接线盒"),
    ("通孔", "安装孔", "圆孔", "孔洞"),
    ("卡槽", "凹槽", "沟槽"),
    ("分隔", "分格", "隔层"),
    ("把手", "提手", "手柄"),
)
STRUCTURE_NEGATION = re.compile(r"(?:无|不带|未见|没有|看不清)[^，,、。；]*")


def _inherit_fine_grained(target, other):
    """无内容类与有内容类合并时继承有内容一侧的类名/结构。

    防止「有内容→无内容→另一内容」的 launder 式跨内容合并：中间类必须 carrying 内容，
    后续否决才能识别。
    """
    tc = (handedness_of(target.get("name"), target.get("meta")),
          label_content_of(target.get("name"), target.get("meta")))
    oc = (handedness_of(other.get("name"), other.get("meta")),
          label_content_of(other.get("name"), other.get("meta")))
    if tc == ("", "") and oc != ("", ""):
        old = target["name"]
        target["name"] = other["name"]
        other["name"] = old
        om = other.get("meta") or {}
        if om.get("structure"):
            target.setdefault("meta", {})["structure"] = om["structure"]


def _merge_entries(target, other):
    if len(other.get("name", "")) < len(target.get("name", "")):
        old_target_name = target["name"]
        target["name"] = other["name"]
        other["name"] = old_target_name
    _inherit_fine_grained(target, other)
    old_name = other.get("name")
    if old_name and old_name != target["name"]:
        if old_name not in target.setdefault("aliases", []):
            target["aliases"].append(old_name)
    for a in other.get("aliases") or []:
        if a and a not in target["aliases"]:
            target["aliases"].append(a)
    t_members = list(target.get("members") or [])
    o_members = list(other.get("members") or [])
    if len(o_members) > len(t_members):
        target["meta"] = dict(other.get("meta") or target.get("meta") or {})
        target["bucket_kind"] = other.get("bucket_kind") or target.get("bucket_kind")
        if other.get("desc") and len(other["desc"]) > len(target.get("desc", "")):
            target["desc"] = other["desc"]
    else:
        for k, v in (other.get("meta") or {}).items():
            if v and not (target.get("meta") or {}).get(k):
                target.setdefault("meta", {})[k] = v
        if not target.get("desc") and other.get("desc"):
            target["desc"] = other["desc"]
    target["members"] = sorted(set(t_members) | set(o_members))
    target["cand_members"] = list(target.get("cand_members") or []) + list(
        other.get("cand_members") or [])
    target["fallback"] = bool(target.get("fallback")) and bool(other.get("fallback"))


def _absorb_entry(target, other):
    """把 other 并入 target，保留 target 的规范名与主要元数据。"""
    _inherit_fine_grained(target, other)
    old_name = str(other.get("name") or "").strip()
    if old_name and old_name != target.get("name"):
        if old_name not in target.setdefault("aliases", []):
            target["aliases"].append(old_name)
    for a in other.get("aliases") or []:
        if a and a not in target["aliases"]:
            target["aliases"].append(a)
    for k, v in (other.get("meta") or {}).items():
        if v and not (target.get("meta") or {}).get(k):
            target.setdefault("meta", {})[k] = v
    if not target.get("desc") and other.get("desc"):
        target["desc"] = other["desc"]
    target["members"] = sorted(set(target.get("members") or [])
                               | set(other.get("members") or []))
    target["cand_members"] = list(target.get("cand_members") or []) + list(
        other.get("cand_members") or [])
    target["fallback"] = bool(target.get("fallback")) and bool(other.get("fallback"))
    return target


def _merge_strong_duplicate_entries(entries, obs_by_id, on_log=None):
    """高置信强重复类归并：同材质、长宽比兼容、中位框重合且样例图片高度相似。"""
    out = list(entries or [])
    changed = True
    while changed:
        changed = False
        n = len(out)
        for i in range(n):
            if changed:
                break
            for j in range(i + 1, n):
                a, b = out[i], out[j]
                sa = _class_summary(a, obs_by_id)
                sb = _class_summary(b, obs_by_id)
                if (sa["mat"] != "unknown" and sb["mat"] != "unknown"
                        and sa["mat"] != sb["mat"]):
                    continue
                # 本质冲突否决：功能/形态/单根成束不同的两类即使框重合、图片相近也不得吞并
                # （如线缆搭在主机上导致中位框重合，旧逻辑会把线缆并进主机）
                if _class_essence_conflict([a, b], obs_by_id):
                    continue
                if not _aspects_compatible(_box_aspect(sa["box"]),
                                           _box_aspect(sb["box"])):
                    continue
                if _iou(sa["box"], sb["box"]) < 0.45:
                    continue
                ha = [o.get("hash") for o in _entry_samples(a, obs_by_id, 3)
                      if o.get("hash") is not None]
                hb = [o.get("hash") for o in _entry_samples(b, obs_by_id, 3)
                      if o.get("hash") is not None]
                if not ha or not hb:
                    continue
                if min(_hash_dist_safe(x, y) for x in ha for y in hb) > 40:
                    continue
                if len(a.get("members") or []) >= len(b.get("members") or []):
                    ti, oi = i, j
                else:
                    ti, oi = j, i
                target, other = out[ti], out[oi]
                keep_name = target.get("name")
                _absorb_entry(target, other)
                if on_log:
                    on_log("强重复类归并：「%s」+「%s」→「%s」"
                           % (keep_name, other.get("name"), target.get("name")))
                # 必须移除被吸收的一方，不能误删合并后的 target（target 可能排在后面）
                out.pop(oi)
                changed = True
                break
    return out


def _class_summary(entry, obs_by_id):
    members = [obs_by_id[i] for i in (entry.get("members") or []) if i in obs_by_id]
    rep = _rep_obs_of(entry, obs_by_id)
    meta = entry.get("meta") or {}
    return {
        "hash": rep.get("hash") if rep else None,
        "box": _median_box([o.get("box") for o in members]),
        "mat": _material_cat(meta),
        "shape": _primary_shape(meta.get("form", "")),
        "fg": _func_group(meta),
        "emb": _mean_emb(members),
        "nonrigid": is_nonrigid_form(entry.get("name"), entry.get("desc"),
                                     meta.get("form"), meta.get("structure"),
                                     meta.get("material")),
    }


def _class_essence_conflict(entries, obs_by_id):
    """归并前硬校验：来源类之间本质形态/长短边比/单根多股冲突则禁止合并。

    非刚性/不规则类（揉皱纸、软包装等）取消形态与长宽比硬门控，只保留单根/多股冲突。
    """
    # 3D视角不变性：同承载内容/同手性且同材质大类时，视为同一物料的不同面，
    # 视角/旋转造成的形态/长宽比差异不否决（治一物多名）；不同内容仍走下方否决。
    hands = {handedness_of(e.get("name"), e.get("meta")) for e in entries}
    labels = {label_content_of(e.get("name"), e.get("meta")) for e in entries}
    same_mark = ((len(labels) == 1 and "" not in labels)
                 or (len(hands) == 1 and "" not in hands))
    if same_mark:
        mats = {_material_cat(e.get("meta")) for e in entries}
        if len(mats) == 1 and "unknown" not in mats:
            return False
    shapes = set()
    aspect_bins = set()
    fgs = set()
    singles, bundles = 0, 0
    for e in entries:
        cs = _class_summary(e, obs_by_id)
        nonrigid = bool(cs.get("nonrigid"))
        s = cs.get("shape") or "unknown"
        if s != "unknown" and not nonrigid:
            shapes.add(s)
        fg = cs.get("fg") or "unknown"
        if fg != "unknown":
            fgs.add(fg)
        box = cs.get("box") if cs else None
        if not (box and any(float(v) > 0 for v in box[2:4])):
            box = e.get("box")
        if not nonrigid and box and any(float(v) > 0 for v in box[2:4]):
            aspect_bins.add(_aspect_bin_value(_box_aspect(box)))
        text = " ".join([
            str(e.get("name") or ""), str(e.get("desc") or ""),
            str((e.get("meta") or {}).get("form") or ""),
            str((e.get("meta") or {}).get("structure") or ""),
        ])
        is_bundle = any(w in text for w in ("多股", "线束", "线缆束", "成束", "缠绕成束", "盘绕"))
        is_single = any(w in text for w in ("单根", "单条", "单线", "单芯"))
        if is_bundle and not is_single:
            bundles += 1
        if is_single and not is_bundle:
            singles += 1
    if len(shapes) >= 2:
        return True
    if len(aspect_bins) >= 2:
        return True
    if len(fgs) >= 2:
        return True
    if singles and bundles:
        return True
    # 手性/标签内容否决：镜像件、不同承载内容（含有无之别）即使材质用途相同也不得合并
    for i in range(len(entries)):
        for j in range(i + 1, len(entries)):
            if fine_grained_conflict(entries[i].get("name"), entries[i].get("meta"),
                                     entries[j].get("name"), entries[j].get("meta")):
                return True
    return False


def _global_merge_groups(entries, obs_by_id):
    """找可能重复的类：图片相近 / 中位框重叠 / 同材质且同用途；按边分数联通且限制单组上限。"""
    n = len(entries)
    if n < 2:
        return []
    sums = [_class_summary(e, obs_by_id) for e in entries]
    edges = []
    for i in range(n):
        si = sums[i]
        for j in range(i + 1, n):
            sj = sums[j]
            hd = _hash_dist_safe(si["hash"], sj["hash"])
            iv = _iou(si["box"], sj["box"])
            if not (si.get("nonrigid") or sj.get("nonrigid")):
                if not _aspects_compatible(_box_aspect(si["box"]),
                                           _box_aspect(sj["box"])):
                    continue
            shape_ok = (si["shape"] == "unknown" or sj["shape"] == "unknown"
                        or si["shape"] == sj["shape"]
                        or si.get("nonrigid") or sj.get("nonrigid"))
            same_attr = (si["mat"] != "unknown" and si["mat"] == sj["mat"]
                         and si["fg"] != "unknown" and si["fg"] == sj["fg"]
                         and shape_ok)
            emb_sim = None
            ea, eb = si.get("emb"), sj.get("emb")
            if ea is not None and eb is not None:
                emb_sim = float(np.dot(ea, eb))
            emb_ok = emb_sim is not None and emb_sim >= EMB_MATCH_MIN
            if hd <= GLOBAL_IMG_DIST or iv >= GLOBAL_BOX_IOU or same_attr or emb_ok:
                score = 0.0
                if hd <= GLOBAL_IMG_DIST:
                    score += float(GLOBAL_IMG_DIST - hd)
                if iv >= GLOBAL_BOX_IOU:
                    score += iv * 30.0
                if same_attr:
                    score += 12.0
                if emb_ok:
                    score += emb_sim * 20.0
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
        if ri == rj:
            continue
        if size[ri] + size[rj] > MAX_GLOBAL_MERGE_GROUP:
            continue
        parent[rj] = ri
        size[ri] += size[rj]
    groups = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)
    return sorted([sorted(g) for g in groups.values() if len(g) > 1],
                  key=lambda g: g[0])


def _class_prompt_line(idx, entry, obs_by_id):
    members = [obs_by_id[i] for i in (entry.get("members") or []) if i in obs_by_id]
    frames_n = len({o.get("frame") for o in members})
    m = entry.get("meta") or {}
    bits = ["kind=%s" % (m.get("kind") or entry.get("bucket_kind") or "")]
    for field in ("material", "form", "structure", "function"):
        v = str(m.get(field, "") or "").strip()
        if v:
            bits.append("%s=%s" % (field, v))
    aliases = "/".join(entry.get("aliases") or [])
    return "- 类%d：name=%s；%s；样本=%d；帧数=%d；别名=%s" % (
        idx, entry.get("name", ""), "；".join(bits), len(members), frames_n, aliases)


def _class_merge_sig(cfg, group, merged, obs_by_id, samples_per):
    """全局归并单组调用的确定性签名：模型 + 提示词 + 各类属性/成员/样例图。"""
    parts = []
    for idx in group:
        ent = merged[idx]
        samples = _entry_samples(ent, obs_by_id, samples_per)
        parts.append({"name": ent.get("name"), "meta": ent.get("meta"),
                      "aliases": ent.get("aliases"), "members": ent.get("members"),
                      "samples": [_obs_sig_part(s) for s in samples]})
    payload = {"model": cfg.get("model"), "prompt": CLASS_MERGE_PROMPT,
               "samples_per": samples_per, "classes": parts}
    return hashlib.md5(json.dumps(payload, ensure_ascii=False, sort_keys=True,
                                  default=str).encode("utf-8")).hexdigest()


def _class_merge_job(cfg, group, merged, obs_by_id, samples_per, img_cache,
                     project_root, ask_json, cache=None, pid=None):
    """跨品类归并单组调用：汇总各类样例图与说明，交给模型判断哪些类同物。

    输入未变时复用缓存结果，不再重问大模型（省 token 并稳定命名）。
    """
    sig = key = None
    if cache is not None and pid:
        sig = _class_merge_sig(cfg, group, merged, obs_by_id, samples_per)
        all_ids = [i for idx in group for i in (merged[idx].get("members") or [])]
        key = "v2gmerge:%d" % (min(all_ids) if all_ids else 0)
        try:
            hit = cache.inv_cache_get(pid, key, sig)
        except Exception:
            hit = None
        if hit is not None and isinstance(hit[2], dict) and isinstance(hit[2].get("obj"), dict):
            return hit[2]["obj"]
    sample_lists = []
    lines = []
    img_no = 1
    for k, idx in enumerate(group):
        ent = merged[idx]
        samples = _entry_samples(ent, obs_by_id, samples_per)
        sample_lists.append(samples)
        n_imgs = max(1, len(samples))
        lines.append(_class_prompt_line(k + 1, ent, obs_by_id)
                     + "；样例图=" + _image_range_label(img_no, n_imgs))
        img_no += n_imgs
    prompt = build_class_merge_prompt(lines, img_count=max(1, img_no - 1))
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


def _distinct_structures(a, b, obs_by_id):
    """多次同帧出现、实测长短边比不同且结构特征稳定分离，才否决同义归并。"""
    groups = [[obs_by_id[i] for i in e["members"]
               if i in obs_by_id and obs_by_id[i].get("crop_aspect")] for e in (a, b)]
    frames = [{o["frame"] for o in group} for group in groups]
    if len(frames[0] & frames[1]) < STRUCTURE_MIN_FRAMES:
        return False
    aspects = [median(_aspect_elongation(o["crop_aspect"]) for o in group)
               for group in groups]
    if _aspects_compatible(*aspects):
        return False
    descriptions = [[STRUCTURE_NEGATION.sub("", o["meta"].get("structure", ""))
                     for o in group] for group in groups]
    for words in STRUCTURE_FEATURES:
        shares = [sum(any(w in text for w in words) for text in row) / len(row)
                  for row in descriptions]
        if max(shares) >= STRUCTURE_MIN_SHARE and min(shares) <= STRUCTURE_MAX_OTHER_SHARE:
            return True
    return False


def _matching_print_views(generic, printed, obs_by_id):
    """可见标签但未读出码型时，两侧至少各两帧有近重复图，且泛称类不得混入其他外观。"""
    gm, pm = generic["meta"], printed["meta"]
    if (not gm.get("kind") or gm["kind"] != pm.get("kind")
            or _material_cat(gm) != _material_cat(pm)
            or handedness_of(generic["name"], gm) != handedness_of(printed["name"], pm)):
        return False
    views = [[obs_by_id[i] for i in e["members"]] for e in (generic, printed)]
    matched = set()
    for o in views[0]:
        close = {p["frame"] for p in views[1]
                 if _hash_dist_safe(o.get("hash"), p.get("hash")) <= PRINT_MAX_HASH_DIST}
        if not close:
            return False
        matched.update(close)
    return len(matched) >= MARK_MIN_VIEWS


def merge_marked_variants(entries, obs_by_id, on_log=None):
    """对明确编号相同或漏读码型的分散类别，以多视图和逐框材质证据核对。"""
    by_mark = defaultdict(list)
    for e in entries:
        mark = label_content_of(e["name"], e.get("meta"))
        if mark and not is_package_material(e["name"], e.get("meta")):
            by_mark[mark].append(e)
    pairs = []
    for mark, group in by_mark.items():
        if mark.isascii() and mark.isalnum() and len(group) == 2:
            a, b = sorted(group, key=lambda e: -len(e["members"]))
            pairs.append((a, b, False))
    printed = [e for mark in PRINT_TYPES for e in by_mark.get(mark, [])]
    for b in by_mark.get("标签", []):
        matches = [a for a in printed if _matching_print_views(b, a, obs_by_id)]
        if len(matches) == 1:
            pairs.append((matches[0], b, True))
    absorbed = set()
    for a, b, inferred_print in pairs:
        if _lenient_conflict([a, b], obs_by_id, inferred_print=inferred_print):
            continue
        sa, sb = _class_summary(a, obs_by_id), _class_summary(b, obs_by_id)
        if sa["shape"] == "unknown" or sa["shape"] != sb["shape"]:
            continue
        threshold = PRINT_MIN_SIM if inferred_print else MARK_MIN_SIM
        if sa["emb"] is None or sb["emb"] is None or float(sa["emb"] @ sb["emb"]) < threshold:
            continue
        views = [[obs_by_id[i] for i in e["members"]] for e in (a, b)]
        frames = [{o["frame"] for o in row} for row in views]
        if frames[0] & frames[1]:
            continue
        if any(len({o["frame"] for o in row if o.get("emb") is not None}) < MARK_MIN_VIEWS
               for row in views):
            continue
        if any(sum(sa["mat"] in material_cats(o["meta"].get("material")) for o in row)
               <= len(row) / 2 for row in views):
            continue
        _absorb_entry(a, b)
        absorbed.add(b["name"])
        if on_log:
            on_log("标识及裁图一致：「%s」并入「%s」" % (b["name"], a["name"]))
    return [e for e in entries if e["name"] not in absorbed]


def _lenient_conflict(entries, obs_by_id, *, inferred_print=False):
    """同品类合并时核对标识、手性、包装形态和多帧稳定的结构差异。"""
    for i in range(len(entries)):
        for j in range(i + 1, len(entries)):
            ea, eb = entries[i], entries[j]
            if _distinct_structures(ea, eb, obs_by_id):
                return True
            packaging_pair = (is_package_material(ea.get("name"), ea.get("meta"))
                              and is_package_material(eb.get("name"), eb.get("meta")))
            if packaging_pair:
                ma = _material_cat(ea.get("meta"))
                mb = _material_cat(eb.get("meta"))
                if ma != "unknown" and mb != "unknown" and ma != mb:
                    return True
                sa = _primary_shape((ea.get("meta") or {}).get("form", ""))
                sb = _primary_shape((eb.get("meta") or {}).get("form", ""))
                if sa != "unknown" and sb != "unknown" and sa != sb:
                    return True
            if not inferred_print and not same_identity_marks(
                    ea.get("name"), ea.get("meta"), eb.get("name"), eb.get("meta")):
                return True
    singles = bundles = 0
    for e in entries:
        text = " ".join([
            str(e.get("name") or ""), str(e.get("desc") or ""),
            str((e.get("meta") or {}).get("form") or ""),
            str((e.get("meta") or {}).get("structure") or ""),
        ])
        is_bundle = any(w in text for w in ("多股", "线束", "线缆束", "成束", "缠绕成束", "盘绕"))
        is_single = any(w in text for w in ("单根", "单条", "单线", "单芯"))
        if is_bundle and not is_single:
            bundles += 1
        if is_single and not is_bundle:
            singles += 1
    return bool(singles and bundles)


def _apply_global_merge(merged, group_results, groups, obs_by_id, kind_list,
                        kinds_new, on_log=None, log_prefix="跨品类归并",
                        enforce_essence=True):
    if not groups:
        return merged
    idx_group = {}
    for gi, g in enumerate(groups):
        for idx in g:
            idx_group[idx] = gi
    handled = set()
    out = []
    for idx, ent in enumerate(merged):
        gi = idx_group.get(idx)
        if gi is None:
            out.append(ent)
            continue
        if gi in handled:
            continue
        handled.add(gi)
        group = groups[gi]
        r = group_results.get(gi)
        if isinstance(r, Exception):
            if on_log:
                on_log("%s调用失败，保留原类别：%s" % (log_prefix, str(r)[:120]))
            for j in group:
                out.append(merged[j])
            continue
        parsed = parse_kind_classes(r, len(group))
        if not parsed:
            for j in group:
                out.append(merged[j])
            continue
        assigned = {}
        new_specs = []
        for cl in parsed:
            srcs = []
            for gid in cl.get("groups") or []:
                si = int(gid) - 1
                if 0 <= si < len(group) and si not in assigned:
                    assigned[si] = True
                    srcs.append(si)
            if srcs:
                new_specs.append((cl, srcs))
        proposed = Counter(_class_name_key(cl["name"]) for cl, _ in new_specs)
        new_entries = []
        for cl, srcs in new_specs:
            src_entries = [merged[group[si]] for si in srcs]
            if len(src_entries) > 1:
                # 不整组连坐否决：按本质形态/长宽比/单根多股把来源类分成兼容子组，
                # 最大兼容子组按模型结果合并，冲突子组保留原类别（后续可再由强重复归并）
                compat_groups = []
                for se in src_entries:
                    placed = False
                    for cg in compat_groups:
                        if enforce_essence:
                            bad = any(_class_essence_conflict([x, se], obs_by_id) for x in cg)
                        else:
                            bad = any(_lenient_conflict([x, se], obs_by_id) for x in cg)
                        if not bad:
                            cg.append(se)
                            placed = True
                            break
                    if not placed:
                        compat_groups.append([se])
                if len(compat_groups) > 1:
                    compat_groups.sort(
                        key=lambda cg: sum(len(x.get("members") or []) for x in cg),
                        reverse=True)
                    main_group = compat_groups[0]
                    restored = [se for cg in compat_groups[1:] for se in cg]
                    if on_log:
                        on_log("%s部分否决（本质形态/结构冲突）：合并 %s；保留独立 %s"
                               % (log_prefix,
                                  "、".join(str(e.get("name") or "") for e in main_group),
                                  "、".join(str(e.get("name") or "") for e in restored)))
                    for se in restored:
                        new_entries.append(se)
                    src_entries = main_group
            src_sorted = sorted(src_entries,
                                key=lambda e: len(e.get("members") or []), reverse=True)
            primary = src_sorted[0]
            pmeta = primary.get("meta") or {}
            # 整组描述包含被否决的形态；重名也会让后续同名归并绕过否决。
            key = _class_name_key(cl["name"])
            if (len(src_entries) != len(srcs) or proposed[key] > 1
                    or not same_identity_marks(primary["name"], pmeta, cl["name"], cl.get("meta"))
                    or any(si not in srcs and _class_name_key(merged[j]["name"]) == key
                           for si, j in enumerate(group))):
                cl = primary
            default_kind = str(primary.get("bucket_kind") or pmeta.get("kind") or "").strip()
            cl_meta = cl.get("meta") or {}
            raw_kind = str(cl_meta.get("kind") or "").strip()
            k = normalize_kind(raw_kind, cl.get("name") or "", kind_list)
            if not k and is_valid_new_kind(raw_kind):
                k = raw_kind
                if k not in kind_list:
                    kind_list.append(k)
                if kinds_new is not None and k not in kinds_new:
                    kinds_new.append(k)
            if not k:
                k = normalize_kind(default_kind, primary.get("name", ""), kind_list)
            if not k or is_invalid_kind(k):
                k = default_kind
            name = _match_class_name(cl.get("name"), k, True, [])
            if not name:
                name = primary.get("name") or ""
            meta = {kk: str(cl_meta.get(kk, "") or "").strip() for kk in ONTOLOGY_FIELDS}
            meta["kind"] = k
            for se in src_sorted:
                sm = se.get("meta") or {}
                for kk in ONTOLOGY_FIELDS:
                    if kk != "kind" and not meta.get(kk) and sm.get(kk):
                        meta[kk] = str(sm.get(kk))
            members = sorted(set(i for se in src_entries for i in (se.get("members") or [])))
            member_objs = [obs_by_id[i] for i in members if i in obs_by_id]
            if member_objs:
                agg = summarize_meta(member_objs)
                for field in ("material", "form", "structure", "function"):
                    if not meta.get(field):
                        vals = agg.get(field) or []
                        if vals:
                            meta[field] = vals[0][:40]
            desc = str(cl.get("desc") or "").strip()
            if not desc:
                desc = max((str(se.get("desc") or "") for se in src_entries),
                           key=len, default="")
            if not desc:
                desc = _definition_of("", meta)
            aliases = []
            for se in src_entries:
                if se.get("name") and se["name"] != name:
                    _append_unique(aliases, [se["name"]])
                _append_unique(aliases, se.get("aliases") or [])
            _append_unique(aliases, cl.get("aliases") or [])
            cand_members = []
            for se in src_entries:
                cand_members.extend(list(se.get("cand_members") or []))
            same = next((e for e in new_entries if e["name"] == name), None)
            if same:
                same["members"] = sorted(set(same["members"]) | set(members))
                same["cand_members"].extend(cand_members)
                _append_unique(same["aliases"], aliases)
                continue
            new_entries.append({
                "name": name, "desc": desc[:500], "meta": meta, "aliases": aliases,
                "members": members, "cand_members": cand_members, "cand_idxs": set(),
                "fallback": False, "bucket_kind": k,
            })
        for si in range(len(group)):
            if si not in assigned:
                new_entries.append(merged[group[si]])
        if not new_entries:
            new_entries = [merged[j] for j in group]
        out.extend(new_entries)
    return out


def _merge_same_name(entries):
    """同名/近名（去掉“型”等变体）跨品类归并。"""
    out, by_key = [], {}
    for ent in entries:
        key = _class_name_key(ent["name"])
        if key in by_key:
            _merge_entries(by_key[key], ent)
        else:
            by_key[key] = ent
            out.append(ent)
    return out


def global_merge(cfg, merged, obs_by_id, kind_list, kinds_new, img_cache,
                 project_root, ask_json, w, cancel, progress=None, on_log=None,
                 cache=None, pid=None):
    """跨品类全局归并统一入口：LLM 分组归并 + 同名整理 + 高置信强重复吸收。

    返回 (归并后条目, 候选组数)。
    """
    if len(merged) < 2:
        return merged, 0
    groups = _global_merge_groups(merged, obs_by_id)
    if groups:
        before = len(merged)
        if progress is not None:
            progress.update({"stage": "writeback",
                             "label": "归并回写与复核 · 跨品类归并",
                             "done": 0, "total": max(1, len(groups))})

        def _job(gi):
            g = groups[gi]
            samples_per = max(1, min(GLOBAL_SAMPLES_PER_CLASS,
                                     MAX_MERGE_IMAGES // max(1, len(g))))
            return _class_merge_job(cfg, g, merged, obs_by_id, samples_per,
                                    img_cache, project_root, ask_json,
                                    cache=cache, pid=pid)

        gres = _run_pool(list(range(len(groups))), _job, w, cancel,
                         progress, on_log, 5, "跨品类归并")
        if cancel.is_set():
            raise _Cancelled()
        merged = _apply_global_merge(
            merged, gres, groups, obs_by_id, kind_list, kinds_new, on_log)
        # 归并后可能产生同名类，再按规范名归并一次
        merged = _merge_same_name(merged)
        if on_log:
            on_log("跨品类归并：%d 组候选，%d 类 → %d 类"
                   % (len(groups), before, len(merged)))
        if progress is not None:
            progress.update({"stage": "writeback", "label": "归并回写与复核",
                             "done": 0, "total": 3})
    if len(merged) > 1:
        merged = _merge_strong_duplicate_entries(merged, obs_by_id, on_log)
    return merged, len(groups)
