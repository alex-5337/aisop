"""大模型标注流程 v2 新主线（品类先行合并）。

流程（4 个阶段）：
1. 找框与品类确认：每帧找框（框 + 本质属性 + 裁剪）→ 过滤场景大框 → kind 强制校验
   （空 / “其他/未知/未分类”等触发定向 AI 修复，仍无效记复核不写标签）→ 修复结果回写缓存、同帧同品类去重；
2. 按品类合并成规范类别：按 kind 分桶，桶内用第一轮每个框自身的属性 + 裁剪图感知哈希聚类候选组，
   再把候选摘要与代表图交给大模型合并/拆分命名；每个品类一个任务内完成「聚类 → 多图调用 → 解析」；
3. 归并回写与复核：同名/近名跨品类归并、强制 kind、生成参考图与展示分组、写回标签、整理复核队列。
轨迹仅按最终类别把框整理成界面可浏览的分组，不参与任何命名/归类判断。

本模块不依赖 Tk、不直接写数据库；数据库缓存的读写通过传入的 cache 对象完成。
"""
from __future__ import annotations

import math
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image

from ..config import (
    MAX_WORKERS,
    ONTOLOGY_FIELDS,
    effective_kind_vocab,
    is_invalid_kind,
    is_valid_new_kind,
)
from ..llm import _ahash, _crop_rect, _crop_sharpness, _iou, _padded_rect
from ..paths import safe_dir_name
from .prompts import (
    DETECT_PROMPT,
    DETECT_MISS_PROMPT,
    build_detect_prompt,
    build_kind_repair_prompt,
    build_kind_merge_prompt,
    build_class_merge_prompt,
    build_box_classify_prompt,
)
from .geometry import (
    _parse_detections,
    _draw_detect_boxes,
    _v2_detect_sig,
    _safe_rel,
    _run_pool,
)
from .imaging import _open_image, _save_frame_crops
from .dictionary import (
    _definition_of,
    validate_ontology,
    normalize_kind,
    build_hierarchy,
)
from .postprocess import (
    filter_scene_boxes,
    canonical_class_name,
    is_compound_class_name,
)
from .kindmerge import (
    MAX_KIND_CANDIDATES,
    build_candidates,
    reduce_candidates,
    candidate_line,
    parse_kind_classes,
    parse_mixed_groups,
    summarize_meta,
    _material_cat,
    _primary_shape,
    _func_group,
    _hash_dist_safe,
    _box_aspect,
    _aspect_bin_value,
    _aspects_compatible,
)

SAME_FRAME_DUP_IOU = 0.45
SAME_FRAME_DUP_CONTAIN = 0.75
GLOBAL_IMG_DIST = 45
GLOBAL_BOX_IOU = 0.35
MAX_GLOBAL_MERGE_GROUP = 12
MIN_CLASS_BOXES = 8
MIN_CLASS_FRAMES = 5
MULTI_OBJ_MIN_AREA = 0.06
KIND_SAMPLES_PER_GROUP = 3
GLOBAL_SAMPLES_PER_CLASS = 3
MAX_MERGE_IMAGES = 16


class _Cancelled(Exception):
    pass


class _NeverCancel:
    def is_set(self):
        return False


def _is_content_audit_error(err):
    s = str(err).lower()
    return "data_inspection_failed" in s or "inappropriate content" in s


def _area(box):
    try:
        return max(1e-12, float(box[2]) * float(box[3]))
    except Exception:
        return 1e-12


def _contain(a, b):
    """交集 / 较小框面积。"""
    ax, ay, aw, ah = [float(v) for v in a[:4]]
    bx, by, bw, bh = [float(v) for v in b[:4]]
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    smaller = min(aw * ah, bw * bh)
    return inter / smaller if smaller > 0 else 0.0


def _detect_frame(cfg, path, prompt, ask_json):
    with Image.open(path) as src:
        im = src.convert("RGB")
    obj = ask_json(cfg, prompt or DETECT_PROMPT, [im])
    dets = filter_scene_boxes(_parse_detections(obj, im.width, im.height))
    try:
        obj2 = ask_json(cfg, DETECT_MISS_PROMPT, [_draw_detect_boxes(im.copy(), dets)])
        for d in filter_scene_boxes(_parse_detections(obj2, im.width, im.height)):
            if not any(_iou(d["box"], k["box"]) >= 0.6 for k in dets):
                dets.append(d)
    except Exception:
        pass
    return dets


def _prep_llm_crop(im):
    crop = im.copy()
    if min(crop.size) < 320:
        s = min(4.0, 320.0 / max(1, min(crop.size)))
        crop = crop.resize((max(1, int(round(crop.width * s))),
                            max(1, int(round(crop.height * s)))), Image.LANCZOS)
    return crop


def _obs_crop_im(obs, img_cache=None, project_root=None):
    cp = obs.get("crop")
    if cp and project_root is not None:
        try:
            im = _open_image(Path(project_root) / str(cp), img_cache)
            if im is not None:
                return im
        except Exception:
            pass
    fp = obs.get("frame_path")
    if fp is not None:
        im = _open_image(fp, img_cache)
        if im is not None:
            try:
                return _crop_rect(im, _padded_rect(obs["box"], 0.05))
            except Exception:
                return None
    return None


def _center_luma(im):
    """裁剪图中心 50% 区域的平均亮度，用于区分白色件与深色件。"""
    try:
        w, h = im.size
        if w <= 0 or h <= 0:
            return None
        x1, y1 = int(w * 0.25), int(h * 0.25)
        x2, y2 = max(x1 + 1, int(w * 0.75)), max(y1 + 1, int(h * 0.75))
        g = im.crop((x1, y1, min(w, x2), min(h, y2))).convert("L").resize((8, 8))
        px = list(g.getdata())
        return round(sum(px) / float(len(px)), 1) if px else None
    except Exception:
        return None


def _load_obs_hashes(obs_list, project_root, img_cache, w, cancel, on_log, progress=None):
    if not obs_list:
        return
    if progress is not None:
        progress.update({"stage": "merge", "label": "按品类合并 · 图片特征", "done": 0,
                         "total": len(obs_list)})

    def _job(i):
        o = obs_list[i]
        try:
            im = _obs_crop_im(o, img_cache, project_root)
            if im is None:
                return None, 0.0, None
            return _ahash(im), float(_crop_sharpness(im)), _center_luma(im)
        except Exception:
            return None, 0.0, None

    res = _run_pool(list(range(len(obs_list))), _job, w, cancel, progress,
                    on_log, 50, "提取图片特征")
    for i, o in enumerate(obs_list):
        r = res.get(i)
        if isinstance(r, tuple) and len(r) >= 2:
            o["hash"], o["sharp"] = r[0], r[1]
            o["cluma"] = r[2] if len(r) >= 3 else None
        else:
            o["hash"], o["sharp"], o["cluma"] = None, 0.0, None


def _parse_repair_response(obj, n):
    """解析品类修复返回，支持 {"kinds":[...]} / 列表 / {"1":"包"} 映射。"""
    raw = None
    if isinstance(obj, dict):
        for key in ("kinds", "results", "items"):
            if key in obj:
                raw = obj[key]
                break
        if raw is None and isinstance(obj.get("kind"), str):
            raw = [obj.get("kind")]
        if raw is None:
            raw = obj  # 兼容 {"1":"包","2":"线缆"} 下标映射
    elif isinstance(obj, list):
        raw = obj
    out = {}
    if isinstance(raw, list):
        dict_items = [it for it in raw if isinstance(it, dict)]
        for i, it in enumerate(raw[:n]):
            if isinstance(it, str):
                out[i] = it.strip()
            elif isinstance(it, dict):
                w = it.get("kind") or it.get("category") or it.get("class") or ""
                idx = it.get("index") if "index" in it else None
                if idx is None and it.get("i") is not None:
                    idx = it.get("i")
                pos = i
                if idx is not None and dict_items:
                    try:
                        ii = int(str(idx).strip())
                        pos = ii - 1 if 1 <= ii <= n and not any(
                            str(x.get("index")) == "0" for x in dict_items) else ii
                    except Exception:
                        pos = i
                if 0 <= pos < n:
                    out[pos] = str(w or "").strip()
    elif isinstance(raw, dict):
        entries = {}
        for k, v in raw.items():
            try:
                ki = int(str(k).strip())
            except Exception:
                continue
            w = v if isinstance(v, str) else (v.get("kind") if isinstance(v, dict) else "")
            entries[ki] = str(w or "").strip()
        if entries:
            one_based = (0 not in entries and 1 in entries)
            for ki, w in entries.items():
                pos = ki - 1 if one_based else ki
                if 0 <= pos < n:
                    out[pos] = w
    return out


def _resolve_kind_snapshot(word, vocab):
    k = normalize_kind(word, "", vocab)
    if k:
        return k
    w = str(word or "").strip()
    if is_valid_new_kind(w):
        return w
    return ""


def _resolve_kind_word(word, kind_list, kinds_new):
    k = normalize_kind(word, "", kind_list)
    if k:
        return k
    w = str(word or "").strip()
    if is_valid_new_kind(w):
        if w not in kind_list:
            kind_list.append(w)
        if w not in kinds_new:
            kinds_new.append(w)
        return w
    return ""


def _dedupe_same_kind_obs(obs):
    for o in obs:
        o["_feat"] = None
    drop_ids = set()
    groups = defaultdict(list)
    for o in obs:
        if o.get("kind"):
            groups[(o["frame"], o["kind"])].append(o)
    for lst in groups.values():
        if len(lst) < 2:
            continue
        lst_sorted = sorted(
            lst, key=lambda o: (str(o.get("confidence") or "high").lower() == "high",
                                _area(o["box"])), reverse=True)
        kept = []
        for o in lst_sorted:
            dup = False
            for q in kept:
                if (_iou(o["box"], q["box"]) >= SAME_FRAME_DUP_IOU
                        or _contain(o["box"], q["box"]) >= SAME_FRAME_DUP_CONTAIN):
                    dup = True
                    break
            if dup:
                drop_ids.add(o["id"])
            else:
                kept.append(o)
    out = [o for o in obs if o["id"] not in drop_ids]
    return out, len(drop_ids)


_SHAPE_CN = {"strip": "长条", "flat": "扁平", "block": "块状", "crumple": "团状",
             "curved": "弧形", "ring": "环形", "bag": "袋状"}
_MAT_CN = {"纸": "纸质", "塑料": "塑料", "金属": "金属", "泡沫": "泡沫",
           "玻璃": "玻璃", "布": "布质"}


def _fallback_class_name(cand, kind, used_names):
    sig = cand.get("sig") or ("unknown", "unknown", "unknown")
    mat, shape = sig[0], sig[1]
    parts = []
    if mat in _MAT_CN:
        parts.append(_MAT_CN[mat])
    if shape in _SHAPE_CN:
        parts.append(_SHAPE_CN[shape])
    parts.append(str(kind))
    name = "".join(parts)
    if len(name) < 2:
        name = "通用" + str(kind)
    if len(name) > 10:
        name = name[:10]
    base = name
    i = 2
    while name in used_names:
        suf = str(i)
        name = base[:10 - len(suf)] + suf
        i += 1
    return name


def _match_class_name(raw, kind, auto_add, existing_names):
    raw = str(raw or "").strip()
    if not raw:
        return ""
    if not auto_add and existing_names:
        if raw in existing_names:
            return raw
        canon = canonical_class_name(raw)
        for x in existing_names:
            if x == canon or canonical_class_name(x) == canon:
                return x
        return ""
    canon = canonical_class_name(raw)
    if not canon or len(canon) < 2 or len(canon) > 12:
        return ""
    if is_invalid_kind(canon) or is_compound_class_name(canon):
        return ""
    return canon


def _bg(text):
    s = re.sub(r"\W+", "", str(text or ""))
    return {s[i:i + 2] for i in range(len(s) - 1)} if len(s) >= 2 else set()


def _cand_class_score(cand, ent):
    sig = cand.get("sig") or ("unknown", "unknown", "unknown")
    meta = ent.get("meta") or {}
    score = 0.0
    if sig[0] != "unknown" and _material_cat(meta) == sig[0]:
        score += 3.0
    if sig[1] != "unknown" and _primary_shape(meta.get("form", "")) == sig[1]:
        score += 3.0
    cand_text = " ".join(v for vals in (cand.get("meta_summary") or {}).values() for v in vals)
    cl_text = " ".join([ent.get("name", ""), ent.get("desc", "")]
                       + [str(v) for v in meta.values()])
    a, b = _bg(cand_text), _bg(cl_text)
    if a and b:
        score += 5.0 * len(a & b) / float(len(a | b))
    return score


def _closest_existing_name(cand, existing_names, existing_meta):
    if not existing_names:
        return ""
    if len(existing_names) == 1:
        return existing_names[0]
    cand_text = " ".join(v for vals in (cand.get("meta_summary") or {}).values() for v in vals)
    a = _bg(cand_text) | set((cand.get("sig") or ()))
    best, best_score = existing_names[0], -1.0
    for n in existing_names:
        mt = (existing_meta or {}).get(n) or {}
        b = _bg(n) | _bg(" ".join(str(v) for v in mt.values()))
        score = len(a & b) / float(len(a | b)) if a and b else 0.0
        if score > best_score:
            best_score, best = score, n
    return best


def _merge_entries(target, other):
    if len(other.get("name", "")) < len(target.get("name", "")):
        old_target_name = target["name"]
        target["name"] = other["name"]
        other["name"] = old_target_name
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


def _median_box(boxes):
    boxes = [b for b in (boxes or []) if isinstance(b, (list, tuple)) and len(b) >= 4]
    if not boxes:
        return [0.0, 0.0, 0.0, 0.0]
    out = []
    for j in range(4):
        vals = sorted(float(b[j]) for b in boxes)
        out.append(vals[len(vals) // 2])
    return out


def _rep_obs_of(entry, obs_by_id):
    objs = [obs_by_id[i] for i in (entry.get("members") or []) if i in obs_by_id]
    if not objs:
        return None
    return max(objs, key=lambda o: (
        str(o.get("confidence") or "high").lower() == "high",
        float(o.get("sharp") or 0.0), _area(o["box"])))


def _pick_diverse_obs(members, obs_by_id, limit=3, rep=None):
    """从一组框里选最多 limit 张视觉差异最大的样例（代表图 + 最远哈希，优先不同帧）。"""
    objs = [obs_by_id[i] for i in (members or []) if i in obs_by_id]
    if not objs:
        return []
    if rep is None or rep.get("id") not in obs_by_id:
        rep = _rep_obs_of({"members": list(members or [])}, obs_by_id)
    if rep is None:
        rep = objs[0]
    picked = [rep]
    used = {rep.get("id")}
    ordered = sorted(objs, key=lambda o: (str(o.get("frame")), str(o.get("id"))))
    limit = max(1, int(limit))
    while len(picked) < limit:
        best = None
        best_score = None
        for o in ordered:
            if o.get("id") in used:
                continue
            dmin = 999
            for p in picked:
                d = _hash_dist_safe(o.get("hash"), p.get("hash"))
                if d < dmin:
                    dmin = d
            new_frame = 1 if all(o.get("frame") != p.get("frame") for p in picked) else 0
            score = (dmin, new_frame)
            if best_score is None or score > best_score:
                best_score = score
                best = o
        if best is None:
            break
        picked.append(best)
        used.add(best.get("id"))
    return picked


def _allocate_sample_limits(cands, total=MAX_MERGE_IMAGES, max_each=KIND_SAMPLES_PER_GROUP):
    """在总图数上限内为每个候选组分配样例图数量：每组至少 1 张，余量按样本数轮转补到最多 3 张。"""
    n = len(cands)
    if n <= 0:
        return []
    limits = [1] * n
    remaining = max(0, int(total) - n)
    order = sorted(range(n), key=lambda i: (-int(cands[i].get("count") or 0), i))
    while remaining > 0:
        moved = False
        for i in order:
            if limits[i] >= max_each:
                continue
            limits[i] += 1
            remaining -= 1
            moved = True
            if remaining <= 0:
                break
        if not moved:
            break
    return limits


def _entry_samples(entry, obs_by_id, limit=3):
    rep = _rep_obs_of(entry, obs_by_id)
    return _pick_diverse_obs(entry.get("members") or [], obs_by_id, limit, rep=rep)


def _image_range_label(start, count):
    if count <= 1:
        return "第%d张" % start
    return "第%d~%d张" % (start, start + count - 1)


def _split_mixed_candidate(cand, flag, obs_by_id):
    """模型标记某候选组混入异常样例时，按图片哈希把异常成员从该组拆出。"""
    members = [i for i in (cand.get("members") or []) if i in obs_by_id]
    if not members:
        return [], []
    objs = [obs_by_id[i] for i in members]
    out_ids = {i for i in (flag.get("outlier_ids") or []) if i in obs_by_id}
    keep_seed_ids = [i for i in (flag.get("keep_ids") or []) if i in obs_by_id]
    out_seeds = [obs_by_id[i] for i in out_ids]
    keep_seeds = [obs_by_id[i] for i in keep_seed_ids]
    if not keep_seeds:
        rep_id = (cand.get("rep") or {}).get("id")
        if rep_id in obs_by_id and rep_id not in out_ids:
            keep_seeds = [obs_by_id[rep_id]]
        else:
            keep_seeds = [o for o in objs if o.get("id") not in out_ids][:1]
    if not keep_seeds or not out_seeds:
        return members, []
    keep_ids, removed = [], []
    for o in objs:
        oid = o.get("id")
        if oid in out_ids:
            removed.append(oid)
            continue
        d_out = min(_hash_dist_safe(o.get("hash"), s.get("hash")) for s in out_seeds)
        d_keep = min(_hash_dist_safe(o.get("hash"), s.get("hash")) for s in keep_seeds)
        if d_out < d_keep and d_out < 999:
            removed.append(oid)
        else:
            keep_ids.append(oid)
    if not keep_ids:
        return members, []
    return keep_ids, removed


def _absorb_entry(target, other):
    """把 other 并入 target，保留 target 的规范名与主要元数据。"""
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
    }


def _class_essence_conflict(entries, obs_by_id):
    """归并前硬校验：来源类之间本质形态/长宽比/单根多股冲突则禁止合并。"""
    shapes = set()
    aspect_bins = set()
    singles, bundles = 0, 0
    for e in entries:
        cs = _class_summary(e, obs_by_id)
        s = cs.get("shape") or "unknown"
        if s != "unknown":
            shapes.add(s)
        box = cs.get("box") if cs else None
        if not (box and any(float(v) > 0 for v in box[2:4])):
            box = e.get("box")
        if box and any(float(v) > 0 for v in box[2:4]):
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
    if singles and bundles:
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
            if not _aspects_compatible(_box_aspect(si["box"]),
                                       _box_aspect(sj["box"])):
                continue
            shape_ok = (si["shape"] == "unknown" or sj["shape"] == "unknown"
                        or si["shape"] == sj["shape"])
            same_attr = (si["mat"] != "unknown" and si["mat"] == sj["mat"]
                         and si["fg"] != "unknown" and si["fg"] == sj["fg"]
                         and shape_ok)
            if hd <= GLOBAL_IMG_DIST or iv >= GLOBAL_BOX_IOU or same_attr:
                score = 0.0
                if hd <= GLOBAL_IMG_DIST:
                    score += float(GLOBAL_IMG_DIST - hd)
                if iv >= GLOBAL_BOX_IOU:
                    score += iv * 30.0
                if same_attr:
                    score += 12.0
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


def _apply_global_merge(merged, group_results, groups, obs_by_id, kind_list,
                        kinds_new, on_log=None):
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
                on_log("跨品类归并调用失败，保留原类别：%s" % str(r)[:120])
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
                        if not any(_class_essence_conflict([x, se], obs_by_id) for x in cg):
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
                        on_log("跨品类归并部分否决（本质形态/结构冲突）：合并 %s；保留独立 %s"
                               % ("、".join(str(e.get("name") or "") for e in main_group),
                                  "、".join(str(e.get("name") or "") for e in restored)))
                    for se in restored:
                        new_entries.append(se)
                    src_entries = main_group
            src_sorted = sorted(src_entries,
                                key=lambda e: len(e.get("members") or []), reverse=True)
            primary = src_sorted[0]
            pmeta = primary.get("meta") or {}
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


def _finalize_kind_classes(kind, cands, parsed, obs_by_id, existing_names,
                           existing_desc, existing_meta, auto_add, used_names):
    n = len(cands)
    assign = [None] * n
    entries = []
    by_name = {}

    def _new_entry(name, desc="", meta=None, fallback=False):
        ent = {"name": name, "desc": str(desc or "")[:500],
               "meta": dict(meta or {}), "aliases": [], "members": [],
               "cand_members": [], "cand_idxs": set(), "fallback": fallback,
               "bucket_kind": kind}
        ent["meta"]["kind"] = kind
        entries.append(ent)
        by_name[name] = ent
        used_names.add(name)
        return ent

    def _existing_entry(name):
        ent = by_name.get(name)
        if ent is not None:
            return ent
        exm = dict((existing_meta or {}).get(name) or {})
        return _new_entry(name, (existing_desc or {}).get(name) or "", exm)

    def _fallback_entry(idx):
        cand = cands[idx]
        name = _fallback_class_name(cand, kind, used_names)
        ent = _new_entry(name, "", {}, fallback=True)
        ent["cand_idxs"].add(idx)
        assign[idx] = ent
        return ent

    for cl in parsed:
        name = _match_class_name(cl.get("name"), kind, auto_add, existing_names)
        if not name:
            continue
        if not auto_add:
            ent = _existing_entry(name)
            exm = dict((existing_meta or {}).get(name) or {})
            cm = dict(cl.get("meta") or {})
            cm.update({k: v for k, v in exm.items() if v})
            ent["meta"].update({k: v for k, v in cm.items() if v})
            ent["meta"]["kind"] = kind
            if not ent["desc"] and cl.get("desc"):
                ent["desc"] = cl.get("desc")
        else:
            ent = by_name.get(name)
            if ent is None:
                ent = _new_entry(name, cl.get("desc", ""), cl.get("meta") or {})
            else:
                if not ent["desc"] and cl.get("desc"):
                    ent["desc"] = cl.get("desc")
                for k, v in (cl.get("meta") or {}).items():
                    if v and not ent["meta"].get(k):
                        ent["meta"][k] = v
                ent["meta"]["kind"] = kind
        for a in cl.get("aliases") or []:
            if a and a not in ent["aliases"]:
                ent["aliases"].append(a)
        for gi in cl.get("groups") or []:
            idx = gi - 1
            if 0 <= idx < n and assign[idx] is None:
                assign[idx] = ent
                ent["cand_idxs"].add(idx)

    # 没有任何候选组的类别删掉，避免空类抢走未分组候选
    entries = [e for e in entries if e["cand_idxs"]]
    by_name = {e["name"]: e for e in entries}
    # 未分组候选：闭集模式归到最相近已有类；自动新增模式按属性签名分组回退，
    # 绝不把所有未归类候选塌缩进第一个 fallback 类，也不强行并入属性不兼容的已有类。
    if not auto_add and existing_names:
        for idx in range(n):
            if assign[idx] is not None:
                continue
            name = _closest_existing_name(cands[idx], existing_names, existing_meta)
            ent = _existing_entry(name)
            ent["cand_idxs"].add(idx)
            assign[idx] = ent
    else:
        sig_groups = {}
        for idx in range(n):
            if assign[idx] is not None:
                continue
            sig = tuple(cands[idx].get("sig") or ("unknown", "unknown", "unknown"))
            sig_groups.setdefault(sig, []).append(idx)
        for sig, idxs in sig_groups.items():
            ent = None
            cand0 = cands[idxs[0]]
            sig_mat = sig[0] if len(sig) > 0 else "unknown"
            sig_shape = sig[1] if len(sig) > 1 else "unknown"
            for e in entries:
                meta = e.get("meta") or {}
                mat_ok = (sig_mat == "unknown" or _material_cat(meta) == sig_mat)
                shape_ok = (sig_shape == "unknown"
                            or _primary_shape(meta.get("form", "")) == sig_shape)
                if mat_ok and shape_ok and _cand_class_score(cand0, e) >= 6.0:
                    ent = e
                    break
            if ent is None:
                ent = _new_entry(_fallback_class_name(cand0, kind, used_names),
                                 "", {}, fallback=True)
            for idx in idxs:
                assign[idx] = ent
                ent["cand_idxs"].add(idx)

    for ent in entries:
        idxs = sorted(ent["cand_idxs"])
        members = []
        cand_members = []
        for idx in idxs:
            ids = list(cands[idx].get("members") or [])
            cand_members.append(ids)
            for oid in ids:
                if oid not in members:
                    members.append(oid)
        ent["members"] = members
        ent["cand_members"] = cand_members
        meta = {k: str(ent["meta"].get(k, "") or "").strip() for k in ONTOLOGY_FIELDS}
        meta["kind"] = kind
        agg = summarize_meta([obs_by_id[i] for i in members if i in obs_by_id])
        for field in ("material", "form", "structure", "function"):
            if not meta.get(field):
                vals = agg.get(field) or []
                if vals:
                    meta[field] = vals[0][:40]
        ent["meta"] = meta
        if not ent["desc"]:
            ent["desc"] = _definition_of("", meta)
    return [e for e in entries if e.get("members")]


def _class_name_key(name):
    return canonical_class_name(name).replace("型", "")


def _append_unique(dst, items):
    for x in items:
        x = str(x or "").strip()
        if x and x not in dst:
            dst.append(x)


def annotate_v2_pipeline(cfg, images, ask_json, project_root=None, display_name=None,
                         existing_classes=None, existing_desc=None, existing_meta=None,
                         auto_add=True, workers=None, cancel=None, on_log=None,
                         cache=None, pid=None, progress=None, kinds=None):
    kinds_in = effective_kind_vocab(kinds)
    kind_list = list(kinds_in)
    kinds_new = []
    images = [Path(p) for p in images]
    existing_names = list(dict.fromkeys(
        [str(x).strip() for x in (existing_classes or []) if str(x).strip()]))
    existing_desc = dict(existing_desc or {})
    existing_meta = dict(existing_meta or {})
    if not images:
        return {"names": list(existing_names), "desc": {}, "meta": {}, "aliases": {},
                "v2": True, "frames": {}, "tracks": [], "dictionary": [], "review": [],
                "stats": {}, "keyframes": [], "kinds": kinds_in, "kinds_new": [],
                "hierarchy": build_hierarchy(existing_names, existing_meta, kinds_in)}
    if progress is not None:
        progress.clear()
        progress.update({"stage": "confirm", "label": "找框与品类确认 · 找框",
                         "done": 0, "total": len(images)})
    display_name = display_name or (lambda p: Path(p).name)
    w = max(1, min(MAX_WORKERS, int(workers or cfg.get("workers") or 32)))
    cancel = cancel or _NeverCancel()
    rel = {p: _safe_rel(display_name, p) for p in images}
    detect_prompt = build_detect_prompt(existing_classes, auto_add, existing_desc, kind_list)
    img_cache = {}
    sigs = {}

    # ---------------- 阶段一 A：全帧找框（每帧只调用一次） ----------------
    dets = {}
    pend = []
    failed = set()
    for p in images:
        dets[p] = []
        try:
            sig = _v2_detect_sig(p, cfg, detect_prompt)
            sigs[p] = sig
        except Exception:
            sigs[p] = ""
        if cache is not None and pid:
            try:
                hit = cache.inv_cache_get(pid, "v2detect:" + rel[p], sigs[p])
                if hit is not None and isinstance(hit[2], dict) and isinstance(hit[2].get("boxes"), list):
                    dets[p] = filter_scene_boxes(hit[2]["boxes"])
                    continue
            except Exception:
                pass
        pend.append(p)
    if progress is not None:
        progress["done"] = len(images) - len(pend)
    if on_log:
        on_log("找框：%d 帧（复用缓存 %d 帧）…" % (len(pend), len(images) - len(pend)))
    if pend:
        def _det_job(p):
            return _detect_frame(cfg, p, detect_prompt, ask_json)
        results = _run_pool(pend, _det_job, w, cancel, progress, on_log, 10, "找框")
        for p in pend:
            r = results.get(p)
            if isinstance(r, Exception):
                dets[p] = []
                failed.add(p)
                if on_log:
                    on_log("找框失败 %s：%s" % (rel[p], str(r)[:200]))
            elif r is not None:
                dets[p] = r
                if cache is not None and pid:
                    try:
                        boxes = [{k: v for k, v in d.items() if k != "crop"} for d in dets[p]]
                        cache.inv_cache_put(pid, "v2detect:" + rel[p], sigs[p], [], {}, {"boxes": boxes})
                    except Exception:
                        pass
        if cancel.is_set():
            raise _Cancelled()
    detect_calls = len(pend)
    if cancel.is_set():
        raise _Cancelled()

    # 切图存档前置：每个找框框即裁即存，供品类修复与代表图复用
    crop_frames = [p for p in images if dets[p]] if project_root is not None else []
    if crop_frames:
        if progress is not None:
            progress.update({"stage": "confirm", "label": "找框与品类确认 · 切图",
                             "done": 0, "total": len(crop_frames)})
        if on_log:
            on_log("切图存档：%d 帧检测框…" % len(crop_frames))

        def _crop_job(p):
            _save_frame_crops(p, rel[p], dets[p], project_root, img_cache)
        _run_pool(crop_frames, _crop_job, w, cancel, progress, on_log, 10, "切图存档")
        if cancel.is_set():
            raise _Cancelled()

    # ---------------- 阶段一 B：观测 = 每个框 + 属性 + 裁剪（不建轨迹） ----------------
    obs = []
    for fi, p in enumerate(images):
        for di, d in enumerate(dets[p]):
            mt = {k: str((d.get("meta") or {}).get(k, "") or "").strip() for k in ONTOLOGY_FIELDS}
            o = {"id": len(obs), "fi": fi, "frame": rel[p], "frame_path": p,
                 "det_box_index": di, "box": [float(v) for v in d["box"]],
                 "confidence": d.get("confidence", "high"), "meta": mt,
                 "crop": d.get("crop"), "kind": "", "hash": None, "sharp": 0.0,
                 "cluma": None, "review": [], "_feat": None}
            obs.append(o)

    # ---------------- 阶段一 C：kind 强制校验 / 条件 AI 修复 ----------------
    pending = []
    for o in obs:
        raw = o["meta"].get("kind", "")
        k = normalize_kind(raw, "", kind_list)
        if not k and is_valid_new_kind(raw):
            k = str(raw).strip()
            if k not in kind_list:
                kind_list.append(k)
            if k not in kinds_new:
                kinds_new.append(k)
        if k:
            o["kind"] = k
            o["meta"]["kind"] = k
        else:
            pending.append(o)

    repaired_ok = repaired_fail = 0
    if pending:
        if progress is not None:
            progress.update({"stage": "confirm", "label": "找框与品类确认 · 品类修复",
                             "done": 0, "total": len(pending)})
        by_frame = defaultdict(list)
        for o in pending:
            by_frame[o["frame_path"]].append(o)
        jobs = list(by_frame.keys())
        if on_log:
            on_log("品类修复：%d 个框 kind 缺失或为兜底词，按帧定向修复…" % len(pending))
        vocab_snapshot = list(effective_kind_vocab(kind_list))

        def _repair_job(fp):
            frame_obs = by_frame[fp]
            prompt = build_kind_repair_prompt(vocab_snapshot,
                                              [o["meta"] for o in frame_obs])
            imgs = []
            for o in frame_obs:
                im = _obs_crop_im(o, img_cache, project_root)
                imgs.append(_prep_llm_crop(im) if im is not None
                            else Image.new("RGB", (64, 64), (128, 128, 128)))
            try:
                obj = ask_json(cfg, prompt, imgs)
                parsed = _parse_repair_response(obj, len(frame_obs))
            except Exception:
                parsed = {}
            out = {}
            for i, o in enumerate(frame_obs):
                wd = str(parsed.get(i, "") or "").strip()
                if not _resolve_kind_snapshot(wd, vocab_snapshot):
                    try:
                        p1 = build_kind_repair_prompt(vocab_snapshot, [o["meta"]])
                        obj1 = ask_json(cfg, p1, [imgs[i]])
                        d1 = _parse_repair_response(obj1, 1)
                        wd = str(d1.get(0, "") or "").strip()
                    except Exception:
                        wd = ""
                out[o["id"]] = wd
            return out

        res = _run_pool(jobs, _repair_job, w, cancel, progress, None, 10, "品类修复")
        for fp in jobs:
            frame_obs = by_frame[fp]
            r = res.get(fp)
            if isinstance(r, Exception):
                for o in frame_obs:
                    o["review"].append("品类修复失败：" + str(r)[:120])
                    repaired_fail += 1
                continue
            r = r or {}
            for o in frame_obs:
                k = _resolve_kind_word(r.get(o["id"], ""), kind_list, kinds_new)
                if k:
                    o["kind"] = k
                    o["meta"]["kind"] = k
                    repaired_ok += 1
                else:
                    o["review"].append("品类无法判定（修复失败）")
                    repaired_fail += 1
        if on_log:
            on_log("品类修复完成：成功 %d 框，失败 %d 框" % (repaired_ok, repaired_fail))
        if cancel.is_set():
            raise _Cancelled()

    # 回写缓存里已修复/归一的 kind（下次复用缓存不再重复修复）
    if cache is not None and pid:
        changed = set()
        for o in obs:
            if not o.get("kind"):
                continue
            try:
                d = dets[o["frame_path"]][o["det_box_index"]]
            except Exception:
                continue
            if str((d.get("meta") or {}).get("kind", "") or "").strip() != o["kind"]:
                mt = dict(d.get("meta") or {})
                mt["kind"] = o["kind"]
                d["meta"] = mt
                changed.add(o["frame_path"])
        for fp in changed:
            try:
                boxes = [{k: v for k, v in d.items() if k != "crop"}
                         for d in dets[fp]]
                cache.inv_cache_put(pid, "v2detect:" + rel[fp], sigs.get(fp, ""),
                                    [], {}, {"boxes": boxes})
            except Exception:
                pass

    # 同帧同品类重复框去重（不跨品类，避免把显示器上的线缆当重复）
    obs, dropped_dups = _dedupe_same_kind_obs(obs)
    obs_by_id = {o["id"]: o for o in obs}
    valid_obs = [o for o in obs if o.get("kind")]
    invalid_obs = [o for o in obs if not o.get("kind")]

    _load_obs_hashes(valid_obs, project_root, img_cache, w, cancel, on_log, progress)
    if cancel.is_set():
        raise _Cancelled()

    # ---------------- 阶段二：按品类分桶 → 桶内候选聚类 → 多图合并 → 解析 ----------------
    buckets = defaultdict(list)
    for o in valid_obs:
        buckets[o["kind"]].append(o)
    if progress is not None:
        progress.update({"stage": "merge", "label": "按品类合并 · 合并命名",
                         "done": 0, "total": max(1, len(buckets))})
    if on_log:
        on_log("按品类分桶：%d 个品类，开始桶内候选聚类与多图合并…" % len(buckets))

    def _kind_job(kind):
        """单品类任务：属性/图片候选聚类 → 多张样例图合并调用 → 解析（每品类一次同步）。"""
        bucket = buckets[kind]
        cand_err = ""
        try:
            cands = build_candidates(bucket)
            cands = reduce_candidates(cands, obs_by_id, max_n=MAX_KIND_CANDIDATES)
        except Exception as ex:
            cand_err = str(ex)[:160]
            cands = [{"members": [o["id"] for o in bucket], "rep": bucket[0],
                      "sig": ("unknown", "unknown", "unknown"), "count": len(bucket),
                      "hash": bucket[0].get("hash"),
                      "meta_summary": summarize_meta(bucket), "aspect": 1.0}]
        sample_limits = _allocate_sample_limits(cands)
        sample_lists = []
        for i, c in enumerate(cands):
            rep = obs_by_id.get(c.get("rep", {}).get("id")) if isinstance(c.get("rep"), dict) else None
            samples = _pick_diverse_obs(c.get("members") or [], obs_by_id, sample_limits[i], rep=rep)
            sample_lists.append(samples)
        if auto_add:
            # 自动新增模式只给同品类的旧类名作参考，避免其它品类/旧兜底类名干扰
            ref_names = []
            for n in existing_names:
                mk = normalize_kind((existing_meta.get(n) or {}).get("kind", ""),
                                    n, kind_list)
                if mk == kind:
                    ref_names.append(n)
            ref_desc = {n: existing_desc.get(n, "") for n in ref_names}
        else:
            ref_names, ref_desc = existing_names, existing_desc

        def _call_subset(indices, sample_limit, allow_mixed=True):
            lines = []
            sub_samples = []
            imgs = []
            img_no = 1
            for li, ci in enumerate(indices):
                c = cands[ci]
                cap = (sample_limit[ci] if isinstance(sample_limit, (list, tuple, dict))
                       else sample_limit)
                samples = list((sample_lists[ci] or [])[:cap])
                sub_samples.append(samples)
                n_imgs = max(1, len(samples))
                lines.append(candidate_line(li + 1, c)
                             + "；样例图=" + _image_range_label(img_no, n_imgs))
                img_no += n_imgs
                if not samples:
                    imgs.append(Image.new("RGB", (64, 64), (128, 128, 128)))
                    continue
                for s in samples:
                    im = _obs_crop_im(s, img_cache, project_root)
                    imgs.append(_prep_llm_crop(im) if im is not None
                                else Image.new("RGB", (64, 64), (128, 128, 128)))
            prompt = build_kind_merge_prompt(kind, lines, ref_names, ref_desc, auto_add,
                                             img_count=max(1, img_no - 1))
            obj = ask_json(cfg, prompt, imgs)
            parsed_local = parse_kind_classes(obj, len(indices))
            parsed_global = []
            for cl in parsed_local:
                if not isinstance(cl, dict):
                    continue
                gs = []
                for g in cl.get("groups") or []:
                    try:
                        li = int(g) - 1
                    except Exception:
                        continue
                    if 0 <= li < len(indices):
                        gi = indices[li] + 1
                        if gi not in gs:
                            gs.append(gi)
                if gs:
                    cl2 = dict(cl)
                    cl2["groups"] = gs
                    parsed_global.append(cl2)
            mixed_out = {}
            if allow_mixed:
                mixed_parsed = parse_mixed_groups(
                    obj, len(indices), [len(s) for s in sub_samples])
                for li, out_ords in mixed_parsed.items():
                    if not (0 <= li < len(indices)):
                        continue
                    ss = sub_samples[li]
                    out_ids = [ss[j]["id"] for j in out_ords if 0 <= j < len(ss)]
                    keep_ids = [o["id"] for j, o in enumerate(ss) if j not in out_ords]
                    if out_ids:
                        mixed_out[indices[li]] = {
                            "outlier_ids": out_ids, "keep_ids": keep_ids}
            return parsed_global, mixed_out

        retry_mode = ""
        try:
            parsed, mixed = _call_subset(list(range(len(cands))), sample_limits)
            err = ""
        except Exception as ex:
            err = str(ex)[:160]
            parsed, mixed = [], {}
            low = err.lower()
            audit_fail = (_is_content_audit_error(ex) or "inspection" in low
                          or "inappropriate" in low or "审核" in err)
            if audit_fail:
                # 1) 每组仅传代表图重试；2) 拆小批次；3) 单候选重试，只让真正失败的候选回退
                try:
                    parsed, mixed = _call_subset(list(range(len(cands))), 1)
                    retry_mode = "rep_only"
                    err = ""
                except Exception as ex2:
                    err = str(ex2)[:160]
                    idxs = list(range(len(cands)))
                    chunks = [idxs[i:i + 4] for i in range(0, len(idxs), 4)]
                    parsed, mixed = [], {}
                    any_ok = False
                    failed = []
                    for ch in chunks:
                        done = False
                        for lim, allow_mixed in ((2, True), (1, False)):
                            try:
                                p2, m2 = _call_subset(ch, lim, allow_mixed=allow_mixed)
                                parsed.extend(p2)
                                mixed.update(m2)
                                done = True
                                any_ok = True
                                break
                            except Exception as ex3:
                                err = str(ex3)[:160]
                        if not done:
                            for ci in ch:
                                try:
                                    p3, m3 = _call_subset([ci], 1, allow_mixed=False)
                                    parsed.extend(p3)
                                    mixed.update(m3)
                                    any_ok = True
                                except Exception:
                                    failed.append(ci)
                    if any_ok:
                        retry_mode = "chunks"
                        if failed:
                            err = "部分候选组审核失败，按属性组回退"
                        else:
                            err = ""
                    else:
                        parsed, mixed = [], {}
                        retry_mode = "chunks_failed"
        return {"cands": cands, "parsed": parsed, "mixed": mixed,
                "error": err, "retry_mode": retry_mode, "cand_error": cand_err}

    used_names = set()
    all_entries = []
    total_cands = 0
    mixed_reviewed = 0
    kind_results = {}
    if buckets:
        kind_results = _run_pool(list(buckets.keys()), _kind_job, w, cancel,
                                 progress, on_log, 5, "按品类合并")
        if cancel.is_set():
            raise _Cancelled()

    for kind in buckets:
        r = kind_results.get(kind)
        if isinstance(r, Exception):
            if on_log:
                on_log("品类「%s」合并任务异常，按整桶回退：%s" % (kind, str(r)[:160]))
            bucket = buckets[kind]
            cands = [{"members": [o["id"] for o in bucket], "rep": bucket[0],
                      "sig": ("unknown", "unknown", "unknown"), "count": len(bucket),
                      "hash": bucket[0].get("hash"),
                      "meta_summary": summarize_meta(bucket), "aspect": 1.0}]
            parsed = []
        else:
            r = r or {}
            cands = r.get("cands") or []
            parsed = r.get("parsed") or []
            if r.get("retry_mode") and on_log:
                mode = {"rep_only": "代表图重试", "chunks": "候选分批重试",
                        "chunks_failed": "分批重试仍失败"}.get(r.get("retry_mode"), r.get("retry_mode"))
                on_log("品类「%s」合并调用审核失败，已按%s处理" % (kind, mode))
            if r.get("cand_error") and on_log:
                on_log("品类「%s」候选聚类失败，按整桶回退：%s" % (kind, r["cand_error"]))
            if not parsed and r.get("error"):
                if on_log:
                    on_log("品类「%s」合并调用失败，按属性组回退：%s" % (kind, r["error"]))
            elif not parsed and on_log:
                on_log("品类「%s」返回空结果，按属性组回退" % kind)
            mixed = r.get("mixed") or {}
            if mixed:
                for gi, flag in mixed.items():
                    if not isinstance(gi, int) or not (0 <= gi < len(cands)):
                        continue
                    keep_ids, out_ids = _split_mixed_candidate(cands[gi], flag, obs_by_id)
                    if not out_ids:
                        continue
                    cands[gi]["members"] = keep_ids
                    cands[gi]["count"] = len(keep_ids)
                    rep_id = (cands[gi].get("rep") or {}).get("id")
                    if rep_id not in keep_ids:
                        cands[gi]["rep"] = _rep_obs_of({"members": keep_ids}, obs_by_id)
                    for oid in out_ids:
                        o = obs_by_id.get(oid)
                        if o is not None:
                            o["review"].append(
                                "样例图显示与候选组主体不一致，已从品类「%s」剔出待确认" % kind)
                    mixed_reviewed += len(out_ids)
                    if on_log:
                        on_log("品类「%s」候选组 %d 样例混入其他物体，剔除 %d 框转复核"
                               % (kind, gi + 1, len(out_ids)))
        total_cands += len(cands)
        entries = _finalize_kind_classes(
            kind, cands, parsed, obs_by_id, existing_names, existing_desc,
            existing_meta, auto_add, used_names)
        if on_log and any(e.get("fallback") for e in entries):
            on_log("品类「%s」部分候选组未获模型归类，已按属性组命名" % kind)
        all_entries.extend(entries)

    # ---------------- 阶段三：归并回写与复核 ----------------
    if progress is not None:
        progress.update({"stage": "writeback", "label": "归并回写与复核",
                         "done": 0, "total": 3})

    # 同名/近名（去掉“型”等变体）跨品类归并
    merged = []
    by_key = {}
    for ent in all_entries:
        key = _class_name_key(ent["name"])
        if key in by_key:
            _merge_entries(by_key[key], ent)
        else:
            by_key[key] = ent
            merged.append(ent)

    # 跨品类/跨视角全局归并：修复同物因 kind 或视角不同被拆成多类
    global_merge_groups = 0
    if auto_add and len(merged) > 1:
        groups = _global_merge_groups(merged, obs_by_id)
        global_merge_groups = len(groups)
        if groups:
            before_global = len(merged)
            if progress is not None:
                progress.update({"stage": "writeback",
                                 "label": "归并回写与复核 · 跨品类归并",
                                 "done": 0, "total": max(1, len(groups))})

            def _global_job(gi):
                g = groups[gi]
                samples_per = max(1, min(GLOBAL_SAMPLES_PER_CLASS,
                                         MAX_MERGE_IMAGES // max(1, len(g))))
                sample_lists = []
                lines = []
                img_no = 1
                for k, idx in enumerate(g):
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
                return ask_json(cfg, prompt, imgs)

            gres = _run_pool(list(range(len(groups))), _global_job, w, cancel,
                             progress, on_log, 5, "跨品类归并")
            if cancel.is_set():
                raise _Cancelled()
            merged = _apply_global_merge(
                merged, gres, groups, obs_by_id, kind_list, kinds_new, on_log)
            # 归并后可能产生同名类，再按规范名归并一次
            merged2 = []
            by_key = {}
            for ent in merged:
                key = _class_name_key(ent["name"])
                if key in by_key:
                    _merge_entries(by_key[key], ent)
                else:
                    by_key[key] = ent
                    merged2.append(ent)
            merged = merged2
            if on_log:
                on_log("跨品类归并：%d 组候选，%d 类 → %d 类" % (
                    len(groups), before_global, len(merged)))
            if progress is not None:
                progress.update({"stage": "writeback", "label": "归并回写与复核",
                                 "done": 0, "total": 3})

    if auto_add and len(merged) > 1:
        merged = _merge_strong_duplicate_entries(merged, obs_by_id, on_log)

    tiny_entries = []
    tiny_unresolved = 0
    if not auto_add:
        by_name = {e["name"]: e for e in merged}
        final_entries = []
        for n in existing_names:
            e = by_name.get(n)
            if e is None:
                e = {"name": n, "desc": str(existing_desc.get(n, "") or ""),
                     "meta": dict(existing_meta.get(n) or {}), "aliases": [],
                     "members": [], "cand_members": [], "fallback": False,
                     "bucket_kind": ""}
            final_entries.append(e)
    else:
        final_entries = sorted(
            merged, key=lambda e: (min(e["members"]) if e.get("members") else 10 ** 9,
                                   e["name"]))
        # 长尾碎片治理：样本过少的类不自动建类，转入复核
        tiny_classes = []
        tiny_boxes = 0
        kept = []
        for e in final_entries:
            ms = [obs_by_id[i] for i in (e.get("members") or []) if i in obs_by_id]
            n_boxes = len(ms)
            if n_boxes == 0:
                continue
            n_frames = len({o.get("frame") for o in ms})
            if n_boxes < MIN_CLASS_BOXES or n_frames < MIN_CLASS_FRAMES:
                tiny_classes.append((e["name"], n_boxes, n_frames))
                tiny_boxes += n_boxes
                reason = ("小样本类「%s」（%d框/%d帧）未自动建类，需人工确认"
                          % (e["name"], n_boxes, n_frames))
                tiny_entries.append({
                    "name": e["name"], "members": list(e.get("members") or []),
                    "reason": reason,
                })
                for o in ms:
                    o["review_handled"] = True
            else:
                kept.append(e)
        final_entries = kept
        tiny_unresolved = tiny_boxes
        if tiny_classes and on_log:
            on_log("小样本类转复核：%d 类/%d 框（低于 %d 框或 %d 帧）"
                   % (len(tiny_classes), tiny_boxes, MIN_CLASS_BOXES, MIN_CLASS_FRAMES))

    # 多物体大框过滤（框内包含 ≥2 个不同类的独立框）
    dropped_multi = set()
    if final_entries:
        dropped_multi = _drop_multi_object_boxes(final_entries, obs_by_id)
        if dropped_multi:
            for e in final_entries:
                e["members"] = [i for i in (e.get("members") or [])
                                if i not in dropped_multi]
                newc = []
                for grp in (e.get("cand_members") or []):
                    ng = [i for i in grp if i not in dropped_multi]
                    if ng:
                        newc.append(ng)
                e["cand_members"] = newc
            final_entries = [e for e in final_entries if e.get("members")]
            for oid in dropped_multi:
                o = obs_by_id.get(oid)
                if o is not None:
                    o["suppressed"] = True
                    o["review"].append("多物体大框，已忽略")
            if on_log:
                on_log("多物体大框过滤：丢弃 %d 个框" % len(dropped_multi))

    paper_moved, paper_reviewed = 0, 0
    paper_rebalanced = 0
    if auto_add and final_entries:
        try:
            final_entries, paper_moved, paper_reviewed = _refine_paper_packaging(
                cfg, final_entries, obs_by_id, project_root, img_cache, ask_json,
                on_log=on_log, w=w, cancel=cancel, progress=progress)
        except Exception as ex:
            if on_log:
                on_log("样例图逐框归位跳过：%s" % str(ex)[:120])
        try:
            final_entries, paper_rebalanced = _rebalance_paper_outliers(
                final_entries, obs_by_id, on_log=on_log)
        except Exception as ex:
            if on_log:
                on_log("纸包视觉一致性校正跳过：%s" % str(ex)[:120])

    final_names = [e["name"] for e in final_entries]
    final_name_set = set(final_names)

    # 品类词表补齐：本轮实际用到的合法品类 + 已有类别的合法品类
    used_kinds = []
    for e in final_entries:
        bk = str(e.get("bucket_kind") or "").strip()
        if bk and bk not in used_kinds:
            used_kinds.append(bk)
        mk = str((e.get("meta") or {}).get("kind") or "").strip()
        if mk and not is_invalid_kind(mk) and mk not in used_kinds:
            used_kinds.append(mk)
    kinds_final = effective_kind_vocab(kind_list + used_kinds)
    kinds_final = [k for k in kinds_final if not is_invalid_kind(k)]

    desc_out, meta_out, aliases_out, dict_defs = {}, {}, {}, []
    class_aliases = {}
    for e in final_entries:
        name = e["name"]
        members = [obs_by_id[i] for i in (e.get("members") or []) if i in obs_by_id]
        meta = {k: str((e.get("meta") or {}).get(k, "") or "").strip()
                for k in ONTOLOGY_FIELDS}
        raw_kind = meta.get("kind") or e.get("bucket_kind") or ""
        k = normalize_kind(raw_kind, name, kinds_final)
        if not k and is_valid_new_kind(raw_kind):
            k = str(raw_kind).strip()
            if k not in kinds_final:
                kinds_final.append(k)
        if not k:
            bk = str(e.get("bucket_kind") or "").strip()
            if bk and not is_invalid_kind(bk):
                k = bk
        if k:
            meta["kind"] = k
        elif meta.get("kind") and is_invalid_kind(meta.get("kind")):
            meta.pop("kind", None)
        if members:
            agg = summarize_meta(members)
            for field in ("material", "form", "structure", "function"):
                if not meta.get(field):
                    vals = agg.get(field) or []
                    if vals:
                        meta[field] = vals[0][:40]
        desc = str(e.get("desc") or "").strip()
        if not desc:
            desc = _definition_of("", meta)
        aliases = []
        _append_unique(aliases, e.get("aliases") or [])
        kind_words = set(kinds_final)
        for a in list(aliases):
            if (a == name or a in final_name_set or a in kind_words
                    or len(a) < 2):
                aliases.remove(a)
        class_aliases[name] = aliases
        desc_out[name] = desc
        meta_out[name] = meta
        dict_defs.append({
            "name": name,
            "definition": _definition_of(desc, meta),
            "aliases": list(aliases),
            "confusing": "",
        })
        for a in aliases:
            if a not in final_name_set:
                aliases_out.setdefault(a, name)
    if progress is not None:
        progress["done"] = 1

    # 写回每个框的最终类别
    for e in final_entries:
        for oid in e.get("members") or []:
            o = obs_by_id.get(oid)
            if o is not None:
                o["class"] = e["name"]
    for o in obs:
        if (o.get("kind") and not o.get("class") and not o.get("suppressed")
                and not o.get("review")):
            # 理论上不会发生；兜底避免静默丢框
            o["review"].append("按品类合并后未归类")
            o["class"] = None

    onto_issues = validate_ontology(final_names, desc_out, meta_out,
                                    baseline=existing_names, kinds=kinds_final)
    if on_log and onto_issues:
        on_log("本体校验：%d 个新增类有问题，记复核（不自动改名）" % len(onto_issues))

    # 物料参考图
    refs = {}
    ref_dir = Path(project_root) / "material_refs" if project_root is not None else None
    if ref_dir is not None:
        ref_dir.mkdir(parents=True, exist_ok=True)
        for e in final_entries:
            name = e["name"]
            members = [obs_by_id[i] for i in (e.get("members") or []) if i in obs_by_id]
            if not members:
                continue
            rep = max(members, key=lambda o: (
                str(o.get("confidence") or "high").lower() == "high",
                float(o.get("sharp") or 0.0), _area(o["box"])))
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
    if progress is not None:
        progress["done"] = 2

    # 界面兼容的 tracks：只按最终类别把候选组整理成分组展示，不参与任何判断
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

    failed_frames = [rel[p] for p in images if p in failed]
    for nm in failed_frames:
        review.append({"track_id": None, "kind": "failed_frame", "frame": nm,
                       "reasons": ["找框失败，需人工补标"], "views": []})
    for oi in onto_issues:
        review.append({"track_id": None, "kind": "ontology", "name": oi["name"],
                       "reasons": oi["issues"], "views": []})

    frames = {rel[p]: [] for p in images}
    assigned_boxes = 0
    for o in obs:
        cls = o.get("class")
        if not cls or cls not in final_name_set:
            continue
        frames[o["frame"]].append([cls] + [float(v) for v in o["box"]])
        assigned_boxes += 1

    # 只把最终保留类别实际使用的合法品类写入项目词表（被合并/转复核的候选 kind 不再落库）
    persist_kinds = [k for k in dict.fromkeys(used_kinds) if k and not is_invalid_kind(k)]
    final_kind_set = set(persist_kinds)
    final_kinds_new = [k for k in kinds_new if k in final_kind_set]
    if cache is not None and pid:
        for k in persist_kinds:
            try:
                cache.kind_vocab_add(pid, k)
            except Exception:
                pass

    stats = {
        "frames": len(images),
        "detect_calls": detect_calls,
        "tracks": len(tracks_out),
        "classes": len(final_names),
        "unresolved": unresolved,
        "review": len(review),
        "dropped_unusable": 0,
        "failed_frames": len(failed_frames),
        "gap_checks": 0,
        "gap_filled": 0,
        "repaired_kinds": repaired_ok,
        "repaired_failed": repaired_fail,
        "dropped_duplicate_boxes": dropped_dups,
        "kind_groups": len(buckets),
        "candidates": total_cands,
        "boxes": len(obs),
        "assigned_boxes": assigned_boxes,
        "kinds_new": len(final_kinds_new),
        "global_merge_groups": global_merge_groups,
        "tiny_reviewed": len(tiny_classes) if auto_add else 0,
        "tiny_boxes": tiny_boxes if auto_add else 0,
        "mixed_reviewed": mixed_reviewed,
        "paper_reassigned": paper_moved,
        "paper_reviewed": paper_reviewed,
        "paper_rebalanced": paper_rebalanced,
        "multi_object_dropped": len(dropped_multi),
    }
    if progress is not None:
        progress.update({"stage": "done", "label": "完成", "done": 1, "total": 1})
    if on_log:
        on_log("品类合并完成：%d 箱 → %d 类（品类 %d，候选组 %d，修复品类 %d，未定 %d，复核 %d）" % (
            assigned_boxes, len(final_names), len(buckets), total_cands,
            repaired_ok, unresolved, len(review)))
    return {
        "names": final_names,
        "desc": desc_out,
        "meta": meta_out,
        "aliases": aliases_out,
        "dictionary": dict_defs,
        "refs": refs,
        "frames": frames,
        "tracks": tracks_out,
        "review": review,
        "stats": stats,
        "v2": True,
        "keyframes": [],
        "kinds": kinds_final,
        "kinds_new": list(final_kinds_new),
        "hierarchy": build_hierarchy(final_names, meta_out, kinds_final),
    }