"""观测图片特征提取（感知哈希/清晰度/中心亮度）与类条目既有规范名复用。"""
from __future__ import annotations

from ..llm import _ahash, _crop_sharpness
from .geometry import _run_pool
from .imaging import _obs_crop_im
from .classnorm import match_existing_name
from ._shared import _append_unique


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
        progress.update({"stage": "merge", "label": "轨迹命名 · 图片特征", "done": 0,
                         "total": len(obs_list)})

    def _job(i):
        o = obs_list[i]
        try:
            im = _obs_crop_im(o, img_cache, project_root)
            if im is None:
                return None, 0.0, None
            return _ahash(im), float(_crop_sharpness(im)), _center_luma(im), im.width / im.height
        except Exception:
            return None, 0.0, None

    res = _run_pool(list(range(len(obs_list))), _job, w, cancel, progress,
                    on_log, 50, "提取图片特征")
    for i, o in enumerate(obs_list):
        r = res.get(i)
        if isinstance(r, tuple) and len(r) >= 2:
            o["hash"], o["sharp"] = r[0], r[1]
            o["cluma"] = r[2] if len(r) >= 3 else None
            o["crop_aspect"] = r[3] if len(r) >= 4 else None
        else:
            o["hash"], o["sharp"], o["cluma"] = None, 0.0, None


def _reuse_existing_names(entries, existing_names, existing_desc, existing_meta):
    """自动新增模式：新类与既有词典证据充分一致时复用既有规范名，同名条目合并。"""
    ex = set(str(x) for x in (existing_names or []))
    by_name = {}
    out = []
    for ent in entries:
        name = ent["name"]
        if name not in ex:
            matched = match_existing_name(name, ent.get("meta") or {}, ent.get("desc") or "",
                                          existing_names, existing_meta, existing_desc)
            if matched:
                _append_unique(ent.setdefault("aliases", []), [name])
                ent["name"] = matched
                for k, v in ((existing_meta or {}).get(matched) or {}).items():
                    if v and not (ent.get("meta") or {}).get(k):
                        ent.setdefault("meta", {})[k] = v
                if not ent.get("desc"):
                    ent["desc"] = (existing_desc or {}).get(matched, "") or ""
                name = matched
        target = by_name.get(name)
        if target is not None:
            target["members"] = sorted(set(target.get("members") or [])
                                       | set(ent.get("members") or []))
            target["cand_idxs"] = set(target.get("cand_idxs") or set()) | set(
                ent.get("cand_idxs") or set())
            target["cand_members"] = list(target.get("cand_members") or []) + list(
                ent.get("cand_members") or [])
            _append_unique(target.setdefault("aliases", []), ent.get("aliases") or [])
            if not target.get("desc") and ent.get("desc"):
                target["desc"] = ent["desc"]
            for k, v in (ent.get("meta") or {}).items():
                if v and not (target.get("meta") or {}).get(k):
                    target.setdefault("meta", {})[k] = v
            continue
        by_name[name] = ent
        out.append(ent)
    entries[:] = out
