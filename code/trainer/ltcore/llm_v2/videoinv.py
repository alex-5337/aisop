# -*- coding: utf-8 -*-
"""整段视频直发盘点：全片均匀采样帧一次性发给大模型，产出全片规范物料清单。

产物只做「类别体系锚定」：注入 ReAct 逐帧命名（已有类别锚定）与归并复用，
让逐帧结果与整段视频盘点保持同一套类名，避免首跑空词典导致命名碎片化。
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from PIL import Image

from .classnorm import strip_color_words
from .prompts import build_video_inventory_prompt

VIDEO_INV_FRAMES = 16      # 直发采样帧数上限（均匀覆盖全片）
VIDEO_INV_SIDE = 512       # 直发单帧最大边（多帧一次发送需控制请求体积）
VIDEO_INV_TIMEOUT = 420    # 整段多帧 thinking 调用超时（秒）


def _video_inv_sig(paths, cfg, prompt):
    parts = [prompt, str(cfg.get("model", "")), str(cfg.get("base_url", ""))]
    for p in paths:
        try:
            st = Path(p).stat()
            parts.append("%d:%d" % (st.st_size, st.st_mtime_ns))
        except Exception:
            parts.append(str(p))
    return hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()[:16]


def pick_inventory_frames(images, limit=VIDEO_INV_FRAMES):
    """全片等距采样（取每段中点，避开片头片尾空帧）。"""
    n = len(images)
    if n <= limit:
        return list(images)
    out = []
    step = n / float(limit)
    for i in range(limit):
        idx = min(n - 1, int(i * step + step / 2.0))
        if images[idx] not in out:
            out.append(images[idx])
    return out


def _parse_materials(obj):
    raw = obj.get("materials") if isinstance(obj, dict) else None
    if not isinstance(raw, list):
        return []
    out, seen = [], set()
    for it in raw:
        if not isinstance(it, dict):
            continue
        name = " ".join(strip_color_words(str(it.get("name") or "").strip()).split())
        if not name or name in seen:
            continue
        seen.add(name)
        raw_aliases = it.get("aliases")
        if isinstance(raw_aliases, str):
            raw_aliases = [raw_aliases]
        elif not isinstance(raw_aliases, (list, tuple)):
            raw_aliases = []
        aliases = [str(a).strip() for a in raw_aliases
                   if str(a).strip() and str(a).strip() != name]
        out.append({
            "name": name,
            "kind": str(it.get("kind") or "").strip(),
            "desc": str(it.get("desc") or "").strip()[:300],
            "aliases": aliases[:6],
            "confusing": str(it.get("confusing") or it.get("reason") or "").strip()[:200],
        })
    return out


def video_inventory(cfg, images, scope_note, kinds, ask_json, cache, pid,
                    on_log=None, progress=None):
    """整段视频直发盘点；返回 ({"materials":[...]}, used_cache)。

    调用失败不阻断主流程：返回空清单并记日志（逐帧 ReAct 照常执行）。
    """
    sel = pick_inventory_frames(images)
    if not sel:
        return {"materials": []}, False
    prompt = build_video_inventory_prompt(len(sel), scope_note=scope_note, kinds=kinds)
    sig = _video_inv_sig(sel, cfg, prompt)
    if cache is not None and pid:
        try:
            hit = cache.inv_cache_get(pid, "v2vinv:", sig)
        except Exception:
            hit = None
        if hit is not None and isinstance(hit[2], dict) \
                and isinstance(hit[2].get("materials"), list):
            mats = hit[2]["materials"]
            if on_log:
                on_log("视频直发盘点：复用缓存（%d 类物料）" % len(mats))
            return {"materials": mats}, True
    if progress is not None:
        progress.update({"label": "视频直发盘点", "done": 0, "total": 1})
    if on_log:
        on_log("视频直发盘点：整段采样 %d 帧一次发模型列全片物料…" % len(sel))
    ims = []
    for p in sel:
        with Image.open(p) as src:
            im = src.convert("RGB")
        im.thumbnail((VIDEO_INV_SIDE, VIDEO_INV_SIDE))
        ims.append(im)
    try:
        obj = ask_json(cfg, prompt, ims, timeout=VIDEO_INV_TIMEOUT)
    except Exception as ex:
        if on_log:
            on_log("视频直发盘点失败（跳过锚定）：%s" % str(ex)[:160])
        return {"materials": []}, False
    mats = _parse_materials(obj)
    if cache is not None and pid:
        try:
            cache.inv_cache_put(pid, "v2vinv:", sig, [], {}, {"materials": mats})
        except Exception:
            pass
    if on_log:
        shown = "、".join(m["name"] for m in mats[:12])
        on_log("视频直发盘点得到 %d 类物料：%s%s" % (
            len(mats), shown, "…" if len(mats) > 12 else ""))
    if progress is not None:
        progress.update({"done": 1})
    return {"materials": mats}, False
