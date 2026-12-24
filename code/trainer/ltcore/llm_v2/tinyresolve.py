# -*- coding: utf-8 -*-
"""小样本类 LLM 裁决：并入大类 / 确认稀有真类保留 / 判定假类剔除。

替代「小样本一律送人工复核」：同名异写碎片经样例比对并入大类（救覆盖率），
独立真实稀有物料保留建类，背景/手臂/他物等假类剔除（提精确率），
仅假类与无法裁决者留复核，尽量降低人工审核量。裁决结果入缓存。
"""
from __future__ import annotations

import hashlib
import json

from PIL import Image

from .prompts import TINY_RESOLVE_PROMPT, build_tiny_resolve_prompt
from .geometry import _run_pool
from .imaging import _obs_crop_im, _prep_llm_crop, CROP_MIN_SIDE, LABEL_CROP_MIN_SIDE
from .dictionary import handedness_of, label_content_of
from .globalmerge import _absorb_entry
from ._shared import _class_name_key, _entry_samples, _obs_sig_part

TINY_RESOLVE_MAX_IMG = 4


def _is_fine_grained(e):
    return bool(label_content_of(e["name"], e.get("meta"))) or bool(
        handedness_of(e["name"], e.get("meta")))


def _tiny_sig(cfg, e, obs_by_id, big_names):
    samples = _entry_samples(e, obs_by_id, TINY_RESOLVE_MAX_IMG)
    payload = {"model": cfg.get("model"), "prompt": TINY_RESOLVE_PROMPT,
               "name": e.get("name"), "desc": e.get("desc"), "meta": e.get("meta"),
               "members": e.get("members"), "big": list(big_names),
               "samples": [_obs_sig_part(s) for s in samples]}
    return hashlib.md5(json.dumps(payload, ensure_ascii=False, sort_keys=True,
                                  default=str).encode("utf-8")).hexdigest()


def resolve_tiny_classes(cfg, entries, obs_by_id, img_cache, project_root, ask_json,
                         min_boxes, min_frames, w, cancel, progress=None, on_log=None,
                         cache=None, pid=None):
    """返回 (保留类列表, 剔除转复核条目, 剔除框数, 转复核类数)。"""
    kept, tiny = [], []
    for e in entries:
        ms = [obs_by_id[i] for i in (e.get("members") or []) if i in obs_by_id]
        if not ms:
            continue
        nf = len({o.get("frame") for o in ms})
        if _is_fine_grained(e) or (len(ms) >= min_boxes and nf >= min_frames):
            kept.append(e)
        else:
            tiny.append(e)
    if not tiny:
        return kept, [], 0, 0
    big_names = [e["name"] for e in kept]
    big_lines = ["- %s：%s" % (e["name"], str(e.get("desc") or "")[:80]) for e in kept]

    def _job(ti):
        e = tiny[ti]
        samples = _entry_samples(e, obs_by_id, TINY_RESOLVE_MAX_IMG)
        sig = key = None
        if cache is not None and pid:
            sig = _tiny_sig(cfg, e, obs_by_id, big_names)
            key = "v2tiny:%d" % min(e.get("members") or [0])
            try:
                hit = cache.inv_cache_get(pid, key, sig)
            except Exception:
                hit = None
            if hit is not None and isinstance(hit[2], dict) and hit[2].get("action"):
                return hit[2]
        side = LABEL_CROP_MIN_SIDE if _is_fine_grained(e) else CROP_MIN_SIDE
        imgs = []
        for s in samples:
            im = _obs_crop_im(s, img_cache, project_root)
            imgs.append(_prep_llm_crop(im, min_side=side) if im is not None
                        else Image.new("RGB", (64, 64), (128, 128, 128)))
        if not imgs:
            imgs = [Image.new("RGB", (64, 64), (128, 128, 128))]
        tiny_line = "「%s」：%s" % (e["name"], str(e.get("desc") or "")[:120])
        prompt = build_tiny_resolve_prompt(tiny_line, big_lines, len(imgs))
        try:
            obj = ask_json(cfg, prompt, imgs)
        except Exception:
            obj = None
        action = str((obj or {}).get("action") or "").strip().lower()
        if action not in ("merge", "keep", "drop"):
            action = "keep"   # 调用失败/格式错：保守保留为稀有类，不丢框
        out = {"action": action, "target": str((obj or {}).get("target") or "").strip(),
               "reason": str((obj or {}).get("reason") or "")[:120]}
        if cache is not None and pid and obj is not None:
            try:
                cache.inv_cache_put(pid, key, sig, [], {}, out)
            except Exception:
                pass
        return out

    if progress is not None:
        progress.update({"label": "归并回写与复核 · 小样本裁决",
                         "done": 0, "total": len(tiny)})
    res = _run_pool(list(range(len(tiny))), _job, max(1, int(w)), cancel,
                    progress, on_log, 5, "小样本裁决")
    by_name = {e["name"]: e for e in kept}
    by_key = {_class_name_key(e["name"]): e for e in kept}
    tiny_entries, dropped_boxes = [], 0
    n_merge = n_keep = n_drop = 0
    for ti, e in enumerate(tiny):
        r = res.get(ti) or {}
        action = r.get("action") or "keep"
        ms = [obs_by_id[i] for i in (e.get("members") or []) if i in obs_by_id]
        if action == "merge":
            target = by_name.get(r.get("target")) or by_key.get(
                _class_name_key(r.get("target") or ""))
            if target is not None and target is not e:
                _absorb_entry(target, e)
                n_merge += 1
                if on_log:
                    on_log("小样本并入大类：「%s」→「%s」" % (e["name"], target["name"]))
                continue
            action = "keep"   # 找不到目标：保守保留
        if action == "keep":
            kept.append(e)
            by_name[e["name"]] = e
            n_keep += 1
        else:
            n_drop += 1
            dropped_boxes += len(ms)
            tiny_entries.append({
                "name": e["name"], "members": list(e.get("members") or []),
                "reason": "小样本类「%s」裁决为假类/无法确认（%s），需人工确认"
                          % (e["name"], r.get("reason") or ""),
            })
            for o in ms:
                o["review_handled"] = True
    if on_log and (n_merge or n_keep or n_drop):
        on_log("小样本裁决：并入大类 %d 类，保留稀有 %d 类，剔除假类 %d 类/%d 框"
               % (n_merge, n_keep, n_drop, dropped_boxes))
    return kept, tiny_entries, dropped_boxes, n_drop
