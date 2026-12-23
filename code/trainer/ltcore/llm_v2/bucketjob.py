"""单品类桶内合并任务：候选聚类、样例图配额、多图合并调用与审核降级重试。"""
from __future__ import annotations

from PIL import Image

from .prompts import build_kind_merge_prompt
from .dictionary import normalize_kind
from .kindmerge import (
    MAX_KIND_CANDIDATES,
    build_candidates,
    reduce_candidates,
    candidate_line,
    parse_kind_classes,
    parse_mixed_groups,
    summarize_meta,
)
from .kindbucket import _allocate_sample_limits
from .imaging import _obs_crop_im, _prep_llm_crop
from ._shared import _image_range_label, _pick_diverse_obs


def _is_content_audit_error(err):
    s = str(err).lower()
    return "data_inspection_failed" in s or "inappropriate content" in s


def kind_bucket_job(kind, bucket, *, cfg, ask_json, obs_by_id, img_cache, project_root,
                    existing_names, existing_desc, existing_meta, auto_add, kind_list):
    """单品类任务：属性/图片候选聚类 → 多张样例图合并调用 → 解析（每品类一次同步）。"""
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