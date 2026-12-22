"""基准清单构建与整批补齐标注。"""

import hashlib
import re

from PIL import Image
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from ..config import DEFAULT_WORKERS, MAX_WORKERS, normalize_track_cfg
from ..keyframes import select_keyframes_for_project, split_images_by_source

from .locate import _ahash, _crop_rect, _crop_sharpness, _focus_one, _hash_dist, _locate_one, _merge_locate_boxes, _norm_label_text, _padded_rect
from .merge import _compose_name, _consensus_track_names, _label_token, _merge_conflict, _merge_same_frame_label_dupes, _vote_label, _weak_read, consolidate_names
from .parsing import _iou, _prompt_fingerprint, dedupe_boxes, detect_with_retry, normalize_name
from .tracking import aggregate_tracks, propagate_local_boxes

def build_manifest(cfg, images, project_root, thr=None, display_name=None, on_log=None,
                   keyframes=None, cache=None):
    """阶段A：多帧精读工作流（把“人眼读图”的方法固化进代码）：
    1) 逐帧定位：整帧只找候选物料框（不看细节，手/背景/箱体隔板排除）；
    2) 跨帧聚合：把同一件物品在各帧的框串成实例轨迹（外观模型算外观指纹 + 运动预测/位置重合，匈牙利全局配对）；
    3) 单物体精看（模型自主放大）：每条轨迹取最清晰 1~2 帧的裁剪图给模型看，并给它 zoom_region 工具，
       是否放大、放大哪块、放大几次由模型自己决定，看清后输出规范名/属性/标签；
    4) 实例归纳：逐轨迹多帧读数投票（标签内容平票/冲突留空），标签区分词 + 基础名拼规范名，再归并。
    keyframes 可由调用方传入导入时预选并入库的结果，避免重复读图计算。
    返回 {"names", "desc", "aliases", "meta", "keyframes"}；日志经 on_log 回调上报。"""
    display_name = display_name or (lambda p: p.name)
    keys = keyframes if keyframes is not None else select_keyframes_for_project(
        images, project_root, thr=thr)
    _, photos = split_images_by_source(images, project_root)
    n_video = len(keys) - len(photos)
    scope = "全量图片" if len(keys) == len(images) else "关键帧"
    if on_log:
        on_log(f"盘点范围（{scope}）：{len(keys)} 张"
               f"（视频帧 {n_video} 张 + 独立图片 {len(photos)} 张）")
    pid = Path(project_root).name if project_root else None
    img_root = Path(project_root) / "images" if project_root else None
    # 定位/精看/标签/归并提示词（含用户在接口设置里改过的版本）指纹并入缓存签名：
    # 提示词一改，旧缓存自动失效重盘
    prompt_tag = f"{cfg.get('model', '')}:{_prompt_fingerprint(cfg)[:8]}"
    workers = max(1, min(MAX_WORKERS, int(cfg.get("workers", DEFAULT_WORKERS) or DEFAULT_WORKERS)))

    def _cache_get(key, sig):
        if cache is None or not pid:
            return None
        try:
            return cache.inv_cache_get(pid, key, sig)
        except Exception:
            return None

    def _cache_put(key, sig, names, desc, meta):
        if cache is None or not pid:
            return
        try:
            cache.inv_cache_put(pid, key, sig, names, desc, meta)
        except Exception:
            pass

    # ---- 1) 逐帧定位 ----
    def _locate_task(k):
        rel = str(Path(k).relative_to(img_root)) if img_root else str(k)
        try:
            st = Path(k).stat()
            sig = f"locate:{st.st_size}:{st.st_mtime_ns}:{prompt_tag}"
        except OSError:
            sig = f"locate:-1:-1:{prompt_tag}"
        hit = _cache_get(rel, sig)
        if hit is not None:
            meta = hit[2] if len(hit) > 2 else {}
            boxes = meta.get("locate") if isinstance(meta, dict) else None
            if isinstance(boxes, list):
                return boxes, True
        boxes = _locate_one(cfg, k)
        try:
            # 定位跑两遍并合并：单次调用偶发漏掉深色/小件物品，两遍取并集降低漏检
            boxes = _merge_locate_boxes(boxes, _locate_one(cfg, k))
        except Exception:
            pass  # 第二遍失败不影响本帧已有候选
        _cache_put(rel, sig, [], {}, {"locate": boxes})
        return boxes, False

    locate_boxes = [[] for _ in keys]
    reused, done = 0, 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_locate_task, k): i for i, k in enumerate(keys)}
        for fut in as_completed(futs):
            i = futs[fut]
            done += 1
            try:
                boxes, was_cached = fut.result()
            except Exception as e:
                if on_log:
                    on_log(f"定位 {done}/{len(keys)} 失败（{display_name(keys[i])}）：{e}")
                continue
            locate_boxes[i] = boxes
            if was_cached:
                reused += 1
            if on_log:
                tag = "复用缓存" if was_cached else "新定位"
                on_log(f"定位 {done}/{len(keys)}：{display_name(keys[i])} "
                       f"→ {len(boxes)} 个候选（{tag}）")
    _tune0 = normalize_track_cfg(cfg.get("track_cfg"))
    max_box_area = float(_tune0["max_box_area"])
    dropped_big = 0
    for i, bl in enumerate(locate_boxes):
        kept = []
        for b in bl:
            bb = b.get("bbox") if isinstance(b, dict) else None
            if (isinstance(bb, (list, tuple)) and len(bb) == 4
                    and float(bb[2]) * float(bb[3]) > max_box_area):
                dropped_big += 1
                continue
            kept.append(b)
        locate_boxes[i] = kept
    total_boxes = sum(len(b) for b in locate_boxes)
    if on_log:
        on_log(f"定位完成：{len(keys)} 张共 {total_boxes} 个候选框（复用缓存 {reused} 张）"
               + (f"；过滤整箱/背景大框 {dropped_big} 个" if dropped_big else ""))

    # ---- 2) 跨帧聚合成实例轨迹，并为每条轨迹挑最清晰的 1~2 个裁剪 ----
    tune = normalize_track_cfg(cfg.get("track_cfg"))
    try:
        anchor_sec = max(0.05, float(cfg.get("anchor_sec", 0.25) or 0.25))
    except Exception:
        anchor_sec = 0.25
    gap_sec = float(tune["track_gap_sec"])
    if gap_sec <= 0:
        max_gap = None  # 0=不限：所有轨迹一直留在内存里，随时可被外观认回
        gap_desc = "不限（轨迹常驻内存）"
    else:
        max_gap = max(1, int(round(gap_sec / anchor_sec)))
        gap_desc = f"{gap_sec:g}s≈{max_gap} 个锚点"
    tracks = aggregate_tracks(locate_boxes, max_gap=max_gap, images=keys,
                              on_log=on_log, tuning=tune)
    if on_log:
        on_log(f"跨帧聚合：{total_boxes} 个候选框 → {len(tracks)} 个实例轨迹"
               f"（跨帧容忍 {gap_desc}，"
               f"外观权重 {tune['reid_weight']:g}，仅外观认回相似度≥{tune['reid_match_thr']:g}）")
    focus_jobs = []
    img_cache = {}
    for ti, t in enumerate(tracks):
        cands = []
        for fi, b in t["members"]:
            k = keys[fi]
            try:
                im = img_cache.get(k)
                if im is None:
                    if len(img_cache) > 16:
                        img_cache.clear()
                    im = Image.open(k).convert("RGB")
                    img_cache[k] = im
                rect = _padded_rect(b["bbox"])
                aspect = (b["bbox"][2] * im.size[0]) / max(1.0, b["bbox"][3] * im.size[1])
                native = _crop_rect(im, rect)
                # 清晰度在“短边统一到约 320px”的尺度上计算，不同大小目标的模糊判定才可比
                sc = max(1.0, 320.0 / float(max(1, min(native.size))))
                probe = native if sc == 1.0 else native.resize(
                    (max(1, int(native.width * sc)), max(1, int(native.height * sc))), Image.LANCZOS)
                sharp = _crop_sharpness(probe)
                if sharp <= 0:
                    continue
                score = sharp * (min(native.size) ** 0.5)
                cands.append((score, fi, rect, aspect, _ahash(native), sharp, native))
            except Exception:
                continue
        if not cands:
            continue
        cands.sort(key=lambda c: c[0], reverse=True)
        # 不再按程序清晰度阈值提前跳过候选：模糊/过暗/非物料统一交给 AI 在精看时判断（usable/clarity），
        # 保证换视频、换场景不用调阈值；清晰度只用于给同一实例挑最清楚的 1~2 帧来精看。
        picked = [cands[0]]
        for c in cands[1:]:
            if c[1] != picked[0][1] and _hash_dist(picked[0][4], c[4]) >= 3:
                picked.append(c)
                break
        for rank, (score, fi, rect, aspect, _h, _sh, native) in enumerate(picked):
            try:
                digest = hashlib.sha1(native.tobytes() + prompt_tag.encode()).hexdigest()[:16]
            except Exception:
                digest = f"{ti}-{fi}-{rank}"
            focus_jobs.append({"track": ti, "rank": rank, "rect": rect, "aspect": aspect,
                               "key": f"~crop/{digest}", "sig": f"focus:{prompt_tag}",
                               "frame": fi, "score": score, "path": keys[fi]})
    img_cache.clear()

    # ---- 3) 单物体精看（并发；模型自带 zoom_region 工具，是否放大由它自己决定） ----
    def _focus_task(job):
        hit = _cache_get(job["key"], job["sig"])
        if hit is not None:
            meta = hit[2] if len(hit) > 2 else {}
            res = meta.get("focus") if isinstance(meta, dict) else None
            if isinstance(res, dict) and res.get("name"):
                return res, True
        im = Image.open(job["path"]).convert("RGB")
        res = _focus_one(cfg, im, job["rect"], job["aspect"])
        _cache_put(job["key"], job["sig"], [res["name"]],
                   {res["name"]: res.get("desc", "")}, {"focus": res})
        return res, False

    focus_results = [[] for _ in tracks]
    done = 0
    if focus_jobs:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_focus_task, j): idx for idx, j in enumerate(focus_jobs)}
            for fut in as_completed(futs):
                idx = futs[fut]
                job = focus_jobs[idx]
                done += 1
                try:
                    res, was_cached = fut.result()
                except Exception as e:
                    if on_log:
                        on_log(f"精看 {done}/{len(focus_jobs)} 失败（实例 {job['track'] + 1}）：{e}")
                    continue
                focus_results[job["track"]].append((job["rank"], res, job))
                if on_log:
                    lab = (res.get("label") or {}).get("text") or ""
                    tag = f"，标签:{lab}" if lab else ""
                    if _weak_read(res):
                        why = res.get("clarity") or ("非独立物料" if res.get("usable") is False else "看不清")
                        tag += f"，AI判定不可用:{why}"
                    zm = int(res.get("zooms") or 0)
                    ztag = f"，自主放大{zm}次" if zm else "，未放大"
                    th = re.sub(r"\s+", "", str(res.get("thought") or ""))[:18]
                    ttag = f"，想法:{th}" if th else ""
                    on_log(f"精看 {done}/{len(focus_jobs)}：{display_name(keys[job['frame']])} "
                           f"实例{job['track'] + 1} → {res['name']}{tag}{ztag}{ttag}"
                           f"{'（复用缓存）' if was_cached else ''}")

    # ---- 4) 逐轨迹汇总结论：多路读数投票 + 标签区分词拼名 ----
    track_recs = []
    dropped_unusable = 0
    for ti, items in enumerate(focus_results):
        if not items:
            continue
        items_sorted = sorted(items, key=lambda it: it[0])
        goods = [it for it in items_sorted if not _weak_read(it[1])]
        if not goods:
            dropped_unusable += 1
            continue
        label_text = _vote_label(goods)
        primary = goods[0][1]
        if label_text:
            for _rank, res, _job in goods:
                if _norm_label_text((res.get("label") or {}).get("text") or "") == label_text:
                    primary = res
                    break
        base_name = primary["name"]
        # 标签/编号是物料身份的一部分（如镜像件 T/U、R 编号）：照旧拼进类别名，
        # 后续归并时标签不同的名称不会被合并
        final_name = _compose_name(base_name, label_text)
        attrs = dict(primary.get("meta") or {})
        if label_text:
            lab = primary.get("label") or {}
            shape = lab.get("shape") or "标签"
            fg = lab.get("fg") or ""
            note = f"贴{shape}标签，内容{label_text}" + (f"（{fg}）" if fg else "")
            old_s = str(attrs.get("structure", "") or "").strip()
            attrs["structure"] = (old_s + "；" + note if old_s else note)[:60]
        desc = primary.get("desc") or ""
        if label_text and label_text not in desc:
            desc = (desc + f"；标签：{label_text}").strip("；")
        alts = [r["name"] for _rk, r, _jb in goods
                if r.get("name") and r["name"] != base_name]
        vote_goods = [{"rank": rk, "name": r.get("name", ""),
                       "label": _norm_label_text((r.get("label") or {}).get("text") or "")}
                      for rk, r, _jb in goods]
        track_recs.append({"name": final_name, "desc": desc, "meta": attrs, "alts": alts,
                           "score": goods[0][2]["score"], "track": ti,
                           "base": base_name, "label_text": label_text,
                           "label_tok": _label_token(label_text),
                           "members": [(fi, b["bbox"]) for fi, b in tracks[ti]["members"]],
                           "goods": vote_goods})
    if on_log:
        on_log(f"实例归纳：{len(tracks)} 条轨迹 → {len(track_recs)} 条有效实例记录"
               + (f"；AI 判定看不清/非物料 {dropped_unusable} 条（未建类）" if dropped_unusable else ""))
    # 同一件实物被拆成多段轨迹时，按标签编号统一身份（同一编号合为一类，不同编号如 T/U 镜像件不合并）
    track_recs = _consensus_track_names(track_recs)
    if on_log and any(r.get("label_tok") for r in track_recs):
        uniq = len({r["name"] for r in track_recs})
        on_log(f"标签编号统一：带编号轨迹按编号归组并统一基础名（候选名 {uniq} 个）")

    names, desc, meta_in, extra_aliases = [], {}, {}, {}
    for rec in sorted(track_recs, key=lambda r: r["score"], reverse=True):
        n = rec["name"]
        if n in desc:
            m0 = meta_in.get(n) or {}
            for k, v in rec["meta"].items():
                if v and not m0.get(k):
                    m0[k] = v
            if m0:
                meta_in[n] = m0
            if rec["desc"] and not desc.get(n):
                desc[n] = rec["desc"]
            continue
        names.append(n)
        desc[n] = rec["desc"]
        if rec["meta"]:
            meta_in[n] = rec["meta"]
        for alt in rec["alts"]:
            if alt and alt != n and not _merge_conflict(alt, n, meta_in):
                extra_aliases.setdefault(alt, n)
    if not names:
        if on_log:
            on_log("未定位到任何物料：场景基准清单为空")
        return {"names": [], "desc": {}, "aliases": {}, "meta": {},
                "keyframes": [display_name(k) for k in keys], "frames": {}, "refill": []}
    if on_log:
        on_log(f"实例归纳去重：{len(track_recs)} 条实例 → {len(names)} 类候选"
               f"（{'、'.join(names)}）")
    names, desc, aliases, meta_out = consolidate_names(cfg, names, desc, meta=meta_in,
                                                       on_log=on_log)
    for alt, can in extra_aliases.items():
        if can in names and alt not in names and alt != can:
            aliases.setdefault(alt, can)
    n_before = len(names)
    names, desc, aliases, meta_out = _merge_same_frame_label_dupes(
        names, desc, aliases, meta_out, track_recs, tracks)
    if on_log and len(names) != n_before:
        merged = [f"{k}→{v}" for k, v in aliases.items()
                  if k not in names and k in desc]
        on_log(f"同物重读归并：{n_before} 类 → {len(names)} 类（同帧同位置重叠，判定是同一件物品被读成不同标签）")
    # 边认边标：每条轨迹的规范名直接写成逐帧标注框（定位框 + 识别结果合并），
    # 标注阶段可直接落盘；定位漏掉的帧（空列表或不在表里）再由闭集检测补标。
    frames = {display_name(k): [] for k in keys}
    covered = [[] for _ in keys]
    for rec in track_recs:
        canon = rec["name"]
        if canon not in names:
            canon = aliases.get(canon) or normalize_name(canon, names, aliases)
        if not canon or canon not in names:
            continue
        for fi, b in tracks[rec["track"]]["members"]:
            if 0 <= fi < len(keys):
                bx, by, bw, bh = b["bbox"]
                covered[fi].append(b["bbox"])
                frames.setdefault(display_name(keys[fi]), []).append(
                    (canon, bx, by, bw, bh))
    for nm, boxes in list(frames.items()):
        frames[nm] = [[n, x, y, w, h] for n, x, y, w, h in dedupe_boxes(boxes)]
    # 方法2：AI 只看锚点帧，锚点之间的帧用本地光流跟踪把框补上（零 token），
    # 这样导入全帧（上千帧）时 token 只按锚点数花，标注仍覆盖每一帧。
    if len(images) > len(keys):
        frames, local_ok, local_empty = propagate_local_boxes(
            keys, frames, images, display_name, on_log=on_log,
            score_thr=tune["tracker_score_thr"])
        if on_log:
            on_log(f"本地跟踪补全帧：AI 只看 {len(keys)} 个锚点帧，其余 {len(images) - len(keys)} 帧本地跟踪"
                   f"（跟出框 {local_ok} 帧，跟丢/空 {local_empty} 帧；空的标注时补标）")
    # 可疑遗漏帧：定位阶段在这帧找到过框，但有些框没归入任何物料（单帧模糊被跳过、精看失败、
    # 读数太弱被丢弃）——标注阶段对这些帧整帧用清单补标一次，避免漏标（如最后一帧的深色长条）。
    refill = []
    for fi in range(len(keys)):
        for lb in locate_boxes[fi]:
            if any(_iou(lb["bbox"], cb) >= 0.35 for cb in covered[fi]):
                continue
            refill.append(display_name(keys[fi]))
            break
    manifest = {"names": names, "desc": desc, "aliases": aliases, "meta": meta_out,
                "keyframes": [display_name(k) for k in keys], "frames": frames,
                "refill": refill}
    if on_log:
        n_ok = sum(1 for b in frames.values() if b)
        tail = f"；{len(refill)} 帧有未归类对象，标注时整帧补标" if refill else ""
        on_log(f"场景基准清单建立：{len(names)} 类物料（{'、'.join(names)}）；"
               f"边认边标已生成 {n_ok}/{len(frames)} 帧标注框{tail}")
    return manifest


def manifest_frame_boxes(manifest, frame_name):
    """取盘点阶段为某帧直接生成的标注框 [(规范名,x,y,w,h)]；
    返回 None 表示该帧没有可直接用的结果（空帧、可疑遗漏帧，或清单里找不到该名称），
    需要走闭集检测补标。"""
    if not manifest or not isinstance(manifest.get("frames"), dict):
        return None
    if frame_name in set(manifest.get("refill") or []):
        return None
    raw = manifest["frames"].get(frame_name)
    if not raw:
        return None
    names = manifest.get("names") or []
    aliases = manifest.get("aliases") or {}
    out = []
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 5:
            continue
        name = str(item[0])
        try:
            x, y, w, h = [float(v) for v in item[1:]]
        except Exception:
            continue
        if name not in names:
            name = aliases.get(name) or normalize_name(name, names, aliases)
        if name and name in names:
            out.append((name, x, y, w, h))
    return dedupe_boxes(out) if out else None


def annotate_batch(cfg, targets, classes, manifest, workers, cancel=None,
                   on_log=None, on_saved=None, on_error=None):
    """并发批量标注：按 workers 并发调用，每完成一张回调 on_saved(path, boxes, dt)。

    返回 (成功数, 总数, 是否中断, 成功耗时合计)。"""
    okc, total_time, cancelled = 0, 0.0, False
    with ThreadPoolExecutor(max_workers=max(1, min(MAX_WORKERS, workers))) as ex:
        futs = {ex.submit(detect_with_retry, cfg, p, classes, manifest): p
                for p in targets}
        for fut in as_completed(futs):
            if cancel is not None and cancel.is_set():
                cancelled = True
                ex.shutdown(wait=False, cancel_futures=True)
                break
            path = futs[fut]
            try:
                boxes, elapsed, err = fut.result()
            except Exception as e:  # pragma: no cover - 防御
                boxes, elapsed, err = None, 0.0, str(e)
            if err:
                if on_error:
                    on_error(path, err, elapsed)
            else:
                total_time += elapsed
                okc += 1
                if on_saved:
                    on_saved(path, boxes, elapsed)
    return okc, len(targets), cancelled, total_time
