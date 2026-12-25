# -*- coding: utf-8 -*-
"""v2 标注离线评测基准：把 annotate_v2 结果与人工 YOLO 标注逐帧对比，输出多指标。

指标：
- 框级：precision / recall / f1（IoU 贪心匹配）、匹配框平均/中位 IoU；
- 类别：预测类到参考类的主映射、匹配框类别一致率、综合类一致率；
- 分组：已匹配框的 B³ 精确率、召回率和 F1，列出混类、拆类及对应框数；
- 膨胀：预测类数/参考类数（class_inflation）、无匹配来源的预测类（unmapped_pred_classes）；
- 复核：待复核框占比（review_rate）、复核条目数、失败帧数；
- 合法性：无效 kind 的类别列表（invalid_kind_classes）。

用法：
  python v2_bench.py --gt-project <项目目录> --result <result.json> [--video-name 名] [--iou 0.5]
  python v2_bench.py --suite <suite.json> [--out report.json]
suite.json 为案例列表（[{"name","gt_project","result","video_name","iou"}] 或 {"cases":[...]}）。
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

_TRAINER = Path(__file__).resolve().parent.parent
if str(_TRAINER) not in sys.path:
    sys.path.insert(0, str(_TRAINER))

from ltcore.config import is_invalid_kind  # noqa: E402


def _iou(a, b):
    ax, ay, aw, ah = [float(v) for v in a[:4]]
    bx, by, bw, bh = [float(v) for v in b[:4]]
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def _frame_key(rel):
    """帧路径归一（去扩展名、统一斜杠），避免预测与标注的图片后缀不一致。"""
    s = str(rel).replace("\\", "/")
    if "." in s.rsplit("/", 1)[-1]:
        s = s.rsplit(".", 1)[0]
    return s


def load_gt_project(project_root, video_name=None):
    """读取项目 YOLO 标注：返回 (classes, {frame_key: [(name,x,y,w,h)]})。"""
    root = Path(project_root)
    classes = [ln.strip() for ln in (root / "classes.txt").read_text("utf-8").splitlines()
               if ln.strip()]
    labels_root = root / "labels"
    if video_name:
        cand = labels_root / "video" / video_name
        files = sorted(cand.glob("*.txt")) if cand.exists() else []
    else:
        files = sorted(labels_root.rglob("*.txt"))
    frames = {}
    for lp in files:
        rel = lp.relative_to(labels_root).with_suffix("").as_posix()
        items = []
        for ln in lp.read_text("utf-8").splitlines():
            f = ln.split()
            if len(f) != 5:
                continue
            try:
                ci = int(float(f[0]))
                cx, cy, w, h = [float(v) for v in f[1:5]]
            except ValueError:
                continue
            if 0 <= ci < len(classes):
                items.append((classes[ci], cx - w / 2.0, cy - h / 2.0, w, h))
        frames[_frame_key(rel)] = items
    return classes, frames


def load_result(source):
    """result 可为 manifest dict 或结果 JSON 路径。"""
    if isinstance(source, dict):
        return source
    return json.loads(Path(source).read_text("utf-8"))


def pred_frames_by_key(result):
    out = {}
    for rel, items in (result.get("frames") or {}).items():
        boxes = []
        for it in items or []:
            if not isinstance(it, (list, tuple)) or len(it) < 5:
                continue
            try:
                boxes.append((str(it[0]), float(it[1]), float(it[2]),
                              float(it[3]), float(it[4])))
            except (TypeError, ValueError):
                continue
        out[_frame_key(rel)] = boxes
    return out


def greedy_match(pred, ref, iou_thr=0.5):
    """按 IoU 降序贪心匹配，返回 (pairs, unmatched_pred, unmatched_ref)。"""
    cand = []
    for i, p in enumerate(pred):
        for j, r in enumerate(ref):
            v = _iou(p[1:], r[1:])
            if v >= iou_thr:
                cand.append((v, i, j))
    cand.sort(key=lambda x: (-x[0], x[1], x[2]))
    used_p, used_r, pairs = set(), set(), []
    for v, i, j in cand:
        if i in used_p or j in used_r:
            continue
        used_p.add(i)
        used_r.add(j)
        pairs.append((pred[i], ref[j], v))
    up = [p for i, p in enumerate(pred) if i not in used_p]
    ur = [r for j, r in enumerate(ref) if j not in used_r]
    return pairs, up, ur


def _grouping_metrics(conf):
    """按匹配框平均同组纯度、同类完整度，不要求预测名与人工类名相同。"""
    by_pred, by_ref = {}, {}
    for (pred, ref), count in conf.items():
        by_pred.setdefault(pred, {})[ref] = count
        by_ref.setdefault(ref, {})[pred] = count
    total = sum(conf.values())

    def average(groups):
        return sum(sum(n * n for n in row.values()) / sum(row.values())
                   for row in groups.values()) / total if total else 0.0

    precision, recall = average(by_pred), average(by_ref)
    f1 = 2 * precision * recall / (precision + recall) if total else 0.0
    return {
        "bcubed_precision": round(precision, 4),
        "bcubed_recall": round(recall, 4),
        "bcubed_f1": round(f1, 4),
        "mixed_classes": {p: row for p, row in by_pred.items() if len(row) > 1},
        "split_classes": {r: row for r, row in by_ref.items() if len(row) > 1},
    }


def evaluate_result(result, gt_classes, gt_frames, iou_thr=0.5, name=""):
    """对比单个场景结果与参考标注，返回指标字典。"""
    res = load_result(result)
    pred_frames = pred_frames_by_key(res)
    keys = sorted(set(gt_frames) | set(pred_frames))
    n_pred = n_ref = n_match = 0
    conf = Counter()
    ious = []
    for key in keys:
        pred = pred_frames.get(key, [])
        ref = gt_frames.get(key, [])
        pairs, _up, _ur = greedy_match(pred, ref, iou_thr)
        n_pred += len(pred)
        n_ref += len(ref)
        n_match += len(pairs)
        for p, r, v in pairs:
            conf[(p[0], r[0])] += 1
            ious.append(v)
    precision = n_match / float(max(1, n_pred))
    recall = n_match / float(max(1, n_ref))
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    ious_sorted = sorted(ious)
    mean_iou = sum(ious) / max(1, len(ious))
    median_iou = ious_sorted[len(ious_sorted) // 2] if ious_sorted else 0.0

    pred_classes = [str(x) for x in (res.get("names") or []) if str(x)]
    ref_set = list(gt_classes or [])
    mapping, correct = {}, 0
    for pc in pred_classes:
        row = [(rc, conf[(pc, rc)]) for rc in ref_set if conf[(pc, rc)]]
        if row:
            row.sort(key=lambda t: (-t[1], t[0]))
            mapping[pc] = row[0][0]
            correct += row[0][1]
    unmapped = [pc for pc in pred_classes if pc not in mapping]
    class_agree = correct / float(max(1, n_match))
    overall = correct / float(max(1, n_pred + n_ref - n_match))

    pred_counts = Counter()
    for boxes in pred_frames.values():
        for b in boxes:
            pred_counts[b[0]] += 1
    meta = res.get("meta") or {}
    invalid_kinds = [c for c in pred_classes
                     if str((meta.get(c) or {}).get("kind") or "").strip() == ""
                     or is_invalid_kind((meta.get(c) or {}).get("kind"))]
    stats = res.get("stats") or {}
    boxes_total = int(stats.get("boxes") or n_pred or 0)
    unresolved = int(stats.get("unresolved") or 0)
    review = res.get("review") or []
    review_tracks = sum(1 for r in review if isinstance(r, dict) and r.get("kind") == "track")
    failed_frames = int(stats.get("failed_frames") or 0)

    return {
        "name": name,
        "iou_thr": float(iou_thr),
        "frames": len(keys),
        "n_pred": n_pred,
        "n_ref": n_ref,
        "n_match": n_match,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "mean_iou": round(mean_iou, 4),
        "median_iou": round(median_iou, 4),
        "pred_classes": len(pred_classes),
        "ref_classes": len(ref_set),
        "class_inflation": round(len(pred_classes) / float(max(1, len(ref_set))), 4),
        "mapping": mapping,
        "unmapped_pred_classes": unmapped,
        "class_agree_on_matched": round(class_agree, 4),
        **_grouping_metrics(conf),
        "overall": round(overall, 4),
        "pred_class_counts": dict(pred_counts.most_common()),
        "review_items": len(review),
        "review_tracks": review_tracks,
        "unresolved": unresolved,
        "boxes_total": boxes_total,
        "review_rate": round(unresolved / float(max(1, boxes_total)), 4),
        "failed_frames": failed_frames,
        "invalid_kind_classes": invalid_kinds,
        "stats": dict(stats),
    }


def evaluate_case(case):
    """按案例 dict 评测：name/gt_project/result/video_name/iou。"""
    gt_classes, gt_frames = load_gt_project(case["gt_project"], case.get("video_name"))
    res = load_result(case["result"])
    if not case.get("video_name") and gt_frames:
        # 未指定视频且项目只有一个视频目录时，只评估有标注的帧（已由 load 全量读入）
        pass
    return evaluate_result(res, gt_classes, gt_frames, case.get("iou", 0.5),
                           name=str(case.get("name") or ""))


def evaluate_suite(cases):
    return [evaluate_case(c) for c in cases]


def format_report(results):
    lines = []
    for r in results:
        lines.append("=" * 60)
        lines.append("场景：%s（IoU≥%.2f）" % (r["name"] or "-", r["iou_thr"]))
        lines.append("  框：pred=%d ref=%d matched=%d  P=%.3f R=%.3f F1=%.3f  "
                     "meanIoU=%.3f" % (
                         r["n_pred"], r["n_ref"], r["n_match"], r["precision"],
                         r["recall"], r["f1"], r["mean_iou"]))
        lines.append("  类别：pred=%d ref=%d 膨胀=%.2f  匹配一致=%.3f  综合=%.3f  "
                     "无匹配预测类=%s" % (
                         r["pred_classes"], r["ref_classes"], r["class_inflation"],
                         r["class_agree_on_matched"], r["overall"],
                         "、".join(r["unmapped_pred_classes"]) or "无"))
        lines.append("  匹配框分组 B³：纯度=%.4f 完整度=%.4f F1=%.4f" % (
            r["bcubed_precision"], r["bcubed_recall"], r["bcubed_f1"]))
        lines.append("  异类混并：" + json.dumps(r["mixed_classes"], ensure_ascii=False))
        lines.append("  同类拆分：" + json.dumps(r["split_classes"], ensure_ascii=False))
        lines.append("  复核：条目=%d 待复核框=%d/%d 比例=%.3f 失败帧=%d 无效kind=%s" % (
            r["review_items"], r["unresolved"], r["boxes_total"], r["review_rate"],
            r["failed_frames"], "、".join(r["invalid_kind_classes"]) or "无"))
        lines.append("  主映射：%s" % json.dumps(r["mapping"], ensure_ascii=False))
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description="v2 标注离线评测基准")
    ap.add_argument("--suite", help="suite.json 路径（案例列表）")
    ap.add_argument("--gt-project", help="参考标注项目目录（classes.txt + labels/）")
    ap.add_argument("--result", help="annotate_v2 结果 JSON")
    ap.add_argument("--video-name", default=None, help="仅评估该视频目录的标注帧")
    ap.add_argument("--iou", type=float, default=0.5, help="框匹配 IoU 阈值")
    ap.add_argument("--name", default="", help="单场景名称")
    ap.add_argument("--out", default=None, help="指标 JSON 输出路径")
    args = ap.parse_args(argv)
    if args.suite:
        data = json.loads(Path(args.suite).read_text("utf-8"))
        cases = data.get("cases") if isinstance(data, dict) else data
        results = evaluate_suite(cases or [])
    else:
        if not args.gt_project or not args.result:
            ap.error("需要 --suite 或同时提供 --gt-project 与 --result")
        results = [evaluate_case({
            "name": args.name or Path(args.result).stem,
            "gt_project": args.gt_project,
            "result": args.result,
            "video_name": args.video_name,
            "iou": args.iou,
        })]
    print(format_report(results))
    if args.out:
        Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=1),
                                  encoding="utf-8")
        print("已写入指标：" + str(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
