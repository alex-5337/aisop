# -*- coding: utf-8 -*-
r"""离线评测基准 v2_bench 测试：框级匹配、类别映射、膨胀与复核指标。"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

_TRAINER = Path(__file__).resolve().parent.parent  # code/trainer
if str(_TRAINER) not in sys.path:
    sys.path.insert(0, str(_TRAINER))

from tools import v2_bench  # noqa: E402


def _yolo_line(cls_idx, x, y, w, h):
    return "%d %.6f %.6f %.6f %.6f" % (cls_idx, x + w / 2.0, y + h / 2.0, w, h)


class TestV2Bench(unittest.TestCase):
    def _make_case(self, root):
        gt = root / "gt_proj"
        (gt / "labels" / "video" / "v1").mkdir(parents=True)
        (gt / "classes.txt").write_text("盒子\n线缆\n", encoding="utf-8")
        lines = [
            _yolo_line(0, 0.10, 0.10, 0.20, 0.20),
            _yolo_line(1, 0.50, 0.50, 0.20, 0.10),
            _yolo_line(0, 0.70, 0.70, 0.10, 0.10),
        ]
        (gt / "labels" / "video" / "v1" / "0001.txt").write_text(
            "\n".join(lines) + "\n", encoding="utf-8")
        result = {
            "names": ["盒子", "线缆"],
            "meta": {"盒子": {"kind": "盒"}, "线缆": {"kind": "其他"}},
            "frames": {
                "video/v1/0001.jpg": [
                    ["盒子", 0.10, 0.10, 0.20, 0.20],
                    ["线缆", 0.70, 0.70, 0.10, 0.10],
                    ["盒子", 0.40, 0.40, 0.05, 0.05],
                ],
            },
            "review": [{"track_id": 1, "kind": "track", "reasons": ["待确认"]}],
            "stats": {"boxes": 5, "unresolved": 1, "failed_frames": 0},
        }
        res_path = root / "res.json"
        res_path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        return gt, res_path

    def test_evaluate_case_metrics(self):
        tmp = tempfile.TemporaryDirectory(prefix="v2bench_")
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        gt, res_path = self._make_case(root)
        r = v2_bench.evaluate_case({
            "name": "s1", "gt_project": str(gt), "result": str(res_path),
            "video_name": "v1", "iou": 0.5})
        self.assertEqual(r["n_pred"], 3)
        self.assertEqual(r["n_ref"], 3)
        self.assertEqual(r["n_match"], 2)
        self.assertAlmostEqual(r["precision"], 2 / 3, places=3)
        self.assertAlmostEqual(r["recall"], 2 / 3, places=3)
        self.assertAlmostEqual(r["f1"], 2 / 3, places=3)
        self.assertEqual(r["mapping"], {"盒子": "盒子", "线缆": "盒子"})
        self.assertEqual(r["unmapped_pred_classes"], [])
        self.assertAlmostEqual(r["class_agree_on_matched"], 1.0, places=3)
        self.assertEqual(r["split_classes"], {"盒子": {"盒子": 1, "线缆": 1}})
        self.assertEqual(r["mixed_classes"], {})
        self.assertEqual(r["bcubed_precision"], 1.0)
        self.assertEqual(r["bcubed_recall"], 0.5)
        self.assertEqual(r["bcubed_f1"], 0.6667)
        self.assertAlmostEqual(r["overall"], 0.5, places=3)
        self.assertAlmostEqual(r["class_inflation"], 1.0, places=3)
        self.assertEqual(r["pred_class_counts"], {"盒子": 2, "线缆": 1})
        self.assertEqual(r["review_items"], 1)
        self.assertEqual(r["review_tracks"], 1)
        self.assertAlmostEqual(r["review_rate"], 0.2, places=3)
        self.assertEqual(r["invalid_kind_classes"], ["线缆"])

    def test_two_classes_mixed_in_one_penalizes_precision(self):
        box = [0.1, 0.2, 0.3, 0.4]
        ref = {"a": [["左件", *box]], "b": [["右件", *box]], "c": [["右件", *box]]}
        res = {"names": ["支撑件"], "frames": {k: [["支撑件", *box]] for k in ref}}
        r = v2_bench.evaluate_result(res, ["左件", "右件"], ref)
        self.assertEqual(r["mixed_classes"], {"支撑件": {"左件": 1, "右件": 2}})
        self.assertEqual(r["split_classes"], {})
        self.assertEqual(r["bcubed_precision"], 0.5556)
        self.assertEqual(r["bcubed_recall"], 1.0)
        self.assertEqual(r["bcubed_f1"], 0.7143)

    def test_evaluate_unmapped_extra_class_and_missing_frame(self):
        tmp = tempfile.TemporaryDirectory(prefix="v2bench2_")
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        gt, res_path = self._make_case(root)
        result = json.loads(res_path.read_text("utf-8"))
        # 去掉帧预测，追加一个无参考来源的预测类
        result["frames"] = {
            "video/v1/0002.jpg": [["支架", 0.10, 0.10, 0.20, 0.20]],
        }
        result["names"] = ["支架"]
        result["meta"] = {"支架": {"kind": "支架"}}
        result["stats"] = {"boxes": 4, "unresolved": 0}
        result["review"] = []
        res2 = root / "res2.json"
        res2.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        r = v2_bench.evaluate_case({
            "name": "s2", "gt_project": str(gt), "result": str(res2),
            "video_name": "v1", "iou": 0.5})
        self.assertEqual(r["n_pred"], 1)
        self.assertEqual(r["n_ref"], 3)
        self.assertEqual(r["n_match"], 0)
        self.assertEqual(r["bcubed_f1"], 0.0)
        self.assertEqual(r["unmapped_pred_classes"], ["支架"])
        self.assertAlmostEqual(r["class_inflation"], 0.5, places=3)
        self.assertEqual(r["mapping"], {})
        self.assertAlmostEqual(r["review_rate"], 0.0, places=3)
        self.assertEqual(r["frames"], 2)

    def test_suite_cli_writes_report(self):
        tmp = tempfile.TemporaryDirectory(prefix="v2bench3_")
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        gt, res_path = self._make_case(root)
        suite = root / "suite.json"
        suite.write_text(json.dumps({"cases": [{
            "name": "场景A", "gt_project": str(gt), "result": str(res_path),
            "video_name": "v1", "iou": 0.5}]}, ensure_ascii=False), encoding="utf-8")
        out = root / "report.json"
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = v2_bench.main(["--suite", str(suite), "--out", str(out)])
        self.assertEqual(rc, 0)
        self.assertIn("场景A", buf.getvalue())
        self.assertIn("F1=0.667", buf.getvalue())
        data = json.loads(out.read_text("utf-8"))
        self.assertEqual(len(data), 1)
        self.assertEqual(data[0]["name"], "场景A")
        self.assertEqual(data[0]["n_match"], 2)

    def test_frame_key_normalizes_extension_and_slashes(self):
        self.assertEqual(v2_bench._frame_key("video\\v1\\0001.jpg"), "video/v1/0001")
        self.assertEqual(v2_bench._frame_key("video/v1/0001.png"), "video/v1/0001")


if __name__ == "__main__":
    unittest.main(verbosity=2)
