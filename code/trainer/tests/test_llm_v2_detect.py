# -*- coding: utf-8 -*-
r"""llm_v2 找框与几何测试：几何短轨、检测解析、帧裁剪、meta 继承与缺口补查（不联网）。"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

_TRAINER = Path(__file__).resolve().parent.parent  # code/trainer
if str(_TRAINER) not in sys.path:
    sys.path.insert(0, str(_TRAINER))

from ltcore import llm_v2  # noqa: E402
from ltcore.llm_v2 import (  # noqa: E402
    _geom_score, _norm_xywh_from_xyxy, _parse_detections, build_geometry_tracklets)
from ltcore.llm_v2 import detect as detect_mod  # noqa: E402
from v2_fixtures import BOX_A, BOX_B, _kind, _make_image, _patch_llm  # noqa: E402


def _det(box, conf="high"):
    return {"box": list(box), "confidence": conf}


class TestGeometryTracklets(unittest.TestCase):
    def test_continuous_frames_form_single_track(self):
        fds = [[_det(BOX_A)] for _ in range(4)]
        tracks = build_geometry_tracklets(fds)
        self.assertEqual(len(tracks), 1)
        self.assertEqual([m["fi"] for m in tracks[0]["members"]], [0, 1, 2, 3])
        self.assertEqual((tracks[0]["start"], tracks[0]["end"]), (0, 3))

    def test_gap_within_geom_gap_still_links(self):
        fds = [[_det(BOX_A)], [], [_det(BOX_A)]]
        tracks = build_geometry_tracklets(fds, geom_gap=2)
        self.assertEqual(len(tracks), 1)
        self.assertEqual([m["fi"] for m in tracks[0]["members"]], [0, 2])

    def test_long_gap_splits_into_two_tracks(self):
        fds = [[_det(BOX_A)], [], [], [_det(BOX_A)]]
        tracks = build_geometry_tracklets(fds, geom_gap=2)
        self.assertEqual(len(tracks), 2)
        self.assertEqual([m["fi"] for m in tracks[0]["members"]], [0])
        self.assertEqual([m["fi"] for m in tracks[1]["members"]], [3])

    def test_adjacent_objects_do_not_merge(self):
        left = [0.10, 0.10, 0.20, 0.20]
        right = [0.26, 0.12, 0.20, 0.20]
        fds = []
        for t in range(6):
            fds.append([_det(right), _det(left)] if t % 2 else [_det(left), _det(right)])
        tracks = build_geometry_tracklets(fds)
        self.assertEqual(len(tracks), 2)
        for tr in tracks:
            self.assertEqual([m["fi"] for m in tr["members"]], [0, 1, 2, 3, 4, 5])
        for tr in tracks:
            first = tr["members"][0]["box"]
            self.assertTrue(all(m["box"] == first for m in tr["members"]))

    def test_two_far_objects_never_swap(self):
        fds = [[_det(BOX_B), _det(BOX_A)] if t % 2 else [_det(BOX_A), _det(BOX_B)]
               for t in range(5)]
        tracks = build_geometry_tracklets(fds)
        self.assertEqual(len(tracks), 2)
        for tr in tracks:
            self.assertEqual(len({tuple(m["box"]) for m in tr["members"]}), 1)
            self.assertEqual(len(tr["members"]), 5)

    def test_new_object_late_starts_new_track(self):
        fds = [[_det(BOX_A)], [_det(BOX_A)],
               [_det(BOX_A), _det(BOX_B)], [_det(BOX_A), _det(BOX_B)]]
        tracks = build_geometry_tracklets(fds)
        self.assertEqual(len(tracks), 2)
        a = [t for t in tracks if t["members"][0]["box"] == BOX_A][0]
        b = [t for t in tracks if t["members"][0]["box"] == BOX_B][0]
        self.assertEqual((a["start"], a["end"]), (0, 3))
        self.assertEqual((b["start"], b["end"]), (2, 3))


class TestParseDetections(unittest.TestCase):
    def test_zero_to_1000_normalized_parse(self):
        obj = {"objects": [{"box": [100, 200, 300, 400], "confidence": "high"}]}
        out = _parse_detections(obj, 1000, 1000)
        self.assertEqual(len(out), 1)
        for a, b in zip(out[0]["box"], [0.1, 0.2, 0.2, 0.2]):
            self.assertAlmostEqual(a, b, places=9)

    def test_parse_aliases_and_confidence(self):
        obj = {"detections": [
            {"bbox": [0, 0, 1000, 1000], "confidence": "medium"},
            {"bbox_2d": [10, 10, 200, 200], "confidence": "weird"},
            {"box": [0, 0, 200, 200], "confidence": "high"},
            {"box": None}, {"box": [1, 2, 3]}, "junk"]}
        out = _parse_detections(obj, 0, 0)
        self.assertEqual(len(out), 2)
        self.assertEqual(out[0]["confidence"], "high")
        self.assertEqual(out[1]["confidence"], "low")

    def test_duplicate_boxes_removed(self):
        obj = {"objects": [{"box": [100, 100, 400, 400], "confidence": "high"},
                           {"box": [100, 100, 400, 400], "confidence": "low"},
                           {"box": [101, 101, 401, 401], "confidence": "high"},
                           {"box": [500, 500, 800, 800], "confidence": "high"}]}
        out = _parse_detections(obj, 1000, 1000)
        self.assertEqual(len(out), 2)

    def test_distinct_close_objects_kept(self):
        obj = {"objects": [{"box": [100, 100, 400, 400]}, {"box": [400, 100, 700, 400]}]}
        out = _parse_detections(obj, 1000, 1000)
        self.assertEqual(len(out), 2)

    def test_abnormal_inputs_return_empty(self):
        self.assertEqual(_parse_detections(None, 1000, 1000), [])
        self.assertEqual(_parse_detections("garbage", 1000, 1000), [])
        self.assertEqual(_parse_detections({"objects": "not-a-list"}, 1000, 1000), [])
        self.assertEqual(_parse_detections({"objects": []}, 1000, 1000), [])
        out = _parse_detections([{"box": [100, 100, 300, 300]}], 1000, 1000)
        self.assertEqual(len(out), 1)

    def test_norm_xywh_from_xyxy(self):
        r = _norm_xywh_from_xyxy([100, 200, 300, 400])
        for a, b in zip(r, [0.1, 0.2, 0.2, 0.2]):
            self.assertAlmostEqual(a, b)
        self.assertEqual(_norm_xywh_from_xyxy([0, 0, 1000, 1000]), [0.0, 0.0, 1.0, 1.0])
        r = _norm_xywh_from_xyxy([200, 400, 600, 800], 1000, 1000)
        for a, b in zip(r, [0.2, 0.4, 0.4, 0.4]):
            self.assertAlmostEqual(a, b)
        r = _norm_xywh_from_xyxy([-50, -50, 500, 500])
        self.assertEqual(r[0], 0.0); self.assertEqual(r[1], 0.0)
        r = _norm_xywh_from_xyxy([0.1, 0.2, 0.3, 0.4])
        for a, b in zip(r, [0.1, 0.2, 0.2, 0.2]):
            self.assertAlmostEqual(a, b)
        self.assertIsNone(_norm_xywh_from_xyxy(None))
        self.assertIsNone(_norm_xywh_from_xyxy(["x", "y", "z", "w"]))
        self.assertIsNone(_norm_xywh_from_xyxy([1, 2, 3]))
        self.assertIsNone(_norm_xywh_from_xyxy([100, 100, 102, 300]))

    def test_geom_score_none_when_mismatch(self):
        self.assertIsNone(_geom_score(BOX_A, BOX_B))
        self.assertIsNone(_geom_score(BOX_A, [0.15, 0.15, 0.02, 0.02]))
        s = _geom_score(BOX_A, list(BOX_A))
        self.assertIsNotNone(s)
        self.assertGreater(s, 0.0)
        s2 = _geom_score(BOX_A, [0.12, 0.12, 0.20, 0.20])
        self.assertLess(s2, s)


class TestGapCheck(unittest.TestCase):
    def test_gap_check_returns_box_and_uses_views_plus_target(self):
        tmp = tempfile.TemporaryDirectory(prefix="llmv2_gap_")
        self.addCleanup(tmp.cleanup)
        p = _make_image(Path(tmp.name) / "t.png", seed=1, size=128)
        asked = []
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            asked.append((prompt, len(images)))
            return {"present": True, "box": [100, 100, 400, 400], "confidence": "high"}
        views = [Image.new("RGB", (64, 64), (128, 128, 128)) for _ in range(2)]
        with _patch_llm(fake):
            res = llm_v2._gap_check({"model": "fake"}, p, views)
        self.assertIsNotNone(res)
        for a, b in zip(res["box"], [0.1, 0.1, 0.3, 0.3]):
            self.assertAlmostEqual(a, b)
        self.assertEqual(asked[0][1], 3)
        self.assertEqual(_kind(asked[0][0]), "gap")

    def test_gap_check_none_when_absent_or_low(self):
        tmp = tempfile.TemporaryDirectory(prefix="llmv2_gap2_")
        self.addCleanup(tmp.cleanup)
        p = _make_image(Path(tmp.name) / "t.png", seed=2, size=128)
        views = [Image.new("RGB", (64, 64), (128, 128, 128))]
        for ret in ({"present": False, "box": [100, 100, 400, 400]},
                    {"present": True, "box": None},
                    {"present": True, "box": [100, 100, 400, 400], "confidence": "low"}):
            with _patch_llm(lambda *a, _r=ret, **k: _r):
                self.assertIsNone(llm_v2._gap_check({"model": "fake"}, p, views))

    def test_gap_check_tolerates_list_response(self):
        tmp = tempfile.TemporaryDirectory(prefix="llmv2_gap3_")
        self.addCleanup(tmp.cleanup)
        p = _make_image(Path(tmp.name) / "t.png", seed=3, size=128)
        views = [Image.new("RGB", (64, 64), (128, 128, 128))]
        with _patch_llm(lambda *a, **k: [{"present": True, "box": [100, 100, 400, 400],
                                         "confidence": "high"}]):
            self.assertIsNotNone(llm_v2._gap_check({"model": "fake"}, p, views))
        with _patch_llm(lambda *a, **k: []):
            self.assertIsNone(llm_v2._gap_check({"model": "fake"}, p, views))


class TestDetectMeta(unittest.TestCase):
    def test_parse_meta_and_truncate(self):
        obj = {"objects": [{"box": [100, 100, 300, 300], "confidence": "high",
                            "meta": {"kind": "盒", "material": "x" * 60, "form": ""}}]}
        out = _parse_detections(obj, 1000, 1000)
        self.assertEqual(out[0]["meta"]["kind"], "盒")
        self.assertEqual(len(out[0]["meta"]["material"]), 40)
        self.assertNotIn("form", out[0]["meta"])

    def test_parse_missing_or_bad_meta(self):
        out = _parse_detections(
            {"objects": [{"box": [100, 100, 300, 300], "meta": "bad"}]}, 1000, 1000)
        self.assertEqual(out[0]["meta"], {})

    def test_tracklet_inherits_meta(self):
        dets = [{"box": list(BOX_A), "confidence": "high", "meta": {"kind": "盒"}}]
        tks = llm_v2.build_geometry_tracklets([dets, dets])
        self.assertEqual(tks[0]["members"][0]["meta"], {"kind": "盒"})
        self.assertEqual(tks[0]["members"][1]["meta"], {"kind": "盒"})

    def test_initial_meta_picks_largest_area(self):
        tr = {"members": [
            {"box": [0, 0, 0.1, 0.1], "meta": {"kind": "小"}},
            {"box": [0, 0, 0.5, 0.5], "meta": {"kind": "大"}},
            {"box": [0, 0, 0.9, 0.9], "meta": {}}]}
        self.assertEqual(llm_v2._track_initial_meta(tr), {"kind": "大"})
        self.assertEqual(llm_v2._track_initial_meta({"members": []}), {})

    def test_detect_prompt_includes_kinds_and_meta(self):
        p = llm_v2.build_detect_prompt(kinds=("盒", "其他"))
        self.assertIn("：", p)
        self.assertIn("盒", p)
        self.assertNotIn("、其他", p)  # 其他不进词表
        self.assertNotIn("其他", llm_v2.ONTOLOGY_KIND_PRESETS)
        self.assertIn("绝不能留空", p)
        self.assertIn("输出前逐项自检", llm_v2.DETECT_PROMPT)
        self.assertIn("输出前逐项自检", llm_v2.DETECT_MISS_PROMPT)
        self.assertNotIn('"kind":""', llm_v2.DETECT_PROMPT)
        self.assertNotIn('"kind":""', llm_v2.DETECT_MISS_PROMPT)
        self.assertIn("meta", llm_v2.DETECT_PROMPT)
        self.assertIn("meta", llm_v2.DETECT_MISS_PROMPT)

    def test_detect_prompt_filters_blurry_frames_and_objects(self):
        for p in (llm_v2.DETECT_PROMPT, llm_v2.DETECT_MISS_PROMPT):
            self.assertIn("清晰度门槛", p)
            self.assertIn("宁缺毋滥", p)
            self.assertIn("严重运动模糊", p)
            self.assertIn("失焦", p)
            self.assertIn("拖影", p)
        self.assertIn("直接输出 {\"objects\":[]}", llm_v2.DETECT_PROMPT)
        self.assertIn("列入 drop", llm_v2.DETECT_MISS_PROMPT)
        self.assertIn("输出空 objects", llm_v2.DETECT_PROMPT)


class TestDetectCrops(unittest.TestCase):
    def test_missing_source_skips_crop_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dets = [{"box": [0.1, 0.1, 0.25, 0.5]}]
            llm_v2._save_frame_crops(root / "missing.png", "missing.png", dets, root)
            self.assertNotIn("crop", dets[0])

    def test_redetected_box_uses_current_pixels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "frame.png"
            image = Image.new("RGB", (200, 100), "black")
            image.paste("white", (100, 0, 200, 100))
            image.save(path)
            first = [{"box": [0.1, 0.1, 0.25, 0.5]}]
            second = [{"box": [0.6, 0.1, 0.25, 0.5]}]
            llm_v2._save_frame_crops(path, path.name, first, root)
            llm_v2._save_frame_crops(path, path.name, second, root)
            with Image.open(root / second[0]["crop"]) as crop:
                self.assertEqual(crop.getpixel((10, 10)), (255, 255, 255))
            Image.new("RGB", (200, 100), "black").save(path)
            llm_v2._save_frame_crops(path, path.name, second, root)
            with Image.open(root / second[0]["crop"]) as crop:
                self.assertEqual(crop.getpixel((10, 10)), (0, 0, 0))

    def test_save_idempotent_and_member_inherits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img = root / "m001.png"
            Image.new("RGB", (400, 300), (200, 180, 160)).save(img)
            dets = [{"box": [0.1, 0.1, 0.3, 0.3], "confidence": "high"}]
            llm_v2._save_frame_crops(img, "m001.png", dets, root)
            cp = dets[0]["crop"]
            self.assertTrue(cp.startswith("crops/d_"))
            self.assertTrue((root / cp).exists())
            mtime = (root / cp).stat().st_mtime_ns
            llm_v2._save_frame_crops(img, "m001.png", dets, root)
            self.assertEqual((root / cp).stat().st_mtime_ns, mtime)
            tks = llm_v2.build_geometry_tracklets([dets])
            self.assertEqual(tks[0]["members"][0]["crop"], cp)

    def test_no_project_root_skips_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            img = Path(tmp) / "m001.png"
            Image.new("RGB", (400, 300), (200, 180, 160)).save(img)
            dets = [{"box": [0.1, 0.1, 0.3, 0.3], "confidence": "high"}]
            llm_v2._save_frame_crops(img, "m001.png", dets, None)
            self.assertIsNone(dets[0].get("crop"))


class TestDetectSelfCheck(unittest.TestCase):
    """补漏调用兼做语义自检：drop 编号的违规框（手/叠框/拆局部）必须被删除。"""

    def _frame(self, miss_ret):
        tmp = tempfile.TemporaryDirectory(prefix="llmv2_selfcheck_")
        self.addCleanup(tmp.cleanup)
        p = _make_image(Path(tmp.name) / "t.png", seed=5, size=256)

        def fake(cfg, prompt, images, timeout=120, temperature=None):
            k = _kind(prompt)
            if k == "detect":
                return {"objects": [
                    {"box": [100, 100, 300, 300], "confidence": "high",
                     "meta": {"kind": "手"}},
                    {"box": [500, 500, 700, 700], "confidence": "high",
                     "meta": {"kind": "盒"}}]}
            if k == "miss":
                return miss_ret
            raise AssertionError(k)

        return detect_mod._detect_frame({"model": "fake"}, p, None, fake)

    def test_miss_drop_removes_flagged_box(self):
        dets = self._frame({"objects": [], "drop": [1]})
        self.assertEqual(len(dets), 1)
        self.assertEqual(dets[0]["meta"]["kind"], "盒")

    def test_miss_drop_bad_indices_ignored_and_new_box_appended(self):
        dets = self._frame({"objects": [
            {"box": [700, 100, 900, 300], "confidence": "high",
             "meta": {"kind": "线缆"}}], "drop": [99, "x", 0]})
        self.assertEqual(len(dets), 3)
        self.assertEqual(dets[-1]["meta"]["kind"], "线缆")

    def test_miss_without_drop_keeps_all(self):
        dets = self._frame({"objects": []})
        self.assertEqual(len(dets), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
