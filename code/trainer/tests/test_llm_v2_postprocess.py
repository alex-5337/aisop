# -*- coding: utf-8 -*-
r"""llm_v2 后处理与归档测试：结果后处理、类名规范化与手动切图归档。"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_TRAINER = Path(__file__).resolve().parent.parent  # code/trainer
if str(_TRAINER) not in sys.path:
    sys.path.insert(0, str(_TRAINER))

from ltcore import llm_v2  # noqa: E402
from v2_fixtures import BOX_A, BOX_B, _make_image  # noqa: E402


class TestPostprocessV2(unittest.TestCase):
    def test_filter_scene_boxes_drops_giant_scene_box(self):
        dets = [{"box": [0.0, 0.0, 0.9, 0.8], "confidence": "high"},
                {"box": [0.1, 0.1, 0.2, 0.2], "confidence": "high"}]
        kept = llm_v2.filter_scene_boxes(dets)
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]["box"], [0.1, 0.1, 0.2, 0.2])

    def test_canonical_class_name_and_compound(self):
        # 标识/标签承载内容是本质区分特征，保留；颜色/缠绕修饰仍剥离
        self.assertEqual(llm_v2.canonical_class_name("带U标识弧形支架"), "带U标识弧形支架")
        self.assertEqual(llm_v2.canonical_class_name("带T标识弧形支架"), "带T标识弧形支架")
        self.assertEqual(llm_v2.canonical_class_name("黑色塑料支架"), "塑料支架")
        self.assertEqual(llm_v2.canonical_class_name("带R标塑料支架"), "带R标塑料支架")
        self.assertEqual(llm_v2.canonical_class_name("黑色带U标识弧形支架"), "带U标识弧形支架")
        self.assertEqual(llm_v2.canonical_class_name("带二维码标签线缆"), "带二维码标签线缆")
        self.assertEqual(llm_v2.canonical_class_name("U字母标签"), "U字母标签")
        self.assertEqual(llm_v2.canonical_class_name("胶带捆扎长条纸包"), "长条纸包")
        self.assertEqual(llm_v2.canonical_class_name("牛皮纸胶带封口包装"), "牛皮纸包装")
        self.assertTrue(llm_v2.is_compound_class_name("胶带封装箱内物品"))
        self.assertFalse(llm_v2.is_compound_class_name("长条纸包"))

    def test_split_tracks_on_jumps_splits_cross_object_track(self):
        tr = {"uid": 0, "start": 0, "end": 1, "last_t": 1,
              "last_box": [0.436, 0.194, 0.046, 0.294],
              "members": [
                  {"fi": 0, "box": [0.323, 0.244, 0.105, 0.264], "confidence": "high"},
                  {"fi": 1, "box": [0.436, 0.194, 0.046, 0.294], "confidence": "high"}],
              "review": [], "links": []}
        tks = llm_v2.split_tracks_on_jumps([tr])
        self.assertEqual(len(tks), 2)
        self.assertEqual([len(t["members"]) for t in tks], [1, 1])

    def test_postprocess_merges_duplicate_tracks_and_dedupes_frames(self):
        res = {
            "names": ["显示器"], "desc": {"显示器": "屏幕"}, "meta": {}, "aliases": {},
            "dictionary": [], "refs": {},
            "frames": {"f0.jpg": [["显示器", .1, .1, .6, .6]], "f1.jpg": [["显示器", .1, .1, .6, .6]]},
            "tracks": [
                {"track_id": 1, "class": "显示器", "views": [], "review": [],
                 "members": [{"frame": "f0.jpg", "box": [.1, .1, .6, .6], "confidence": "high"},
                             {"frame": "f1.jpg", "box": [.1, .1, .6, .6], "confidence": "high"}]},
                {"track_id": 2, "class": "显示器", "views": [], "review": [],
                 "members": [{"frame": "f0.jpg", "box": [.12, .11, .6, .6], "confidence": "high"},
                             {"frame": "f1.jpg", "box": [.12, .11, .6, .6], "confidence": "high"}]}],
            "review": [], "stats": {}}
        out = llm_v2.postprocess_v2_result(res)
        self.assertEqual(len(out["tracks"]), 1)
        self.assertEqual(len(out["tracks"][0]["members"]), 2)
        self.assertEqual(sum(len(v) for v in out["frames"].values()), 2)
        self.assertEqual(out["stats"]["merged_tracks"], 1)
        self.assertEqual(out["stats"]["dropped_duplicate_boxes"], 2)

    def test_postprocess_merges_adjacent_same_class_fragments(self):
        res = {
            "names": ["线缆"], "desc": {}, "meta": {}, "aliases": {}, "dictionary": [], "refs": {},
            "frames": {"f0.jpg": [], "f1.jpg": []},
            "tracks": [
                {"track_id": 1, "class": "线缆", "views": [], "review": [],
                 "members": [{"frame": "f0.jpg", "box": [.1, .1, .2, .2], "confidence": "high"}]},
                {"track_id": 2, "class": "线缆", "views": [], "review": [],
                 "members": [{"frame": "f1.jpg", "box": [.12, .12, .2, .2], "confidence": "high"}]}],
            "review": [], "stats": {}}
        out = llm_v2.postprocess_v2_result(res)
        self.assertEqual(len(out["tracks"]), 1)
        self.assertEqual([m["frame"] for m in out["tracks"][0]["members"]], ["f0.jpg", "f1.jpg"])

    def test_postprocess_canonicalizes_classes_drops_compound_and_prunes(self):
        res = {
            "names": ["带U标识弧形支架", "带T标识弧形支架", "黑色塑料支架", "带R标塑料支架",
                      "胶带封装箱内物品", "零框杂物"],
            "desc": {"带U标识弧形支架": "", "带T标识弧形支架": "",
                     "黑色塑料支架": "深色塑料支架", "带R标塑料支架": "",
                     "胶带封装箱内物品": "箱内包含两种物品", "零框杂物": "无"},
            "meta": {"黑色塑料支架": {"kind": "支架"}, "带U标识弧形支架": {"kind": "支架"},
                     "带T标识弧形支架": {"kind": "支架"}},
            "aliases": {}, "dictionary": [], "refs": {},
            "frames": {"f0.jpg": []},
            "tracks": [
                {"track_id": 1, "class": "带U标识弧形支架", "views": [], "review": [],
                 "members": [{"frame": "f0.jpg", "box": [.1, .1, .2, .2], "confidence": "high"}]},
                {"track_id": 2, "class": "带T标识弧形支架", "views": [], "review": [],
                 "members": [{"frame": "f0.jpg", "box": [.5, .5, .2, .2], "confidence": "high"}]},
                {"track_id": 3, "class": "黑色塑料支架", "views": [], "review": [],
                 "members": [{"frame": "f0.jpg", "box": [.3, .1, .2, .2], "confidence": "high"}]},
                {"track_id": 4, "class": "胶带封装箱内物品", "views": [], "review": [],
                 "members": [{"frame": "f0.jpg", "box": [.7, .1, .2, .2], "confidence": "high"}]},
                {"track_id": 5, "class": "带R标塑料支架", "views": [], "review": [],
                 "members": [{"frame": "f0.jpg", "box": [.7, .5, .2, .2], "confidence": "high"}]}],
            "review": [], "stats": {}}
        out = llm_v2.postprocess_v2_result(res)
        # 不同标识内容（U/T/R）是本质区分特征，不再并入无标识同名类
        self.assertEqual(out["names"], ["带U标识弧形支架", "带T标识弧形支架",
                                        "塑料支架", "带R标塑料支架"])
        self.assertNotIn("零框杂物", out["names"])
        self.assertNotIn("胶带封装箱内物品", out["names"])
        self.assertEqual(len(out["frames"]["f0.jpg"]), 4)
        self.assertEqual(out["stats"]["unresolved"], 1)
        self.assertIn("深色塑料支架", out["desc"]["塑料支架"])
        self.assertTrue(out["desc"]["带U标识弧形支架"])
        self.assertEqual(out["stats"]["dropped_compound_tracks"], 1)

    def test_lexicon_can_merge_existing_class_by_alias(self):
        cands = [{"name": "黑色线缆", "desc": "", "meta": {}, "distinguish": ""}]
        with mock.patch.object(llm_v2, "_ask_json", return_value={"classes": [
                {"name": "线缆", "definition": "线缆", "aliases": ["黑色线缆"], "confusing": ""}]}):
            names, desc, meta, aliases, defs = llm_v2.build_dictionary(
                {"model": "fake"}, candidates=cands, existing_names=["黑色线缆"],
                existing_desc={"黑色线缆": "黑色线缆描述"}, auto_add=True)
        self.assertEqual(names, ["线缆"])
        self.assertEqual(aliases["黑色线缆"], "线缆")
        self.assertEqual(desc["线缆"], "黑色线缆描述")


class TestArchiveManualCrops(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="manual_crops_", ignore_cleanup_errors=True)
        self.root = Path(self._tmp.name)
        self.img = _make_image(self.root / "images" / "video" / "v1" / "m001.png", seed=3)

    def tearDown(self):
        self._tmp.cleanup()

    def test_crops_and_missing_refs_filled_without_overwrite(self):
        entries = [("白色泡沫衬垫", BOX_A), ("牛皮纸包装包裹", BOX_B), ("", BOX_A)]
        nc, nr = llm_v2.archive_manual_crops(self.root, self.img, entries)
        self.assertEqual((nc, nr), (2, 2))
        self.assertTrue((self.root / "crops" / "manual_m001_0.jpg").exists())
        self.assertTrue((self.root / "material_refs" / "白色泡沫衬垫.jpg").exists())
        # 再次保存：切图照存，已有参考图不覆盖
        before = (self.root / "material_refs" / "白色泡沫衬垫.jpg").read_bytes()
        nc2, nr2 = llm_v2.archive_manual_crops(self.root, self.img, entries[:1])
        self.assertEqual((nc2, nr2), (1, 0))
        self.assertEqual((self.root / "material_refs" / "白色泡沫衬垫.jpg").read_bytes(), before)

    def test_no_project_root_is_noop(self):
        self.assertEqual(llm_v2.archive_manual_crops(None, self.img, [("甲", BOX_A)]), (0, 0))


if __name__ == "__main__":
    unittest.main(verbosity=2)
