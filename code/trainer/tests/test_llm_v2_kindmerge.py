# -*- coding: utf-8 -*-
r"""llm_v2 合并辅助测试：外观聚类、强重复合并、结果解析与轨迹命名提示词。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

_TRAINER = Path(__file__).resolve().parent.parent  # code/trainer
if str(_TRAINER) not in sys.path:
    sys.path.insert(0, str(_TRAINER))

from ltcore import llm_v2  # noqa: E402


class TestKindMergeHelpers(unittest.TestCase):
    def test_parse_repair_response_formats(self):
        from ltcore.llm_v2 import pipeline as pl
        self.assertEqual(pl._parse_repair_response({"kinds": ["包", "线缆"]}, 2),
                         {0: "包", 1: "线缆"})
        self.assertEqual(pl._parse_repair_response([{"index": 1, "kind": "包"}], 2),
                         {0: "包"})
        self.assertEqual(pl._parse_repair_response({"1": "包", "2": "线缆"}, 2),
                         {0: "包", 1: "线缆"})
        self.assertEqual(pl._parse_repair_response({"results": [{"kind": "支架"}]}, 1),
                         {0: "支架"})
        self.assertEqual(pl._parse_repair_response(None, 2), {})

    def test_image_clusters_separates_incompatible_shape(self):
        from ltcore.llm_v2 import kindmerge
        def h(seed):
            arr = np.zeros(256, dtype=bool)
            arr[seed:seed + 40] = True
            return arr
        base = {"confidence": "high", "sharp": 1.0, "meta": {
            "kind": "包", "material": "牛皮纸", "form": "长条圆柱状",
            "structure": "胶带封口", "function": "包裹保护"}}
        obs = [
            dict(base, id=1, frame="f0", box=[0, 0, .1, .4], hash=h(0)),
            dict(base, id=2, frame="f1", box=[0, 0, .1, .4], hash=h(5)),
            dict(base, id=3, frame="f0", box=[.5, 0, .3, .3], hash=h(100),
                 meta={"kind": "包", "material": "牛皮纸", "form": "扁平矩形",
                       "structure": "胶带封口", "function": "包裹保护"}),
        ]
        clusters = kindmerge._image_clusters(obs)
        self.assertEqual(sorted(len(c) for c in clusters), [1, 2])

    def test_strong_duplicate_merge_keeps_larger_target_when_second(self):
        from ltcore.llm_v2 import globalmerge as gm
        h = np.ones(256, dtype=bool)
        obs_by_id = {}
        for i in range(1, 7):
            obs_by_id[i] = {"id": i, "frame": f"f{i}", "box": [0.1, 0.1, .12, .3],
                            "confidence": "high", "sharp": 1.0, "hash": h,
                            "meta": {"kind": "片", "material": "铝合金",
                                     "form": "密集平行条纹板状", "function": "散热"}}
        small = {"name": "小类", "desc": "", "meta": {"kind": "片", "material": "铝合金",
                                                      "form": "密集平行条纹板状"}, "aliases": [],
                 "members": [1, 2], "cand_members": [[1, 2]], "fallback": False}
        large = {"name": "散热鳍片铝板", "desc": "", "meta": {"kind": "片", "material": "铝合金",
                                                             "form": "密集平行条纹板状"}, "aliases": [],
                 "members": [3, 4, 5, 6], "cand_members": [[3, 4, 5, 6]], "fallback": False}
        out = gm._merge_strong_duplicate_entries([small, large], obs_by_id)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["name"], "散热鳍片铝板")
        self.assertEqual(sorted(out[0]["members"]), [1, 2, 3, 4, 5, 6])

    def test_parse_kind_classes_and_track_prompt(self):
        from ltcore.llm_v2 import kindmerge
        classes = kindmerge.parse_kind_classes(
            {"classes": [{"name": "长条纸包", "desc": "x", "groups": [1, "2", 9],
                          "meta": {"kind": "包", "material": "牛皮纸"}, "aliases": ["纸包"]}]},
            2)
        self.assertEqual(len(classes), 1)
        self.assertEqual(classes[0]["groups"], [1, 2])
        self.assertEqual(classes[0]["aliases"], ["纸包"])
        self.assertEqual(classes[0]["meta"]["material"], "牛皮纸")
        self.assertEqual(kindmerge.parse_kind_classes(None, 2), [])
        p = llm_v2.build_track_name_prompt(3, "该轨迹共 8 框、出现于 8 帧；初判品类：包",
                                           kinds=("包",))
        self.assertIn("同一物理实例", p)
        self.assertIn("3 张裁剪图", p)
        self.assertIn("包", p)
        p2 = llm_v2.build_track_name_prompt(2, "该轨迹共 2 框",
                                            existing_names=["长条纸包"], auto_add=False)
        self.assertIn("只允许使用以下已有类别", p2)
        self.assertIn("name 留空", p2)

    def test_generic_name_and_essence_conflict(self):
        issues = llm_v2.validate_ontology(
            ["包装"], {}, {"包装": {"kind": "包", "material": "牛皮纸"}}, kinds=["包"])
        self.assertTrue(any("过于宽泛" in i for x in issues for i in x["issues"]))
        from ltcore.llm_v2 import globalmerge as gm
        self.assertTrue(gm._class_essence_conflict([
            {"name": "长条纸包", "meta": {"form": "长条圆柱状"}},
            {"name": "扁平纸包", "meta": {"form": "扁平矩形"}},
        ], {}))
        self.assertTrue(gm._class_essence_conflict([
            {"name": "单根线缆", "meta": {"form": "细长线", "structure": "单根"}},
            {"name": "多股线缆束", "meta": {"form": "线束", "structure": "多股缠绕成束"}},
        ], {}))
        self.assertFalse(gm._class_essence_conflict([
            {"name": "长条纸包", "meta": {"form": "长条圆柱状"}},
            {"name": "长圆纸包", "meta": {"form": "长条状"}},
        ], {}))
        self.assertTrue(gm._class_essence_conflict([
            {"name": "长条纸包", "box": [0, 0, .1, .4], "meta": {"form": "纸包"}},
            {"name": "扁平纸包", "box": [0, 0, .25, .5], "meta": {"form": "纸包"}},
        ], {}))
        # 同属性同图片，但框长宽比差异明显（细长 vs 中等）也必须分簇
        from ltcore.llm_v2 import kindmerge
        h = np.ones(256, dtype=bool)
        base = {"confidence": "high", "sharp": 1.0, "hash": h, "meta": {
            "kind": "包", "material": "牛皮纸", "form": "长方形包裹",
            "structure": "胶带封口", "function": "包装保护"}}
        obs = [dict(base, id=1, frame="f0", box=[0, 0, .08, .4]),
               dict(base, id=2, frame="f1", box=[0, 0, .25, .5])]
        self.assertEqual(len(kindmerge._image_clusters(obs)), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
