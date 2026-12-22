# -*- coding: utf-8 -*-
r"""llm_v2 品类内合并辅助测试：候选构建/缩减、混合组拆分、强重复合并与结果解析。"""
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

    def test_build_candidates_separates_shape_and_clusters_by_image(self):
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
        cands = kindmerge.build_candidates(obs)
        self.assertEqual(len(cands), 2)
        sizes = sorted(c["count"] for c in cands)
        self.assertEqual(sizes, [1, 2])
        # 超过上限时只并入兼容候选；形态/长宽比不兼容的候选宁可剔除，绝不能硬塞进大类
        small = list(cands)
        merged = kindmerge.reduce_candidates(small, {o["id"]: o for o in obs}, max_n=1)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["count"], 2)
        self.assertEqual(merged[0]["sig"][1], "strip")

    def test_reduce_candidates_respects_luma_and_aspect(self):
        from ltcore.llm_v2 import kindmerge
        h = np.ones(256, dtype=bool)
        base = {"confidence": "high", "sharp": 1.0, "hash": h, "meta": {
            "kind": "配件", "material": "塑料", "form": "长条状",
            "structure": "", "function": "支撑"}}
        def o(i, frame, w, cluma):
            return dict(base, id=i, frame=frame, box=[0, 0, w, 0.3], cluma=cluma)
        objs = [o(1, "f1", .08, 185), o(2, "f2", .085, 180),
                o(3, "f3", .08, 25), o(4, "f4", .08, 30), o(5, "f5", .08, 180)]
        obs_by_id = {x["id"]: x for x in objs}
        sig = ("塑料", "strip", "any")
        white_big = kindmerge._make_candidate([objs[0], objs[1]], sig)
        dark_big = kindmerge._make_candidate([objs[2], objs[3]], sig)
        white_small = kindmerge._make_candidate([objs[4]], sig)
        kept = kindmerge.reduce_candidates([white_big, dark_big, white_small], obs_by_id, max_n=2)
        self.assertEqual(len(kept), 2)
        by_luma = {round(c["cluma"]): c for c in kept}
        self.assertEqual(by_luma[30]["members"], [3, 4])   # 深色件不会并入白色候选
        self.assertEqual(sorted(by_luma[180]["members"]), [1, 2, 5])  # 同色同形态可安全合并

    def test_strong_duplicate_merge_keeps_larger_target_when_second(self):
        from ltcore.llm_v2 import pipeline as pl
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
        out = pl._merge_strong_duplicate_entries([small, large], obs_by_id)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["name"], "散热鳍片铝板")
        self.assertEqual(sorted(out[0]["members"]), [1, 2, 3, 4, 5, 6])

    def test_parse_kind_classes_and_prompt(self):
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
        p = llm_v2.build_kind_merge_prompt("包", ["- 组1：样本 2 个；kind=包"])
        self.assertIn("「包」", p)
        self.assertIn("组1", p)
        p2 = llm_v2.build_kind_merge_prompt("包", ["- 组1：样本 2 个"],
                                            existing_names=["长条纸包"], auto_add=False)
        self.assertIn("只允许使用以下已有类别", p2)

    def test_generic_name_and_essence_conflict(self):
        issues = llm_v2.validate_ontology(
            ["包装"], {}, {"包装": {"kind": "包", "material": "牛皮纸"}}, kinds=["包"])
        self.assertTrue(any("过于宽泛" in i for x in issues for i in x["issues"]))
        from ltcore.llm_v2 import pipeline as pl
        self.assertTrue(pl._class_essence_conflict([
            {"name": "长条纸包", "meta": {"form": "长条圆柱状"}},
            {"name": "扁平纸包", "meta": {"form": "扁平矩形"}},
        ], {}))
        self.assertTrue(pl._class_essence_conflict([
            {"name": "单根线缆", "meta": {"form": "细长线", "structure": "单根"}},
            {"name": "多股线缆束", "meta": {"form": "线束", "structure": "多股缠绕成束"}},
        ], {}))
        self.assertFalse(pl._class_essence_conflict([
            {"name": "长条纸包", "meta": {"form": "长条圆柱状"}},
            {"name": "长圆纸包", "meta": {"form": "长条状"}},
        ], {}))
        self.assertTrue(pl._class_essence_conflict([
            {"name": "长条纸包", "box": [0, 0, .1, .4], "meta": {"form": "纸包"}},
            {"name": "扁平纸包", "box": [0, 0, .25, .5], "meta": {"form": "纸包"}},
        ], {}))
        # 同属性同图片，但框长宽比差异明显（细长 vs 中等）也必须分候选
        from ltcore.llm_v2 import kindmerge
        h = np.ones(256, dtype=bool)
        base = {"confidence": "high", "sharp": 1.0, "hash": h, "meta": {
            "kind": "包", "material": "牛皮纸", "form": "长方形包裹",
            "structure": "胶带封口", "function": "包装保护"}}
        obs = [dict(base, id=1, frame="f0", box=[0, 0, .08, .4]),
               dict(base, id=2, frame="f1", box=[0, 0, .25, .5])]
        self.assertEqual(len(kindmerge.build_candidates(obs)), 2)

    def test_parse_mixed_groups_and_split(self):
        from ltcore.llm_v2 import kindmerge, pipeline as pl
        mixed = kindmerge.parse_mixed_groups(
            {"mixed_groups": [{"group": 1, "outliers": [2], "reason": "x"}],
             "classes": []}, 2, [3, 3])
        self.assertEqual(mixed, {0: [1]})
        self.assertEqual(kindmerge.parse_mixed_groups({"mixed_groups": {"2": [1, 5]}},
                                                      2, [3, 3]), {1: [0]})
        def h(seed):
            arr = np.zeros(256, dtype=bool)
            arr[seed:seed + 40] = True
            return arr
        obs_by_id = {
            1: {"id": 1, "frame": "f0", "box": [0, 0, .1, .1], "hash": h(0)},
            2: {"id": 2, "frame": "f1", "box": [0, 0, .1, .1], "hash": h(5)},
            3: {"id": 3, "frame": "f2", "box": [0, 0, .1, .1], "hash": h(150)},
        }
        keep, out = pl._split_mixed_candidate(
            {"members": [1, 2, 3], "rep": obs_by_id[1]},
            {"outlier_ids": [3], "keep_ids": [1, 2]}, obs_by_id)
        self.assertEqual(keep, [1, 2])
        self.assertEqual(out, [3])


if __name__ == "__main__":
    unittest.main(verbosity=2)
