# -*- coding: utf-8 -*-
r"""类别命名归一与闭集证据校验测试：既有规范名复用、本质冲突、最相近类建议（不联网）。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

_TRAINER = Path(__file__).resolve().parent.parent  # code/trainer
if str(_TRAINER) not in sys.path:
    sys.path.insert(0, str(_TRAINER))

from ltcore.llm_v2 import classnorm  # noqa: E402

EX_META = {"长条纸包": {"kind": "包", "material": "牛皮纸", "form": "细长圆柱状",
                    "structure": "胶带缠绕", "function": "包装保护"},
           "块状连接配件": {"kind": "配件", "material": "塑料", "form": "块状",
                       "structure": "带孔洞", "function": "连接固定"}}
EX_DESC = {"长条纸包": "用牛皮纸和胶带包裹的细长圆柱状包装物",
           "块状连接配件": "黑色塑料块状配件，带孔洞用于连接固定"}


class TestReuseExistingName(unittest.TestCase):
    def test_similar_parts_keep_distinct_marks_and_handedness(self):
        meta = EX_META["块状连接配件"]
        for name, existing in [("带R标识塑料件", "带S标识塑料件"),
                               ("左向安装卡扣", "右向安装卡扣"),
                               ("带T标识支架", "塑料支架")]:
            with self.subTest(name=name):
                self.assertEqual(classnorm.match_existing_name(
                    name, meta, "", [existing], {existing: meta}, {}), "")

    def test_same_essence_reuses_canonical_name(self):
        got = classnorm.match_existing_name(
            "长条包",
            {"kind": "包", "material": "牛皮纸", "form": "细长条状",
             "structure": "胶带缠绕", "function": "包装保护"},
            "用牛皮纸包裹的长条包装",
            list(EX_META), EX_META, EX_DESC)
        self.assertEqual(got, "长条纸包")

    def test_strong_essence_reuses_even_when_name_differs(self):
        # 名称字面完全不同但本质属性高度一致（材质/形态/结构/用途）→ 复用既有规范名
        got = classnorm.match_existing_name(
            "细长包装卷",
            {"kind": "包", "material": "牛皮纸", "form": "细长圆柱状",
             "structure": "胶带缠绕", "function": "包装保护"},
            "", list(EX_META), EX_META, EX_DESC)
        self.assertEqual(got, "长条纸包")

    def test_material_conflict_never_reuses(self):
        got = classnorm.match_existing_name(
            "长条包",
            {"kind": "包", "material": "金属", "form": "细长条状"},
            "", list(EX_META), EX_META, EX_DESC)
        self.assertEqual(got, "")

    def test_name_only_overlap_with_wrong_shape_not_reused(self):
        # 名称有“纸包”二字重叠但形态描述不同、名称二元组重合不足，不得误复用
        got = classnorm.match_existing_name(
            "异形纸包",
            {"kind": "包", "material": "牛皮纸", "form": "不规则块状或弯曲长条状",
             "structure": "折叠包裹与胶带封口", "function": "包装保护"},
            "", list(EX_META), EX_META, EX_DESC)
        self.assertEqual(got, "")

    def test_exact_existing_name_is_not_rematched(self):
        got = classnorm.match_existing_name(
            "长条纸包",
            {"kind": "包", "material": "牛皮纸", "form": "细长圆柱状"},
            "", list(EX_META), EX_META, EX_DESC)
        self.assertEqual(got, "")


class TestClosedSetEvidence(unittest.TestCase):
    def test_essence_conflict_only_on_material(self):
        self.assertTrue(classnorm.essence_conflict(
            ("金属制品", "flat", "any"), {"material": "塑料", "form": "块状"}))
        self.assertFalse(classnorm.essence_conflict(
            ("橡胶和塑料制品", "crumple", "any"), {"material": "塑料", "form": "长条圆柱状"}))
        self.assertFalse(classnorm.essence_conflict(
            ("橡胶和塑料制品", "block", "any"), {"material": "塑料", "form": "块状"}))
        self.assertFalse(classnorm.essence_conflict(
            ("unknown", "block", "any"), {"material": "塑料", "form": "块状"}))

    def test_suggestions_pick_closest_class(self):
        cand = {"sig": ("金属", "flat", "any"),
                "meta_summary": {"kind": ["配件"], "material": ["金属"], "form": ["扁平板状"]}}
        sugs = classnorm.suggest_existing_names(cand, list(EX_META), EX_META, EX_DESC)
        self.assertEqual(sugs[0], "块状连接配件")


if __name__ == "__main__":
    unittest.main(verbosity=2)
