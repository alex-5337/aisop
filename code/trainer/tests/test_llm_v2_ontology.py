# -*- coding: utf-8 -*-
r"""llm_v2 品类本体测试：kind 归一化、层级构建、新品类提议、本体校验与提示词接线。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

_TRAINER = Path(__file__).resolve().parent.parent  # code/trainer
if str(_TRAINER) not in sys.path:
    sys.path.insert(0, str(_TRAINER))

from ltcore import llm_v2  # noqa: E402


class TestNormalizeKind(unittest.TestCase):
    def test_exact_preset_kept(self):
        self.assertEqual(llm_v2.normalize_kind("泡沫", "任意"), "泡沫")

    def test_name_suffix_beats_raw_substring(self):
        self.assertEqual(llm_v2.normalize_kind("日用品", "白色泡沫衬垫"), "衬垫")

    def test_compound_raw_falls_to_substring(self):
        self.assertEqual(llm_v2.normalize_kind("五金配件/家具组件", "塑料家具连接件"), "配件")

    def test_missing_or_invalid_raw_returns_empty(self):
        self.assertEqual(llm_v2.normalize_kind("", "纸箱"), "")
        self.assertEqual(llm_v2.normalize_kind("其他", "白色泡沫衬垫"), "")
        self.assertEqual(llm_v2.normalize_kind("未知", "纸箱"), "")
        self.assertEqual(llm_v2.normalize_kind("包装辅材", "纸箱"), "")  # 空泛兜底词无效

    def test_synonym_maps_to_preset(self):
        self.assertEqual(llm_v2.normalize_kind("零部件", "白色塑料铰链"), "合页")

    def test_unmatched_returns_empty_not_other(self):
        self.assertEqual(llm_v2.normalize_kind("日用品", "塑料伞架"), "")

    def test_custom_vocab_exact_and_suffix(self):
        kinds = ("伞架", "容器")
        self.assertEqual(llm_v2.normalize_kind("伞架", "任意", kinds), "伞架")
        self.assertEqual(llm_v2.normalize_kind("日用品", "塑料伞架", kinds), "伞架")
        # 预设词始终可用，且不产生「其他」
        self.assertEqual(llm_v2.normalize_kind("泡沫", "白色泡沫", kinds), "泡沫")

    def test_new_kind_validation(self):
        self.assertTrue(llm_v2.is_valid_new_kind("遥控器"))
        self.assertFalse(llm_v2.is_valid_new_kind("其他"))
        self.assertFalse(llm_v2.is_valid_new_kind("物料"))
        self.assertFalse(llm_v2.is_valid_new_kind("黑色物品"))
        self.assertFalse(llm_v2.is_valid_new_kind("非常非常长的新品类词名称"))
        # 通用行业词：狗品种等 2~8 字词可直接作为品类段
        self.assertTrue(llm_v2.is_valid_new_kind("边境牧羊犬"))
        self.assertTrue(llm_v2.is_valid_new_kind("动物-犬类-边境牧羊犬"))

    def test_four_level_kind_path_validation(self):
        from ltcore.config import split_kind_path
        self.assertTrue(llm_v2.is_valid_new_kind("机械件-紧固件-螺钉"))
        self.assertEqual(split_kind_path("机械件-紧固件-螺钉"), ["机械件", "紧固件", "螺钉"])
        self.assertEqual(split_kind_path("螺钉"), ["螺钉"])
        self.assertFalse(llm_v2.is_valid_new_kind("机械件-紧固件"))
        self.assertFalse(llm_v2.is_valid_new_kind("机械件-其他-螺钉"))
        self.assertFalse(llm_v2.is_valid_new_kind("黑色件-紧固件-螺钉"))


class TestBuildHierarchy(unittest.TestCase):
    def test_groups_by_normalized_preset(self):
        h = llm_v2.build_hierarchy(
            ["牛皮纸包装包裹", "纸包包裹", "白色泡沫", "纸箱", "标签"],
            {"牛皮纸包装包裹": {"kind": "包"}, "纸包包裹": {"kind": "包"},
             "白色泡沫": {"kind": "泡沫"}, "纸箱": {"kind": "箱"},
             "标签": {"kind": "标签"}})
        self.assertEqual(h["groups"], {"包": ["牛皮纸包装包裹", "纸包包裹"],
                                       "泡沫": ["白色泡沫"], "箱": ["纸箱"],
                                       "标签": ["标签"]})
        self.assertEqual(h["ungrouped"], [])
        self.assertEqual(h["parent"]["纸箱"], "箱")

    def test_unmatched_or_invalid_goes_ungrouped(self):
        h = llm_v2.build_hierarchy(
            ["塑料伞架", "旧物料"],
            {"塑料伞架": {"kind": "日用品"}, "旧物料": {"kind": "其他"}})
        self.assertEqual(h["ungrouped"], ["塑料伞架", "旧物料"])
        self.assertEqual(h["groups"], {})
        self.assertEqual(h["parent"]["旧物料"], "")

    def test_empty_names_gives_empty_tree(self):
        h = llm_v2.build_hierarchy([], {})
        self.assertEqual(h, {"parent": {}, "groups": {}, "ungrouped": []})

    def test_custom_vocab_groups_new_kind(self):
        h = llm_v2.build_hierarchy(["塑料伞架"], {"塑料伞架": {"kind": "日用品"}},
                                   kinds=("伞架",))
        self.assertEqual(h["groups"], {"伞架": ["塑料伞架"]})
        self.assertEqual(h["ungrouped"], [])


class TestProposeNewKinds(unittest.TestCase):
    def test_raw_kind_proposed_when_valid(self):
        self.assertEqual(
            llm_v2.propose_new_kinds(["塑料伞架"], {"塑料伞架": {"kind": "日用品"}}),
            ["日用品"])

    def test_name_suffix_fallback(self):
        self.assertEqual(
            llm_v2.propose_new_kinds(["塑料伞架"], {"塑料伞架": {"kind": "物料"}}),
            ["伞架"])
        self.assertEqual(llm_v2.propose_new_kinds(["塑料伞架"], {}), ["伞架"])

    def test_covered_classes_not_proposed(self):
        self.assertEqual(
            llm_v2.propose_new_kinds(["纸箱", "白色泡沫"],
                                     {"纸箱": {"kind": "箱"}, "白色泡沫": {"kind": "泡沫"}}),
            [])

    def test_dedupe_and_exclude_other_and_classname(self):
        meta = {"甲伞架": {"kind": "日用品"}, "乙伞架": {"kind": "日用品"},
                "丙": {"kind": "丙"}}
        self.assertEqual(llm_v2.propose_new_kinds(["甲伞架", "乙伞架", "丙"], meta),
                         ["日用品"])

    def test_compound_raw_falls_to_name_suffix(self):
        self.assertEqual(
            llm_v2.propose_new_kinds(["塑料伞架"], {"塑料伞架": {"kind": "日用/杂货"}}),
            ["伞架"])


class TestValidateOntology(unittest.TestCase):
    def test_flags_accidental_color_length_and_empty_meta(self):
        issues = llm_v2.validate_ontology(
            ["白色泡沫衬垫", "盒", "正常纸箱"],
            {"正常纸箱": "瓦楞纸箱"},
            {"正常纸箱": {"kind": "箱"}},
            baseline=[])
        by = {d["name"]: d["issues"] for d in issues}
        self.assertIn("白色泡沫衬垫", by)
        self.assertTrue(any("偶然属性词" in i for i in by["白色泡沫衬垫"]))
        self.assertIn("盒", by)
        self.assertTrue(any("长度" in i for i in by["盒"]))
        self.assertTrue(any("全空" in i for i in by["盒"]))
        self.assertNotIn("正常纸箱", by)

    def test_baseline_classes_skipped(self):
        self.assertEqual(llm_v2.validate_ontology(["白色泡沫衬垫"], {}, {},
                                                  baseline=["白色泡沫衬垫"]), [])

    def test_kind_missing_or_not_abstract_flagged(self):
        issues = llm_v2.validate_ontology(
            ["新类甲", "新类乙", "新类丙"], {},
            {"新类乙": {"kind": "新类乙"}, "新类丙": {"kind": "包装辅材/建材"}},
            baseline=[])
        by = {d["name"]: d["issues"] for d in issues}
        self.assertTrue(any("上位品类词" in i for i in by["新类甲"]))
        self.assertTrue(any("上位抽象" in i for i in by["新类乙"]))
        self.assertTrue(any("品类词表" in i for i in by["新类丙"]))

    def test_custom_vocab_accepts_new_kind(self):
        issues = llm_v2.validate_ontology(
            ["塑料伞架"], {}, {"塑料伞架": {"kind": "伞架"}},
            baseline=[], kinds=("伞架",))
        self.assertEqual(issues, [])

    def test_other_kind_is_flagged(self):
        issues = llm_v2.validate_ontology(
            ["新物料"], {}, {"新物料": {"kind": "其他"}}, baseline=[])
        self.assertTrue(any("上位品类词" in i for i in issues[0]["issues"]))

    def test_label_carrier_must_name_by_content(self):
        issues = llm_v2.validate_ontology(
            ["圆形标签", "叉号标签"], {},
            {"叉号标签": {"kind": "标签"}}, baseline=[])
        by = {d["name"]: d["issues"] for d in issues}
        self.assertIn("圆形标签", by)
        self.assertTrue(any("承载内容" in i for i in by["圆形标签"]))
        self.assertNotIn("叉号标签", by)


class TestOntologyWiring(unittest.TestCase):
    def test_guide_wired_into_describe_and_lexicon(self):
        for p in (llm_v2.DESCRIBE_PROMPT, llm_v2.LEXICON_PROMPT):
            self.assertIn("本体论规范", p)
            self.assertIn("叉号标签", p)  # 标签按内容命名的硬关系
            self.assertIn("偶然属性", p)

    def test_detect_liner_scope_separates_integral_dividers(self):
        self.assertIn("可独立取出", llm_v2.DETECT_PROMPT)
        self.assertIn("一体成型", llm_v2.DETECT_PROMPT)
        self.assertIn("一体成型", llm_v2.DESCRIBE_PROMPT)
        self.assertIn("一体成型", llm_v2.DETECT_MISS_PROMPT)


if __name__ == "__main__":
    unittest.main(verbosity=2)
