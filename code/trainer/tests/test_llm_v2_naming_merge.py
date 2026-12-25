# -*- coding: utf-8 -*-
r"""llm_v2 类名收敛回归：密封/材质等附属差异归并、标签写法归一。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

_TRAINER = Path(__file__).resolve().parent.parent  # code/trainer
if str(_TRAINER) not in sys.path:
    sys.path.insert(0, str(_TRAINER))

from ltcore import llm_v2  # noqa: E402
from ltcore.llm_v2 import globalmerge  # noqa: E402
from ltcore.llm_v2._shared import _class_name_key  # noqa: E402


class TestCoarseNamingConsistency(unittest.TestCase):
    def test_canonical_merges_seal_and_paper_variants(self):
        self.assertEqual(llm_v2.canonical_class_name("密封纸包"), "纸包")
        self.assertEqual(llm_v2.canonical_class_name("牛皮纸包"), "纸包")
        self.assertEqual(llm_v2.canonical_class_name("揉皱纸包"), "纸包")
        self.assertEqual(llm_v2.canonical_class_name("长条纸包"), "长条纸包")

    def test_class_name_key_normalizes_label_spelling(self):
        self.assertEqual(_class_name_key("V标纸包"), _class_name_key("V标签纸包"))
        self.assertEqual(_class_name_key("带T标识弧形支架"), _class_name_key("T标识弧形支架"))
        self.assertEqual(_class_name_key("带U标识弧形支架"), _class_name_key("U标签弧形支架"))
        self.assertNotEqual(_class_name_key("带U标识弧形支架"), _class_name_key("带Y标识弧形支架"))

    def test_package_labels_canonicalize_to_single_parcel_name(self):
        for raw in ("77标签包裹", "带77标识包", "X标签包裹", "叉号标签包裹",
                    "箭头标签包裹", "V标纸包", "7标签包裹", "Y标签包裹"):
            self.assertEqual(llm_v2.canonical_class_name(raw), "包裹")
        # 软包装物不再按标识拆关键词：不同标识同一包裹
        self.assertEqual(_class_name_key("V标签纸包"), _class_name_key("A标签纸包"))
        self.assertEqual(_class_name_key("V标签纸包"), "包裹")

    def test_merge_same_name_merges_sealed_paper_into_paper_package(self):
        a = {"name": "密封纸包", "desc": "", "meta": {"kind": "包"}, "aliases": [],
             "members": [1, 2], "cand_members": [], "fallback": False}
        b = {"name": "纸包", "desc": "", "meta": {"kind": "包"}, "aliases": [],
             "members": [3], "cand_members": [], "fallback": False}
        out = globalmerge._merge_same_name([a, b])
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["name"], "纸包")
        self.assertEqual(out[0]["members"], [1, 2, 3])
        self.assertIn("密封纸包", out[0]["aliases"])


if __name__ == "__main__":
    unittest.main()
