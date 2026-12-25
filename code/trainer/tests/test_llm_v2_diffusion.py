# -*- coding: utf-8 -*-
r"""扩散聚类测试：图扩散续接轨迹并合并软兼容的物料类（如管/杆）。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

_TRAINER = Path(__file__).resolve().parent.parent  # code/trainer
if str(_TRAINER) not in sys.path:
    sys.path.insert(0, str(_TRAINER))

from ltcore import llm_v2  # noqa: E402
from ltcore.llm_v2 import diffusion as diff  # noqa: E402
from ltcore.llm_v2 import kindmerge as km  # noqa: E402


def _o(i, fi, box, vec):
    return {"id": i, "fi": fi, "frame": "video/f%03d.jpg" % fi,
            "box": list(box), "confidence": "high", "sharp": 1.0,
            "hash": None, "cluma": 120.0, "meta": {},
            "emb": np.array(vec, dtype="float32") if vec is not None else None}


def _entry(name, ids, material, form, structure="", function="", cand=None, desc=""):
    return {"name": name, "desc": desc, "aliases": [], "members": list(ids),
            "cand_members": [list(g) for g in (cand or [list(ids)])],
            "meta": {"kind": "", "material": material, "form": form,
                     "structure": structure, "function": function},
            "fallback": False, "bucket_kind": ""}


class TestDiffusionMerge(unittest.TestCase):
    def test_diffusion_merges_tube_and_rod_tiny_classes(self):
        obs = {
            0: _o(0, 116, [0.814, 0.69, 0.029, 0.068], [1.0, 0.0]),
            1: _o(1, 119, [0.81, 0.835, 0.032, 0.14], [0.825, 0.565]),
        }
        entries = [
            _entry("金属管状桌腿", [0], "金属", "管状", "支撑件", "支撑桌面"),
            _entry("细金属支撑杆", [1], "塑料/金属", "柱状", "实心", "支撑"),
        ]
        logs = []
        out, merged, tracks = diff.diffusion_merge(entries, obs, on_log=logs.append)
        self.assertEqual(merged, 1)
        self.assertEqual(tracks, 1)
        self.assertEqual(len(out), 1)
        self.assertEqual(sorted(out[0]["members"]), [0, 1])
        self.assertEqual(out[0]["cand_members"], [[0, 1]])
        self.assertEqual(len(out[0]["aliases"]) + 1, 2)
        self.assertTrue(any("扩散聚类" in m for m in logs))

    def test_diffusion_does_not_merge_disjoint_materials(self):
        obs = {
            0: _o(0, 10, [0.1, 0.1, 0.3, 0.1], [1.0, 0.0]),
            1: _o(1, 11, [0.1, 0.1, 0.3, 0.1], [1.0, 0.0]),
        }
        entries = [
            _entry("长条纸包", [0], "牛皮纸", "长条状"),
            _entry("金属直杆", [1], "金属", "长条状"),
        ]
        out, merged, tracks = diff.diffusion_merge(entries, obs)
        self.assertEqual((merged, tracks, len(out)), (0, 0, 2))

    def test_diffusion_does_not_merge_connector_and_plain_cable(self):
        obs = {
            0: _o(0, 20, [0.1, 0.1, 0.3, 0.05], [1.0, 0.0]),
            1: _o(1, 21, [0.1, 0.1, 0.3, 0.05], [1.0, 0.0]),
        }
        entries = [
            _entry("单股线缆", [0], "塑料与金属", "细长条状", "单根线材", "信号传输"),
            _entry("带接头线缆", [1], "塑料/金属", "细长条状", "带接头连接线", "信号传输"),
        ]
        out, merged, tracks = diff.diffusion_merge(entries, obs)
        self.assertEqual((merged, tracks, len(out)), (0, 0, 2))

    def test_diffusion_does_not_merge_flat_and_strip_shapes(self):
        obs = {
            0: _o(0, 30, [0.1, 0.1, 0.3, 0.05], [1.0, 0.0]),
            1: _o(1, 31, [0.1, 0.1, 0.3, 0.05], [1.0, 0.0]),
        }
        entries = [
            _entry("纸板衬条", [0], "纸板", "长条状"),
            _entry("纸板衬垫", [1], "纸板", "扁平片状"),
        ]
        out, merged, tracks = diff.diffusion_merge(entries, obs)
        self.assertEqual((merged, tracks, len(out)), (0, 0, 2))

    def test_diffusion_links_same_class_track_fragments(self):
        obs = {
            0: _o(0, 10, [0.3, 0.3, 0.2, 0.05], [1.0, 0.0]),
            1: _o(1, 12, [0.31, 0.3, 0.2, 0.05], [0.95, 0.31]),
        }
        entries = [_entry("实心长条杆", [0, 1], "金属", "长条状", cand=[[0], [1]])]
        out, merged, tracks = diff.diffusion_merge(entries, obs)
        self.assertEqual((merged, tracks), (0, 1))
        self.assertEqual(out[0]["cand_members"], [[0, 1]])
        self.assertEqual(sorted(out[0]["members"]), [0, 1])

    def test_diffusion_does_not_link_fragments_too_far_or_overlapping(self):
        obs = {
            0: _o(0, 10, [0.3, 0.3, 0.2, 0.05], [1.0, 0.0]),
            1: _o(1, 30, [0.31, 0.3, 0.2, 0.05], [0.95, 0.31]),
            2: _o(2, 10, [0.3, 0.3, 0.2, 0.05], [0.95, 0.31]),
        }
        entries = [_entry("实心长条杆", [0, 1, 2], "金属", "长条状",
                          cand=[[0], [1], [2]])]
        out, merged, tracks = diff.diffusion_merge(entries, obs)
        # 0 与 1 间隔 20 帧超过上限；0 与 2 同帧共存，均不能连成同一轨迹
        self.assertEqual((merged, tracks), (0, 0))
        self.assertEqual(len(out[0]["cand_members"]), 3)

    def test_diffusion_material_categories_support_mixed_strings(self):
        self.assertEqual(km.material_cats("塑料/金属"), {"橡胶和塑料制品", "金属制品"})
        self.assertEqual(km.material_cats("金属"), {"金属制品"})
        obs = {0: _o(0, 1, [0, 0, .2, .2], [1.0, 0.0])}
        a = _entry("金属管", [0], "金属", "管状", function="支撑")
        b = _entry("金属杆", [0], "塑料/金属", "柱状", function="支撑")
        self.assertTrue(diff._entries_compatible(a["meta"] | {"name": a["name"], "desc": ""},
                                                 b["meta"] | {"name": b["name"], "desc": ""}))