# -*- coding: utf-8 -*-
r"""同品类定名后当场合并回归：按 kind 分桶合并/规范命名/假类剔除。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

_TRAINER = Path(__file__).resolve().parent.parent  # code/trainer
if str(_TRAINER) not in sys.path:
    sys.path.insert(0, str(_TRAINER))

from ltcore.llm_v2 import kindgroups  # noqa: E402
from ltcore.llm_v2.prompts import KIND_GROUP_MERGE_PROMPT, build_kind_group_prompt  # noqa: E402


class _Cancel:
    def is_set(self):
        return False


def _obs(i, frame, kind="包", mat="牛皮纸", form="扁平矩形", func="包装"):
    return {"id": i, "frame": frame, "box": [0.1 + i * 0.01, 0.1, 0.2, 0.2],
            "meta": {"kind": kind, "material": mat, "form": form,
                     "structure": "", "function": func},
            "confidence": "high", "sharp": 1.0, "hash": None, "emb": None,
            "cluma": None, "crop": None}


def _entry(name, members, kind="包", mat="牛皮纸", form="扁平矩形", func="包装"):
    return {"name": name, "desc": "", "meta": {"kind": kind, "material": mat,
                                               "form": form, "structure": "",
                                               "function": func},
            "aliases": [], "members": list(members), "cand_members": [list(members)],
            "fallback": False, "bucket_kind": kind}


class TestMaterialCategory(unittest.TestCase):
    def test_material_cat_reads_gb4754_prefix_and_supports_legacy_keywords(self):
        from ltcore.llm_v2.kindmerge import _material_cat
        self.assertEqual(_material_cat({"material": "橡胶和塑料制品|白色硬质塑料"}), "橡胶和塑料制品")
        self.assertEqual(_material_cat({"material": "造纸和纸制品|牛皮纸"}), "造纸和纸制品")
        self.assertEqual(_material_cat({"material": "22 造纸和纸制品|牛皮纸"}), "造纸和纸制品")
        self.assertEqual(_material_cat({"material": "木材加工制品|实木"}), "木材加工制品")
        self.assertEqual(_material_cat({"material": "泡沫|珍珠棉"}), "橡胶和塑料制品")
        self.assertEqual(_material_cat({"material": "玻璃陶瓷石制品|钢化玻璃"}), "非金属矿物制品")
        self.assertEqual(_material_cat({"material": "纺织品|编织布"}), "纺织制品")
        self.assertEqual(_material_cat({"material": "其他|复合材料"}), "unknown")
        self.assertEqual(_material_cat({"material": "硬塑料"}), "橡胶和塑料制品")
        self.assertEqual(_material_cat({"material": "木材"}), "木材加工制品")
        self.assertEqual(_material_cat({"material": "未知物"}), "unknown")


class TestKindGroupPrompt(unittest.TestCase):
    def test_prompt_has_kind_and_merge_drop_rules(self):
        p = build_kind_group_prompt("包", ["- 类1：name=纸包"], img_count=1, total_candidates=1)
        self.assertIn("初判品类可能相同也可能不同", p)
        self.assertIn("：包）", p)
        self.assertIn("dropped", p)
        self.assertIn("承载内容", p)
        self.assertIn(KIND_GROUP_MERGE_PROMPT, KIND_GROUP_MERGE_PROMPT)


class TestMergeKindGroups(unittest.TestCase):
    def test_merges_cross_kind_same_label_white_strip_entries(self):
        obs_by_id = {1: _obs(1, "f1", kind="支架", mat="硬塑料", form="长条", func="支撑固定"),
                     2: _obs(2, "f2", kind="配件", mat="硬塑料", form="长条", func="支撑固定")}
        entries = [
            {"name": "带T标识弧形支架", "desc": "", "members": [1], "aliases": [],
             "cand_members": [[1]], "fallback": False, "bucket_kind": "支架",
             "meta": {"kind": "支架", "material": "硬塑料", "form": "长条",
                      "structure": "贴T标签", "function": "支撑固定"}},
            {"name": "带T标识塑料条", "desc": "", "members": [2], "aliases": [],
             "cand_members": [[2]], "fallback": False, "bucket_kind": "配件",
             "meta": {"kind": "配件", "material": "硬塑料", "form": "长条",
                      "structure": "贴T标签", "function": "支撑固定"}},
        ]
        seen = []

        def ask(cfg, prompt, imgs, timeout=120, temperature=None):
            seen.append(prompt)
            return {"classes": [{
                "name": "带T标识弧形支架", "desc": "",
                "meta": {"kind": "支架", "material": "硬塑料", "form": "长条",
                         "structure": "贴T标签", "function": "支撑固定"},
                "sources": [1, 2], "aliases": []}], "dropped": []}

        out, dropped, _stats = kindgroups.merge_kind_groups(
            {"model": "fake"}, entries, obs_by_id, ["支架", "配件"], [], {}, None, ask,
            2, _Cancel(), on_log=None)
        self.assertEqual(len(seen), 1)
        self.assertIn("支架、配件", seen[0])
        self.assertEqual([e["name"] for e in out], ["带T标识弧形支架"])
        self.assertEqual(sorted(out[0]["members"]), [1, 2])

    def test_merges_same_kind_entries_in_one_call(self):
        obs_by_id = {1: _obs(1, "f1"), 2: _obs(2, "f2")}
        entries = [_entry("纸包", [1]), _entry("方纸包", [2])]
        seen = []

        def ask(cfg, prompt, imgs, timeout=120, temperature=None):
            seen.append(prompt)
            return {"classes": [{
                "name": "纸包", "desc": "",
                "meta": {"kind": "包", "material": "牛皮纸", "form": "扁平矩形",
                         "structure": "", "function": "包装"},
                "sources": [1, 2], "aliases": []}], "dropped": []}

        out, dropped, stats = kindgroups.merge_kind_groups(
            {"model": "fake"}, entries, obs_by_id, ["包"], [], {}, None, ask,
            2, _Cancel(), on_log=None)
        self.assertEqual(len(seen), 1)
        self.assertIn("kind=包", seen[0])
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["name"], "纸包")
        self.assertEqual(sorted(out[0]["members"]), [1, 2])
        self.assertEqual(stats["merged_groups"], 1)
        self.assertEqual(dropped, [])

    def test_drops_fake_candidate_marked_for_review(self):
        obs_by_id = {1: _obs(1, "f1"), 2: _obs(2, "f2")}
        entries = [_entry("纸包", [1]), _entry("模糊杂包", [2])]

        def ask(cfg, prompt, imgs, timeout=120, temperature=None):
            return {"classes": [{
                "name": "纸包", "desc": "",
                "meta": {"kind": "包", "material": "牛皮纸", "form": "扁平矩形",
                         "structure": "", "function": "包装"},
                "sources": [1], "aliases": []}],
                "dropped": [2], "drop_reason": "严重模糊，像背景"}

        out, dropped, stats = kindgroups.merge_kind_groups(
            {"model": "fake"}, entries, obs_by_id, ["包"], [], {}, None, ask,
            2, _Cancel(), on_log=None)
        self.assertEqual([e["name"] for e in out], ["纸包"])
        self.assertEqual(len(dropped), 1)
        self.assertTrue(obs_by_id[2].get("review_handled"))
        self.assertEqual(stats["dropped_classes"], 1)
        self.assertEqual(stats["dropped_boxes"], 1)
        self.assertIn("同品类合并剔除", dropped[0]["reason"])

    def test_different_kinds_never_merged_together(self):
        obs_by_id = {1: _obs(1, "f1", kind="包"),
                     2: _obs(2, "f2", kind="支架")}
        entries = [_entry("纸包", [1], kind="包"),
                   _entry("弧形支架", [2], kind="支架", mat="硬塑料",
                          form="长条片状", func="支撑")]
        calls = []

        def ask(*a, **k):
            calls.append(1)
            raise AssertionError("不同品类且桶内单类不应调用合并")

        out, dropped, _stats = kindgroups.merge_kind_groups(
            {"model": "fake"}, entries, obs_by_id, ["包", "支架"], [], {}, None, ask,
            2, _Cancel(), on_log=None)
        self.assertEqual(calls, [])
        self.assertEqual(sorted(e["name"] for e in out), ["弧形支架", "纸包"])

    def test_invalid_llm_result_keeps_original_entries(self):
        obs_by_id = {1: _obs(1, "f1"), 2: _obs(2, "f2")}
        entries = [_entry("纸包", [1]), _entry("方纸包", [2])]

        def ask(cfg, prompt, imgs, timeout=120, temperature=None):
            return {"classes": []}

        out, dropped, _stats = kindgroups.merge_kind_groups(
            {"model": "fake"}, entries, obs_by_id, ["包"], [], {}, None, ask,
            2, _Cancel(), on_log=None)
        self.assertEqual(sorted(e["name"] for e in out), ["方纸包", "纸包"])
        self.assertEqual(dropped, [])


if __name__ == "__main__":
    unittest.main()
