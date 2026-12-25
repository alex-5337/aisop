# -*- coding: utf-8 -*-
r"""同品类定名后当场合并回归：按 kind 分桶合并/规范命名/假类剔除。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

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
    def test_generic_label_needs_unique_matching_views_to_inherit_print_type(self):
        for case in ("同图样", "缺少第二视图", "条码不同", "同帧", "多个候选", "无图"):
            with self.subTest(case=case):
                obs = {i: _obs(i, str(i), "线缆", "塑料", "细长条") for i in range(6)}
                for o in obs.values():
                    o["emb"] = [1, 0]
                    if case != "无图":
                        o["hash"] = np.zeros((16, 16), dtype=bool)
                if case == "缺少第二视图":
                    obs[1]["hash"][:] = True
                if case == "同帧":
                    obs[2]["frame"] = obs[0]["frame"]
                generic = "带条码线缆" if case == "条码不同" else "带标签线缆"
                entries = [_entry(generic, [0, 1], "线缆", "塑料", "长条"),
                           _entry("带二维码线缆", [2, 3], "线缆", "塑料", "长条")]
                if case == "多个候选":
                    entries.append(_entry("带条码线缆", [4, 5], "线缆", "塑料", "长条"))
                out, _, _ = kindgroups.merge_kind_groups(
                    {}, entries, obs, ["线缆"], [], {}, None, lambda *_: {}, 1, _Cancel())
                if case == "同图样":
                    self.assertEqual([(e["name"], e["members"]) for e in out],
                                     [("带二维码线缆", [0, 1, 2, 3])])
                else:
                    self.assertEqual([e["members"] for e in out],
                                     [[0, 1], [2, 3], [4, 5]] if case == "多个候选"
                                     else [[0, 1], [2, 3]])

    def test_partial_veto_retains_only_accepted_shape_and_aliases(self):
        entries = [_entry("扁平纸包", [1, 2]), _entry("长条纸包", [3], form="长条柱状")]
        obs = {i: _obs(i, str(i)) for i in (1, 2, 3)}
        reply = {"classes": [{"name": "纸包", "sources": [1, 2],
                              "aliases": ["长条纸包"], "meta": {"form": "扁平矩形/长条柱状"}}]}
        out, _ = kindgroups._apply_kind_group([0, 1], reply, entries, obs, ["包"], [], [])
        flat = next(e for e in out if e["members"] == [1, 2])
        self.assertEqual((flat["name"], flat["meta"]["form"]), ("扁平纸包", "扁平矩形"))
        self.assertNotIn("长条纸包", flat["aliases"])

    def test_duplicate_proposed_name_cannot_join_distinct_shapes(self):
        entries = [_entry("扁平纸包", [1]), _entry("长条纸包", [2], form="长条柱状")]
        obs = {i: _obs(i, str(i)) for i in (1, 2)}
        reply = {"classes": [{"name": "纸包", "sources": [1]},
                             {"name": "纸包", "sources": [2]}]}
        out, _ = kindgroups._apply_kind_group([0, 1], reply, entries, obs, ["包"], [], [])
        self.assertEqual({e["name"]: e["members"] for e in out},
                         {"扁平纸包": [1], "长条纸包": [2]})

    def test_repeated_structure_and_shape_difference_prevents_merge(self):
        for structure, different in [("端部带插头", True), ("无插头", False)]:
            obs = {}
            for i in range(20):
                o = _obs(i, str(i % 10), "线缆", "塑料", "细长条")
                o["meta"]["structure"] = "单根" if i < 10 else structure
                o["crop_aspect"] = 1 if i < 10 else 0.3
                obs[i] = o
            entries = [_entry("连接线", range(10), "线缆", "塑料"),
                       _entry("带插头线缆", range(10, 20), "线缆", "塑料")]
            reply = {"classes": [{"name": "连接线", "sources": [1, 2]}]}
            out, _ = kindgroups._apply_kind_group([0, 1], reply, entries, obs, ["线缆"], [], [])
            self.assertEqual([len(e["members"]) for e in out], [10, 10] if different else [20])

    def test_same_mark_and_close_crops_reunite_only_compatible_fragments(self):
        for case in ("同物", "同帧", "异形", "异材", "不同标识", "不同外观", "无特征"):
            with self.subTest(case=case):
                ids = [1, 2, 3, 4]
                obs = {i: _obs(i, str(i), "支架", "塑料", "弧形长条") for i in ids}
                for i in ids:
                    if case != "无特征":
                        obs[i]["emb"] = [0, 1] if case == "不同外观" and i > 2 else [1, 0]
                if case == "同帧":
                    obs[3]["frame"] = obs[1]["frame"]
                if case == "异材":
                    for i in (3, 4):
                        obs[i]["meta"]["material"] = "金属"
                first = _entry("带U标识弧形支架", [1, 2], "支架", "塑料", "长条弧形")
                name = "带T标识弧形板" if case == "不同标识" else "带U标识弧形板"
                second = _entry(name, [3, 4], "配件", "金属",
                                "块状" if case == "异形" else "长条形")
                out, _, _ = kindgroups.merge_kind_groups(
                    {}, [first, second], obs, ["支架", "配件"], [], {}, None,
                    lambda *_: {}, 1, _Cancel())
                expected = [ids] if case == "同物" else [[1, 2], [3, 4]]
                self.assertEqual([e["members"] for e in out], expected)
                if case == "同物":
                    self.assertEqual(out[0]["name"], first["name"])
                    self.assertIn(name, out[0]["aliases"])

    def test_dropped_middle_candidate_keeps_source_indices(self):
        names = ["弧形支架", "背景碎片", "方形底座", "弧形托架"]
        entries = [_entry(n, [i], "配件", "塑料") for i, n in enumerate(names)]
        obs = {i: _obs(i, str(i), "配件", "塑料") for i in range(len(names))}
        reply = {"classes": [{"name": "弧形支架", "sources": [1, 4]},
                             {"name": "方形底座", "sources": [3]}], "dropped": [2]}
        dropped = []
        out, changed = kindgroups._apply_kind_group(
            list(range(len(names))), reply, entries, obs, ["配件"], [], dropped)
        self.assertTrue(changed)
        self.assertEqual([e["members"] for e in dropped], [[1]])
        self.assertEqual({e["name"]: e["members"] for e in out},
                         {"弧形支架": [0, 3], "方形底座": [2]})

    def test_rename_cannot_recombine_vetoed_marker(self):
        entries = [_entry("带T标识支架", [1, 2], "支架", "塑料"),
                   _entry("带U标识支架", [3], "支架", "塑料")]
        obs = {i: _obs(i, str(i), "支架", "塑料") for i in range(1, 4)}
        reply = {"classes": [{"name": "带U标识支架", "sources": [1, 2],
                              "meta": {"structure": "带U标识"}}]}
        out, _ = kindgroups._apply_kind_group([0, 1], reply, entries, obs, ["支架"], [], [])
        self.assertEqual({e["name"]: e["members"] for e in out},
                         {"带T标识支架": [1, 2], "带U标识支架": [3]})

    def test_substring_marker_cannot_merge_different_codes(self):
        entries = [_entry("带R标识支架", [1], "支架", "塑料"),
                   _entry("带RS标识支架", [2], "支架", "塑料")]
        obs = {i: _obs(i, str(i), "支架", "塑料") for i in (1, 2)}
        reply = {"classes": [{"name": "带R标识支架", "sources": [1, 2]}]}
        out, _ = kindgroups._apply_kind_group([0, 1], reply, entries, obs, ["支架"], [], [])
        self.assertEqual({e["name"]: e["members"] for e in out},
                         {"带R标识支架": [1], "带RS标识支架": [2]})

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
