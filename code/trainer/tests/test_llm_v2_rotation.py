# -*- coding: utf-8 -*-
r"""llm_v2 旋转鲁棒回归测试：旋转不变长短边比、非刚性类豁免、外观聚类与复判。"""
from __future__ import annotations

import sys
import threading
import unittest
from pathlib import Path

import numpy as np

_TRAINER = Path(__file__).resolve().parent.parent  # code/trainer
if str(_TRAINER) not in sys.path:
    sys.path.insert(0, str(_TRAINER))

from ltcore import llm_v2  # noqa: E402
from ltcore.llm_v2 import kindmerge as km  # noqa: E402
from ltcore.llm_v2 import globalmerge as gm  # noqa: E402
from ltcore.llm_v2 import recheck as rc  # noqa: E402

_H = np.ones(256, dtype=bool)


def _obs(i, frame, box, emb=None, form="不规则揉皱", mat="牛皮纸"):
    return {"id": i, "frame": frame, "box": box, "confidence": "high", "sharp": 1.0,
            "hash": _H, "cluma": 120.0, "emb": emb,
            "meta": {"kind": "包", "material": mat, "form": form,
                     "structure": "", "function": "包装"}}


class TestRotationGeometry(unittest.TestCase):
    def test_aspects_compatible_treats_rotated_reciprocal_as_same(self):
        self.assertTrue(km._aspects_compatible(0.3, 3.3))
        self.assertEqual(km._aspect_bin_value(0.3), km._aspect_bin_value(3.3))
        self.assertEqual(km._aspect_bin_value(0.25), "narrow")
        self.assertEqual(km._aspect_bin_value(4.0), "narrow")
        self.assertFalse(km._aspects_compatible(0.3, 0.7))

    def test_nonrigid_form_detection(self):
        self.assertTrue(km.is_nonrigid_form("不规则揉皱"))
        self.assertTrue(km.is_nonrigid_form("软质包装袋"))
        self.assertFalse(km.is_nonrigid_form("长条圆柱状"))
        self.assertFalse(km._obs_nonrigid(_obs(1, "f1", [0, 0, .1, .2],
                                               form="扁平矩形")))
        self.assertTrue(km._obs_nonrigid(_obs(1, "f1", [0, 0, .1, .2])))

    def test_nonrigid_skips_aspect_gate_for_clustering_and_essence_conflict(self):
        e1 = np.array([1.0, 0.0, 0.0], dtype="float32")
        e2 = np.array([0.98, 0.199, 0.0], dtype="float32")
        obs = [
            _obs(1, "f1", [0.1, 0.1, 0.05, 0.25], e1),   # 长短边比 5
            _obs(2, "f2", [0.1, 0.1, 0.25, 0.05], e2),   # 旋转后长短边比 5
        ]
        clusters = km._image_clusters(obs)
        self.assertEqual([len(c) for c in clusters], [2])
        # 同一非刚性类旋转前后长短边比差异很大也不应有本质冲突
        entries = [
            {"name": "异形包装物甲", "desc": "", "members": [1],
             "meta": {"kind": "包", "material": "牛皮纸", "form": "不规则揉皱"}},
            {"name": "异形包装物乙", "desc": "", "members": [2],
             "meta": {"kind": "包", "material": "牛皮纸", "form": "扁平片状"}},
        ]
        entries[0]["meta"]["form"] = "不规则揉皱"
        self.assertFalse(gm._class_essence_conflict(entries, {1: obs[0], 2: obs[1]}))

    def test_embedding_clustering_bridges_rotation_and_blocks_single_link_bridge(self):
        # 旋转前后哈希完全不同，但 ReID 旋转平均向量相近 → 必须聚为一组
        e1 = np.array([1.0, 0.0], dtype="float32")
        e2 = np.array([0.95, 0.312], dtype="float32")
        ob1 = _obs(1, "f1", [0.1, 0.1, 0.05, 0.25], e1)
        ob2 = _obs(2, "f2", [0.1, 0.1, 0.25, 0.05], e2)
        ob1["hash"] = np.zeros(256, dtype=bool)
        ob2["hash"] = _H
        clusters = km._image_clusters([ob1, ob2])
        self.assertEqual([len(c) for c in clusters], [2])

        # 单链桥接：a 组、c 组各自紧致，桥 b 与两组都近；质心护栏阻止串成一类
        group = [
            _obs(1, "f1", [0.1, 0.1, .1, .2], np.array([1.0, 0.0], dtype="float32")),
            _obs(2, "f2", [0.1, 0.1, .1, .2], np.array([0.98, 0.2], dtype="float32")),
            _obs(3, "f3", [0.1, 0.1, .1, .2], np.array([0.0, 1.0], dtype="float32")),
            _obs(4, "f4", [0.1, 0.1, .1, .2], np.array([0.2, 0.98], dtype="float32")),
            _obs(5, "f5", [0.1, 0.1, .1, .2], np.array([0.722, 0.692], dtype="float32")),
        ]
        cs = km._image_clusters(group)
        ids = [set(o["id"] for o in c) for c in cs]
        for s in ids:
            self.assertFalse({1, 2} <= s and {3, 4} <= s)


class TestRotationRecheck(unittest.TestCase):
    def _entries(self, target_form, target_name="异形团件"):
        return [
            {"name": "扁平件", "desc": "", "meta": {"kind": "包", "material": "牛皮纸",
                                                    "form": "扁平矩形", "function": "包装"},
             "members": [1, 2], "cand_members": [[1, 2]]},
            {"name": target_name, "desc": "",
             "meta": {"kind": "包", "material": "牛皮纸", "form": target_form,
                      "function": "包装"},
             "members": [3, 4], "cand_members": [[3, 4]]},
        ]

    def test_recheck_allows_reciprocal_aspect_for_rotated_box(self):
        obs_by_id = {
            1: _obs(1, "f1", [0.1, 0.1, 0.1, 0.3], form="扁平矩形"),
            2: _obs(2, "f2", [0.1, 0.1, 0.1, 0.3], form="扁平矩形"),
            3: _obs(3, "f3", [0.3, 0.1, 0.3, 0.1], form="长条圆柱状"),
            4: _obs(4, "f4", [0.3, 0.1, 0.3, 0.1], form="长条圆柱状"),
        }
        entries = self._entries("长条圆柱状", target_name="长条件")
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            return {"assignments": [{"id": 1, "class": "长条件"},
                                    {"id": 2, "class": "扁平件"},
                                    {"id": 3, "class": "长条件"},
                                    {"id": 4, "class": "长条件"}]}
        new_entries, moved, reviewed = rc._refine_confusable_classes(
            {}, entries, obs_by_id, None, {}, fake, w=1, cancel=threading.Event())
        self.assertEqual(moved, 1)
        by_name = {e["name"]: e for e in new_entries}
        self.assertEqual(sorted(by_name["长条件"]["members"]), [1, 3, 4])
        self.assertEqual(by_name["扁平件"]["members"], [2])

    def test_recheck_skips_aspect_gate_for_nonrigid_target(self):
        obs_by_id = {
            1: _obs(1, "f1", [0.1, 0.1, 0.3, 0.1], form="扁平矩形"),
            2: _obs(2, "f2", [0.1, 0.1, 0.3, 0.1], form="扁平矩形"),
            3: _obs(3, "f3", [0.1, 0.1, 0.05, 0.25], form="揉皱团状"),
            4: _obs(4, "f4", [0.1, 0.1, 0.05, 0.25], form="揉皱团状"),
        }
        entries = self._entries("揉皱团状", target_name="揉皱团件")
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            return {"assignments": [{"id": 1, "class": "揉皱团件"},
                                    {"id": 2, "class": "扁平件"},
                                    {"id": 3, "class": "揉皱团件"},
                                    {"id": 4, "class": "揉皱团件"}]}
        new_entries, moved, reviewed = rc._refine_confusable_classes(
            {}, entries, obs_by_id, None, {}, fake, w=1, cancel=threading.Event())
        self.assertEqual(moved, 1)
        by_name = {e["name"]: e for e in new_entries}
        self.assertEqual(sorted(by_name["揉皱团件"]["members"]), [1, 3, 4])


class TestMemberGroupingAndRefRep(unittest.TestCase):
    def test_apply_member_changes_keeps_incoming_source_groups_separate(self):
        entries = [
            {"name": "甲", "members": [1, 2, 3], "cand_members": [[1, 2, 3]]},
            {"name": "乙", "members": [4], "cand_members": [[4]]},
            {"name": "丙", "members": [5], "cand_members": [[5]]},
        ]
        rc._apply_member_changes(
            entries,
            {"甲": {1, 2}, "乙": {4}},
            {"丙": {1, 2, 4}},
        )
        by_name = {e["name"]: e for e in entries}
        self.assertEqual(sorted(by_name["丙"]["members"]), [1, 2, 4, 5])
        groups = {tuple(sorted(g)) for g in by_name["丙"]["cand_members"]}
        # 同源移入的 [1,2] 保持一组，来自乙的 [4] 单独一组，不能混成一条展示轨迹
        self.assertEqual(groups, {(5,), (1, 2), (4,)})

    def test_pick_ref_rep_prefers_prototype_inlier_over_sharp_outlier(self):
        from ltcore.llm_v2 import writeback as wb
        members = [
            {"id": 1, "box": [0, 0, .2, .2], "confidence": "high", "sharp": 1.0,
             "emb": np.array([1.0, 0.0], dtype="float32")},
            {"id": 2, "box": [0, 0, .21, .2], "confidence": "high", "sharp": 1.0,
             "emb": np.array([0.98, 0.2], dtype="float32")},
            {"id": 3, "box": [0, 0, .8, .02], "confidence": "high", "sharp": 9.0,
             "emb": np.array([0.0, 1.0], dtype="float32")},
        ]
        self.assertIn(wb._pick_ref_rep(members)["id"], (1, 2))

    def test_pick_ref_rep_fallback_uses_median_shape_when_no_embeddings(self):
        from ltcore.llm_v2 import writeback as wb
        members = [
            {"id": 1, "box": [0, 0, .2, .2], "confidence": "high", "sharp": 1.0},
            {"id": 2, "box": [0, 0, .22, .2], "confidence": "high", "sharp": 1.0},
            {"id": 3, "box": [0, 0, .8, .02], "confidence": "high", "sharp": 9.0},
        ]
        self.assertIn(wb._pick_ref_rep(members)["id"], (1, 2))