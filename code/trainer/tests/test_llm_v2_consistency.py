# -*- coding: utf-8 -*-
r"""llm_v2 框级外观一致性测试：ReID 原型改类/复核、亮度/长短边比补充校正与统一编排。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

_TRAINER = Path(__file__).resolve().parent.parent  # code/trainer
if str(_TRAINER) not in sys.path:
    sys.path.insert(0, str(_TRAINER))

from ltcore.llm_v2 import consistency as cs  # noqa: E402


def _obs(i, vec):
    o = {"id": i, "frame": "f%d" % i, "box": [0.1, 0.1, 0.2, 0.2],
         "hash": None, "review": [], "meta": {}}
    if vec is not None:
        o["emb"] = np.array(vec, dtype="float32")
    return o


def _entry(name, ids):
    return {"name": name, "members": list(ids), "cand_members": [list(ids)]}


class TestAppearanceConsistency(unittest.TestCase):
    def test_luma_change_to_third_kind_requires_other_evidence(self):
        entries, obs, stray = self._luma_scene(with_emb=True)
        obs[stray]["kind"] = "盒"
        out, _, _, rebalanced = cs._appearance_consistency(entries, obs)
        self.assertEqual(rebalanced, 0)
        self.assertIn(stray, out[2]["members"])

    def test_luma_keeps_confirmed_flat_shape_under_different_lighting(self):
        entries, obs, stray = self._luma_scene(with_emb=False)
        obs[stray]["meta"]["form"] = "扁平薄板"
        out, _, _, rebalanced = cs._appearance_consistency(entries, obs)
        self.assertEqual(rebalanced, 0)
        self.assertIn(stray, out[2]["members"])

    def test_deterministic_stats_include_luma_moves(self):
        entries, obs, stray = self._luma_scene(with_emb=False)
        out, stats = cs.run_deterministic_consistency(entries, obs, instances=[])
        self.assertEqual(stats["recheck_rebalanced"], 1)
        self.assertIn(stray, out[0]["members"])

    def test_crop_aspect_uses_pixels_after_rotation(self):
        entries, obs, _ = self._luma_scene(with_emb=False)
        for o in obs.values():
            o["crop_aspect"] = 3.0 if o["id"] % 2 else 1 / 3
        _, prototypes, _ = cs._luma_prototypes(entries, obs)["长条纸包"]
        self.assertEqual(prototypes["长条纸包"][1], 3.0)

    def test_luma_cannot_override_agreeing_kind_and_name(self):
        entries, obs, stray = self._luma_scene(with_emb=True)
        obs[stray]["kind"] = "包"
        out, _, _, rebalanced = cs._appearance_consistency(entries, obs)
        self.assertEqual(rebalanced, 0)
        self.assertIn(stray, out[2]["members"])

    def test_rebalance_does_not_override_clear_embedding_evidence(self):
        entries, obs, stray = self._luma_scene(with_emb=True)
        for i, entry in enumerate(entries):
            for oid in entry["members"]:
                obs[oid]["emb"] = np.eye(len(entries), dtype="float32")[i]
        out, moved, reviewed, rebalanced = cs._appearance_consistency(entries, obs)
        self.assertEqual((moved, reviewed, rebalanced), (0, 0, 0))
        self.assertIn(stray, out[2]["members"])

    def test_single_sample_is_not_a_rebalance_prototype(self):
        entries, obs, stray = self._luma_scene(with_emb=False)
        entries[0]["members"] = entries[0]["members"][:1]
        out, _, _, rebalanced = cs._appearance_consistency(entries, obs)
        self.assertEqual(rebalanced, 0)
        self.assertIn(stray, out[2]["members"])

    def test_prototype_reassign_moves_box_to_closer_prototype(self):
        obs_by_id = {
            1: _obs(1, [1.0, 0.0]), 2: _obs(2, [1.0, 0.0]),
            3: _obs(3, [0.0, 1.0]), 4: _obs(4, [0.0, 1.0]),
            5: _obs(5, [0.99, 0.14]),
        }
        entries = [_entry("甲类", [1, 2]), _entry("乙类", [3, 4, 5])]
        logs = []
        out, moved, reviewed, rebalanced = cs._appearance_consistency(
            entries, obs_by_id, rounds=1, on_log=logs.append)
        self.assertEqual(moved, 1)
        self.assertEqual(reviewed, 0)
        self.assertEqual(rebalanced, 0)
        by_name = {e["name"]: e for e in out}
        self.assertEqual(by_name["甲类"]["members"], [1, 2, 5])
        self.assertEqual(by_name["乙类"]["members"], [3, 4])
        self.assertTrue(any("视觉原型重分配" in m for m in logs))

    def test_prototype_reassign_blocks_cross_standard_code_move(self):
        obs_by_id = {
            1: _obs(1, [1.0, 0.0]), 2: _obs(2, [1.0, 0.0]),
            3: _obs(3, [0.0, 1.0]), 4: _obs(4, [0.0, 1.0]),
            5: _obs(5, [0.99, 0.14]),
        }
        for i in (1, 2):
            obs_by_id[i]["unspsc"] = "31171609"
        for i in (3, 4, 5):
            obs_by_id[i]["unspsc"] = "31163020"
        entries = [_entry("衬套套筒", [1, 2]), _entry("法兰联轴器", [3, 4, 5])]
        out, moved, reviewed, rebalanced = cs._appearance_consistency(
            entries, obs_by_id, rounds=1)
        self.assertEqual((moved, reviewed, rebalanced), (0, 0, 0))
        by_name = {e["name"]: e for e in out}
        self.assertEqual(by_name["法兰联轴器"]["members"], [3, 4, 5])

    def test_prototype_reassign_flags_ambiguous_box(self):
        obs_by_id = {
            1: _obs(1, [0.8, 0.6]), 2: _obs(2, [0.8, 0.6]),
            3: _obs(3, [0.78, 0.626]), 4: _obs(4, [0.78, 0.626]),
            5: _obs(5, [0.0, 1.0]), 6: _obs(6, [0.0, 1.0]),
            7: _obs(7, [1.0, 0.0]),
        }
        entries = [_entry("甲类", [1, 2]), _entry("乙类", [3, 4]), _entry("丙类", [5, 6, 7])]
        out, moved, reviewed, _reb = cs._appearance_consistency(
            entries, obs_by_id, rounds=1, drop_empty=False)
        self.assertEqual(moved, 0)
        self.assertEqual(reviewed, 1)
        by_name = {e["name"]: e for e in out}
        self.assertEqual(by_name["丙类"]["members"], [5, 6])
        self.assertTrue(any("视觉原型匹配不明确" in r for r in obs_by_id[7]["review"]))

    def test_prototype_reassign_flags_visual_outlier(self):
        obs_by_id = {
            1: _obs(1, [1.0, 0.0]), 2: _obs(2, [1.0, 0.0]),
            3: _obs(3, [1.0, 0.0]), 4: _obs(4, [1.0, 0.0]),
            5: _obs(5, [0.0, 1.0]),
            6: _obs(6, [-1.0, 0.0]), 7: _obs(7, [-1.0, 0.0]),
        }
        entries = [_entry("甲类", [1, 2, 3, 4, 5]), _entry("乙类", [6, 7])]
        out, moved, reviewed, _reb = cs._appearance_consistency(
            entries, obs_by_id, rounds=1)
        self.assertEqual(moved, 0)
        self.assertEqual(reviewed, 1)
        by_name = {e["name"]: e for e in out}
        self.assertEqual(by_name["甲类"]["members"], [1, 2, 3, 4])
        self.assertTrue(any("视觉差异过大" in r for r in obs_by_id[5]["review"]))

    def test_prototype_reassign_drops_empty_class(self):
        obs_by_id = {
            1: _obs(1, [1.0, 0.0]), 2: _obs(2, [1.0, 0.0]),
            3: _obs(3, [0.98, 0.2]), 4: _obs(4, [0.2, 0.98]),
            5: _obs(5, [0.0, 1.0]), 6: _obs(6, [0.0, 1.0]),
        }
        entries = [_entry("甲类", [1, 2]), _entry("乙类", [3, 4]), _entry("丙类", [5, 6])]
        out, moved, reviewed, _reb = cs._appearance_consistency(
            entries, obs_by_id, rounds=2, drop_empty=True)
        self.assertEqual(moved, 2)
        self.assertEqual(reviewed, 0)
        names = [e["name"] for e in out]
        self.assertIn("甲类", names)
        self.assertIn("丙类", names)
        self.assertNotIn("乙类", names)

    def test_prototype_reassign_without_embeddings_keeps_entries(self):
        obs_by_id = {1: _obs(1, None), 2: _obs(2, None)}
        entries = [_entry("甲类", [1]), _entry("乙类", [2])]
        out, moved, reviewed, rebalanced = cs._appearance_consistency(entries, obs_by_id)
        self.assertEqual((moved, reviewed, rebalanced), (0, 0, 0))
        self.assertEqual([e["name"] for e in out], ["甲类", "乙类"])

    @staticmethod
    def _luma_scene(with_emb):
        def o(i, frame, x, asp, cl):
            d = {"id": i, "frame": frame, "box": [x, 0.0, 0.2 * asp, 0.2],
                 "cluma": cl, "meta": {"material": "牛皮纸"}}
            if with_emb:
                d["emb"] = np.array([1.0, 0.0], dtype="float32")
            return d
        obs_by_id, ids = {}, {}
        k = 1
        for name, n, x, asp, cl in (("缓冲包", 5, .12, .50, 60), ("长条纸包", 5, .30, .29, 115),
                                    ("扁平矩形纸包", 5, .55, .47, 160)):
            ids[name] = []
            for j in range(n):
                obs_by_id[k] = o(k, f"f{name}{j}", x, asp, cl + (j % 2) * 4)
                ids[name].append(k); k += 1
        # 深色揉皱袋框被误分进亮色扁平纸包
        obs_by_id[k] = o(k, "fX", .12, .50, 56)
        ids["扁平矩形纸包"].append(k); k += 1
        entries = [
            {"name": "缓冲包", "desc": "", "members": ids["缓冲包"],
             "meta": {"kind": "袋", "material": "牛皮纸", "form": "不规则团状", "function": "缓冲"},
             "cand_members": [ids["缓冲包"]]},
            {"name": "长条纸包", "desc": "", "members": ids["长条纸包"],
             "meta": {"kind": "包", "material": "牛皮纸", "form": "长条圆柱状", "function": "包装"},
             "cand_members": [ids["长条纸包"]]},
            {"name": "扁平矩形纸包", "desc": "", "members": ids["扁平矩形纸包"],
             "meta": {"kind": "包", "material": "牛皮纸", "form": "扁平矩形", "function": "包装"},
             "cand_members": [ids["扁平矩形纸包"]]},
        ]
        return entries, obs_by_id, k - 1

    def test_luma_rebalance_blocks_cross_standard_code_move(self):
        entries, obs_by_id, stray = self._luma_scene(with_emb=False)
        for oid in entries[0]["members"]:
            obs_by_id[oid]["unspsc"] = "31171609"
        for oid in entries[2]["members"]:
            obs_by_id[oid]["unspsc"] = "31163020"
        obs_by_id[stray]["unspsc"] = "31163020"
        out, _moved, _reviewed, rebalanced = cs._appearance_consistency(entries, obs_by_id)
        self.assertEqual(rebalanced, 0)
        by_name = {e["name"]: e for e in out}
        self.assertIn(stray, by_name["扁平矩形纸包"]["members"])

    def test_luma_rebalance_moves_visual_mismatch_without_emb(self):
        entries, obs_by_id, stray = self._luma_scene(with_emb=False)
        out, moved, _reviewed, rebalanced = cs._appearance_consistency(entries, obs_by_id)
        self.assertEqual(moved, 0)
        self.assertEqual(rebalanced, 1)
        by_name = {e["name"]: e for e in out}
        self.assertIn(stray, by_name["缓冲包"]["members"])
        self.assertNotIn(stray, by_name["扁平矩形纸包"]["members"])

    def test_luma_rebalance_applies_when_emb_inconclusive(self):
        # 外观向量全部相同（原型无区分度、不改类不复核）时，亮度/形状校正仍应生效
        entries, obs_by_id, stray = self._luma_scene(with_emb=True)
        out, moved, reviewed, rebalanced = cs._appearance_consistency(entries, obs_by_id)
        self.assertEqual((moved, reviewed), (0, 0))
        self.assertEqual(rebalanced, 1)
        by_name = {e["name"]: e for e in out}
        self.assertIn(stray, by_name["缓冲包"]["members"])


class TestRunConsistency(unittest.TestCase):
    def test_run_consistency_returns_stats_and_skips_llm_when_not_auto_add(self):
        obs_by_id = {1: _obs(1, [1.0, 0.0]), 2: _obs(2, [1.0, 0.0])}
        entries = [_entry("甲类", [1, 2])]
        out, stats = cs.run_consistency({}, entries, obs_by_id, auto_add=False,
                                        instances=[])
        self.assertEqual(out[0]["members"], [1, 2])
        self.assertEqual(stats, {
            "proto_reassigned": 0, "proto_reviewed": 0,
            "recheck_reassigned": 0, "recheck_reviewed": 0, "recheck_rebalanced": 0,
            "entity_reassigned": 0, "entity_reviewed": 0})

    def test_run_consistency_applies_appearance_and_instance_passes(self):
        obs_by_id = {
            1: _obs(1, [1.0, 0.0]), 2: _obs(2, [1.0, 0.0]),
            3: _obs(3, [0.0, 1.0]), 4: _obs(4, [0.0, 1.0]),
            5: _obs(5, [0.99, 0.14]),
        }
        entries = [_entry("甲类", [1, 2]), _entry("乙类", [3, 4, 5])]
        # auto_add=False 跳过 LLM 复判；实例 [1,2,5] 已同类不触发校正
        out, stats = cs.run_consistency({}, entries, obs_by_id, auto_add=False,
                                        instances=[[1, 2, 5]])
        self.assertEqual(stats["proto_reassigned"], 1)
        by_name = {e["name"]: e for e in out}
        self.assertEqual(by_name["甲类"]["members"], [1, 2, 5])


if __name__ == "__main__":
    unittest.main(verbosity=2)
