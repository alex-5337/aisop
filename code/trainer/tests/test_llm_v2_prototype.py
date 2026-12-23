# -*- coding: utf-8 -*-
r"""llm_v2 视觉原型重分配测试：高置信改类、归属不明/离群复核与空类清理。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

_TRAINER = Path(__file__).resolve().parent.parent  # code/trainer
if str(_TRAINER) not in sys.path:
    sys.path.insert(0, str(_TRAINER))

from ltcore import llm_v2  # noqa: E402
from ltcore.llm_v2 import prototype as pt  # noqa: E402


def _obs(i, vec):
    o = {"id": i, "frame": "f%d" % i, "box": [0.1, 0.1, 0.2, 0.2],
         "hash": None, "review": [], "meta": {}}
    if vec is not None:
        o["emb"] = np.array(vec, dtype="float32")
    return o


def _entry(name, ids):
    return {"name": name, "members": list(ids), "cand_members": [list(ids)]}


class TestPrototypeReassign(unittest.TestCase):
    def test_prototype_reassign_moves_box_to_closer_prototype(self):
        obs_by_id = {
            1: _obs(1, [1.0, 0.0]), 2: _obs(2, [1.0, 0.0]),
            3: _obs(3, [0.0, 1.0]), 4: _obs(4, [0.0, 1.0]),
            5: _obs(5, [0.99, 0.14]),
        }
        entries = [_entry("甲类", [1, 2]), _entry("乙类", [3, 4, 5])]
        logs = []
        out, moved, reviewed = pt._prototype_reassign_classes(
            entries, obs_by_id, rounds=1, on_log=logs.append)
        self.assertEqual(moved, 1)
        self.assertEqual(reviewed, 0)
        by_name = {e["name"]: e for e in out}
        self.assertEqual(by_name["甲类"]["members"], [1, 2, 5])
        self.assertEqual(by_name["乙类"]["members"], [3, 4])
        self.assertTrue(any("视觉原型重分配" in m for m in logs))

    def test_prototype_reassign_flags_ambiguous_box(self):
        obs_by_id = {
            1: _obs(1, [0.8, 0.6]), 2: _obs(2, [0.8, 0.6]),
            3: _obs(3, [0.78, 0.626]), 4: _obs(4, [0.78, 0.626]),
            5: _obs(5, [0.0, 1.0]), 6: _obs(6, [0.0, 1.0]),
            7: _obs(7, [1.0, 0.0]),
        }
        entries = [_entry("甲类", [1, 2]), _entry("乙类", [3, 4]), _entry("丙类", [5, 6, 7])]
        out, moved, reviewed = pt._prototype_reassign_classes(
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
        out, moved, reviewed = pt._prototype_reassign_classes(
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
        out, moved, reviewed = pt._prototype_reassign_classes(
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
        out, moved, reviewed = pt._prototype_reassign_classes(entries, obs_by_id)
        self.assertEqual(moved, 0)
        self.assertEqual(reviewed, 0)
        self.assertEqual([e["name"] for e in out], ["甲类", "乙类"])