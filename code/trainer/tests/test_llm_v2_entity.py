# -*- coding: utf-8 -*-
r"""llm_v2 跨帧实例聚合测试：几何+外观关联门控与类别一致性校正。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

_TRAINER = Path(__file__).resolve().parent.parent  # code/trainer
if str(_TRAINER) not in sys.path:
    sys.path.insert(0, str(_TRAINER))

from ltcore.llm_v2 import entity as en  # noqa: E402

HASH_A = np.ones(256, dtype=bool)
HASH_B = np.zeros(256, dtype=bool)


def _o(oid, fi, box=(0.10, 0.10, 0.20, 0.20), h=HASH_A, frame=None, review=None):
    return {"id": oid, "fi": fi, "frame": frame or ("video/v1/%05d.jpg" % fi),
            "box": list(box), "hash": h, "review": list(review or [])}


class TestLinkInstances(unittest.TestCase):
    def test_link_instances_links_consecutive_same_box_and_hash(self):
        obs = [_o(i, i) for i in range(4)]
        links = en.link_instances(obs)
        self.assertEqual(links, [[0, 1, 2, 3]])

    def test_link_instances_rejects_geometry_jump(self):
        obs = [_o(0, 0), _o(1, 1, box=(0.70, 0.70, 0.20, 0.20))]
        self.assertEqual(en.link_instances(obs), [])

    def test_link_instances_rejects_appearance_mismatch(self):
        obs = [_o(0, 0, h=HASH_A), _o(1, 1, h=HASH_B)]
        self.assertEqual(en.link_instances(obs), [])

    def test_link_instances_does_not_cross_video_source(self):
        obs = [_o(0, 0, frame="video/v1/00001.jpg"),
               _o(1, 1, frame="video/v2/00008.jpg")]
        self.assertEqual(en.link_instances(obs), [])

    def test_link_instances_accepts_short_gap_within_limit(self):
        obs = [_o(0, 0), _o(1, 2)]
        self.assertEqual(en.link_instances(obs), [[0, 1]])

    def test_link_instances_breaks_long_gap(self):
        obs = [_o(0, 0), _o(1, 3)]
        self.assertEqual(en.link_instances(obs), [])

    def test_link_instances_splits_long_gap_without_embedding(self):
        obs = [_o(0, 0), _o(1, 1), _o(2, 8), _o(3, 9)]
        self.assertEqual(en.link_instances(obs), [[0, 1], [2, 3]])

    def test_link_instances_reid_stitches_occlusion_gap(self):
        obs = [_o(0, 0), _o(1, 1), _o(2, 8), _o(3, 9)]
        logs = []
        got = en.link_instances(
            obs, embed_fn=lambda o: np.array([1.0, 0.0], dtype="float32"),
            on_log=logs.append)
        self.assertEqual(got, [[0, 1, 2, 3]])
        self.assertTrue(any("片段重连" in m for m in logs))

    def test_link_instances_reid_stitches_after_hash_change(self):
        obs = [_o(0, 0, h=HASH_A), _o(1, 1, h=HASH_A), _o(2, 2, h=HASH_A),
               _o(3, 3, h=HASH_B), _o(4, 4, h=HASH_B)]
        self.assertEqual(en.link_instances(obs), [[0, 1, 2], [3, 4]])
        got = en.link_instances(
            obs, embed_fn=lambda o: np.array([1.0, 0.0, 0.0], dtype="float32"))
        self.assertEqual(got, [[0, 1, 2, 3, 4]])

    def test_link_instances_reid_rejects_shape_mismatch(self):
        obs = [_o(0, 0, box=(0.1, 0.1, 0.1, 0.3)),
               _o(1, 1, box=(0.1, 0.1, 0.1, 0.3)),
               _o(2, 8, box=(0.1, 0.1, 0.3, 0.1)),
               _o(3, 9, box=(0.1, 0.1, 0.3, 0.1))]
        got = en.link_instances(
            obs, embed_fn=lambda o: np.array([1.0, 0.0], dtype="float32"))
        self.assertEqual(got, [[0, 1], [2, 3]])

    def test_link_instances_reid_rejects_ambiguous_match(self):
        obs = [_o(0, 0), _o(1, 1), _o(2, 8), _o(3, 9), _o(4, 16), _o(5, 17)]
        got = en.link_instances(
            obs, embed_fn=lambda o: np.array([1.0, 0.0, 0.0], dtype="float32"))
        self.assertEqual(got, [[0, 1], [2, 3], [4, 5]])

    def test_link_instances_reid_iterates_chain(self):
        vs = {
            0: [1.0, 0.0], 1: [1.0, 0.0],
            2: [0.98, 0.199], 3: [0.98, 0.199],
            4: [0.8, 0.6], 5: [0.8, 0.6],
        }
        obs = [_o(0, 0), _o(1, 1), _o(2, 8), _o(3, 9), _o(4, 16), _o(5, 17)]
        old_sim, old_margin = en.REID_MIN_SIM, en.REID_SCORE_MARGIN
        en.REID_MIN_SIM, en.REID_SCORE_MARGIN = 0.75, 0.03
        try:
            got = en.link_instances(
                obs, embed_fn=lambda o: np.array(vs[o["id"]], dtype="float32"))
        finally:
            en.REID_MIN_SIM, en.REID_SCORE_MARGIN = old_sim, old_margin
        self.assertEqual(got, [[0, 1, 2, 3, 4, 5]])

    def test_link_instances_reid_forbids_same_frame_overlap(self):
        obs = [_o(0, 0, h=HASH_A), _o(1, 1, h=HASH_A), _o(2, 2, h=HASH_A),
               _o(3, 2, h=HASH_B), _o(4, 3, h=HASH_B)]
        got = en.link_instances(
            obs, embed_fn=lambda o: np.array([1.0, 0.0], dtype="float32"))
        self.assertEqual(got, [[0, 1, 2], [3, 4]])

    def test_link_instances_attaches_singleton_by_embedding(self):
        obs = [_o(0, 0), _o(1, 1), _o(2, 8)]
        vecs = {0: [1.0, 0.0], 1: [1.0, 0.0], 2: [0.8, 0.6]}
        got = en.link_instances(
            obs, embed_fn=lambda o: np.array(vecs[o["id"]], dtype="float32"))
        self.assertEqual(got, [[0, 1, 2]])

    def test_link_instances_does_not_attach_ambiguous_singleton(self):
        obs = [_o(0, 0), _o(1, 1), _o(2, 8, box=(0.10, 0.40, 0.20, 0.20)),
               _o(3, 9, box=(0.10, 0.40, 0.20, 0.20)), _o(4, 16)]
        vecs = {0: [1.0, 0.0], 1: [1.0, 0.0],
                2: [0.8, 0.6], 3: [0.8, 0.6],
                4: [0.94868, 0.31623]}  # 与两条轨迹相似度相同 → 不应硬并
        got = en.link_instances(
            obs, embed_fn=lambda o: np.array(vecs[o["id"]], dtype="float32"))
        self.assertEqual(got, [[0, 1], [2, 3]])

    def test_link_instances_reconnects_occlusion_gap_with_partial_box(self):
        obs = [_o(0, 0), _o(1, 1),
               _o(2, 7, box=(0.10, 0.10, 0.34, 0.34)),
               _o(3, 8, box=(0.10, 0.10, 0.34, 0.34))]
        vecs = {0: [1.0, 0.0], 1: [1.0, 0.0], 2: [0.8, 0.6], 3: [0.8, 0.6]}
        got = en.link_instances(
            obs, embed_fn=lambda o: np.array(vecs[o["id"]], dtype="float32"))
        self.assertEqual(got, [[0, 1, 2, 3]])

    def test_link_instances_rejects_far_occlusion_gap(self):
        obs = [_o(0, 0), _o(1, 1),
               _o(2, 7, box=(0.70, 0.70, 0.20, 0.20)),
               _o(3, 8, box=(0.70, 0.70, 0.20, 0.20))]
        vecs = {0: [1.0, 0.0], 1: [1.0, 0.0], 2: [0.8, 0.6], 3: [0.8, 0.6]}
        got = en.link_instances(
            obs, embed_fn=lambda o: np.array(vecs[o["id"]], dtype="float32"))
        self.assertEqual(got, [[0, 1], [2, 3]])

    def test_default_embed_fn_without_images_returns_none(self):
        self.assertIsNone(en._default_reid_embed_fn([{"id": 0, "box": [0, 0, 1, 1]}]))


class TestCorrectInstanceConsistency(unittest.TestCase):
    def _obs_map(self, n):
        obs_by_id = {i: _o(i, i, review=[]) for i in range(n)}
        return obs_by_id

    def test_correct_instance_consistency_merges_minority_to_dominant(self):
        obs_by_id = self._obs_map(4)
        entries = [
            {"name": "扁平包", "members": [0, 1, 2], "cand_members": [[0, 1, 2]]},
            {"name": "长条包", "members": [3], "cand_members": [[3]]},
        ]
        logs = []
        out, reassigned, reviewed = en._correct_instance_consistency(
            entries, obs_by_id, drop_empty=True, on_log=logs.append)
        self.assertEqual(reassigned, 1)
        self.assertEqual(reviewed, 0)
        self.assertEqual([e["name"] for e in out], ["扁平包"])
        self.assertEqual(sorted(out[0]["members"]), [0, 1, 2, 3])
        self.assertEqual(out[0]["cand_members"], [[0, 1, 2], [3]])
        self.assertTrue(any("并入主导类 1 框" in m for m in logs))

    def test_correct_instance_consistency_keeps_different_standard_code_for_review(self):
        obs_by_id = self._obs_map(4)
        for i in (0, 1, 2):
            obs_by_id[i]["unspsc"] = "31171609"
        obs_by_id[3]["unspsc"] = "31163020"
        entries = [
            {"name": "厚壁金属套筒", "members": [0, 1, 2], "cand_members": [[0, 1, 2]]},
            {"name": "法兰联轴器", "members": [3], "cand_members": [[3]]},
        ]
        out, reassigned, reviewed = en._correct_instance_consistency(
            entries, obs_by_id, drop_empty=True)
        self.assertEqual((reassigned, reviewed), (0, 1))
        self.assertEqual([(e["name"], e["members"]) for e in out],
                         [("厚壁金属套筒", [0, 1, 2])])
        self.assertEqual(obs_by_id[3]["standard_issue"], "标准品类冲突")
        self.assertTrue(any("标准品类" in r for r in obs_by_id[3]["review"]))

    def test_correct_instance_consistency_conflict_goes_review(self):
        obs_by_id = self._obs_map(4)
        entries = [
            {"name": "扁平包", "members": [0, 1], "cand_members": [[0, 1]]},
            {"name": "长条包", "members": [2, 3], "cand_members": [[2, 3]]},
        ]
        out, reassigned, reviewed = en._correct_instance_consistency(
            entries, obs_by_id, drop_empty=True)
        self.assertEqual(reassigned, 0)
        self.assertEqual(reviewed, 4)
        self.assertEqual(out, [])
        for i in range(4):
            self.assertTrue(any("跨帧同一实例类别不一致" in r
                                for r in obs_by_id[i]["review"]))

    def test_correct_instance_consistency_ignores_short_instance(self):
        obs_by_id = self._obs_map(2)
        entries = [
            {"name": "扁平包", "members": [0], "cand_members": [[0]]},
            {"name": "长条包", "members": [1], "cand_members": [[1]]},
        ]
        out, reassigned, reviewed = en._correct_instance_consistency(
            entries, obs_by_id, drop_empty=True)
        self.assertEqual(reassigned, 0)
        self.assertEqual(reviewed, 0)
        self.assertEqual(len(out), 2)
        self.assertFalse(obs_by_id[0]["review"])

    def test_correct_instance_consistency_closed_set_keeps_empty_entries(self):
        obs_by_id = self._obs_map(4)
        entries = [
            {"name": "既有类A", "members": [0, 1, 2], "cand_members": [[0, 1, 2]]},
            {"name": "既有类B", "members": [3], "cand_members": [[3]]},
            {"name": "无样本既有类", "members": [], "cand_members": []},
        ]
        out, reassigned, reviewed = en._correct_instance_consistency(
            entries, obs_by_id, drop_empty=False)
        self.assertEqual(reassigned, 1)
        self.assertEqual([e["name"] for e in out], ["既有类A", "既有类B", "无样本既有类"])
        self.assertEqual(out[1]["members"], [])

    def test_correct_instance_consistency_uses_reid_to_bridge_occlusion(self):
        obs_by_id = {
            0: _o(0, 0, review=[]), 1: _o(1, 1, review=[]),
            2: _o(2, 2, review=[]), 3: _o(3, 8, review=[]),
        }
        entries = [
            {"name": "扁平包", "members": [0, 1, 2], "cand_members": [[0, 1, 2]]},
            {"name": "长条包", "members": [3], "cand_members": [[3]]},
        ]
        logs = []
        out, reassigned, reviewed = en._correct_instance_consistency(
            entries, obs_by_id, drop_empty=True, on_log=logs.append,
            embed_fn=lambda o: np.array([1.0, 0.0], dtype="float32"))
        self.assertEqual(reassigned, 1)
        self.assertEqual(reviewed, 0)
        self.assertEqual([e["name"] for e in out], ["扁平包"])
        self.assertEqual(sorted(out[0]["members"]), [0, 1, 2, 3])
        self.assertTrue(any("片段重连" in m for m in logs))

    def test_correct_instance_consistency_ignores_distinct_instances(self):
        obs_by_id = {
            0: _o(0, 0, box=(0.10, 0.10, 0.20, 0.20), review=[]),
            1: _o(1, 1, box=(0.10, 0.10, 0.20, 0.20), review=[]),
            2: _o(2, 0, box=(0.65, 0.65, 0.20, 0.20), review=[]),
            3: _o(3, 1, box=(0.65, 0.65, 0.20, 0.20), review=[]),
        }
        entries = [
            {"name": "扁平包", "members": [0, 1], "cand_members": [[0, 1]]},
            {"name": "长条包", "members": [2, 3], "cand_members": [[2, 3]]},
        ]
        out, reassigned, reviewed = en._correct_instance_consistency(
            entries, obs_by_id, drop_empty=True)
        self.assertEqual((reassigned, reviewed), (0, 0))
        self.assertEqual([e["name"] for e in out], ["扁平包", "长条包"])


if __name__ == "__main__":
    unittest.main(verbosity=2)