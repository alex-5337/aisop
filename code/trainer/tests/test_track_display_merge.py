# -*- coding: utf-8 -*-
r"""轨迹浏览兼容旧状态：同一最终类别的多条轨迹合并展示，成员按帧排序，无类复核轨迹保留。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

_TRAINER = Path(__file__).resolve().parent.parent  # code/trainer
if str(_TRAINER) not in sys.path:
    sys.path.insert(0, str(_TRAINER))

from trainer_ui.mixins.ai_manifest_mixin import _aggregate_manifest_tracks  # noqa: E402


class TestAggregateManifestTracks(unittest.TestCase):
    def test_same_class_tracks_merge_and_members_sort_by_frame(self):
        tracks = [
            {"track_id": 1, "class": "包裹", "members": [
                {"frame": "v/00003.jpg", "box": [0.1, 0.1, 0.2, 0.2]},
                {"frame": "v/00005.jpg", "box": [0.1, 0.1, 0.2, 0.2]}],
             "views": [{"frame": "v/00003.jpg", "box": [0.1, 0.1, 0.2, 0.2]}],
             "review": [], "links": []},
            {"track_id": 2, "class": "包裹", "members": [
                {"frame": "v/00001.jpg", "box": [0.3, 0.3, 0.2, 0.2]},
                {"frame": "v/00002.jpg", "box": [0.3, 0.3, 0.2, 0.2]}],
             "views": [{"frame": "v/00001.jpg", "box": [0.3, 0.3, 0.2, 0.2]},
                       {"frame": "v/00003.jpg", "box": [0.1, 0.1, 0.2, 0.2]}],
             "review": [], "links": []},
            {"track_id": 3, "class": "支架", "members": [
                {"frame": "v/00004.jpg", "box": [0.6, 0.6, 0.2, 0.2]}],
             "views": [], "review": [], "links": []},
            {"track_id": 4, "class": None, "members": [
                {"frame": "v/00006.jpg", "box": [0.7, 0.7, 0.1, 0.1]}],
             "views": [], "review": ["待人工确认"], "links": []},
        ]
        out = _aggregate_manifest_tracks(tracks)
        self.assertEqual([t["track_id"] for t in out], [1, 3, 4])
        pkg = out[0]
        self.assertEqual(pkg["class"], "包裹")
        self.assertEqual([m["frame"] for m in pkg["members"]],
                         ["v/00001.jpg", "v/00002.jpg", "v/00003.jpg", "v/00005.jpg"])
        self.assertEqual([v["frame"] for v in pkg["views"]],
                         ["v/00003.jpg", "v/00001.jpg"])
        self.assertEqual(out[2]["class"], None)
        self.assertEqual(out[2]["review"], ["待人工确认"])
        # 原始输入不被改坏
        self.assertEqual(len(tracks[0]["members"]), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
