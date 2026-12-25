# -*- coding: utf-8 -*-
r"""轨迹播放回归：成员帧去重保序，过滤当前项目不存在的帧。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

_TRAINER = Path(__file__).resolve().parent.parent  # code/trainer
if str(_TRAINER) not in sys.path:
    sys.path.insert(0, str(_TRAINER))

from trainer_ui.mixins.ai_review_mixin import _track_play_frames  # noqa: E402


class TestTrackPlayFrames(unittest.TestCase):
    def test_keeps_member_order_and_dedupes_frames(self):
        members = [{"frame": "video/v1/0003.jpg"}, {"frame": "video/v1/0001.jpg"},
                   {"frame": "video/v1/0003.jpg"}, {"frame": "video/v1/0002.jpg"}]
        fmap = {"video/v1/0001.jpg": Path("a"), "video/v1/0002.jpg": Path("b"),
                "video/v1/0003.jpg": Path("c")}
        self.assertEqual(_track_play_frames(members, fmap),
                         ["video/v1/0003.jpg", "video/v1/0001.jpg", "video/v1/0002.jpg"])

    def test_skips_missing_frames_and_empty_members(self):
        fmap = {"f1": Path("a")}
        self.assertEqual(_track_play_frames(
            [{"frame": "gone"}, {"frame": "f1"}, {"frame": ""}, {}], fmap), ["f1"])
        self.assertEqual(_track_play_frames([], fmap), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
