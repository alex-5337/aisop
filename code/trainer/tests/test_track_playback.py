# -*- coding: utf-8 -*-
r"""图片列表播放回归：所选物料的框高亮提取。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

_TRAINER = Path(__file__).resolve().parent.parent  # code/trainer
if str(_TRAINER) not in sys.path:
    sys.path.insert(0, str(_TRAINER))

from trainer_ui.mixins.library_mixin import _img_play_highlight  # noqa: E402


class TestImgPlayHighlight(unittest.TestCase):
    def test_extract_boxes_of_selected_material(self):
        boxes = [[0, .1, .2, .3, .4], [1, .5, .6, .1, .1], [0, .2, .1, .1, .1]]
        self.assertEqual(_img_play_highlight(boxes, 0),
                         [[.1, .2, .3, .4], [.2, .1, .1, .1]])
        self.assertEqual(_img_play_highlight(boxes, 1), [[.5, .6, .1, .1]])
        self.assertEqual(_img_play_highlight(boxes, None), [])
        self.assertEqual(_img_play_highlight(boxes, 9), [])

    def test_ignores_bad_box_shapes(self):
        self.assertEqual(_img_play_highlight([[0, .1, .2]], 0), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
