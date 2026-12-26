# -*- coding: utf-8 -*-
r"""合并物料回归：标签索引整体重映射（后续物料也要改写），合并来源框改归主名而非丢弃。"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

_TRAINER = Path(__file__).resolve().parent.parent
if str(_TRAINER) not in sys.path:
    sys.path.insert(0, str(_TRAINER))

from trainer_ui.mixins.dataset_mixin import DatasetMixin  # noqa: E402
from trainer_ui.mixins.material_crud_mixin import MaterialCrudMixin  # noqa: E402


class _FakeApp:
    merge_classes = MaterialCrudMixin.merge_classes
    _invalidate_label_caches = DatasetMixin._invalidate_label_caches

    def __init__(self, root):
        self.project_root = None
        self.dataset_root = None
        self.dirty = False
        self.classes = ["甲", "乙", "丙"]
        self.material_descs = {"甲": "a", "乙": "b", "丙": "c"}
        self.material_metas = {"甲": {"kind": "类A"}, "乙": {}, "丙": {}}
        self.images = [root / "images" / "f1.jpg", root / "images" / "f2.jpg"]
        self.boxes = [[1, 0.1, 0.1, 0.2, 0.2], [2, 0.5, 0.5, 0.1, 0.1]]
        self._undo = [[[2, 0.3, 0.3, 0.1, 0.1]]]
        self.counts = [0, 0, 0]
        self.sel_class = 0
        self.sel_box = 0
        self.cur = 0
        self._label_boxes_cache = {str(self.images[0]): [[1, 0.1, 0.1, 0.2, 0.2]]}
        self._annot_cache = {str(self.images[0]): True}
        self._sample_cache = {"_key": ("旧",)}
        self._ref_sig = ("旧",)
        self.events = []
        self.sel_for_merge = [0, 1]
        self.merge_target = "甲"

    def _tree_sel_indices(self):
        return list(self.sel_for_merge)

    def _ask_merge_target(self, names):
        return self.merge_target

    def _label_path(self, img):
        return Path(str(img).replace("images", "labels")).with_suffix(".txt")

    def save_classes(self, silent=False):
        self.events.append("save_classes")

    def _load_manifest(self):
        self.events.append("load_manifest")

    def _refresh_counts(self):
        self.events.append("refresh_counts")

    def _refresh_classes(self):
        self.events.append("refresh_classes")

    def _refresh_list(self):
        self.events.append("refresh_list")

    def _redraw(self):
        self.events.append("redraw")

    def _refresh_status(self):
        self.events.append("refresh_status")

    def _prune_unused_kinds(self):
        pass

    def log(self, _msg):
        pass


class TestMergeClassesLabels(unittest.TestCase):
    def test_merge_rewrites_later_class_indices_in_all_label_files(self):
        with tempfile.TemporaryDirectory(prefix="merge_cls_") as td:
            root = Path(td)
            (root / "labels").mkdir()
            (root / "labels" / "f1.txt").write_text(
                "1 0.1 0.1 0.2 0.2\n2 0.5 0.5 0.1 0.1\n", "utf-8")
            # f2 只有被后移的丙（旧索引 2），也必须改写为 1
            (root / "labels" / "f2.txt").write_text("2 0.3 0.3 0.1 0.1\n", "utf-8")
            app = _FakeApp(root)
            app.merge_classes()
            self.assertEqual(app.classes, ["甲", "丙"])
            self.assertEqual((root / "labels" / "f1.txt").read_text("utf-8").splitlines(),
                             ["0 0.1 0.1 0.2 0.2", "1 0.5 0.5 0.1 0.1"])
            self.assertEqual((root / "labels" / "f2.txt").read_text("utf-8").splitlines(),
                             ["1 0.3 0.3 0.1 0.1"])
            self.assertEqual(app.boxes, [[0, 0.1, 0.1, 0.2, 0.2], [1, 0.5, 0.5, 0.1, 0.1]])
            self.assertIsNone(app._sample_cache)
            self.assertIsNone(app._ref_sig)


if __name__ == "__main__":
    unittest.main(verbosity=2)
