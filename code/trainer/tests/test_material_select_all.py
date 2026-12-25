# -*- coding: utf-8 -*-
r"""物料列表 Ctrl+A 全选回归：选中全部物料叶节点、不选品类分组节点。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

_TRAINER = Path(__file__).resolve().parent.parent  # code/trainer
if str(_TRAINER) not in sys.path:
    sys.path.insert(0, str(_TRAINER))

from trainer_ui.mixins.material_tree_mixin import MaterialTreeMixin  # noqa: E402


class _FakeTree:
    def __init__(self, children):
        self._children = children
        self.selected = []
        self.seen = None

    def get_children(self, node=None):
        if node is None:
            return tuple(self._children.keys())
        return tuple(self._children.get(node, ()))

    def selection(self):
        return tuple(self.selected)

    def selection_set(self, items):
        self.selected = list(items)

    def see(self, item):
        self.seen = item


class _FakeApp(MaterialTreeMixin):
    def __init__(self, tree, classes):
        self.class_tree = tree
        self.classes = classes
        self.sel_class = -1
        self.refreshed = 0

    def _refresh_class_ref(self):
        self.refreshed += 1


class TestMaterialSelectAll(unittest.TestCase):
    def test_ctrl_a_selects_all_material_leaves(self):
        tree = _FakeTree({"kind:包": ("0", "2"), "kind:支架": ("1",)})
        app = _FakeApp(tree, ["纸包", "支架", "盒子"])
        ret = app._on_class_ctrl_a(None)
        self.assertEqual(ret, "break")
        self.assertEqual(tree.selection(), ("0", "2", "1"))
        self.assertEqual(app.sel_class, 0)  # 排序后的第一个物料索引
        self.assertEqual(tree.seen, "0")
        self.assertGreaterEqual(app.refreshed, 1)
        sel = app._tree_sel_indices()
        self.assertEqual(sel, [0, 1, 2])

    def test_ctrl_a_with_empty_list_is_noop(self):
        tree = _FakeTree({})
        app = _FakeApp(tree, [])
        self.assertEqual(app._on_class_ctrl_a(None), "break")
        self.assertEqual(tree.selection(), ())


if __name__ == "__main__":
    unittest.main()
