# -*- coding: utf-8 -*-
r"""项目品类词表维护（增删改合并）与物料 kind 改归测试。

运行：  D:\app\anaconda\python.exe -m unittest discover -s D:\diy\aisop\code\trainer\tests -p "test_kind_vocab.py" -v
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

_TRAINER = Path(__file__).resolve().parent.parent  # code/trainer
if str(_TRAINER) not in sys.path:
    sys.path.insert(0, str(_TRAINER))

from ltcore.config import ONTOLOGY_KIND_PRESETS  # noqa: E402
from ltcore.db import Database, ProjectStore  # noqa: E402


class TestKindVocab(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Database(Path(self.tmp.name) / "t.db")
        self.store = ProjectStore(self.db)
        self.pid = "p1"
        self.store.register(self.pid)

    def tearDown(self):
        self.db.close()
        self.tmp.cleanup()

    def _kinds(self):
        return {m["name"]: (m.get("meta") or {}).get("kind", "")
                for m in self.store.get_materials(self.pid)}

    def test_presets_have_no_other(self):
        self.assertNotIn("其他", ONTOLOGY_KIND_PRESETS)
        self.assertEqual(self.store.kind_vocab(self.pid), list(ONTOLOGY_KIND_PRESETS))
        self.assertEqual(self.store.kind_vocab(self.pid), list(ONTOLOGY_KIND_PRESETS))

    def test_add_and_dedupe(self):
        self.assertTrue(self.store.kind_vocab_add(self.pid, "伞架"))
        self.assertFalse(self.store.kind_vocab_add(self.pid, "伞架"))
        self.assertFalse(self.store.kind_vocab_add(self.pid, "  "))
        self.assertFalse(self.store.kind_vocab_add(self.pid, "其他"))
        self.assertIn("伞架", self.store.kind_vocab(self.pid))

    def test_add_before_first_read_keeps_presets(self):
        self.store.kind_vocab_add(self.pid, "伞架")
        v = self.store.kind_vocab(self.pid)
        self.assertIn("伞架", v)
        self.assertTrue(set(ONTOLOGY_KIND_PRESETS) <= set(v))

    def test_remove_in_use_requires_migration_target(self):
        self.store.save_materials(self.pid, [("塑料伞架", "", {"kind": "伞架"})])
        self.store.kind_vocab_add(self.pid, "伞架")
        # 没有迁移目标：阻止删除，物料 kind 不变
        self.assertFalse(self.store.kind_vocab_remove(self.pid, "伞架"))
        self.assertIn("伞架", self.store.kind_vocab(self.pid))
        self.assertEqual(self._kinds()["塑料伞架"], "伞架")
        # 明确迁移目标：删除并把在用物料改归目标
        self.assertTrue(self.store.kind_vocab_remove(self.pid, "伞架", migrate_to="盒"))
        self.assertNotIn("伞架", self.store.kind_vocab(self.pid))
        self.assertIn("盒", self.store.kind_vocab(self.pid))
        self.assertEqual(self._kinds()["塑料伞架"], "盒")
        self.assertFalse(self.store.kind_vocab_remove(self.pid, "伞架"))

    def test_remove_unused_directly(self):
        self.store.kind_vocab_add(self.pid, "伞架")
        self.assertTrue(self.store.kind_vocab_remove(self.pid, "伞架"))
        self.assertNotIn("伞架", self.store.kind_vocab(self.pid))

    def test_legacy_other_cleaned_and_cannot_be_removed_or_renamed(self):
        # 模拟历史项目：词表残留「其他」，旧物料 kind=其他
        self.store.kind_vocab(self.pid)
        self.db.execute("INSERT OR IGNORE INTO project_kind_vocab(project_id, name) VALUES(?,?)",
                        (self.pid, "其他"))
        self.store.save_materials(self.pid, [("旧物料", "", {"kind": "其他"}),
                                            ("纸箱", "", {"kind": "箱"})])
        v = self.store.kind_vocab(self.pid)
        self.assertNotIn("其他", v)
        self.assertIn("箱", v)
        self.assertEqual(self._kinds()["旧物料"], "")
        self.assertEqual(self._kinds()["纸箱"], "箱")
        self.assertFalse(self.store.kind_vocab_remove(self.pid, "其他"))
        self.assertFalse(self.store.kind_vocab_rename(self.pid, "其他", "杂项"))
        self.assertNotIn("杂项", self.store.kind_vocab(self.pid))

    def test_rename_reassigns(self):
        self.store.save_materials(self.pid, [("白色泡沫", "", {"kind": "泡沫"})])
        self.assertTrue(self.store.kind_vocab_rename(self.pid, "泡沫", "发泡材"))
        v = self.store.kind_vocab(self.pid)
        self.assertIn("发泡材", v)
        self.assertNotIn("泡沫", v)
        self.assertEqual(self._kinds()["白色泡沫"], "发泡材")
        self.assertFalse(self.store.kind_vocab_rename(self.pid, "泡沫", "再改"))
        self.assertFalse(self.store.kind_vocab_rename(self.pid, "发泡材", "其他"))

    def test_merge_reassigns_and_adds_target(self):
        self.store.save_materials(self.pid, [
            ("塑料盒", "", {"kind": "盒"}), ("瓦楞纸箱", "", {"kind": "箱"}),
            ("方形纸包", "", {"kind": "包"})])
        self.assertTrue(self.store.kind_vocab_merge(self.pid, ["盒", "箱"], "容器"))
        self.assertFalse(self.store.kind_vocab_merge(self.pid, ["包"], "其他"))
        v = self.store.kind_vocab(self.pid)
        self.assertIn("容器", v)
        self.assertNotIn("盒", v)
        self.assertNotIn("箱", v)
        m = self._kinds()
        self.assertEqual(m["塑料盒"], "容器")
        self.assertEqual(m["瓦楞纸箱"], "容器")
        self.assertEqual(m["方形纸包"], "包")
        self.assertFalse(self.store.kind_vocab_merge(self.pid, [], "容器"))

    def test_prune_keeps_only_used_without_other(self):
        self.store.save_materials(self.pid, [("白色泡沫", "", {"kind": "泡沫"})])
        self.store.kind_vocab_add(self.pid, "伞架")
        gone = self.store.kind_vocab_prune(self.pid, {"泡沫"})
        self.assertNotIn("泡沫", gone)
        self.assertIn("伞架", gone)
        self.assertEqual(set(gone), (set(ONTOLOGY_KIND_PRESETS) - {"泡沫"}) | {"伞架"})
        self.assertEqual(self.store.kind_vocab(self.pid), ["泡沫"])
        self.assertEqual(self.store.kind_vocab_prune(self.pid, {"泡沫"}), [])
        # 全部清理后不重新播种预设
        self.store.kind_vocab_prune(self.pid, set())
        self.assertEqual(self.store.kind_vocab(self.pid), [])

    def test_prune_empty_clears_all_and_can_add_again(self):
        self.store.save_materials(self.pid, [])
        gone = self.store.kind_vocab_prune(self.pid, set())
        self.assertEqual(set(gone), set(ONTOLOGY_KIND_PRESETS))
        self.assertEqual(self.store.kind_vocab(self.pid), [])
        self.assertTrue(self.store.kind_vocab_add(self.pid, "盒"))
        self.assertEqual(self.store.kind_vocab(self.pid), ["盒"])

    def test_vocab_isolated_per_project(self):
        self.store.register("p2")
        self.store.kind_vocab_add(self.pid, "伞架")
        self.assertNotIn("伞架", self.store.kind_vocab("p2"))


if __name__ == "__main__":
    unittest.main(verbosity=2)