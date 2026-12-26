# -*- coding: utf-8 -*-
r"""四级命名回归：大类-中类-小类-物料 路径校验/归一、导入导出表、版本元数据、遮挡设置持久化。"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

_TRAINER = Path(__file__).resolve().parent.parent
if str(_TRAINER) not in sys.path:
    sys.path.insert(0, str(_TRAINER))

from ltcore import llm_v2  # noqa: E402
from ltcore.config import DEFAULT_AI_PROMPT, UNLIMITED  # noqa: E402
from ltcore.db import Database, LlmConfigStore, ProjectStore  # noqa: E402
from ltcore.media.materials import read_material_entries, write_material_template  # noqa: E402
from ltcore.projects.versions import ProjectVersionsMixin  # noqa: E402


class TestKindPathNaming(unittest.TestCase):
    def test_normalize_kind_preserves_three_level_path(self):
        # 即使词表里有单段「螺钉」，也不能把完整路径拆回单层
        self.assertEqual(llm_v2.normalize_kind("机械件-紧固件-螺钉", "", ["螺钉", "盒"]),
                         "机械件-紧固件-螺钉")
        self.assertEqual(llm_v2.is_valid_new_kind("机械件-紧固件-螺钉"), True)
        self.assertEqual(llm_v2.normalize_kind("机械件-紧固件", "", ["螺钉"]), "")

    def test_hierarchy_keeps_full_path(self):
        h = llm_v2.build_hierarchy(
            ["十字槽螺钉"],
            {"十字槽螺钉": {"kind": "机械件-紧固件-螺钉"}},
            ["机械件-紧固件-螺钉"])
        self.assertEqual(h["parent"]["十字槽螺钉"], "机械件-紧固件-螺钉")
        self.assertEqual(h["ungrouped"], [])


class TestFourLevelSpreadsheet(unittest.TestCase):
    def test_read_four_level_columns_any_order(self):
        with tempfile.TemporaryDirectory(prefix="fourlvl_") as td:
            p = Path(td) / "m.csv"
            p.write_text(
                "大类,中类,小类,物料,材质,形态,结构,用途,说明（可选）\n"
                "机械件,紧固件,螺钉,十字槽螺钉,33 金属制品|钢,圆柱形,带十字槽,紧固,测试说明\n",
                encoding="utf-8-sig")
            entries = read_material_entries(p)
            self.assertEqual(len(entries), 1)
            name, desc, meta = entries[0]
            self.assertEqual(name, "十字槽螺钉")
            self.assertEqual(desc, "测试说明")
            self.assertEqual(meta["kind"], "机械件-紧固件-螺钉")
            self.assertEqual(meta["material"], "33 金属制品|钢")

    def test_export_template_roundtrip_four_level_and_legacy(self):
        with tempfile.TemporaryDirectory(prefix="fourlvl_") as td:
            p = Path(td) / "out.csv"
            metas = {
                "十字槽螺钉": {"kind": "机械件-紧固件-螺钉", "material": "金属", "form": "圆柱"},
                "旧物料": {"kind": "螺钉", "form": "块状"},
            }
            out = write_material_template(p, ["十字槽螺钉", "旧物料"],
                                          {"十字槽螺钉": "说明1", "旧物料": "说明2"}, metas)
            entries = read_material_entries(out)
            self.assertEqual([e[0] for e in entries], ["十字槽螺钉", "旧物料"])
            self.assertEqual(entries[0][2]["kind"], "机械件-紧固件-螺钉")
            # 旧单段词回填到小类，导入仍保持单段兼容
            self.assertEqual(entries[1][2]["kind"], "螺钉")


class TestVersionMetaAndOcclusion(unittest.TestCase):
    def test_occlusion_mode_persists(self):
        with tempfile.TemporaryDirectory(prefix="occl_") as td:
            db = Database(Path(td) / "t.db")
            store = LlmConfigStore(db)
            cfg = store.load()
            self.assertEqual(cfg["occlusion_mode"], "object")
            store.save(cfg["base_url"], cfg["model"], "k", DEFAULT_AI_PROMPT, 8, 0, True,
                       UNLIMITED, occlusion_mode="frame")
            self.assertEqual(store.load()["occlusion_mode"], "frame")
            store.save(cfg["base_url"], cfg["model"], "k", DEFAULT_AI_PROMPT, 8, 0, True,
                       UNLIMITED)
            self.assertEqual(store.load()["occlusion_mode"], "frame")  # 未传保留原值
            self.assertEqual(store.set_occlusion_mode("keep"), "keep")
            self.assertEqual(store.load()["occlusion_mode"], "keep")
            self.assertEqual(store.set_occlusion_mode("bogus"), "object")
            self.assertEqual(store.load()["occlusion_mode"], "object")
            db.close()

    def test_advanced_params_only_v2_effective_with_notes(self):
        from ltcore.config import TRACK_TUNING_BOUNDS, TRACK_TUNING_DEFAULTS
        from trainer_ui.mixins.ai_settings_mixin import ADVANCED_TRACK_DEFS
        self.assertEqual([d[0] for d in ADVANCED_TRACK_DEFS],
                         ["tracker_score_thr", "emb_rotations"])
        for key, label, tip in ADVANCED_TRACK_DEFS:
            self.assertIn(key, TRACK_TUNING_DEFAULTS)
            self.assertIn(key, TRACK_TUNING_BOUNDS)
            self.assertTrue(label)
            self.assertGreater(len(tip), 15)

    def test_version_snapshot_keeps_material_meta(self):
        with tempfile.TemporaryDirectory(prefix="vermeta_") as td:
            root = Path(td) / "p1"
            root.mkdir()
            db = Database(Path(td) / "t.db")
            store = ProjectStore(db)
            store.register("p1")
            store.save_materials("p1", [("十字槽螺钉", "说明",
                                         {"kind": "机械件-紧固件-螺钉", "material": "金属"})])
            proj = ProjectVersionsMixin()
            proj.store = store
            vid = proj.create_version(root, [], ["十字槽螺钉"], {"十字槽螺钉": "说明"},
                                      "v", metas={"十字槽螺钉": {"kind": "机械件-紧固件-螺钉",
                                                               "material": "金属"}})
            classes, descs, metas = proj.restore_version(root, vid)
            self.assertEqual(classes, ["十字槽螺钉"])
            self.assertEqual(descs["十字槽螺钉"], "说明")
            self.assertEqual(metas["十字槽螺钉"]["kind"], "机械件-紧固件-螺钉")
            self.assertEqual(store.get_materials("p1")[0]["meta"]["kind"], "机械件-紧固件-螺钉")
            db.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
