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
            # AI 看图模式：默认关键帧，可切全部帧并持久化；非法值回落关键帧
            self.assertEqual(cfg["ai_view_mode"], "keyframes")
            self.assertEqual(store.set_ai_view_mode("all"), "all")
            self.assertEqual(store.load()["ai_view_mode"], "all")
            cfg2 = store.load()
            store.save(cfg2["base_url"], cfg2["model"], "k", DEFAULT_AI_PROMPT, 8, 0, True,
                       UNLIMITED)
            self.assertEqual(store.load()["ai_view_mode"], "all")  # 接口设置保存保留原值
            self.assertEqual(store.set_ai_view_mode("bogus"), "keyframes")
            # v2 四个实际提示词：可保存/读取，未传时保留原值
            store.save(cfg2["base_url"], cfg2["model"], "k", DEFAULT_AI_PROMPT, 8, 0, True,
                       UNLIMITED, v2_detect_prompt="CUSTOM_DETECT",
                       v2_miss_prompt="CUSTOM_MISS", v2_track_name_prompt="CUSTOM_TRACK",
                       v2_kind_merge_prompt="CUSTOM_KIND")
            c3 = store.load()
            self.assertEqual(c3["v2_detect_prompt"], "CUSTOM_DETECT")
            self.assertEqual(c3["v2_miss_prompt"], "CUSTOM_MISS")
            self.assertEqual(c3["v2_track_name_prompt"], "CUSTOM_TRACK")
            self.assertEqual(c3["v2_kind_merge_prompt"], "CUSTOM_KIND")
            store.save(c3["base_url"], c3["model"], "k", DEFAULT_AI_PROMPT, 8, 0, True,
                       UNLIMITED)
            self.assertEqual(store.load()["v2_track_name_prompt"], "CUSTOM_TRACK")
            db.close()

    def test_v2_prompts_seeded_in_database_on_first_load(self):
        from ltcore.llm_v2 import prompts as PR
        with tempfile.TemporaryDirectory(prefix="v2db_") as td:
            db = Database(Path(td) / "t.db")
            store = LlmConfigStore(db)
            cfg = store.load()
            self.assertEqual(cfg["v2_detect_prompt"], PR.DETECT_PROMPT)
            self.assertEqual(cfg["v2_miss_prompt"], PR.DETECT_MISS_PROMPT)
            self.assertEqual(cfg["v2_track_name_prompt"], PR.TRACK_NAME_PROMPT)
            self.assertEqual(cfg["v2_kind_merge_prompt"], PR.KIND_GROUP_MERGE_PROMPT)
            row = db.query_one(
                "SELECT v2_detect_prompt, v2_miss_prompt, v2_track_name_prompt, "
                "v2_kind_merge_prompt FROM llm_config WHERE id=1")
            self.assertTrue(all(str(v or "").strip() for v in row))
            db.close()

    def test_v2_prompt_builders_and_pipeline_use_custom_prompt(self):
        from unittest import mock
        from ltcore.llm_v2 import pipeline as P
        from ltcore.llm_v2 import prompts as PR

        class _Img:
            def save(self, p, **_k):
                from PIL import Image
                Image.new("RGB", (32, 32), (100, 100, 100)).save(p)

        with tempfile.TemporaryDirectory(prefix="v2prompt_") as td:
            root = Path(td)
            img = root / "0.jpg"
            _Img().save(img)
            seen = {}

            def fake_detect(cfg, images, rel, detect_prompt, ask, cache, pid, w, cancel,
                            on_log, progress=None, miss_prompt=None):
                seen["detect"] = detect_prompt
                seen["miss"] = miss_prompt
                return ({p: [] for p in images}, set(), {p: "" for p in images}, 0)

            cfg = {"model": "fake", "v2_detect_prompt": "我的找框词",
                   "v2_miss_prompt": "我的补漏词"}
            with mock.patch.object(P, "detect_frames", side_effect=fake_detect):
                P.annotate_v2_pipeline(cfg, [img], lambda *a, **k: "", project_root=root,
                                       display_name=lambda p: Path(p).name,
                                       on_log=lambda m: None)
        self.assertIn("我的找框词", seen["detect"])
        self.assertEqual(seen["miss"], "我的补漏词")
        self.assertIn("我的轨迹词", PR.build_track_name_prompt(
            2, "轨迹说明", ["已有"], {}, True, ["盒"], base_prompt="我的轨迹词"))
        self.assertIn("我的合并词", PR.build_kind_group_prompt(
            "盒", ["- 类1"], base_prompt="我的合并词"))

    def test_ai_view_mode_all_sends_every_image_not_only_keyframes(self):
        from trainer_ui.mixins.ai_manifest_mixin import AiManifestMixin

        class Fake:
            images = [Path("a.jpg"), Path("b.jpg"), Path("c.jpg")]
            project_root = Path("D:/proj")

            class projects:
                @staticmethod
                def keyframes_for_project(*_a, **_k):
                    return [Path("a.jpg")]

            def _project_id(self):
                return "p"

            _ai_view_mode = AiManifestMixin._ai_view_mode
            _project_keyframes = AiManifestMixin._project_keyframes

        f = Fake()
        f.llm_cfg = {"ai_view_mode": "keyframes"}
        self.assertEqual(f._project_keyframes(), [Path("a.jpg")])
        f.llm_cfg = {"ai_view_mode": "all"}
        self.assertEqual(f._project_keyframes(), f.images)

    def test_dog_breed_kinds_registered_dynamically(self):
        from ltcore.llm_v2 import normalize_kind
        from trainer_ui.mixins.material_io_mixin import MaterialIoMixin

        class FakeStore:
            def __init__(self):
                self.vocab = []

            def kind_vocab(self, _pid):
                return list(self.vocab)

            def kind_vocab_add(self, _pid, name):
                if name in self.vocab:
                    return False
                self.vocab.append(name)
                return True

        class Fake:
            project_root = Path("D:/proj")
            project_store = FakeStore()
            classes = ["金毛寻回犬", "边境牧羊犬", "拉布拉多"]
            material_metas = {
                "金毛寻回犬": {"kind": "寻回犬"},
                "边境牧羊犬": {"kind": "动物-犬类-边境牧羊犬"},
                "拉布拉多": {"kind": "犬种"},
            }

            def _project_id(self):
                return "p"

            _sync_material_kinds_to_vocab = MaterialIoMixin._sync_material_kinds_to_vocab

        f = Fake()
        added = f._sync_material_kinds_to_vocab()
        self.assertEqual(set(added), {"寻回犬", "动物-犬类-边境牧羊犬", "犬种"})
        for name in f.classes:
            self.assertTrue(normalize_kind(f.material_metas[name]["kind"], name,
                                           f.project_store.vocab))

    def test_imported_material_kinds_registered_to_vocab(self):
        from ltcore.llm_v2 import normalize_kind
        from trainer_ui.mixins.material_io_mixin import MaterialIoMixin

        class FakeStore:
            def __init__(self):
                self.vocab = ["工具", "管", "盒"]  # 预设种子，缺少“标准件/成品”等导入词

            def kind_vocab(self, _pid):
                return list(self.vocab)

            def kind_vocab_add(self, _pid, name):
                if name in self.vocab:
                    return False
                self.vocab.append(name)
                return True

        class Fake:
            project_root = Path("D:/diy/aisop/output/projects/p1")
            project_store = FakeStore()
            classes = ["L1", "L2", "L3", "L4", "L5"]
            material_metas = {
                "L1": {"kind": "标准件"},
                "L2": {"kind": "零件"},
                "L3": {"kind": "成品"},
                "L4": {"kind": "标准件"},
                "L5": {"kind": "其他"},
            }

            def _project_id(self):
                return "p1"

            _sync_material_kinds_to_vocab = MaterialIoMixin._sync_material_kinds_to_vocab

        f = Fake()
        added = f._sync_material_kinds_to_vocab()
        self.assertEqual(sorted(added), sorted(["标准件", "零件", "成品"]))
        self.assertNotIn("其他", f.project_store.vocab)
        for n in ("L1", "L2", "L3", "L4"):
            self.assertTrue(normalize_kind(f.material_metas[n]["kind"], n,
                                           f.project_store.vocab))
        # 占位词仍留未定，等待人工/AI 判定
        self.assertEqual(normalize_kind(f.material_metas["L5"]["kind"], "L5",
                                        f.project_store.vocab), "")
        self.assertEqual(self._schema_version(), 26)

    @staticmethod
    def _schema_version():
        import sqlite3
        with tempfile.TemporaryDirectory(prefix="sv_") as td:
            db = Database(Path(td) / "t.db")
            v = db.query_one("PRAGMA user_version")[0]
            db.close()
            return v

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
