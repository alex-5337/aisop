# -*- coding: utf-8 -*-
r"""物料拖拽排序测试：标签重写后旧标注缓存必须失效，且 v2 状态按物料集合匹配仍可加载。"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_TRAINER = Path(__file__).resolve().parent.parent  # code/trainer
if str(_TRAINER) not in sys.path:
    sys.path.insert(0, str(_TRAINER))

import label_trainer as lt  # noqa: E402
from trainer_ui.mixins.dataset_mixin import DatasetMixin  # noqa: E402
from trainer_ui.mixins.material_tree_mixin import MaterialTreeMixin  # noqa: E402


class _FakeApp:
    reorder_classes = MaterialTreeMixin.reorder_classes
    _invalidate_label_caches = DatasetMixin._invalidate_label_caches

    def __init__(self, root):
        self.project_root = root
        self.dataset_root = root
        self.dirty = False
        self.classes = ["甲", "乙", "丙"]
        self.material_descs = {"甲": "a", "乙": "b", "丙": "c"}
        self.material_metas = {"甲": {"kind": "类A"}, "乙": {}, "丙": {}}
        self.images = [root / "images" / "f1.jpg", root / "images" / "f2.jpg"]
        self.boxes = [[0, 0.1, 0.1, 0.2, 0.2]]
        self._undo = [[[1, 0.3, 0.3, 0.1, 0.1]]]
        self.counts = [0, 0, 0]
        self.sel_class = 0
        self.sel_box = -1
        self._label_boxes_cache = {str(self.images[0]): [[0, 0.1, 0.1, 0.2, 0.2]]}
        self._annot_cache = {str(self.images[0]): True}
        self._img_pos = {}
        self._sample_cache = {"_key": ("旧",)}
        self._ref_sig = ("旧",)
        self.events = []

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

    def _redraw(self):
        self.events.append("redraw")

    def _refresh_status(self):
        self.events.append("refresh_status")

    def log(self, _msg):
        pass


class TestMaterialReorder(unittest.TestCase):
    def test_reorder_rewrites_labels_and_clears_stale_caches(self):
        with tempfile.TemporaryDirectory(prefix="reorder_") as td:
            root = Path(td)
            (root / "labels").mkdir()
            (root / "labels" / "f1.txt").write_text("0 0.1 0.1 0.2 0.2\n2 0.5 0.5 0.1 0.1\n",
                                                    "utf-8")
            app = _FakeApp(root)
            # 新顺序（新位置→旧索引）：丙、甲、乙
            self.assertTrue(app.reorder_classes([2, 0, 1], select_old=0))
            self.assertEqual(app.classes, ["丙", "甲", "乙"])
            self.assertEqual(app.sel_class, 1)
            self.assertEqual(app._label_boxes_cache, {})
            self.assertIsNone(app._sample_cache)
            self.assertIsNone(app._ref_sig)
            # 文件里的旧索引已按 0→1、2→0 重写
            lines = (root / "labels" / "f1.txt").read_text("utf-8").splitlines()
            self.assertTrue(lines[0].startswith("1 "))
            self.assertTrue(lines[1].startswith("0 "))
            # 必须先保存清单/重新加载状态，再刷新界面，顺序不能反
            self.assertEqual(app.events, ["save_classes", "load_manifest", "refresh_counts",
                                          "refresh_classes", "redraw", "refresh_status"])
            self.assertEqual(app.boxes[0][0], 1)
            self.assertEqual(app._undo[0][0][0], 2)


class TestManifestLoadAfterReorder(unittest.TestCase):
    def test_load_manifest_attaches_v2_state_when_material_order_changed(self):
        app = lt.App.__new__(lt.App)
        app.project_root = Path("abcd1234")
        store = mock.Mock()
        state = {"v2": True, "names": ["猫", "狗"],
                 "frames": {"a.png": [["狗", .1, .2, .3, .4]]},
                 "tracks": [{"track_id": 1, "class": "狗", "views": []}],
                 "refs": {"狗": "material_refs/狗.jpg"}, "stats": {}}
        store.get_app_state.side_effect = lambda k: (
            json.dumps(state, ensure_ascii=False) if k == "v2_state_abcd1234" else None)
        app.project_store = store
        app.llm_cfg = {}
        app.ai_manifest_label = mock.Mock()
        store.manifest_get.return_value = {"names": ["狗", "猫"], "desc": {}, "meta": {},
                                          "aliases": {}, "keyframes": []}
        lt.App._load_manifest(app)
        self.assertTrue(app.ai_manifest.get("v2"))
        self.assertEqual(app.ai_manifest["names"], ["狗", "猫"])  # 清单顺序为准
        self.assertEqual(app.ai_manifest["frames"], state["frames"])
        self.assertEqual(app.ai_manifest["refs"], state["refs"])

    def test_old_v2_tracks_without_group_version_fall_back_to_label_samples(self):
        from trainer_ui.mixins.reference_mixin import ReferenceMixin
        with tempfile.TemporaryDirectory(prefix="samples_") as td:
            root = Path(td)
            crop = root / "crops" / "t.jpg"
            crop.parent.mkdir()
            from PIL import Image
            Image.new("RGB", (8, 8), (1, 2, 3)).save(crop)

            class Fake:
                project_root = root
                classes = ["甲"]
                images = []
                _collect_material_samples = ReferenceMixin._collect_material_samples

                def _label_boxes(self, _p):
                    return []

                def _img_display_name(self, p):
                    return str(p)

                def _class_ref_path(self, _name):
                    return None

            f = Fake()
            f.ai_manifest = {"tracks": [{"class": "甲", "views": [
                {"frame": "x.jpg", "box": [.1, .1, .2, .2], "crop": "crops/t.jpg"}]}]}
            # 旧状态没有 track_group_v：不信任混组 tracks，退回按标注（这里无框）→ 空
            self.assertEqual(f._collect_material_samples("甲"), [])
            f.ai_manifest["track_group_v"] = 2
            got = f._collect_material_samples("甲")
            self.assertEqual(len(got), 1)
            self.assertEqual(got[0]["path"], "crops/t.jpg")


if __name__ == "__main__":
    unittest.main(verbosity=2)