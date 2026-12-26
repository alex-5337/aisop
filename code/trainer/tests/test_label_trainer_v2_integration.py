# -*- coding: utf-8 -*-
"""label_trainer 的 v2 接线小测试（不创建 Tk 窗口，不联网）。"""
from __future__ import annotations

import json
import queue
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_TRAINER = Path(__file__).resolve().parent.parent
if str(_TRAINER) not in sys.path:
    sys.path.insert(0, str(_TRAINER))

import label_trainer as lt  # noqa: E402
from ltcore.media import read_label_file  # noqa: E402


class FakeStore:
    def __init__(self):
        self.state = {}
        self.manifest_saved = []
        self.manifest = None

    def get_app_state(self, key):
        return self.state.get(key)

    def set_app_state(self, key, value):
        self.state[key] = value

    def manifest_get(self, pid):
        return self.manifest

    def manifest_save(self, pid, manifest, replace=False):
        self.manifest_saved.append((pid, manifest, replace))
        self.manifest = {"names": list(manifest.get("names") or []), "desc": {}, "meta": {}, "keyframes": []}


class TestLabelTrainerV2Integration(unittest.TestCase):
    def _app(self):
        return lt.App.__new__(lt.App)

    def test_batch_summary_skips_unwritten_frames(self):
        app = mock.Mock()
        app.q = queue.Queue()
        app.dirty = False
        app._apply_v2_batch_result.return_value = 1
        app.q.put(("ai_v2_result", ({"skipped_frames": ["b.png"]}, ["a.png", "b.png"], 1.5)))
        lt.App._poll(app)
        app._auto_save_batch_version.assert_called_once_with(1, 2, False)

    def test_load_manifest_reads_v2_state(self):
        app = self._app()
        app.project_root = Path("abcd1234")
        app.project_store = FakeStore()
        app.llm_cfg = {}
        app.ai_manifest_label = mock.Mock()
        app.project_store.manifest = {"names": ["猫"], "desc": {"猫": "猫"}, "meta": {},
                                     "aliases": {}, "keyframes": []}
        state = {"v2": True, "names": ["猫"], "frames": {"a.png": [["猫", .1, .2, .3, .4]]},
                 "tracks": [], "dictionary": [], "review": [{"track_id": 1, "reasons": ["低置信"]}],
                 "stats": {"classes": 1}}
        app.project_store.state["v2_state_abcd1234"] = json.dumps(state, ensure_ascii=False)
        lt.App._load_manifest(app)
        self.assertTrue(app.ai_manifest["v2"])
        self.assertEqual(app.ai_manifest["frames"], state["frames"])
        self.assertEqual(app.ai_manifest["review"][0]["track_id"], 1)
        txt = app.ai_manifest_label.configure.call_args.kwargs["text"]
        self.assertEqual(txt, "词典: 1 类")

    def test_persist_v2_result_saves_manifest_and_state(self):
        app = self._app()
        app.project_root = Path("abcd1234")
        app.project_store = FakeStore()
        app.llm_cfg = {"model": "fake"}
        app.log = mock.Mock()
        res = {"v2": True, "names": ["猫"], "desc": {"猫": "猫"}, "meta": {},
               "aliases": {}, "frames": {}, "tracks": [], "review": [], "stats": {}}
        lt.App._persist_v2_result(app, res)
        self.assertEqual(len(app.project_store.manifest_saved), 1)
        pid, man, replace = app.project_store.manifest_saved[0]
        self.assertEqual(pid, "abcd1234")
        self.assertTrue(replace)
        self.assertEqual(man["names"], ["猫"])
        saved = json.loads(app.project_store.state["v2_state_abcd1234"])
        self.assertEqual(saved["names"], ["猫"])
        self.assertIn("v2_sig_abcd1234", app.project_store.state)

    def test_apply_v2_batch_result_writes_target_only_and_updates_class_list(self):
        tmp = tempfile.TemporaryDirectory(prefix="ltv2_")
        self.addCleanup(tmp.cleanup)
        td = Path(tmp.name)
        app = self._app()
        app.ai_manifest = None
        app._refresh_manifest_label = mock.Mock()
        app.classes = []
        app.material_descs = {}
        app.material_metas = {}
        app.sel_class = -1
        app.dataset_root = td
        app.project_root = td / "abcd1234"
        app.project_store = FakeStore()
        app.llm_cfg = {"model": "fake"}
        app._persist_v2_result = mock.Mock()
        app.save_classes = mock.Mock()
        app._set_label_cache = mock.Mock()
        app._refresh_counts = mock.Mock()
        app._refresh_classes = mock.Mock()
        app._refresh_list = mock.Mock()
        app._refresh_status = mock.Mock()
        app.log = mock.Mock()
        app.images = []
        app.cur = -1
        app._annot_cache = {}
        app._label_boxes_cache = {}
        app._img_pos = {}
        app._sample_cache = None
        app._ref_sig = None
        app._img_display_name = lambda p: p.name
        app._label_path = lambda p: td / (p.stem + ".txt")
        target = td / "a.png"
        skipped = td / "skipped.png"
        res = {"v2": True, "names": ["猫"], "desc": {"猫": "猫"},
               "skipped_frames": ["skipped.png"],
               "meta": {"猫": {"kind": "猫科"}}, "aliases": {},
               "frames": {"a.png": [["猫", 0.1, 0.2, 0.3, 0.4]], "b.png": [["猫", 0.3, 0.3, 0.2, 0.2]]},
               "tracks": [], "review": [], "stats": {"detect_calls": 2, "classes": 1, "review": 0}}
        n = lt.App._apply_v2_batch_result(app, res, [target, skipped], 1.0)
        self.assertFalse((td / "skipped.txt").exists())
        self.assertEqual(n, 1)
        self.assertEqual(app.classes, ["猫"])
        self.assertEqual(app.material_descs, {"猫": "猫"})
        got = read_label_file(td / "a.txt")
        self.assertEqual(len(got), 1)
        self.assertEqual(got[0][0], 0)
        for a, b in zip(got[0][1:], [0.1, 0.2, 0.3, 0.4]):
            self.assertAlmostEqual(a, b, places=5)
        self.assertFalse((td / "b.txt").exists())  # 非 target 不写
        app._persist_v2_result.assert_called_once_with(res)
        app.save_classes.assert_called_once_with(silent=True)

    def test_apply_v2_batch_result_remaps_old_labels_and_keeps_missing_classes(self):
        tmp = tempfile.TemporaryDirectory(prefix="ltv2b_")
        self.addCleanup(tmp.cleanup)
        td = Path(tmp.name)
        app = self._app()
        app.ai_manifest = None
        app._refresh_manifest_label = mock.Mock()
        app.classes = ["猫", "鸟"]
        app.material_descs = {"猫": "猫", "鸟": "鸟"}
        app.material_metas = {}
        app.sel_class = -1
        app.dataset_root = td
        app.project_root = td / "abcd1234"
        app.project_store = FakeStore()
        app.llm_cfg = {"model": "fake"}
        app._persist_v2_result = mock.Mock()
        app.save_classes = mock.Mock()
        app._refresh_counts = mock.Mock()
        app._refresh_classes = mock.Mock()
        app._refresh_list = mock.Mock()
        app._refresh_status = mock.Mock()
        app.log = mock.Mock()
        app._annot_cache = {}
        app._label_boxes_cache = {}
        app._img_pos = {}
        app._sample_cache = None
        app._ref_sig = None
        app.cur = -1
        app._img_display_name = lambda p: p.name
        app._label_path = lambda p: td / (p.stem + ".txt")
        old_img = td / "old.png"
        new_img = td / "new.png"
        app.images = [old_img, new_img]
        (td / "old.txt").write_text("0 0.1 0.1 0.2 0.2\n1 0.5 0.5 0.2 0.2\n", "utf-8")
        res = {"v2": True, "names": ["猫"], "desc": {"猫": "猫"}, "meta": {},
               "aliases": {}, "frames": {"new.png": [["猫", 0.3, 0.3, 0.2, 0.2]]},
               "tracks": [], "review": [], "stats": {"classes": 1}}
        lt.App._apply_v2_batch_result(app, res, [new_img], 1.0)
        # 既有物料「鸟」保留在原顺序；旧帧「猫」索引随新顺序映射，不丢框
        self.assertEqual(app.classes, ["猫", "鸟"])
        got_old = read_label_file(td / "old.txt")
        self.assertEqual([b[0] for b in got_old], [0, 1])
        got_new = read_label_file(td / "new.txt")
        self.assertEqual(got_new[0][0], 0)

    def test_v2_routing_for_batch_and_single(self):
        app = self._app()
        app._ai_busy = False
        app.images = [object()]
        app.llm_cfg = {"api_key": "x"}
        app.ai_flow_v2 = True
        app._ai_batch_click_v2 = mock.Mock()
        lt.App._ai_batch_click(app)
        app._ai_batch_click_v2.assert_called_once_with()
        app.cur = 0
        app._ai_annotate_current_v2 = mock.Mock()
        lt.App.ai_annotate_current(app)
        app._ai_annotate_current_v2.assert_called_once_with()


if __name__ == "__main__":
    unittest.main(verbosity=2)
