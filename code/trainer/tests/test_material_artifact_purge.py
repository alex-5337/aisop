# -*- coding: utf-8 -*-
"""物料删除/合并后清理派生文件（crops/material_refs/sample_hidden）与 v2 状态。"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_TRAINER = Path(__file__).resolve().parent.parent
if str(_TRAINER) not in sys.path:
    sys.path.insert(0, str(_TRAINER))

import label_trainer as lt  # noqa: E402
from ltcore.db import Database, ProjectStore  # noqa: E402


class TestPurgeMaterialArtifacts(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="ltpurge_")
        self.addCleanup(self.tmp.cleanup)
        base = Path(self.tmp.name)
        self.root = base / "p1"
        (self.root / "crops").mkdir(parents=True)
        (self.root / "material_refs").mkdir(parents=True)
        self.db = Database(base / "t.db")
        self.addCleanup(self.db.close)
        self.store = ProjectStore(self.db)
        self.store.register("p1")
        self.store.save_materials("p1", [("猫", "", {"kind": "盒"}),
                                         ("狗", "", {"kind": "盒"})])
        for name in ("c1.jpg", "c2.jpg", "orphan.jpg"):
            (self.root / "crops" / name).write_bytes(b"x")
        for name in ("猫.jpg", "狗.jpg", "旧类.jpg"):
            (self.root / "material_refs" / name).write_bytes(b"x")
        (self.root / "sample_hidden.json").write_text(
            json.dumps({"猫": ["a"], "狗": ["b"], "旧类": ["c"]}, ensure_ascii=False),
            encoding="utf-8")
        self.state = {
            "v2": True, "names": ["猫", "狗"],
            "desc": {"猫": "x", "狗": "y"},
            "meta": {"猫": {"kind": "盒"}, "狗": {"kind": "盒"}},
            "aliases": {"猫": "猫", "狗": "狗"},
            "refs": {"猫": "material_refs\\猫.jpg", "狗": "material_refs\\狗.jpg"},
            "dictionary": [{"name": "猫"}, {"name": "狗"}],
            "tracks": [
                {"track_id": 1, "class": "猫",
                 "views": [{"frame": "a.jpg", "box": [0, 0, .1, .1], "crop": "crops/c1.jpg"}]},
                {"track_id": 2, "class": "狗",
                 "views": [{"frame": "a.jpg", "box": [.2, .2, .1, .1], "crop": "crops/c2.jpg"}]},
            ],
            "frames": {"a.jpg": [["猫", 0, 0, .1, .1], ["狗", .2, .2, .1, .1]]},
            "review": [
                {"track_id": 1, "kind": "track", "views": [{"crop": "crops/c1.jpg"}]},
                {"track_id": 2, "kind": "track", "views": [{"crop": "crops/c2.jpg"}]},
                {"track_id": None, "kind": "ontology", "name": "猫", "views": []},
                {"track_id": None, "kind": "failed_frame", "frame": "a.jpg", "views": []},
            ],
            "stats": {"classes": 2, "tracks": 2, "review": 4},
            "kinds": ["盒"], "kinds_new": [], "hierarchy": {},
        }
        self.store.set_app_state("v2_state_p1", json.dumps(self.state, ensure_ascii=False))
        self.store.set_app_state("v2_sig_p1", "sig")
        self.app = lt.App.__new__(lt.App)
        self.app.project_root = self.root
        self.app.project_store = self.store
        self.app.classes = ["猫", "狗"]
        self.app.ai_manifest = None
        self.app.log = mock.Mock()

    def test_partial_delete_cleans_artifacts_and_prunes_state(self):
        self.app.classes = ["狗"]
        lt.App._purge_material_artifacts(self.app, ["猫"])
        self.assertEqual(sorted(p.name for p in (self.root / "crops").iterdir()), ["c2.jpg"])
        self.assertEqual([p.name for p in (self.root / "material_refs").iterdir()], ["狗.jpg"])
        hidden = json.loads((self.root / "sample_hidden.json").read_text("utf-8"))
        self.assertEqual(list(hidden), ["狗"])
        st = json.loads(self.store.get_app_state("v2_state_p1"))
        self.assertEqual(st["names"], ["狗"])
        self.assertEqual([t["track_id"] for t in st["tracks"]], [2])
        self.assertEqual([b[0] for b in st["frames"]["a.jpg"]], ["狗"])
        self.assertEqual(set(st["desc"]), {"狗"})
        self.assertEqual(set(st["refs"]), {"狗"})
        self.assertEqual(set(st["aliases"]), {"狗"})
        self.assertEqual([d["name"] for d in st["dictionary"]], ["狗"])
        self.assertEqual([(r.get("kind"), r.get("track_id")) for r in st["review"]],
                         [("track", 2), ("failed_frame", None)])
        self.assertEqual(st["stats"]["classes"], 1)
        self.assertEqual(st["stats"]["tracks"], 1)
        self.assertEqual(st["stats"]["review"], 2)
        self.assertEqual(set(st["hierarchy"]["parent"]), {"狗"})
        self.assertEqual(self.store.get_app_state("v2_sig_p1"), "sig")

    def test_merge_renames_frames_tracks_aliases_and_keeps_views(self):
        self.app.classes = ["狗"]
        lt.App._purge_material_artifacts(self.app, ["猫"], rename={"猫": "狗"})
        self.assertEqual([p.name for p in (self.root / "material_refs").iterdir()], ["狗.jpg"])
        st = json.loads(self.store.get_app_state("v2_state_p1"))
        self.assertEqual(st["names"], ["狗"])
        self.assertEqual([b[0] for b in st["frames"]["a.jpg"]], ["狗", "狗"])
        self.assertEqual([t["class"] for t in st["tracks"]], ["狗", "狗"])
        self.assertEqual(st["aliases"].get("猫"), "狗")
        self.assertEqual(st["aliases"].get("狗"), "狗")
        # 合并来源轨迹的视图仍被保留，crops 两张都引用到
        self.assertEqual(sorted(p.name for p in (self.root / "crops").iterdir()),
                         ["c1.jpg", "c2.jpg"])

    def test_delete_all_clears_state_and_files(self):
        self.app.classes = []
        lt.App._purge_material_artifacts(self.app, ["猫", "狗"])
        self.assertIsNone(self.store.get_app_state("v2_state_p1"))
        self.assertIsNone(self.store.get_app_state("v2_sig_p1"))
        self.assertEqual(list((self.root / "crops").iterdir()), [])
        self.assertEqual(list((self.root / "material_refs").iterdir()), [])
        hidden = json.loads((self.root / "sample_hidden.json").read_text("utf-8"))
        self.assertEqual(hidden, {})


if __name__ == "__main__":
    unittest.main(verbosity=2)
