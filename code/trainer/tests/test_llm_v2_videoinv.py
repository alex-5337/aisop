# -*- coding: utf-8 -*-
r"""整段视频直发盘点回归：采样覆盖/解析去重/缓存复用/失败不阻断/注入 ReAct 锚定。"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_TRAINER = Path(__file__).resolve().parent.parent  # code/trainer
if str(_TRAINER) not in sys.path:
    sys.path.insert(0, str(_TRAINER))

from ltcore.llm_v2 import annotate_v2  # noqa: E402
from ltcore.llm_v2 import pipeline as pipeline_mod  # noqa: E402
from ltcore.llm_v2 import videoinv as vi_mod  # noqa: E402
from v2_fixtures import _make_image, _patch_llm  # noqa: E402


class _Cache:
    def __init__(self):
        self.store = {}
        self.puts = 0

    def inv_cache_get(self, pid, path, sig):
        row = self.store.get((pid, path))
        if row is None or row[0] != sig:
            return None
        return ([], {}, row[1])

    def inv_cache_put(self, pid, path, sig, names, desc, meta=None):
        self.puts += 1
        self.store[(pid, path)] = (sig, meta)

    def kind_vocab_add(self, pid, kind):
        pass


class TestVideoInventory(unittest.TestCase):
    def test_pick_frames_evenly_covers_whole_video(self):
        imgs = ["f%02d" % i for i in range(83)]
        sel = vi_mod.pick_inventory_frames(imgs, limit=16)
        self.assertEqual(len(sel), 16)
        self.assertEqual(len(set(sel)), 16)
        self.assertTrue(sel[0].startswith("f0"))
        self.assertTrue(int(sel[-1][1:]) >= 70)
        self.assertEqual(vi_mod.pick_inventory_frames(imgs[:5], limit=16), imgs[:5])

    def test_parse_materials_dedupes_and_strips_color(self):
        obj = {"materials": [
            {"name": "黑色塑料支架", "kind": "支架", "desc": "d", "aliases": ["支架件"]},
            {"name": "塑料支架", "kind": "支架", "desc": "dup"},
            {"name": "", "kind": "支架"},
            "bad",
        ]}
        mats = vi_mod._parse_materials(obj)
        self.assertEqual([m["name"] for m in mats], ["塑料支架"])
        self.assertEqual(mats[0]["kind"], "支架")
        self.assertEqual(mats[0]["aliases"], ["支架件"])
        self.assertEqual(vi_mod._parse_materials({"materials": None}), [])

    def test_cache_second_call_skips_ask_json(self):
        tmp = tempfile.TemporaryDirectory(prefix="vinv_cache_")
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        frames = [_make_image(root / ("f%d.png" % i), seed=i, size=128) for i in range(4)]
        cache = _Cache()
        asks = {"n": 0}

        def ask(cfg, prompt, images, timeout=120, temperature=None):
            asks["n"] += 1
            self.assertIn("下面是同一段视频", prompt)
            self.assertEqual(len(images), 4)
            return {"materials": [{"name": "叉号标签纸包", "kind": "包", "desc": "纸包"}]}

        inv1, cached1 = vi_mod.video_inventory(
            {"model": "m"}, frames, "只标注目标物料", ["包"], ask, cache, "pid1",
            on_log=None, progress={})
        self.assertFalse(cached1)
        self.assertEqual(len(inv1["materials"]), 1)

        def boom(*a, **k):
            raise AssertionError("缓存命中不应再调用")

        inv2, cached2 = vi_mod.video_inventory(
            {"model": "m"}, frames, "只标注目标物料", ["包"], boom, cache, "pid1",
            on_log=None, progress={})
        self.assertTrue(cached2)
        self.assertEqual(inv2["materials"], inv1["materials"])
        self.assertEqual(asks["n"], 1)

    def test_failure_returns_empty_and_does_not_raise(self):
        tmp = tempfile.TemporaryDirectory(prefix="vinv_fail_")
        self.addCleanup(tmp.cleanup)
        frames = [_make_image(Path(tmp.name) / "f.png", seed=1, size=64)]

        def bad(cfg, prompt, images, timeout=120, temperature=None):
            raise RuntimeError("HTTP 500")

        inv, cached = vi_mod.video_inventory(
            {"model": "m"}, frames, "", [], bad, None, None, on_log=None, progress={})
        self.assertEqual(inv, {"materials": []})
        self.assertFalse(cached)


class TestInventoryAnchorPipeline(unittest.TestCase):
    def test_inventory_names_injected_into_react_prompt_and_result(self):
        tmp = tempfile.TemporaryDirectory(prefix="vinv_pipe_")
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        frames = [_make_image(root / "f.png", seed=1, size=128)]
        seen = {}

        def fake_inv(cfg, images, scope_note, kinds, ask_json, cache, pid,
                     on_log=None, progress=None):
            return {"materials": [{"name": "带U标识塑料支架", "kind": "支架",
                                   "desc": "U 标支架"}]}, False

        def fake_react(cfg, images, rel, prompt, *a, **k):
            seen["prompt"] = prompt
            return {p: [] for p in images}, set(), len(images)

        def fake_llm(cfg, prompt, images, timeout=120, temperature=None):
            raise AssertionError("空框不应触发的调用: %s" % prompt[:40])

        with _patch_llm(fake_llm), \
                mock.patch.object(pipeline_mod, "video_inventory", fake_inv), \
                mock.patch.object(pipeline_mod, "react_frames", fake_react):
            res = annotate_v2({"model": "fake", "workers": 1, "annotate_mode": "react",
                               "video_inventory": True, "react_batch": False},
                              frames, project_root=root, auto_add=True, workers=1)
        self.assertIn("带U标识塑料支架", seen["prompt"])
        self.assertEqual(res["stats"]["video_inventory_classes"], 1)
        self.assertEqual(res["video_inventory"][0]["name"], "带U标识塑料支架")


if __name__ == "__main__":
    unittest.main(verbosity=2)
