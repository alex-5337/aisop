# -*- coding: utf-8 -*-
r"""ReAct 主标注回归：工具循环解析/超轮兜底/缓存复用/按名组类不重问命名。"""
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
from ltcore.llm_v2 import react as react_mod  # noqa: E402
from ltcore.llm_v2.classnorm import strip_color_words  # noqa: E402
from ltcore.llm_v2.prompts import build_react_batch_prompt, build_react_prompt  # noqa: E402
from v2_fixtures import _make_image, _patch_llm  # noqa: E402


class _Cache:
    def __init__(self):
        self.store = {}

    def inv_cache_get(self, pid, path, sig):
        row = self.store.get((pid, path))
        if row is None or row[0] != sig:
            return None
        return ([], {}, row[1])

    def inv_cache_put(self, pid, path, sig, names, desc, meta=None):
        self.store[(pid, path)] = (sig, meta)

    def kind_vocab_add(self, pid, kind):
        pass


class TestReactFrame(unittest.TestCase):
    def test_zoom_then_done_returns_named_boxes_without_thinking(self):
        tmp = tempfile.TemporaryDirectory(prefix="llmv2_react_")
        self.addCleanup(tmp.cleanup)
        p = _make_image(Path(tmp.name) / "t.png", seed=1, size=256)
        seen = []

        def chat(cfg, msgs, timeout=90, temperature=None):
            seen.append(cfg)
            if len(seen) == 1:
                return '{"tool":"zoom","box":[100,100,400,400]}'
            return ('{"tool":"done","objects":[{"box":[0.1,0.1,0.2,0.2],'
                    '"name":"测试纸包","kind":"包"}]}')

        with mock.patch.object(react_mod, "llm_chat", chat):
            objs = react_mod.react_annotate_frame({"model": "m"}, p, "prompt")
        self.assertEqual(len(objs), 1)
        self.assertEqual(objs[0]["name"], "测试纸包")
        self.assertEqual(objs[0]["meta"]["kind"], "包")
        for a, b in zip(objs[0]["box"], [0.1, 0.1, 0.2, 0.2]):
            self.assertAlmostEqual(a, b)
        self.assertTrue(all(c.get("enable_thinking") is False for c in seen))
        self.assertEqual(len(seen), 2)

    def test_exhausted_turns_returns_none(self):
        tmp = tempfile.TemporaryDirectory(prefix="llmv2_react2_")
        self.addCleanup(tmp.cleanup)
        p = _make_image(Path(tmp.name) / "t.png", seed=2, size=256)
        with mock.patch.object(react_mod, "llm_chat",
                               lambda *a, **k: '{"tool":"zoom","box":[0,0,1,1]}'):
            self.assertIsNone(react_mod.react_annotate_frame({"model": "m"}, p, "p"))

    def test_failed_frame_kept_as_empty_dets(self):
        # 失败帧必须以空框列表留在 dets，否则下游切图/观测构建按帧取键会 KeyError
        tmp = tempfile.TemporaryDirectory(prefix="llmv2_reactfail_")
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        frames = [_make_image(root / ("f%d.png" % i), seed=i, size=128) for i in range(2)]
        rel = {p: p.name for p in frames}

        def fake_frame(cfg, path, prompt):
            return None if path == frames[0] else []

        with mock.patch.object(react_mod, "react_annotate_frame", fake_frame):
            dets, failed, n = react_mod.react_frames({"model": "m"}, frames, rel, "p",
                                                     None, None, 2, None, None, {})
        self.assertEqual(n, 2)
        self.assertEqual(failed, {frames[0]})
        self.assertEqual(dets[frames[0]], [])
        self.assertEqual(dets[frames[1]], [])

    def test_retry_once_after_failure_recovers_frame(self):
        tmp = tempfile.TemporaryDirectory(prefix="llmv2_reactretry_")
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        frames = [_make_image(root / ("f%d.png" % i), seed=i, size=128) for i in range(2)]
        rel = {p: p.name for p in frames}
        calls = {"n": 0}
        ok = [{"box": [0.1, 0.1, 0.2, 0.2], "name": "测试纸包", "meta": {"kind": "包"}}]

        def flaky(cfg, path, prompt):
            if path == frames[0] and calls["n"] == 0:
                calls["n"] += 1
                return None
            return ok

        with mock.patch.object(react_mod, "react_annotate_frame", flaky):
            dets, failed, n = react_mod.react_frames({"model": "m"}, frames, rel, "p",
                                                     None, None, 2, None, None, {})
        self.assertEqual(n, 2)
        self.assertEqual(failed, set())
        self.assertEqual(dets[frames[0]], ok)
        self.assertEqual(calls["n"], 1)

    def test_retry_once_after_exception_recovers_frame(self):
        tmp = tempfile.TemporaryDirectory(prefix="llmv2_reactexc_")
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        frames = [_make_image(root / "f.png", seed=1, size=128)]
        rel = {p: p.name for p in frames}
        state = {"n": 0}
        ok = [{"box": [0.2, 0.2, 0.1, 0.1], "name": "测试纸包", "meta": {"kind": "包"}}]

        def boom_once(cfg, path, prompt):
            state["n"] += 1
            if state["n"] == 1:
                raise RuntimeError("HTTP timeout")
            return ok

        with mock.patch.object(react_mod, "react_annotate_frame", boom_once):
            dets, failed, n = react_mod.react_frames({"model": "m"}, frames, rel, "p",
                                                     None, None, 1, None, None, {})
        self.assertEqual(failed, set())
        self.assertEqual(dets[frames[0]], ok)
        self.assertEqual(state["n"], 2)

    def test_cache_second_run_no_chat(self):
        tmp = tempfile.TemporaryDirectory(prefix="llmv2_react3_")
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        frames = [_make_image(root / ("f%d.png" % i), seed=i, size=128) for i in range(2)]
        rel = {p: p.name for p in frames}
        cache = _Cache()
        done = ('{"tool":"done","objects":[{"box":[0.1,0.1,0.2,0.2],'
                '"name":"测试纸包","kind":"包"}]}')
        with mock.patch.object(react_mod, "llm_chat", lambda *a, **k: done):
            d1, f1, n1 = react_mod.react_frames({"model": "m"}, frames, rel, "p",
                                                cache, 1, 2, None, None, {})
        self.assertEqual(n1, 2)
        self.assertFalse(f1)

        def boom(*a, **k):
            raise AssertionError("缓存命中不应再调用")

        with mock.patch.object(react_mod, "llm_chat", boom):
            d2, f2, n2 = react_mod.react_frames({"model": "m"}, frames, rel, "p",
                                                cache, 1, 2, None, None, {})
        self.assertEqual(n2, 0)
        self.assertEqual(d1, d2)


class TestReactBatch(unittest.TestCase):
    def test_batch_parses_each_frame_and_reuses_cache(self):
        tmp = tempfile.TemporaryDirectory(prefix="llmv2_batch_")
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        frames = [_make_image(root / ("f%d.png" % i), seed=i, size=128) for i in range(2)]
        rel = {p: p.name for p in frames}
        cache = _Cache()
        reply = ('{"frames":[{"frame":1,"objects":[{"box":[0.1,0.1,0.2,0.2],'
                 '"name":"测试纸包","kind":"包"}]},{"frame":2,"objects":[{"box":[0.5,0.5,0.2,0.2],'
                 '"name":"测试纸包","kind":"包"}]}]}')

        def chat(cfg, msgs, timeout=90, temperature=None):
            self.assertEqual(len(msgs[0]["content"]), 3)  # 2 图 + 1 文本
            return reply

        with mock.patch.object(react_mod, "llm_chat", chat):
            d1, f1, n1 = react_mod.react_frames_batch(
                {"model": "m"}, frames, rel, lambda n: "批量提示%d" % n,
                cache, 1, 2, None, None, {})
        self.assertEqual(n1, 2)
        self.assertFalse(f1)
        self.assertEqual(d1[frames[0]][0]["name"], "测试纸包")
        self.assertEqual(len(d1[frames[1]]), 1)

        def boom(*a, **k):
            raise AssertionError("缓存命中不应再调用")

        with mock.patch.object(react_mod, "llm_chat", boom):
            d2, f2, n2 = react_mod.react_frames_batch(
                {"model": "m"}, frames, rel, lambda n: "批量提示%d" % n,
                cache, 1, 2, None, None, {})
        self.assertEqual(n2, 0)
        self.assertEqual(d1, d2)

    def test_batch_all_failed_marks_frames(self):
        tmp = tempfile.TemporaryDirectory(prefix="llmv2_batchf_")
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        frames = [_make_image(root / ("f%d.png" % i), seed=i, size=64) for i in range(2)]
        rel = {p: p.name for p in frames}
        with mock.patch.object(react_mod, "llm_chat",
                               lambda *a, **k: '{"frames":[]}' ):
            dets, failed, n = react_mod.react_frames_batch(
                {"model": "m"}, frames, rel, lambda n: "P", None, None, 2,
                None, None, {})
        self.assertEqual(failed, set(frames))
        self.assertEqual(n, 2)
        self.assertEqual(dets[frames[0]], [])

    def test_batch_prompt_has_frame_count_vocab_and_anchor(self):
        p = build_react_batch_prompt("只标注目标物料", 8, kinds=["支架"],
                                     existing_classes=["叉号标签纸包"])
        for s in ("8 张图", "只标注目标物料", "支架", "叉号标签纸包", "同一类在所有帧必须同名"):
            self.assertIn(s, p)


class TestRawFrameEncoding(unittest.TestCase):
    def test_image_data_url_keeps_original_resolution_when_max_side_zero(self):
        from ltcore.llm import image_data_url
        tmp = tempfile.TemporaryDirectory(prefix="llmv2_raw_")
        self.addCleanup(tmp.cleanup)
        p = _make_image(Path(tmp.name) / "big.png", seed=3, size=320)
        from PIL import Image
        im = Image.open(p).convert("RGB")
        url, size = image_data_url(im, max_side=0, quality=95)
        self.assertEqual(size, (320, 320))
        self.assertTrue(url.startswith("data:image/jpeg;base64,"))
        _, small = image_data_url(im, max_side=128)
        self.assertEqual(max(small), 128)


class TestColorNorm(unittest.TestCase):
    def test_strip_color_words(self):
        cases = {"黑色塑料支架": "塑料支架", "带U标识白色塑料件": "带U标识塑料件",
                 "左向白色塑料支架": "左向塑料支架", "米色布袋": "布袋",
                 "胶带纸包": "胶带纸包", "黑色": "黑色", "": ""}
        for raw, want in cases.items():
            self.assertEqual(strip_color_words(raw), want, raw)


class TestReactPrompt(unittest.TestCase):
    def test_prompt_carries_vocab_existing_names_and_naming_rules(self):
        p = build_react_prompt("只标注包装物与零部件", 6,
                               kinds=["自定义品类"], existing_classes=["叉号标签包", "带U标识支架"])
        for s in ("只标注包装物与零部件", "自定义品类", "叉号标签包", "带U标识支架",
                  "同类必须同名", "宁缺毋滥", "最多 6 轮工具", "包装物"):
            self.assertIn(s, p)

    def test_prompt_without_existing_has_no_anchor_line(self):
        p = build_react_prompt(None, 4, kinds=["自定义品类"])
        self.assertNotIn("【已有类别】", p)
        self.assertIn("最多 4 轮工具", p)
        self.assertIn("自定义品类", p)


class TestReactPipeline(unittest.TestCase):
    def test_default_mode_is_track(self):
        tmp = tempfile.TemporaryDirectory(prefix="llmv2_defaultmode_")
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        frames = [_make_image(root / ("f%d.png" % i), seed=i, size=128) for i in range(1)]
        seen = {}

        def fake_detect(cfg, images, rel, prompt, *a, **k):
            seen["detect"] = prompt
            return {p: [] for p in images}, set(), {}, len(images)

        def fake_react(*a, **k):
            raise AssertionError("默认模式不应走 react_frames")

        def fake_llm(cfg, prompt, images, timeout=120, temperature=None):
            raise AssertionError("空框不应触发的调用: %s" % prompt[:40])

        with _patch_llm(fake_llm), mock.patch.object(pipeline_mod, "detect_frames", fake_detect), \
                mock.patch.object(pipeline_mod, "react_frames", fake_react):
            res = annotate_v2({"model": "fake", "workers": 1},
                              frames, project_root=root, auto_add=True, workers=1)
        self.assertIn("detect", seen)
        self.assertEqual(res["stats"].get("detect_calls"), 1)

    def test_pipeline_passes_kind_vocab_and_existing_names_to_prompt(self):
        tmp = tempfile.TemporaryDirectory(prefix="llmv2_reactanchor_")
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        frames = [_make_image(root / ("f%d.png" % i), seed=i, size=128) for i in range(1)]
        seen = {}

        def fake_react(cfg, images, rel, prompt, *a, **k):
            seen["prompt"] = prompt
            return {p: [] for p in images}, set(), len(images)

        def fake_llm(cfg, prompt, images, timeout=120, temperature=None):
            raise AssertionError("空框不应触发的调用: %s" % prompt[:40])

        with _patch_llm(fake_llm), mock.patch.object(pipeline_mod, "react_frames", fake_react):
            annotate_v2({"model": "fake", "workers": 1, "annotate_mode": "react",
                         "video_inventory": False, "react_batch": False},
                        frames, project_root=root, auto_add=True, workers=1,
                        kinds=["自定义品类"], existing_classes=["叉号标签包"],
                        existing_desc={}, existing_meta={})
        self.assertIn("自定义品类", seen["prompt"])
        self.assertIn("叉号标签包", seen["prompt"])

    def test_react_name_color_words_merged_into_one_class(self):
        tmp = tempfile.TemporaryDirectory(prefix="llmv2_reactcolor_")
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        frames = [_make_image(root / ("f%d.png" % i), seed=i, size=256) for i in range(2)]
        objs = {
            frames[0]: [{"box": [0.1, 0.1, 0.2, 0.2], "confidence": "high",
                         "name": "黑色塑料支架", "meta": {"kind": "支架"}}],
            frames[1]: [{"box": [0.1, 0.1, 0.2, 0.2], "confidence": "high",
                         "name": "白色塑料支架", "meta": {"kind": "支架"}}],
        }

        def fake_react(cfg, images, rel, prompt, *a, **k):
            return {p: list(objs[p]) for p in images}, set(), len(images)

        def fake(cfg, prompt, images, timeout=120, temperature=None):
            if "物料归类裁决员" in prompt:
                return {"action": "keep"}
            if "候选物料类" in prompt:
                return {"groups": []}
            raise AssertionError("不应发生的调用: %s" % prompt[:60])

        with _patch_llm(fake), mock.patch.object(pipeline_mod, "react_frames", fake_react):
            res = annotate_v2({"model": "fake", "workers": 2, "annotate_mode": "react",
                               "video_inventory": False, "react_batch": False},
                              frames, project_root=root, auto_add=True, workers=2)
        self.assertEqual(res["names"], ["塑料支架"])
        cs = [it[0] for v in res["frames"].values() for it in v]
        self.assertEqual(cs, ["塑料支架", "塑料支架"])

    def test_react_mode_groups_names_without_track_naming(self):
        tmp = tempfile.TemporaryDirectory(prefix="llmv2_reactpipe_")
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        frames = [_make_image(root / ("f%d.png" % i), seed=i, size=256) for i in range(2)]
        done = ('{"tool":"done","objects":[{"box":[0.1,0.1,0.2,0.2],'
                '"name":"测试纸包","kind":"包"}]}')

        def fake(cfg, prompt, images, timeout=120, temperature=None):
            if "物料归类裁决员" in prompt:
                return {"action": "keep"}
            if "候选物料类" in prompt:
                return {"groups": []}
            raise AssertionError("不应发生的调用: %s" % prompt[:60])

        with _patch_llm(fake), mock.patch.object(react_mod, "llm_chat",
                                                lambda *a, **k: done):
            res = annotate_v2({"model": "fake", "workers": 2, "annotate_mode": "react",
                               "video_inventory": False, "react_batch": False},
                              frames, project_root=root, auto_add=True, workers=2)
        self.assertEqual(res["names"], ["测试纸包"])
        self.assertEqual(sum(len(v) for v in res["frames"].values()), 2)
        self.assertEqual(res["stats"]["detect_calls"], 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
