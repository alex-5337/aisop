# -*- coding: utf-8 -*-
r"""llm_v2 词典与 LLM 调用测试：词典构建、闭集分类与 JSON 重试/内容审核重试（不联网）。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

_TRAINER = Path(__file__).resolve().parent.parent  # code/trainer
if str(_TRAINER) not in sys.path:
    sys.path.insert(0, str(_TRAINER))

from ltcore import llm_v2  # noqa: E402
from ltcore.llm_v2 import build_dictionary  # noqa: E402
from v2_fixtures import _patch_llm  # noqa: E402


class TestBuildDictionary(unittest.TestCase):
    def test_auto_add_false_returns_existing_only(self):
        called = []
        def fake(*a, **k):
            called.append(1); return {"classes": []}
        with _patch_llm(fake):
            names, desc, meta, aliases, defs = build_dictionary(
                {"model": "fake"},
                candidates=[{"name": "候选甲", "desc": "d"}, {"name": "候选乙"}],
                existing_names=["已有1", "已有2"], existing_desc={"已有1": "定义1"},
                existing_meta={"已有2": {"material": "钢"}}, auto_add=False)
        self.assertEqual(called, [])
        self.assertEqual(names, ["已有1", "已有2"])
        self.assertEqual(desc["已有1"], "定义1")

    def test_auto_add_true_merges_and_keeps_existing_first(self):
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            return {"classes": [
                {"name": "不锈钢水杯", "definition": "钢材制饮用杯", "aliases": ["保温杯"], "confusing": ""},
                {"name": "陶瓷马克杯", "definition": "陶瓷制饮用杯", "aliases": ["马克杯", "瓷杯"], "confusing": ""}]}
        candidates = [{"name": "保温杯", "desc": "杯"}, {"name": "马克杯", "desc": "瓷"},
                      {"name": "瓷杯", "desc": "瓷"}, {"name": "保温杯", "desc": "重复"}]
        with _patch_llm(fake):
            names, desc, meta, aliases, defs = build_dictionary(
                {"model": "fake"}, candidates, existing_names=["已有A"],
                existing_desc={"已有A": "既有定义"}, auto_add=True)
        self.assertEqual(names, ["已有A", "不锈钢水杯", "陶瓷马克杯"])
        self.assertEqual(aliases["保温杯"], "不锈钢水杯")
        self.assertEqual(aliases["瓷杯"], "陶瓷马克杯")

    def test_uncovered_candidate_falls_back_to_own_class(self):
        log = []
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            return {"classes": [{"name": "甲类", "definition": "甲", "aliases": ["甲"], "confusing": ""}]}
        cands = [{"name": "甲", "desc": "甲描述"},
                 {"name": "乙", "desc": "乙描述", "meta": {"material": "木"}, "distinguish": "与甲异"}]
        with _patch_llm(fake):
            names, desc, meta, aliases, defs = build_dictionary(
                {"model": "fake"}, cands, existing_names=["已有"], existing_desc={"已有": "旧"},
                auto_add=True, on_log=log.append)
        self.assertEqual(names, ["已有", "甲类", "乙"])
        self.assertEqual(aliases["乙"], "乙")
        self.assertTrue(any("乙" in m for m in log))

    def test_empty_llm_result_returns_existing_plus_fallback(self):
        with _patch_llm(lambda *a, **k: {}):
            names, desc, meta, aliases, defs = build_dictionary(
                {"model": "fake"}, [{"name": "新候选", "desc": "d"}], existing_names=["旧"], auto_add=True)
        self.assertEqual(names[0], "旧")
        self.assertIn("新候选", names)


class TestClassifyTrackClosedSet(unittest.TestCase):
    def test_class_must_be_in_dictionary(self):
        views = [Image.new("RGB", (32, 32))]
        defs = [{"name": "甲", "definition": "甲定义"}]
        with _patch_llm(lambda *a, **k: {"class": "乙", "confidence": "high", "reason": "x"}):
            r = llm_v2._classify_track({"model": "fake"}, views, defs, {"甲"})
        self.assertEqual(r["class"], "")
        self.assertEqual(r["confidence"], "low")
        with _patch_llm(lambda *a, **k: {"class": "甲", "confidence": "high", "reason": ""}):
            r = llm_v2._classify_track({"model": "fake"}, views, defs, {"甲"})
        self.assertEqual(r["class"], "甲")


class TestAskJsonRetry(unittest.TestCase):
    def test_bad_json_is_retried_once(self):
        calls = []
        def chat(cfg, msgs, timeout=120, temperature=None):
            calls.append(msgs)
            return "not json" if len(calls) == 1 else '{"ok": true}'
        with mock.patch.object(llm_v2, "llm_chat", side_effect=chat):
            out = llm_v2._ask_json({"model": "fake"}, "x", [])
        self.assertEqual(out, {"ok": True})
        self.assertEqual(len(calls), 2)

    def test_content_audit_400_resubmitted(self):
        calls = []
        err = RuntimeError('HTTP 400 {"error":{"code":"data_inspection_failed"}}')
        def chat(cfg, msgs, timeout=120, temperature=None):
            calls.append(msgs)
            if len(calls) == 1:
                raise err
            return '{"ok": true}'
        with mock.patch.object(llm_v2, "llm_chat", side_effect=chat), \
                mock.patch.object(llm_v2.time, "sleep", return_value=None):
            out = llm_v2._ask_json({"model": "fake"}, "x", [])
        self.assertEqual(out, {"ok": True})
        self.assertEqual(calls[0], calls[1])

    def test_content_audit_retry_degrades_images(self):
        calls = []
        err = RuntimeError('HTTP 400 {"error":{"code":"data_inspection_failed"}}')
        def chat(cfg, msgs, timeout=120, temperature=None):
            calls.append(msgs)
            if len(calls) < 3:
                raise err
            return '{"ok": true}'
        img = Image.new("RGB", (1600, 1600), (200, 120, 100))
        with mock.patch.object(llm_v2, "llm_chat", side_effect=chat), \
                mock.patch.object(llm_v2.time, "sleep", return_value=None):
            out = llm_v2._ask_json({"model": "fake"}, "x", [img])
        self.assertEqual(out, {"ok": True})
        self.assertEqual(len(calls), 3)
        urls = [m[1]["content"][0]["image_url"]["url"] for m in calls]
        self.assertNotEqual(urls[0], urls[1])  # 第一次重试：缩小分辨率
        self.assertNotEqual(urls[1], urls[2])  # 第二次重试：再缩小并转灰度
        self.assertEqual(calls[2][1]["content"][-1]["text"], "x")

    def test_content_audit_gives_up_after_retries(self):
        err = RuntimeError('HTTP 400 {"error":{"code":"data_inspection_failed"}}')
        with mock.patch.object(llm_v2, "llm_chat", side_effect=err) as chat, \
                mock.patch.object(llm_v2.time, "sleep", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "重试 2 次"):
                llm_v2._ask_json({"model": "fake"}, "x", [])
        self.assertEqual(chat.call_count, 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
