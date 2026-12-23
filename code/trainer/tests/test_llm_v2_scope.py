# -*- coding: utf-8 -*-
r"""v2 项目标注范围说明（scope_note）测试：注入找框/补漏提示词与缓存签名。"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

_TRAINER = Path(__file__).resolve().parent.parent  # code/trainer
if str(_TRAINER) not in sys.path:
    sys.path.insert(0, str(_TRAINER))

from ltcore.config import MAX_SCOPE_NOTE_CHARS  # noqa: E402
from ltcore.llm_v2 import annotate_v2  # noqa: E402
from ltcore.llm_v2 import prompts as pr  # noqa: E402
from v2_fixtures import BOX_A, _kind, _make_image, _patch_llm  # noqa: E402


def _px(box):
    x, y, w, h = box
    return [int(round(x * 1000)), int(round(y * 1000)),
            int(round((x + w) * 1000)), int(round((y + h) * 1000))]


class TestScopePrompt(unittest.TestCase):
    def test_build_detect_prompt_appends_scope_note(self):
        base = pr.build_detect_prompt(kinds=("盒",))
        with_note = pr.build_detect_prompt(kinds=("盒",), scope_note="只标注蓝色盒子，不标线缆")
        self.assertEqual(base, pr.build_detect_prompt(kinds=("盒",), scope_note="  "))
        self.assertNotIn("标注范围说明", base)
        self.assertIn("本项目标注范围说明", with_note)
        self.assertIn("只标注蓝色盒子，不标线缆", with_note)

    def test_build_detect_prompt_appends_scope_for_existing_classes(self):
        p = pr.build_detect_prompt(existing_classes=["测试蓝盒"], auto_add=False,
                                   existing_desc={"测试蓝盒": "盒子"}, kinds=("盒",),
                                   scope_note="只标盒类")
        self.assertIn("只标盒类", p)
        self.assertLess(p.index("只框属于以上类别的独立物体"), p.index("只标盒类"))

    def test_scope_note_truncated_to_max_chars(self):
        long_note = "甲" * (MAX_SCOPE_NOTE_CHARS + 80)
        p = pr.build_detect_prompt(scope_note=long_note)
        self.assertIn("甲" * MAX_SCOPE_NOTE_CHARS, p)
        self.assertNotIn("甲" * (MAX_SCOPE_NOTE_CHARS + 1), p)

    def test_build_miss_prompt_with_and_without_scope(self):
        self.assertEqual(pr.build_miss_prompt(None), pr.DETECT_MISS_PROMPT)
        p = pr.build_miss_prompt("只标纸箱")
        self.assertIn("只标纸箱", p)
        self.assertIn("本项目标注范围说明", p)


class TestScopeEndToEnd(unittest.TestCase):
    def test_annotate_v2_injects_scope_into_detect_and_miss_prompts(self):
        tmp = tempfile.TemporaryDirectory(prefix="llmv2_scope_", ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        frames = [_make_image(root / "images" / "video" / "vid" / ("f%03d.png" % i),
                              seed=0, size=400) for i in range(2)]
        seen = {"detect": [], "miss": []}
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            k = _kind(prompt)
            if k == "detect":
                seen["detect"].append(prompt)
                return {"objects": [{"box": _px(BOX_A), "confidence": "high",
                                     "meta": {"kind": "盒", "material": "硬塑料",
                                              "form": "方形", "function": "容纳"}}]}
            if k == "miss":
                seen["miss"].append(prompt)
                return {"objects": []}
            if k == "kindmerge":
                return {"classes": [{"name": "测试蓝盒", "desc": "",
                                     "meta": {"kind": "盒", "material": "硬塑料",
                                              "form": "方形", "function": "容纳"},
                                     "groups": [1], "aliases": []}]}
            raise AssertionError(k)
        with _patch_llm(fake):
            annotate_v2({"model": "fake", "workers": 2}, frames,
                        project_root=root, auto_add=True, workers=2,
                        scope_note="只标注蓝色盒子，忽略背景纸箱")
        self.assertTrue(seen["detect"])
        self.assertTrue(seen["miss"])
        for p in seen["detect"] + seen["miss"]:
            self.assertIn("只标注蓝色盒子，忽略背景纸箱", p)
            self.assertIn("本项目标注范围说明", p)

    def test_scope_note_changes_detect_cache_signature(self):
        from ltcore.llm_v2.geometry import _v2_detect_sig
        tmp = tempfile.TemporaryDirectory(prefix="llmv2_scope_sig_", ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        p = _make_image(Path(tmp.name) / "a.png", seed=0, size=64)
        cfg = {"model": "fake", "base_url": "http://x"}
        sig1 = _v2_detect_sig(p, cfg, pr.build_detect_prompt(scope_note="只标盒子"))
        sig2 = _v2_detect_sig(p, cfg, pr.build_detect_prompt(scope_note="只标线缆"))
        self.assertNotEqual(sig1, sig2)


if __name__ == "__main__":
    unittest.main(verbosity=2)