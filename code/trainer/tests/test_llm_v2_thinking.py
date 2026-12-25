# -*- coding: utf-8 -*-
r"""关键阶段 thinking 策略回归：命名/裁决/复判提示词开 thinking 并放宽超时，找框保持快答。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

_TRAINER = Path(__file__).resolve().parent.parent  # code/trainer
if str(_TRAINER) not in sys.path:
    sys.path.insert(0, str(_TRAINER))

from ltcore import llm_v2  # noqa: E402
from ltcore.llm_v2.prompts import (  # noqa: E402
    DETECT_PROMPT, build_track_name_prompt, build_tiny_resolve_prompt,
    build_recheck_box_prompt)


class TestThinkingPolicy(unittest.TestCase):
    def _run(self, prompt):
        cap = {}

        def chat(cfg, msgs, timeout=90, temperature=None):
            cap["cfg"] = cfg
            cap["timeout"] = timeout
            return '{"ok": true}'

        with mock.patch.object(llm_v2, "llm_chat", chat):
            llm_v2._ask_json({"model": "m"}, prompt, [])
        return cap

    def test_critical_prompts_enable_thinking_with_bounded_timeout(self):
        prompts = (build_track_name_prompt(1, "轨迹line", [], {}, True, []),
                   build_tiny_resolve_prompt("候选line", [], 1),
                   build_recheck_box_prompt([], [], 1))
        for prompt in prompts:
            cap = self._run(prompt)
            self.assertTrue(cap["cfg"].get("enable_thinking"))
            self.assertEqual(cap["timeout"], llm_v2.THINKING_TIMEOUT)
            self.assertLessEqual(cap["timeout"], 90)

    def test_explicit_longer_timeout_is_not_shortened(self):
        cap = {}

        def chat(cfg, msgs, timeout=90, temperature=None):
            cap["timeout"] = timeout
            return '{"ok": true}'

        prompt = build_track_name_prompt(1, "轨迹line", [], {}, True, [])
        with mock.patch.object(llm_v2, "llm_chat", chat):
            llm_v2._ask_json({"model": "m"}, prompt, [], timeout=420)
        self.assertEqual(cap["timeout"], 420)

    def test_detect_prompt_keeps_thinking_off(self):
        cap = self._run(DETECT_PROMPT)
        self.assertFalse(cap["cfg"].get("enable_thinking"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
