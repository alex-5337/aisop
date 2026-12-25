# -*- coding: utf-8 -*-
r"""关闭思考模式回归：所有阶段（含命名/裁决/复判/找框）调用均不带 enable_thinking，单次超时保持有界。"""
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
    build_recheck_box_prompt, build_video_inventory_prompt)


class TestThinkingPolicy(unittest.TestCase):
    def _run(self, prompt, timeout=None):
        cap = {}

        def chat(cfg, msgs, timeout=90, temperature=None):
            cap["cfg"] = cfg
            cap["timeout"] = timeout
            return '{"ok": true}'

        kwargs = {} if timeout is None else {"timeout": timeout}
        with mock.patch.object(llm_v2, "llm_chat", chat):
            llm_v2._ask_json({"model": "m"}, prompt, [], **kwargs)
        return cap

    def test_critical_prompts_keep_thinking_off(self):
        prompts = (build_track_name_prompt(1, "轨迹line", [], {}, True, []),
                   build_tiny_resolve_prompt("候选line", [], 1),
                   build_recheck_box_prompt([], [], 1),
                   build_video_inventory_prompt(4))
        for prompt in prompts:
            cap = self._run(prompt)
            self.assertFalse(cap["cfg"].get("enable_thinking"))
            self.assertEqual(cap["timeout"], 90)

    def test_detect_prompt_keeps_thinking_off(self):
        cap = self._run(DETECT_PROMPT)
        self.assertFalse(cap["cfg"].get("enable_thinking"))

    def test_explicit_longer_timeout_is_not_shortened(self):
        cap = self._run(build_track_name_prompt(1, "轨迹line", [], {}, True, []),
                        timeout=420)
        self.assertEqual(cap["timeout"], 420)


if __name__ == "__main__":
    unittest.main(verbosity=2)
