# -*- coding: utf-8 -*-
r"""llm_v2 小样本裁决回归：并入大类/保留稀有/剔除假类/细粒度免裁决/缓存。"""
from __future__ import annotations

import sys
import threading
import unittest
from pathlib import Path

import numpy as np

_TRAINER = Path(__file__).resolve().parent.parent
if str(_TRAINER) not in sys.path:
    sys.path.insert(0, str(_TRAINER))

from ltcore.llm_v2 import tinyresolve as tr  # noqa: E402


def _obs(i, frame):
    return {"id": i, "frame": frame, "box": [0.1, 0.1, 0.12, 0.3],
            "confidence": "high", "sharp": 1.0, "hash": np.ones(256, dtype=bool),
            "meta": {"kind": "片", "material": "铝合金", "function": "散热"}}


def _scene(tiny_name="铝散热片"):
    obs_by_id = {}
    big_ids = list(range(1, 9))
    for i in big_ids:
        obs_by_id[i] = _obs(i, "f%d" % (i % 5))
    obs_by_id[9] = _obs(9, "f9")
    obs_by_id[10] = _obs(10, "f10")
    big = {"name": "铝散热板", "desc": "铝制散热鳍片板", "members": big_ids,
           "cand_members": [big_ids], "meta": {"kind": "片", "material": "铝合金"}}
    tiny = {"name": tiny_name, "desc": "铝制散热片", "members": [9, 10],
            "cand_members": [[9, 10]], "meta": {"kind": "片", "material": "铝合金"}}
    return [big, tiny], obs_by_id


def _run(entries, obs, fake, **kw):
    return tr.resolve_tiny_classes({}, entries, obs, {}, None, fake,
                                   8, 5, 1, threading.Event(), **kw)


class TestTinyResolve(unittest.TestCase):
    def test_merge_fragment_into_big(self):
        entries, obs = _scene()
        calls = []

        def fake(cfg, prompt, images, timeout=120, temperature=None):
            calls.append(prompt)
            return {"action": "merge", "target": "铝散热板"}
        kept, dropped, boxes, ndrop = _run(entries, obs, fake)
        self.assertEqual(len(calls), 1)
        self.assertEqual(ndrop, 0)
        self.assertEqual(dropped, [])
        by = {e["name"]: e for e in kept}
        self.assertNotIn("铝散热片", by)
        self.assertEqual(sorted(by["铝散热板"]["members"]), list(range(1, 11)))

    def test_keep_distinct_rare(self):
        entries, obs = _scene("平行金属圆棒")
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            return {"action": "keep"}
        kept, dropped, boxes, ndrop = _run(entries, obs, fake)
        self.assertIn("平行金属圆棒", {e["name"] for e in kept})
        self.assertEqual(ndrop, 0)

    def test_drop_spurious_to_review(self):
        entries, obs = _scene("纸板衬垫")
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            return {"action": "drop", "reason": "样例为显示器局部"}
        kept, dropped, boxes, ndrop = _run(entries, obs, fake)
        self.assertEqual(ndrop, 1)
        self.assertEqual(boxes, 2)
        self.assertEqual(len(dropped), 1)
        self.assertNotIn("纸板衬垫", {e["name"] for e in kept})

    def test_fine_grained_rare_skips_llm(self):
        entries, obs = _scene("带U标识合页")
        calls = []
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            calls.append(prompt)
            return {"action": "drop"}
        kept, dropped, boxes, ndrop = _run(entries, obs, fake)
        self.assertEqual(len(calls), 0)   # 细粒度稀有类免裁决直接保留
        self.assertIn("带U标识合页", {e["name"] for e in kept})
        self.assertEqual(ndrop, 0)

    def test_cache_hit_skips_llm(self):
        class C:
            def __init__(self): self.s = {}
            def inv_cache_get(self, pid, key, sig):
                v = self.s.get((pid, key))
                return ([], {}, v[1]) if v and v[0] == sig else None
            def inv_cache_put(self, pid, key, sig, names, desc, meta=None):
                self.s[(pid, key)] = (sig, meta)
        calls = []
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            calls.append(prompt)
            return {"action": "keep"}
        cache = C()
        e1, o1 = _scene()
        _run(e1, o1, fake, cache=cache, pid="p")
        n1 = len(calls)
        e2, o2 = _scene()
        _run(e2, o2, fake, cache=cache, pid="p")
        self.assertGreaterEqual(n1, 1)
        self.assertEqual(len(calls), n1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
