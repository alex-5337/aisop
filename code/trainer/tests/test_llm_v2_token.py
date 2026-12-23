# -*- coding: utf-8 -*-
r"""llm_v2 token 优化回归：全局归并/易混复判 LLM 结果入缓存，输入不变时不重问大模型。"""
from __future__ import annotations

import sys
import threading
import unittest
from pathlib import Path

import numpy as np

_TRAINER = Path(__file__).resolve().parent.parent  # code/trainer
if str(_TRAINER) not in sys.path:
    sys.path.insert(0, str(_TRAINER))

from ltcore.llm_v2 import consistency as cs  # noqa: E402
from ltcore.llm_v2 import globalmerge as gm  # noqa: E402
from ltcore.llm_v2 import recheck as rc  # noqa: E402


class _Cache:
    """内存版 inv_cache：get 返回 (names, desc, meta)，meta 为 payload。"""
    def __init__(self):
        self.store = {}

    def inv_cache_get(self, pid, key, sig):
        v = self.store.get((pid, key))
        if v is not None and v[0] == sig:
            return [], {}, v[1]
        return None

    def inv_cache_put(self, pid, key, sig, names, desc, meta=None):
        self.store[(pid, key)] = (sig, meta)


def _obs(i, frame="f%d", box=None, mat="铝合金", form="密集平行条纹板状"):
    return {"id": i, "frame": frame % i if "%" in frame else frame,
            "box": box or [0.1, 0.1, 0.12, 0.3], "confidence": "high", "sharp": 1.0,
            "hash": np.ones(256, dtype=bool), "cluma": 100,
            "meta": {"kind": "片", "material": mat, "form": form, "function": "散热"}}


class TestGlobalMergeCache(unittest.TestCase):
    def test_class_merge_job_cache_hit_skips_llm(self):
        obs_by_id = {i: _obs(i) for i in range(1, 7)}
        calls = []

        def fake(cfg, prompt, images, timeout=120, temperature=None):
            calls.append(prompt)
            return {"classes": [{"name": "散热鳍片铝板", "groups": [1, 2],
                                 "meta": {"kind": "片"}}]}

        def entries():
            return [{"name": "小类", "desc": "", "meta": {"kind": "片", "material": "铝合金",
                                                          "form": "密集平行条纹板状"},
                     "aliases": [], "members": [1, 2], "cand_members": [[1, 2]]},
                    {"name": "散热鳍片铝板", "desc": "", "meta": {"kind": "片", "material": "铝合金",
                                                                 "form": "密集平行条纹板状"},
                     "aliases": [], "members": [3, 4, 5, 6], "cand_members": [[3, 4, 5, 6]]}]
        cache = _Cache()
        r1 = gm._class_merge_job({}, [0, 1], entries(), obs_by_id, 2, {}, None, fake,
                                 cache=cache, pid="p")
        r2 = gm._class_merge_job({}, [0, 1], entries(), obs_by_id, 2, {}, None, fake,
                                 cache=cache, pid="p")
        self.assertEqual(len(calls), 1)          # 第二次命中缓存，不再问大模型
        self.assertEqual(r1, r2)

    def test_global_merge_second_run_zero_llm(self):
        obs_by_id = {i: _obs(i) for i in range(1, 7)}
        calls = []

        def fake(cfg, prompt, images, timeout=120, temperature=None):
            calls.append(prompt)
            return {"classes": [{"name": "散热鳍片铝板", "groups": [1, 2],
                                 "meta": {"kind": "片"}}]}

        def entries():
            return [{"name": "小类", "desc": "", "meta": {"kind": "片", "material": "铝合金",
                                                          "form": "密集平行条纹板状"},
                     "aliases": [], "members": [1, 2], "cand_members": [[1, 2]]},
                    {"name": "散热鳍片铝板", "desc": "", "meta": {"kind": "片", "material": "铝合金",
                                                                 "form": "密集平行条纹板状"},
                     "aliases": [], "members": [3, 4, 5, 6], "cand_members": [[3, 4, 5, 6]]}]
        cache = _Cache()
        ev = threading.Event()
        out1, g1 = gm.global_merge({}, entries(), obs_by_id, ["片"], [], {}, None, fake,
                                   1, ev, cache=cache, pid="p")
        n1 = len(calls)
        out2, g2 = gm.global_merge({}, entries(), obs_by_id, ["片"], [], {}, None, fake,
                                   1, ev, cache=cache, pid="p")
        self.assertGreaterEqual(n1, 1)
        self.assertEqual(len(calls), n1)        # 第二轮全部命中缓存
        self.assertEqual([e["name"] for e in out1], [e["name"] for e in out2])


class TestRecheckCacheAndFilter(unittest.TestCase):
    @staticmethod
    def _scene():
        def obs(i, frame, form):
            return {"id": i, "frame": frame, "box": [0.1, 0.1, 0.15, 0.3],
                    "confidence": "high", "sharp": 1.0, "hash": np.ones(256, dtype=bool),
                    "meta": {"kind": "包", "material": "牛皮纸", "form": form,
                             "structure": "", "function": "包装"}}
        obs_by_id = {1: obs(1, "f1", "扁平矩形"), 2: obs(2, "f2", "扁平矩形"),
                     3: obs(3, "f3", "长条圆柱状"), 4: obs(4, "f4", "长条圆柱状")}
        entries = [
            {"name": "扁平包", "desc": "", "meta": {"kind": "包", "material": "牛皮纸",
                                                    "form": "扁平矩形", "function": "包装"},
             "members": [1, 2], "cand_members": [[1, 2]]},
            {"name": "长条包", "desc": "", "meta": {"kind": "包", "material": "牛皮纸",
                                                    "form": "长条圆柱状", "function": "包装"},
             "members": [3, 4], "cand_members": [[3, 4]]}]
        return entries, obs_by_id

    def test_refine_cache_hit_skips_llm(self):
        calls = []

        def fake(cfg, prompt, images, timeout=120, temperature=None):
            calls.append(prompt)
            return {"assignments": [{"id": 1, "class": "长条包"}, {"id": 2, "class": "扁平包"},
                                    {"id": 3, "class": "长条包"}, {"id": 4, "class": "扁平包"}]}
        cache = _Cache()
        ev = threading.Event()
        e1, o1 = self._scene()
        rc._refine_confusable_classes({}, e1, o1, None, {}, fake, w=1, cancel=ev,
                                      cache=cache, pid="p")
        n1 = len(calls)
        e2, o2 = self._scene()
        rc._refine_confusable_classes({}, e2, o2, None, {}, fake, w=1, cancel=ev,
                                      cache=cache, pid="p")
        self.assertGreaterEqual(n1, 1)
        self.assertEqual(len(calls), n1)        # 第二轮命中缓存


class TestRunConsistencyCache(unittest.TestCase):
    def test_run_consistency_recheck_cache_hit_skips_llm(self):
        def o(i, form):
            return {"id": i, "frame": "f%d" % i, "box": [0.1, 0.1, 0.15, 0.3],
                    "confidence": "high", "sharp": 1.0, "hash": np.ones(256, dtype=bool),
                    "cluma": 100, "review": [],
                    "meta": {"kind": "包", "material": "牛皮纸", "form": form,
                             "function": "包装"}}
        obs_by_id = {1: o(1, "扁平矩形"), 2: o(2, "扁平矩形"),
                     3: o(3, "长条圆柱状"), 4: o(4, "长条圆柱状")}

        def entries():
            return [{"name": "扁平包", "desc": "", "members": [1, 2], "cand_members": [[1, 2]],
                     "meta": {"kind": "包", "material": "牛皮纸", "form": "扁平矩形", "function": "包装"}},
                    {"name": "长条包", "desc": "", "members": [3, 4], "cand_members": [[3, 4]],
                     "meta": {"kind": "包", "material": "牛皮纸", "form": "长条圆柱状", "function": "包装"}}]
        calls = []

        def fake(cfg, prompt, images, timeout=120, temperature=None):
            calls.append(prompt)
            return {"assignments": [{"id": 1, "class": "扁平包"}, {"id": 2, "class": "扁平包"},
                                    {"id": 3, "class": "长条包"}, {"id": 4, "class": "长条包"}]}
        cache = _Cache()
        ev = threading.Event()
        cs.run_consistency({}, entries(), obs_by_id, ask_json=fake, auto_add=True,
                           w=1, cancel=ev, instances=[], cache=cache, pid="p")
        n1 = len(calls)
        cs.run_consistency({}, entries(), obs_by_id, ask_json=fake, auto_add=True,
                           w=1, cancel=ev, instances=[], cache=cache, pid="p")
        self.assertGreaterEqual(n1, 1)
        self.assertEqual(len(calls), n1)        # 第二轮易混复判命中缓存，不再问大模型


if __name__ == "__main__":
    unittest.main(verbosity=2)
