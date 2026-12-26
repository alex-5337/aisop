# -*- coding: utf-8 -*-
r"""llm_v2 轨迹优先命名测试：轨迹构建/纯度拆分、条目定类、签名缓存复用。"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

_TRAINER = Path(__file__).resolve().parent.parent  # code/trainer
if str(_TRAINER) not in sys.path:
    sys.path.insert(0, str(_TRAINER))

from ltcore.llm_v2 import annotate_v2  # noqa: E402
from ltcore.llm_v2 import trackname as tn  # noqa: E402
from v2_fixtures import BOX_A, _kind, _make_image, _patch_llm  # noqa: E402


def _px(box):
    x, y, w, h = box
    return [int(round(x * 1000)), int(round(y * 1000)),
            int(round((x + w) * 1000)), int(round((y + h) * 1000))]


def _obs(i, frame, emb=None, kind="包"):
    return {"id": i, "frame": frame, "fi": i, "box": [0.1, 0.1, 0.2, 0.2],
            "confidence": "high", "sharp": 1.0, "hash": None, "cluma": None,
            "emb": emb, "kind": kind, "review": [],
            "meta": {"kind": kind, "material": "牛皮纸", "form": "不规则团状"}}


class TestBuildTrackUnits(unittest.TestCase):
    def test_units_cover_every_obs_exactly_once(self):
        obs = [_obs(i, "f%d" % i) for i in range(6)]
        obs_by_id = {o["id"]: o for o in obs}
        units, splits = tn.build_track_units(obs, [[0, 1], [2, 3]], obs_by_id)
        self.assertEqual(splits, 0)
        self.assertEqual(sorted(sum(units, [])), list(range(6)))
        self.assertIn([0, 1], units)
        self.assertIn([4], units)
        self.assertIn([5], units)

    def test_purity_split_separates_foreign_view(self):
        e1 = np.array([1.0, 0.0], dtype="float32")
        e1b = np.array([0.98, 0.2], dtype="float32")
        e2 = np.array([0.0, 1.0], dtype="float32")
        obs = [_obs(0, "f0", e1), _obs(1, "f1", e1b), _obs(2, "f2", e2)]
        obs_by_id = {o["id"]: o for o in obs}
        logs = []
        units, splits = tn.build_track_units(obs, [[0, 1, 2]], obs_by_id, logs.append)
        self.assertEqual(splits, 1)
        self.assertEqual(sorted(sorted(u) for u in units), [[0, 1], [2]])
        self.assertTrue(any("纯度拆分" in m for m in logs))

    def test_no_instances_all_single_frame_tracks(self):
        obs = [_obs(i, "f%d" % i) for i in range(3)]
        obs_by_id = {o["id"]: o for o in obs}
        units, splits = tn.build_track_units(obs, [], obs_by_id)
        self.assertEqual(units, [[0], [1], [2]])
        self.assertEqual(splits, 0)


class TestTrackEntry(unittest.TestCase):
    def setUp(self):
        self.obs = [_obs(0, "f0"), _obs(1, "f1")]
        self.obs_by_id = {o["id"]: o for o in self.obs}

    def _entry(self, parsed, auto_add=True, existing=()):
        return tn.track_entry(parsed, [0, 1], self.obs_by_id, "包", auto_add,
                              list(existing), {}, {}, ["包"])

    def test_usable_false_goes_review(self):
        ent, reason = self._entry({"usable": False, "name": "", "reason": "背景结构"})
        self.assertIsNone(ent)
        self.assertIn("非标注目标", reason)
        self.assertIn("背景结构", reason)

    def test_invalid_kind_falls_back_to_dominant(self):
        ent, reason = self._entry({"usable": True, "name": "测试纸包",
                                   "meta": {"kind": "其他"}})
        self.assertEqual(reason, "")
        self.assertEqual(ent["meta"]["kind"], "包")
        self.assertEqual(ent["members"], [0, 1])
        self.assertEqual(ent["cand_members"], [[0, 1]])

    def test_valid_new_kind_kept(self):
        ent, _ = self._entry({"usable": True, "name": "测试遥控器",
                              "meta": {"kind": "遥控器"}})
        self.assertEqual(ent["meta"]["kind"], "遥控器")

    def test_closed_set_mismatch_goes_review_with_suggestion(self):
        ent, reason = self._entry({"usable": True, "name": "乱造名",
                                   "meta": {"kind": "包"}},
                                  auto_add=False, existing=["测试纸包"])
        self.assertIsNone(ent)
        self.assertIn("闭集未匹配已有类别", reason)


class TestTrackNameSig(unittest.TestCase):
    def test_sig_changes_with_model_and_stable_same_input(self):
        obs = [_obs(0, "f0"), _obs(1, "f1")]
        obs_by_id = {o["id"]: o for o in obs}
        s1 = tn.track_name_sig([0, 1], obs_by_id, [], True, {"model": "a"}, 8)
        s2 = tn.track_name_sig([0, 1], obs_by_id, [], True, {"model": "a"}, 8)
        s3 = tn.track_name_sig([0, 1], obs_by_id, [], True, {"model": "b"}, 8)
        self.assertEqual(s1, s2)
        self.assertNotEqual(s1, s3)


class _FakeCache:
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


class TestTrackNameCache(unittest.TestCase):
    def test_second_run_reuses_track_cache_without_llm(self):
        tmp = tempfile.TemporaryDirectory(prefix="llmv2_trackcache_",
                                          ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        frames = [_make_image(root / "images" / "video" / "vid" / ("f%03d.png" % i),
                              seed=0, size=400) for i in range(8)]
        calls = []

        def fake(cfg, prompt, images, timeout=120, temperature=None):
            k = _kind(prompt)
            if k == "detect":
                return {"objects": [{"box": _px(BOX_A), "confidence": "high",
                                     "meta": {"kind": "盒", "material": "硬塑料",
                                              "form": "方形"}}]}
            if k == "miss":
                return {"objects": []}
            if k == "trackname":
                calls.append(k)
                return {"usable": True, "name": "测试蓝盒", "desc": "",
                        "meta": {"kind": "盒"}, "aliases": []}
            raise AssertionError(k)

        cache = _FakeCache()
        logs = []
        with _patch_llm(fake):
            res1 = annotate_v2({"model": "fake", "workers": 2, "annotate_mode": "track"}, frames,
                               project_root=root, auto_add=True, workers=2,
                               cache=cache, pid=1)
            n_first = len(calls)
            res2 = annotate_v2({"model": "fake", "workers": 2, "annotate_mode": "track"}, frames,
                               project_root=root, auto_add=True, workers=2,
                               cache=cache, pid=1, on_log=logs.append)
        self.assertEqual(n_first, 1)
        self.assertEqual(len(calls), n_first)  # 第二轮轨迹命名零 LLM 调用
        self.assertTrue(cache.puts >= 1)
        self.assertEqual(res1["names"], res2["names"])
        self.assertEqual(res2["names"], ["测试蓝盒"])
        self.assertEqual(sum(len(v) for v in res2["frames"].values()), 8)
        self.assertTrue(any("复用缓存" in m for m in logs))


class TestLabelCropResolution(unittest.TestCase):
    """轨迹命名统一使用 512 分辨率下限，保证小标签/字母/手性细节可读。"""

    def _views(self, structure):
        tmp = tempfile.TemporaryDirectory(prefix="llmv2_labelcrop_")
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        p = _make_image(root / "f0.png", seed=7, size=512)
        obs = _obs(0, "f0")
        obs["frame_path"] = str(p)
        obs["meta"] = {"kind": "标签", "structure": structure}
        seen = []

        def fake(cfg, prompt, images, timeout=120, temperature=None):
            seen.append(images)
            return {"usable": True, "name": "带U标识标签", "desc": "",
                    "meta": {"kind": "标签"}, "aliases": []}

        tn.name_track_job([0], cfg={"model": "fake"}, ask_json=fake,
                          obs_by_id={0: obs}, img_cache={}, project_root=root,
                          existing_names=[], existing_desc={}, existing_meta={},
                          auto_add=True, kind_list=["标签"])
        return seen[0]

    def test_label_obs_views_min_side_512(self):
        imgs = self._views("表面U标识")
        self.assertGreaterEqual(min(min(im.size) for im in imgs), 512)

    def test_plain_obs_views_also_use_512_min_side(self):
        imgs = self._views("光面")
        side = min(min(im.size) for im in imgs)
        self.assertGreaterEqual(side, 512)


class TestSharpViewSelection(unittest.TestCase):
    def test_pick_diverse_obs_prefers_sharp_views_over_blurry(self):
        from ltcore.llm_v2._shared import _pick_diverse_obs
        obs = {}
        for i in range(4):
            obs[i] = {"id": i, "frame": "f%d" % i, "confidence": "high",
                      "sharp": 120.0 if i < 2 else 5.0,
                      "box": [0.1, 0.1, 0.2, 0.2], "hash": np.ones(256, dtype=bool)}
        picked = _pick_diverse_obs(list(obs), obs, limit=4)
        self.assertTrue(all(p["id"] in (0, 1) for p in picked))
        self.assertEqual(len(picked), 2)

    def test_pick_best_obs_selects_six_clear_views(self):
        from ltcore.llm_v2._shared import _pick_best_obs
        obs = {}
        for i in range(8):
            obs[i] = {"id": i, "frame": "f%d" % i, "confidence": "high",
                      "sharp": 120.0 if i < 6 else 5.0,
                      "box": [0.5, 0.5, 0.2, 0.2], "hash": None}
        picked = _pick_best_obs(list(obs), obs, limit=6)
        self.assertEqual(len(picked), 6)
        self.assertEqual({p["id"] for p in picked}, {0, 1, 2, 3, 4, 5})

    def test_track_name_prompt_refuses_guessing_unclear_label(self):
        from ltcore.llm_v2.prompts import TRACK_NAME_PROMPT
        self.assertIn("无法确认时绝不猜测", TRACK_NAME_PROMPT)
        self.assertIn("有标签但看不清", TRACK_NAME_PROMPT)


if __name__ == "__main__":
    unittest.main(verbosity=2)
