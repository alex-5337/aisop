# -*- coding: utf-8 -*-
r"""llm_v2 单元测试（不联网；所有 LLM 调用均被 patch；ReID 模型被 mock）。

运行：  D:\app\anaconda\python.exe -m unittest discover -s D:\diy\aisop\code\trainer\tests -p "test_llm_v2.py" -v
"""
from __future__ import annotations

import contextlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

_TRAINER = Path(__file__).resolve().parent.parent  # code/trainer
if str(_TRAINER) not in sys.path:
    sys.path.insert(0, str(_TRAINER))

from ltcore import llm_v2  # noqa: E402
from ltcore.llm_v2 import (  # noqa: E402
    HIGH_CONF, LOW_CONF, VLM_CONF, _geom_score, _norm_xywh_from_xyxy,
    _parse_arbitrate, _parse_detections, annotate_v2, build_dictionary,
    build_geometry_tracklets, route_and_merge_tracks)

BOX_A = [0.10, 0.10, 0.20, 0.20]
BOX_B = [0.60, 0.60, 0.20, 0.20]


def _det(box, conf="high"):
    return {"box": list(box), "confidence": conf}


def _px(box):
    x, y, w, h = box
    return [int(round(x * 1000)), int(round(y * 1000)),
            int(round((x + w) * 1000)), int(round((y + h) * 1000))]


def _make_image(path, seed=0, size=256):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1000 + seed)
    arr = rng.integers(0, 200, size=(size, size, 3), dtype=np.uint8)
    arr[0, 0] = (seed % 256, 7, 7)
    Image.fromarray(arr, "RGB").save(path)
    return path


def _frame_seed(im):
    return int(np.asarray(im.convert("RGB"))[0, 0, 0])


@contextlib.contextmanager
def _patch_llm(fake):
    def bad_chat(*a, **k):
        raise AssertionError("测试中不应发生真实 LLM 调用")
    def no_focus(*a, **k):
        return {"name": "", "desc": "", "meta": {}, "label": {"text": ""}, "zooms": 0}
    with mock.patch.multiple(llm_v2, _ask_json=fake, llm_chat=bad_chat), \
            mock.patch.object(llm_v2._llm, "_focus_one", no_focus):
        yield


def _no_reid():
    """mock 掉 ReID 模型加载，避免测试触真实 ONNX；分流退回几何 + 仲裁路径。"""
    return mock.patch.object(llm_v2._llm, "_reid_session", return_value=None)


def _kind(prompt):
    if prompt.startswith("你是目标检测标注员"):
        return "detect"
    if prompt.startswith("图中红框"):
        return "miss"
    if "物料重识别专家" in prompt and "results" in prompt:
        return "arbitrate_batch"
    if "物料重识别专家" in prompt:
        return "arbitrate"
    if "待检查帧" in prompt and "参考中的同一个物体" in prompt:
        return "gap"
    if "候选类别名" in prompt:
        return "describe"
    if "规范类别词典" in prompt and "候选类别" in prompt:
        return "lexicon"
    if "唯一类别" in prompt:
        return "classify"
    if "参考图" in prompt and "同一种物料" in prompt:
        return "confirm"
    return "unknown"


def _mk_track(tid, fis, box=BOX_A, conf="high"):
    return {"track_id": tid, "uid": tid, "start": fis[0], "end": fis[-1],
            "last_t": fis[-1], "last_box": list(box), "vel": (0.0, 0.0),
            "members": [{"fi": i, "box": list(box), "confidence": conf} for i in fis],
            "links": [], "review": []}


def _emb(sim):
    """构造两个单位向量，余弦相似度恰为 sim（2 维）。"""
    a = np.array([1.0, 0.0], dtype="float32")
    b = np.array([sim, float(np.sqrt(max(0.0, 1.0 - sim * sim)))], dtype="float32")
    return a, b


# ---------------------------------------------------------------------------
# 1) 几何短轨
# ---------------------------------------------------------------------------
class TestGeometryTracklets(unittest.TestCase):
    def test_continuous_frames_form_single_track(self):
        fds = [[_det(BOX_A)] for _ in range(4)]
        tracks = build_geometry_tracklets(fds)
        self.assertEqual(len(tracks), 1)
        self.assertEqual([m["fi"] for m in tracks[0]["members"]], [0, 1, 2, 3])
        self.assertEqual((tracks[0]["start"], tracks[0]["end"]), (0, 3))

    def test_gap_within_geom_gap_still_links(self):
        fds = [[_det(BOX_A)], [], [_det(BOX_A)]]
        tracks = build_geometry_tracklets(fds, geom_gap=2)
        self.assertEqual(len(tracks), 1)
        self.assertEqual([m["fi"] for m in tracks[0]["members"]], [0, 2])

    def test_long_gap_splits_into_two_tracks(self):
        fds = [[_det(BOX_A)], [], [], [_det(BOX_A)]]
        tracks = build_geometry_tracklets(fds, geom_gap=2)
        self.assertEqual(len(tracks), 2)
        self.assertEqual([m["fi"] for m in tracks[0]["members"]], [0])
        self.assertEqual([m["fi"] for m in tracks[1]["members"]], [3])

    def test_adjacent_objects_do_not_merge(self):
        left = [0.10, 0.10, 0.20, 0.20]
        right = [0.26, 0.12, 0.20, 0.20]
        fds = []
        for t in range(6):
            fds.append([_det(right), _det(left)] if t % 2 else [_det(left), _det(right)])
        tracks = build_geometry_tracklets(fds)
        self.assertEqual(len(tracks), 2)
        for tr in tracks:
            self.assertEqual([m["fi"] for m in tr["members"]], [0, 1, 2, 3, 4, 5])
        for tr in tracks:
            first = tr["members"][0]["box"]
            self.assertTrue(all(m["box"] == first for m in tr["members"]))

    def test_two_far_objects_never_swap(self):
        fds = [[_det(BOX_B), _det(BOX_A)] if t % 2 else [_det(BOX_A), _det(BOX_B)]
               for t in range(5)]
        tracks = build_geometry_tracklets(fds)
        self.assertEqual(len(tracks), 2)
        for tr in tracks:
            self.assertEqual(len({tuple(m["box"]) for m in tr["members"]}), 1)
            self.assertEqual(len(tr["members"]), 5)

    def test_new_object_late_starts_new_track(self):
        fds = [[_det(BOX_A)], [_det(BOX_A)],
               [_det(BOX_A), _det(BOX_B)], [_det(BOX_A), _det(BOX_B)]]
        tracks = build_geometry_tracklets(fds)
        self.assertEqual(len(tracks), 2)
        a = [t for t in tracks if t["members"][0]["box"] == BOX_A][0]
        b = [t for t in tracks if t["members"][0]["box"] == BOX_B][0]
        self.assertEqual((a["start"], a["end"]), (0, 3))
        self.assertEqual((b["start"], b["end"]), (2, 3))


# ---------------------------------------------------------------------------
# 2) 置信度分流 + 合并
# ---------------------------------------------------------------------------
class TestRouteAndMerge(unittest.TestCase):
    def _pair_tracks(self):
        return [_mk_track(1, [0, 1]), _mk_track(2, [4, 5])]

    def _route(self, tracks, sim=None, arb=None, frames=None):
        frames = frames or ["f%d" % i for i in range(6)]
        if sim is None:
            patch_emb = mock.patch.object(llm_v2, "_compute_track_embeddings",
                                          return_value=False)
        else:
            ea, eb = _emb(sim)
            def set_emb(frames_, tracks_, img_cache=None, on_log=None):
                tracks_[0]["emb"] = ea
                if len(tracks_) > 1:
                    tracks_[1]["emb"] = eb
                return True
            patch_emb = mock.patch.object(llm_v2, "_compute_track_embeddings",
                                          side_effect=set_emb)
        with patch_emb:
            if arb is not None:
                with mock.patch.object(llm_v2, "_vlm_arbitrate_pairs",
                                       return_value=[arb] * 10):
                    return route_and_merge_tracks({"model": "fake"}, frames, tracks)
            return route_and_merge_tracks({"model": "fake"}, frames, tracks)

    def test_high_similarity_auto_merges_without_llm(self):
        tracks = self._pair_tracks()
        out, merges, rlog, alog, rpairs = self._route(tracks, sim=0.95)
        self.assertEqual(merges, 1)
        self.assertEqual(len(out), 1)
        self.assertEqual([m["fi"] for m in out[0]["members"]], [0, 1, 4, 5])
        self.assertEqual((out[0]["start"], out[0]["end"]), (0, 5))
        self.assertEqual(out[0]["links"][-1]["route"], "auto")
        self.assertEqual(out[0]["links"][-1]["gap"], 3)
        self.assertEqual(alog, [])  # 高置信不走仲裁
        self.assertEqual(rpairs, [])

    def test_mid_similarity_goes_to_vlm_and_merges_on_approve(self):
        tracks = self._pair_tracks()
        arb = {"is_same": True, "confidence": 0.9, "reason": "同一"}
        out, merges, rlog, alog, rpairs = self._route(tracks, sim=0.72, arb=arb)
        self.assertEqual(merges, 1)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["links"][-1]["route"], "vlm_auto")
        self.assertEqual(len(alog), 1)
        self.assertTrue(alog[0]["merged"])
        self.assertEqual(rpairs, [])

    def test_vlm_reject_keeps_two_tracks_and_review(self):
        tracks = self._pair_tracks()
        arb = {"is_same": False, "confidence": 0.9, "reason": "不同"}
        out, merges, rlog, alog, rpairs = self._route(tracks, sim=0.80, arb=arb)
        self.assertEqual(merges, 0)
        self.assertEqual(len(out), 2)
        self.assertEqual(len(rpairs), 1)
        # sim=0.80 >= 中点 → ReID 倾向同一，VLM 判不同 → 冲突
        self.assertTrue(rpairs[0]["conflict"])
        self.assertEqual(rpairs[0]["kind"], "conflict")

    def test_low_conf_vlm_result_goes_human(self):
        tracks = self._pair_tracks()
        arb = {"is_same": True, "confidence": 0.5, "reason": "不确定"}
        out, merges, rlog, alog, rpairs = self._route(tracks, sim=0.72, arb=arb)
        self.assertEqual(merges, 0)
        self.assertEqual(len(rpairs), 1)
        self.assertEqual(rpairs[0]["kind"], "low_conf")

    def test_low_similarity_weak_geometry_separate(self):
        # sim<0.60 且几何弱相容（中心远）→ 直接保留，不复核
        tracks = [_mk_track(1, [0], box=BOX_A), _mk_track(2, [4], box=BOX_B)]
        out, merges, rlog, alog, rpairs = self._route(tracks, sim=0.3)
        self.assertEqual(merges, 0)
        self.assertEqual(len(out), 2)
        self.assertEqual(rpairs, [])
        self.assertTrue(any(r["route"] == "separate" for r in rlog))

    def test_no_reid_falls_back_to_vlm(self):
        tracks = self._pair_tracks()
        arb = {"is_same": True, "confidence": 0.9, "reason": "同一"}
        out, merges, rlog, alog, rpairs = self._route(tracks, sim=None, arb=arb)
        self.assertEqual(merges, 1)
        self.assertEqual(len(alog), 1)  # 无 ReID 也走仲裁

    def test_overlapping_tracks_not_candidates(self):
        tracks = [_mk_track(1, [0, 1, 2]), _mk_track(2, [1, 2, 3])]
        out, merges, rlog, alog, rpairs = self._route(tracks, sim=0.99)
        self.assertEqual(merges, 0)
        self.assertEqual(len(out), 2)
        self.assertEqual(rlog, [])

    def test_chain_merges_via_union_find(self):
        tracks = [_mk_track(1, [0]), _mk_track(2, [3]), _mk_track(3, [6])]
        frames = ["f%d" % i for i in range(8)]
        ea, _ = _emb(0.95)
        def set_emb(fr, trs, img_cache=None, on_log=None):
            for tr in trs:
                tr["emb"] = ea
            return True
        with mock.patch.object(llm_v2, "_compute_track_embeddings", side_effect=set_emb):
            out, merges, rlog, alog, rpairs = route_and_merge_tracks(
                {"model": "fake"}, frames, tracks)
        self.assertEqual(merges, 2)
        self.assertEqual(len(out), 1)
        self.assertEqual([m["fi"] for m in out[0]["members"]], [0, 3, 6])


# ---------------------------------------------------------------------------
# 3) 仲裁解析 / 批量 / 失败隔离 / 缓存
# ---------------------------------------------------------------------------
class TestArbitrate(unittest.TestCase):
    def test_parse_numeric_and_string_confidence(self):
        r = _parse_arbitrate({"is_same": True, "confidence": 0.88, "reason": "x"})
        self.assertTrue(r["is_same"]); self.assertAlmostEqual(r["confidence"], 0.88)
        r = _parse_arbitrate({"is_same": False, "confidence": "high"})
        self.assertAlmostEqual(r["confidence"], 0.9)
        r = _parse_arbitrate({"is_same": True, "confidence": "low"})
        self.assertAlmostEqual(r["confidence"], 0.3)
        r = _parse_arbitrate({"is_same": True, "confidence": 5})
        self.assertAlmostEqual(r["confidence"], 1.0)  # clamp
        r = _parse_arbitrate(None)
        self.assertFalse(r["is_same"]); self.assertEqual(r["confidence"], 0.0)

    def test_batch_count_mismatch_raises(self):
        tmp = tempfile.TemporaryDirectory(prefix="llmv2_arb_")
        self.addCleanup(tmp.cleanup)
        frames = [_make_image(Path(tmp.name) / ("f%d.png" % i), seed=i, size=128)
                  for i in range(2)]
        tracks = [_mk_track(1, [0]), _mk_track(2, [1])]
        batch = [(0, {"a": 1, "b": 2}, [{"fi": 0, "box": BOX_A}],
                  [{"fi": 1, "box": BOX_A}], "sig")]
        with _patch_llm(lambda *a, **k: {"results": []}):  # 数量不符
            with self.assertRaisesRegex(ValueError, "数量不符"):
                llm_v2._vlm_arbitrate_batch({"model": "fake"}, batch, frames)

    def test_batch_success_maps_results(self):
        tmp = tempfile.TemporaryDirectory(prefix="llmv2_arb2_")
        self.addCleanup(tmp.cleanup)
        frames = [_make_image(Path(tmp.name) / ("f%d.png" % i), seed=i, size=128)
                  for i in range(2)]
        batch = [(0, {"a": 1, "b": 2}, [{"fi": 0, "box": BOX_A}],
                  [{"fi": 1, "box": BOX_A}], "sig")]
        with _patch_llm(lambda *a, **k: {"results": [
                {"pair": 1, "is_same": True, "confidence": 0.9, "reason": "ok"}]}):
            res = llm_v2._vlm_arbitrate_batch({"model": "fake"}, batch, frames)
        self.assertEqual(len(res), 1)
        self.assertTrue(res[0]["is_same"])

    def _pairs(self, n):
        by_id = {}
        pairs = []
        for i in range(n):
            a, b = 2 * i + 1, 2 * i + 2
            by_id[a] = _mk_track(a, [0])
            by_id[b] = _mk_track(b, [3])
            pairs.append({"a": a, "b": b, "sim": 0.72})
        return pairs, by_id

    def test_failure_isolated_and_circuit_breaker(self):
        tmp = tempfile.TemporaryDirectory(prefix="llmv2_arbfail_")
        self.addCleanup(tmp.cleanup)
        frames = [_make_image(Path(tmp.name) / ("f%d.png" % i), seed=i, size=128)
                  for i in range(4)]
        pairs, by_id = self._pairs(4)
        with mock.patch.object(llm_v2, "_vlm_arbitrate_batch",
                               side_effect=RuntimeError("batch boom")), \
             mock.patch.object(llm_v2, "_vlm_arbitrate_one",
                               side_effect=RuntimeError("HTTP 400 data_inspection_failed")):
            with self.assertRaisesRegex(RuntimeError, "连续 3 次轨迹仲裁失败"):
                llm_v2._vlm_arbitrate_pairs({"model": "fake"}, pairs, by_id, frames)

    def test_single_failure_does_not_stop_others(self):
        tmp = tempfile.TemporaryDirectory(prefix="llmv2_arbfail2_")
        self.addCleanup(tmp.cleanup)
        frames = [_make_image(Path(tmp.name) / ("f%d.png" % i), seed=i, size=128)
                  for i in range(4)]
        pairs, by_id = self._pairs(3)
        calls = []
        def one(cfg, va, vb, fr, img_cache=None, crop_root=None):
            calls.append(1)
            if len(calls) == 1:
                raise RuntimeError("HTTP 400 data_inspection_failed")
            return {"is_same": True, "confidence": 0.9, "reason": "ok"}
        with mock.patch.object(llm_v2, "_vlm_arbitrate_batch",
                               side_effect=RuntimeError("batch boom")), \
             mock.patch.object(llm_v2, "_vlm_arbitrate_one", side_effect=one):
            res = llm_v2._vlm_arbitrate_pairs({"model": "fake"}, pairs, by_id, frames)
        self.assertEqual(len(res), 3)
        self.assertGreaterEqual(len(calls), 2)
        self.assertTrue(any(r.get("is_same") for r in res))

    def test_cache_reuse_across_runs(self):
        tmp = tempfile.TemporaryDirectory(prefix="llmv2_arbcache_")
        self.addCleanup(tmp.cleanup)
        frames = [_make_image(Path(tmp.name) / ("f%d.png" % i), seed=300 + i, size=256)
                  for i in range(4)]
        pairs, by_id = self._pairs(1)
        by_id[1]["members"] = [{"fi": 0, "box": BOX_A, "confidence": "high"}]
        by_id[2]["members"] = [{"fi": 3, "box": BOX_A, "confidence": "high"}]

        class Cache:
            def __init__(self):
                self.d = {}
            def inv_cache_get(self, pid, path, sig):
                hit = self.d.get((pid, path))
                if hit and hit[0] == sig:
                    return [], {}, hit[1]
                return None
            def inv_cache_put(self, pid, path, sig, names, desc, meta=None):
                self.d[(pid, path)] = (sig, meta)
        cache = Cache()
        with mock.patch.object(llm_v2, "_vlm_arbitrate_batch",
                               return_value=[{"is_same": True, "confidence": 0.9, "reason": "s"}]) as b:
            r1 = llm_v2._vlm_arbitrate_pairs({"model": "fake"}, pairs, by_id, frames,
                                             cache=cache, pid="p")
        self.assertTrue(r1[0]["is_same"])
        self.assertGreaterEqual(b.call_count, 1)
        with mock.patch.object(llm_v2, "_vlm_arbitrate_batch",
                               side_effect=AssertionError("应使用仲裁缓存")):
            r2 = llm_v2._vlm_arbitrate_pairs({"model": "fake"}, pairs, by_id, frames,
                                             cache=cache, pid="p")
        self.assertTrue(r2[0]["is_same"])


# ---------------------------------------------------------------------------
# 4) 解析与几何分
# ---------------------------------------------------------------------------
class TestParseDetections(unittest.TestCase):
    def test_zero_to_1000_normalized_parse(self):
        obj = {"objects": [{"box": [100, 200, 300, 400], "confidence": "high"}]}
        out = _parse_detections(obj, 1000, 1000)
        self.assertEqual(len(out), 1)
        for a, b in zip(out[0]["box"], [0.1, 0.2, 0.2, 0.2]):
            self.assertAlmostEqual(a, b, places=9)

    def test_parse_aliases_and_confidence(self):
        obj = {"detections": [
            {"bbox": [0, 0, 1000, 1000], "confidence": "medium"},
            {"bbox_2d": [10, 10, 200, 200], "confidence": "weird"},
            {"box": [0, 0, 200, 200], "confidence": "high"},
            {"box": None}, {"box": [1, 2, 3]}, "junk"]}
        out = _parse_detections(obj, 0, 0)
        self.assertEqual(len(out), 2)
        self.assertEqual(out[0]["confidence"], "high")
        self.assertEqual(out[1]["confidence"], "low")

    def test_duplicate_boxes_removed(self):
        obj = {"objects": [{"box": [100, 100, 400, 400], "confidence": "high"},
                           {"box": [100, 100, 400, 400], "confidence": "low"},
                           {"box": [101, 101, 401, 401], "confidence": "high"},
                           {"box": [500, 500, 800, 800], "confidence": "high"}]}
        out = _parse_detections(obj, 1000, 1000)
        self.assertEqual(len(out), 2)

    def test_distinct_close_objects_kept(self):
        obj = {"objects": [{"box": [100, 100, 400, 400]}, {"box": [400, 100, 700, 400]}]}
        out = _parse_detections(obj, 1000, 1000)
        self.assertEqual(len(out), 2)

    def test_abnormal_inputs_return_empty(self):
        self.assertEqual(_parse_detections(None, 1000, 1000), [])
        self.assertEqual(_parse_detections("garbage", 1000, 1000), [])
        self.assertEqual(_parse_detections({"objects": "not-a-list"}, 1000, 1000), [])
        self.assertEqual(_parse_detections({"objects": []}, 1000, 1000), [])
        out = _parse_detections([{"box": [100, 100, 300, 300]}], 1000, 1000)
        self.assertEqual(len(out), 1)

    def test_norm_xywh_from_xyxy(self):
        r = _norm_xywh_from_xyxy([100, 200, 300, 400])
        for a, b in zip(r, [0.1, 0.2, 0.2, 0.2]):
            self.assertAlmostEqual(a, b)
        self.assertEqual(_norm_xywh_from_xyxy([0, 0, 1000, 1000]), [0.0, 0.0, 1.0, 1.0])
        r = _norm_xywh_from_xyxy([200, 400, 600, 800], 1000, 1000)
        for a, b in zip(r, [0.2, 0.4, 0.4, 0.4]):
            self.assertAlmostEqual(a, b)
        r = _norm_xywh_from_xyxy([-50, -50, 500, 500])
        self.assertEqual(r[0], 0.0); self.assertEqual(r[1], 0.0)
        r = _norm_xywh_from_xyxy([0.1, 0.2, 0.3, 0.4])
        for a, b in zip(r, [0.1, 0.2, 0.2, 0.2]):
            self.assertAlmostEqual(a, b)
        self.assertIsNone(_norm_xywh_from_xyxy(None))
        self.assertIsNone(_norm_xywh_from_xyxy(["x", "y", "z", "w"]))
        self.assertIsNone(_norm_xywh_from_xyxy([1, 2, 3]))
        self.assertIsNone(_norm_xywh_from_xyxy([100, 100, 102, 300]))

    def test_geom_score_none_when_mismatch(self):
        self.assertIsNone(_geom_score(BOX_A, BOX_B))
        self.assertIsNone(_geom_score(BOX_A, [0.15, 0.15, 0.02, 0.02]))
        s = _geom_score(BOX_A, list(BOX_A))
        self.assertIsNotNone(s)
        self.assertGreater(s, 0.0)
        s2 = _geom_score(BOX_A, [0.12, 0.12, 0.20, 0.20])
        self.assertLess(s2, s)


# ---------------------------------------------------------------------------
# 5) 词典
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# 6) 缺口补查
# ---------------------------------------------------------------------------
class TestGapCheck(unittest.TestCase):
    def test_gap_check_returns_box_and_uses_views_plus_target(self):
        tmp = tempfile.TemporaryDirectory(prefix="llmv2_gap_")
        self.addCleanup(tmp.cleanup)
        p = _make_image(Path(tmp.name) / "t.png", seed=1, size=128)
        asked = []
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            asked.append((prompt, len(images)))
            return {"present": True, "box": [100, 100, 400, 400], "confidence": "high"}
        views = [Image.new("RGB", (64, 64), (128, 128, 128)) for _ in range(2)]
        with _patch_llm(fake):
            res = llm_v2._gap_check({"model": "fake"}, p, views)
        self.assertIsNotNone(res)
        for a, b in zip(res["box"], [0.1, 0.1, 0.3, 0.3]):
            self.assertAlmostEqual(a, b)
        self.assertEqual(asked[0][1], 3)
        self.assertEqual(_kind(asked[0][0]), "gap")

    def test_gap_check_none_when_absent_or_low(self):
        tmp = tempfile.TemporaryDirectory(prefix="llmv2_gap2_")
        self.addCleanup(tmp.cleanup)
        p = _make_image(Path(tmp.name) / "t.png", seed=2, size=128)
        views = [Image.new("RGB", (64, 64), (128, 128, 128))]
        for ret in ({"present": False, "box": [100, 100, 400, 400]},
                    {"present": True, "box": None},
                    {"present": True, "box": [100, 100, 400, 400], "confidence": "low"}):
            with _patch_llm(lambda *a, _r=ret, **k: _r):
                self.assertIsNone(llm_v2._gap_check({"model": "fake"}, p, views))

    def test_gap_check_tolerates_list_response(self):
        tmp = tempfile.TemporaryDirectory(prefix="llmv2_gap3_")
        self.addCleanup(tmp.cleanup)
        p = _make_image(Path(tmp.name) / "t.png", seed=3, size=128)
        views = [Image.new("RGB", (64, 64), (128, 128, 128))]
        with _patch_llm(lambda *a, **k: [{"present": True, "box": [100, 100, 400, 400],
                                         "confidence": "high"}]):
            self.assertIsNotNone(llm_v2._gap_check({"model": "fake"}, p, views))
        with _patch_llm(lambda *a, **k: []):
            self.assertIsNone(llm_v2._gap_check({"model": "fake"}, p, views))


# ---------------------------------------------------------------------------
# 7) 全流程
# ---------------------------------------------------------------------------
class TestAnnotateV2EndToEnd(unittest.TestCase):
    def setUp(self):
        # 快速取消用 shutdown(wait=False)，后台线程可能短暂持文件句柄；
        # 删临时目录忽略这类竞态占用（真实运行不会边跑边删项目目录）。
        self._tmp = tempfile.TemporaryDirectory(prefix="llmv2_e2e_", ignore_cleanup_errors=True)
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _make_seq(self, n, sub="vid1"):
        return [_make_image(self.root / "images" / "video" / sub / ("f%03d.png" % i),
                            seed=i, size=400) for i in range(n)]

    def test_full_flow_two_objects_five_frames(self):
        frames = self._make_seq(5)
        n = len(frames)
        detect_calls = []
        kinds = []
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            k = _kind(prompt)
            kinds.append(k)
            if k == "detect":
                seed = _frame_seed(images[0])
                detect_calls.append(seed)
                objs = [{"box": _px(BOX_A), "confidence": "high",
                         "meta": {"kind": "盒", "material": "硬塑料", "form": "方形"}},
                        {"box": _px(BOX_B), "confidence": "high",
                         "meta": {"kind": "盒", "material": "硬塑料"}}]
                if seed % 2 == 1:
                    objs.append({"box": _px(BOX_B), "confidence": "high"})
                return {"objects": objs}
            if k == "miss":
                return {"objects": []}
            if k in ("arbitrate", "arbitrate_batch"):
                return {"results": [{"pair": 1, "is_same": False, "confidence": 0.9, "reason": "no"}]}
            if k == "gap":
                return {"present": False}
            if k == "describe":
                return {"usable": True, "name": "测试蓝盒", "desc": "蓝色盒子",
                        "meta": {"kind": "盒子"}, "distinguish": ""}
            if k == "lexicon":
                return {"classes": [{"name": "测试蓝盒", "definition": "蓝色测试盒",
                                     "aliases": ["测试蓝盒"], "confusing": ""}]}
            if k == "classify":
                return {"class": "测试蓝盒", "confidence": "high", "reason": ""}
            raise AssertionError("未知 prompt：" + prompt[:60])
        with _patch_llm(fake), _no_reid():
            res = annotate_v2({"model": "fake", "workers": 2}, frames,
                              project_root=self.root, auto_add=True, workers=2)
        self.assertEqual(len(detect_calls), n)
        self.assertEqual(sorted(detect_calls), list(range(n)))
        self.assertEqual(res["stats"]["detect_calls"], n)
        self.assertIn("测试蓝盒", res["names"])
        self.assertEqual(len(res["tracks"]), 2)
        self.assertIn("hierarchy", res)
        self.assertEqual(set(res["hierarchy"]["parent"]), set(res["names"]))
        self.assertTrue(set(res["hierarchy"]["parent"].values())
                        <= set(llm_v2.ONTOLOGY_KIND_PRESETS))
        # 找框初判属性：精看留空的字段用初判回填
        self.assertEqual(res["meta"]["测试蓝盒"]["material"], "硬塑料")
        self.assertEqual(res["meta"]["测试蓝盒"]["form"], "方形")
        for tr in res["tracks"]:
            self.assertEqual(tr["class"], "测试蓝盒")
            self.assertEqual(len(tr["members"]), n)
        self.assertEqual(len(res["frames"]), n)
        for nm, boxes in res["frames"].items():
            self.assertEqual(len(boxes), 2, nm)
        self.assertEqual(kinds.count("gap"), 0)
        self.assertEqual(kinds.count("classify"), 2)
        self.assertEqual(kinds.count("describe"), 2)
        self.assertEqual(kinds.count("lexicon"), 1)
        # 回流权重与统计
        self.assertEqual(res["feedback"]["weights"], {"human": 1.0, "vlm": 0.7, "auto": 0.3})
        self.assertIn("auto_merges", res["stats"])

    def test_miss_pass_adds_non_overlapping_box(self):
        frames = self._make_seq(2, sub="vid_miss")
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            k = _kind(prompt)
            if k == "detect":
                return {"objects": [{"box": _px(BOX_A), "confidence": "high"}]}
            if k == "miss":
                return {"objects": [{"box": _px(BOX_B), "confidence": "high"}]}
            if k in ("arbitrate", "arbitrate_batch"):
                return {"results": [{"pair": 1, "is_same": False, "confidence": 0.9, "reason": ""}]}
            if k == "gap":
                return {"present": False}
            if k == "describe":
                return {"usable": True, "name": "测试蓝盒", "desc": "", "meta": {}, "distinguish": ""}
            if k == "lexicon":
                return {"classes": [{"name": "测试蓝盒", "definition": "",
                                     "aliases": ["测试蓝盒"], "confusing": ""}]}
            if k == "classify":
                return {"class": "测试蓝盒", "confidence": "high", "reason": ""}
            raise AssertionError(k)
        with _patch_llm(fake), _no_reid():
            res = annotate_v2({"model": "fake", "workers": 2}, frames,
                              project_root=self.root, auto_add=True, workers=2)
        for nm, boxes in res["frames"].items():
            self.assertEqual(len(boxes), 2, nm)

    def test_describe_single_view_rescue_when_combined_unusable(self):
        frames = self._make_seq(3, sub="vid_rescue")
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            k = _kind(prompt)
            if k == "detect":
                return {"objects": [{"box": _px(BOX_A), "confidence": "high"}]}
            if k == "miss":
                return {"objects": []}
            if k in ("arbitrate", "arbitrate_batch"):
                return {"results": [{"pair": 1, "is_same": False, "confidence": 0.9, "reason": ""}]}
            if k == "gap":
                return {"present": False}
            if k == "describe":
                if len(images) > 1:
                    return {"usable": False, "name": "", "desc": "", "meta": {}, "distinguish": ""}
                return {"usable": True, "name": "测试蓝盒", "desc": "", "meta": {}, "distinguish": ""}
            if k == "lexicon":
                return {"classes": [{"name": "测试蓝盒", "definition": "",
                                     "aliases": ["测试蓝盒"], "confusing": ""}]}
            if k == "classify":
                return {"class": "测试蓝盒", "confidence": "high", "reason": ""}
            if k == "confirm":
                return {"same_kind": True, "reason": ""}
            raise AssertionError(k)
        with _patch_llm(fake), _no_reid():
            res = annotate_v2({"model": "fake", "workers": 2}, frames,
                              project_root=self.root, auto_add=True, workers=2)
        self.assertEqual(len(res["tracks"]), 1)
        tr = res["tracks"][0]
        self.assertEqual(tr["class"], "测试蓝盒")
        self.assertIn("多视图描述不一致，按单视图采纳", tr["review"])
        # 切图存档前置到框框环节：视角直接引用检测裁剪 + 物料参考图
        self.assertIn("测试蓝盒", res["refs"])
        v0 = tr["views"][0]
        self.assertTrue(v0.get("crop"))
        self.assertTrue(v0["crop"].startswith("crops/d_"))
        self.assertTrue((self.root / v0["crop"]).exists())
        self.assertTrue((self.root / res["refs"]["测试蓝盒"]).exists())

    def test_visual_confirm_flags_mismatch_with_reference(self):
        frames = self._make_seq(2, sub="vid_confirm")
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            k = _kind(prompt)
            if k == "detect":
                return {"objects": [{"box": _px(BOX_A), "confidence": "high"}]}
            if k == "miss":
                return {"objects": []}
            if k in ("arbitrate", "arbitrate_batch"):
                return {"results": [{"pair": 1, "is_same": False, "confidence": 0.9, "reason": ""}]}
            if k == "gap":
                return {"present": False}
            if k == "describe":
                return {"usable": True, "name": "测试蓝盒", "desc": "", "meta": {}, "distinguish": ""}
            if k == "lexicon":
                return {"classes": [{"name": "测试蓝盒", "definition": "",
                                     "aliases": ["测试蓝盒"], "confusing": ""}]}
            if k == "classify":
                return {"class": "测试蓝盒", "confidence": "low", "reason": ""}
            if k == "confirm":
                self.assertEqual(len(images), 2)
                return {"same_kind": False, "reason": "本质不同"}
            raise AssertionError(k)
        with _patch_llm(fake), _no_reid():
            res = annotate_v2({"model": "fake", "workers": 2}, frames,
                              project_root=self.root, auto_add=True, workers=2)
        tr = res["tracks"][0]
        self.assertEqual(tr["class"], "测试蓝盒")
        self.assertIn("视觉复核与参考图不符", tr["review"])

    def _zoom_base_fake(self, classify_conf="low", lexicon=None):
        lexicon = lexicon or [{"name": "测试蓝盒", "definition": "蓝色测试盒",
                               "aliases": ["测试蓝盒"], "confusing": ""}]
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            k = _kind(prompt)
            if k == "detect":
                return {"objects": [{"box": _px(BOX_A), "confidence": "high"}]}
            if k == "miss":
                return {"objects": []}
            if k in ("arbitrate", "arbitrate_batch"):
                return {"results": [{"pair": 1, "is_same": False, "confidence": 0.9, "reason": ""}]}
            if k == "gap":
                return {"present": False}
            if k == "describe":
                return {"usable": True, "name": "测试蓝盒", "desc": "蓝色盒子",
                        "meta": {}, "distinguish": ""}
            if k == "lexicon":
                return {"classes": lexicon}
            if k == "classify":
                return {"class": "测试蓝盒", "confidence": classify_conf, "reason": ""}
            if k == "confirm":
                return {"same_kind": True, "reason": ""}
            raise AssertionError(k)
        return fake

    def test_zoom_refine_reads_label_into_desc(self):
        frames = self._make_seq(2, sub="vid_zoom")
        calls = []
        def fake_focus(cfg, im, rect, **kw):
            calls.append(kw)
            return {"name": "测试蓝盒", "desc": "", "meta": {},
                    "label": {"text": "S123"}, "zooms": 1}
        with _patch_llm(self._zoom_base_fake()), _no_reid(), \
                mock.patch.object(llm_v2._llm, "_focus_one", fake_focus):
            res = annotate_v2({"model": "fake", "workers": 2}, frames,
                              project_root=self.root, auto_add=True, workers=2)
        tr = res["tracks"][0]
        self.assertEqual(tr["class"], "测试蓝盒")
        self.assertIn("zoom 读标：S123", tr["review"])
        self.assertIn("标签：S123", res["desc"]["测试蓝盒"])
        self.assertTrue(calls)
        for kw in calls:
            self.assertEqual(kw.get("max_zooms"), 2)

    def test_zoom_refine_reclassifies_when_reads_agree(self):
        frames = self._make_seq(2, sub="vid_zoom_cls")
        lex = [{"name": "测试蓝盒", "definition": "", "aliases": ["测试蓝盒"], "confusing": ""},
               {"name": "测试红盒", "definition": "", "aliases": ["测试红盒"], "confusing": ""}]
        def fake_focus(cfg, im, rect, **kw):
            return {"name": "测试红盒", "desc": "", "meta": {}, "label": {"text": ""}, "zooms": 0}
        with _patch_llm(self._zoom_base_fake(lexicon=lex)), _no_reid(), \
                mock.patch.object(llm_v2._llm, "_focus_one", fake_focus):
            res = annotate_v2({"model": "fake", "workers": 2}, frames,
                              project_root=self.root, auto_add=True, workers=2)
        tr = res["tracks"][0]
        self.assertEqual(tr["class"], "测试红盒")
        self.assertIn("zoom 精看改判", tr["review"])

    def test_zoom_skips_high_confidence_tracks(self):
        frames = self._make_seq(2, sub="vid_zoom_hi")
        def boom(cfg, im, rect, **kw):
            raise AssertionError("高置信轨迹不应启用 zoom 精看")
        with _patch_llm(self._zoom_base_fake(classify_conf="high")), _no_reid(), \
                mock.patch.object(llm_v2._llm, "_focus_one", boom):
            res = annotate_v2({"model": "fake", "workers": 2}, frames,
                              project_root=self.root, auto_add=True, workers=2)
        self.assertEqual(res["tracks"][0]["class"], "测试蓝盒")

    def test_zoom_label_conflict_stays_empty(self):
        frames = self._make_seq(2, sub="vid_zoom_conf")
        n = [0]
        def fake_focus(cfg, im, rect, **kw):
            n[0] += 1
            return {"name": "测试蓝盒", "desc": "", "meta": {},
                    "label": {"text": "A" if n[0] == 1 else "B"}, "zooms": 0}
        with _patch_llm(self._zoom_base_fake()), _no_reid(), \
                mock.patch.object(llm_v2._llm, "_focus_one", fake_focus):
            res = annotate_v2({"model": "fake", "workers": 2}, frames,
                              project_root=self.root, auto_add=True, workers=2)
        tr = res["tracks"][0]
        self.assertFalse(any(r.startswith("zoom 读标") for r in tr["review"]))
        self.assertNotIn("标签：", res["desc"]["测试蓝盒"])

    def test_zoom_failure_reason_recorded(self):
        frames = self._make_seq(2, sub="vid_zoom_fail")
        def boom(cfg, im, rect, **kw):
            raise RuntimeError("HTTP 400 data_inspection_failed")
        with _patch_llm(self._zoom_base_fake()), _no_reid(), \
                mock.patch.object(llm_v2._llm, "_focus_one", boom):
            res = annotate_v2({"model": "fake", "workers": 2}, frames,
                              project_root=self.root, auto_add=True, workers=2)
        tr = res["tracks"][0]
        self.assertTrue(any(r.startswith("zoom 精看失败：") for r in tr["review"]))

    def test_gap_check_adds_gap_member_into_track(self):
        frames = self._make_seq(4, sub="vid_gap")
        gap_calls = []
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            k = _kind(prompt)
            if k == "detect":
                seed = _frame_seed(images[0])
                if seed in (0, 3):
                    return {"objects": [{"box": _px(BOX_A), "confidence": "high"}]}
                return {"objects": []}
            if k == "miss":
                return {"objects": []}
            if k == "arbitrate_batch":
                return {"results": [{"pair": i + 1, "is_same": False, "confidence": 0.9, "reason": "不同"}
                                    for i in range(len(images) // 2)]}
            if k == "arbitrate":
                return {"is_same": False, "confidence": 0.9, "reason": "不同"}
            if k == "gap":
                gap_calls.append(len(images))
                return {"present": True, "box": [150, 150, 350, 350], "confidence": "high"}
            if k == "describe":
                return {"usable": True, "name": "测试蓝盒", "desc": "蓝色盒子", "meta": {}, "distinguish": ""}
            if k == "lexicon":
                return {"classes": [{"name": "测试蓝盒", "definition": "蓝色测试盒",
                                     "aliases": ["测试蓝盒"], "confusing": ""}]}
            if k == "classify":
                return {"class": "测试蓝盒", "confidence": "high", "reason": ""}
            raise AssertionError("未知 prompt：" + prompt[:60])
        with _patch_llm(fake), _no_reid():
            res = annotate_v2({"model": "fake", "workers": 2}, frames,
                              project_root=self.root, auto_add=True, workers=2)
        self.assertGreaterEqual(len(gap_calls), 1)
        self.assertEqual(res["stats"]["gap_checks"], len(gap_calls))
        self.assertEqual(res["stats"]["gap_filled"], len(gap_calls))
        member_frames = [m["frame"] for tr in res["tracks"] for m in tr["members"]]
        self.assertTrue(any(m.endswith("f001.png") for m in member_frames), member_frames)
        self.assertTrue(any(m.endswith("f002.png") for m in member_frames), member_frames)
        for tr in res["tracks"]:
            fis = [m["frame"] for m in tr["members"]]
            self.assertEqual(fis, sorted(fis))

    def test_progress_done_never_exceeds_total(self):
        import threading
        import time
        frames = self._make_seq(4, sub="vid_prog")
        prog = {}
        snaps = []
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            k = _kind(prompt)
            if k == "detect":
                return {"objects": [{"box": _px(BOX_A), "confidence": "high"}]}
            if k == "miss":
                return {"objects": []}
            if k in ("arbitrate", "arbitrate_batch"):
                return {"results": [{"pair": 1, "is_same": False, "confidence": 0.9, "reason": ""}]}
            if k == "gap":
                return {"present": False}
            if k == "describe":
                return {"usable": True, "name": "盒", "desc": "", "meta": {}, "distinguish": ""}
            if k == "lexicon":
                return {"classes": [{"name": "盒", "definition": "", "aliases": ["盒"], "confusing": ""}]}
            if k == "classify":
                return {"class": "盒", "confidence": "high", "reason": ""}
            raise AssertionError(k)
        def watcher():
            for _ in range(200):
                if prog:
                    snaps.append((prog.get("done", 0), prog.get("total", 1)))
                if prog.get("stage") == "done":
                    break
                time.sleep(0.002)
        with _patch_llm(fake), _no_reid():
            t = threading.Thread(target=watcher); t.start()
            annotate_v2({"model": "fake", "workers": 2}, frames,
                        project_root=self.root, auto_add=True, workers=2, progress=prog)
            t.join()
        for done, total in snaps:
            self.assertLessEqual(done, max(1, total), (done, total))

    def test_cancel_raises_and_writes_nothing(self):
        frames = self._make_seq(3, sub="vid_cancel")
        cancel = __import__("threading").Event()
        cancel.set()
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            return {"objects": []}
        with _patch_llm(fake), _no_reid():
            with self.assertRaises(llm_v2._Cancelled):
                annotate_v2({"model": "fake", "workers": 2}, frames,
                            project_root=self.root, cancel=cancel)


# ---------------------------------------------------------------------------
# 8) 闭集分类
# ---------------------------------------------------------------------------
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

    def test_content_audit_gives_up_after_retries(self):
        err = RuntimeError('HTTP 400 {"error":{"code":"data_inspection_failed"}}')
        with mock.patch.object(llm_v2, "llm_chat", side_effect=err) as chat, \
                mock.patch.object(llm_v2.time, "sleep", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "重试 2 次"):
                llm_v2._ask_json({"model": "fake"}, "x", [])
        self.assertEqual(chat.call_count, 3)


class TestOntologyWiring(unittest.TestCase):
    def test_guide_wired_into_describe_and_lexicon(self):
        for p in (llm_v2.DESCRIBE_PROMPT, llm_v2.LEXICON_PROMPT):
            self.assertIn("本体论规范", p)
            self.assertIn("叉号标签", p)  # 标签按内容命名的硬关系
            self.assertIn("偶然属性", p)

    def test_detect_liner_scope_separates_integral_dividers(self):
        self.assertIn("可独立取出", llm_v2.DETECT_PROMPT)
        self.assertIn("一体成型", llm_v2.DETECT_PROMPT)
        self.assertIn("一体成型", llm_v2.DESCRIBE_PROMPT)
        self.assertIn("一体成型", llm_v2.DETECT_MISS_PROMPT)


class TestArchiveManualCrops(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="manual_crops_", ignore_cleanup_errors=True)
        self.root = Path(self._tmp.name)
        self.img = _make_image(self.root / "images" / "video" / "v1" / "m001.png", seed=3)

    def tearDown(self):
        self._tmp.cleanup()

    def test_crops_and_missing_refs_filled_without_overwrite(self):
        entries = [("白色泡沫衬垫", BOX_A), ("牛皮纸包装包裹", BOX_B), ("", BOX_A)]
        nc, nr = llm_v2.archive_manual_crops(self.root, self.img, entries)
        self.assertEqual((nc, nr), (2, 2))
        self.assertTrue((self.root / "crops" / "manual_m001_0.jpg").exists())
        self.assertTrue((self.root / "material_refs" / "白色泡沫衬垫.jpg").exists())
        # 再次保存：切图照存，已有参考图不覆盖
        before = (self.root / "material_refs" / "白色泡沫衬垫.jpg").read_bytes()
        nc2, nr2 = llm_v2.archive_manual_crops(self.root, self.img, entries[:1])
        self.assertEqual((nc2, nr2), (1, 0))
        self.assertEqual((self.root / "material_refs" / "白色泡沫衬垫.jpg").read_bytes(), before)

    def test_no_project_root_is_noop(self):
        self.assertEqual(llm_v2.archive_manual_crops(None, self.img, [("甲", BOX_A)]), (0, 0))


class TestDetectMeta(unittest.TestCase):
    def test_parse_meta_and_truncate(self):
        obj = {"objects": [{"box": [100, 100, 300, 300], "confidence": "high",
                            "meta": {"kind": "盒", "material": "x" * 60, "form": ""}}]}
        out = _parse_detections(obj, 1000, 1000)
        self.assertEqual(out[0]["meta"]["kind"], "盒")
        self.assertEqual(len(out[0]["meta"]["material"]), 40)
        self.assertNotIn("form", out[0]["meta"])

    def test_parse_missing_or_bad_meta(self):
        out = _parse_detections(
            {"objects": [{"box": [100, 100, 300, 300], "meta": "bad"}]}, 1000, 1000)
        self.assertEqual(out[0]["meta"], {})

    def test_tracklet_inherits_meta(self):
        dets = [{"box": list(BOX_A), "confidence": "high", "meta": {"kind": "盒"}}]
        tks = llm_v2.build_geometry_tracklets([dets, dets])
        self.assertEqual(tks[0]["members"][0]["meta"], {"kind": "盒"})
        self.assertEqual(tks[0]["members"][1]["meta"], {"kind": "盒"})

    def test_initial_meta_picks_largest_area(self):
        tr = {"members": [
            {"box": [0, 0, 0.1, 0.1], "meta": {"kind": "小"}},
            {"box": [0, 0, 0.5, 0.5], "meta": {"kind": "大"}},
            {"box": [0, 0, 0.9, 0.9], "meta": {}}]}
        self.assertEqual(llm_v2._track_initial_meta(tr), {"kind": "大"})
        self.assertEqual(llm_v2._track_initial_meta({"members": []}), {})

    def test_detect_prompt_includes_kinds_and_meta(self):
        p = llm_v2.build_detect_prompt(kinds=("盒", "其他"))
        self.assertIn("盒、其他", p)
        self.assertIn("meta", llm_v2.DETECT_PROMPT)
        self.assertIn("meta", llm_v2.DETECT_MISS_PROMPT)


class TestDetectCrops(unittest.TestCase):
    def test_save_idempotent_and_member_inherits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img = root / "m001.png"
            Image.new("RGB", (400, 300), (200, 180, 160)).save(img)
            dets = [{"box": [0.1, 0.1, 0.3, 0.3], "confidence": "high"}]
            llm_v2._save_frame_crops(img, "m001.png", dets, root)
            cp = dets[0]["crop"]
            self.assertTrue(cp.startswith("crops/d_"))
            self.assertTrue((root / cp).exists())
            mtime = (root / cp).stat().st_mtime_ns
            llm_v2._save_frame_crops(img, "m001.png", dets, root)
            self.assertEqual((root / cp).stat().st_mtime_ns, mtime)
            tks = llm_v2.build_geometry_tracklets([dets])
            self.assertEqual(tks[0]["members"][0]["crop"], cp)

    def test_no_project_root_skips_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            img = Path(tmp) / "m001.png"
            Image.new("RGB", (400, 300), (200, 180, 160)).save(img)
            dets = [{"box": [0.1, 0.1, 0.3, 0.3], "confidence": "high"}]
            llm_v2._save_frame_crops(img, "m001.png", dets, None)
            self.assertIsNone(dets[0].get("crop"))


class TestNormalizeKind(unittest.TestCase):
    def test_exact_preset_kept(self):
        self.assertEqual(llm_v2.normalize_kind("泡沫", "任意"), "泡沫")

    def test_name_suffix_beats_raw_substring(self):
        self.assertEqual(llm_v2.normalize_kind("包装辅材", "白色泡沫衬垫"), "衬垫")

    def test_compound_raw_falls_to_substring(self):
        self.assertEqual(llm_v2.normalize_kind("五金配件/家具组件", "塑料家具连接件"), "配件")

    def test_missing_raw_uses_name_suffix(self):
        self.assertEqual(llm_v2.normalize_kind("", "纸箱"), "箱")

    def test_synonym_maps_to_preset(self):
        self.assertEqual(llm_v2.normalize_kind("零部件", "白色塑料铰链"), "合页")

    def test_unmatched_goes_other(self):
        self.assertEqual(llm_v2.normalize_kind("日用品", "塑料伞架"), "其他")

    def test_custom_vocab_exact_and_suffix(self):
        kinds = ("伞架", "容器", "其他")
        self.assertEqual(llm_v2.normalize_kind("伞架", "任意", kinds), "伞架")
        self.assertEqual(llm_v2.normalize_kind("日用品", "塑料伞架", kinds), "伞架")
        self.assertEqual(llm_v2.normalize_kind("泡沫", "白色泡沫", kinds), "其他")

    def test_synonym_skipped_when_target_removed(self):
        kinds = tuple(p for p in llm_v2.ONTOLOGY_KIND_PRESETS if p != "合页")
        self.assertEqual(llm_v2.normalize_kind("零部件", "白色塑料铰链", kinds), "其他")


class TestBuildHierarchy(unittest.TestCase):
    def test_groups_by_normalized_preset(self):
        h = llm_v2.build_hierarchy(
            ["牛皮纸包装包裹", "纸包包裹", "白色泡沫", "纸箱", "标签"],
            {"牛皮纸包装包裹": {"kind": "包"}, "纸包包裹": {"kind": "包"},
             "白色泡沫": {"kind": "泡沫"}, "纸箱": {}, "标签": {"kind": "标签"}})
        self.assertEqual(h["groups"], {"包": ["牛皮纸包装包裹", "纸包包裹"],
                                       "泡沫": ["白色泡沫"], "箱": ["纸箱"],
                                       "标签": ["标签"]})
        self.assertEqual(h["ungrouped"], [])
        self.assertEqual(h["parent"]["纸箱"], "箱")

    def test_unmatched_preset_goes_ungrouped(self):
        h = llm_v2.build_hierarchy(["塑料伞架"], {"塑料伞架": {"kind": "日用品"}})
        self.assertEqual(h["ungrouped"], ["塑料伞架"])
        self.assertEqual(h["groups"], {})

    def test_empty_names_gives_empty_tree(self):
        h = llm_v2.build_hierarchy([], {})
        self.assertEqual(h, {"parent": {}, "groups": {}, "ungrouped": []})

    def test_custom_vocab_groups_new_kind(self):
        h = llm_v2.build_hierarchy(["塑料伞架"], {"塑料伞架": {"kind": "日用品"}},
                                   kinds=("伞架", "其他"))
        self.assertEqual(h["groups"], {"伞架": ["塑料伞架"]})
        self.assertEqual(h["ungrouped"], [])


class TestProposeNewKinds(unittest.TestCase):
    def test_raw_kind_proposed_when_valid(self):
        self.assertEqual(
            llm_v2.propose_new_kinds(["塑料伞架"], {"塑料伞架": {"kind": "日用品"}}),
            ["日用品"])

    def test_name_suffix_fallback(self):
        self.assertEqual(
            llm_v2.propose_new_kinds(["塑料伞架"], {"塑料伞架": {"kind": "物料"}}),
            ["伞架"])
        self.assertEqual(llm_v2.propose_new_kinds(["塑料伞架"], {}), ["伞架"])

    def test_covered_classes_not_proposed(self):
        self.assertEqual(
            llm_v2.propose_new_kinds(["纸箱", "白色泡沫"],
                                     {"纸箱": {"kind": "箱"}, "白色泡沫": {"kind": "泡沫"}}),
            [])

    def test_dedupe_and_exclude_other_and_classname(self):
        meta = {"甲伞架": {"kind": "日用品"}, "乙伞架": {"kind": "日用品"},
                "丙": {"kind": "丙"}}
        self.assertEqual(llm_v2.propose_new_kinds(["甲伞架", "乙伞架", "丙"], meta),
                         ["日用品"])

    def test_compound_raw_falls_to_name_suffix(self):
        self.assertEqual(
            llm_v2.propose_new_kinds(["塑料伞架"], {"塑料伞架": {"kind": "日用/杂货"}}),
            ["伞架"])


class TestValidateOntology(unittest.TestCase):
    def test_flags_accidental_color_length_and_empty_meta(self):
        issues = llm_v2.validate_ontology(
            ["白色泡沫衬垫", "盒", "正常纸箱"],
            {"正常纸箱": "瓦楞纸箱"},
            {"正常纸箱": {"kind": "箱"}},
            baseline=[])
        by = {d["name"]: d["issues"] for d in issues}
        self.assertIn("白色泡沫衬垫", by)
        self.assertTrue(any("偶然属性词" in i for i in by["白色泡沫衬垫"]))
        self.assertIn("盒", by)
        self.assertTrue(any("长度" in i for i in by["盒"]))
        self.assertTrue(any("全空" in i for i in by["盒"]))
        self.assertNotIn("正常纸箱", by)

    def test_baseline_classes_skipped(self):
        self.assertEqual(llm_v2.validate_ontology(["白色泡沫衬垫"], {}, {},
                                                  baseline=["白色泡沫衬垫"]), [])

    def test_kind_missing_or_not_abstract_flagged(self):
        issues = llm_v2.validate_ontology(
            ["新类甲", "新类乙", "新类丙"], {},
            {"新类乙": {"kind": "新类乙"}, "新类丙": {"kind": "包装辅材/建材"}},
            baseline=[])
        by = {d["name"]: d["issues"] for d in issues}
        self.assertTrue(any("上位品类词" in i for i in by["新类甲"]))
        self.assertTrue(any("上位抽象" in i for i in by["新类乙"]))
        self.assertTrue(any("品类词表" in i for i in by["新类丙"]))

    def test_custom_vocab_accepts_new_kind(self):
        issues = llm_v2.validate_ontology(
            ["塑料伞架"], {}, {"塑料伞架": {"kind": "伞架"}},
            baseline=[], kinds=("伞架", "其他"))
        self.assertEqual(issues, [])

    def test_label_carrier_must_name_by_content(self):
        issues = llm_v2.validate_ontology(
            ["圆形标签", "叉号标签"], {},
            {"叉号标签": {"kind": "标签"}}, baseline=[])
        by = {d["name"]: d["issues"] for d in issues}
        self.assertIn("圆形标签", by)
        self.assertTrue(any("承载内容" in i for i in by["圆形标签"]))
        self.assertNotIn("叉号标签", by)


if __name__ == "__main__":
    unittest.main(verbosity=2)
