# -*- coding: utf-8 -*-
r"""llm_v2 单元测试（不联网；所有 LLM 调用均被 patch）。

运行：  D:\app\anaconda\python.exe -m unittest discover -s D:\diy\aisop\code\trainer\tests -p "test_llm_v2.py" -v
"""
from __future__ import annotations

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
    _geom_score, _norm_xywh_from_xyxy, _parse_detections, annotate_v2,
    build_dictionary, build_geometry_tracklets, stitch_tracklets)

# 1000x1000 画布上的归一化框（x, y, w, h）；尺寸足够大以便真实裁剪 >= 8px
BOX_A = [0.10, 0.10, 0.20, 0.20]
BOX_B = [0.60, 0.60, 0.20, 0.20]


def _det(box, conf="high"):
    return {"box": list(box), "confidence": conf}


def _px(box):
    """归一化 x,y,w,h -> 0~1000 的 xyxy。"""
    x, y, w, h = box
    return [int(round(x * 1000)), int(round(y * 1000)),
            int(round((x + w) * 1000)), int(round((y + h) * 1000))]


def _make_image(path, seed=0, size=256):
    """合成带随机纹理的图；像素 (0,0) 的 R 通道存 seed，供 fake 找框识别帧。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1000 + seed)
    arr = rng.integers(0, 200, size=(size, size, 3), dtype=np.uint8)
    arr[0, 0] = (seed, 7, 7)
    Image.fromarray(arr, "RGB").save(path)
    return path


def _frame_seed(im):
    return int(np.asarray(im.convert("RGB"))[0, 0, 0])


def _patch_llm(fake):
    """patch _ask_json；底层 llm_chat 换成直接抛错，确保不触网。"""
    def bad_chat(*a, **k):
        raise AssertionError("测试中不应发生真实 LLM 调用")
    return mock.patch.multiple(llm_v2, _ask_json=fake, llm_chat=bad_chat)


def _kind(prompt):
    if prompt.startswith("你是目标检测标注员"):
        return "detect"
    if "轨迹 A" in prompt and "轨迹 B" in prompt:
        return "reid"
    if "待检查帧" in prompt and "参考中的同一个物体" in prompt:
        return "gap"
    if "候选类别名" in prompt:
        return "describe"
    if "规范类别词典" in prompt and "候选类别" in prompt:
        return "lexicon"
    if "唯一类别" in prompt:
        return "classify"
    return "unknown"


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
        # 帧 1 漏读：fi 0 -> fi 2，差值 2 <= geom_gap
        fds = [[_det(BOX_A)], [], [_det(BOX_A)]]
        tracks = build_geometry_tracklets(fds, geom_gap=2)
        self.assertEqual(len(tracks), 1)
        self.assertEqual([m["fi"] for m in tracks[0]["members"]], [0, 2])
        self.assertEqual((tracks[0]["start"], tracks[0]["end"]), (0, 2))

    def test_gap_of_one_frame_links(self):
        fds = [[_det(BOX_A)], [], [_det(BOX_A)], [_det(BOX_A)]]
        tracks = build_geometry_tracklets(fds, geom_gap=2)
        self.assertEqual(len(tracks), 1)
        self.assertEqual([m["fi"] for m in tracks[0]["members"]], [0, 2, 3])

    def test_long_gap_splits_into_two_tracks(self):
        fds = [[_det(BOX_A)], [], [], [_det(BOX_A)]]  # 差值 3 > 2
        tracks = build_geometry_tracklets(fds, geom_gap=2)
        self.assertEqual(len(tracks), 2)
        self.assertEqual([m["fi"] for m in tracks[0]["members"]], [0])
        self.assertEqual([m["fi"] for m in tracks[1]["members"]], [3])
        self.assertEqual((tracks[0]["start"], tracks[0]["end"]), (0, 0))
        self.assertEqual((tracks[1]["start"], tracks[1]["end"]), (3, 3))

    def test_bigger_gap_splits(self):
        fds = [[_det(BOX_A)], [], [], [], [_det(BOX_A)]]
        tracks = build_geometry_tracklets(fds, geom_gap=2)
        self.assertEqual(len(tracks), 2)

    def test_adjacent_objects_do_not_merge(self):
        left = [0.10, 0.10, 0.20, 0.20]
        right = [0.26, 0.12, 0.20, 0.20]
        # 每帧两个框，且输出顺序交替，检验 1:1 匹配不串
        fds = []
        for t in range(6):
            fds.append([_det(right), _det(left)] if t % 2 else [_det(left), _det(right)])
        tracks = build_geometry_tracklets(fds)
        self.assertEqual(len(tracks), 2)
        for tr in tracks:
            self.assertEqual([m["fi"] for m in tr["members"]], [0, 1, 2, 3, 4, 5])
        firsts = sorted(tr["members"][0]["box"] for tr in tracks)
        self.assertEqual(firsts, sorted([left, right]))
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
# 2) 短轨拼接
# ---------------------------------------------------------------------------
class TestStitchTracklets(unittest.TestCase):
    def _tracks(self):
        return [
            {"uid": 0, "start": 0, "end": 1, "members": [
                {"fi": 0, "box": BOX_A, "confidence": "high"},
                {"fi": 1, "box": BOX_A, "confidence": "high"}], "links": []},
            {"uid": 1, "start": 4, "end": 5, "members": [
                {"fi": 4, "box": BOX_A, "confidence": "low"},
                {"fi": 5, "box": BOX_A, "confidence": "high"}], "links": []},
        ]

    def test_same_true_merges_members_and_updates_end(self):
        tracks = self._tracks()
        calls = []
        def fake(cfg, frames, a, b, vc):
            calls.append((a["uid"], b["uid"]))
            return {"same": True, "confidence": "high", "reason": "同一物体"}
        with mock.patch.object(llm_v2, "_reid_tracklets", side_effect=fake):
            out, merges = stitch_tracklets({"model": "fake"},
                                           ["f0", "f1", "f2", "f3", "f4", "f5"], tracks)
        self.assertEqual(merges, 1)
        self.assertEqual(len(out), 1)
        tr = out[0]
        self.assertEqual([m["fi"] for m in tr["members"]], [0, 1, 4, 5])
        self.assertEqual([m["confidence"] for m in tr["members"]], ["high", "high", "low", "high"])
        self.assertEqual((tr["start"], tr["end"]), (0, 5))
        self.assertEqual(tr["links"][-1]["to"], 1)
        self.assertEqual(tr["links"][-1]["gap"], 3)
        self.assertEqual(len(calls), 1)

    def test_members_union_is_sorted_with_interleaved_gap_chains(self):
        def mk(uid, fis):
            return {"uid": uid, "start": fis[0], "end": fis[-1],
                    "members": [{"fi": i, "box": BOX_A, "confidence": "high"} for i in fis], "links": []}
        tracks = [mk(0, [0, 1]), mk(1, [7, 8]), mk(2, [4])]
        with mock.patch.object(llm_v2, "_reid_tracklets",
                               return_value={"same": True, "confidence": "high", "reason": "ok"}):
            out, merges = stitch_tracklets({"model": "fake"}, [str(i) for i in range(10)], tracks)
        self.assertEqual(merges, 2)
        self.assertEqual(len(out), 1)
        self.assertEqual([m["fi"] for m in out[0]["members"]], [0, 1, 4, 7, 8])
        self.assertEqual((out[0]["start"], out[0]["end"]), (0, 8))

    def test_same_false_does_not_merge(self):
        tracks = self._tracks()
        with mock.patch.object(llm_v2, "_reid_tracklets",
                               return_value={"same": False, "confidence": "high", "reason": "不同"}):
            out, merges = stitch_tracklets({"model": "fake"},
                                           ["f0", "f1", "f2", "f3", "f4", "f5"], tracks)
        self.assertEqual(merges, 0)
        self.assertEqual(len(out), 2)
        self.assertEqual([m["fi"] for m in out[0]["members"]], [0, 1])
        self.assertEqual([m["fi"] for m in out[1]["members"]], [4, 5])

    def test_overlapping_tracks_are_not_candidates(self):
        tracks = [
            {"uid": 0, "start": 0, "end": 2, "members": [
                {"fi": i, "box": BOX_A, "confidence": "high"} for i in (0, 1, 2)], "links": []},
            {"uid": 1, "start": 1, "end": 3, "members": [
                {"fi": i, "box": BOX_A, "confidence": "high"} for i in (1, 2, 3)], "links": []},
        ]
        called = []
        with mock.patch.object(llm_v2, "_reid_tracklets",
                               side_effect=lambda *a, **k: (called.append(1) or {"same": True})):
            out, merges = stitch_tracklets({"model": "fake"}, ["f0", "f1", "f2", "f3"], tracks)
        self.assertEqual(called, [])
        self.assertEqual(merges, 0)
        self.assertEqual(len(out), 2)

    def test_overlap_boundary_touch_is_not_candidate(self):
        # b.start == a.end（共享一帧）也不允许：必须 b["start"] > a["end"]
        tracks = [
            {"uid": 0, "start": 0, "end": 1, "members": [
                {"fi": i, "box": BOX_A, "confidence": "high"} for i in (0, 1)], "links": []},
            {"uid": 1, "start": 1, "end": 2, "members": [
                {"fi": i, "box": BOX_A, "confidence": "high"} for i in (1, 2)], "links": []},
        ]
        with mock.patch.object(llm_v2, "_reid_tracklets", side_effect=AssertionError("不应调用")):
            out, merges = stitch_tracklets({"model": "fake"}, ["f0", "f1", "f2"], tracks)
        self.assertEqual(merges, 0)
        self.assertEqual(len(out), 2)

    def test_stitch_uses_mocked_ask_json_end_to_end(self):
        tmp = tempfile.mkdtemp(prefix="llmv2_reid_")
        frames = []
        for i in range(6):
            frames.append(_make_image(Path(tmp) / ("f%02d.png" % i), seed=100 + i, size=128))
        tracks = self._tracks()
        asked = []

        def fake(cfg, prompt, images, timeout=120):
            asked.append(prompt)
            self.assertEqual(_kind(prompt), "reid", prompt[:30])
            return {"same": True, "confidence": "high", "reason": "纹路一致"}

        with _patch_llm(fake):
            out, merges = stitch_tracklets({"model": "fake"}, frames, tracks)
        self.assertEqual(merges, 1)
        self.assertEqual(len(out), 1)
        self.assertEqual([m["fi"] for m in out[0]["members"]], [0, 1, 4, 5])
        self.assertEqual(len(asked), 1)


# ---------------------------------------------------------------------------
# 3) 解析与几何分
# ---------------------------------------------------------------------------
class TestParseDetections(unittest.TestCase):
    def test_zero_to_1000_normalized_parse(self):
        obj = {"objects": [{"box": [100, 200, 300, 400], "confidence": "high"}]}
        out = _parse_detections(obj, 1000, 1000)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["confidence"], "high")
        for a, b in zip(out[0]["box"], [0.1, 0.2, 0.2, 0.2]):
            self.assertAlmostEqual(a, b, places=9)

    def test_parse_detections_aliases_and_confidence(self):
        obj = {"detections": [
            {"bbox": [0, 0, 1000, 1000], "confidence": "medium"},
            {"bbox_2d": [10, 10, 200, 200], "confidence": "weird"},
            {"box": [0, 0, 200, 200], "confidence": "high"},  # 与 [10,10,200,200] 高度重叠 -> 去重后丢弃
            {"box": None}, {"box": [1, 2, 3]}, "junk"]}
        out = _parse_detections(obj, 0, 0)
        self.assertEqual(len(out), 2)
        self.assertEqual(out[0]["confidence"], "high")  # medium 规整为 high
        self.assertEqual(out[0]["box"], [0.0, 0.0, 1.0, 1.0])
        self.assertEqual(out[1]["confidence"], "low")   # 未知 -> low
        for a, b in zip(out[1]["box"], [0.01, 0.01, 0.19, 0.19]):
            self.assertAlmostEqual(a, b)

    def test_corner_reversed_is_sorted(self):
        out = _parse_detections({"objects": [{"box": [400, 500, 100, 200], "confidence": "low"}]}, 1000, 1000)
        self.assertEqual(len(out), 1)
        for a, b in zip(out[0]["box"], [0.1, 0.2, 0.3, 0.3]):
            self.assertAlmostEqual(a, b, places=9)

    def test_duplicate_boxes_removed(self):
        obj = {"objects": [{"box": [100, 100, 400, 400], "confidence": "high"},
                           {"box": [100, 100, 400, 400], "confidence": "low"},
                           {"box": [101, 101, 401, 401], "confidence": "high"},
                           {"box": [500, 500, 800, 800], "confidence": "high"}]}
        out = _parse_detections(obj, 1000, 1000)
        self.assertEqual(len(out), 2)
        self.assertEqual(out[0]["confidence"], "high")
        for a, b in zip(out[1]["box"], [0.5, 0.5, 0.3, 0.3]):
            self.assertAlmostEqual(a, b)

    def test_distinct_close_objects_kept(self):
        # IoU~0.29 < 0.85：相邻的两物体不应被当重复
        obj = {"objects": [{"box": [100, 100, 400, 400]}, {"box": [400, 100, 700, 400]}]}
        out = _parse_detections(obj, 1000, 1000)
        self.assertEqual(len(out), 2)

    def test_abnormal_inputs_return_empty(self):
        self.assertEqual(_parse_detections(None, 1000, 1000), [])
        self.assertEqual(_parse_detections("garbage", 1000, 1000), [])
        self.assertEqual(_parse_detections({"objects": "not-a-list"}, 1000, 1000), [])
        self.assertEqual(_parse_detections(
            {"objects": [1, 2, "x", None, {}, {"box": "x"}, {"box": [1, 2, 3, 4, 5]}]}, 1000, 1000), [])
        self.assertEqual(_parse_detections({"objects": []}, 1000, 1000), [])
        self.assertEqual(_parse_detections([], 1000, 1000), [])
        self.assertEqual(_parse_detections(
            {"objects": [{"box": [0, 0, 0, 0]}, {"box": [10, 10, 10, 20]}]}, 1000, 1000), [])
        self.assertEqual(_parse_detections(
            {"objects": [{"box": ["a", "b", "c", "d"]}]}, 1000, 1000), [])
        # 顶层 list 也接受
        out = _parse_detections([{"box": [100, 100, 300, 300]}], 1000, 1000)
        self.assertEqual(len(out), 1)

    def test_norm_xywh_from_xyxy(self):
        r = _norm_xywh_from_xyxy([100, 200, 300, 400])
        for a, b in zip(r, [0.1, 0.2, 0.2, 0.2]):
            self.assertAlmostEqual(a, b)
        self.assertEqual(_norm_xywh_from_xyxy([0, 0, 1000, 1000]), [0.0, 0.0, 1.0, 1.0])
        # >1000 且给 im_w/im_h -> 按像素换算
        r = _norm_xywh_from_xyxy([200, 400, 600, 800], 1000, 1000)
        for a, b in zip(r, [0.2, 0.4, 0.4, 0.4]):
            self.assertAlmostEqual(a, b)
        # 超界被 clamp
        r = _norm_xywh_from_xyxy([-50, -50, 500, 500])
        self.assertEqual(r[0], 0.0); self.assertEqual(r[1], 0.0)
        self.assertAlmostEqual(r[2], 0.5); self.assertAlmostEqual(r[3], 0.5)
        # 0~1 浮点直接归一化
        r = _norm_xywh_from_xyxy([0.1, 0.2, 0.3, 0.4])
        for a, b in zip(r, [0.1, 0.2, 0.2, 0.2]):
            self.assertAlmostEqual(a, b)
        # 异常返回 None
        self.assertIsNone(_norm_xywh_from_xyxy(None))
        self.assertIsNone(_norm_xywh_from_xyxy(["x", "y", "z", "w"]))
        self.assertIsNone(_norm_xywh_from_xyxy([1, 2, 3]))
        self.assertIsNone(_norm_xywh_from_xyxy([0, 0, 0, 0]))
        self.assertIsNone(_norm_xywh_from_xyxy([100, 100, 102, 300]))  # w=0.002 < 0.003

    def test_geom_score_none_when_mismatch(self):
        self.assertIsNone(_geom_score(BOX_A, BOX_B))  # 位置 / 尺寸远不匹配
        self.assertIsNone(_geom_score(BOX_A, [0.15, 0.15, 0.02, 0.02]))  # 面积比 0.01 < 0.2
        self.assertIsNone(_geom_score([0.1, 0.1, 0.3, 0.3], [0.1, 0.1, 0.1, 0.1]))  # 面积比 < 0.2
        s = _geom_score(BOX_A, list(BOX_A))
        self.assertIsNotNone(s)
        self.assertGreater(s, 0.0)
        self.assertLessEqual(s, 1.0 + 1e-9)
        # 轻微位移 -> 正分但小于同一框
        s2 = _geom_score(BOX_A, [0.12, 0.12, 0.20, 0.20])
        self.assertIsNotNone(s2)
        self.assertLess(s2, s)


# ---------------------------------------------------------------------------
# 4) 词典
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
        self.assertEqual(aliases, {"已有1": "已有1", "已有2": "已有2"})
        self.assertEqual(desc["已有1"], "定义1")
        self.assertEqual(meta["已有2"], {"material": "钢"})
        self.assertEqual([d["name"] for d in defs], ["已有1", "已有2"])
        self.assertTrue(all(d["aliases"] == [] for d in defs))

    def test_auto_add_true_merges_and_keeps_existing_first(self):
        prompts = []
        def fake(cfg, prompt, images, timeout=120):
            prompts.append(prompt)
            return {"classes": [
                {"name": "不锈钢水杯", "definition": "钢材制饮用杯", "aliases": ["保温杯"], "confusing": "与玻璃杯区别"},
                {"name": "陶瓷马克杯", "definition": "陶瓷制饮用杯", "aliases": ["马克杯", "瓷杯"], "confusing": ""}]}
        candidates = [{"name": "保温杯", "desc": "杯"}, {"name": "马克杯", "desc": "瓷"},
                      {"name": "瓷杯", "desc": "瓷"}, {"name": "保温杯", "desc": "重复候选"}]
        with _patch_llm(fake):
            names, desc, meta, aliases, defs = build_dictionary(
                {"model": "fake"}, candidates, existing_names=["已有A"],
                existing_desc={"已有A": "既有定义"}, auto_add=True)
        self.assertEqual(len(prompts), 1)
        self.assertEqual(names, ["已有A", "不锈钢水杯", "陶瓷马克杯"])
        self.assertEqual(defs[0]["name"], "已有A")
        self.assertEqual(aliases["保温杯"], "不锈钢水杯")
        self.assertEqual(aliases["马克杯"], "陶瓷马克杯")
        self.assertEqual(aliases["瓷杯"], "陶瓷马克杯")
        self.assertEqual(aliases["不锈钢水杯"], "不锈钢水杯")
        self.assertEqual(aliases["已有A"], "已有A")
        self.assertEqual(defs[1]["definition"], "钢材制饮用杯")
        self.assertEqual(desc["已有A"], "既有定义")
        self.assertIn("已有A", prompts[0])
        self.assertIn("保温杯", prompts[0])
        for c in candidates:
            self.assertIn(c["name"], aliases)
        self.assertEqual(prompts[0].count("- 保温杯"), 1)

    def test_uncovered_candidate_falls_back_to_own_class(self):
        log = []
        def fake(cfg, prompt, images, timeout=120):
            return {"classes": [{"name": "甲类", "definition": "甲", "aliases": ["甲"], "confusing": ""}]}
        cands = [{"name": "甲", "desc": "甲描述"},
                 {"name": "乙", "desc": "乙描述", "meta": {"material": "木"}, "distinguish": "与甲异"}]
        with _patch_llm(fake):
            names, desc, meta, aliases, defs = build_dictionary(
                {"model": "fake"}, cands, existing_names=["已有"], existing_desc={"已有": "旧"},
                auto_add=True, on_log=log.append)
        self.assertEqual(names, ["已有", "甲类", "乙"])
        self.assertEqual(aliases["甲"], "甲类")
        self.assertEqual(aliases["乙"], "乙")
        self.assertEqual(aliases["已有"], "已有")
        b_def = [d for d in defs if d["name"] == "乙"][0]
        self.assertIn("木", b_def["definition"])
        self.assertIn("乙描述", b_def["definition"])
        self.assertIn("与甲异", b_def["definition"])
        self.assertTrue(any("乙" in m for m in log))
        self.assertEqual(meta["乙"], {"material": "木"})
        self.assertEqual(desc["乙"], "乙描述")

    def test_empty_llm_result_returns_existing_plus_fallback(self):
        with _patch_llm(lambda *a, **k: {}):
            names, desc, meta, aliases, defs = build_dictionary(
                {"model": "fake"}, [{"name": "新候选", "desc": "d"}], existing_names=["旧"], auto_add=True)
        self.assertEqual(names[0], "旧")
        self.assertIn("新候选", names)
        self.assertEqual(aliases["新候选"], "新候选")

    def test_candidate_alias_equal_existing_name_is_not_remapped(self):
        def fake(cfg, prompt, images, timeout=120):
            return {"classes": [
                {"name": "杯", "definition": "d", "aliases": ["杯A", "旧"], "confusing": ""},
                {"name": "旧", "definition": "", "aliases": [], "confusing": ""}]}
        with _patch_llm(fake):
            names, desc, meta, aliases, defs = build_dictionary(
                {"model": "fake"}, [{"name": "杯A"}], existing_names=["旧"],
                existing_desc={"旧": "旧义"}, auto_add=True)
        self.assertEqual(names[0], "旧")
        self.assertEqual(aliases["旧"], "旧")
        self.assertEqual(aliases["杯A"], "杯")
        self.assertEqual(defs[0]["definition"], "旧义")


# ---------------------------------------------------------------------------
# 6) 缺口补查
# ---------------------------------------------------------------------------
class TestGapCheck(unittest.TestCase):
    def test_gap_check_returns_box_and_uses_views_plus_target(self):
        tmp = tempfile.TemporaryDirectory(prefix="llmv2_gap_")
        self.addCleanup(tmp.cleanup)
        p = _make_image(Path(tmp.name) / "t.png", seed=1, size=128)
        asked = []
        def fake(cfg, prompt, images, timeout=120):
            asked.append((prompt, len(images)))
            return {"present": True, "box": [100, 100, 400, 400], "confidence": "high"}
        views = [Image.new("RGB", (64, 64), (128, 128, 128)) for _ in range(2)]
        with _patch_llm(fake):
            res = llm_v2._gap_check({"model": "fake"}, p, views)
        self.assertIsNotNone(res)
        for a, b in zip(res["box"], [0.1, 0.1, 0.3, 0.3]):
            self.assertAlmostEqual(a, b)
        self.assertEqual(res["confidence"], "high")
        self.assertEqual(len(asked), 1)
        self.assertEqual(asked[0][1], 3)  # 2 参考 + 1 待检查原图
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


# ---------------------------------------------------------------------------
# 5) 小规模全流程
# ---------------------------------------------------------------------------
class TestAnnotateV2EndToEnd(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="llmv2_e2e_")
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

        def fake(cfg, prompt, images, timeout=120):
            k = _kind(prompt)
            kinds.append(k)
            if k == "detect":
                seed = _frame_seed(images[0])
                detect_calls.append(seed)
                objs = [{"box": _px(BOX_A), "confidence": "high"},
                        {"box": _px(BOX_B), "confidence": "high"}]
                if seed % 2 == 1:  # 重复框，应被清理
                    objs.append({"box": _px(BOX_B), "confidence": "high"})
                return {"objects": objs}
            if k == "reid":
                return {"same": False, "confidence": "high", "reason": "no"}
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

        with _patch_llm(fake):
            res = annotate_v2({"model": "fake", "workers": 2}, frames,
                              project_root=self.root, auto_add=True, workers=2)

        # 每帧只调用一次找框（detect 调用数 == 帧数）
        self.assertEqual(len(detect_calls), n)
        self.assertEqual(sorted(detect_calls), list(range(n)))
        self.assertEqual(res["stats"]["detect_calls"], n)
        # 词典包含规范名
        self.assertIn("测试蓝盒", res["names"])
        names = set(res["names"])
        # 每条 track class 一致且为词典成员；成员非空
        self.assertEqual(len(res["tracks"]), 2)
        for tr in res["tracks"]:
            self.assertIn(tr["class"], names)
            self.assertEqual(tr["class"], "测试蓝盒")
            self.assertTrue(tr["members"])
            self.assertEqual(len(tr["members"]), n)
        # frames 每个框的类名在 names 中；每帧 2 个框（重复框被清理）
        self.assertEqual(len(res["frames"]), n)
        for nm, boxes in res["frames"].items():
            self.assertEqual(len(boxes), 2, nm)
            for b in boxes:
                self.assertIn(b[0], names)
        # 无缺口 -> 无 gap 调用
        self.assertEqual(kinds.count("gap"), 0)
        self.assertEqual(res["stats"]["gap_filled"], 0)
        self.assertEqual(kinds.count("classify"), 2)
        self.assertEqual(kinds.count("describe"), 2)
        self.assertEqual(kinds.count("lexicon"), 1)

    def test_gap_check_adds_gap_member_into_track(self):
        # 4 帧：帧 0 与帧 3 有 A；帧 1、2 漏读 -> 缺口 3 > geom_gap=2 断成两条；
        # reid 不给合并；缺口补查 _gap_check 对帧 1、2 返回 present=true -> 成员被加回并排序。
        frames = self._make_seq(4, sub="vid_gap")
        gap_calls = []

        def fake(cfg, prompt, images, timeout=120):
            k = _kind(prompt)
            if k == "detect":
                seed = _frame_seed(images[0])
                if seed in (0, 3):
                    return {"objects": [{"box": _px(BOX_A), "confidence": "high"}]}
                return {"objects": []}
            if k == "reid":
                return {"same": False, "confidence": "high", "reason": "不同"}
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

        with _patch_llm(fake):
            res = annotate_v2({"model": "fake", "workers": 2}, frames,
                              project_root=self.root, auto_add=True, workers=2)

        self.assertGreaterEqual(len(gap_calls), 1)
        self.assertEqual(res["stats"]["gap_checks"], len(gap_calls))
        self.assertEqual(res["stats"]["gap_filled"], len(gap_calls))
        all_members = [(tr, m) for tr in res["tracks"] for m in tr["members"]]
        member_frames = [m["frame"] for _, m in all_members]
        self.assertTrue(any(m.endswith("f001.png") for m in member_frames), member_frames)
        self.assertTrue(any(m.endswith("f002.png") for m in member_frames), member_frames)
        for tr in res["tracks"]:
            fis = [m["frame"] for m in tr["members"]]
            self.assertEqual(fis, sorted(fis))
        for nm, boxes in res["frames"].items():
            for b in boxes:
                self.assertIn(b[0], res["names"])
        self.assertTrue(any(abs(b[1] - 0.15) < 1e-9 and abs(b[2] - 0.15) < 1e-9
                            for boxes in res["frames"].values() for b in boxes))


# ---------------------------------------------------------------------------
# 7) 闭集分类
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
        self.assertEqual(r["confidence"], "high")


class TestReidFailureIsolation(unittest.TestCase):
    def _tracks(self):
        return TestStitchTracklets._tracks(self)

    def test_reid_failure_isolated_with_review(self):
        tracks = self._tracks()
        logs = []

        def boom(*a, **k):
            raise RuntimeError("HTTP 400 {\"error\":{\"code\":\"data_inspection_failed\"}}")

        with mock.patch.object(llm_v2, "_reid_tracklets", side_effect=boom):
            out, merges = stitch_tracklets(
                {"model": "fake"}, ["f0", "f1", "f2", "f3", "f4", "f5"], tracks,
                on_log=logs.append)
        self.assertEqual(merges, 0)
        self.assertEqual(len(out), 2)
        self.assertTrue(any("内容审核" in r for r in out[0]["review"]))
        self.assertTrue(any("内容审核" in r for r in out[1]["review"]))
        self.assertTrue(any("跳过该候选" in m for m in logs))

    def test_reid_failure_does_not_stop_other_candidates(self):
        def mk(uid, fis):
            return {"uid": uid, "start": fis[0], "end": fis[-1],
                    "members": [{"fi": i, "box": BOX_A, "confidence": "high"} for i in fis], "links": []}
        tracks = [mk(0, [0]), mk(1, [2]), mk(2, [4])]
        calls = []

        def fake(cfg, frames, a, b, vc):
            calls.append((a["uid"], b["uid"]))
            if len(calls) == 1:
                raise RuntimeError("HTTP 400 data_inspection_failed")
            return {"same": True, "confidence": "high", "reason": "ok"}

        with mock.patch.object(llm_v2, "_reid_tracklets", side_effect=fake):
            out, merges = stitch_tracklets({"model": "fake"}, [str(i) for i in range(5)], tracks)
        self.assertGreaterEqual(len(calls), 2)
        self.assertGreaterEqual(merges, 1)

    def test_three_consecutive_failures_stop_the_round(self):
        def mk(uid, fi):
            return {"uid": uid, "start": fi, "end": fi,
                    "members": [{"fi": fi, "box": BOX_A, "confidence": "high"}], "links": []}
        tracks = [mk(0, 0), mk(1, 2), mk(2, 4), mk(3, 6)]
        calls = []

        def boom(*a, **k):
            calls.append(1)
            raise RuntimeError("HTTP 400 data_inspection_failed")

        with mock.patch.object(llm_v2, "_reid_tracklets", side_effect=boom):
            with self.assertRaisesRegex(RuntimeError, "连续 3 次轨迹重认失败"):
                stitch_tracklets({"model": "fake"}, [str(i) for i in range(8)], tracks)
        self.assertEqual(len(calls), 3)


class TestReidCache(unittest.TestCase):
    def test_second_run_reuses_cached_reid_result(self):
        tmp = tempfile.TemporaryDirectory(prefix="llmv2_reidcache_")
        self.addCleanup(tmp.cleanup)
        td = Path(tmp.name)
        frames = [_make_image(td / ("f%02d.png" % i), seed=200 + i, size=256) for i in range(6)]

        def mk():
            return [
                {"uid": 0, "start": 0, "end": 1, "members": [
                    {"fi": 0, "box": BOX_A, "confidence": "high"},
                    {"fi": 1, "box": BOX_A, "confidence": "high"}], "links": []},
                {"uid": 1, "start": 4, "end": 5, "members": [
                    {"fi": 4, "box": BOX_A, "confidence": "high"},
                    {"fi": 5, "box": BOX_A, "confidence": "high"}], "links": []},
            ]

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
        with mock.patch.object(llm_v2, "_ask_json", return_value={
                "same": True, "confidence": "high", "reason": "same"}) as ask:
            out, merges = stitch_tracklets({"model": "fake"}, frames, mk(),
                                           cache=cache, pid="p")
        self.assertEqual(merges, 1)
        self.assertGreaterEqual(ask.call_count, 1)

        # 模拟“中断后再点”：同一输入重建短轨，不再向模型问第二次。
        with mock.patch.object(llm_v2, "_ask_json",
                               side_effect=AssertionError("应使用重认缓存")):
            out2, merges2 = stitch_tracklets({"model": "fake"}, frames, mk(),
                                             cache=cache, pid="p")
        self.assertEqual(merges2, 1)
        self.assertEqual(len(out2), 1)
        self.assertEqual([m["fi"] for m in out2[0]["members"]], [0, 1, 4, 5])


class TestAskJsonRetry(unittest.TestCase):
    def test_bad_json_is_retried_once(self):
        calls = []

        def chat(cfg, msgs, timeout=120):
            calls.append(msgs)
            return "not json" if len(calls) == 1 else '{"ok": true}'

        with mock.patch.object(llm_v2, "llm_chat", side_effect=chat):
            out = llm_v2._ask_json({"model": "fake"}, "x", [])
        self.assertEqual(out, {"ok": True})
        self.assertEqual(len(calls), 2)
        self.assertTrue(any(m.get("role") == "assistant" for m in calls[-1]))


    def test_content_audit_400_resubmitted(self):
        calls = []
        err = RuntimeError('HTTP 400 {"error":{"code":"data_inspection_failed"}}')

        def chat(cfg, msgs, timeout=120):
            calls.append(msgs)
            if len(calls) == 1:
                raise err
            return '{"ok": true}'

        with mock.patch.object(llm_v2, "llm_chat", side_effect=chat), \
                mock.patch.object(llm_v2.time, "sleep", return_value=None):
            out = llm_v2._ask_json({"model": "fake"}, "x", [])
        self.assertEqual(out, {"ok": True})
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0], calls[1])  # 原样重新提交，不带假重试提示

    def test_content_audit_gives_up_after_retries(self):
        err = RuntimeError('HTTP 400 {"error":{"code":"data_inspection_failed"}}')
        with mock.patch.object(llm_v2, "llm_chat", side_effect=err) as chat, \
                mock.patch.object(llm_v2.time, "sleep", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "重试 2 次"):
                llm_v2._ask_json({"model": "fake"}, "x", [])
        self.assertEqual(chat.call_count, 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)