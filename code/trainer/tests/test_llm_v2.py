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
    _geom_score, _norm_xywh_from_xyxy, _parse_detections, annotate_v2,
    build_dictionary, build_geometry_tracklets)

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


def _kind(prompt):
    if prompt.startswith("你是目标检测标注员"):
        return "detect"
    if prompt.startswith("图中红框"):
        return "miss"
    if "物料品类判定员" in prompt:
        return "repair"
    if "候选实例组" in prompt:
        return "kindmerge"
    if "候选物料类" in prompt:
        return "classmerge"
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

    @staticmethod
    def _groups_all(images):
        return list(range(1, len(images) + 1))

    def test_full_flow_kind_merge_five_frames(self):
        frames = self._make_seq(5)
        calls = []
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            k = _kind(prompt)
            calls.append(k)
            if k == "detect":
                return {"objects": [
                    {"box": _px(BOX_A), "confidence": "high",
                     "meta": {"kind": "盒", "material": "硬塑料", "form": "方形"}},
                    {"box": _px(BOX_B), "confidence": "high",
                     "meta": {"kind": "盒", "material": "硬塑料", "form": "方形"}}]}
            if k == "miss":
                return {"objects": []}
            if k == "kindmerge":
                return {"classes": [
                    {"name": "测试蓝盒", "desc": "蓝色测试盒",
                     "meta": {"kind": "盒", "material": "硬塑料", "form": "方形"},
                     "groups": self._groups_all(images), "aliases": []}]}
            raise AssertionError("意外 prompt：" + prompt[:60])
        with _patch_llm(fake):
            res = annotate_v2({"model": "fake", "workers": 2}, frames,
                              project_root=self.root, auto_add=True, workers=2)
        self.assertEqual(calls.count("detect"), 5)
        self.assertEqual(calls.count("kindmerge"), 1)
        self.assertEqual(calls.count("repair"), 0)
        self.assertEqual(res["stats"]["detect_calls"], 5)
        self.assertEqual(res["names"], ["测试蓝盒"])
        self.assertEqual(res["meta"]["测试蓝盒"]["kind"], "盒")
        self.assertEqual(res["meta"]["测试蓝盒"]["material"], "硬塑料")
        self.assertEqual(res["stats"]["unresolved"], 0)
        self.assertIn("hierarchy", res)
        self.assertEqual(res["hierarchy"]["groups"].get("盒"), ["测试蓝盒"])
        self.assertEqual(set(res["hierarchy"]["parent"]), {"测试蓝盒"})
        self.assertTrue(set(res["hierarchy"]["parent"].values())
                        <= set(llm_v2.ONTOLOGY_KIND_PRESETS))
        self.assertIn("测试蓝盒", res["refs"])
        self.assertTrue((self.root / res["refs"]["测试蓝盒"]).exists())
        self.assertEqual(sum(len(v) for v in res["frames"].values()), 10)
        for boxes in res["frames"].values():
            self.assertEqual(len(boxes), 2)
            self.assertTrue(all(b[0] == "测试蓝盒" for b in boxes))
        self.assertTrue(res["tracks"])
        for tr in res["tracks"]:
            self.assertEqual(tr["class"], "测试蓝盒")
        self.assertTrue(any(v.get("crop") for tr in res["tracks"] for v in tr["views"]))

    def test_miss_pass_adds_non_overlapping_box(self):
        frames = self._make_seq(5, sub="vid_miss")
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            k = _kind(prompt)
            if k == "detect":
                return {"objects": [{"box": _px(BOX_A), "confidence": "high",
                                     "meta": {"kind": "盒"}}]}
            if k == "miss":
                return {"objects": [{"box": _px(BOX_B), "confidence": "high",
                                     "meta": {"kind": "盒"}}]}
            if k == "kindmerge":
                return {"classes": [{"name": "测试蓝盒", "desc": "",
                                     "meta": {"kind": "盒"},
                                     "groups": self._groups_all(images), "aliases": []}]}
            raise AssertionError(k)
        with _patch_llm(fake):
            res = annotate_v2({"model": "fake", "workers": 2}, frames,
                              project_root=self.root, auto_add=True, workers=2)
        for boxes in res["frames"].values():
            self.assertEqual(len(boxes), 2)

    def test_kind_repair_fixes_other_kind_and_writes_label(self):
        frames = self._make_seq(8, sub="vid_repair")
        repair_calls = []
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            k = _kind(prompt)
            if k == "detect":
                return {"objects": [{"box": _px(BOX_A), "confidence": "high",
                                     "meta": {"kind": "其他", "material": "塑料外皮",
                                              "form": "细长条状"}}]}
            if k == "miss":
                return {"objects": []}
            if k == "repair":
                repair_calls.append(len(images))
                return {"kinds": ["线缆"]}
            if k == "kindmerge":
                return {"classes": [{"name": "测试线缆", "desc": "线缆",
                                     "meta": {"kind": "线缆"},
                                     "groups": self._groups_all(images), "aliases": []}]}
            raise AssertionError(k)
        with _patch_llm(fake):
            res = annotate_v2({"model": "fake", "workers": 2}, frames,
                              project_root=self.root, auto_add=True, workers=2,
                              kinds=("线缆",))
        self.assertTrue(repair_calls)
        self.assertEqual(res["stats"]["repaired_kinds"], 8)  # 8 帧各 1 框
        self.assertEqual(res["stats"]["repaired_failed"], 0)
        self.assertEqual(res["names"], ["测试线缆"])
        self.assertEqual(res["meta"]["测试线缆"]["kind"], "线缆")
        self.assertEqual(sum(len(v) for v in res["frames"].values()), 8)
        self.assertEqual(res["stats"]["unresolved"], 0)

    def test_kind_repair_failure_goes_review_not_labeled(self):
        frames = self._make_seq(1, sub="vid_badkind")
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            k = _kind(prompt)
            if k == "detect":
                return {"objects": [{"box": _px(BOX_A), "confidence": "high",
                                     "meta": {"kind": "其他"}}]}
            if k == "miss":
                return {"objects": []}
            if k == "repair":
                return {"kinds": ["其他"]}
            raise AssertionError(k)
        with _patch_llm(fake):
            res = annotate_v2({"model": "fake", "workers": 2}, frames,
                              project_root=self.root, auto_add=True, workers=2)
        self.assertEqual(res["stats"]["unresolved"], 1)
        self.assertEqual(res["stats"]["repaired_failed"], 1)
        self.assertEqual(sum(len(v) for v in res["frames"].values()), 0)
        self.assertEqual(res["names"], [])
        self.assertTrue(res["review"])
        item = [r for r in res["review"] if r.get("kind") == "track"][0]
        self.assertIn("品类无法判定（修复失败）", item["reasons"])
        self.assertNotIn("其他", res["kinds"])

    def test_repair_new_kind_is_registered(self):
        frames = self._make_seq(8, sub="vid_newkind")
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            k = _kind(prompt)
            if k == "detect":
                return {"objects": [{"box": _px(BOX_A), "confidence": "high",
                                     "meta": {"kind": ""}}]}
            if k == "miss":
                return {"objects": []}
            if k == "repair":
                return {"kinds": ["遥控器"]}
            if k == "kindmerge":
                return {"classes": [{"name": "测试遥控器", "desc": "",
                                     "meta": {"kind": "遥控器"},
                                     "groups": self._groups_all(images), "aliases": []}]}
            raise AssertionError(k)
        with _patch_llm(fake):
            res = annotate_v2({"model": "fake", "workers": 2}, frames,
                              project_root=self.root, auto_add=True, workers=2)
        self.assertIn("遥控器", res["kinds_new"])
        self.assertIn("遥控器", res["kinds"])
        self.assertEqual(res["meta"]["测试遥控器"]["kind"], "遥控器")
        self.assertEqual(res["hierarchy"]["groups"].get("遥控器"), ["测试遥控器"])

    def test_auto_add_false_uses_existing_names_only(self):
        frames = self._make_seq(2, sub="vid_closed")
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            k = _kind(prompt)
            if k == "detect":
                return {"objects": [{"box": _px(BOX_A), "confidence": "high",
                                     "meta": {"kind": "盒"}}]}
            if k == "miss":
                return {"objects": []}
            if k == "kindmerge":
                self.assertIn("只允许使用以下已有类别", prompt)
                return {"classes": [{"name": "乱造名", "desc": "",
                                     "meta": {"kind": "盒"},
                                     "groups": self._groups_all(images), "aliases": []}]}
            raise AssertionError(k)
        with _patch_llm(fake):
            res = annotate_v2({"model": "fake", "workers": 2}, frames,
                              project_root=self.root, auto_add=False, workers=2,
                              existing_classes=["测试蓝盒"],
                              existing_desc={"测试蓝盒": "已有定义"},
                              existing_meta={"测试蓝盒": {"kind": "盒"}})
        self.assertEqual(res["names"], ["测试蓝盒"])
        self.assertEqual(sum(len(v) for v in res["frames"].values()), 2)
        self.assertTrue(all(b[0] == "测试蓝盒" for v in res["frames"].values() for b in v))

    def test_same_frame_same_kind_duplicates_deduped(self):
        frames = self._make_seq(8, sub="vid_dup")
        dup_box = [0.14, 0.12, 0.20, 0.20]  # 与 BOX_A 重叠但 IoU<0.85
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            k = _kind(prompt)
            if k == "detect":
                return {"objects": [
                    {"box": _px(BOX_A), "confidence": "high", "meta": {"kind": "盒"}},
                    {"box": _px(dup_box), "confidence": "low", "meta": {"kind": "盒"}}]}
            if k == "miss":
                return {"objects": []}
            if k == "kindmerge":
                return {"classes": [{"name": "测试蓝盒", "desc": "",
                                     "meta": {"kind": "盒"},
                                     "groups": self._groups_all(images), "aliases": []}]}
            raise AssertionError(k)
        with _patch_llm(fake):
            res = annotate_v2({"model": "fake", "workers": 2}, frames,
                              project_root=self.root, auto_add=True, workers=2)
        self.assertEqual(res["stats"]["dropped_duplicate_boxes"], 8)
        self.assertEqual(sum(len(v) for v in res["frames"].values()), 8)

    def test_progress_done_never_exceeds_total(self):
        frames = self._make_seq(4, sub="vid_prog")
        prog = {}
        snaps = []
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            k = _kind(prompt)
            if k == "detect":
                return {"objects": [{"box": _px(BOX_A), "confidence": "high",
                                     "meta": {"kind": "盒"}}]}
            if k == "miss":
                return {"objects": []}
            if k == "kindmerge":
                return {"classes": [{"name": "测试蓝盒", "desc": "",
                                     "meta": {"kind": "盒"},
                                     "groups": self._groups_all(images), "aliases": []}]}
            raise AssertionError(k)
        def watcher():
            import time
            for _ in range(200):
                if prog:
                    snaps.append((prog.get("done", 0), prog.get("total", 1)))
                if prog.get("stage") == "done":
                    break
                time.sleep(0.002)
        with _patch_llm(fake):
            import threading
            t = threading.Thread(target=watcher); t.start()
            annotate_v2({"model": "fake", "workers": 2}, frames,
                        project_root=self.root, auto_add=True, workers=2, progress=prog)
            t.join()
        for done, total in snaps:
            self.assertLessEqual(done, max(1, total), (done, total))

    def test_kind_merge_failure_keeps_signature_groups(self):
        frames = self._make_seq(8, sub="vid_fallback2")
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            k = _kind(prompt)
            if k == "detect":
                return {"objects": [
                    {"box": _px(BOX_A), "confidence": "high",
                     "meta": {"kind": "盒", "material": "硬塑料", "form": "方形"}},
                    {"box": _px(BOX_B), "confidence": "high",
                     "meta": {"kind": "盒", "material": "硬塑料", "form": "扁平矩形"}},
                ]}
            if k == "miss":
                return {"objects": []}
            if k == "kindmerge":
                raise RuntimeError("merge down")
            raise AssertionError(k)
        with _patch_llm(fake):
            res = annotate_v2({"model": "fake", "workers": 2}, frames,
                              project_root=self.root, auto_add=True, workers=2)
        self.assertEqual(len(res["names"]), 2)
        self.assertEqual(sum(len(v) for v in res["frames"].values()), 16)

    def test_kind_merge_audit_failure_retries_rep_only(self):
        frames = self._make_seq(8, sub="vid_audit")
        calls = []
        logs = []
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            k = _kind(prompt)
            if k == "detect":
                return {"objects": [{"box": _px(BOX_A), "confidence": "high",
                                     "meta": {"kind": "盒", "material": "硬塑料",
                                              "form": "方形"}}]}
            if k == "miss":
                return {"objects": []}
            if k == "kindmerge":
                calls.append(len(images))
                if len(images) > 1:
                    raise RuntimeError("data_inspection_failed inappropriate content")
                return {"classes": [{"name": "测试蓝盒", "desc": "",
                                     "meta": {"kind": "盒"}, "groups": [1],
                                     "aliases": []}]}
            raise AssertionError(k)
        with _patch_llm(fake):
            res = annotate_v2({"model": "fake", "workers": 2}, frames,
                              project_root=self.root, auto_add=True, workers=2,
                              on_log=logs.append)
        self.assertEqual(res["names"], ["测试蓝盒"])
        self.assertTrue(any(n == 1 for n in calls))
        self.assertTrue(any("审核失败" in m for m in logs))

    def test_refine_paper_packaging_moves_box_by_sample_assignment(self):
        from ltcore.llm_v2 import pipeline as pl
        h = np.ones(256, dtype=bool)
        def obs(i, frame, form):
            return {"id": i, "frame": frame, "box": [0.1, 0.1, .15, .3],
                    "confidence": "high", "sharp": 1.0, "hash": h,
                    "meta": {"kind": "包", "material": "牛皮纸", "form": form,
                             "structure": "", "function": "包装"}}
        obs_by_id = {
            1: obs(1, "f1", "扁平矩形"), 2: obs(2, "f2", "扁平矩形"),
            3: obs(3, "f3", "长条圆柱状"), 4: obs(4, "f4", "长条圆柱状"),
            5: obs(5, "f5", "揉皱的片状"),
        }
        entries = [
            {"name": "扁平包", "desc": "", "meta": {"kind": "包", "material": "牛皮纸",
                                                    "form": "扁平矩形", "function": "包装"},
             "members": [1, 2], "cand_members": [[1, 2]]},
            {"name": "长条包", "desc": "", "meta": {"kind": "包", "material": "牛皮纸",
                                                    "form": "长条圆柱状", "function": "包装"},
             "members": [3, 4], "cand_members": [[3, 4]]},
            {"name": "揉皱包", "desc": "", "meta": {"kind": "包", "material": "牛皮纸",
                                                    "form": "揉皱的片状", "function": "包装"},
             "members": [5], "cand_members": [[5]]},
        ]
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            return {"assignments": [{"id": 1, "class": "长条包"},
                                    {"id": 2, "class": "扁平包"},
                                    {"id": 3, "class": "长条包"},
                                    {"id": 4, "class": "长条包"},
                                    {"id": 5, "class": "扁平包"}]}
        new_entries, moved, reviewed = pl._refine_paper_packaging(
            {}, entries, obs_by_id, None, {}, fake, on_log=None, w=1,
            cancel=__import__("threading").Event())
        by_name = {e["name"]: e for e in new_entries}
        self.assertEqual(moved, 2)
        self.assertEqual(reviewed, 0)
        self.assertEqual(by_name["扁平包"]["members"], [2, 5])
        self.assertEqual(sorted(by_name["长条包"]["members"]), [1, 3, 4])
        self.assertNotIn("揉皱包", by_name)  # 移空的纸包类必须删除，不能残留 0 框类名

    def test_rebalance_paper_outliers_moves_visual_mismatch(self):
        from ltcore.llm_v2 import pipeline as pl
        def o(i, frame, x, asp, cl):
            return {"id": i, "frame": frame, "box": [x, 0.0, 0.2 * asp, 0.2], "cluma": cl,
                    "meta": {"material": "牛皮纸"}}
        obs_by_id = {}
        ids = {}
        k = 1
        for name, n, x, asp, cl in (("缓冲包", 5, .12, .50, 60), ("长条纸包", 5, .30, .29, 115),
                                    ("扁平矩形纸包", 5, .55, .47, 160)):
            ids[name] = []
            for j in range(n):
                obs_by_id[k] = o(k, f"f{name}{j}", x, asp, cl + (j % 2) * 4)
                ids[name].append(k); k += 1
        # 深色揉皱袋框被误分进亮色扁平纸包
        obs_by_id[k] = o(k, "fX", .12, .50, 56)
        ids["扁平矩形纸包"].append(k); k += 1
        entries = [
            {"name": "缓冲包", "desc": "", "members": ids["缓冲包"],
             "meta": {"kind": "袋", "material": "牛皮纸", "form": "不规则团状", "function": "缓冲"},
             "cand_members": [ids["缓冲包"]]},
            {"name": "长条纸包", "desc": "", "members": ids["长条纸包"],
             "meta": {"kind": "包", "material": "牛皮纸", "form": "长条圆柱状", "function": "包装"},
             "cand_members": [ids["长条纸包"]]},
            {"name": "扁平矩形纸包", "desc": "", "members": ids["扁平矩形纸包"],
             "meta": {"kind": "包", "material": "牛皮纸", "form": "扁平矩形", "function": "包装"},
             "cand_members": [ids["扁平矩形纸包"]]},
        ]
        out, moved = pl._rebalance_paper_outliers(entries, obs_by_id)
        self.assertEqual(moved, 1)
        by_name = {e["name"]: e for e in out}
        self.assertIn(k - 1, by_name["缓冲包"]["members"])
        self.assertNotIn(k - 1, by_name["扁平矩形纸包"]["members"])

    def test_kind_merge_failure_falls_back_by_attribute_group(self):
        frames = self._make_seq(8, sub="vid_mergefail")
        logs = []
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            k = _kind(prompt)
            if k == "detect":
                return {"objects": [{"box": _px(BOX_A), "confidence": "high",
                                     "meta": {"kind": "盒", "material": "硬塑料",
                                              "form": "方形"}}]}
            if k == "miss":
                return {"objects": []}
            if k == "kindmerge":
                raise RuntimeError("merge down")
            raise AssertionError(k)
        with _patch_llm(fake):
            res = annotate_v2({"model": "fake", "workers": 2}, frames,
                              project_root=self.root, auto_add=True, workers=2,
                              on_log=logs.append)
        self.assertEqual(len(res["names"]), 1)
        name = res["names"][0]
        self.assertIn("盒", name)
        self.assertEqual(res["meta"][name]["kind"], "盒")
        self.assertEqual(sum(len(v) for v in res["frames"].values()), 8)
        self.assertTrue(any("合并调用失败" in m for m in logs))

    def test_global_merge_merges_cross_kind_duplicate_classes(self):
        frames = self._make_seq(5, sub="vid_gmerge")
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            k = _kind(prompt)
            if k == "detect":
                return {"objects": [
                    {"box": _px(BOX_A), "confidence": "high",
                     "meta": {"kind": "支架", "material": "硬塑料", "form": "长条片状",
                              "structure": "带弧度", "function": "支撑固定"}},
                    {"box": _px(BOX_B), "confidence": "high",
                     "meta": {"kind": "配件", "material": "硬塑料", "form": "长条片状",
                              "structure": "带弧度", "function": "支撑固定"}}]}
            if k == "miss":
                return {"objects": []}
            if k == "kindmerge":
                is_bracket = "同一品类「支架」" in prompt
                return {"classes": [{
                    "name": "弧形支架" if is_bracket else "长条连接件",
                    "desc": "", "meta": {"kind": "支架" if is_bracket else "配件",
                                         "material": "硬塑料", "form": "长条片状",
                                         "structure": "带弧度", "function": "支撑固定"},
                    "groups": [1], "aliases": []}]}
            if k == "classmerge":
                return {"classes": [{
                    "name": "弧形支架", "desc": "白色弧形支架",
                    "meta": {"kind": "支架", "material": "硬塑料", "form": "长条片状",
                             "structure": "带弧度", "function": "支撑固定"},
                    "sources": [1, 2], "aliases": []}]}
            raise AssertionError(k)
        with _patch_llm(fake):
            res = annotate_v2({"model": "fake", "workers": 2}, frames,
                              project_root=self.root, auto_add=True, workers=2)
        self.assertEqual(res["names"], ["弧形支架"])
        self.assertEqual(res["stats"]["global_merge_groups"], 1)
        self.assertEqual(res["stats"]["classes"], 1)
        self.assertEqual(sum(len(v) for v in res["frames"].values()), 10)
        self.assertEqual(res["stats"]["unresolved"], 0)
        self.assertEqual(res["aliases"].get("长条连接件"), "弧形支架")

    def test_tiny_class_goes_review_instead_of_labeled(self):
        frames = self._make_seq(1, sub="vid_tiny")
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            k = _kind(prompt)
            if k == "detect":
                return {"objects": [{"box": _px(BOX_A), "confidence": "high",
                                     "meta": {"kind": "盒"}}]}
            if k == "miss":
                return {"objects": []}
            if k == "kindmerge":
                return {"classes": [{"name": "单件盒", "desc": "",
                                     "meta": {"kind": "盒"},
                                     "groups": [1], "aliases": []}]}
            raise AssertionError(k)
        with _patch_llm(fake):
            res = annotate_v2({"model": "fake", "workers": 2}, frames,
                              project_root=self.root, auto_add=True, workers=2)
        self.assertEqual(res["names"], [])
        self.assertEqual(res["stats"]["tiny_reviewed"], 1)
        self.assertEqual(res["stats"]["tiny_boxes"], 1)
        self.assertEqual(sum(len(v) for v in res["frames"].values()), 0)
        self.assertEqual(res["stats"]["unresolved"], 1)
        item = [r for r in res["review"] if r.get("kind") == "track"][0]
        self.assertTrue(any("小样本类" in x for x in item["reasons"]))

    def test_drop_multi_object_boxes_helper(self):
        entries = [
            {"name": "大包裹", "members": [1, 4, 7, 10]},
            {"name": "支架", "members": [2, 5, 8, 11]},
            {"name": "配件", "members": [3, 6, 9, 12]},
        ]
        obs_by_id = {}
        for fi in range(4):
            obs_by_id[fi * 3 + 1] = {"frame": "f%d" % fi, "box": [0.10, 0.10, 0.40, 0.40]}
            obs_by_id[fi * 3 + 2] = {"frame": "f%d" % fi, "box": [0.15, 0.15, 0.10, 0.10]}
            obs_by_id[fi * 3 + 3] = {"frame": "f%d" % fi, "box": [0.30, 0.30, 0.10, 0.10]}
        dropped = llm_v2._drop_multi_object_boxes(entries, obs_by_id)
        self.assertEqual(dropped, {1, 4, 7, 10})

    def test_kind_merge_receives_multiple_sample_images(self):
        frames = [_make_image(self.root / "images" / "video" / "vid_samples" /
                              ("f%03d.png" % i), seed=0, size=400) for i in range(8)]
        seen = []
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            k = _kind(prompt)
            if k == "detect":
                return {"objects": [{"box": _px(BOX_A), "confidence": "high",
                                     "meta": {"kind": "盒", "material": "硬塑料",
                                              "form": "方形"}}]}
            if k == "miss":
                return {"objects": []}
            if k == "kindmerge":
                seen.append((len(images), prompt))
                return {"classes": [{"name": "测试蓝盒", "desc": "",
                                     "meta": {"kind": "盒"},
                                     "groups": [1], "aliases": []}]}
            raise AssertionError(k)
        with _patch_llm(fake):
            res = annotate_v2({"model": "fake", "workers": 2}, frames,
                              project_root=self.root, auto_add=True, workers=2)
        self.assertEqual(res["names"], ["测试蓝盒"])
        self.assertTrue(seen)
        self.assertEqual(seen[0][0], 3)
        self.assertIn("样例图=第1~3张", seen[0][1])
        self.assertIn("主要判断依据", seen[0][1])

    def test_cancel_raises_and_writes_nothing(self):
        frames = self._make_seq(3, sub="vid_cancel")
        cancel = __import__("threading").Event()
        cancel.set()
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            return {"objects": []}
        with _patch_llm(fake):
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
        self.assertIn("：", p)
        self.assertIn("盒", p)
        self.assertNotIn("、其他", p)  # 其他不进词表
        self.assertNotIn("其他", llm_v2.ONTOLOGY_KIND_PRESETS)
        self.assertIn("绝不能留空", p)
        self.assertIn("输出前逐项自检", llm_v2.DETECT_PROMPT)
        self.assertIn("输出前逐项自检", llm_v2.DETECT_MISS_PROMPT)
        self.assertNotIn('"kind":""', llm_v2.DETECT_PROMPT)
        self.assertNotIn('"kind":""', llm_v2.DETECT_MISS_PROMPT)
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
        self.assertEqual(llm_v2.normalize_kind("日用品", "白色泡沫衬垫"), "衬垫")

    def test_compound_raw_falls_to_substring(self):
        self.assertEqual(llm_v2.normalize_kind("五金配件/家具组件", "塑料家具连接件"), "配件")

    def test_missing_or_invalid_raw_returns_empty(self):
        self.assertEqual(llm_v2.normalize_kind("", "纸箱"), "")
        self.assertEqual(llm_v2.normalize_kind("其他", "白色泡沫衬垫"), "")
        self.assertEqual(llm_v2.normalize_kind("未知", "纸箱"), "")
        self.assertEqual(llm_v2.normalize_kind("包装辅材", "纸箱"), "")  # 空泛兜底词无效

    def test_synonym_maps_to_preset(self):
        self.assertEqual(llm_v2.normalize_kind("零部件", "白色塑料铰链"), "合页")

    def test_unmatched_returns_empty_not_other(self):
        self.assertEqual(llm_v2.normalize_kind("日用品", "塑料伞架"), "")

    def test_custom_vocab_exact_and_suffix(self):
        kinds = ("伞架", "容器")
        self.assertEqual(llm_v2.normalize_kind("伞架", "任意", kinds), "伞架")
        self.assertEqual(llm_v2.normalize_kind("日用品", "塑料伞架", kinds), "伞架")
        # 预设词始终可用，且不产生「其他」
        self.assertEqual(llm_v2.normalize_kind("泡沫", "白色泡沫", kinds), "泡沫")

    def test_new_kind_validation(self):
        self.assertTrue(llm_v2.is_valid_new_kind("遥控器"))
        self.assertFalse(llm_v2.is_valid_new_kind("其他"))
        self.assertFalse(llm_v2.is_valid_new_kind("物料"))
        self.assertFalse(llm_v2.is_valid_new_kind("黑色物品"))
        self.assertFalse(llm_v2.is_valid_new_kind("很长的新品类词"))


class TestBuildHierarchy(unittest.TestCase):
    def test_groups_by_normalized_preset(self):
        h = llm_v2.build_hierarchy(
            ["牛皮纸包装包裹", "纸包包裹", "白色泡沫", "纸箱", "标签"],
            {"牛皮纸包装包裹": {"kind": "包"}, "纸包包裹": {"kind": "包"},
             "白色泡沫": {"kind": "泡沫"}, "纸箱": {"kind": "箱"},
             "标签": {"kind": "标签"}})
        self.assertEqual(h["groups"], {"包": ["牛皮纸包装包裹", "纸包包裹"],
                                       "泡沫": ["白色泡沫"], "箱": ["纸箱"],
                                       "标签": ["标签"]})
        self.assertEqual(h["ungrouped"], [])
        self.assertEqual(h["parent"]["纸箱"], "箱")

    def test_unmatched_or_invalid_goes_ungrouped(self):
        h = llm_v2.build_hierarchy(
            ["塑料伞架", "旧物料"],
            {"塑料伞架": {"kind": "日用品"}, "旧物料": {"kind": "其他"}})
        self.assertEqual(h["ungrouped"], ["塑料伞架", "旧物料"])
        self.assertEqual(h["groups"], {})
        self.assertEqual(h["parent"]["旧物料"], "")

    def test_empty_names_gives_empty_tree(self):
        h = llm_v2.build_hierarchy([], {})
        self.assertEqual(h, {"parent": {}, "groups": {}, "ungrouped": []})

    def test_custom_vocab_groups_new_kind(self):
        h = llm_v2.build_hierarchy(["塑料伞架"], {"塑料伞架": {"kind": "日用品"}},
                                   kinds=("伞架",))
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
            baseline=[], kinds=("伞架",))
        self.assertEqual(issues, [])

    def test_other_kind_is_flagged(self):
        issues = llm_v2.validate_ontology(
            ["新物料"], {}, {"新物料": {"kind": "其他"}}, baseline=[])
        self.assertTrue(any("上位品类词" in i for i in issues[0]["issues"]))

    def test_label_carrier_must_name_by_content(self):
        issues = llm_v2.validate_ontology(
            ["圆形标签", "叉号标签"], {},
            {"叉号标签": {"kind": "标签"}}, baseline=[])
        by = {d["name"]: d["issues"] for d in issues}
        self.assertIn("圆形标签", by)
        self.assertTrue(any("承载内容" in i for i in by["圆形标签"]))
        self.assertNotIn("叉号标签", by)


class TestPostprocessV2(unittest.TestCase):
    def test_filter_scene_boxes_drops_giant_scene_box(self):
        dets = [{"box": [0.0, 0.0, 0.9, 0.8], "confidence": "high"},
                {"box": [0.1, 0.1, 0.2, 0.2], "confidence": "high"}]
        kept = llm_v2.filter_scene_boxes(dets)
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]["box"], [0.1, 0.1, 0.2, 0.2])

    def test_canonical_class_name_and_compound(self):
        self.assertEqual(llm_v2.canonical_class_name("带U标识弧形支架"), "弧形支架")
        self.assertEqual(llm_v2.canonical_class_name("带T标识弧形支架"), "弧形支架")
        self.assertEqual(llm_v2.canonical_class_name("黑色塑料支架"), "塑料支架")
        self.assertEqual(llm_v2.canonical_class_name("带R标塑料支架"), "塑料支架")
        self.assertEqual(llm_v2.canonical_class_name("带二维码标签线缆"), "线缆")
        self.assertEqual(llm_v2.canonical_class_name("二维码线缆"), "线缆")
        self.assertEqual(llm_v2.canonical_class_name("胶带捆扎长条纸包"), "长条纸包")
        self.assertEqual(llm_v2.canonical_class_name("牛皮纸胶带封口包装"), "牛皮纸包装")
        self.assertTrue(llm_v2.is_compound_class_name("胶带封装箱内物品"))
        self.assertFalse(llm_v2.is_compound_class_name("长条纸包"))

    def test_split_tracks_on_jumps_splits_cross_object_track(self):
        tr = {"uid": 0, "start": 0, "end": 1, "last_t": 1,
              "last_box": [0.436, 0.194, 0.046, 0.294],
              "members": [
                  {"fi": 0, "box": [0.323, 0.244, 0.105, 0.264], "confidence": "high"},
                  {"fi": 1, "box": [0.436, 0.194, 0.046, 0.294], "confidence": "high"}],
              "review": [], "links": []}
        tks = llm_v2.split_tracks_on_jumps([tr])
        self.assertEqual(len(tks), 2)
        self.assertEqual([len(t["members"]) for t in tks], [1, 1])

    def test_postprocess_merges_duplicate_tracks_and_dedupes_frames(self):
        res = {
            "names": ["显示器"], "desc": {"显示器": "屏幕"}, "meta": {}, "aliases": {},
            "dictionary": [], "refs": {},
            "frames": {"f0.jpg": [["显示器", .1, .1, .6, .6]], "f1.jpg": [["显示器", .1, .1, .6, .6]]},
            "tracks": [
                {"track_id": 1, "class": "显示器", "views": [], "review": [],
                 "members": [{"frame": "f0.jpg", "box": [.1, .1, .6, .6], "confidence": "high"},
                             {"frame": "f1.jpg", "box": [.1, .1, .6, .6], "confidence": "high"}]},
                {"track_id": 2, "class": "显示器", "views": [], "review": [],
                 "members": [{"frame": "f0.jpg", "box": [.12, .11, .6, .6], "confidence": "high"},
                             {"frame": "f1.jpg", "box": [.12, .11, .6, .6], "confidence": "high"}]}],
            "review": [], "stats": {}}
        out = llm_v2.postprocess_v2_result(res)
        self.assertEqual(len(out["tracks"]), 1)
        self.assertEqual(len(out["tracks"][0]["members"]), 2)
        self.assertEqual(sum(len(v) for v in out["frames"].values()), 2)
        self.assertEqual(out["stats"]["merged_tracks"], 1)
        self.assertEqual(out["stats"]["dropped_duplicate_boxes"], 2)

    def test_postprocess_merges_adjacent_same_class_fragments(self):
        res = {
            "names": ["线缆"], "desc": {}, "meta": {}, "aliases": {}, "dictionary": [], "refs": {},
            "frames": {"f0.jpg": [], "f1.jpg": []},
            "tracks": [
                {"track_id": 1, "class": "线缆", "views": [], "review": [],
                 "members": [{"frame": "f0.jpg", "box": [.1, .1, .2, .2], "confidence": "high"}]},
                {"track_id": 2, "class": "线缆", "views": [], "review": [],
                 "members": [{"frame": "f1.jpg", "box": [.12, .12, .2, .2], "confidence": "high"}]}],
            "review": [], "stats": {}}
        out = llm_v2.postprocess_v2_result(res)
        self.assertEqual(len(out["tracks"]), 1)
        self.assertEqual([m["frame"] for m in out["tracks"][0]["members"]], ["f0.jpg", "f1.jpg"])

    def test_postprocess_canonicalizes_classes_drops_compound_and_prunes(self):
        res = {
            "names": ["带U标识弧形支架", "带T标识弧形支架", "黑色塑料支架", "带R标塑料支架",
                      "胶带封装箱内物品", "零框杂物"],
            "desc": {"带U标识弧形支架": "", "带T标识弧形支架": "",
                     "黑色塑料支架": "深色塑料支架", "带R标塑料支架": "",
                     "胶带封装箱内物品": "箱内包含两种物品", "零框杂物": "无"},
            "meta": {"黑色塑料支架": {"kind": "支架"}, "带U标识弧形支架": {"kind": "支架"},
                     "带T标识弧形支架": {"kind": "支架"}},
            "aliases": {}, "dictionary": [], "refs": {},
            "frames": {"f0.jpg": []},
            "tracks": [
                {"track_id": 1, "class": "带U标识弧形支架", "views": [], "review": [],
                 "members": [{"frame": "f0.jpg", "box": [.1, .1, .2, .2], "confidence": "high"}]},
                {"track_id": 2, "class": "带T标识弧形支架", "views": [], "review": [],
                 "members": [{"frame": "f0.jpg", "box": [.5, .5, .2, .2], "confidence": "high"}]},
                {"track_id": 3, "class": "黑色塑料支架", "views": [], "review": [],
                 "members": [{"frame": "f0.jpg", "box": [.3, .1, .2, .2], "confidence": "high"}]},
                {"track_id": 4, "class": "胶带封装箱内物品", "views": [], "review": [],
                 "members": [{"frame": "f0.jpg", "box": [.7, .1, .2, .2], "confidence": "high"}]}],
            "review": [], "stats": {}}
        out = llm_v2.postprocess_v2_result(res)
        self.assertEqual(out["names"], ["弧形支架", "塑料支架"])
        self.assertNotIn("零框杂物", out["names"])
        self.assertNotIn("胶带封装箱内物品", out["names"])
        self.assertEqual(len(out["frames"]["f0.jpg"]), 3)
        self.assertEqual(out["stats"]["unresolved"], 1)
        self.assertIn("深色塑料支架", out["desc"]["塑料支架"])
        self.assertTrue(out["desc"]["弧形支架"])
        self.assertEqual(out["stats"]["dropped_compound_tracks"], 1)

    def test_lexicon_can_merge_existing_class_by_alias(self):
        cands = [{"name": "黑色线缆", "desc": "", "meta": {}, "distinguish": ""}]
        with mock.patch.object(llm_v2, "_ask_json", return_value={"classes": [
                {"name": "线缆", "definition": "线缆", "aliases": ["黑色线缆"], "confusing": ""}]}):
            names, desc, meta, aliases, defs = llm_v2.build_dictionary(
                {"model": "fake"}, candidates=cands, existing_names=["黑色线缆"],
                existing_desc={"黑色线缆": "黑色线缆描述"}, auto_add=True)
        self.assertEqual(names, ["线缆"])
        self.assertEqual(aliases["黑色线缆"], "线缆")
        self.assertEqual(desc["线缆"], "黑色线缆描述")


class TestKindMergeHelpers(unittest.TestCase):
    def test_parse_repair_response_formats(self):
        from ltcore.llm_v2 import pipeline as pl
        self.assertEqual(pl._parse_repair_response({"kinds": ["包", "线缆"]}, 2),
                         {0: "包", 1: "线缆"})
        self.assertEqual(pl._parse_repair_response([{"index": 1, "kind": "包"}], 2),
                         {0: "包"})
        self.assertEqual(pl._parse_repair_response({"1": "包", "2": "线缆"}, 2),
                         {0: "包", 1: "线缆"})
        self.assertEqual(pl._parse_repair_response({"results": [{"kind": "支架"}]}, 1),
                         {0: "支架"})
        self.assertEqual(pl._parse_repair_response(None, 2), {})

    def test_build_candidates_separates_shape_and_clusters_by_image(self):
        from ltcore.llm_v2 import kindmerge
        def h(seed):
            arr = np.zeros(256, dtype=bool)
            arr[seed:seed + 40] = True
            return arr
        base = {"confidence": "high", "sharp": 1.0, "meta": {
            "kind": "包", "material": "牛皮纸", "form": "长条圆柱状",
            "structure": "胶带封口", "function": "包裹保护"}}
        obs = [
            dict(base, id=1, frame="f0", box=[0, 0, .1, .4], hash=h(0)),
            dict(base, id=2, frame="f1", box=[0, 0, .1, .4], hash=h(5)),
            dict(base, id=3, frame="f0", box=[.5, 0, .3, .3], hash=h(100),
                 meta={"kind": "包", "material": "牛皮纸", "form": "扁平矩形",
                       "structure": "胶带封口", "function": "包裹保护"}),
        ]
        cands = kindmerge.build_candidates(obs)
        self.assertEqual(len(cands), 2)
        sizes = sorted(c["count"] for c in cands)
        self.assertEqual(sizes, [1, 2])
        # 超过上限时只并入兼容候选；形态/长宽比不兼容的候选宁可剔除，绝不能硬塞进大类
        small = list(cands)
        merged = kindmerge.reduce_candidates(small, {o["id"]: o for o in obs}, max_n=1)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["count"], 2)
        self.assertEqual(merged[0]["sig"][1], "strip")

    def test_reduce_candidates_respects_luma_and_aspect(self):
        from ltcore.llm_v2 import kindmerge
        h = np.ones(256, dtype=bool)
        base = {"confidence": "high", "sharp": 1.0, "hash": h, "meta": {
            "kind": "配件", "material": "塑料", "form": "长条状",
            "structure": "", "function": "支撑"}}
        def o(i, frame, w, cluma):
            return dict(base, id=i, frame=frame, box=[0, 0, w, 0.3], cluma=cluma)
        objs = [o(1, "f1", .08, 185), o(2, "f2", .085, 180),
                o(3, "f3", .08, 25), o(4, "f4", .08, 30), o(5, "f5", .08, 180)]
        obs_by_id = {x["id"]: x for x in objs}
        sig = ("塑料", "strip", "any")
        white_big = kindmerge._make_candidate([objs[0], objs[1]], sig)
        dark_big = kindmerge._make_candidate([objs[2], objs[3]], sig)
        white_small = kindmerge._make_candidate([objs[4]], sig)
        kept = kindmerge.reduce_candidates([white_big, dark_big, white_small], obs_by_id, max_n=2)
        self.assertEqual(len(kept), 2)
        by_luma = {round(c["cluma"]): c for c in kept}
        self.assertEqual(by_luma[30]["members"], [3, 4])   # 深色件不会并入白色候选
        self.assertEqual(sorted(by_luma[180]["members"]), [1, 2, 5])  # 同色同形态可安全合并

    def test_strong_duplicate_merge_keeps_larger_target_when_second(self):
        from ltcore.llm_v2 import pipeline as pl
        h = np.ones(256, dtype=bool)
        obs_by_id = {}
        for i in range(1, 7):
            obs_by_id[i] = {"id": i, "frame": f"f{i}", "box": [0.1, 0.1, .12, .3],
                            "confidence": "high", "sharp": 1.0, "hash": h,
                            "meta": {"kind": "片", "material": "铝合金",
                                     "form": "密集平行条纹板状", "function": "散热"}}
        small = {"name": "小类", "desc": "", "meta": {"kind": "片", "material": "铝合金",
                                                      "form": "密集平行条纹板状"}, "aliases": [],
                 "members": [1, 2], "cand_members": [[1, 2]], "fallback": False}
        large = {"name": "散热鳍片铝板", "desc": "", "meta": {"kind": "片", "material": "铝合金",
                                                             "form": "密集平行条纹板状"}, "aliases": [],
                 "members": [3, 4, 5, 6], "cand_members": [[3, 4, 5, 6]], "fallback": False}
        out = pl._merge_strong_duplicate_entries([small, large], obs_by_id)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["name"], "散热鳍片铝板")
        self.assertEqual(sorted(out[0]["members"]), [1, 2, 3, 4, 5, 6])

    def test_parse_kind_classes_and_prompt(self):
        from ltcore.llm_v2 import kindmerge
        classes = kindmerge.parse_kind_classes(
            {"classes": [{"name": "长条纸包", "desc": "x", "groups": [1, "2", 9],
                          "meta": {"kind": "包", "material": "牛皮纸"}, "aliases": ["纸包"]}]},
            2)
        self.assertEqual(len(classes), 1)
        self.assertEqual(classes[0]["groups"], [1, 2])
        self.assertEqual(classes[0]["aliases"], ["纸包"])
        self.assertEqual(classes[0]["meta"]["material"], "牛皮纸")
        self.assertEqual(kindmerge.parse_kind_classes(None, 2), [])
        p = llm_v2.build_kind_merge_prompt("包", ["- 组1：样本 2 个；kind=包"])
        self.assertIn("「包」", p)
        self.assertIn("组1", p)
        p2 = llm_v2.build_kind_merge_prompt("包", ["- 组1：样本 2 个"],
                                            existing_names=["长条纸包"], auto_add=False)
        self.assertIn("只允许使用以下已有类别", p2)

    def test_generic_name_and_essence_conflict(self):
        issues = llm_v2.validate_ontology(
            ["包装"], {}, {"包装": {"kind": "包", "material": "牛皮纸"}}, kinds=["包"])
        self.assertTrue(any("过于宽泛" in i for x in issues for i in x["issues"]))
        from ltcore.llm_v2 import pipeline as pl
        self.assertTrue(pl._class_essence_conflict([
            {"name": "长条纸包", "meta": {"form": "长条圆柱状"}},
            {"name": "扁平纸包", "meta": {"form": "扁平矩形"}},
        ], {}))
        self.assertTrue(pl._class_essence_conflict([
            {"name": "单根线缆", "meta": {"form": "细长线", "structure": "单根"}},
            {"name": "多股线缆束", "meta": {"form": "线束", "structure": "多股缠绕成束"}},
        ], {}))
        self.assertFalse(pl._class_essence_conflict([
            {"name": "长条纸包", "meta": {"form": "长条圆柱状"}},
            {"name": "长圆纸包", "meta": {"form": "长条状"}},
        ], {}))
        self.assertTrue(pl._class_essence_conflict([
            {"name": "长条纸包", "box": [0, 0, .1, .4], "meta": {"form": "纸包"}},
            {"name": "扁平纸包", "box": [0, 0, .25, .5], "meta": {"form": "纸包"}},
        ], {}))
        # 同属性同图片，但框长宽比差异明显（细长 vs 中等）也必须分候选
        from ltcore.llm_v2 import kindmerge
        h = np.ones(256, dtype=bool)
        base = {"confidence": "high", "sharp": 1.0, "hash": h, "meta": {
            "kind": "包", "material": "牛皮纸", "form": "长方形包裹",
            "structure": "胶带封口", "function": "包装保护"}}
        obs = [dict(base, id=1, frame="f0", box=[0, 0, .08, .4]),
               dict(base, id=2, frame="f1", box=[0, 0, .25, .5])]
        self.assertEqual(len(kindmerge.build_candidates(obs)), 2)

    def test_parse_mixed_groups_and_split(self):
        from ltcore.llm_v2 import kindmerge, pipeline as pl
        mixed = kindmerge.parse_mixed_groups(
            {"mixed_groups": [{"group": 1, "outliers": [2], "reason": "x"}],
             "classes": []}, 2, [3, 3])
        self.assertEqual(mixed, {0: [1]})
        self.assertEqual(kindmerge.parse_mixed_groups({"mixed_groups": {"2": [1, 5]}},
                                                      2, [3, 3]), {1: [0]})
        def h(seed):
            arr = np.zeros(256, dtype=bool)
            arr[seed:seed + 40] = True
            return arr
        obs_by_id = {
            1: {"id": 1, "frame": "f0", "box": [0, 0, .1, .1], "hash": h(0)},
            2: {"id": 2, "frame": "f1", "box": [0, 0, .1, .1], "hash": h(5)},
            3: {"id": 3, "frame": "f2", "box": [0, 0, .1, .1], "hash": h(150)},
        }
        keep, out = pl._split_mixed_candidate(
            {"members": [1, 2, 3], "rep": obs_by_id[1]},
            {"outlier_ids": [3], "keep_ids": [1, 2]}, obs_by_id)
        self.assertEqual(keep, [1, 2])
        self.assertEqual(out, [3])


if __name__ == "__main__":
    unittest.main(verbosity=2)
