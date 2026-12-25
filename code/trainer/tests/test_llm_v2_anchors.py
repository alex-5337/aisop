# -*- coding: utf-8 -*-
r"""llm_v2 关键帧锚点找框与本地跟踪补框回归。"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_TRAINER = Path(__file__).resolve().parent.parent  # code/trainer
if str(_TRAINER) not in sys.path:
    sys.path.insert(0, str(_TRAINER))

from ltcore.llm_v2 import annotate_v2  # noqa: E402
from ltcore.llm_v2 import anchors as anchors_mod  # noqa: E402
from v2_fixtures import BOX_A, _kind, _make_image, _patch_llm  # noqa: E402


def _px(box):
    x, y, w, h = box
    return [int(round(x * 1000)), int(round(y * 1000)),
            int(round((x + w) * 1000)), int(round((y + h) * 1000))]


class _FakeCache:
    def __init__(self, fps="20"):
        self.fps = fps
        self.store = {}

    def get_app_state(self, key):
        return self.fps if key.startswith("video_fps_") else None

    def inv_cache_get(self, pid, path, sig):
        return None

    def inv_cache_put(self, pid, path, sig, names, desc, meta=None):
        pass

    def kind_vocab_add(self, pid, kind):
        pass


class TestSelectAnchors(unittest.TestCase):
    def test_project_video_samples_anchors_and_keeps_photos(self):
        tmp = tempfile.TemporaryDirectory(prefix="llmv2_anchor_sel_")
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        vdir = root / "images" / "video" / "vid1"
        vdir.mkdir(parents=True)
        frames = []
        for i in range(70):
            p = vdir / ("%05d.jpg" % i)
            p.write_bytes(b"x")
            frames.append(p)
        photo = root / "images" / "photo" / "p1.jpg"
        photo.parent.mkdir(parents=True)
        photo.write_bytes(b"x")
        images = frames + [photo]
        anchors, info = anchors_mod.select_anchor_frames(
            {"anchor_sec": 0.25}, images, project_root=root, cache=_FakeCache("20"))
        # fps 20 × 0.25s = 步长 5：0,5,...,65 + 尾帧 69，共 15 个视频锚点；独立图片始终保留
        self.assertEqual(info["videos"]["vid1"]["stride"], 5)
        self.assertEqual(info["videos"]["vid1"]["anchors"], 15)
        self.assertEqual(len(anchors), 16)
        self.assertIn(frames[0], anchors)
        self.assertIn(frames[-1], anchors)
        self.assertIn(frames[65], anchors)
        self.assertNotIn(frames[1], anchors)
        self.assertIn(photo, anchors)
        self.assertTrue(info["sampled"])

    def test_small_video_group_keeps_all_frames(self):
        tmp = tempfile.TemporaryDirectory(prefix="llmv2_anchor_small_")
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        vdir = root / "images" / "video" / "vid1"
        vdir.mkdir(parents=True)
        frames = []
        for i in range(10):
            p = vdir / ("%05d.jpg" % i)
            p.write_bytes(b"x")
            frames.append(p)
        anchors, info = anchors_mod.select_anchor_frames(
            {"anchor_sec": 0.25}, frames, project_root=root, cache=_FakeCache("20"))
        self.assertEqual(anchors, frames)
        self.assertFalse(info["sampled"])

    def test_no_project_root_keeps_all_frames(self):
        frames = [Path("a.jpg"), Path("b.jpg")]
        anchors, info = anchors_mod.select_anchor_frames({}, frames, project_root=None)
        self.assertEqual(anchors, frames)
        self.assertFalse(info["sampled"])


class TestPropagateAnchorDets(unittest.TestCase):
    def _images(self, n=5):
        tmp = tempfile.TemporaryDirectory(prefix="llmv2_anchor_prop_")
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        vdir = root / "images" / "video" / "vid1"
        vdir.mkdir(parents=True)
        imgs = []
        for i in range(n):
            p = vdir / ("%05d.jpg" % i)
            p.write_bytes(b"x")
            imgs.append(p)
        rel = {p: "video/vid1/%s" % p.name for p in imgs}
        return imgs, rel

    def test_propagate_inherits_meta_and_dedupes_two_way(self):
        images, rel = self._images(5)
        anchors = [images[0], images[4]]
        dets = {anchors[0]: [{"box": [0.1, 0.1, 0.2, 0.2], "class": "纸包",
                              "meta": {"kind": "包", "form": "扁平"}}],
                anchors[1]: [{"box": [0.12, 0.1, 0.2, 0.2], "class": "纸包",
                              "meta": {"kind": "包", "form": "扁平"}}]}
        calls = []

        def fake_prop(keys, frames, imgs, display_name, on_log=None, score_thr=0.2):
            calls.append((keys, imgs))
            out = {}
            for k, v in frames.items():
                out[k] = list(v)
            src = list(frames.get(display_name(keys[0])) or [])
            for p in imgs:
                nm = display_name(p)
                if nm in out:
                    continue
                out[nm] = [list(src[0])] if src else []
            return out, 0, 0

        with mock.patch.object(anchors_mod, "propagate_local_boxes", fake_prop):
            out, info = anchors_mod.propagate_anchor_dets(
                anchors, images, dets, rel, {"track_cfg": {}})
        self.assertEqual(len(calls), 2)  # 正向 + 反向各一次
        self.assertEqual(info["propagated_frames"], 3)
        self.assertEqual(info["propagated_boxes"], 3)  # 同框两向重叠去重为 1
        self.assertEqual(info["missed"], [])
        for mid in images[1:4]:
            self.assertEqual(len(out[mid]), 1)
            d = out[mid][0]
            self.assertEqual(d["meta"]["kind"], "包")
            self.assertEqual(d["meta"]["form"], "扁平")
            self.assertEqual(d["class"], "纸包")
        # 锚点帧原检测结果不被覆盖
        self.assertEqual(out[anchors[0]], dets[anchors[0]])

    def test_propagate_missing_frames_reported_for_fallback(self):
        images, rel = self._images(4)
        anchors = [images[0], images[3]]
        dets = {anchors[0]: [], anchors[1]: []}

        def empty_prop(keys, frames, imgs, display_name, on_log=None, score_thr=0.2):
            return dict(frames), 0, 0  # 模拟跟踪器未处理中间帧

        with mock.patch.object(anchors_mod, "propagate_local_boxes", empty_prop):
            out, info = anchors_mod.propagate_anchor_dets(
                anchors, images, dets, rel, {"track_cfg": {}})
        self.assertEqual(info["missed"], images[1:3])
        for p in images[1:3]:
            self.assertEqual(out[p], [])


class TestAnchorPipelineWiring(unittest.TestCase):
    def test_video_long_enough_uses_anchor_detect_and_fills_middle_frames(self):
        tmp = tempfile.TemporaryDirectory(prefix="llmv2_anchor_e2e_",
                                          ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        frames = [_make_image(root / "images" / "video" / "vid1" / ("f%03d.png" % i),
                              seed=i, size=64) for i in range(8)]
        detect_frames_seen = []

        def fake(cfg, prompt, images, timeout=120, temperature=None):
            k = _kind(prompt)
            if k == "detect":
                detect_frames_seen.append(len(images))
                return {"objects": [{"box": _px(BOX_A), "confidence": "high",
                                     "meta": {"kind": "盒", "material": "硬塑料",
                                              "form": "方形"}}]}
            if k == "miss":
                return {"objects": []}
            if k == "trackname":
                return {"usable": True, "name": "测试盒", "desc": "",
                        "meta": {"kind": "盒", "material": "硬塑料", "form": "方形"},
                        "aliases": []}
            raise AssertionError(k)

        def fake_prop(keys, frames_in, imgs, display_name, on_log=None, score_thr=0.2):
            out = {k: list(v) for k, v in frames_in.items()}
            src = list(frames_in.get(display_name(keys[0])) or [])
            for p in imgs:
                nm = display_name(p)
                if nm not in out:
                    out[nm] = [list(src[0])] if src else []
            return out, 0, 0

        cache = _FakeCache("20")
        with _patch_llm(fake), \
                mock.patch.object(anchors_mod, "ANCHOR_MIN_VIDEO_FRAMES", 5), \
                mock.patch.object(anchors_mod, "propagate_local_boxes", fake_prop):
            res = annotate_v2({"model": "fake", "workers": 2, "annotate_mode": "track"},
                              frames, project_root=root, auto_add=True, workers=2,
                              cache=cache, pid="p1")
        # 8 帧、步长 5 → 锚点 0/5/7 共 3 帧送模型，其余 5 帧本地跟踪补框
        self.assertEqual(len(detect_frames_seen), 3)  # 每个锚点帧单发一次找框
        self.assertEqual(res["stats"]["detect_calls"], 3)
        self.assertEqual(res["stats"]["anchor_frames"], 3)
        self.assertEqual(res["stats"]["propagated_frames"], 5)
        self.assertEqual(res["stats"]["propagated_boxes"], 5)
        # 锚点 3 框 + 中间帧本地跟踪补 5 框 → 全部 8 帧都有框且类别名由锚点继承
        self.assertEqual(sum(len(v) for v in res["frames"].values()), 8)
        for boxes in res["frames"].values():
            self.assertEqual(boxes[0][0], "测试盒")
        self.assertEqual(res["names"], ["测试盒"])
        self.assertEqual(res["stats"]["unresolved"], 0)


if __name__ == "__main__":
    unittest.main()
