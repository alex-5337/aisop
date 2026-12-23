# -*- coding: utf-8 -*-
r"""llm_v2 通用视觉外观特征测试：旋转平均向量与模型不可用回退。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

_TRAINER = Path(__file__).resolve().parent.parent  # code/trainer
if str(_TRAINER) not in sys.path:
    sys.path.insert(0, str(_TRAINER))

from ltcore import llm_v2  # noqa: E402
from ltcore.llm_v2 import visemb  # noqa: E402


class TestVisEmb(unittest.TestCase):
    def test_embed_crop_rotation_avg_normalizes_and_rotates_views(self):
        seen = []

        def fake(im):
            seen.append(im.size)
            return [1.0, 3.0]

        im = Image.new("RGB", (10, 4), (10, 20, 30))
        v = visemb.embed_crop_rotation_avg(im, fake, rotations=4)
        self.assertEqual(len(seen), 4)
        self.assertEqual(seen[0], (10, 4))
        self.assertEqual(seen[1], (4, 10))  # 90° 旋转后宽高互换
        self.assertAlmostEqual(float(np.linalg.norm(v)), 1.0, places=5)
        self.assertAlmostEqual(float(v[0] / v[1]), 1.0 / 3.0, places=4)

    def test_embed_crop_rotation_avg_skips_invalid_vectors(self):
        vecs = iter([None, [0.0, 0.0], [2.0, 0.0], [2.0, 0.0]])

        def fake(_im):
            return next(vecs)

        im = Image.new("RGB", (8, 8), (0, 0, 0))
        v = visemb.embed_crop_rotation_avg(im, fake, rotations=4)
        self.assertEqual(v.tolist(), [1.0, 0.0])

    def test_load_obs_embeddings_model_unavailable_marks_none(self):
        obs = [{"id": 1, "box": [0.1, 0.1, 0.2, 0.2]}]
        logs = []
        with mock.patch("ltcore.llm.tracking._reid_session", return_value=None):
            ok = visemb.load_obs_embeddings(obs, on_log=logs.append)
        self.assertFalse(ok)
        self.assertIsNone(obs[0]["emb"])
        self.assertTrue(any("不可用" in m for m in logs))

    def test_load_obs_embeddings_fills_rotation_averaged_vector(self):
        obs = [{"id": 1, "box": [0.1, 0.1, 0.2, 0.2]}]
        im = Image.new("RGB", (6, 6), (50, 60, 70))
        calls = []

        def fake_embed(image, bbox, sess, pad=0.05):
            calls.append((image.size, bbox, pad))
            return np.array([1.0, 0.0, 0.0], dtype="float32")

        with mock.patch("ltcore.llm.tracking._reid_session", return_value=("fake", None)), \
                mock.patch("ltcore.llm.tracking._reid_embed", side_effect=fake_embed), \
                mock.patch.object(visemb, "_obs_crop_im", return_value=im):
            ok = visemb.load_obs_embeddings(obs, on_log=lambda _m: None)
        self.assertTrue(ok)
        self.assertIsNotNone(obs[0]["emb"])
        self.assertEqual(len(calls), visemb.VISEMB_ROTATIONS)
        self.assertEqual(calls[0][1], [0.0, 0.0, 1.0, 1.0])
        self.assertEqual(calls[0][2], 0.0)
        self.assertAlmostEqual(float(np.linalg.norm(obs[0]["emb"])), 1.0, places=5)

    def test_load_obs_embeddings_respects_rotations_param(self):
        obs = [{"id": 1, "box": [0.1, 0.1, 0.2, 0.2]}]
        im = Image.new("RGB", (6, 6), (50, 60, 70))
        calls = []
        logs = []

        def fake_embed(image, bbox, sess, pad=0.05):
            calls.append(image.size)
            return np.array([1.0, 0.0], dtype="float32")

        with mock.patch("ltcore.llm.tracking._reid_session", return_value=("fake", None)), \
                mock.patch("ltcore.llm.tracking._reid_embed", side_effect=fake_embed), \
                mock.patch.object(visemb, "_obs_crop_im", return_value=im):
            ok = visemb.load_obs_embeddings(obs, on_log=logs.append, rotations=3, workers=2)
        self.assertTrue(ok)
        self.assertEqual(len(calls), 3)
        self.assertTrue(any("3 向旋转平均" in m for m in logs))

    def test_normalize_track_cfg_emb_rotations_int_and_bounds(self):
        from ltcore.config import normalize_track_cfg
        self.assertEqual(normalize_track_cfg(None)["emb_rotations"], 8)
        self.assertEqual(normalize_track_cfg({"emb_rotations": 0})["emb_rotations"], 1)
        self.assertEqual(normalize_track_cfg({"emb_rotations": 20})["emb_rotations"], 16)
        v = normalize_track_cfg({"emb_rotations": "6"})["emb_rotations"]
        self.assertEqual(v, 6)
        self.assertIsInstance(v, int)

    def test_pipeline_passes_cfg_rotations_and_workers(self):
        import tempfile
        from ltcore.llm_v2 import annotate_v2, pipeline as pl
        from v2_fixtures import BOX_A, _kind, _make_image, _patch_llm
        tmp = tempfile.TemporaryDirectory(prefix="visemb_cfg_", ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        frames = [_make_image(root / "images" / "v" / ("f%03d.png" % i), seed=i, size=200)
                  for i in range(2)]

        def fake(cfg, prompt, images, timeout=120, temperature=None):
            k = _kind(prompt)
            if k == "detect":
                x, y, w, h = BOX_A
                return {"objects": [{"box": [int(x * 1000), int(y * 1000),
                                             int((x + w) * 1000), int((y + h) * 1000)],
                                     "confidence": "high",
                                     "meta": {"kind": "盒", "material": "硬塑料",
                                              "form": "方形"}}]}
            if k == "miss":
                return {"objects": []}
            if k == "kindmerge":
                return {"classes": [{"name": "测试盒", "desc": "",
                                     "meta": {"kind": "盒"},
                                     "groups": list(range(1, len(images) + 1)),
                                     "aliases": []}]}
            return {}

        seen = {}
        real = pl.load_obs_embeddings

        def spy(*args, **kwargs):
            seen.update(kwargs)
            return real(*args, **kwargs)

        with _patch_llm(fake), mock.patch.object(pl, "load_obs_embeddings", side_effect=spy):
            annotate_v2({"model": "fake", "workers": 2,
                         "track_cfg": {"emb_rotations": 3}}, frames,
                        project_root=root, auto_add=True, workers=2)
        self.assertEqual(seen.get("rotations"), 3)
        self.assertEqual(seen.get("workers"), 2)