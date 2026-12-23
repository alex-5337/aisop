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