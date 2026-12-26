# -*- coding: utf-8 -*-
r"""训练后端离线回归：本地权重解析优先、缺权重不联网下载、禁用 Ultralytics 联网检查。"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

_TRAINER = Path(__file__).resolve().parent.parent
if str(_TRAINER) not in sys.path:
    sys.path.insert(0, str(_TRAINER))

import train_backend as tb  # noqa: E402


class TestTrainOffline(unittest.TestCase):
    def test_env_disables_ultralytics_online_checks(self):
        self.assertEqual(os.environ.get("YOLO_OFFLINE"), "true")
        self.assertEqual(os.environ.get("YOLO_AUTOINSTALL"), "false")

    def test_resolve_local_model_finds_bundled_weight(self):
        with tempfile.TemporaryDirectory(prefix="tb_offline_") as td:
            root = Path(td)
            w = root / "yolo11n.pt"
            w.write_bytes(b"x")
            self.assertEqual(tb.resolve_local_model("yolo11n.pt", root), str(w.resolve()))
            self.assertEqual(tb.resolve_local_model(str(w), root), str(w.resolve()))

    def test_resolve_missing_model_returns_none_without_download(self):
        with tempfile.TemporaryDirectory(prefix="tb_offline2_") as td:
            self.assertIsNone(tb.resolve_local_model("not_exists_yolo.pt", Path(td)))
        self.assertIsNone(tb.resolve_local_model("", Path(tempfile.gettempdir())))


if __name__ == "__main__":
    unittest.main(verbosity=2)
