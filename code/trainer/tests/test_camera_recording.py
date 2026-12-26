# -*- coding: utf-8 -*-
"""摄像头录像测试：文件命名与超过阈值自动切片。"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

_TRAINER = Path(__file__).resolve().parent.parent
if str(_TRAINER) not in sys.path:
    sys.path.insert(0, str(_TRAINER))

from ltcore.media import CameraRecorder  # noqa: E402
from ltcore.media import camera as cam  # noqa: E402


class _FakeCap:
    def __init__(self, *args):
        self.released = False

    def isOpened(self):
        return True

    def set(self, *args):
        return True

    def get(self, prop):
        import cv2
        if prop == cv2.CAP_PROP_FPS:
            return 25.0
        return 0

    def read(self):
        return True, np.zeros((48, 64, 3), dtype=np.uint8)

    def release(self):
        self.released = True


class _ClosedCap(_FakeCap):
    def isOpened(self):
        return False


class _FakeWriter:
    instances = []

    def __init__(self, path, fourcc, fps, size):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_bytes(b"")
        self.fourcc = fourcc
        self.fps = fps
        self.size = size
        self.frames = 0
        self.released = False
        _FakeWriter.instances.append(self)

    def isOpened(self):
        return True

    def write(self, frame):
        self.frames += 1
        with self.path.open("ab") as fh:
            fh.write(b"x" * 700)

    def release(self):
        self.released = True


class TestCameraRecorder(unittest.TestCase):
    def setUp(self):
        _FakeWriter.instances = []

    def test_segment_names_and_auto_split(self):
        tmp = tempfile.TemporaryDirectory(prefix="camrec_")
        self.addCleanup(tmp.cleanup)
        out = Path(tmp.name)
        with mock.patch("cv2.VideoCapture", _FakeCap), \
                mock.patch("cv2.VideoWriter", _FakeWriter):
            rec = CameraRecorder(max_segment_bytes=1500)
            rec.open(0)
            self.assertEqual((rec.width, rec.height), (64, 48))
            self.assertEqual(rec.fps, 25.0)
            first = rec.start_recording(out)
            self.assertTrue(first.name.startswith("record_"))
            self.assertEqual(first.suffix, ".mp4")
            frame = np.zeros((48, 64, 3), dtype=np.uint8)
            self.assertIsNone(rec.write_frame(frame))
            self.assertIsNone(rec.write_frame(frame))
            rec.write_frame(frame)  # 3 * 700 = 2100，达到切片阈值
            rotated = rec.write_frame(frame)  # 下一帧切到第 2 段
            self.assertIsNotNone(rotated)
            self.assertEqual(Path(rotated["path"]), first)
            self.assertEqual(rotated["frames"], 3)
            self.assertGreaterEqual(rotated["size"], 1500)
            self.assertEqual(rec.current_path.name, first.stem + "_02.mp4")
            res = rec.stop_recording()
            self.assertEqual(len(res["segments"]), 2)
            self.assertEqual(res["total_frames"], 4)
            self.assertEqual(Path(res["segments"][1]["path"]).name,
                             first.stem + "_02.mp4")
            self.assertTrue(first.exists())
            self.assertTrue(rec.current_path.exists())
            rec.close()
            self.assertEqual(len(_FakeWriter.instances), 2)
            self.assertTrue(all(w.released for w in _FakeWriter.instances))

    def test_session_base_avoids_existing_file(self):
        tmp = tempfile.TemporaryDirectory(prefix="camrec_name_")
        self.addCleanup(tmp.cleanup)
        out = Path(tmp.name)
        fixed = "record_20261226_120000"
        with mock.patch.object(cam.time, "strftime", return_value=fixed):
            self.assertEqual(cam._new_session_base(out), fixed)
            (out / f"{fixed}.mp4").write_bytes(b"x")
            self.assertEqual(cam._new_session_base(out), fixed + "_2")

    def test_open_failure_raises(self):
        with mock.patch("cv2.VideoCapture", _ClosedCap):
            rec = CameraRecorder()
            with self.assertRaises(RuntimeError):
                rec.open(0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
