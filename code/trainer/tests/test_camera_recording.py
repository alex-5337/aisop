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
        self._probe = mock.patch.object(cam, "probe_camera_controls", return_value={})
        self._probe.start()
        self.addCleanup(self._probe.stop)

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

    def test_open_applies_camera_parameters(self):
        import cv2

        class ParamCap(_FakeCap):
            def __init__(self, *args):
                super().__init__(*args)
                self.calls = {}

            def set(self, prop, value):
                self.calls[prop] = value
                return True

        cap = ParamCap()
        cap_calls = []

        def open_cap(*args, **kwargs):
            cap_calls.append(args)
            return cap

        with mock.patch("cv2.VideoCapture", side_effect=open_cap), \
                mock.patch("cv2.VideoWriter", _FakeWriter):
            rec = CameraRecorder()
            rec.open(2, backend="dshow", width=1280, height=720, fps=30,
                     fourcc="MJPG", props={"brightness": 12, "exposure": -5})
            self.assertEqual(cap_calls[0][0], 2)
            self.assertEqual(cap.calls[cv2.CAP_PROP_FRAME_WIDTH], 1280)
            self.assertEqual(cap.calls[cv2.CAP_PROP_FRAME_HEIGHT], 720)
            self.assertEqual(cap.calls[cv2.CAP_PROP_FPS], 30)
            self.assertEqual(cap.calls[cv2.CAP_PROP_BRIGHTNESS], 12)
            self.assertEqual(cap.calls[cv2.CAP_PROP_EXPOSURE], -5)
            self.assertEqual(cap.calls[cv2.CAP_PROP_FOURCC],
                             cv2.VideoWriter_fourcc(*"MJPG"))
            rec.close()

    def test_apply_live_updates_fps_and_control_offsets(self):
        import cv2

        class LiveCap(_FakeCap):
            def __init__(self, *args):
                super().__init__(*args)
                self.calls = {}
                self.fps_val = 25.0

            def set(self, prop, value):
                self.calls[prop] = value
                if prop == cv2.CAP_PROP_FPS:
                    self.fps_val = float(value)
                return True

            def get(self, prop):
                if prop == cv2.CAP_PROP_FPS:
                    return self.fps_val
                return super().get(prop)

        cap = LiveCap()
        with mock.patch("cv2.VideoCapture", side_effect=lambda *a, **k: cap), \
                mock.patch("cv2.VideoWriter", _FakeWriter):
            rec = CameraRecorder()
            rec.open(0)
            cap.calls.clear()
            rec.apply_live(fps=20, offsets={"brightness": 15, "exposure": -5})
            self.assertEqual(cap.calls[cv2.CAP_PROP_FPS], 20.0)
            self.assertEqual(rec.fps, 20.0)
            self.assertEqual(cap.calls[cv2.CAP_PROP_BRIGHTNESS], 15.0)
            self.assertEqual(cap.calls[cv2.CAP_PROP_EXPOSURE], -5.0)
            self.assertNotIn(cv2.CAP_PROP_FRAME_WIDTH, cap.calls)
            rec.close()

    def test_apply_live_focus_and_zoom(self):
        import cv2

        class ControlCap(_FakeCap):
            def __init__(self, *args):
                super().__init__(*args)
                self.calls = {}
                self.values = {cv2.CAP_PROP_FOCUS: 397.0, cv2.CAP_PROP_ZOOM: 0.0,
                               cv2.CAP_PROP_AUTOFOCUS: 2.0}

            def set(self, prop, value):
                self.calls[prop] = value
                if prop == cv2.CAP_PROP_AUTOFOCUS:
                    self.values[prop] = 1.0 if value else 2.0
                    if value:
                        # 模拟硬件自动对焦动作：焦点发生变化
                        self.values[cv2.CAP_PROP_FOCUS] = 450.0
                else:
                    self.values[prop] = float(value)
                return True

            def get(self, prop):
                if prop in self.values:
                    return self.values[prop]
                return super().get(prop)

        cap = ControlCap()
        with mock.patch("cv2.VideoCapture", side_effect=lambda *a, **k: cap), \
                mock.patch("cv2.VideoWriter", _FakeWriter):
            rec = CameraRecorder()
            rec.open(0)
            self.assertEqual((rec.focus, rec.zoom, rec.autofocus), (397, 0, False))
            cap.calls.clear()
            rec.apply_live(focus=500, zoom=40)
            self.assertEqual(cap.calls[cv2.CAP_PROP_FOCUS], 500.0)
            self.assertNotIn(cv2.CAP_PROP_ZOOM, cap.calls)
            self.assertEqual((rec.focus, rec.zoom), (500, 40))
            rec.apply_live(focus=9999)
            self.assertEqual(cap.calls[cv2.CAP_PROP_FOCUS], 1023.0)
            self.assertEqual(rec.focus, 1023)
            cap.calls.clear()
            rec.apply_live(autofocus=True)
            self.assertEqual(cap.calls[cv2.CAP_PROP_AUTOFOCUS], 1)
            self.assertTrue(rec.autofocus)
            cap.calls.clear()
            rec.apply_live(focus=100)
            self.assertNotIn(cv2.CAP_PROP_FOCUS, cap.calls)
            rec.apply_live(autofocus=False)
            self.assertEqual(cap.calls[cv2.CAP_PROP_AUTOFOCUS], 0)
            self.assertFalse(rec.autofocus)
            rec.apply_live(focus=123)
            self.assertEqual(rec.focus, 123)
            rec.close()

    def test_apply_live_resolution_uses_mjpg_after_width_height(self):
        import cv2

        class OrderCap(_FakeCap):
            def __init__(self, *args):
                super().__init__(*args)
                self.order = []
                self.calls = {}

            def set(self, prop, value):
                self.order.append(prop)
                self.calls[prop] = value
                return True

        cap = OrderCap()
        with mock.patch("cv2.VideoCapture", side_effect=lambda *a, **k: cap), \
                mock.patch("cv2.VideoWriter", _FakeWriter):
            rec = CameraRecorder()
            rec.open(0)
            cap.order.clear()
            cap.calls.clear()
            rec.apply_live(width=1920, height=1080)
            self.assertEqual(cap.calls[cv2.CAP_PROP_FRAME_WIDTH], 1920)
            self.assertEqual(cap.calls[cv2.CAP_PROP_FRAME_HEIGHT], 1080)
            self.assertEqual(cap.calls[cv2.CAP_PROP_FOURCC],
                             cv2.VideoWriter_fourcc(*"MJPG"))
            self.assertLess(cap.order.index(cv2.CAP_PROP_FRAME_WIDTH),
                            cap.order.index(cv2.CAP_PROP_FOURCC))
            self.assertLess(cap.order.index(cv2.CAP_PROP_FRAME_HEIGHT),
                            cap.order.index(cv2.CAP_PROP_FOURCC))
            cap.calls.clear()
            rec.apply_live(width=1280, height=720, fourcc="YUY2")
            self.assertEqual(cap.calls[cv2.CAP_PROP_FOURCC],
                             cv2.VideoWriter_fourcc(*"YUY2"))
            rec.close()

    def test_auto_focus_falls_back_to_software_sweep(self):
        import cv2

        class SoftFocusCap(_FakeCap):
            def __init__(self, *args):
                super().__init__(*args)
                self.calls = {}
                self.focus_val = 100.0
                self.af_val = 2.0
                self.target = 500

            def set(self, prop, value):
                self.calls[prop] = value
                if prop == cv2.CAP_PROP_FOCUS:
                    self.focus_val = float(value)
                elif prop == cv2.CAP_PROP_AUTOFOCUS:
                    self.af_val = 1.0 if value else 2.0
                return True

            def get(self, prop):
                if prop == cv2.CAP_PROP_FOCUS:
                    return self.focus_val
                if prop == cv2.CAP_PROP_AUTOFOCUS:
                    return self.af_val
                return super().get(prop)

            def read(self):
                frame = np.full((48, 64, 3), 128, dtype=np.uint8)
                if abs(self.focus_val - self.target) <= 60:
                    frame[::2, ::2] = 255
                    frame[1::2, 1::2] = 0
                return True, frame

        ranges = {
            "focus": {"min": 0, "max": 1000, "step": 1, "default": 510, "auto": True},
            "autofocus": True,
        }
        cap = SoftFocusCap()
        with mock.patch.object(cam, "probe_camera_controls", return_value=ranges), \
                mock.patch.object(cam.time, "sleep", lambda *_a: None), \
                mock.patch("cv2.VideoCapture", side_effect=lambda *a, **k: cap), \
                mock.patch("cv2.VideoWriter", _FakeWriter):
            rec = CameraRecorder()
            rec.open(0)
            rec.apply_live(autofocus=True)
            self.assertTrue(rec.autofocus)
            self.assertLessEqual(abs(rec.focus - 500), 70)
            self.assertEqual(int(cap.calls[cv2.CAP_PROP_FOCUS]), rec.focus)
            self.assertEqual(cap.af_val, 2.0)  # 软件扫描时已关闭硬件自动对焦
            rec.close()

    def test_open_uses_probed_ranges_and_clamps_focus_and_offsets(self):
        import cv2

        class ProbeCap(_FakeCap):
            def __init__(self, *args):
                super().__init__(*args)
                self.calls = {}
                self.values = {cv2.CAP_PROP_FOCUS: 397.0,
                               cv2.CAP_PROP_BRIGHTNESS: 0.0,
                               cv2.CAP_PROP_EXPOSURE: -5.0,
                               cv2.CAP_PROP_AUTOFOCUS: 2.0}

            def set(self, prop, value):
                self.calls[prop] = value
                self.values[prop] = float(value)
                return True

            def get(self, prop):
                if prop in self.values:
                    return self.values[prop]
                return super().get(prop)

        ranges = {
            "focus": {"min": 0, "max": 1000, "step": 1, "default": 510, "auto": True},
            "autofocus": True,
            "brightness": {"min": -64, "max": 64, "step": 1, "default": 0, "auto": False},
            "exposure": {"min": -7, "max": 0, "step": 1, "default": -5, "auto": False},
        }
        cap = ProbeCap()
        with mock.patch.object(cam, "probe_camera_controls", return_value=ranges), \
                mock.patch("cv2.VideoCapture", side_effect=lambda *a, **k: cap), \
                mock.patch("cv2.VideoWriter", _FakeWriter):
            rec = CameraRecorder()
            rec.open(0)
            self.assertEqual(rec.ranges, ranges)
            self.assertEqual(rec.focus, 397)
            self.assertEqual(rec.control_base["exposure"], -5.0)
            rec.apply_live(focus=1500)
            self.assertEqual(cap.calls[cv2.CAP_PROP_FOCUS], 1000.0)
            self.assertEqual(rec.focus, 1000)
            rec.apply_live(offsets={"brightness": 100, "exposure": 20})
            self.assertEqual(cap.calls[cv2.CAP_PROP_BRIGHTNESS], 64.0)
            self.assertEqual(cap.calls[cv2.CAP_PROP_EXPOSURE], 0.0)
            rec.close()

    def test_open_disables_focus_when_camera_has_no_focus(self):
        import cv2

        class NoFocusCap(_FakeCap):
            def __init__(self, *args):
                super().__init__(*args)
                self.values = {cv2.CAP_PROP_FOCUS: 397.0, cv2.CAP_PROP_AUTOFOCUS: 1.0}

            def get(self, prop):
                if prop in self.values:
                    return self.values[prop]
                return super().get(prop)

        ranges = {
            "brightness": {"min": 0, "max": 100, "step": 1, "default": 50, "auto": False},
        }
        with mock.patch.object(cam, "probe_camera_controls", return_value=ranges), \
                mock.patch("cv2.VideoCapture", side_effect=lambda *a, **k: NoFocusCap()), \
                mock.patch("cv2.VideoWriter", _FakeWriter):
            rec = CameraRecorder()
            rec.open(1)
            self.assertEqual(rec.ranges, ranges)
            self.assertEqual(rec.focus, 0)
            self.assertFalse(rec.autofocus)
            rec.close()

    def test_probe_query_range_maps_caps_and_bounds(self):
        from ltcore.media.camera_controls import _query_range

        class _Ctl:
            def GetRange(self, prop):
                return (-64, 64, 1, 0, 2)

        self.assertEqual(_query_range(_Ctl(), 0),
                         {"min": -64, "max": 64, "step": 1, "default": 0, "auto": False})

        class _AutoCtl:
            def GetRange(self, prop):
                return (0, 1000, 1, 510, 3)

        self.assertEqual(_query_range(_AutoCtl(), 6),
                         {"min": 0, "max": 1000, "step": 1, "default": 510, "auto": True})

    def test_dialog_applies_camera_ranges_on_switch(self):
        from trainer_ui.camera_record_dialog import CameraRecordDialog

        class _Slider:
            def __init__(self):
                self.ranges = []
                self.state = "normal"

            def set_range(self, lo, hi):
                self.ranges.append((int(lo), int(hi)))

            def configure(self, **kw):
                self.state = kw.get("state", self.state)

        class _Var:
            def __init__(self, value=False):
                self.value = value

            def get(self):
                return self.value

        dlg = object.__new__(CameraRecordDialog)
        dlg._sliders = {key: _Slider() for key in (
            "focus", "zoom", "brightness", "contrast", "saturation", "exposure",
            "gain", "fps")}
        dlg._supported = {"focus": True, "autofocus": True, "brightness": True,
                          "contrast": True, "saturation": True, "exposure": True,
                          "gain": True}
        dlg._autofocus_var = _Var(False)
        dlg._autofocus_check = _Slider()
        dlg._snap = lambda: {"phase": "preview"}
        payload = {
            "ranges": {
                "focus": {"min": 0, "max": 1000, "step": 1, "default": 510, "auto": True},
                "autofocus": True,
                "brightness": {"min": -64, "max": 64, "step": 1, "default": 0, "auto": False},
                "contrast": {"min": 64, "max": 192, "step": 1, "default": 128, "auto": False},
                "saturation": {"min": 0, "max": 255, "step": 1, "default": 128, "auto": False},
                "exposure": {"min": -7, "max": 0, "step": 1, "default": -5, "auto": False},
                "gain": {"min": 0, "max": 64, "step": 1, "default": 0, "auto": False},
            },
            "base": {"brightness": 0.0, "contrast": 129.0, "saturation": 129.0,
                     "exposure": -5.0, "gain": 6.0},
        }
        dlg._apply_camera_ranges(payload)
        self.assertEqual(dlg._sliders["focus"].ranges[-1], (0, 1000))
        self.assertEqual(dlg._sliders["brightness"].ranges[-1], (-64, 64))
        self.assertEqual(dlg._sliders["contrast"].ranges[-1], (-65, 63))
        self.assertEqual(dlg._sliders["saturation"].ranges[-1], (-129, 126))
        self.assertEqual(dlg._sliders["exposure"].ranges[-1], (-2, 5))
        self.assertEqual(dlg._sliders["gain"].ranges[-1], (-6, 58))
        self.assertTrue(all(dlg._supported.values()))
        dlg._sync_control_states(True)
        self.assertEqual(dlg._sliders["focus"].state, "normal")
        self.assertEqual(dlg._autofocus_check.state, "normal")
        # 切到不支持对焦的摄像头：对焦滑块与自动对焦禁用
        dlg._apply_camera_ranges({
            "ranges": {"brightness": {"min": 0, "max": 100, "step": 1, "default": 50,
                                      "auto": False}},
            "base": {"brightness": 51.0},
        })
        self.assertEqual(dlg._sliders["brightness"].ranges[-1], (-51, 49))
        dlg._sync_control_states(True)
        self.assertEqual(dlg._sliders["focus"].state, "disabled")
        self.assertEqual(dlg._autofocus_check.state, "disabled")
        self.assertEqual(dlg._sliders["contrast"].state, "disabled")

    def test_digital_zoom_crops_center_region(self):
        rec = CameraRecorder()
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        frame[40:60, 40:60] = 255
        self.assertTrue(np.array_equal(rec._apply_digital_zoom(frame), frame))
        rec.zoom = 100
        out = rec._apply_digital_zoom(frame)
        self.assertEqual(out.shape, frame.shape)
        self.assertEqual(int(out[50, 50, 0]), 255)
        self.assertGreater(float(out.mean()), float(frame.mean()) + 50)
        rec.zoom = 50
        out2 = rec._apply_digital_zoom(frame)
        self.assertEqual(out2.shape, frame.shape)
        self.assertFalse(np.array_equal(out2, frame))

    def test_apply_live_only_sets_given_resolution(self):
        import cv2

        class LiveCap(_FakeCap):
            def __init__(self, *args):
                super().__init__(*args)
                self.calls = {}

            def set(self, prop, value):
                self.calls[prop] = value
                return True

        cap = LiveCap()
        with mock.patch("cv2.VideoCapture", side_effect=lambda *a, **k: cap), \
                mock.patch("cv2.VideoWriter", _FakeWriter):
            rec = CameraRecorder()
            rec.open(0)
            cap.calls.clear()
            rec.apply_live(width=1280, height=720)
            self.assertEqual(cap.calls, {cv2.CAP_PROP_FRAME_WIDTH: 1280,
                                         cv2.CAP_PROP_FRAME_HEIGHT: 720,
                                         cv2.CAP_PROP_FOURCC:
                                             cv2.VideoWriter_fourcc(*"MJPG")})
            rec.close()

    def test_dialog_slider_live_only_sends_changed_keys(self):
        import queue

        from trainer_ui.camera_record_dialog import CameraRecordDialog

        dlg = object.__new__(CameraRecordDialog)
        dlg._suppress_live = False
        dlg._pending_live = {}
        dlg._live_after = None
        dlg._cmd_q = queue.Queue()
        dlg._snap = lambda: {"phase": "preview"}
        scheduled = []
        dlg.after = lambda _ms, fn: scheduled.append(fn) or "after1"
        dlg._on_slider_change("brightness", 12)
        dlg._on_slider_change("fps", 30)
        dlg._on_slider_change("focus", 500)
        dlg._on_slider_change("zoom", 40)
        expected = {"offsets": {"brightness": 12}, "fps": 30, "focus": 500, "zoom": 40}
        self.assertEqual(dlg._pending_live, expected)
        self.assertEqual(len(scheduled), 1)
        dlg._suppress_live = True
        dlg._on_slider_change("contrast", 8)
        self.assertEqual(dlg._pending_live, expected)
        self.assertEqual(len(scheduled), 1)
        dlg._suppress_live = False
        dlg._flush_live()
        self.assertEqual(dlg._cmd_q.get_nowait(), ("live", expected))
        self.assertTrue(dlg._cmd_q.empty())
        self.assertEqual(dlg._pending_live, {})

    def test_merge_live_payload_coalesces_nested_offsets(self):
        from trainer_ui.camera_dialog_utils import merge_live_payload
        merged = merge_live_payload({}, {"offsets": {"brightness": 5}, "fps": 30})
        merged = merge_live_payload(merged, {"offsets": {"contrast": 8},
                                              "focus": 500, "fps": 25})
        self.assertEqual(merged, {"offsets": {"brightness": 5, "contrast": 8},
                                  "fps": 25, "focus": 500})

    def test_make_preview_scales_and_converts_bgr_to_rgb(self):
        from trainer_ui.camera_worker import _make_preview

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        frame[:, :, 0] = 10   # B
        frame[:, :, 2] = 200  # R
        small = _make_preview(frame, (560, 315))
        self.assertIsNotNone(small)
        self.assertEqual(small.shape, (315, 420, 3))  # 4:3 等比缩放适配 560×315
        self.assertEqual(int(small[0, 0, 0]), 200)  # RGB 首个通道来自原 R
        self.assertEqual(int(small[0, 0, 2]), 10)
        wide = _make_preview(np.zeros((1080, 1920, 3), dtype=np.uint8), (560, 315))
        self.assertEqual(wide.shape, (315, 560, 3))
        self.assertIsNone(_make_preview(None, (560, 315)))
        self.assertIsNone(_make_preview(frame, (0, 0)))

    def test_frame_is_blank_detects_black_frames(self):
        from ltcore.media import frame_is_blank
        self.assertTrue(frame_is_blank(None))
        self.assertTrue(frame_is_blank(np.zeros((4, 4, 3), dtype=np.uint8)))
        self.assertFalse(frame_is_blank(np.full((4, 4, 3), 128, dtype=np.uint8)))

    def test_dialog_device_pick_uses_fast_bare_config(self):
        import queue

        from trainer_ui.camera_record_dialog import CameraRecordDialog

        class _Var:
            def __init__(self, value):
                self.value = value

            def get(self):
                return self.value

        dlg = object.__new__(CameraRecordDialog)
        dlg._devices = [{"index": 0, "name": "USB Live camera", "kind": "外接 USB",
                         "label": "USB Live camera（外接 USB）"},
                        {"index": 2, "name": "GESOBYTE C950", "kind": "外接 USB",
                         "label": "GESOBYTE C950（外接 USB）"}]
        dlg._idx_var = _Var("GESOBYTE C950（外接 USB）")
        dlg._backend_var = _Var("自动（DirectShow → Media Foundation）")
        dlg._backend_map = {"自动（DirectShow → Media Foundation）": "auto"}
        dlg._fmt_var = _Var("MJPG")
        dlg._cmd_q = queue.Queue()
        dlg._error_shown = True
        dlg._opening_msg = ""
        dlg._set_state = lambda **kw: None
        dlg._snap = lambda: {"phase": "preview"}
        dlg._on_device_pick()
        kind, cfg, strict = dlg._cmd_q.get_nowait()
        self.assertEqual(kind, "reopen")
        self.assertFalse(strict)
        self.assertEqual(cfg["camera_index"], 2)
        self.assertEqual((cfg["width"], cfg["height"], cfg["fps"], cfg["fourcc"]),
                         (0, 0, 0, "MJPG"))
        self.assertEqual(cfg["props"], {})
        self.assertEqual(dlg._opening_msg, "正在切换摄像头…")
        dlg._fmt_var = _Var("YUY2")
        self.assertEqual(dlg._fast_cfg(1)["fourcc"], "YUY2")

    def test_dialog_resolution_pick_sends_live_resize(self):
        import queue

        from trainer_ui.camera_record_dialog import CameraRecordDialog

        class _Var:
            def __init__(self, value):
                self.value = value

            def get(self):
                return self.value

        dlg = object.__new__(CameraRecordDialog)
        dlg._res_var = _Var("1280×720")
        dlg._fmt_var = _Var("MJPG")
        dlg._cmd_q = queue.Queue()
        dlg._resize_until = 0.0
        dlg._snap = lambda: {"phase": "preview"}
        dlg._on_resolution_pick()
        self.assertEqual(dlg._cmd_q.get_nowait(),
                         ("live", {"width": 1280, "height": 720, "fourcc": "MJPG"}))
        self.assertGreater(dlg._resize_until, 0.0)
        dlg._fmt_var = _Var("YUY2")
        dlg._on_resolution_pick()
        self.assertEqual(dlg._cmd_q.get_nowait(),
                         ("live", {"width": 1280, "height": 720, "fourcc": "YUY2"}))
        dlg._fmt_var = _Var("")
        dlg._on_resolution_pick()
        self.assertEqual(dlg._cmd_q.get_nowait(),
                         ("live", {"width": 1280, "height": 720}))

    def test_dialog_overlay_text_by_phase(self):
        from trainer_ui.camera_record_dialog import CameraRecordDialog

        dlg = object.__new__(CameraRecordDialog)
        dlg._opening_msg = ""
        dlg._busy_msg = ""
        self.assertEqual(dlg._overlay_text({"phase": "opening"}),
                         "正在自动查找并打开 USB 摄像头…")
        dlg._opening_msg = "正在切换摄像头…"
        self.assertEqual(dlg._overlay_text({"phase": "opening"}), "正在切换摄像头…")
        self.assertEqual(dlg._overlay_text({"phase": "scanning"}), "正在扫描摄像头设备…")
        self.assertIsNone(dlg._overlay_text({"phase": "preview"}))
        dlg._busy_msg = "正在调整帧率…"
        self.assertEqual(dlg._overlay_text({"phase": "preview"}), "正在调整帧率…")
        self.assertIsNone(dlg._overlay_text({"phase": "recording"}))
        self.assertIsNone(dlg._overlay_text({"phase": "error"}))

    def test_dialog_live_done_updates_focus_and_autofocus_ui(self):
        import queue

        from trainer_ui.camera_record_dialog import CameraRecordDialog

        class _Var:
            def __init__(self, value=False):
                self.value = value

            def get(self):
                return self.value

            def set(self, value):
                self.value = value

        class _Slider:
            def __init__(self):
                self.state = "normal"

            def configure(self, **kw):
                self.state = kw.get("state", self.state)

        dlg = object.__new__(CameraRecordDialog)
        dlg._events = queue.Queue()
        dlg._suppress_live = False
        dlg._focus_var = _Var(100)
        dlg._autofocus_var = _Var(True)
        dlg._sliders = {"focus": _Slider()}
        dlg._autofocus_check = _Slider()
        dlg._supported = {"focus": True, "autofocus": True}
        dlg._snap = lambda: {"phase": "preview"}
        dlg._events.put(("live_done", {"focus": 500, "autofocus": True}))
        dlg._drain_events()
        self.assertEqual(dlg._focus_var.get(), 500)
        self.assertTrue(dlg._autofocus_var.get())
        self.assertEqual(dlg._sliders["focus"].state, "disabled")
        self.assertFalse(dlg._suppress_live)

    def test_resolution_parse_and_label(self):
        from trainer_ui.camera_dialog_utils import parse_resolution, resolution_label
        self.assertEqual(parse_resolution("1280×720"), (1280, 720))
        self.assertEqual(parse_resolution("摄像头默认"), (0, 0))
        self.assertEqual(resolution_label(0, 0), "摄像头默认")
        self.assertEqual(resolution_label(1920, 1080), "1920×1080")

    def test_list_camera_devices_names_and_prefers_usb(self):
        names = ["HD Webcam", "GESOBYTE C950Ultra", "IR Camera"]
        with mock.patch.object(cam, "_dshow_camera_names", return_value=names):
            devices = cam.list_camera_devices()
        self.assertEqual([(d["index"], d["name"], d["kind"]) for d in devices], [
            (0, "HD Webcam", "内置"),
            (1, "GESOBYTE C950Ultra", "外接 USB"),
            (2, "IR Camera", "红外"),
        ])
        self.assertEqual(devices[1]["label"], "GESOBYTE C950Ultra（外接 USB）")
        self.assertEqual(cam.preferred_camera_order(devices), [1, 0, 2])

    def test_list_camera_devices_fallback_probe_indices(self):
        with mock.patch.object(cam, "_dshow_camera_names", return_value=[]), \
                mock.patch.object(cam, "_probe_camera_indices", return_value=[0, 2]):
            devices = cam.list_camera_devices()
        self.assertEqual([(d["index"], d["name"]) for d in devices],
                         [(0, "摄像头 1"), (2, "摄像头 3")])

    def test_scan_cameras_lists_available_indices(self):
        def fake_open(self, camera_index=0, **_kw):
            if camera_index != 1:
                raise RuntimeError("no camera")
            self.width, self.height, self.fps = 1280, 720, 30.0

        with mock.patch.object(cam.CameraRecorder, "open", fake_open), \
                mock.patch.object(cam.CameraRecorder, "close", lambda self: None):
            found = cam.scan_cameras(max_index=4)
        self.assertEqual(found, [{"index": 1, "width": 1280, "height": 720, "fps": 30.0}])


if __name__ == "__main__":
    unittest.main(verbosity=2)
