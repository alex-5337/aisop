"""验证模式画布配色：标注框（大模型/人工）与 YOLO11 识别框颜色/线型区分。"""
import sys
import unittest
from pathlib import Path

_TRAINER = Path(__file__).resolve().parent.parent  # code/trainer
if str(_TRAINER) not in sys.path:
    sys.path.insert(0, str(_TRAINER))

from trainer_ui import theme  # noqa: E402
from trainer_ui.mixins.canvas_mixin import CanvasMixin  # noqa: E402
from trainer_ui.theme import class_color  # noqa: E402


class _FakeCanvas:
    def __init__(self):
        self.rects, self.texts = [], []

    def delete(self, *_a):
        pass

    def create_image(self, *_a, **_k):
        pass

    def create_rectangle(self, *coords, **kw):
        self.rects.append((coords, kw))

    def create_text(self, *coords, **kw):
        self.texts.append((coords, kw))

    def create_oval(self, *_a, **_k):
        pass

    def create_line(self, *_a, **_k):
        pass


class TestVerifyColors(unittest.TestCase):
    def _render(self, verify=True):
        class Fake:
            canvas = _FakeCanvas()
            photo = None
            disp = (0, 0, 200, 100)
            verify = True
            boxes = [[0, 0.5, 0.5, 0.2, 0.2]]  # 标注框（大模型/人工）
            verify_boxes = [("甲", 0.93, (0.3, 0.3, 0.2, 0.2))] if verify else []
            classes = ["甲"]
            sel_box = -1
            mode = "select"
            drag = None
            poly = []
            poly_hover = None
            track_hl = []
            _slide_reveal = None

            def _px(self, v):
                return int(v)

        f = Fake()
        f.verify = verify
        CanvasMixin._redraw(f)
        return f

    def test_verify_draws_annotation_and_yolo_with_distinct_colors(self):
        f = self._render(verify=True)
        self.assertEqual(len(f.canvas.rects), 2)
        ann_kw = f.canvas.rects[0][1]
        yolo_kw = f.canvas.rects[1][1]
        self.assertEqual(ann_kw["outline"], class_color(0))
        self.assertEqual(yolo_kw["outline"], theme.YOLO)
        self.assertNotEqual(ann_kw["outline"], yolo_kw["outline"])
        self.assertNotIn("dash", ann_kw)
        self.assertIn("dash", yolo_kw)
        texts = [t[1]["text"] for t in f.canvas.texts]
        self.assertTrue(any(t.startswith("标注 · ") for t in texts))
        self.assertTrue(any(t.startswith("YOLO11 · ") for t in texts))

    def test_light_theme_has_distinct_yolo_color(self):
        self.assertIn("YOLO", theme.THEME_DARK)
        self.assertIn("YOLO", theme.THEME_LIGHT)
        self.assertNotEqual(theme.THEME_DARK["YOLO"], theme.THEME_DARK["GREEN"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
