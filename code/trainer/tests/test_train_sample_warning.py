"""训练前有效样本与按类图片数提醒。"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from trainer_ui.mixins import verify_train_mixin as training
from ltcore.media import label_path, write_classes


class TestTrainSampleWarning(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        imgs = [root / "images" / "video" / "test" / f"{i}.jpg" for i in range(100)]
        imgs[0].parent.mkdir(parents=True)
        label_path(imgs[0]).parent.mkdir(parents=True)
        for i, p in enumerate(imgs):
            p.write_bytes(b"1")
            txt = "0 .3 .3 .2 .2\n"
            if i < 20:
                txt += "1 .7 .5 .2 .2\n1 .6 .3 .1 .1\n"
            label_path(p).write_text(txt, encoding="utf8")
        write_classes(root, ["甲", "乙"])
        cfg = dict(keyframes_only=False, model="yolo11m.pt", imgsz=64, device="cpu", batch=2, epochs=1)
        self.app = mock.Mock(train_proc=None, dirty=False, classes=["甲", "乙"], counts=[100, 40],
                             images=imgs, project_root=root, dataset_root=root, root=None,
                             cfg=cfg, llm_cfg={})
        self.app.projects.keyframes_for_project.return_value = imgs[10:]
        self.app._label_boxes.return_value = [[0, .1, .2, .2, .2]]

    def _run(self, proceed=False):
        with mock.patch.object(training.messagebox, "askokcancel", return_value=proceed) as ask, \
             mock.patch.object(training.subprocess, "Popen") as popen, \
             mock.patch.object(training.threading, "Thread"):
            training.VerifyTrainMixin.start_train(self.app)
        return ask, popen

    def test_cancel_keyframes_reports_unique_images_without_launch(self):
        self.app.cfg["keyframes_only"] = True
        ask, proc = self._run()
        ask.assert_called_once()
        self.assertEqual(ask.call_args.kwargs["default"], "cancel")
        self.assertIn("90/100", ask.call_args.args[1])
        self.assertIn("乙 10/20", ask.call_args.args[1])
        proc.assert_not_called()
        self.assertFalse((self.app.dataset_root / "keyframes_train.txt").exists())

    def test_full_dataset_at_both_thresholds_starts_without_prompt(self):
        ask, proc = self._run()
        ask.assert_not_called()
        proc.assert_called_once()

    def test_full_training_missing_class_can_continue(self):
        self.app.classes.append("丙")
        write_classes(self.app.dataset_root, self.app.classes)
        ask, proc = self._run(proceed=True)
        self.assertIn("丙 0/20", ask.call_args.args[1])
        proc.assert_called_once()

    def test_invalid_box_does_not_make_rare_class_pass(self):
        label_path(self.app.images[0]).write_text("0 .5 .5 .2 .2\n1 .5 .5 0 .1\n", "utf8")
        ask, proc = self._run()
        self.assertIn("乙 19/20", ask.call_args.args[1])
        proc.assert_not_called()
