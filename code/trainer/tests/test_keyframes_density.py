"""视频导入、选帧密度和已有项目切档回归。"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ltcore import keyframes, media
from ltcore.db import Database, ProjectStore
from ltcore.projects import ProjectService


class TestDensity(unittest.TestCase):
    def test_each_density_aims_for_training_volume_before_annotation(self):
        frac = [0.0] + [0.001] * 201
        sharp = [150 + i % 3 for i in range(202)]
        prev = set()
        for mode, goal in (("sparse", 100), ("standard", 150), ("dense", 200)):
            keys = keyframes.select_indices_from_metrics(frac, sharp, density=mode)
            self.assertTrue(prev < set(keys))
            self.assertGreaterEqual(len(keys), goal)
            self.assertEqual(len(keys), len(set(keys)))
            prev = set(keys)
        self.assertEqual(keyframes.select_indices_from_metrics(frac[:40], sharp[:40]), list(range(40)))

    def test_each_density_prioritizes_rare_classes_and_valid_images(self):
        labs = {i: (0,) for i in range(210, 330)}
        labs.update({i: (1,) for i in range(11, 36)})
        labs.update({i: (2,) for i in range(171, 176)})
        for mode in ("sparse", "standard", "dense"):
            keys = keyframes.select_indices_from_metrics(
                [0.0] * 401, [40] * 401, density=mode, labels=labs)
            self.assertGreaterEqual(len(set(keys) & set(labs)), 100)
            self.assertGreaterEqual(len(set(keys) & set(range(11, 36))), 20)
            self.assertTrue(set(range(171, 176)).issubset(keys))

    def test_short_video_raises_import_rate_for_training_pool(self):
        for mode, expected in (("sparse", 100), ("standard", 150), ("dense", 240)):
            selected = list(media.sample_video_frames(range(240), 24, mode, total=240))
            self.assertEqual(len(selected), expected)
            self.assertEqual(media.sample_count(240, 24, mode), expected)
            self.assertEqual((selected[0], selected[-1]), (0, 239))
            self.assertEqual(media.sample_count(37, 30, mode), 37)

    def test_per_class_coverage_counts_images_only_and_excludes_invalid_boxes(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            images = [root / "images" / "video" / "v" / f"{i}.jpg" for i in range(3)]
            media.write_classes(root, ["甲", "乙", "丙"])
            path = media.label_path(images[0])
            path.parent.mkdir(parents=True)
            path.write_text("0 .5 .5 .2 .2\n0 .3 .3 .2 .2\n1 .9 .9 .6 .5\n2 .4 .4 0 .5\n"
                            "3 .4 .4 .1 .1\n", encoding="utf8")
            self.assertEqual(media.frame_labels(root, images), {images[0]: (0,)})
            path.write_text("1 .6 .6 .2 .2\n", encoding="utf8")
            self.assertEqual(media.frame_labels(root, images), {images[0]: (1,)})

    def test_static_sequence_default_limits_long_gaps(self):
        keys = keyframes.select_indices_from_metrics([0.0] * 201, [10] * 201, fingerprints=[1] * 201)
        self.assertEqual(keys, list(range(0, 201, 4)))

    def test_three_levels_keep_transitions_and_bound_gaps(self):
        for frac in ([0.0] * 81 + [.4] + [0.0] * 63, [0.0] + [.25] * 144):
            prev = set()
            for mode, limit in (("sparse", 8), ("standard", 4), ("dense", 2)):
                picked = keyframes.select_indices_from_metrics(
                    frac, [30] * len(frac), density=mode, fingerprints=[1] * len(frac))
                self.assertEqual((picked[0], picked[-1]), (0, 144))
                self.assertLessEqual(max(b - a for a, b in zip(picked, picked[1:])), limit)
                self.assertTrue(prev < set(picked))
                if frac[1] == 0:
                    self.assertIn(81, picked)
                prev = set(picked)

    def test_gap_fill_prefers_sharp_frame_and_respects_explicit_cap(self):
        frac = [0.0] * 8
        sharp = [100, 20, 10, 5, 95, 10, 20, 90]
        self.assertEqual(keyframes.select_indices_from_metrics(frac, sharp, fingerprints=[1] * 8),
                         [0, 4, 7])
        self.assertEqual(keyframes.select_indices_from_metrics(frac, sharp, max_keys=2), [0, 7])
        self.assertEqual(keyframes.select_indices_from_metrics(frac, sharp, prevalidated=True),
                         list(range(8)))

    def test_existing_project_preview_then_apply_and_reopen(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "project"
            db = Database(Path(td) / "tmp.db")
            try:
                store = ProjectStore(db)
                store.register(root.name)
                svc = ProjectService(None, store)
                imgs = []
                for name, mode in (("a", "uniform"), ("b", "dense")):
                    folder = root / "images" / "video" / name
                    folder.mkdir(parents=True)
                    for i in range(17):
                        p = folder / f"{i:03d}.jpg"
                        Image.new("RGB", (48, 48)).save(p)
                        imgs.append(p)
                    store.video_meta_set(root.name, name, mode, 17)
                photo = root / "images" / "photo" / "a.jpg"
                imgs.append(photo)
                self.assertEqual(svc.keyframes_for_project(root, imgs),
                                 imgs[:17:4] + imgs[17:34:2] + [photo])
                for i, p in enumerate(imgs[:17]):
                    svc.set_keyframe_override(root, str(p.relative_to(root / "images")), i == 0)
                self.assertEqual(len(svc.keyframes_for_project(root, imgs)), 11)
                preview = svc.preview_keyframes(root, imgs, density="sparse")
                self.assertEqual(preview, imgs[:17:8] + imgs[17:34:8] + [photo])
                self.assertEqual(len(store.keyframe_overrides(root.name)), 17)
                self.assertEqual(svc.smart_keyframes_for_project(root, imgs, density="sparse"), preview)
                self.assertEqual(store.keyframe_overrides(root.name), {})
                self.assertEqual(ProjectService(None, store).keyframes_for_project(root, imgs), preview)
                self.assertEqual(store.video_meta_get(root.name, "b")["mode"], "sparse")
            finally:
                db.close()

    def test_import_estimate_and_actual_sampling_include_last_frame(self):
        self.assertEqual(tuple(media.FRAME_PRESETS), ("standard", "dense", "sparse"))
        for mode, size in (("standard", 1609), ("dense", 3217), ("sparse", 403)):
            self.assertEqual(media.sample_count(3217, 16, mode), size)
        for fps in (0, 1, 16, 29.97):
            for mode in media.FRAME_PRESETS:
                for n in (0, 1, 2, 37, 302):
                    selected = list(media.sample_video_frames(range(n), fps, mode, total=n))
                    self.assertEqual(len(selected), media.sample_count(n, fps, mode))
                    self.assertEqual(selected, sorted(set(selected)))
                    if n:
                        self.assertEqual((selected[0], selected[-1]), (0, n - 1))

    def test_cancel_auto_does_not_replace_existing_stars(self):
        from trainer_ui.mixins.library_keyframe_mixin import LibraryKeyframeMixin
        app = mock.Mock(project_root=Path("p"), images=[Path("a.jpg")], llm_cfg={})
        with mock.patch("trainer_ui.video_frame_dialog.VideoFrameDialog.pick_density",
                        return_value=None):
            LibraryKeyframeMixin.auto_keyframes(app)
        app.projects.smart_keyframes_for_project.assert_not_called()
        app._refresh_list.assert_not_called()
