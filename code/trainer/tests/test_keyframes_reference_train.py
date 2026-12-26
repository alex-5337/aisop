"""关键帧恢复、示意图6张标准选样与只训练关键帧回归测试。"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_TRAINER = Path(__file__).resolve().parent.parent  # code/trainer
if str(_TRAINER) not in sys.path:
    sys.path.insert(0, str(_TRAINER))

from PIL import Image, ImageDraw  # noqa: E402


class _FakeStore:
    def __init__(self):
        self.ov = {}

    def keyframe_overrides(self, _pid):
        return dict(self.ov)

    def set_keyframe_override(self, _pid, rel, flag):
        self.ov[rel] = bool(flag)

    def clear_keyframe_override(self, _pid, rel):
        self.ov.pop(rel, None)


def _make_img(path, size=(240, 180), sharp=True):
    im = Image.new("RGB", size, (120, 120, 120))
    d = ImageDraw.Draw(im)
    if sharp:
        d.rectangle([20, 20, size[0] - 20, size[1] - 20], fill=(240, 240, 240))
        for k in range(20, size[0] - 20, 8):
            d.line([(k, 20), (k, size[1] - 20)], fill=(0, 0, 0), width=2)
            d.line([(20, k), (size[0] - 20, k)], fill=(0, 0, 0), width=2)
    else:
        d.rectangle([20, 20, size[0] - 20, size[1] - 20], fill=(130, 130, 130))
    im.save(path)


class TestStandardReferenceSamples(unittest.TestCase):
    def test_selects_only_six_standard_distinct_images(self):
        from trainer_ui.mixins.reference_mixin import ReferenceMixin
        with tempfile.TemporaryDirectory(prefix="refs_") as td:
            root = Path(td)
            images, labels = [], []
            for i in range(8):
                p = root / f"im{i}.jpg"
                _make_img(p, sharp=(i != 7))
                images.append(p)
                # 第 7 张框极小且贴边，不应进入最标准 6 张
                if i == 7:
                    labels.append([[0, 0.01, 0.01, 0.01, 0.01]])
                else:
                    labels.append([[0, 0.5, 0.5, 0.5 + i * 0.01, 0.5],
                                   [0, 0.5, 0.45, 0.3, 0.3]])

            class Fake:
                project_root = root
                classes = ["甲"]

                def _label_boxes(self, p):
                    return labels[images.index(p)]

                def _img_display_name(self, p):
                    return Path(p).name

                def _class_ref_path(self, _name):
                    return None

                def _sample_key(self, s):
                    return ReferenceMixin._sample_key(self, s)

                _collect_material_samples = ReferenceMixin._collect_material_samples

            f = Fake()
            f.images = images
            f.ai_manifest = {"track_group_v": 2, "tracks": []}
            got = f._collect_material_samples("甲")
            self.assertEqual(len(got), 6)
            self.assertEqual(len({s["img"] for s in got}), 6)
            self.assertNotIn(7, [s["img"] for s in got])
            self.assertTrue(all(s["crop"] is None for s in got))


class TestKeyframeService(unittest.TestCase):
    def test_auto_default_then_manual_override_then_reset(self):
        from ltcore.projects.keyframe_ops import ProjectKeyframeMixin
        with tempfile.TemporaryDirectory(prefix="kf_") as td:
            root = Path(td) / "proj1"
            img_dir = root / "images" / "video" / "v1"
            img_dir.mkdir(parents=True)
            imgs = []
            for i in range(4):
                p = img_dir / f"{i}.jpg"
                p.write_bytes(b"x")
                imgs.append(p)

            class Svc(ProjectKeyframeMixin):
                pass

            store = _FakeStore()
            svc = Svc()
            svc.store = store
            with mock.patch("ltcore.projects.keyframe_ops.select_keyframes_for_project",
                            return_value=[imgs[0], imgs[2]]):
                self.assertEqual(svc.keyframes_for_project(root, imgs), [imgs[0], imgs[2]])
                svc.set_keyframe_override(root, str(imgs[1].relative_to(root / "images")), True)
                self.assertEqual(svc.keyframes_for_project(root, imgs), [imgs[0], imgs[1], imgs[2]])
                svc.set_keyframe_override(root, str(imgs[0].relative_to(root / "images")), False)
                self.assertEqual(svc.keyframes_for_project(root, imgs), [imgs[1], imgs[2]])
                svc.smart_keyframes_for_project(root, imgs)
                self.assertEqual(svc.keyframes_for_project(root, imgs), [imgs[0], imgs[2]])
                svc.reset_keyframes_to_all(root, imgs)
                self.assertEqual(store.ov, {})
                self.assertEqual(svc.keyframes_for_project(root, imgs), [imgs[0], imgs[2]])


class TestPropagationAndPipeline(unittest.TestCase):
    def test_propagated_boxes_inherit_meta_kind(self):
        from ltcore.llm_v2 import anchors as A
        a, m = Path("a.jpg"), Path("m.jpg")
        dets = {a: [{"box": [0.5, 0.5, 0.2, 0.2],
                     "meta": {"kind": "金属件-紧固件-螺栓"}, "confidence": "high"}]}

        def fake_propagate(keys, frames, images, disp, on_log=None, score_thr=0.2):
            assert frames["a.jpg"][0][1:5] == [0.4, 0.4, 0.2, 0.2]  # 锚点转左上角给跟踪器
            return ({str(m): [["a0:0", 0.4, 0.42, 0.2, 0.2]]}, {}, {})

        with mock.patch.object(A, "propagate_local_boxes", side_effect=fake_propagate):
            out, info = A.propagate_anchor_dets([a], [a, m], dets, {a: "a.jpg", m: "m.jpg"}, {})
        self.assertEqual(info["propagated_frames"], 1)
        self.assertEqual(len(out[m]), 1)
        self.assertEqual(out[m][0]["meta"]["kind"], "金属件-紧固件-螺栓")
        self.assertTrue(out[m][0].get("propagated"))
        self.assertAlmostEqual(out[m][0]["box"][0], 0.5)
        self.assertAlmostEqual(out[m][0]["box"][1], 0.52)

    def test_pipeline_detects_only_keyframes(self):
        from ltcore.llm_v2 import pipeline as P
        with tempfile.TemporaryDirectory(prefix="pline_") as td:
            root = Path(td)
            imgs = []
            for i in range(3):
                p = root / f"{i}.jpg"
                _make_img(p, size=(64, 48))
                imgs.append(p)
            seen = {}

            def fake_detect(cfg, images, rel, *args, **kwargs):
                seen["images"] = list(images)
                return ({p: [] for p in images}, set(), {p: "" for p in images}, 0)

            with mock.patch.object(P, "detect_frames", side_effect=fake_detect), \
                 mock.patch.object(P, "propagate_anchor_dets",
                                   side_effect=lambda a, i, d, r, c, on_log=None: (d, {})):
                res = P.annotate_v2_pipeline(
                    {"annotate_mode": "track"}, imgs, lambda *a, **k: "", project_root=root,
                    display_name=lambda p: Path(p).name, keyframes=[imgs[0], imgs[2]],
                    on_log=lambda m: None)
            self.assertEqual(seen["images"], [imgs[0], imgs[2]])
            self.assertEqual(res["keyframes"], ["0.jpg", "2.jpg"])


class TestSubsetTrainYaml(unittest.TestCase):
    def test_write_subset_data_yaml_lists_only_keyframes(self):
        from ltcore.media import write_subset_data_yaml
        with tempfile.TemporaryDirectory(prefix="tr_") as td:
            root = Path(td)
            imgs = [root / "images" / "a.jpg", root / "images" / "b.jpg"]
            out = write_subset_data_yaml(root, [imgs[0]], ["甲-乙-丙"])
            txt = out.read_text("utf-8")
            self.assertIn("train: keyframes_train.txt", txt)
            self.assertIn("val: keyframes_train.txt", txt)
            self.assertIn("0: 甲-乙-丙", txt)
            listed = (root / "keyframes_train.txt").read_text("utf-8").splitlines()
            self.assertEqual(listed, ["./images/a.jpg"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
