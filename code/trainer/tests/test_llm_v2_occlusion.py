"""批量遮挡过滤的端到端回归，使用固定机位、变化的前景和相邻清晰物体。"""
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

from v2_fixtures import _kind, _patch_llm, llm_v2


class TestOcclusion(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def _batch(self, mode, change="遮挡", count=12, split=False, only_one=False, miss=False):
        frames = []
        for i in range(count):
            folder = self.root / ("乙" if split and i >= count // 2 else "甲")
            folder.mkdir(exist_ok=True)
            path = folder / ("%05d.png" % i)
            im = Image.new("RGB", (400, 400), "#787878")
            d = ImageDraw.Draw(im)
            d.rectangle((60, 120, 180, 240), fill="#eeeeee")
            d.ellipse((90, 150, 150, 210), fill="#666666")
            d.rectangle((240, 120, 360, 240), fill="#eeeeee")
            if i == 2:
                if change == "遮挡":
                    d.rectangle((83, 50, 158, 191), fill="#111111")
                elif change == "软管":
                    d.rectangle((76, 60, 100, 300), fill="#ef1222")
                elif change == "大面积遮挡":
                    d.rectangle((28, 47, 150, 238), fill="#111111")
                elif change == "几乎盖满":
                    d.rectangle((45, 50, 169, 238), fill="#111111")
                elif change == "切换场景":
                    d.rectangle((0, 0, 399, 399), fill="#111111")
                elif change == "光照":
                    im = im.point(lambda v: v * 0.6)
                elif change == "内部":
                    d.rectangle((75, 135, 165, 215), fill="#111111")
                elif change == "擦边":
                    d.rectangle((83, 50, 158, 125), fill="#111111")
                elif change == "反光":
                    region = im.crop((83, 50, 158, 191))
                    im.paste(region.point(lambda v: v - 65), (83, 50))
            if i == 2 and miss:
                im.putpixel((0, 0), (1, 2, 3))
            im.save(path)
            frames.append(path)

        def fake(cfg, prompt, images, **kwargs):
            action = _kind(prompt)
            if action == "detect":
                positions = [150] if only_one else [150, 600]
                if images[0].getpixel((0, 0)) == (1, 2, 3):
                    positions.remove(150)
                return {"objects": [
                    {"box": [x, 300, x + 300, 600], "meta": {"kind": "盒", "form": "方形"}}
                    for x in positions]}
            if action == "miss":
                return {"objects": []}
            if action == "trackname":
                return {"name": "方形盒", "usable": True, "meta": {"kind": "盒"}}
            raise AssertionError(action)

        with _patch_llm(fake):
            return llm_v2.annotate_v2(
                {"model": "fake", "occlusion_mode": mode}, frames, self.root,
                display_name=lambda p: p.relative_to(self.root).as_posix(), workers=2)

    def test_object_mode_preserves_clear_neighbor_and_omits_occluded_track_member(self):
        res = self._batch("object")
        self.assertEqual([b[1] for b in res["frames"]["甲/00002.png"]], [0.6])
        self.assertEqual(res["stats"]["assigned_boxes"], 23)
        self.assertEqual(res["stats"]["occluded_boxes"], 1)
        self.assertEqual(res["stats"]["unresolved"], 0)
        self.assertEqual(res["skipped_frames"], [])
        self.assertEqual(sum(len(t["members"]) for t in res["tracks"]), 23)

    def test_frame_mode_skips_entire_frame_but_preserves_others(self):
        res = self._batch("frame")
        self.assertEqual(res["frames"]["甲/00002.png"], [])
        self.assertEqual(res["skipped_frames"], ["甲/00002.png"])
        self.assertEqual(res["stats"]["assigned_boxes"], 22)
        self.assertEqual(res["stats"]["skipped_boxes"], 2)

    def test_intruding_hose_and_large_foreground_skip_only_affected_box(self):
        for change in ("软管", "大面积遮挡", "几乎盖满"):
            with self.subTest(change=change):
                res = self._batch("object", change=change)
                self.assertEqual([b[1] for b in res["frames"]["甲/00002.png"]], [0.6])

    def test_missing_detection_requires_image_evidence_to_skip_frame(self):
        for only_one in (False, True):
            with self.subTest(only_one=only_one):
                res = self._batch("frame", miss=True, only_one=only_one)
                self.assertEqual(res["skipped_frames"], ["甲/00002.png"])
                self.assertEqual(res["stats"]["skipped_boxes"], 0 if only_one else 1)
        clear = self._batch("frame", change="擦边", miss=True)
        self.assertEqual(clear["skipped_frames"], [])
        self.assertEqual(clear["stats"]["assigned_boxes"], 23)
        partial = self._batch("object", miss=True)
        self.assertEqual([b[1] for b in partial["frames"]["甲/00002.png"]], [0.6])

    def test_last_object_skipped_leaves_frame_unlabeled(self):
        res = self._batch("object", only_one=True)
        self.assertEqual(res["skipped_frames"], ["甲/00002.png"])
        self.assertEqual(res["stats"]["assigned_boxes"], 11)

    def test_keep_mode_returns_every_detection(self):
        res = self._batch("keep")
        self.assertEqual(res["stats"]["assigned_boxes"], 24)

    def test_lighting_internal_change_and_small_overlap_keep_both_objects(self):
        for change in ("光照", "内部", "擦边", "反光", "切换场景"):
            with self.subTest(change=change):
                res = self._batch("frame", change=change)
                self.assertEqual(res["stats"]["assigned_boxes"], 24)

    def test_short_or_distinct_videos_do_not_supply_each_other_reference_frames(self):
        for split in (False, True):
            with self.subTest(split=split):
                res = self._batch("frame", count=6 if split else 3, split=split)
                self.assertEqual(res["stats"]["assigned_boxes"], 12 if split else 6)
