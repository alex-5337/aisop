"""联合国标准品类入库、识别候选和最终写回。"""
import json
import tempfile
import unittest
from pathlib import Path

from v2_fixtures import _kind, _make_image, _patch_llm
from ltcore.db import Database, ProjectStore
from ltcore.llm_v2 import annotate_v2


class TestStandardKinds(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.db = Database(cls.root / "trainer.db")
        cls.store = ProjectStore(cls.db)

    @classmethod
    def tearDownClass(cls):
        cls.db.close()
        cls.temp.cleanup()

    def setUp(self):
        self.pid = self._testMethodName
        self.store.register(self.pid)
        self.calls = []

    def test_catalog_preloaded_only_goods_selectable(self):
        self.assertEqual(self.store.standard_counts(), (158520, 76947))
        self.assertEqual(self.store.standard_search("31171500")[0],
                         ("31171500", "Bearings", "轴承"))
        self.assertEqual(self.store.standard_search("螺丝")[0],
                         ("31161500", "Screws", "螺钉"))
        self.assertEqual(self.store.standard_search("螺栓")[0][0], "31161600")
        self.assertEqual(self.store.standard_search("81103408"), [])
        self.assertEqual(self.store.standard_search("31000000"), [])
        self.assertEqual(self.store.standard_search("99999999"), [])
        self.assertNotIn("轴承", self.store.kind_vocab(self.pid))

    def run_ai(self, kind, answer=None, name="十字螺钉"):
        frame = _make_image(self.root / self.pid / "a.png")
        def fake(cfg, prompt, images, **kwargs):
            self.calls.append(prompt)
            if _kind(prompt) == "detect":
                return {"objects": [{"box": [100, 100, 400, 400], "meta": {"kind": kind}}]}
            if _kind(prompt) == "trackname":
                return {"name": name, "usable": True, "meta": {"kind": "随意起名"}}
            if prompt.startswith("UNSPSC 检索"):
                return {"items": [{"id": 1, "query": "toothpaste"}]}
            if prompt.startswith("UNSPSC 选类"):
                return {"items": [{"id": 1, "code": answer, "zh": "牙膏"}]}
            return {}
        with _patch_llm(fake):
            return annotate_v2({"model": "fake", "annotate_mode": "track"}, [frame],
                               cache=self.store, pid=self.pid, display_name=lambda p: p.name)

    def test_standard_alias_beats_free_naming(self):
        result = self.run_ai("螺丝")
        self.assertEqual(result["kinds"], ["螺钉"])
        self.assertEqual(result["kind_codes"], {"螺钉": "31161500"})
        self.assertEqual(result["meta"]["十字螺钉"]["kind"], "螺钉")
        self.assertIn("UNSPSC", self.calls[0])
        self.assertFalse(any(p.startswith("UNSPSC 检索") for p in self.calls))
        self.assertEqual(self.store.kind_vocab(self.pid), ["螺钉"])

    def test_english_retrieval_validated_and_localized(self):
        result = self.run_ai("洁齿膏", "53131502", name="管装牙膏")
        self.assertEqual(result["kind_codes"], {"牙膏": "53131502"})
        self.assertIn("53131502", next(p for p in self.calls if p.startswith("UNSPSC 选类")))
        self.assertEqual(self.store.standard_terms(self.pid)["牙膏"], ("53131502", "牙膏"))
        self.assertNotIn("牙膏", self.store.standard_terms("新项目"))

    def test_outside_candidates_kept_for_review(self):
        result = self.run_ai("洁齿膏", "31161500")
        self.assertEqual(result["names"], [])
        self.assertEqual(result["frames"], {"a.png": []})
        self.assertEqual(result["review"][0]["kind"], "unspsc")
        self.assertEqual(result["review"][0]["frame"], "a.png")
        self.assertIn("洁齿膏", json.dumps(result["review"], ensure_ascii=False))
        self.assertEqual(result["stats"]["unresolved"], 1)
        self.assertNotIn("洁齿膏", self.store.kind_vocab(self.pid))

    def test_same_word_different_functions_choose_separate_codes(self):
        def fake(cfg, prompt, images, **kwargs):
            self.calls.append(prompt)
            if _kind(prompt) == "detect":
                return {"objects": [
                    {"box": [100, 100, 300, 300], "meta": {"kind": "套筒", "function": "拧螺栓"}},
                    {"box": [600, 600, 800, 800], "meta": {"kind": "套筒", "function": "轴向导向"}}]}
            if prompt.startswith("UNSPSC 检索"):
                return {"items": [{"id": 1, "query": "socket"}, {"id": 2, "query": "bushing"}]}
            if prompt.startswith("UNSPSC 选类"):
                return {"items": [{"id": 1, "code": "27111704"}, {"id": 2, "code": "31171600"}]}
            if _kind(prompt) == "trackname":
                return {"usable": True, "name": "六角套筒" if "拧螺栓" in prompt else "导向衬套"}
            return {}
        with _patch_llm(fake):
            result = annotate_v2({"annotate_mode": "track"}, [_make_image(self.root / "b.png")],
                                 cache=self.store, pid=self.pid)
        self.assertEqual(result["kind_codes"], {"套筒头": "27111704", "衬套": "31171600"})
        choice = next(p for p in self.calls if p.startswith("UNSPSC 选类"))
        self.assertIn("轴向导向", choice)
        self.assertIn("拧螺栓", choice)

    def test_product_hit_also_offers_verified_parent(self):
        candidates = self.store.standard_candidates(["bushing sleeve"])
        family = "Bearings and bushings and wheels and gears"
        self.assertIn(("31171609", family + " / Bushings / Bushing sleeve", ""), candidates)
        self.assertIn(("31171600", family + " / Bushings", "衬套"), candidates)
        self.assertNotIn("31170000", {r[0] for r in candidates})

    def test_other_flange_not_selectable(self):
        self.assertEqual(self.store.standard_search("40142709"), [])
        candidates = self.store.standard_candidates(["flange"])
        self.assertIn(("31163020", "Hardware / Couplings / Flange coupling", "法兰联轴器"),
                      candidates)
