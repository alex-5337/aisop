"""联合国标准品类入库、识别候选和最终写回。"""
import json
import tempfile
import threading
import unittest
from pathlib import Path

from v2_fixtures import _kind, _make_image, _patch_llm
from ltcore.db import Database, ProjectStore
from ltcore.llm_v2 import annotate_v2
from ltcore.llm_v2.standard import StandardSelection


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

    def test_catalog_has_full_chinese_names(self):
        row = self.store.db.query_one(
            "SELECT count(*), sum(zh IS NOT NULL AND zh!=''), "
            "sum(zh_title IS NOT NULL AND zh_title!='') FROM unspsc WHERE selectable=1")
        self.assertEqual(tuple(row), (76947, 76947, 76947))
        self.assertEqual(self.store.standard_search("端盖")[0],
                         ("31171524", "Bearing caps", "轴承端盖"))
        self.assertEqual(self.store.standard_kind_names(
            ["31171609", "53131502", "10101501"]),
            {"31171609": "衬套套筒", "53131502": "牙膏", "10101501": "猫类"})

    def test_single_local_candidate_skips_selection_llm(self):
        sel = StandardSelection(self.store, self.pid)
        calls = []

        def ask(*args, **kwargs):
            calls.append(args)
            raise AssertionError("单候选不应调用选类模型")

        key = ("31163000", "", "")
        found = sel._lookup([key], {}, ask, threading.Event(), lambda _m: None)
        self.assertEqual(calls, [])
        self.assertEqual(found[key],
                         ("31163000", self.store.standard_kind_names(["31163000"])["31163000"]))

    def test_local_chinese_candidates_skip_retrieval_call(self):
        sel = StandardSelection(self.store, self.pid)
        prompts = []

        def ask(cfg, prompt, images, **kwargs):
            prompts.append(prompt)
            assert prompt.startswith("UNSPSC 选类")
            rows = json.loads(prompt.split("\n")[-1])
            item = rows[0]
            return {"items": [{"id": item["id"], "code": item["choices"][0][0]}]}

        found = sel._lookup([("端盖", "", "")], {}, ask, threading.Event(),
                            lambda _m: None)
        self.assertEqual(len(prompts), 1)
        self.assertEqual(found[("端盖", "", "")], ("31171524", "轴承端盖"))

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

    def test_many_variants_same_kind_use_representatives_and_propagate(self):
        obs = [{"meta": {"kind": "神秘部件", "structure": f"结构{i}", "function": f"用途{i}"},
                "kind": "", "review": []} for i in range(30)]
        calls = []

        def ask(cfg, prompt, images, **kwargs):
            calls.append(prompt)
            rows = json.loads(prompt.split("\n")[-1])
            if prompt.startswith("UNSPSC 检索"):
                return {"items": [{"id": r["id"], "query": "flange"} for r in rows]}
            if prompt.startswith("UNSPSC 选类"):
                return {"items": [{"id": r["id"], "code": "31163020", "zh": "法兰联轴器"}
                                  for r in rows]}
            return {}

        sel = StandardSelection(self.store, self.pid)
        kinds, new, logs = [], [], []
        ok, failed = sel.classify(obs, {}, ask, kinds, new, threading.Event(),
                                  logs.append, None)
        self.assertEqual((ok, failed), (30, 0))
        self.assertEqual({o["unspsc"] for o in obs}, {"31163020"})
        self.assertEqual({o["kind"] for o in obs}, {"法兰联轴器"})
        search_prompt = next(p for p in calls if p.startswith("UNSPSC 检索"))
        self.assertEqual(len(json.loads(search_prompt.split("\n")[-1])), 4)
        self.assertEqual(sum(p.startswith("UNSPSC 检索") for p in calls), 1)
        self.assertTrue(any("查 4 项" in m for m in logs))

    def test_product_hit_also_offers_verified_parent(self):
        candidates = self.store.standard_candidates(["bushing sleeve"])
        family = "Bearings and bushings and wheels and gears"
        self.assertIn(("31171609", family + " / Bushings / Bushing sleeve", "衬套套筒"),
                      candidates)
        self.assertIn(("31171600", family + " / Bushings", "衬套"), candidates)
        self.assertNotIn("31170000", {r[0] for r in candidates})

    def test_other_flange_not_selectable(self):
        self.assertEqual(self.store.standard_search("40142709"), [])
        candidates = self.store.standard_candidates(["flange"])
        self.assertIn(("31163020", "Hardware / Couplings / Flange coupling", "法兰联轴器"),
                      candidates)

    def _verify_mixed(self, name, members, old_kind=None, baseline=()):
        sel = StandardSelection(self.store, self.pid)
        sel.labels.update({"31171609": "衬套套筒", "31163020": "法兰联轴器"})
        if old_kind:
            sel.terms[old_kind] = ("31163020", old_kind)
        by_id = {i: {"id": i, "meta": {"kind": kind}, "unspsc": code, "review": []}
                 for i, (code, kind) in enumerate(members)}
        e = {"name": name, "meta": {"kind": "套筒"}, "bucket_kind": "套筒",
             "members": list(by_id), "cand_members": [list(by_id)]}
        old = {name: {"kind": old_kind}} if old_kind else {}
        return sel.verify([e], by_id, list(baseline), old), by_id

    def test_verify_mixed_codes_keeps_majority_and_reviews_outlier(self):
        out, by_id = self._verify_mixed(
            "厚壁金属套筒",
            [("31171609", "衬套套筒")] * 3 + [("31163020", "法兰联轴器")])
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["unspsc"], "31171609")
        self.assertEqual(out[0]["meta"]["kind"], "衬套套筒")
        self.assertEqual(out[0]["members"], [0, 1, 2])
        self.assertEqual(out[0]["cand_members"], [[0, 1, 2]])
        self.assertNotIn("standard_issue", by_id[0])
        self.assertEqual(by_id[3]["standard_issue"], "标准品类冲突")
        self.assertIn("法兰联轴器", by_id[3]["review"][-1])

    def test_verify_existing_material_code_beats_member_majority(self):
        out, by_id = self._verify_mixed(
            "旧法兰",
            [("31171609", "衬套套筒")] * 3 + [("31163020", "法兰联轴器")],
            old_kind="法兰联轴器")
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["unspsc"], "31163020")
        self.assertEqual(out[0]["meta"]["kind"], "法兰联轴器")
        self.assertEqual(out[0]["members"], [3])
        self.assertEqual(out[0]["cand_members"], [[3]])
        for i in (0, 1, 2):
            self.assertEqual(by_id[i]["standard_issue"], "标准品类冲突")

    def test_verify_code_tie_reviews_all_and_keeps_baseline_entry(self):
        out, by_id = self._verify_mixed(
            "旧物料",
            [("31171609", "衬套套筒"), ("31163020", "法兰联轴器")],
            baseline=["旧物料"])
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["members"], [])
        self.assertEqual(out[0]["meta"], {})
        for i in (0, 1):
            self.assertEqual(by_id[i]["standard_issue"], "标准品类冲突")
