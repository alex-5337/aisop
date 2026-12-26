# -*- coding: utf-8 -*-
r"""llm_v2 端到端流水线测试：annotate_v2 全流程、复核兜底、取消等行为。"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

_TRAINER = Path(__file__).resolve().parent.parent  # code/trainer
if str(_TRAINER) not in sys.path:
    sys.path.insert(0, str(_TRAINER))

from ltcore import llm_v2  # noqa: E402
from ltcore.llm_v2 import annotate_v2  # noqa: E402
from v2_fixtures import BOX_A, BOX_B, _kind, _make_image, _patch_llm  # noqa: E402


def _px(box):
    x, y, w, h = box
    return [int(round(x * 1000)), int(round(y * 1000)),
            int(round((x + w) * 1000)), int(round((y + h) * 1000))]


class TestAnnotateV2EndToEnd(unittest.TestCase):
    def setUp(self):
        # 快速取消用 shutdown(wait=False)，后台线程可能短暂持文件句柄；
        # 删临时目录忽略这类竞态占用（真实运行不会边跑边删项目目录）。
        self._tmp = tempfile.TemporaryDirectory(prefix="llmv2_e2e_", ignore_cleanup_errors=True)
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _make_seq(self, n, sub="vid1"):
        return [_make_image(self.root / "images" / "video" / sub / ("f%03d.png" % i),
                            seed=i, size=400) for i in range(n)]

    def test_full_flow_track_name_five_frames(self):
        frames = self._make_seq(5)
        calls = []
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            k = _kind(prompt)
            calls.append(k)
            if k == "detect":
                return {"objects": [
                    {"box": _px(BOX_A), "confidence": "high",
                     "meta": {"kind": "盒", "material": "硬塑料", "form": "方形"}},
                    {"box": _px(BOX_B), "confidence": "high",
                     "meta": {"kind": "盒", "material": "硬塑料", "form": "方形"}}]}
            if k == "miss":
                return {"objects": []}
            if k == "trackname":
                return {"usable": True, "name": "测试蓝盒", "desc": "蓝色测试盒",
                        "meta": {"kind": "盒", "material": "硬塑料", "form": "方形"},
                        "aliases": []}
            raise AssertionError("意外 prompt：" + prompt[:60])
        with _patch_llm(fake):
            res = annotate_v2({"model": "fake", "workers": 2, "annotate_mode": "track"}, frames,
                              project_root=self.root, auto_add=True, workers=2)
        self.assertEqual(calls.count("detect"), 5)
        # 随机帧图哈希互不相似 → 每框各自成单帧轨迹，逐轨迹定名后同名归并
        self.assertEqual(calls.count("trackname"), 10)
        self.assertEqual(calls.count("repair"), 0)
        self.assertEqual(res["stats"]["detect_calls"], 5)
        self.assertEqual(res["names"], ["测试蓝盒"])
        self.assertEqual(res["meta"]["测试蓝盒"]["kind"], "盒")
        self.assertEqual(res["meta"]["测试蓝盒"]["material"], "硬塑料")
        self.assertEqual(res["stats"]["unresolved"], 0)
        self.assertIn("hierarchy", res)
        self.assertEqual(res["hierarchy"]["groups"].get("盒"), ["测试蓝盒"])
        self.assertEqual(set(res["hierarchy"]["parent"]), {"测试蓝盒"})
        self.assertTrue(set(res["hierarchy"]["parent"].values())
                        <= set(llm_v2.ONTOLOGY_KIND_PRESETS))
        self.assertIn("测试蓝盒", res["refs"])
        self.assertTrue((self.root / res["refs"]["测试蓝盒"]).exists())
        self.assertEqual(sum(len(v) for v in res["frames"].values()), 10)
        for boxes in res["frames"].values():
            self.assertEqual(len(boxes), 2)
            self.assertTrue(all(b[0] == "测试蓝盒" for b in boxes))
        self.assertTrue(res["tracks"])
        for tr in res["tracks"]:
            self.assertEqual(tr["class"], "测试蓝盒")
        self.assertTrue(any(v.get("crop") for tr in res["tracks"] for v in tr["views"]))

    def test_miss_pass_adds_non_overlapping_box(self):
        frames = self._make_seq(5, sub="vid_miss")
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            k = _kind(prompt)
            if k == "detect":
                return {"objects": [{"box": _px(BOX_A), "confidence": "high",
                                     "meta": {"kind": "盒"}}]}
            if k == "miss":
                return {"objects": [{"box": _px(BOX_B), "confidence": "high",
                                     "meta": {"kind": "盒"}}]}
            if k == "trackname":
                return {"usable": True, "name": "测试蓝盒", "desc": "",
                        "meta": {"kind": "盒"}, "aliases": []}
            raise AssertionError(k)
        with _patch_llm(fake):
            res = annotate_v2({"model": "fake", "workers": 2, "annotate_mode": "track"}, frames,
                              project_root=self.root, auto_add=True, workers=2)
        for boxes in res["frames"].values():
            self.assertEqual(len(boxes), 2)

    def test_merge_kinds_normalizes_synonym_and_writes_label(self):
        frames = self._make_seq(8, sub="vid_mergekind")
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            k = _kind(prompt)
            if k == "detect":
                return {"objects": [{"box": _px(BOX_A), "confidence": "high",
                                     "meta": {"kind": "包裹", "material": "牛皮纸",
                                              "form": "扁平矩形"}}]}
            if k == "miss":
                return {"objects": []}
            if k == "trackname":
                return {"usable": True, "name": "测试纸包", "desc": "",
                        "meta": {"kind": "包"}, "aliases": []}
            raise AssertionError(k)
        with _patch_llm(fake):
            res = annotate_v2({"model": "fake", "workers": 2, "annotate_mode": "track"}, frames,
                              project_root=self.root, auto_add=True, workers=2)
        # 模型给的「包裹」按词表归并为「包」，不再二次调用模型修品类
        self.assertEqual(res["stats"]["merged_kinds"], 8)
        self.assertEqual(res["stats"]["merged_failed"], 0)
        self.assertEqual(res["names"], ["测试纸包"])
        self.assertEqual(res["kinds"], ["包"])
        self.assertEqual(res["meta"]["测试纸包"]["kind"], "包")
        self.assertEqual(sum(len(v) for v in res["frames"].values()), 8)
        self.assertEqual(res["stats"]["unresolved"], 0)

    def test_empty_batch_only_lists_kinds_of_retained_classes(self):
        res = annotate_v2({"model": "fake"}, [], existing_classes=["长条纸包"],
                          existing_meta={"长条纸包": {"kind": "包"}}, kinds=["包", "线缆"])
        self.assertEqual(res["kinds"], ["包"])

    def test_invalid_kind_goes_review_not_labeled(self):
        frames = self._make_seq(1, sub="vid_badkind")
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            k = _kind(prompt)
            if k == "detect":
                return {"objects": [{"box": _px(BOX_A), "confidence": "high",
                                     "meta": {"kind": "其他"}}]}
            if k == "miss":
                return {"objects": []}
            raise AssertionError(k)
        with _patch_llm(fake):
            res = annotate_v2({"model": "fake", "workers": 2, "annotate_mode": "track"}, frames,
                              project_root=self.root, auto_add=True, workers=2)
        self.assertEqual(res["stats"]["unresolved"], 1)
        self.assertEqual(res["stats"]["merged_failed"], 1)
        self.assertEqual(sum(len(v) for v in res["frames"].values()), 0)
        self.assertEqual(res["names"], [])
        self.assertFalse([r for r in res["review"] if r.get("kind") == "track"])
        self.assertEqual(res["tracks"], [])
        self.assertNotIn("其他", res["kinds"])

    def test_new_kind_is_registered_without_repair_call(self):
        frames = self._make_seq(8, sub="vid_newkind")
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            k = _kind(prompt)
            if k == "detect":
                return {"objects": [{"box": _px(BOX_A), "confidence": "high",
                                     "meta": {"kind": "遥控器"}}]}
            if k == "miss":
                return {"objects": []}
            if k == "trackname":
                return {"usable": True, "name": "测试遥控器", "desc": "",
                        "meta": {"kind": "遥控器"}, "aliases": []}
            raise AssertionError(k)
        with _patch_llm(fake):
            res = annotate_v2({"model": "fake", "workers": 2, "annotate_mode": "track"}, frames,
                              project_root=self.root, auto_add=True, workers=2)
        self.assertIn("遥控器", res["kinds_new"])
        self.assertIn("遥控器", res["kinds"])
        self.assertEqual(res["meta"]["测试遥控器"]["kind"], "遥控器")
        self.assertEqual(res["hierarchy"]["groups"].get("遥控器"), ["测试遥控器"])

    def test_auto_add_false_uses_existing_names_only(self):
        frames = self._make_seq(2, sub="vid_closed")
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            k = _kind(prompt)
            if k == "detect":
                return {"objects": [{"box": _px(BOX_A), "confidence": "high",
                                     "meta": {"kind": "盒", "material": "硬塑料",
                                              "form": "方形"}}]}
            if k == "miss":
                return {"objects": []}
            if k == "trackname":
                self.assertIn("只允许使用以下已有类别", prompt)
                self.assertIn("name 留空", prompt)
                return {"usable": True, "name": "乱造名", "desc": "",
                        "meta": {"kind": "盒"}, "aliases": []}
            raise AssertionError(k)
        with _patch_llm(fake):
            res = annotate_v2({"model": "fake", "workers": 2, "annotate_mode": "track"}, frames,
                              project_root=self.root, auto_add=False, workers=2,
                              existing_classes=["测试蓝盒"],
                              existing_desc={"测试蓝盒": "已有定义"},
                              existing_meta={"测试蓝盒": {"kind": "盒", "material": "硬塑料",
                                                          "form": "方形"}})
        self.assertEqual(res["names"], ["测试蓝盒"])
        self.assertEqual(sum(len(v) for v in res["frames"].values()), 0)
        self.assertEqual(res["stats"]["unresolved"], 2)
        self.assertFalse([r for r in res["review"] if r.get("kind") == "track"])

    def test_closed_set_matching_candidate_assigned(self):
        frames = self._make_seq(2, sub="vid_closed_ok")
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            k = _kind(prompt)
            if k == "detect":
                return {"objects": [{"box": _px(BOX_A), "confidence": "high",
                                     "meta": {"kind": "配件", "material": "塑料",
                                              "form": "块状"}}]}
            if k == "miss":
                return {"objects": []}
            if k == "trackname":
                return {"usable": True, "name": "块状连接配件", "desc": "",
                        "meta": {"kind": "配件"}, "aliases": []}
            raise AssertionError(k)
        with _patch_llm(fake):
            res = annotate_v2({"model": "fake", "workers": 2, "annotate_mode": "track"}, frames,
                              project_root=self.root, auto_add=False, workers=2,
                              existing_classes=["块状连接配件"],
                              existing_desc={"块状连接配件": "黑色塑料块状配件"},
                              existing_meta={"块状连接配件": {"kind": "配件", "material": "塑料",
                                                          "form": "块状"}})
        self.assertEqual(res["names"], ["块状连接配件"])
        self.assertEqual(sum(len(v) for v in res["frames"].values()), 2)
        self.assertEqual(res["stats"]["unresolved"], 0)
        self.assertFalse(res["review"])

    def test_closed_set_essence_conflict_goes_review_not_forced(self):
        frames = self._make_seq(2, sub="vid_closed_conflict")
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            k = _kind(prompt)
            if k == "detect":
                return {"objects": [{"box": _px(BOX_A), "confidence": "high",
                                     "meta": {"kind": "配件", "material": "金属",
                                              "form": "扁平板状"}}]}
            if k == "miss":
                return {"objects": []}
            if k == "trackname":
                return {"usable": True, "name": "块状连接配件", "desc": "",
                        "meta": {"kind": "配件"}, "aliases": []}
            raise AssertionError(k)
        with _patch_llm(fake):
            res = annotate_v2({"model": "fake", "workers": 2, "annotate_mode": "track"}, frames,
                              project_root=self.root, auto_add=False, workers=2,
                              existing_classes=["块状连接配件"],
                              existing_desc={"块状连接配件": "黑色塑料块状配件"},
                              existing_meta={"块状连接配件": {"kind": "配件", "material": "塑料",
                                                          "form": "块状"}})
        self.assertEqual(res["names"], ["块状连接配件"])
        self.assertEqual(sum(len(v) for v in res["frames"].values()), 0)
        self.assertEqual(res["stats"]["unresolved"], 2)
        self.assertFalse([r for r in res["review"] if r.get("kind") == "track"])

    def test_auto_add_reuses_existing_canonical_name(self):
        frames = self._make_seq(8, sub="vid_reuse")
        existing_meta = {"纸包": {"kind": "袋", "material": "牛皮纸",
                                 "form": "长条状或不规则团状", "structure": "胶带封口/缠绕",
                                 "function": "缓冲保护内部物品"}}
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            k = _kind(prompt)
            if k == "detect":
                return {"objects": [{"box": _px(BOX_A), "confidence": "high",
                                     "meta": {"kind": "袋", "material": "牛皮纸",
                                              "form": "不规则团状", "structure": "胶带封口",
                                              "function": "包装保护"}}]}
            if k == "miss":
                return {"objects": []}
            if k == "trackname":
                self.assertIn("命名锚定", prompt)
                return {"usable": True, "name": "异形纸包", "desc": "牛皮纸包裹",
                        "meta": {"kind": "袋", "material": "牛皮纸",
                                 "form": "不规则团状", "structure": "胶带封口",
                                 "function": "包装保护"}, "aliases": []}
            raise AssertionError(k)
        with _patch_llm(fake):
            res = annotate_v2({"model": "fake", "workers": 2, "annotate_mode": "track"}, frames,
                              project_root=self.root, auto_add=True, workers=2,
                              existing_classes=["纸包"],
                              existing_desc={"纸包": "用牛皮纸或包装纸包裹的包装物"},
                              existing_meta=existing_meta)
        self.assertEqual(res["names"], ["纸包"])
        self.assertEqual(res["aliases"].get("异形纸包"), "纸包")
        self.assertEqual(sum(len(v) for v in res["frames"].values()), 8)

    def test_same_frame_same_kind_duplicates_deduped(self):
        frames = self._make_seq(8, sub="vid_dup")
        dup_box = [0.14, 0.12, 0.20, 0.20]  # 与 BOX_A 重叠但 IoU<0.85
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            k = _kind(prompt)
            if k == "detect":
                return {"objects": [
                    {"box": _px(BOX_A), "confidence": "high", "meta": {"kind": "盒"}},
                    {"box": _px(dup_box), "confidence": "low", "meta": {"kind": "盒"}}]}
            if k == "miss":
                return {"objects": []}
            if k == "trackname":
                return {"usable": True, "name": "测试蓝盒", "desc": "",
                        "meta": {"kind": "盒"}, "aliases": []}
            raise AssertionError(k)
        with _patch_llm(fake):
            res = annotate_v2({"model": "fake", "workers": 2, "annotate_mode": "track"}, frames,
                              project_root=self.root, auto_add=True, workers=2)
        self.assertEqual(res["stats"]["dropped_duplicate_boxes"], 8)
        self.assertEqual(sum(len(v) for v in res["frames"].values()), 8)

    def test_progress_done_never_exceeds_total(self):
        frames = self._make_seq(4, sub="vid_prog")
        prog = {}
        snaps = []
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            k = _kind(prompt)
            if k == "detect":
                return {"objects": [{"box": _px(BOX_A), "confidence": "high",
                                     "meta": {"kind": "盒"}}]}
            if k == "miss":
                return {"objects": []}
            if k == "trackname":
                return {"usable": True, "name": "测试蓝盒", "desc": "",
                        "meta": {"kind": "盒"}, "aliases": []}
            raise AssertionError(k)
        def watcher():
            import time
            for _ in range(200):
                if prog:
                    snaps.append((prog.get("done", 0), prog.get("total", 1)))
                if prog.get("stage") == "done":
                    break
                time.sleep(0.002)
        with _patch_llm(fake):
            import threading
            t = threading.Thread(target=watcher); t.start()
            annotate_v2({"model": "fake", "workers": 2, "annotate_mode": "track"}, frames,
                        project_root=self.root, auto_add=True, workers=2, progress=prog)
            t.join()
        for done, total in snaps:
            self.assertLessEqual(done, max(1, total), (done, total))

    def test_track_name_failure_sends_boxes_to_review(self):
        frames = self._make_seq(8, sub="vid_fallback2")
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            k = _kind(prompt)
            if k == "detect":
                return {"objects": [
                    {"box": _px(BOX_A), "confidence": "high",
                     "meta": {"kind": "盒", "material": "硬塑料", "form": "方形"}},
                    {"box": _px(BOX_B), "confidence": "high",
                     "meta": {"kind": "盒", "material": "硬塑料", "form": "扁平矩形"}},
                ]}
            if k == "miss":
                return {"objects": []}
            if k == "trackname":
                raise RuntimeError("name down")
            raise AssertionError(k)
        with _patch_llm(fake):
            res = annotate_v2({"model": "fake", "workers": 2, "annotate_mode": "track"}, frames,
                              project_root=self.root, auto_add=True, workers=2)
        self.assertEqual(res["names"], [])
        self.assertEqual(sum(len(v) for v in res["frames"].values()), 0)
        self.assertEqual(res["stats"]["unresolved"], 16)
        self.assertFalse([r for r in res["review"] if r.get("kind") == "track"])

    def test_track_name_audit_failure_retries_rep_only(self):
        # 同种子帧图外观一致 → 8 帧连成一条多视图轨迹，多图审核失败退代表图重试
        frames = [_make_image(self.root / "images" / "video" / "vid_audit" /
                              ("f%03d.png" % i), seed=0, size=400) for i in range(8)]
        calls = []
        logs = []
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            k = _kind(prompt)
            if k == "detect":
                return {"objects": [{"box": _px(BOX_A), "confidence": "high",
                                     "meta": {"kind": "盒", "material": "硬塑料",
                                              "form": "方形"}}]}
            if k == "miss":
                return {"objects": []}
            if k == "trackname":
                calls.append(len(images))
                if len(images) > 1:
                    raise RuntimeError("data_inspection_failed inappropriate content")
                return {"usable": True, "name": "测试蓝盒", "desc": "",
                        "meta": {"kind": "盒"}, "aliases": []}
            raise AssertionError(k)
        with _patch_llm(fake):
            res = annotate_v2({"model": "fake", "workers": 2, "annotate_mode": "track"}, frames,
                              project_root=self.root, auto_add=True, workers=2,
                              on_log=logs.append)
        self.assertEqual(res["names"], ["测试蓝盒"])
        self.assertTrue(any(n == 1 for n in calls))
        self.assertTrue(any("审核失败" in m for m in logs))

    def test_track_name_failure_routes_boxes_to_review(self):
        frames = self._make_seq(8, sub="vid_mergefail")
        logs = []
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            k = _kind(prompt)
            if k == "detect":
                return {"objects": [{"box": _px(BOX_A), "confidence": "high",
                                     "meta": {"kind": "盒", "material": "硬塑料",
                                              "form": "方形"}}]}
            if k == "miss":
                return {"objects": []}
            if k == "trackname":
                raise RuntimeError("name down")
            raise AssertionError(k)
        with _patch_llm(fake):
            res = annotate_v2({"model": "fake", "workers": 2, "annotate_mode": "track"}, frames,
                              project_root=self.root, auto_add=True, workers=2,
                              on_log=logs.append)
        self.assertEqual(res["names"], [])
        self.assertEqual(sum(len(v) for v in res["frames"].values()), 0)
        self.assertEqual(res["stats"]["unresolved"], 8)
        self.assertTrue(any("命名调用失败" in m for m in logs))
        self.assertFalse([r for r in res["review"] if r.get("kind") == "track"])

    def test_kind_group_merge_merges_same_kind_duplicate_classes(self):
        frames = self._make_seq(5, sub="vid_kgmerge")
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            k = _kind(prompt)
            if k == "detect":
                return {"objects": [
                    {"box": _px(BOX_A), "confidence": "high",
                     "meta": {"kind": "支架", "material": "硬塑料", "form": "长条片状",
                              "structure": "带弧度A", "function": "支撑固定"}},
                    {"box": _px(BOX_B), "confidence": "high",
                     "meta": {"kind": "支架", "material": "硬塑料", "form": "长条片状",
                              "structure": "带弧度B", "function": "支撑固定"}}]}
            if k == "miss":
                return {"objects": []}
            if k == "trackname":
                nm = "弧形支架" if "structure=带弧度A" in prompt else "长条支架"
                return {"usable": True, "name": nm, "desc": "",
                        "meta": {"kind": "支架", "material": "硬塑料", "form": "长条片状",
                                 "structure": "带弧度", "function": "支撑固定"},
                        "aliases": []}
            if k == "kindgroup":
                return {"classes": [{
                    "name": "弧形支架", "desc": "",
                    "meta": {"kind": "支架", "material": "硬塑料", "form": "长条片状",
                             "structure": "带弧度", "function": "支撑固定"},
                    "sources": [1, 2], "aliases": []}]}
            raise AssertionError(k)
        with _patch_llm(fake):
            res = annotate_v2({"model": "fake", "workers": 2, "annotate_mode": "track"}, frames,
                              project_root=self.root, auto_add=True, workers=2)
        self.assertEqual(res["names"], ["弧形支架"])
        self.assertEqual(res["stats"]["kind_merge_calls"], 1)
        self.assertEqual(res["stats"]["classes"], 1)
        self.assertEqual(sum(len(v) for v in res["frames"].values()), 10)
        self.assertEqual(res["stats"]["unresolved"], 0)
        self.assertEqual(res["aliases"].get("长条支架"), "弧形支架")

    def test_kind_group_drop_goes_review(self):
        frames = self._make_seq(1, sub="vid_tiny")
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            k = _kind(prompt)
            if k == "detect":
                return {"objects": [
                    {"box": _px(BOX_A), "confidence": "high",
                     "meta": {"kind": "盒", "material": "硬塑料", "form": "方形",
                              "structure": "带盖A", "function": "容纳"}},
                    {"box": _px(BOX_B), "confidence": "high",
                     "meta": {"kind": "盒", "material": "硬塑料", "form": "方形",
                              "structure": "带盖B", "function": "容纳"}}]}
            if k == "miss":
                return {"objects": []}
            if k == "trackname":
                nm = "单件盒" if "structure=带盖A" in prompt else "杂盒"
                return {"usable": True, "name": nm, "desc": "",
                        "meta": {"kind": "盒", "material": "硬塑料", "form": "方形",
                                 "function": "容纳"},
                        "aliases": []}
            if k == "kindgroup":
                return {"classes": [{
                    "name": "单件盒", "desc": "",
                    "meta": {"kind": "盒", "material": "硬塑料", "form": "方形"},
                    "sources": [1], "aliases": []}],
                    "dropped": [2], "drop_reason": "样例严重模糊无法确认"}
            raise AssertionError(k)
        with _patch_llm(fake):
            res = annotate_v2({"model": "fake", "workers": 2, "annotate_mode": "track"}, frames,
                              project_root=self.root, auto_add=True, workers=2)
        # 同品类组里第 2 个候选被模型判为假类 → 只保留单件盒 + 该框进复核
        self.assertEqual(res["names"], ["单件盒"])
        self.assertEqual(res["stats"]["tiny_reviewed"], 1)
        self.assertEqual(res["stats"]["tiny_boxes"], 1)
        self.assertFalse([r for r in res["review"] if r.get("kind") == "track"])
        self.assertEqual([t["class"] for t in res["tracks"]], ["单件盒"])

    def test_tiny_class_keep_gets_labeled(self):
        frames = self._make_seq(1, sub="vid_tinykeep")
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            k = _kind(prompt)
            if k == "detect":
                return {"objects": [{"box": _px(BOX_A), "confidence": "high",
                                     "meta": {"kind": "盒"}}]}
            if k == "miss":
                return {"objects": []}
            if k == "trackname":
                return {"usable": True, "name": "单件盒", "desc": "",
                        "meta": {"kind": "盒"}, "aliases": []}
            if k == "tinyresolve":
                return {"action": "keep"}
            raise AssertionError(k)
        with _patch_llm(fake):
            res = annotate_v2({"model": "fake", "workers": 2, "annotate_mode": "track"}, frames,
                              project_root=self.root, auto_add=True, workers=2)
        self.assertEqual(res["names"], ["单件盒"])
        self.assertEqual(res["stats"]["tiny_reviewed"], 0)
        self.assertEqual(sum(len(v) for v in res["frames"].values()), 1)

    def test_drop_multi_object_boxes_helper(self):
        entries = [
            {"name": "大包裹", "members": [1, 4, 7, 10]},
            {"name": "支架", "members": [2, 5, 8, 11]},
            {"name": "配件", "members": [3, 6, 9, 12]},
        ]
        obs_by_id = {}
        for fi in range(4):
            obs_by_id[fi * 3 + 1] = {"frame": "f%d" % fi, "box": [0.10, 0.10, 0.40, 0.40]}
            obs_by_id[fi * 3 + 2] = {"frame": "f%d" % fi, "box": [0.15, 0.15, 0.10, 0.10]}
            obs_by_id[fi * 3 + 3] = {"frame": "f%d" % fi, "box": [0.30, 0.30, 0.10, 0.10]}
        dropped = llm_v2._drop_multi_object_boxes(entries, obs_by_id)
        self.assertEqual(dropped, {1, 4, 7, 10})

    def test_track_name_receives_multiple_view_images(self):
        frames = [_make_image(self.root / "images" / "video" / "vid_samples" /
                              ("f%03d.png" % i), seed=0, size=400) for i in range(8)]
        seen = []
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            k = _kind(prompt)
            if k == "detect":
                return {"objects": [{"box": _px(BOX_A), "confidence": "high",
                                     "meta": {"kind": "盒", "material": "硬塑料",
                                              "form": "方形"}}]}
            if k == "miss":
                return {"objects": []}
            if k == "trackname":
                seen.append((len(images), prompt))
                return {"usable": True, "name": "测试蓝盒", "desc": "",
                        "meta": {"kind": "盒"}, "aliases": []}
            raise AssertionError(k)
        with _patch_llm(fake):
            res = annotate_v2({"model": "fake", "workers": 2, "annotate_mode": "track"}, frames,
                              project_root=self.root, auto_add=True, workers=2)
        self.assertEqual(res["names"], ["测试蓝盒"])
        self.assertTrue(seen)
        # 同外观 8 帧连成一条轨迹，命名只喂最佳 6 张跨帧视图
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0][0], 6)
        self.assertIn("同一物理实例", seen[0][1])
        self.assertIn("6 张裁剪图", seen[0][1])
        self.assertIn("主要判断依据", seen[0][1])

    def test_keyframes_then_track_name_then_fill_non_keyframes(self):
        from unittest import mock
        from ltcore.llm_v2 import pipeline as P
        frames = [_make_image(self.root / "images" / "video" / "vid_order" /
                              ("f%03d.png" % i), seed=0, size=200) for i in range(3)]
        anchors = [frames[0], frames[2]]
        detect_seen, track_calls, order, prop_seen = [], [], [], {}

        def fake_detect(cfg, images, rel, *args, **kwargs):
            detect_seen.extend(list(images))
            dets = {p: [{"box": list(BOX_A), "confidence": "high",
                         "meta": {"kind": "盒", "material": "硬塑料", "form": "方形"}}]
                    for p in images}
            return dets, set(), {p: "" for p in images}, len(images)

        def fake(cfg, prompt, images, timeout=120, temperature=None):
            k = _kind(prompt)
            if k == "trackname":
                track_calls.append(len(images))
                order.append("trackname")
                return {"usable": True, "name": "测试蓝盒", "desc": "",
                        "meta": {"kind": "盒", "material": "硬塑料", "form": "方形"},
                        "aliases": []}
            raise AssertionError(k)

        def fake_prop(anchor_list, image_list, dets, rel, cfg, on_log=None):
            order.append("propagate")
            prop_seen["anchors"] = list(anchor_list)
            prop_seen["dets"] = {p: [dict(d) for d in ds] for p, ds in dets.items() if ds}
            out = {p: list(dets.get(p) or []) for p in image_list}
            out[frames[1]] = [{"box": list(BOX_B), "class": "测试蓝盒",
                               "meta": {"kind": "盒"}, "propagated": True}]
            return out, {"missed": []}

        with _patch_llm(fake), \
                mock.patch.object(P, "detect_frames", side_effect=fake_detect), \
                mock.patch.object(P, "propagate_anchor_dets", side_effect=fake_prop):
            res = annotate_v2({"model": "fake", "workers": 2, "annotate_mode": "track"},
                              frames, project_root=self.root, auto_add=True, workers=2,
                              keyframes=anchors)
        self.assertEqual(detect_seen, anchors)
        self.assertEqual(order, ["trackname", "propagate"])
        self.assertEqual(track_calls, [2])
        self.assertEqual(prop_seen["anchors"], anchors)
        for ds in prop_seen["dets"].values():
            self.assertTrue(all(d.get("class") == "测试蓝盒" for d in ds))
        self.assertEqual(res["stats"]["keyframe_checked"], 2)
        self.assertEqual(res["stats"]["propagated_boxes"], 1)
        self.assertEqual(len(res["frames"]["f000.png"]), 1)
        self.assertEqual(res["frames"]["f001.png"][0][0], "测试蓝盒")
        self.assertEqual(res["frames"]["f002.png"][0][0], "测试蓝盒")

    def test_keyframe_track_linking_respects_category(self):
        from ltcore.llm_v2 import pipeline as P
        obs = []
        for i in range(2):
            o = {"id": i, "fi": i * 2, "frame": "video/v1/%05d.jpg" % (i * 2 + 1),
                 "frame_path": self.root / ("f%d.png" % i), "box": [0.5, 0.5, 0.2, 0.2],
                 "kind": "甲" if i == 0 else "乙", "hash": __import__("numpy").ones(256, dtype=bool)}
            obs.append(o)
        insts = P._link_keyframe_instances(
            obs, [self.root / "f0.png", self.root / "f2.png"])
        self.assertEqual(insts, [])
        obs[1]["kind"] = "甲"
        obs[1]["frame"] = "video/v1/00001.jpg"
        insts = P._link_keyframe_instances(
            obs, [self.root / "f0.png", self.root / "f1.png"])
        self.assertEqual(insts, [[0, 1]])

    def test_cancel_raises_and_writes_nothing(self):
        frames = self._make_seq(3, sub="vid_cancel")
        cancel = __import__("threading").Event()
        cancel.set()
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            return {"objects": []}
        with _patch_llm(fake):
            with self.assertRaises(llm_v2._Cancelled):
                annotate_v2({"model": "fake", "workers": 2, "annotate_mode": "track"}, frames,
                            project_root=self.root, cancel=cancel)


class TestMergeKinds(unittest.TestCase):
    def test_merge_kinds_synonym_new_kind_and_invalid(self):
        from ltcore.llm_v2 import confirm as _confirm
        obs = [
            {"id": 0, "kind": "", "review": [], "meta": {"kind": "包裹"}},
            {"id": 1, "kind": "", "review": [], "meta": {"kind": "塑料件"}},
            {"id": 2, "kind": "", "review": [], "meta": {"kind": "遥控器"}},
            {"id": 3, "kind": "", "review": [], "meta": {"kind": "其他"}},
            {"id": 4, "kind": "", "review": [], "meta": {"kind": ""}},
        ]
        kind_list, kinds_new = ["包"], []
        ok, fail = _confirm.merge_kinds(obs, kind_list, kinds_new)
        self.assertEqual((ok, fail), (3, 2))
        self.assertEqual([o["kind"] for o in obs[:3]], ["包", "配件", "遥控器"])
        self.assertIn("遥控器", kinds_new)
        self.assertIn("遥控器", kind_list)
        self.assertEqual(obs[3]["kind"], "")
        self.assertTrue(any("品类无法归并" in x for x in obs[3]["review"]))
        self.assertTrue(any("品类无法归并" in x for x in obs[4]["review"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
