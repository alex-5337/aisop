# -*- coding: utf-8 -*-
r"""llm_v2 端到端流水线测试：annotate_v2 全流程与纸包归位、复核兜底、取消等行为。"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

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

    @staticmethod
    def _groups_all(images):
        return list(range(1, len(images) + 1))

    def test_full_flow_kind_merge_five_frames(self):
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
            if k == "kindmerge":
                return {"classes": [
                    {"name": "测试蓝盒", "desc": "蓝色测试盒",
                     "meta": {"kind": "盒", "material": "硬塑料", "form": "方形"},
                     "groups": self._groups_all(images), "aliases": []}]}
            raise AssertionError("意外 prompt：" + prompt[:60])
        with _patch_llm(fake):
            res = annotate_v2({"model": "fake", "workers": 2}, frames,
                              project_root=self.root, auto_add=True, workers=2)
        self.assertEqual(calls.count("detect"), 5)
        self.assertEqual(calls.count("kindmerge"), 1)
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
            if k == "kindmerge":
                return {"classes": [{"name": "测试蓝盒", "desc": "",
                                     "meta": {"kind": "盒"},
                                     "groups": self._groups_all(images), "aliases": []}]}
            raise AssertionError(k)
        with _patch_llm(fake):
            res = annotate_v2({"model": "fake", "workers": 2}, frames,
                              project_root=self.root, auto_add=True, workers=2)
        for boxes in res["frames"].values():
            self.assertEqual(len(boxes), 2)

    def test_kind_repair_fixes_other_kind_and_writes_label(self):
        frames = self._make_seq(8, sub="vid_repair")
        repair_calls = []
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            k = _kind(prompt)
            if k == "detect":
                return {"objects": [{"box": _px(BOX_A), "confidence": "high",
                                     "meta": {"kind": "其他", "material": "塑料外皮",
                                              "form": "细长条状"}}]}
            if k == "miss":
                return {"objects": []}
            if k == "repair":
                repair_calls.append(len(images))
                return {"kinds": ["线缆"]}
            if k == "kindmerge":
                return {"classes": [{"name": "测试线缆", "desc": "线缆",
                                     "meta": {"kind": "线缆"},
                                     "groups": self._groups_all(images), "aliases": []}]}
            raise AssertionError(k)
        with _patch_llm(fake):
            res = annotate_v2({"model": "fake", "workers": 2}, frames,
                              project_root=self.root, auto_add=True, workers=2,
                              kinds=("线缆",))
        self.assertTrue(repair_calls)
        self.assertEqual(res["stats"]["repaired_kinds"], 8)  # 8 帧各 1 框
        self.assertEqual(res["stats"]["repaired_failed"], 0)
        self.assertEqual(res["names"], ["测试线缆"])
        self.assertEqual(res["meta"]["测试线缆"]["kind"], "线缆")
        self.assertEqual(sum(len(v) for v in res["frames"].values()), 8)
        self.assertEqual(res["stats"]["unresolved"], 0)

    def test_kind_repair_failure_goes_review_not_labeled(self):
        frames = self._make_seq(1, sub="vid_badkind")
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            k = _kind(prompt)
            if k == "detect":
                return {"objects": [{"box": _px(BOX_A), "confidence": "high",
                                     "meta": {"kind": "其他"}}]}
            if k == "miss":
                return {"objects": []}
            if k == "repair":
                return {"kinds": ["其他"]}
            raise AssertionError(k)
        with _patch_llm(fake):
            res = annotate_v2({"model": "fake", "workers": 2}, frames,
                              project_root=self.root, auto_add=True, workers=2)
        self.assertEqual(res["stats"]["unresolved"], 1)
        self.assertEqual(res["stats"]["repaired_failed"], 1)
        self.assertEqual(sum(len(v) for v in res["frames"].values()), 0)
        self.assertEqual(res["names"], [])
        self.assertTrue(res["review"])
        item = [r for r in res["review"] if r.get("kind") == "track"][0]
        self.assertIn("品类无法判定（修复失败）", item["reasons"])
        self.assertNotIn("其他", res["kinds"])

    def test_repair_new_kind_is_registered(self):
        frames = self._make_seq(8, sub="vid_newkind")
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            k = _kind(prompt)
            if k == "detect":
                return {"objects": [{"box": _px(BOX_A), "confidence": "high",
                                     "meta": {"kind": ""}}]}
            if k == "miss":
                return {"objects": []}
            if k == "repair":
                return {"kinds": ["遥控器"]}
            if k == "kindmerge":
                return {"classes": [{"name": "测试遥控器", "desc": "",
                                     "meta": {"kind": "遥控器"},
                                     "groups": self._groups_all(images), "aliases": []}]}
            raise AssertionError(k)
        with _patch_llm(fake):
            res = annotate_v2({"model": "fake", "workers": 2}, frames,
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
            if k == "kindmerge":
                self.assertIn("只允许使用以下已有类别", prompt)
                self.assertIn("unmatched", prompt)
                return {"classes": [{"name": "乱造名", "desc": "",
                                     "meta": {"kind": "盒"},
                                     "groups": self._groups_all(images), "aliases": []}]}
            raise AssertionError(k)
        with _patch_llm(fake):
            res = annotate_v2({"model": "fake", "workers": 2}, frames,
                              project_root=self.root, auto_add=False, workers=2,
                              existing_classes=["测试蓝盒"],
                              existing_desc={"测试蓝盒": "已有定义"},
                              existing_meta={"测试蓝盒": {"kind": "盒", "material": "硬塑料",
                                                          "form": "方形"}})
        self.assertEqual(res["names"], ["测试蓝盒"])
        self.assertEqual(sum(len(v) for v in res["frames"].values()), 0)
        self.assertEqual(res["stats"]["unresolved"], 2)
        reasons = [r for item in res["review"] for r in item["reasons"]]
        self.assertTrue(any("闭集未匹配已有类别" in r for r in reasons))
        self.assertTrue(any("测试蓝盒" in r for r in reasons))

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
            if k == "kindmerge":
                return {"classes": [{"name": "块状连接配件", "desc": "",
                                     "meta": {"kind": "配件"},
                                     "groups": self._groups_all(images), "aliases": []}]}
            raise AssertionError(k)
        with _patch_llm(fake):
            res = annotate_v2({"model": "fake", "workers": 2}, frames,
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
            if k == "kindmerge":
                return {"classes": [{"name": "块状连接配件", "desc": "",
                                     "meta": {"kind": "配件"},
                                     "groups": self._groups_all(images), "aliases": []}]}
            raise AssertionError(k)
        with _patch_llm(fake):
            res = annotate_v2({"model": "fake", "workers": 2}, frames,
                              project_root=self.root, auto_add=False, workers=2,
                              existing_classes=["块状连接配件"],
                              existing_desc={"块状连接配件": "黑色塑料块状配件"},
                              existing_meta={"块状连接配件": {"kind": "配件", "material": "塑料",
                                                          "form": "块状"}})
        self.assertEqual(res["names"], ["块状连接配件"])
        self.assertEqual(sum(len(v) for v in res["frames"].values()), 0)
        self.assertEqual(res["stats"]["unresolved"], 2)
        reasons = [r for item in res["review"] for r in item["reasons"]]
        self.assertTrue(any("闭集未匹配已有类别" in r and "块状连接配件" in r for r in reasons))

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
            if k == "kindmerge":
                self.assertIn("命名锚定", prompt)
                return {"classes": [{"name": "异形纸包", "desc": "牛皮纸包裹",
                                     "meta": {"kind": "袋", "material": "牛皮纸",
                                              "form": "不规则团状", "structure": "胶带封口",
                                              "function": "包装保护"},
                                     "groups": self._groups_all(images), "aliases": []}]}
            raise AssertionError(k)
        with _patch_llm(fake):
            res = annotate_v2({"model": "fake", "workers": 2}, frames,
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
            if k == "kindmerge":
                return {"classes": [{"name": "测试蓝盒", "desc": "",
                                     "meta": {"kind": "盒"},
                                     "groups": self._groups_all(images), "aliases": []}]}
            raise AssertionError(k)
        with _patch_llm(fake):
            res = annotate_v2({"model": "fake", "workers": 2}, frames,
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
            if k == "kindmerge":
                return {"classes": [{"name": "测试蓝盒", "desc": "",
                                     "meta": {"kind": "盒"},
                                     "groups": self._groups_all(images), "aliases": []}]}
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
            annotate_v2({"model": "fake", "workers": 2}, frames,
                        project_root=self.root, auto_add=True, workers=2, progress=prog)
            t.join()
        for done, total in snaps:
            self.assertLessEqual(done, max(1, total), (done, total))

    def test_kind_merge_failure_sends_boxes_to_review(self):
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
            if k == "kindmerge":
                raise RuntimeError("merge down")
            raise AssertionError(k)
        with _patch_llm(fake):
            res = annotate_v2({"model": "fake", "workers": 2}, frames,
                              project_root=self.root, auto_add=True, workers=2)
        self.assertEqual(res["names"], [])
        self.assertEqual(sum(len(v) for v in res["frames"].values()), 0)
        self.assertEqual(res["stats"]["unresolved"], 16)
        reasons = [r for item in res["review"] for r in item["reasons"]]
        self.assertTrue(any("未获模型归类" in r for r in reasons))

    def test_kind_merge_audit_failure_retries_rep_only(self):
        frames = self._make_seq(8, sub="vid_audit")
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
            if k == "kindmerge":
                calls.append(len(images))
                if len(images) > 1:
                    raise RuntimeError("data_inspection_failed inappropriate content")
                return {"classes": [{"name": "测试蓝盒", "desc": "",
                                     "meta": {"kind": "盒"}, "groups": [1],
                                     "aliases": []}]}
            raise AssertionError(k)
        with _patch_llm(fake):
            res = annotate_v2({"model": "fake", "workers": 2}, frames,
                              project_root=self.root, auto_add=True, workers=2,
                              on_log=logs.append)
        self.assertEqual(res["names"], ["测试蓝盒"])
        self.assertTrue(any(n == 1 for n in calls))
        self.assertTrue(any("审核失败" in m for m in logs))

    def test_refine_paper_packaging_moves_box_by_sample_assignment(self):
        from ltcore.llm_v2 import pipeline as pl
        h = np.ones(256, dtype=bool)
        def obs(i, frame, form):
            return {"id": i, "frame": frame, "box": [0.1, 0.1, .15, .3],
                    "confidence": "high", "sharp": 1.0, "hash": h,
                    "meta": {"kind": "包", "material": "牛皮纸", "form": form,
                             "structure": "", "function": "包装"}}
        obs_by_id = {
            1: obs(1, "f1", "扁平矩形"), 2: obs(2, "f2", "扁平矩形"),
            3: obs(3, "f3", "长条圆柱状"), 4: obs(4, "f4", "长条圆柱状"),
            5: obs(5, "f5", "揉皱的片状"),
        }
        entries = [
            {"name": "扁平包", "desc": "", "meta": {"kind": "包", "material": "牛皮纸",
                                                    "form": "扁平矩形", "function": "包装"},
             "members": [1, 2], "cand_members": [[1, 2]]},
            {"name": "长条包", "desc": "", "meta": {"kind": "包", "material": "牛皮纸",
                                                    "form": "长条圆柱状", "function": "包装"},
             "members": [3, 4], "cand_members": [[3, 4]]},
            {"name": "揉皱包", "desc": "", "meta": {"kind": "包", "material": "牛皮纸",
                                                    "form": "揉皱的片状", "function": "包装"},
             "members": [5], "cand_members": [[5]]},
        ]
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            return {"assignments": [{"id": 1, "class": "长条包"},
                                    {"id": 2, "class": "扁平包"},
                                    {"id": 3, "class": "长条包"},
                                    {"id": 4, "class": "长条包"},
                                    {"id": 5, "class": "扁平包"}]}
        new_entries, moved, reviewed = pl._refine_paper_packaging(
            {}, entries, obs_by_id, None, {}, fake, on_log=None, w=1,
            cancel=__import__("threading").Event())
        by_name = {e["name"]: e for e in new_entries}
        self.assertEqual(moved, 2)
        self.assertEqual(reviewed, 0)
        self.assertEqual(by_name["扁平包"]["members"], [2, 5])
        self.assertEqual(sorted(by_name["长条包"]["members"]), [1, 3, 4])
        self.assertNotIn("揉皱包", by_name)  # 移空的纸包类必须删除，不能残留 0 框类名

    def test_rebalance_paper_outliers_moves_visual_mismatch(self):
        from ltcore.llm_v2 import pipeline as pl
        def o(i, frame, x, asp, cl):
            return {"id": i, "frame": frame, "box": [x, 0.0, 0.2 * asp, 0.2], "cluma": cl,
                    "meta": {"material": "牛皮纸"}}
        obs_by_id = {}
        ids = {}
        k = 1
        for name, n, x, asp, cl in (("缓冲包", 5, .12, .50, 60), ("长条纸包", 5, .30, .29, 115),
                                    ("扁平矩形纸包", 5, .55, .47, 160)):
            ids[name] = []
            for j in range(n):
                obs_by_id[k] = o(k, f"f{name}{j}", x, asp, cl + (j % 2) * 4)
                ids[name].append(k); k += 1
        # 深色揉皱袋框被误分进亮色扁平纸包
        obs_by_id[k] = o(k, "fX", .12, .50, 56)
        ids["扁平矩形纸包"].append(k); k += 1
        entries = [
            {"name": "缓冲包", "desc": "", "members": ids["缓冲包"],
             "meta": {"kind": "袋", "material": "牛皮纸", "form": "不规则团状", "function": "缓冲"},
             "cand_members": [ids["缓冲包"]]},
            {"name": "长条纸包", "desc": "", "members": ids["长条纸包"],
             "meta": {"kind": "包", "material": "牛皮纸", "form": "长条圆柱状", "function": "包装"},
             "cand_members": [ids["长条纸包"]]},
            {"name": "扁平矩形纸包", "desc": "", "members": ids["扁平矩形纸包"],
             "meta": {"kind": "包", "material": "牛皮纸", "form": "扁平矩形", "function": "包装"},
             "cand_members": [ids["扁平矩形纸包"]]},
        ]
        out, moved = pl._rebalance_paper_outliers(entries, obs_by_id)
        self.assertEqual(moved, 1)
        by_name = {e["name"]: e for e in out}
        self.assertIn(k - 1, by_name["缓冲包"]["members"])
        self.assertNotIn(k - 1, by_name["扁平矩形纸包"]["members"])

    def test_kind_merge_failure_routes_boxes_to_review(self):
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
            if k == "kindmerge":
                raise RuntimeError("merge down")
            raise AssertionError(k)
        with _patch_llm(fake):
            res = annotate_v2({"model": "fake", "workers": 2}, frames,
                              project_root=self.root, auto_add=True, workers=2,
                              on_log=logs.append)
        self.assertEqual(res["names"], [])
        self.assertEqual(sum(len(v) for v in res["frames"].values()), 0)
        self.assertEqual(res["stats"]["unresolved"], 8)
        self.assertTrue(any("合并调用失败" in m for m in logs))
        reasons = [r for item in res["review"] for r in item["reasons"]]
        self.assertTrue(any("未获模型归类" in r for r in reasons))

    def test_global_merge_merges_cross_kind_duplicate_classes(self):
        frames = self._make_seq(5, sub="vid_gmerge")
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            k = _kind(prompt)
            if k == "detect":
                return {"objects": [
                    {"box": _px(BOX_A), "confidence": "high",
                     "meta": {"kind": "支架", "material": "硬塑料", "form": "长条片状",
                              "structure": "带弧度", "function": "支撑固定"}},
                    {"box": _px(BOX_B), "confidence": "high",
                     "meta": {"kind": "配件", "material": "硬塑料", "form": "长条片状",
                              "structure": "带弧度", "function": "支撑固定"}}]}
            if k == "miss":
                return {"objects": []}
            if k == "kindmerge":
                is_bracket = "同一品类「支架」" in prompt
                return {"classes": [{
                    "name": "弧形支架" if is_bracket else "长条连接件",
                    "desc": "", "meta": {"kind": "支架" if is_bracket else "配件",
                                         "material": "硬塑料", "form": "长条片状",
                                         "structure": "带弧度", "function": "支撑固定"},
                    "groups": [1], "aliases": []}]}
            if k == "classmerge":
                return {"classes": [{
                    "name": "弧形支架", "desc": "白色弧形支架",
                    "meta": {"kind": "支架", "material": "硬塑料", "form": "长条片状",
                             "structure": "带弧度", "function": "支撑固定"},
                    "sources": [1, 2], "aliases": []}]}
            raise AssertionError(k)
        with _patch_llm(fake):
            res = annotate_v2({"model": "fake", "workers": 2}, frames,
                              project_root=self.root, auto_add=True, workers=2)
        self.assertEqual(res["names"], ["弧形支架"])
        self.assertEqual(res["stats"]["global_merge_groups"], 1)
        self.assertEqual(res["stats"]["classes"], 1)
        self.assertEqual(sum(len(v) for v in res["frames"].values()), 10)
        self.assertEqual(res["stats"]["unresolved"], 0)
        self.assertEqual(res["aliases"].get("长条连接件"), "弧形支架")

    def test_tiny_class_goes_review_instead_of_labeled(self):
        frames = self._make_seq(1, sub="vid_tiny")
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            k = _kind(prompt)
            if k == "detect":
                return {"objects": [{"box": _px(BOX_A), "confidence": "high",
                                     "meta": {"kind": "盒"}}]}
            if k == "miss":
                return {"objects": []}
            if k == "kindmerge":
                return {"classes": [{"name": "单件盒", "desc": "",
                                     "meta": {"kind": "盒"},
                                     "groups": [1], "aliases": []}]}
            raise AssertionError(k)
        with _patch_llm(fake):
            res = annotate_v2({"model": "fake", "workers": 2}, frames,
                              project_root=self.root, auto_add=True, workers=2)
        self.assertEqual(res["names"], [])
        self.assertEqual(res["stats"]["tiny_reviewed"], 1)
        self.assertEqual(res["stats"]["tiny_boxes"], 1)
        self.assertEqual(sum(len(v) for v in res["frames"].values()), 0)
        self.assertEqual(res["stats"]["unresolved"], 1)
        item = [r for r in res["review"] if r.get("kind") == "track"][0]
        self.assertTrue(any("小样本类" in x for x in item["reasons"]))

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

    def test_kind_merge_receives_multiple_sample_images(self):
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
            if k == "kindmerge":
                seen.append((len(images), prompt))
                return {"classes": [{"name": "测试蓝盒", "desc": "",
                                     "meta": {"kind": "盒"},
                                     "groups": [1], "aliases": []}]}
            raise AssertionError(k)
        with _patch_llm(fake):
            res = annotate_v2({"model": "fake", "workers": 2}, frames,
                              project_root=self.root, auto_add=True, workers=2)
        self.assertEqual(res["names"], ["测试蓝盒"])
        self.assertTrue(seen)
        self.assertEqual(seen[0][0], 3)
        self.assertIn("样例图=第1~3张", seen[0][1])
        self.assertIn("主要判断依据", seen[0][1])

    def test_cancel_raises_and_writes_nothing(self):
        frames = self._make_seq(3, sub="vid_cancel")
        cancel = __import__("threading").Event()
        cancel.set()
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            return {"objects": []}
        with _patch_llm(fake):
            with self.assertRaises(llm_v2._Cancelled):
                annotate_v2({"model": "fake", "workers": 2}, frames,
                            project_root=self.root, cancel=cancel)


if __name__ == "__main__":
    unittest.main(verbosity=2)
