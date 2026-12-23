# -*- coding: utf-8 -*-
r"""llm_v2 通用易混类复判测试：逐框复核、视觉一致性校正与易混组圈定。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

_TRAINER = Path(__file__).resolve().parent.parent  # code/trainer
if str(_TRAINER) not in sys.path:
    sys.path.insert(0, str(_TRAINER))

from ltcore import llm_v2  # noqa: E402
from ltcore.llm_v2 import annotate_v2  # noqa: E402
from ltcore.llm_v2 import recheck as rc  # noqa: E402
from v2_fixtures import BOX_A, BOX_B, _kind, _make_image, _patch_llm  # noqa: E402


def _px(box):
    x, y, w, h = box
    return [int(round(x * 1000)), int(round(y * 1000)),
            int(round((x + w) * 1000)), int(round((y + h) * 1000))]


class TestRefineConfusableClasses(unittest.TestCase):
    def test_refine_confusable_classes_moves_box_by_sample_assignment(self):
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
        seen = []
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            seen.append(prompt)
            return {"assignments": [{"id": 1, "class": "长条包"},
                                    {"id": 2, "class": "扁平包"},
                                    {"id": 3, "class": "长条包"},
                                    {"id": 4, "class": "长条包"},
                                    {"id": 5, "class": "扁平包"}]}
        new_entries, moved, reviewed = rc._refine_confusable_classes(
            {}, entries, obs_by_id, None, {}, fake, on_log=None, w=1,
            cancel=__import__("threading").Event())
        by_name = {e["name"]: e for e in new_entries}
        self.assertEqual(moved, 2)
        self.assertEqual(reviewed, 0)
        self.assertEqual(by_name["扁平包"]["members"], [2, 5])
        self.assertEqual(sorted(by_name["长条包"]["members"]), [1, 3, 4])
        self.assertNotIn("揉皱包", by_name)
        # 提示词由实际类别名动态生成，不再写死任何场景专用词
        self.assertTrue(seen)
        for name in ("扁平包", "长条包", "揉皱包"):
            self.assertIn(name, seen[0])
        self.assertNotIn("纸包", seen[0])

    def test_refine_confusable_classes_generic_non_paper_group(self):
        h = np.ones(256, dtype=bool)
        def obs(i, frame, box, mat):
            return {"id": i, "frame": frame, "box": box, "confidence": "high",
                    "sharp": 1.0, "hash": h, "cluma": None,
                    "meta": {"kind": "支架", "material": mat, "form": "",
                             "function": "支撑固定"}}
        obs_by_id = {
            1: obs(1, "f1", [0.1, 0.1, 0.1, 0.3], "硬塑料"),
            2: obs(2, "f2", [0.1, 0.1, 0.1, 0.3], "硬塑料"),
            3: obs(3, "f3", [0.3, 0.1, 0.2, 0.1], "硬塑料"),
            4: obs(4, "f4", [0.3, 0.1, 0.2, 0.1], "硬塑料"),
        }
        entries = [
            {"name": "立式支架", "desc": "", "meta": {"kind": "支架", "material": "硬塑料",
                                                      "form": "竖条", "function": "支撑固定"},
             "members": [1, 2], "cand_members": [[1, 2]]},
            {"name": "卧式支架", "desc": "", "meta": {"kind": "支架", "material": "硬塑料",
                                                      "form": "横条", "function": "支撑固定"},
             "members": [3, 4], "cand_members": [[3, 4]]},
        ]
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            return {"assignments": [{"id": 1, "class": "卧式支架"},
                                    {"id": 2, "class": "立式支架"},
                                    {"id": 3, "class": "卧式支架"},
                                    {"id": 4, "class": "立式支架"}]}
        new_entries, moved, reviewed = rc._refine_confusable_classes(
            {}, entries, obs_by_id, None, {}, fake, on_log=None, w=1,
            cancel=__import__("threading").Event())
        # 立式/卧式长宽比 0.33 vs 2.0 相差超过硬校验上限，模型跨类建议被拒，框保持原类
        self.assertEqual(moved, 0)
        self.assertEqual(reviewed, 0)
        by_name = {e["name"]: e for e in new_entries}
        self.assertEqual(by_name["立式支架"]["members"], [1, 2])
        self.assertEqual(by_name["卧式支架"]["members"], [3, 4])

    def test_refine_unconfirmed_box_goes_review_with_generic_reason(self):
        h = np.ones(256, dtype=bool)
        obs_by_id = {
            1: {"id": 1, "frame": "f1", "box": [0.1, 0.1, 0.1, 0.2], "hash": h,
                "review": [], "meta": {"material": "硬塑料"}},
            2: {"id": 2, "frame": "f2", "box": [0.1, 0.1, 0.1, 0.2], "hash": h,
                "review": [], "meta": {"material": "硬塑料"}},
            3: {"id": 3, "frame": "f3", "box": [0.6, 0.6, 0.1, 0.2], "hash": h,
                "review": [], "meta": {"material": "硬塑料"}},
        }
        entries = [
            {"name": "方盒", "desc": "", "meta": {"kind": "盒", "material": "硬塑料",
                                                  "form": "方形", "function": "容纳"},
             "members": [1, 2], "cand_members": [[1, 2]]},
            {"name": "圆盒", "desc": "", "meta": {"kind": "盒", "material": "硬塑料",
                                                  "form": "圆形", "function": "容纳"},
             "members": [3], "cand_members": [[3]]},
        ]
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            return {"assignments": [{"id": 1, "class": "待复核"},
                                    {"id": 2, "class": "方盒"},
                                    {"id": 3, "class": "圆盒"}]}
        new_entries, moved, reviewed = rc._refine_confusable_classes(
            {}, entries, obs_by_id, None, {}, fake, on_log=None, w=1,
            cancel=__import__("threading").Event())
        self.assertEqual(moved, 0)
        self.assertEqual(reviewed, 1)
        self.assertIn("样例图逐框复核无法确认类别，待复核", obs_by_id[1]["review"])
        by_name = {e["name"]: e for e in new_entries}
        self.assertEqual(by_name["方盒"]["members"], [2])
        self.assertEqual(by_name["圆盒"]["members"], [3])


def test_refine_confusable_groups_run_in_parallel(self):
        import threading
        import time
        h = np.ones(256, dtype=bool)

        def mk(i, mat, kind, func):
            return {"id": i, "frame": "f%d" % i, "box": [0.1, 0.1, 0.15, 0.3],
                    "confidence": "high", "sharp": 1.0, "hash": h, "cluma": None,
                    "review": [], "meta": {"kind": kind, "material": mat,
                                           "form": "", "function": func}}

        obs_by_id = {
            1: mk(1, "牛皮纸", "包", "包装"), 2: mk(2, "牛皮纸", "包", "包装"),
            3: mk(3, "硬塑料", "盒", "容纳"), 4: mk(4, "硬塑料", "盒", "容纳"),
        }
        entries = [
            {"name": "大纸袋", "desc": "",
             "meta": {"kind": "包", "material": "牛皮纸", "form": "", "function": "包装"},
             "members": [1], "cand_members": [[1]]},
            {"name": "小纸袋", "desc": "",
             "meta": {"kind": "包", "material": "牛皮纸", "form": "", "function": "包装"},
             "members": [2], "cand_members": [[2]]},
            {"name": "圆塑料盒", "desc": "",
             "meta": {"kind": "盒", "material": "硬塑料", "form": "", "function": "容纳"},
             "members": [3], "cand_members": [[3]]},
            {"name": "方塑料盒", "desc": "",
             "meta": {"kind": "盒", "material": "硬塑料", "form": "", "function": "容纳"},
             "members": [4], "cand_members": [[4]]},
        ]
        lock = threading.Lock()
        state = {"active": 0, "max": 0}

        def fake(cfg, prompt, images, timeout=120, temperature=None):
            with lock:
                state["active"] += 1
                state["max"] = max(state["max"], state["active"])
            time.sleep(0.1)
            with lock:
                state["active"] -= 1
            if "纸袋" in prompt:
                return {"assignments": [{"id": 1, "class": "小纸袋"},
                                        {"id": 2, "class": "大纸袋"}]}
            return {"assignments": [{"id": 1, "class": "方塑料盒"},
                                    {"id": 2, "class": "圆塑料盒"}]}

        out, moved, reviewed = rc._refine_confusable_classes(
            {}, entries, obs_by_id, None, {}, fake, w=4,
            cancel=threading.Event())
        self.assertEqual((moved, reviewed), (4, 0))
        # 两个易混组的两批请求必须同时在跑（旧实现按组串行，max 只会是 1）
        self.assertGreaterEqual(state["max"], 2)
        by_name = {e["name"]: e for e in out}
        self.assertEqual(by_name["大纸袋"]["members"], [2])
        self.assertEqual(by_name["小纸袋"]["members"], [1])
        self.assertEqual(by_name["圆塑料盒"]["members"], [4])
        self.assertEqual(by_name["方塑料盒"]["members"], [3])


class TestRebalanceVisualOutliers(unittest.TestCase):
    def test_rebalance_visual_outliers_moves_visual_mismatch(self):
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
        out, moved = rc._rebalance_visual_outliers(entries, obs_by_id)
        self.assertEqual(moved, 1)
        by_name = {e["name"]: e for e in out}
        self.assertIn(k - 1, by_name["缓冲包"]["members"])
        self.assertNotIn(k - 1, by_name["扁平矩形纸包"]["members"])

    def test_confusable_groups_skip_unrelated_kinds(self):
        obs_by_id = {i: {"meta": {"material": "硬塑料"}} for i in range(1, 5)}
        entries = [
            {"name": "塑料支架", "members": [1], "meta": {"kind": "支架", "material": "硬塑料",
                                                          "form": "长条", "function": "支撑固定"}},
            {"name": "塑料外壳", "members": [2], "meta": {"kind": "盒", "material": "硬塑料",
                                                          "form": "方形", "function": "容纳"}},
            {"name": "金属支架", "members": [3], "meta": {"kind": "支架", "material": "金属",
                                                          "form": "长条", "function": "支撑固定"}},
        ]
        groups = rc._confusable_groups(entries, obs_by_id)
        self.assertEqual(groups, [])

    def test_recheck_prompt_signature_changes_with_prompt(self):
        self.assertIn("易混类别", llm_v2.prompts.RECHECK_BOX_PROMPT)
        sig = llm_v2.pipeline_signature_v2({"model": "fake"})
        self.assertEqual(len(sig), 16)


class TestRecheckEndToEnd(unittest.TestCase):
    def test_annotate_v2_invokes_generic_recheck_for_confusable_classes(self):
        import tempfile
        tmp = tempfile.TemporaryDirectory(prefix="llmv2_recheck_", ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        frames = [_make_image(root / "images" / "video" / "vid" / ("f%03d.png" % i),
                              seed=0, size=400) for i in range(8)]
        prompts = []
        def fake(cfg, prompt, images, timeout=120, temperature=None):
            k = _kind(prompt)
            prompts.append(k)
            if k == "detect":
                return {"objects": [
                    {"box": _px(BOX_A), "confidence": "high",
                     "meta": {"kind": "包", "material": "牛皮纸", "form": "扁平矩形",
                              "function": "包装"}},
                    {"box": _px(BOX_B), "confidence": "high",
                     "meta": {"kind": "包", "material": "牛皮纸", "form": "长条圆柱状",
                              "function": "包装"}}]}
            if k == "miss":
                return {"objects": []}
            if k == "kindmerge":
                return {"classes": [
                    {"name": "扁平包", "desc": "", "meta": {"kind": "包", "material": "牛皮纸",
                                                            "form": "扁平矩形", "function": "包装"},
                     "groups": [1], "aliases": []},
                    {"name": "长条包", "desc": "", "meta": {"kind": "包", "material": "牛皮纸",
                                                            "form": "长条圆柱状", "function": "包装"},
                     "groups": [2], "aliases": []}]}
            if k == "recheck":
                # 空结果：全部框保留原类别，覆盖复判调用链而不改类
                return {"assignments": []}
            raise AssertionError(k)
        with _patch_llm(fake):
            res = annotate_v2({"model": "fake", "workers": 2}, frames,
                              project_root=root, auto_add=True, workers=2)
        self.assertIn("recheck", prompts)
        self.assertEqual(sorted(res["names"]), ["扁平包", "长条包"])
        self.assertEqual(res["stats"]["recheck_reassigned"], 0)
        self.assertIn("recheck_reviewed", res["stats"])


if __name__ == "__main__":
    unittest.main(verbosity=2)