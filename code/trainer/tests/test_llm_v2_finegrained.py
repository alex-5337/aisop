# -*- coding: utf-8 -*-
r"""llm_v2 细粒度物料回归：手性左/右、标签/标识承载内容、多视图三维形状推理、
归并否决与小样本豁免（客户细粒度分类约定）。"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

_TRAINER = Path(__file__).resolve().parent.parent  # code/trainer
if str(_TRAINER) not in sys.path:
    sys.path.insert(0, str(_TRAINER))

from ltcore import llm_v2  # noqa: E402
from ltcore.llm_v2 import (  # noqa: E402
    annotate_v2, consistency, diffusion, entity, globalmerge,
)
from v2_fixtures import BOX_A, BOX_B, _kind, _make_image, _patch_llm  # noqa: E402


def _px(box):
    x, y, w, h = box
    return [int(round(x * 1000)), int(round(y * 1000)),
            int(round((x + w) * 1000)), int(round((y + h) * 1000))]


class TestFineGrainedHelpers(unittest.TestCase):
    def test_handedness_of_left_right_none(self):
        self.assertEqual(llm_v2.handedness_of("左向弧形支架"), "left")
        self.assertEqual(llm_v2.handedness_of("右向弧形支架"), "right")
        self.assertEqual(llm_v2.handedness_of("弧形支架", {"structure": "左向手性"}), "left")
        self.assertEqual(llm_v2.handedness_of("白色弧形支架"), "")

    def test_label_content_of_labels_and_markers(self):
        self.assertEqual(llm_v2.label_content_of("U字母标签"), "U")
        self.assertEqual(llm_v2.label_content_of("YY字母标签"), "YY")
        self.assertEqual(llm_v2.label_content_of("3数字标签"), "3")
        self.assertEqual(llm_v2.label_content_of("二维码标签"), "二维码")
        self.assertEqual(llm_v2.label_content_of("条码标签"), "条码")
        self.assertEqual(llm_v2.label_content_of("叉号标签"), "叉号")
        # 物料表面标识同样按承载内容区分
        self.assertEqual(llm_v2.label_content_of("带U标识弧形支架"), "U")
        self.assertEqual(llm_v2.label_content_of("带R标塑料支架"), "R")
        self.assertEqual(llm_v2.label_content_of("弧形支架", {"structure": "表面带Y标识"}), "Y")
        # 形状词/无标识不触发
        self.assertEqual(llm_v2.label_content_of("U型支架"), "")
        self.assertEqual(llm_v2.label_content_of("白色弧形支架"), "")


class TestFineGrainedWiring(unittest.TestCase):
    def test_prompts_carry_chirality_label_and_3d_rules(self):
        for p in (llm_v2.TRACK_NAME_PROMPT, llm_v2.CLASS_MERGE_PROMPT):
            self.assertIn("手性", p)
            self.assertIn("三维", p)
            self.assertIn("承载内容", p)
        self.assertIn("承载内容", llm_v2.RECHECK_BOX_PROMPT)
        self.assertIn("左向/右向", llm_v2.DETECT_PROMPT)
        self.assertIn("软包装物", llm_v2.TRACK_NAME_PROMPT)
        self.assertIn("软包装物", llm_v2.KIND_GROUP_MERGE_PROMPT)

    def test_validate_accepts_chiral_and_label_names(self):
        issues = llm_v2.validate_ontology(
            ["左向弧形支架", "U字母标签"], {},
            {"左向弧形支架": {"kind": "支架", "structure": "左向手性"},
             "U字母标签": {"kind": "标签", "structure": "承载U字母"}},
            baseline=[])
        self.assertEqual(issues, [])


class TestMergeVeto(unittest.TestCase):
    def _entry(self, name, structure=""):
        return {"name": name, "desc": "", "members": [],
                "meta": {"kind": "支架", "material": "硬塑料",
                         "form": "长条片状", "structure": structure}}

    def test_mirror_pair_vetoed(self):
        a = self._entry("左向弧形支架", "左向手性")
        b = self._entry("右向弧形支架", "右向手性")
        self.assertTrue(globalmerge._class_essence_conflict([a, b], {}))

    def test_different_marker_vetoed(self):
        a = self._entry("带U标识弧形支架")
        b = self._entry("带Y标识弧形支架")
        self.assertTrue(globalmerge._class_essence_conflict([a, b], {}))

    def test_same_marker_not_vetoed(self):
        a = self._entry("带U标识弧形支架")
        b = self._entry("带U标识弧形支架")
        self.assertFalse(globalmerge._class_essence_conflict([a, b], {}))

    def test_package_label_difference_not_vetoed(self):
        pkg = {"kind": "包", "material": "22 造纸和纸制品|牛皮纸",
               "form": "细长条状扁平包裹", "structure": "胶带封口，贴77数字标签",
               "function": "包裹保护内部物品"}
        a = {"name": "77标签包裹", "desc": "", "members": [], "meta": dict(pkg)}
        b = {"name": "带77标识包", "desc": "", "members": [], "meta": dict(pkg)}
        c = {"name": "X标签包裹", "desc": "", "members": [], "meta": dict(pkg)}
        d = {"name": "叉号标签包裹", "desc": "", "members": [], "meta": dict(pkg)}
        self.assertFalse(llm_v2.fine_grained_conflict(a["name"], a["meta"], b["name"], b["meta"]))
        self.assertFalse(llm_v2.fine_grained_conflict(a["name"], a["meta"], c["name"], c["meta"]))
        self.assertFalse(globalmerge._lenient_conflict([a, c, d], {}))
        self.assertFalse(globalmerge._class_essence_conflict([a, c, d], {}))

    def test_package_different_shape_or_material_still_vetoed(self):
        long_pkg = {"name": "长条纸包", "desc": "", "members": [],
                    "meta": {"kind": "包", "material": "22 造纸和纸制品|牛皮纸",
                             "form": "长条圆柱状", "structure": "胶带封口",
                             "function": "包裹保护内部物品"}}
        flat_pkg = {"name": "扁平纸包", "desc": "", "members": [],
                    "meta": {"kind": "包", "material": "22 造纸和纸制品|牛皮纸",
                             "form": "扁平长方体包裹", "structure": "胶带封口",
                             "function": "包裹保护内部物品"}}
        foam_pkg = {"name": "泡沫包装", "desc": "", "members": [],
                    "meta": {"kind": "包", "material": "29 橡胶和塑料制品|泡沫",
                             "form": "长条圆柱状", "structure": "珍珠棉卷包",
                             "function": "包裹保护内部物品"}}
        self.assertTrue(globalmerge._lenient_conflict([long_pkg, flat_pkg], {}))
        self.assertTrue(globalmerge._lenient_conflict([long_pkg, foam_pkg], {}))
        same_shape = dict(long_pkg, name="77标签包裹")
        self.assertFalse(globalmerge._lenient_conflict([long_pkg, same_shape], {}))

    def test_same_content_same_material_view_invariant(self):
        # 同承载内容+同材质：视角/旋转形态差异不否决（治一物多名）
        a = self._entry("带U标识弧形支架")
        b = {"name": "带U标识塑料配件", "desc": "", "members": [],
             "meta": {"kind": "支架", "material": "硬塑料",
                      "form": "扁平板状", "structure": "表面带U标识"}}
        self.assertFalse(globalmerge._class_essence_conflict([a, b], {}))
        # 不同内容即使同材质仍否决
        c = dict(b, name="带Y标识塑料配件", structure="表面带Y标识")
        self.assertTrue(globalmerge._class_essence_conflict([a, c], {}))

    def test_merge_inherits_content_blocks_launder(self):
        # 有内容→无内容 合并后中间类必须携带内容，阻断再并入另一内容的 launder
        plain = {"name": "块状连接配件", "meta": {}, "members": [1, 2]}
        r = {"name": "带R标识块状连接配件",
             "meta": {"structure": "表面带R标识"}, "members": [3]}
        s = self._entry("S标识块状连接配件", "表面带S标识")
        globalmerge._absorb_entry(plain, r)
        self.assertEqual(plain["name"], "带R标识块状连接配件")
        self.assertTrue(globalmerge._class_essence_conflict([plain, s], {}))
        plain2 = {"name": "块状连接配件", "meta": {}, "members": [1, 2]}
        r2 = {"name": "带R标识块状连接配件",
              "meta": {"structure": "表面带R标识"}, "members": [3]}
        globalmerge._merge_entries(plain2, r2)
        self.assertEqual(plain2["name"], "带R标识块状连接配件")


class TestFineGrainedEndToEnd(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="llmv2_fg_", ignore_cleanup_errors=True)
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _make_seq(self, n):
        return [_make_image(self.root / "images" / "video" / "vid1" / ("f%03d.png" % i),
                            seed=i, size=400) for i in range(n)]

    def test_mirror_tracks_keep_two_classes(self):
        frames = self._make_seq(2)

        def fake(cfg, prompt, images, timeout=120, temperature=None):
            k = _kind(prompt)
            if k == "detect":
                return {"objects": [
                    {"box": _px(BOX_A), "confidence": "high",
                     "meta": {"kind": "支架", "material": "硬塑料", "form": "长条片状",
                              "structure": "左向手性"}},
                    {"box": _px(BOX_B), "confidence": "high",
                     "meta": {"kind": "支架", "material": "硬塑料", "form": "长条片状",
                              "structure": "右向手性"}}]}
            if k == "miss":
                return {"objects": []}
            if k == "trackname":
                left = "structure=左向" in prompt
                return {"usable": True,
                        "name": "左向弧形支架" if left else "右向弧形支架",
                        "desc": "", "meta": {"kind": "支架", "material": "硬塑料",
                                             "form": "长条片状",
                                             "structure": "左向手性" if left else "右向手性"},
                        "aliases": []}
            raise AssertionError(k)
        with _patch_llm(fake):
            res = annotate_v2({"model": "fake", "workers": 2, "annotate_mode": "track"}, frames,
                              project_root=self.root, auto_add=True, workers=2)
        # 镜像手性件即使同材质同形态、样本少也保持两类（sorted 按码位：右<左）
        self.assertEqual(sorted(res["names"]), ["右向弧形支架", "左向弧形支架"])
        self.assertEqual(res["stats"]["unresolved"], 0)

    def test_tiny_label_class_auto_created(self):
        frames = self._make_seq(2)

        def fake(cfg, prompt, images, timeout=120, temperature=None):
            k = _kind(prompt)
            if k == "detect":
                return {"objects": [
                    {"box": _px(BOX_A), "confidence": "high",
                     "meta": {"kind": "标签", "structure": "承载U字母"}}]}
            if k == "miss":
                return {"objects": []}
            if k == "trackname":
                return {"usable": True, "name": "U字母标签", "desc": "",
                        "meta": {"kind": "标签", "structure": "承载U字母"},
                        "aliases": []}
            raise AssertionError(k)
        with _patch_llm(fake):
            res = annotate_v2({"model": "fake", "workers": 2, "annotate_mode": "track"}, frames,
                              project_root=self.root, auto_add=True, workers=2)
        # 标签类豁免小样本复核：2框/2帧也自动建类
        self.assertEqual(res["names"], ["U字母标签"])
        self.assertEqual(res["stats"]["unresolved"], 0)

    def test_package_label_tracks_merge_into_one_parcel_class(self):
        frames = self._make_seq(2)

        def fake(cfg, prompt, images, timeout=120, temperature=None):
            k = _kind(prompt)
            if k == "detect":
                return {"objects": [
                    {"box": _px(BOX_A), "confidence": "high",
                     "meta": {"kind": "包", "material": "22 造纸和纸制品|牛皮纸",
                              "form": "细长条状扁平包裹", "structure": "贴77数字标签",
                              "function": "包裹保护内部物品"}},
                    {"box": _px(BOX_B), "confidence": "high",
                     "meta": {"kind": "包", "material": "22 造纸和纸制品|牛皮纸",
                              "form": "细长条状扁平包裹", "structure": "贴圆形77标签",
                              "function": "包裹保护内部物品"}}]}
            if k == "miss":
                return {"objects": []}
            if k == "trackname":
                round_style = "圆形" in prompt
                return {"usable": True,
                        "name": "带77标识包" if round_style else "77标签包裹",
                        "desc": "", "meta": {"kind": "包",
                                             "material": "22 造纸和纸制品|牛皮纸",
                                             "form": "细长条状扁平包裹",
                                             "structure": "贴77数字标签",
                                             "function": "包裹保护内部物品"},
                        "aliases": []}
            raise AssertionError(k)
        with _patch_llm(fake):
            res = annotate_v2({"model": "fake", "workers": 2, "annotate_mode": "track"}, frames,
                              project_root=self.root, auto_add=True, workers=2)
        self.assertEqual(res["names"], ["包裹"])
        self.assertEqual(sum(len(v) for v in res["frames"].values()), 4)
        self.assertEqual(res["stats"]["unresolved"], 0)
        # 同类轨迹按类聚合为一条轨迹展示，不再按命名候选组拆成多条
        self.assertEqual(len(res["tracks"]), 1)
        self.assertEqual(res["tracks"][0]["class"], "包裹")
        self.assertEqual(len(res["tracks"][0]["members"]), 4)

    def test_different_marker_tracks_keep_two_classes(self):
        frames = self._make_seq(2)

        def fake(cfg, prompt, images, timeout=120, temperature=None):
            k = _kind(prompt)
            if k == "detect":
                return {"objects": [
                    {"box": _px(BOX_A), "confidence": "high",
                     "meta": {"kind": "支架", "material": "硬塑料", "form": "长条片状",
                              "structure": "表面带U标识"}},
                    {"box": _px(BOX_B), "confidence": "high",
                     "meta": {"kind": "支架", "material": "硬塑料", "form": "长条片状",
                              "structure": "表面带Y标识"}}]}
            if k == "miss":
                return {"objects": []}
            if k == "trackname":
                u = "structure=表面带U标识" in prompt
                return {"usable": True,
                        "name": "带U标识弧形支架" if u else "带Y标识弧形支架",
                        "desc": "", "meta": {"kind": "支架", "material": "硬塑料",
                                             "form": "长条片状",
                                             "structure": "表面带U标识" if u else "表面带Y标识"},
                        "aliases": []}
            raise AssertionError(k)
        with _patch_llm(fake):
            res = annotate_v2({"model": "fake", "workers": 2, "annotate_mode": "track"}, frames,
                              project_root=self.root, auto_add=True, workers=2)
        self.assertEqual(sorted(res["names"]), ["带U标识弧形支架", "带Y标识弧形支架"])
        self.assertEqual(res["stats"]["unresolved"], 0)


class TestVetoPaths(unittest.TestCase):
    """扩散/原型/实例一致性/视觉校正四条重分配路径都不得跨过细粒度否决。"""

    def test_conflict_helper_semantics(self):
        self.assertTrue(llm_v2.fine_grained_conflict(
            "左向弧形支架", {}, "右向弧形支架", {}))
        self.assertTrue(llm_v2.fine_grained_conflict(
            "带U标识弧形支架", {}, "带Y标识弧形支架", {}))
        # 未判定一侧可并入已判定类（保覆盖率）
        self.assertFalse(llm_v2.fine_grained_conflict(
            "带U标识弧形支架", {}, "弧形支架", {}))
        self.assertFalse(llm_v2.fine_grained_conflict(
            "左向弧形支架", {}, "弧形支架", {}))
        self.assertFalse(llm_v2.fine_grained_conflict(
            "带U标识弧形支架", {}, "带U标识弧形支架", {}))
        self.assertFalse(llm_v2.fine_grained_conflict(
            "弧形支架", {}, "弧形支撑配件", {}))

    def test_diffusion_compatible_vetoes_content(self):
        a = {"name": "带U标识弧形支架", "material": "硬塑料",
             "form": "长条片状", "structure": "表面带U标识", "function": "支撑"}
        b = dict(a, name="带Y标识弧形支架", structure="表面带Y标识")
        self.assertFalse(diffusion._entries_compatible(a, b))
        self.assertTrue(diffusion._entries_compatible(a, dict(a)))

    def test_entity_minority_content_conflict_goes_review(self):
        entries = [
            {"name": "带U标识弧形支架", "members": [1], "meta": {}},
            {"name": "带Y标识弧形支架", "members": [2, 3, 4], "meta": {}}]
        obs = {i: {"box": [0.1, 0.1, 0.2, 0.2], "frame": "f%d" % i}
               for i in range(1, 5)}
        _out, reassigned, reviewed = entity._correct_instance_consistency(
            entries, obs, instances=[[1, 2, 3, 4]])
        self.assertEqual((reassigned, reviewed), (0, 1))
        self.assertTrue(any("人工确认" in r for r in obs[1].get("review", [])))

    def test_entity_plain_minority_still_merges(self):
        entries = [
            {"name": "弧形支撑配件", "members": [1], "meta": {}},
            {"name": "弧形支架", "members": [2, 3, 4], "meta": {}}]
        obs = {i: {"box": [0.1, 0.1, 0.2, 0.2], "frame": "f%d" % i}
               for i in range(1, 5)}
        _out, reassigned, reviewed = entity._correct_instance_consistency(
            entries, obs, instances=[[1, 2, 3, 4]])
        self.assertEqual((reassigned, reviewed), (1, 0))

    def test_prototype_content_conflict_not_moved(self):
        entries = [
            {"name": "带U标识弧形支架", "members": [1, 2], "meta": {}},
            {"name": "带Y标识弧形支架", "members": [3, 4], "meta": {}}]
        obs = {1: {"emb": [0, 1]}, 2: {"emb": [1, 0]},
               3: {"emb": [0, 1]}, 4: {"emb": [0, 1]}}
        out, moved, flagged, _reb = consistency._appearance_consistency(entries, obs)
        self.assertEqual(moved, 0)
        self.assertEqual(flagged, 1)
        # 不得并入 Y 类；离群框转人工复核（既有复核语义）
        self.assertNotIn(1, out[1]["members"])
        self.assertTrue(any("人工确认" in r for r in obs[1].get("review", [])))

    def test_rebalance_content_conflict_not_moved(self):
        box = [0.1, 0.1, 0.2, 0.2]
        entries = [
            {"name": "带U标识弧形支架", "members": [1, 2, 5],
             "meta": {"kind": "支架", "material": "硬塑料", "function": "支撑"}},
            {"name": "带Y标识弧形支架", "members": [3, 4],
             "meta": {"kind": "支架", "material": "硬塑料", "function": "支撑"}}]
        obs = {1: {"box": box, "cluma": 200}, 2: {"box": box, "cluma": 100},
               5: {"box": box, "cluma": 100}, 3: {"box": box, "cluma": 200},
               4: {"box": box, "cluma": 200}}
        _out, _moved, _flag, moved = consistency._appearance_consistency(entries, obs)
        self.assertEqual(moved, 0)
        # 对照：无内容差异的同类离群场景应正常移动
        entries2 = [dict(e, name=n)
                    for e, n in zip(entries, ["弧形支架", "弧形支撑配件"])]
        _out2, _moved2, _flag2, moved2 = consistency._appearance_consistency(entries2, obs)
        self.assertEqual(moved2, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
