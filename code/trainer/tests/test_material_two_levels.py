"""两级物料分类、旧项目升级和界面回归。"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ltcore import llm_v2
from ltcore.db import Database, ProjectStore
from ltcore.media import read_material_entries, write_material_template
from trainer_ui.mixins.material_tree_mixin import MaterialTreeMixin


class TestMaterialTwoLevels(unittest.TestCase):
    def test_prompts_use_single_kind_with_flat_vocabulary(self):
        prompts = (llm_v2.DETECT_PROMPT, llm_v2.DETECT_MISS_PROMPT, llm_v2.TRACK_NAME_PROMPT,
                   llm_v2.KIND_GROUP_MERGE_PROMPT,
                   llm_v2.build_detect_prompt(kinds=["机械部件-传动件-轴承"]))
        for prompt in prompts:
            self.assertIn("单个品类词", prompt)
            for old in ("大类-中类", "三级路径", "四级命名", "机械部件-传动件-轴承"):
                self.assertNotIn(old, prompt)
        self.assertIn("轴承", prompts[-1])

    def test_previous_paths_collapse_without_merging_materials(self):
        words = ["机械部件-传动件-轴承", "配套件-标准件-轴承", "轴承"]
        names = ["深沟球轴承", "G276B6209-2RS"]
        meta = {name: {"kind": kind} for name, kind in zip(names, words)}
        self.assertEqual(llm_v2.effective_kind_vocab(words).count("轴承"), 1)
        self.assertEqual(llm_v2.build_hierarchy(names, meta, words)["groups"], {"轴承": names})
        self.assertEqual(llm_v2.normalize_kind("机械部件-传动件-其他"), "")
        app = Mock(classes=names, material_metas=meta, counts=[10, 5], sel_class=-1, _cls_drag=None)
        app.project_store.kind_vocab.return_value = words
        app.class_tree.get_children.return_value = []
        app._tree_sel_indices.return_value = []
        MaterialTreeMixin._refresh_classes(app)
        nodes = app.class_tree.insert.call_args_list
        self.assertEqual([x.kwargs["iid"] for x in nodes], ["kind:轴承", "0", "1"])
        self.assertEqual([x.args[0] for x in nodes], ["", "kind:轴承", "kind:轴承"])
        self.assertEqual(nodes[0].kwargs["text"], "品类：轴承（2）")

    def test_sheet_and_json_use_explicit_kind_then_minor(self):
        with tempfile.TemporaryDirectory() as td:
            csv = Path(td) / "a.csv"
            csv.write_text("物料,品类,大类,中类,小类\n甲,工具,机械部件,传动件,轴承\n"
                           "乙,,机械部件,传动件,轴承\n丙,,机械部件,传动件,\n", "utf-8-sig")
            self.assertEqual(read_material_entries(csv), [
                ("甲", "", {"kind": "工具"}), ("乙", "", {"kind": "轴承"}), ("丙", "", {})])
            f = Path(td) / "b.json"
            f.write_text(json.dumps([{"name": "X-22-01", "大类": "机械件", "小类": "油封"},
                                     {"name": "乙", "meta": {"kind": "机械件-传动件-轴承"}}]), "utf8")
            self.assertEqual(read_material_entries(f), [
                ("X-22-01", "", {"kind": "油封"}), ("乙", "", {"kind": "轴承"})])
            xlsx = write_material_template(Path(td) / "m.xlsx", ["X-22-01"], {},
                                           {"X-22-01": {"kind": "机械件-密封件-油封"}})
            self.assertEqual(read_material_entries(xlsx), [("X-22-01", "", {"kind": "油封"})])

    def test_upgrade_preserves_indexes_and_snapshot_with_colliding_kinds(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "test.db"
            db = Database(path)
            store = ProjectStore(db)
            store.register("p")
            words = ["机械部件-传动件-轴承", "配套件-标准件-轴承"]
            names = ["深沟球轴承", "G276B6209-2RS"]
            meta = {n: {"kind": w, "material": "金属"} for n, w in zip(names, words)}
            state = {"v2": True, "names": names, "meta": meta, "kinds": words, "kinds_new": words,
                     "hierarchy": {"groups": dict(zip(words, [[n] for n in names])),
                                   "parent": dict(zip(names, words)), "ungrouped": []},
                     "dictionary": [{"name": names[0], "definition": words[0] + "；金属"}],
                     "frames": {"a.jpg": [[names[0], .2, .1, .4, .3]]}}
            store.set_app_state("v2_state_p", json.dumps(state, ensure_ascii=False))
            vid = store.version_create("p", "旧版本", "", [(names[0], "")], {}, 0, 0)
            with db.transaction() as conn:
                for i, (name, word) in enumerate(zip(names, words)):
                    conn.execute("INSERT INTO project_materials(project_id,position,name,kind,material) "
                                 "VALUES('p',?,?,?,'金属')", (i, name, word))
                    conn.execute("INSERT INTO project_kind_vocab VALUES('p',?)", (word,))
                conn.execute("UPDATE project_version_classes SET meta=? WHERE version_id=?",
                             (json.dumps(meta[names[0]]), vid))
                conn.execute("PRAGMA user_version=26")
            db.close()
            for _ in range(2):
                db = Database(path)
                store = ProjectStore(db)
                self.assertEqual([m["name"] for m in store.get_materials("p")], names)
                self.assertEqual([m["meta"]["kind"] for m in store.get_materials("p")], ["轴承"] * 2)
                self.assertEqual(store.kind_vocab("p"), ["轴承"])
                new = json.loads(store.get_app_state("v2_state_p"))
                self.assertEqual(new["hierarchy"]["groups"], {"轴承": names})
                self.assertEqual(new["kinds"], ["轴承"])
                self.assertEqual(new["dictionary"][0]["definition"], "轴承；金属")
                self.assertEqual(new["frames"], state["frames"])
                self.assertEqual(store.version_get("p", vid)["metas"][names[0]]["kind"], "轴承")
                self.assertEqual(json.loads(db.query_one("SELECT meta FROM project_version_classes")[0]),
                                 meta[names[0]])
                db.close()
