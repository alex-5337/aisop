"""项目标注版本创建、恢复与导出 Mixin。"""

import json
import shutil
import tempfile

from pathlib import Path
from ..media import label_path, scan_project_images, write_classes, write_data_yaml, write_portable_data_yaml
from ..paths import safe_dir_name

class ProjectVersionsMixin:
    """项目标注版本创建、恢复与导出。"""

    def create_version(self, project_dir, images, classes, descs, name, note="", model_file=None,
                       metas=None):
        """把当前工作区（全部标注+物料清单+本体元数据）固化为不可变快照，返回版本号。
        model_file 存在时把该 ONNX 模型复制归档到项目 models/ 下并关联到版本。"""
        root = Path(project_dir)
        labels, box_count = {}, 0
        for p in images:
            lp = label_path(p)
            if not lp.exists():
                continue
            txt = lp.read_text("utf-8")
            if not txt.strip():
                continue
            try:
                rel = str(lp.relative_to(root / "labels"))
            except ValueError:
                continue
            labels[rel] = txt
            box_count += sum(1 for ln in txt.splitlines() if ln.strip())
        cls = [(c, descs.get(c, "")) for c in classes]
        vid = self.store.version_create(root.name, name, note, cls, labels,
                                        len(images), box_count, metas=metas)
        if model_file:
            src = Path(model_file)
            if src.is_file():
                try:
                    mdir = root / "models"
                    mdir.mkdir(parents=True, exist_ok=True)
                    stem = safe_dir_name(src.stem) or "model"
                    dst = mdir / f"v{vid}_{stem}{src.suffix or '.onnx'}"
                    shutil.copy2(src, dst)
                    self.store.version_set_model(root.name, vid, f"models/{dst.name}")
                except OSError:
                    pass
        return vid
    def get_version_model(self, project_dir, vid):
        """返回版本归档的 ONNX 模型路径；没有关联模型返回 None。"""
        root = Path(project_dir)
        v = self.store.version_get(root.name, vid)
        if v is None or not v.get("model_path"):
            return None
        p = root / v["model_path"]
        return p if p.is_file() else None
    def export_version_model(self, project_dir, vid, dest_file):
        """把版本归档的 ONNX 模型复制到指定下载路径。"""
        src = self.get_version_model(project_dir, vid)
        if src is None:
            raise ValueError("该版本没有关联模型（仅训练完成后自动生成的版本带模型）")
        dst = Path(dest_file)
        if dst.parent and not dst.parent.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.resolve() != src.resolve():
            shutil.copy2(src, dst)
        return dst
    def list_versions(self, project_dir):
        return self.store.version_list(Path(project_dir).name)
    def rename_version(self, project_dir, vid, name, note):
        self.store.version_rename(Path(project_dir).name, vid, name, note)
    def delete_version(self, project_dir, vid):
        root = Path(project_dir)
        v = self.store.version_get(root.name, vid)
        if v is not None and v.get("model_path"):
            try:
                (root / v["model_path"]).unlink()
            except OSError:
                pass
        self.store.version_delete(root.name, vid)
    def restore_version(self, project_dir, vid):
        """用版本覆盖工作区：清空 labels 按快照重写，物料清单按版本顺序还原。
        返回 (classes, descs)；调用方负责刷新界面。"""
        root = Path(project_dir)
        v = self.store.version_get(root.name, vid)
        if v is None:
            raise ValueError("版本不存在")
        labels_root = root / "labels"
        if labels_root.is_dir():
            for p in labels_root.rglob("*.txt"):
                try:
                    p.unlink()
                except OSError:
                    pass
        for rel, content in v["labels"].items():
            lp = labels_root / rel
            lp.parent.mkdir(parents=True, exist_ok=True)
            lp.write_text(content, "utf-8")
        classes = [n for n, _ in v["classes"]]
        descs = {n: d for n, d in v["classes"]}
        metas = dict(v.get("metas") or {})
        self.store.save_materials(
            root.name, [(n, descs.get(n, ""), dict(metas.get(n) or {})) for n in classes])
        write_classes(root, classes)
        write_data_yaml(root, root / "images", classes)
        return classes, descs, metas
    def export_version(self, project_dir, vid, dest_zip, include_images=True):
        """导出标准 YOLO 数据集 zip：图片取当前项目，标注/类别取版本快照。"""
        root = Path(project_dir)
        v = self.store.version_get(root.name, vid)
        if v is None:
            raise ValueError("版本不存在")
        stem_map = {}
        for p in scan_project_images(root):
            rel = str(p.relative_to(root / "images"))
            stem_map[str(Path(rel).with_suffix(""))] = (rel, p)
        tmp = Path(tempfile.mkdtemp(prefix="yolo_export_"))
        exported, missing = 0, 0
        try:
            pkg = tmp / (safe_dir_name(v["name"]) or f"version_{vid}")
            (pkg / "labels").mkdir(parents=True, exist_ok=True)
            if include_images:
                (pkg / "images").mkdir(parents=True, exist_ok=True)
            for rel, content in v["labels"].items():
                lp = pkg / "labels" / rel
                lp.parent.mkdir(parents=True, exist_ok=True)
                lp.write_text(content, "utf-8")
                if include_images:
                    hit = stem_map.get(str(Path(rel).with_suffix("")))
                    if hit is not None:
                        irel, ip = hit
                        dp = pkg / "images" / irel
                        dp.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(ip, dp)
                        exported += 1
                    else:
                        missing += 1
            classes = [n for n, _ in v["classes"]]
            write_classes(pkg, classes)
            write_portable_data_yaml(pkg, classes)
            meta = {"name": v["name"], "note": v["note"], "created": v["created"],
                    "image_count": v["image_count"], "box_count": v["box_count"],
                    "class_count": v["class_count"], "include_images": include_images,
                    "exported_images": exported, "missing_images": missing}
            (pkg / "meta.json").write_text(
                json.dumps(meta, ensure_ascii=False, indent=2), "utf-8")
            base = str(Path(dest_zip).with_suffix(""))
            shutil.make_archive(base, "zip", root_dir=str(tmp), base_dir=pkg.name)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        return {"labels": len(v["labels"]), "exported": exported, "missing": missing}
