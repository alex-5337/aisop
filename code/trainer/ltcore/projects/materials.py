"""项目物料清单读写与标签存储迁移 Mixin。"""

from pathlib import Path
from ..media import migrate_legacy_label_text, read_classes, write_classes

from .lifecycle import LABEL_FORMAT_MARKER

class ProjectMaterialsMixin:
    """项目物料清单读写与标签存储迁移。"""

    def load_materials(self, project_dir):
        """读取项目统一物料清单 [{"name","descr"}…]（顺序=标签索引）。

        首次访问旧项目时：以 classes.txt 顺序为准（保证既有标注索引不变），
        描述与额外物料名从旧版基准条目 project_manifest_items 补齐，随后写入统一表。"""
        d = Path(project_dir)
        pid = d.name
        mats = self.store.get_materials(pid)
        if mats:
            return mats
        classes = read_classes(d)
        legacy = self.store.legacy_manifest_items(pid)
        legacy_desc = {n: ds for n, ds in legacy}
        out, seen = [], set()
        for n in classes:
            if n and n not in seen:
                seen.add(n)
                out.append({"name": n, "descr": legacy_desc.get(n, "")})
        for n, ds in legacy:
            if n and n not in seen:
                seen.add(n)
                out.append({"name": n, "descr": ds})
        if out:
            self.store.save_materials(pid, [(m["name"], m["descr"]) for m in out])
            write_classes(d, [m["name"] for m in out])
        return out
    def save_materials(self, project_dir, materials):
        """保存统一物料清单到数据库；materials 为 [(name, descr), …]。"""
        self.store.save_materials(Path(project_dir).name, list(materials))
    def migrate_label_storage(self):
        """一次性把所有项目的标注文件与数据库版本快照修正为标准 YOLO 中心点格式。
        每个项目内有迁移标记（新建项目创建时已带标记），只迁移旧项目；
        数据库版本快照用 app_state 标记只迁一次。返回迁移的文件数。"""
        n = 0
        roots = []
        for base in (Path(self.paths.projects_root), Path(self.paths.archive_root)):
            if base.is_dir():
                roots.append(base)
        for base in roots:
            for root in base.iterdir():
                if not root.is_dir() or root.name == "_archive":
                    continue
                marker = root / LABEL_FORMAT_MARKER
                if marker.exists():
                    continue
                labels = root / "labels"
                if labels.is_dir():
                    for lp in labels.rglob("*.txt"):
                        try:
                            old = lp.read_text("utf-8")
                            new = migrate_legacy_label_text(old)
                            if new != old:
                                lp.write_text(new, "utf-8")
                                n += 1
                        except OSError:
                            pass
                try:
                    marker.write_text("1", "utf-8")
                except OSError:
                    pass
        try:
            if self.store.get_app_state("label_format_v2") != "1":
                self.store.migrate_version_labels(migrate_legacy_label_text)
                self.store.set_app_state("label_format_v2", "1")
        except Exception:
            pass
        return n
