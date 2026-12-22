"""项目生命周期 Mixin 与标签格式标记常量。"""

import json
import shutil

from pathlib import Path
from ..media import PROJECT_SUBDIRS, rewrite_data_yaml_path
from ..paths import is_project_dir, is_project_uuid, new_project_uuid

LABEL_FORMAT_MARKER = ".label_format_v2"


class ProjectLifecycleMixin:
    """项目生命周期：创建、打开、归档、恢复、删除与旧数据迁移。"""

    @staticmethod
    def is_project_dir(d):
        return is_project_dir(d)
    def layout(self, d, display_name=None):
        """确保标准子目录存在，并把项目登记进数据库（兼容旧 project.json）。"""
        d = Path(d)
        for sub in PROJECT_SUBDIRS:
            (d / sub).mkdir(parents=True, exist_ok=True)
        self._migrate_legacy_json(d, display_name)
        return d
    def _migrate_legacy_json(self, d, display_name=None):
        """旧版 project.json / ai_manifest.json → 数据库，然后删除 JSON 文件。"""
        d = Path(d)
        pid = d.name
        status = "archived" if d.parent == self.paths.archive_root else "active"
        created, imports, meta_name = None, [], None
        pj = d / "project.json"
        if pj.exists():
            try:
                meta = json.loads(pj.read_text("utf-8"))
                if isinstance(meta, dict):
                    created = meta.get("created")
                    imports = meta.get("imports") or []
                    meta_name = meta.get("name")
            except (OSError, ValueError):
                pass
        self.store.register(pid, created, status=status, name=display_name or meta_name)
        for im in imports:
            if isinstance(im, dict):
                self.store.add_import(pid, im.get("kind", ""), im.get("source", ""),
                                      im.get("target", ""), im.get("count", 0))
        if pj.exists():
            try:
                pj.unlink()
            except OSError:
                pass
        mj = d / "ai_manifest.json"
        if mj.exists():
            try:
                data = json.loads(mj.read_text("utf-8"))
                if isinstance(data, dict) and data.get("names"):
                    self.store.manifest_save(pid, data)
            except (OSError, ValueError):
                pass
            try:
                mj.unlink()
            except OSError:
                pass
    def _ensure_uuid(self, d):
        """旧版“目录名=项目名”项目迁为 8 位 UUID 目录，原目录名转为显示名。"""
        d = Path(d)
        if is_project_uuid(d.name):
            return d
        old_pid = d.name
        display = old_pid
        self._migrate_legacy_json(d, display_name=display)
        new = d.parent / new_project_uuid(d.parent)
        d.rename(new)
        self.store.change_id(old_pid, new.name)
        self.store.set_name(new.name, display)
        rewrite_data_yaml_path(new)
        return new
    def open(self, d):
        """打开/规范化项目目录：迁移旧结构、登记数据库，返回规范后的项目目录。"""
        d = Path(d)
        d = self._ensure_uuid(d)
        self.layout(d)
        if self.store.get(d.name) is None:
            self.store.register(d.name, name=d.name)
        return d
    def create(self, name):
        """新建项目：目录名 8 位 UUID，显示名存库（可重复）。"""
        root = self.paths.projects_root
        root.mkdir(parents=True, exist_ok=True)
        display = str(name).strip() or "未命名项目"
        d = root / new_project_uuid(root)
        for sub in PROJECT_SUBDIRS:
            (d / sub).mkdir(parents=True, exist_ok=True)
        (d / LABEL_FORMAT_MARKER).write_text("1", "utf-8")
        self.store.register(d.name, name=display)
        return d
    def rename(self, path, new_name):
        """重命名：只改数据库显示名（可重复），UUID 目录与数据不动。"""
        path = Path(path)
        name = str(new_name).strip()
        if not name:
            raise ValueError("项目名不能为空")
        self.store.set_name(path.name, name)
        return path
    def archive(self, path):
        path = Path(path)
        self.store.register(path.name)
        arc = self.paths.archive_root
        arc.mkdir(parents=True, exist_ok=True)
        dest = arc / path.name
        if dest.exists():
            raise FileExistsError(f"归档目录已存在同名项目：{dest}")
        shutil.move(str(path), str(dest))
        self.store.set_status(path.name, "archived")
        return dest
    def restore(self, pid):
        src = self.paths.archive_root / pid
        if not src.is_dir():
            raise FileNotFoundError(f"归档项目不存在：{pid}")
        self.store.register(pid, status="archived")
        root = self.paths.projects_root
        root.mkdir(parents=True, exist_ok=True)
        dest = root / pid
        if dest.exists():
            raise FileExistsError(f"项目目录已存在：{dest}")
        shutil.move(str(src), str(dest))
        self.store.set_status(pid, "active")
        rewrite_data_yaml_path(dest)
        return dest
    def delete(self, path):
        """删除项目目录；数据库软删除并登记删除时间（留档可审计）。"""
        path = Path(path)
        shutil.rmtree(path)
        self.store.set_status(path.name, "deleted")
    def display_name(self, pid):
        info = self.store.get(pid)
        return info["name"] if info else pid
