"""项目列举、磁盘同步与导入记录 Mixin。"""

from pathlib import Path
from ..media import scan_project_images, video_frames_dir
from ..paths import is_project_dir, is_project_uuid, unique_dir

class ProjectSyncMixin:
    """项目列举、磁盘同步、导入记录与图片扫描。"""

    def list_projects(self):
        """未删除项目（含归档），附带磁盘路径。"""
        out = []
        for r in self.store.list():
            r = dict(r)
            r["path"] = self.paths.project_path(r["id"], r["status"])
            out.append(r)
        return out
    def sync_from_disk(self):
        """以磁盘为准校正注册表：旧目录迁移为 UUID、补录/迁移、清理失效项。

        返回 [(旧路径, 新路径)]，供界面在“当前打开项目被迁移”时重载。"""
        renames = []
        found = {}
        for base, status in ((self.paths.projects_root, "active"),
                             (self.paths.archive_root, "archived")):
            if not base.is_dir():
                continue
            for p in sorted(base.iterdir()):
                if not p.is_dir() or p.name.startswith("_") or not is_project_dir(p):
                    continue
                if not is_project_uuid(p.name):
                    old = p
                    p = self._ensure_uuid(p)
                    renames.append((old, p))
                else:
                    self._migrate_legacy_json(p)
                found[p.name] = status
        for pid, status in self.store.all_ids_with_status():
            if status == "deleted":
                continue  # 已删除项目仅留档，不参与磁盘校正
            if pid not in found:
                # 目录在程序外被移除：登记删除时间而非抹掉记录
                self.store.mark_deleted_missing(pid)
            elif status != found[pid]:
                self.store.update_status_only(pid, found[pid])
        return renames
    def record_import(self, project_dir, kind, source, target, count):
        project_dir = Path(project_dir)
        try:
            rel_target = Path(target).resolve().relative_to(project_dir.resolve()).as_posix()
        except Exception:
            rel_target = str(target)
        self.store.add_import(project_dir.name, kind, source, rel_target, count)
    def video_frames_dir(self, video_path, project_dir):
        return video_frames_dir(video_path, Path(project_dir))
    def scan_images(self, project_dir):
        return scan_project_images(project_dir)
    @staticmethod
    def existing_dirs(parent, name):
        return unique_dir(parent, name)
