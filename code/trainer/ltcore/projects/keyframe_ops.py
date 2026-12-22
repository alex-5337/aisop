"""项目关键帧选择、重置与覆盖 Mixin。"""

from pathlib import Path
from ..keyframes import select_keyframes_for_project

class ProjectKeyframeMixin:
    """项目关键帧选择、重置与覆盖。"""

    def keyframes_for_project(self, project_dir, images, thr=None, max_keys=None):
        """返回当前生效的关键帧集合：默认全部图片都是关键帧（全量盘点）。
        只有显式执行过『智能关键帧』或手动点选星标（写入关键帧覆盖记录）时，
        才按覆盖结果筛选（is_key=1 保留、0 排除）。"""
        if project_dir is None:
            return list(images)
        root = Path(project_dir)
        return self._apply_keyframe_overrides(root, images, list(images))
    def smart_keyframes_for_project(self, project_dir, images, thr=None, max_keys=None):
        """按钮『智能关键帧』：按画面变化自动挑选关键帧并写入覆盖表。
        返回选中的关键帧列表；之后盘点只使用这些关键帧（可再点星标手动微调）。"""
        root = Path(project_dir)
        picked = select_keyframes_for_project(images, root, max_keys=max_keys, thr=thr)
        picked_set = set(picked)
        img_dir = root / "images"
        for p in images:
            try:
                rel = str(Path(p).relative_to(img_dir))
            except ValueError:
                continue
            self.store.set_keyframe_override(root.name, rel, p in picked_set)
        return picked
    def reset_keyframes_to_all(self, project_dir, images):
        """恢复默认：清除关键帧覆盖记录，全部图片重新成为关键帧（全量盘点）。"""
        if project_dir is None:
            return
        root = Path(project_dir)
        img_dir = root / "images"
        for p in images:
            try:
                rel = str(Path(p).relative_to(img_dir))
            except ValueError:
                continue
            self.store.clear_keyframe_override(root.name, rel)
    def migrate_keyframes_to_all(self):
        """一次性迁移：关键帧默认改为全部帧，清除旧版『算法挑选』时期留下的覆盖记录。
        返回清除的记录数；已迁移过返回 0。"""
        try:
            if self.store.get_app_state("keyframe_all_default_v1") == "1":
                return 0
        except Exception:
            return 0
        n = 0
        for base in (Path(self.paths.projects_root), Path(self.paths.archive_root)):
            if not base.is_dir():
                continue
            for root in base.iterdir():
                if not root.is_dir() or root.name == "_archive":
                    continue
                try:
                    for rel in self.store.keyframe_overrides(root.name):
                        self.store.clear_keyframe_override(root.name, rel)
                        n += 1
                except Exception:
                    pass
        self.store.set_app_state("keyframe_all_default_v1", "1")
        return n
    def _apply_keyframe_overrides(self, root, images, keys):
        """手动覆盖优先于算法：is_key=1 强制入选、0 强制排除；按 images 顺序输出。
        仅对当前仍存在的图片生效，已删除图片的覆盖自动忽略。"""
        ov = self.store.keyframe_overrides(root.name)
        if not ov:
            return keys
        img_dir = root / "images"
        rel_of = {}
        for p in images:
            try:
                rel_of[str(Path(p).relative_to(img_dir))] = Path(p)
            except ValueError:
                continue
        cur = set()
        for p in keys:
            try:
                cur.add(str(Path(p).relative_to(img_dir)))
            except ValueError:
                continue
        for rel, flag in ov.items():
            if rel not in rel_of:
                continue
            if flag:
                cur.add(rel)
            else:
                cur.discard(rel)
        order = {r: i for i, r in enumerate(rel_of)}
        return [rel_of[r] for r in sorted(cur, key=lambda r: order.get(r, len(order)))]
    def set_keyframe_override(self, project_dir, rel, is_key):
        self.store.set_keyframe_override(Path(project_dir).name, rel, is_key)
    def clear_keyframe_override(self, project_dir, rel):
        self.store.clear_keyframe_override(Path(project_dir).name, rel)
