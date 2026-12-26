"""项目关键帧选择、重置与覆盖 Mixin。"""

from pathlib import Path
from ..keyframes import DEFAULT_DENSITY, select_keyframes_for_project, split_images_by_source
from ..media import frame_labels

class ProjectKeyframeMixin:
    """项目关键帧选择、重置与覆盖。"""

    def keyframes_for_project(self, project_dir, images, thr=None, max_keys=None):
        """返回当前生效的关键帧集合：默认按画面变化自动选择（独立图片全保留），
        再叠加手动覆盖记录（is_key=1 强制入选、0 强制排除）。"""
        if project_dir is None:
            return list(images)
        root = Path(project_dir)
        if not images:
            return []
        auto = select_keyframes_for_project(images, root, max_keys=max_keys, thr=thr,
                                            labels=frame_labels(root, images),
                                            video_modes=self.store.video_modes(root.name))
        return self._apply_keyframe_overrides(root, images, auto)

    def preview_keyframes(self, project_dir, images, density, thr=None, max_keys=None):
        """仅计算按所选档位重新选帧的结果，不改变当前星标。"""
        return select_keyframes_for_project(images, project_dir, max_keys=max_keys, thr=thr,
                                            labels=frame_labels(project_dir, images), density=density)

    def smart_keyframes_for_project(self, project_dir, images, thr=None, max_keys=None,
                                    density=DEFAULT_DENSITY):
        """用户确认重选后按各视频保存档位，手动星标另行叠加。"""
        root = Path(project_dir)
        if not images:
            return []
        picked = self.preview_keyframes(root, images, density, thr=thr, max_keys=max_keys)
        groups, _ = split_images_by_source(images, root)
        counts = {name: len(group) for name, group in groups.items()}
        self.store.replace_keyframe_modes(root.name, counts, density)
        return picked

    def reset_keyframes_to_all(self, project_dir, images):
        """清除手动覆盖记录，恢复按画面变化自动选择关键帧。"""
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
