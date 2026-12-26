"""项目关键帧选择、重置与覆盖 Mixin。"""

from pathlib import Path
from ..keyframes import select_keyframes_for_project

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
        auto = select_keyframes_for_project(images, root, max_keys=max_keys, thr=thr)
        return self._apply_keyframe_overrides(root, images, auto)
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
