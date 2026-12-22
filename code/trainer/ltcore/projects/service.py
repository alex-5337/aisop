"""ProjectService 组合类：按域 Mixin 拼装，对外保持原有方法面。"""

from .keyframe_ops import ProjectKeyframeMixin
from .lifecycle import ProjectLifecycleMixin
from .materials import ProjectMaterialsMixin
from .sync import ProjectSyncMixin
from .versions import ProjectVersionsMixin

class ProjectService(ProjectLifecycleMixin, ProjectMaterialsMixin, ProjectKeyframeMixin, ProjectVersionsMixin, ProjectSyncMixin):
    def __init__(self, paths, store):
        self.paths = paths
        self.store = store
