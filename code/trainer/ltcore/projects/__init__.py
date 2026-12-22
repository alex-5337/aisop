"""projects 子包（原 projects.py 拆分；对外保持 ltcore.projects 全部导入名）。"""

from .lifecycle import (
    LABEL_FORMAT_MARKER,
    ProjectLifecycleMixin,
)
from .materials import (
    ProjectMaterialsMixin,
)
from .keyframe_ops import (
    ProjectKeyframeMixin,
)
from .versions import (
    ProjectVersionsMixin,
)
from .sync import (
    ProjectSyncMixin,
)
from .service import (
    ProjectService,
)

__all__ = [
    "LABEL_FORMAT_MARKER",
    "ProjectLifecycleMixin",
    "ProjectMaterialsMixin",
    "ProjectKeyframeMixin",
    "ProjectVersionsMixin",
    "ProjectSyncMixin",
    "ProjectService",
]
