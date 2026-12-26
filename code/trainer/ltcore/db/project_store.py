"""ProjectStore 组合类：按域 Mixin 拼装，对外保持原有方法面。"""

from .project_kind_vocab import ProjectKindVocabMixin
from .project_manifest import ProjectManifestMixin
from .project_materials import ProjectMaterialsMixin
from .project_registry import ProjectRegistryMixin
from .project_state import ProjectStateMixin
from .project_versions import ProjectVersionsMixin
from .project_video import ProjectVideoMixin
from .unspsc import UnspscMixin

class ProjectStore(ProjectRegistryMixin, ProjectMaterialsMixin, ProjectKindVocabMixin,
                   ProjectVideoMixin, ProjectVersionsMixin, ProjectStateMixin,
                   ProjectManifestMixin, UnspscMixin):
    """项目注册表 + 导入记录 + 基准清单的仓储。"""

    def __init__(self, db):
        self.db = db
