"""AI 自动标注：接口设置、基准清单、单张/批量标注、人工抽检与词表/轨迹窗口。

职责边界：仅包含与「AI 自动标注」相关的方法，不持有独立状态，通过 self 共享 App 状态。
"""

from .ai_settings_mixin import AiSettingsMixin
from .ai_manifest_mixin import AiManifestMixin
from .ai_batch_mixin import AiBatchMixin
from .ai_review_mixin import AiReviewMixin


class AiMixin(AiSettingsMixin, AiManifestMixin, AiBatchMixin, AiReviewMixin):
    """AI 自动标注：接口设置、基准清单、单张/批量标注、人工抽检与词表/轨迹窗口。"""
