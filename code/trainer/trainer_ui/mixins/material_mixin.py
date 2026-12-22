"""物料与品类管理：增删改、合并、拖动排序、派生文件清理与清单导出。

职责边界：仅包含与「物料与品类管理」相关的方法，不持有独立状态，通过 self 共享 App 状态。
"""

from .material_tree_mixin import MaterialTreeMixin
from .material_crud_mixin import MaterialCrudMixin
from .material_io_mixin import MaterialIoMixin


class MaterialMixin(MaterialTreeMixin, MaterialCrudMixin, MaterialIoMixin):
    """物料与品类管理：增删改、合并、拖动排序、派生文件清理与清单导出。"""
