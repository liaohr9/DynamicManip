"""Validation helpers package.

这个包用于承载 DynamicAug 运行时/任务层的验证辅助逻辑，避免继续把 validation
工具平铺堆在 `utils/demo/` 这个历史兼容目录里。
"""

from . import validation, validation_gate

__all__ = ['validation', 'validation_gate']
