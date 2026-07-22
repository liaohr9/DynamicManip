"""CLI entry for the read-only DynamicAug validation gate.

这个入口有意绕开 `utils` 包的顶层导入，避免只跑验收检查时加载点云、
渲染等较重依赖；真正的 gate 逻辑仍集中在 `utils/validation/validation_gate.py`。
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


_GATE_PATH = Path(__file__).resolve().parents[1] / "utils" / "validation" / "validation_gate.py"
_SPEC = importlib.util.spec_from_file_location("dynamicaug_validation_gate", _GATE_PATH)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"failed to load validation gate module: {_GATE_PATH}")
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)
main = _MODULE.main


if __name__ == "__main__":
    raise SystemExit(main())
