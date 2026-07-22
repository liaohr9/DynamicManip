"""Demo 解析、角色几何建模与时序编辑相关工具子包。

注意：这里的目录名已经带有历史兼容色彩，并不再等价于“示例代码”。
职责更明确的小簇已经开始迁出：replay 逻辑在 `utils/replay/`，validation/debug
在 `utils/validation/` 与 `utils/debug/`，阶段语义在 `utils/augment/common_stages/`。
旧兼容壳已从代码库移除，新代码不要再从 `utils.demo` 导入这些已迁出的模块。
"""

from . import _base_task, articulated_geometry_edit, demo_helpers, dynamic_runtime_support, dynamic_stage_runtime, dynamic_target_runtime, dynamic_trajectory_edit, finalization, generation_orchestrator, geometry_enhancement, object_entity, object_motion_policy, object_scene_runtime, robot_articulation_runtime, robot_entity, robot_scene_composition, robot_scene_runtime, role_geometry_edit, role_scene_runtime, scene_controller, scene_edit, source_parsing, stage_scene_runtime, task_adapter, task_entity, task_spec, trajectory_edit

__all__ = ["_base_task", "articulated_geometry_edit", "demo_helpers", "dynamic_runtime_support", "dynamic_stage_runtime", "dynamic_target_runtime", "dynamic_trajectory_edit", "finalization", "generation_orchestrator", "geometry_enhancement", "object_entity", "object_motion_policy", "object_scene_runtime", "robot_articulation_runtime", "robot_entity", "robot_scene_composition", "robot_scene_runtime", "role_geometry_edit", "role_scene_runtime", "scene_controller", "scene_edit", "source_parsing", "stage_scene_runtime", "task_adapter", "task_entity", "task_spec", "trajectory_edit"]
