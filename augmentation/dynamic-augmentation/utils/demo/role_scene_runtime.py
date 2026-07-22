"""Object/entity-aware role runtime helpers.

This module keeps backward compatibility with the legacy target/object slot model,
while adding an explicit instance-based runtime view so that the same object can
switch roles across frames without being represented as different object subclasses.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import dynamic_stage_runtime, dynamic_trajectory_edit, role_geometry_edit


@dataclass(frozen=True)
class StageRoleBundle:
    rigid_role_states: list[role_geometry_edit.RoleGeometryFrameState]
    role_removal_bboxes: list
    extra_movable_bbox: object | None
    object_modeled_active: bool
    attachment_state: str | None = None
    dynamic_stage_kind: str = ''
    robot_request_summary: dict | None = None


@dataclass(frozen=True)
class ObjectRoleAssignment:
    object_id: str
    role: str
    frame_state: role_geometry_edit.RoleGeometryFrameState
    removal_bbox: object | None = None
    suppress_extra_movable_bbox: bool = False
    meta: dict = field(default_factory=dict)


@dataclass
class ObjectInstanceRuntime:
    object_id: str
    default_role: str = 'target'
    stage_roles: dict[str, str] = field(default_factory=dict)
    frame_roles: dict[int, str] = field(default_factory=dict)
    role_edit_results: dict[str, role_geometry_edit.RoleGeometryEditResult] = field(default_factory=dict)
    role_bboxes: dict[str, object] = field(default_factory=dict)
    role_frame_offsets: dict[str, int] = field(default_factory=dict)
    active_stage_names: tuple[str, ...] | None = None
    meta: dict = field(default_factory=dict)

    def enabled_for_stage(self, stage_name: str | None) -> bool:
        """判断该物体实例是否在当前阶段参与 scene view。

        这是 legacy object_modeled_stage_scope 的对象化表达：阶段启用规则归实例
        registry 管，而不是让 scene builder 到处判断 object 槽位。
        """
        if self.active_stage_names is None:
            return True
        stage_key = str(stage_name or '').strip().lower()
        return stage_key in {str(name).strip().lower() for name in self.active_stage_names}

    def role_for_frame(self, frame_idx: int, *, stage_name: str | None = None) -> str:
        frame = int(frame_idx)
        if frame in self.frame_roles:
            return str(self.frame_roles[frame])
        if stage_name is not None:
            stage_key = str(stage_name)
            if stage_key in self.stage_roles:
                return str(self.stage_roles[stage_key])
        return str(self.default_role)

    def frame_state_for_role(self, role: str, frame_idx: int):
        result = self.role_edit_results.get(str(role))
        if result is None:
            return None
        if len(result.frame_states) == 0:
            return None
        state_idx = min(max(int(frame_idx) - int(self.role_frame_offsets.get(str(role), 0)), 0), len(result.frame_states) - 1)
        return result.frame_states[state_idx]

    def assignment_for_frame(self, frame_idx: int, *, stage_name: str | None = None) -> ObjectRoleAssignment | None:
        role = self.role_for_frame(frame_idx, stage_name=stage_name)
        frame_state = self.frame_state_for_role(role, frame_idx)
        if frame_state is None:
            return None
        return ObjectRoleAssignment(
            object_id=str(self.object_id),
            role=str(role),
            frame_state=frame_state,
            removal_bbox=self.role_bboxes.get(str(role)),
            suppress_extra_movable_bbox=(str(role) == 'object'),
            meta=dict(self.meta),
        )


@dataclass
class RoleSceneRuntimeState:
    target_temporal_static_only: bool
    object_temporal_modeled_only: bool
    object_modeled_motion1_only: bool
    object_modeled_stage_scope: str = ''
    target_static_edit_result: role_geometry_edit.RoleGeometryEditResult | None = None
    target_dynamic_edit_result: role_geometry_edit.RoleGeometryEditResult | None = None
    object_modeled_edit_result: role_geometry_edit.RoleGeometryEditResult | None = None
    attachment_state_schedule: dynamic_trajectory_edit.AttachmentStateSchedule | None = None
    dynamic_stage_plan: dynamic_stage_runtime.DynamicStagePlan | None = None
    object_instances: list[ObjectInstanceRuntime] = field(default_factory=list)

    def __post_init__(self):
        """迁移期自动把旧 target/object 槽位注册成对象实例。

        后续 scene runtime 优先走 object_instances；旧字段只保留为兼容兜底。
        这样即使上游还传 target_static_edit_result / object_modeled_edit_result，
        下游也能按“对象 registry + 每帧 role view”的统一路径消费。
        """
        if self.object_instances:
            return
        self.object_instances.extend(self._legacy_object_instances())

    def _legacy_object_instances(self) -> list[ObjectInstanceRuntime]:
        instances: list[ObjectInstanceRuntime] = []
        target_result = self.target_dynamic_edit_result or self.target_static_edit_result
        if target_result is not None:
            role_frame_offsets = {}
            if self.target_dynamic_edit_result is None and self.target_static_edit_result is not None:
                # 旧 static target 读取时 frame0 特殊保留，这里用 offset=1 模拟原索引规则。
                role_frame_offsets['target'] = 1
            instances.append(
                ObjectInstanceRuntime(
                    object_id='legacy_target',
                    default_role='target',
                    role_edit_results={'target': target_result},
                    role_frame_offsets=role_frame_offsets,
                    meta={'source': 'legacy_slot_registry', 'legacy_slot': 'target'},
                )
            )
        if self.object_temporal_modeled_only and self.object_modeled_edit_result is not None:
            active_stage_names = None
            if self.normalized_object_modeled_stage_scope() != 'all_stages':
                active_stage_names = ('motion1',)
            instances.append(
                ObjectInstanceRuntime(
                    object_id='legacy_object',
                    default_role='object',
                    role_edit_results={'object': self.object_modeled_edit_result},
                    active_stage_names=active_stage_names,
                    meta={'source': 'legacy_slot_registry', 'legacy_slot': 'object'},
                )
            )
        return instances

    def target_frame_states_for_frame(self, frame_idx: int):
        if not self.target_temporal_static_only or self.target_static_edit_result is None:
            return []
        if len(self.target_static_edit_result.frame_states) == 0:
            return []
        state_idx = 0 if int(frame_idx) <= 0 else min(int(frame_idx) - 1, len(self.target_static_edit_result.frame_states) - 1)
        return [self.target_static_edit_result.frame_states[state_idx]]

    def target_dynamic_frame_states_for_frame(self, frame_idx: int):
        if self.target_dynamic_edit_result is None:
            return []
        if len(self.target_dynamic_edit_result.frame_states) == 0:
            return []
        state_idx = min(max(int(frame_idx), 0), len(self.target_dynamic_edit_result.frame_states) - 1)
        return [self.target_dynamic_edit_result.frame_states[state_idx]]

    def object_frame_states_for_frame(self, frame_idx: int):
        if not self.object_temporal_modeled_only or self.object_modeled_edit_result is None:
            return []
        if len(self.object_modeled_edit_result.frame_states) == 0:
            return []
        state_idx = min(max(int(frame_idx), 0), len(self.object_modeled_edit_result.frame_states) - 1)
        return [self.object_modeled_edit_result.frame_states[state_idx]]

    def normalized_object_modeled_stage_scope(self) -> str:
        scope = str(self.object_modeled_stage_scope or '').strip().lower()
        if scope in {'all', 'all_stages', 'all-stage', 'full', 'complete'}:
            return 'all_stages'
        if scope in {'motion1', 'motion_1', 'motion-1', 'motion1_only', 'motion1-only'}:
            return 'motion1_only'
        return 'motion1_only' if bool(self.object_modeled_motion1_only) else 'all_stages'

    def object_modeled_enabled_for_stage(self, stage_name: str) -> bool:
        if self.object_instances:
            stage_key = str(stage_name).strip().lower()
            return any(
                instance.enabled_for_stage(stage_key)
                and 'object' in {str(role_name).strip().lower() for role_name in instance.role_edit_results.keys()}
                for instance in self.object_instances
            )
        if not self.object_temporal_modeled_only or self.object_modeled_edit_result is None:
            return False
        if self.normalized_object_modeled_stage_scope() == 'all_stages':
            return True
        return str(stage_name).strip().lower() == 'motion1'

    def object_modeled_stage_runtime_summary(self) -> dict[str, bool]:
        return {
            'motion1': bool(self.object_modeled_enabled_for_stage('motion1')),
            'skill1': bool(self.object_modeled_enabled_for_stage('skill1')),
            'motion2': bool(self.object_modeled_enabled_for_stage('motion2')),
            'skill2': bool(self.object_modeled_enabled_for_stage('skill2')),
        }

    def attachment_state_for_frame(self, frame_idx: int) -> str | None:
        if self.attachment_state_schedule is None:
            return None
        return str(self.attachment_state_schedule.state_at_frame(frame_idx).value)

    def dynamic_stage_for_frame(self, frame_idx: int) -> str:
        if self.dynamic_stage_plan is None:
            return ''
        return str(self.dynamic_stage_plan.stage_kind_for_frame(frame_idx).value)

    def target_dynamic_runtime_summary(self) -> dict[str, object]:
        frame_count = 0 if self.target_dynamic_edit_result is None else int(len(self.target_dynamic_edit_result.frame_states))
        return {
            'enabled': bool(self.target_dynamic_edit_result is not None),
            'frame_count': frame_count,
        }

    def attachment_state_runtime_summary(self) -> dict[str, object]:
        if self.attachment_state_schedule is None:
            return {
                'enabled': False,
                'summary': None,
            }
        return {
            'enabled': True,
            'summary': self.attachment_state_schedule.summary(),
        }

    def dynamic_stage_runtime_summary(self) -> dict[str, object]:
        if self.dynamic_stage_plan is None:
            return {
                'enabled': False,
                'summary': None,
            }
        return {
            'enabled': True,
            'summary': self.dynamic_stage_plan.summary(),
        }

    def object_instance_runtime_summary(self) -> dict[str, object]:
        return {
            'enabled': bool(self.object_instances),
            'count': int(len(self.object_instances)),
            'objects': [
                {
                    'object_id': str(instance.object_id),
                    'default_role': str(instance.default_role),
                    'roles': sorted(str(role_name) for role_name in instance.role_edit_results.keys()),
                    'stage_roles': {str(k): str(v) for k, v in instance.stage_roles.items()},
                    'frame_role_count': int(len(instance.frame_roles)),
                    'active_stage_names': None if instance.active_stage_names is None else [str(name) for name in instance.active_stage_names],
                    'role_frame_offsets': {str(k): int(v) for k, v in instance.role_frame_offsets.items()},
                    'meta': dict(instance.meta),
                }
                for instance in self.object_instances
            ],
        }

    def has_semantic_role(self, role_name: str) -> bool:
        normalized = str(role_name or '').strip().lower()
        if normalized == '':
            return False
        if self.object_instances:
            for instance in self.object_instances:
                known_roles = {str(name).strip().lower() for name in instance.role_edit_results.keys()}
                if normalized in known_roles:
                    return True
        if normalized == 'target':
            return self.target_dynamic_edit_result is not None or self.target_static_edit_result is not None
        if normalized == 'object':
            return self.object_modeled_edit_result is not None
        return False

    def semantic_role_frame_states_for_frame(
        self,
        role_name: str,
        frame_idx: int,
        *,
        stage_name: str = '',
        force_target_only: bool = False,
        force_object_only: bool = False,
    ):
        normalized = str(role_name or '').strip().lower()
        if normalized == '':
            return []

        if self.object_instances and self.has_semantic_role(normalized):
            assignments = self.object_assignments_for_frame(
                frame_idx,
                stage_name=str(stage_name),
                include_object=(normalized == 'object'),
                include_target=(normalized == 'target'),
                force_target_only=force_target_only,
                force_object_only=force_object_only,
            )
            return [assignment.frame_state for assignment in assignments if str(assignment.role).strip().lower() == normalized]

        if normalized == 'target':
            dynamic_states = self.target_dynamic_frame_states_for_frame(frame_idx)
            if dynamic_states:
                return list(dynamic_states)
            return list(self.target_frame_states_for_frame(frame_idx))
        if normalized == 'object':
            return list(self.object_frame_states_for_frame(frame_idx))
        return []

    def object_assignments_for_frame(
        self,
        frame_idx: int,
        *,
        stage_name: str,
        include_object: bool = True,
        include_target: bool = True,
        force_target_only: bool = False,
        force_object_only: bool = False,
    ) -> list[ObjectRoleAssignment]:
        if force_target_only:
            include_object = False
            include_target = True
        elif force_object_only:
            include_object = True
            include_target = False

        assignments: list[ObjectRoleAssignment] = []
        for instance in self.object_instances:
            if not instance.enabled_for_stage(stage_name):
                continue
            assignment = instance.assignment_for_frame(frame_idx, stage_name=stage_name)
            if assignment is None:
                continue
            role_name = str(assignment.role)
            if role_name == 'object' and not include_object:
                continue
            if role_name == 'target' and not include_target:
                continue
            assignments.append(assignment)
        return assignments

    def build_stage_role_bundle(
        self,
        stage_name: str,
        frame_idx: int,
        *,
        object_bbox,
        target_bbox,
        default_extra_movable_bbox=None,
        include_object: bool = True,
        include_target: bool = True,
        force_target_only: bool = False,
        force_object_only: bool = False,
    ) -> StageRoleBundle:
        role_states = []
        role_removal_bboxes = []
        extra_movable_bbox = default_extra_movable_bbox
        attachment_state = self.attachment_state_for_frame(frame_idx)
        if force_target_only:
            include_object = False
            include_target = True
        elif force_object_only:
            include_object = True
            include_target = False
        object_modeled_active = False
        dynamic_stage_kind = self.dynamic_stage_for_frame(frame_idx)

        instance_assignments = self.object_assignments_for_frame(
            frame_idx,
            stage_name=stage_name,
            include_object=include_object,
            include_target=include_target,
            force_target_only=force_target_only,
            force_object_only=force_object_only,
        )
        for assignment in instance_assignments:
            role_states.append(assignment.frame_state)
            role_name = str(assignment.role).strip().lower()
            if assignment.removal_bbox is not None:
                role_removal_bboxes.append(assignment.removal_bbox)
            elif role_name == 'object':
                role_removal_bboxes.append(object_bbox)
            elif role_name == 'target':
                role_removal_bboxes.append(target_bbox)
            if assignment.suppress_extra_movable_bbox:
                extra_movable_bbox = None
        object_modeled_active = any(str(assignment.role).strip().lower() == 'object' for assignment in instance_assignments)

        return StageRoleBundle(
            rigid_role_states=role_states,
            role_removal_bboxes=role_removal_bboxes,
            extra_movable_bbox=extra_movable_bbox,
            object_modeled_active=bool(object_modeled_active),
            attachment_state=attachment_state,
            dynamic_stage_kind=dynamic_stage_kind,
        )


__all__ = [
    'ObjectInstanceRuntime',
    'ObjectRoleAssignment',
    'RoleSceneRuntimeState',
    'StageRoleBundle',
]
