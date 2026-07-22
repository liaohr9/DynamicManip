"""五类对象重构的最小对象壳。

这里不是一次性推翻旧结构，而是给现有 DynamicAug 运行时补一个正式的对象边界，
方便逐步把 augment_two_stage.py / scene_edit.py 里的职责收回来。

当前优先落最小的物体对象壳，因为同一个物体实例在运行时切换
`target -> object -> target` 是这轮重构的核心约束之一。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Protocol

import numpy as np

from . import role_geometry_edit, role_scene_runtime

ObjectRole = Literal["object", "target", "static-scene"]


@dataclass(frozen=True)
class ObjectAssetRef:
    """物体的稳定资产身份。

    注意：default_role 只是默认语义，不代表该物体在整条 episode 中角色固定不变。
    真正的当前角色由运行时 role state 决定。
    """

    name: str
    default_role: ObjectRole | None
    mask_name: str | None
    mask_prompt: str | None
    mesh_name: str | None
    asset_path: str | None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ObjectRoleState:
    """物体当前语义角色。

    角色状态与几何状态解耦：
    - role_state 负责回答“这帧它语义上是谁”
    - pose_state 负责回答“这帧它几何上在哪”
    """

    role: ObjectRole
    tags: tuple[str, ...] = ()
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ObjectPoseState:
    world_pose: np.ndarray
    center_world_xyz: np.ndarray
    linear_velocity_world: np.ndarray | None = None
    angular_velocity_world: np.ndarray | None = None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ObjectAttachmentState:
    attached: bool
    attached_to: str | None = None
    source: str = 'none'
    frame_range: tuple[int, int] | None = None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ObjectAttachmentPlan:
    attach_start_frame: int
    attached_to: str | None = None
    contact_point_local: np.ndarray | None = None
    source: str = 'object_attachment_plan'
    frame_range: tuple[int, int] | None = None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ObjectAttachmentPlanningResult:
    plan: ObjectAttachmentPlan
    transform_schedule: np.ndarray | None = None
    object_center_world_schedule: np.ndarray | None = None
    object_world_rotation_schedule: np.ndarray | None = None
    contact_world_xyz_schedule: np.ndarray | None = None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ObjectMotionDescriptor:
    source: str
    policy_kind: str
    attachment: ObjectAttachmentState | None = None
    meta: dict[str, Any] = field(default_factory=dict)


class ObjectMotionPolicy(Protocol):
    kind: str
    source: str

    def state_at_frame(self, frame_idx: int) -> ObjectPoseState:
        ...

    def descriptor_meta(self) -> dict[str, Any]:
        ...


class ObjectAttachmentPlanner(Protocol):
    def __call__(self, *, entity: "RoleGeometryObjectEntity", attached_to: str, **kwargs) -> ObjectAttachmentPlanningResult:
        ...


class BaseObjectEntity(ABC):
    asset: ObjectAssetRef

    @abstractmethod
    def current_role(self) -> ObjectRoleState:
        ...

    @abstractmethod
    def set_role(self, role_state: ObjectRoleState) -> None:
        ...

    @abstractmethod
    def current_state(self) -> ObjectPoseState:
        ...

    @abstractmethod
    def state_at_frame(self, frame_idx: int) -> ObjectPoseState:
        ...

    @abstractmethod
    def set_motion_policy(self, policy: ObjectMotionPolicy | None) -> None:
        ...

    @abstractmethod
    def motion_descriptor(self) -> ObjectMotionDescriptor:
        ...

    @abstractmethod
    def set_attachment_plan(self, attachment_plan: ObjectAttachmentPlan | None) -> None:
        ...

    @abstractmethod
    def set_attachment_state(self, attachment_state: ObjectAttachmentState | None) -> None:
        ...

    @abstractmethod
    def plan_attachment(
        self,
        *,
        planner: ObjectAttachmentPlanner,
        attached_to: str,
        **planner_kwargs,
    ) -> ObjectAttachmentPlanningResult:
        ...

    @abstractmethod
    def scene_request(self, *, frame_idx: int | None = None) -> dict[str, Any]:
        ...


@dataclass
class RoleGeometryObjectEntity(BaseObjectEntity):
    """基于现有 RoleGeometryEditResult 的最薄物体对象壳。

    设计目标：
    - 不重写现有 geometry 编辑链
    - 先把“资产 / 当前角色 / 每帧几何 / scene request”统一收口到一个对象里
    - 给后续 scene runtime 与 task runtime 提供稳定消费入口
    """

    asset: ObjectAssetRef
    object_id: str
    default_role_state: ObjectRoleState
    role_edit_results: dict[str, role_geometry_edit.RoleGeometryEditResult] = field(default_factory=dict)
    role_bboxes: dict[str, Any] = field(default_factory=dict)
    motion_policy: ObjectMotionPolicy | None = None
    stage_roles: dict[str, str] = field(default_factory=dict)
    frame_roles: dict[int, str] = field(default_factory=dict)
    role_frame_offsets: dict[str, int] = field(default_factory=dict)
    active_stage_names: tuple[str, ...] | None = None
    semantic_mode: str = 'separate_instances'
    motion_source: str = 'role_frame_state'
    attachment_state: ObjectAttachmentState | None = None
    attachment_plan: ObjectAttachmentPlan | None = None
    _current_role_state: ObjectRoleState | None = None

    def role_at_frame(self, frame_idx: int) -> ObjectRoleState:
        if self.motion_policy is not None:
            role_getter = getattr(self.motion_policy, 'role_at_frame', None)
            if callable(role_getter):
                return role_getter(int(frame_idx))
        return self._current_role_state or self.default_role_state

    def current_role(self) -> ObjectRoleState:
        return self.role_at_frame(0)

    def set_role(self, role_state: ObjectRoleState) -> None:
        self._current_role_state = role_state

    def _frame_state_for_role(self, role_name: str, frame_idx: int):
        if self.motion_policy is not None:
            frame_state_getter = getattr(self.motion_policy, 'frame_state_at_frame', None)
            if callable(frame_state_getter):
                frame_state = frame_state_getter(int(frame_idx))
                if frame_state is not None:
                    return frame_state
        result = self.role_edit_results.get(str(role_name), None)
        if result is None or len(result.frame_states) == 0:
            return None
        idx = min(max(int(frame_idx), 0), len(result.frame_states) - 1)
        return result.frame_states[idx]

    def state_at_frame(self, frame_idx: int) -> ObjectPoseState:
        if self.motion_policy is not None:
            return self.motion_policy.state_at_frame(frame_idx)

        role_state = self.current_role()
        frame_state = self._frame_state_for_role(role_state.role, frame_idx)
        if frame_state is None:
            raise ValueError(
                f"物体 {self.object_id} 在 frame={int(frame_idx)} 没有可用的 role frame state，role={role_state.role}"
            )

        world_from_local = np.asarray(frame_state.world_from_local, dtype=np.float32)
        center_world_xyz = np.asarray(world_from_local[:3, 3], dtype=np.float32)
        return ObjectPoseState(
            world_pose=world_from_local,
            center_world_xyz=center_world_xyz,
            meta={
                "object_id": str(self.object_id),
                "role": str(role_state.role),
                **dict(getattr(frame_state, "meta", {}) or {}),
            },
        )

    def current_state(self) -> ObjectPoseState:
        return self.state_at_frame(0)

    def set_motion_policy(self, policy: ObjectMotionPolicy | None) -> None:
        self.motion_policy = policy
        self.motion_source = 'motion_policy' if policy is not None else 'role_frame_state'

    def set_attachment_plan(self, attachment_plan: ObjectAttachmentPlan | None) -> None:
        self.attachment_plan = attachment_plan

    def plan_attachment(
        self,
        *,
        planner: ObjectAttachmentPlanner,
        attached_to: str,
        **planner_kwargs,
    ) -> ObjectAttachmentPlanningResult:
        planning = planner(
            entity=self,
            attached_to=str(attached_to),
            **planner_kwargs,
        )
        self.attachment_plan = planning.plan
        self.attachment_state = ObjectAttachmentState(
            attached=False,
            attached_to=str(attached_to),
            source='object_entity.plan_attachment',
            frame_range=planning.plan.frame_range,
            meta={
                'planner_meta': dict(planning.meta),
                'attach_start_frame': int(planning.plan.attach_start_frame),
            },
        )
        self.motion_source = 'attachment_plan'
        return planning

    def set_attachment_state(self, attachment_state: ObjectAttachmentState | None) -> None:
        self.attachment_state = attachment_state

    def motion_descriptor(self) -> ObjectMotionDescriptor:
        policy_kind = 'none' if self.motion_policy is None else str(getattr(self.motion_policy, 'kind', type(self.motion_policy).__name__))
        policy_meta = {}
        if self.motion_policy is not None:
            descriptor_meta_getter = getattr(self.motion_policy, 'descriptor_meta', None)
            if callable(descriptor_meta_getter):
                policy_meta = dict(descriptor_meta_getter())
        return ObjectMotionDescriptor(
            source=str(self.motion_source if self.motion_policy is None else getattr(self.motion_policy, 'source', self.motion_source)),
            policy_kind=str(policy_kind),
            attachment=self.attachment_state,
            meta={
                'object_id': str(self.object_id),
                'semantic_mode': str(self.semantic_mode),
                'policy_meta': policy_meta,
            },
        )

    def registry_entry(self) -> dict[str, Any]:
        return {
            'object_id': str(self.object_id),
            'asset_name': str(self.asset.name),
            'default_role': str(self.default_role_state.role),
            'available_roles': sorted(str(role_name) for role_name in self.role_edit_results.keys()),
            'role_bboxes': sorted(str(role_name) for role_name, bbox in self.role_bboxes.items() if bbox is not None),
            'stage_roles': {str(k): str(v) for k, v in self.stage_roles.items()},
            'frame_role_count': int(len(self.frame_roles)),
            'active_stage_names': None if self.active_stage_names is None else [str(name) for name in self.active_stage_names],
            'semantic_mode': str(self.semantic_mode),
            'motion_descriptor': {
                'source': str(self.motion_descriptor().source),
                'policy_kind': str(self.motion_descriptor().policy_kind),
                'attachment': None if self.motion_descriptor().attachment is None else {
                    'attached': bool(self.motion_descriptor().attachment.attached),
                    'attached_to': self.motion_descriptor().attachment.attached_to,
                    'source': str(self.motion_descriptor().attachment.source),
                    'frame_range': None if self.motion_descriptor().attachment.frame_range is None else list(self.motion_descriptor().attachment.frame_range),
                    'meta': dict(self.motion_descriptor().attachment.meta),
                },
            },
            'attachment_plan': None if self.attachment_plan is None else {
                'attach_start_frame': int(self.attachment_plan.attach_start_frame),
                'attached_to': self.attachment_plan.attached_to,
                'contact_point_local': None if self.attachment_plan.contact_point_local is None else np.asarray(self.attachment_plan.contact_point_local, dtype=np.float32).reshape(-1).tolist(),
                'source': str(self.attachment_plan.source),
                'frame_range': None if self.attachment_plan.frame_range is None else list(self.attachment_plan.frame_range),
                'meta': dict(self.attachment_plan.meta),
            },
            'meta': dict(self.asset.meta),
        }

    def to_runtime_instance(self) -> role_scene_runtime.ObjectInstanceRuntime:
        """把对象壳转成当前 scene runtime 能消费的实例描述。"""
        return role_scene_runtime.ObjectInstanceRuntime(
            object_id=str(self.object_id),
            default_role=str(self.default_role_state.role),
            stage_roles={str(k): str(v) for k, v in self.stage_roles.items()},
            frame_roles={int(k): str(v) for k, v in self.frame_roles.items()},
            role_edit_results=dict(self.role_edit_results),
            role_bboxes=dict(self.role_bboxes),
            role_frame_offsets={str(k): int(v) for k, v in self.role_frame_offsets.items()},
            active_stage_names=None if self.active_stage_names is None else tuple(str(name) for name in self.active_stage_names),
            meta={
                "asset_name": str(self.asset.name),
                "runtime_model": "role_geometry_object_entity",
                "semantic_mode": str(self.semantic_mode),
                "motion_source": str(self.motion_source),
                "attachment_state": None if self.attachment_state is None else {
                    'attached': bool(self.attachment_state.attached),
                    'attached_to': self.attachment_state.attached_to,
                    'source': str(self.attachment_state.source),
                    'frame_range': None if self.attachment_state.frame_range is None else list(self.attachment_state.frame_range),
                    'meta': dict(self.attachment_state.meta),
                },
                "attachment_plan": None if self.attachment_plan is None else {
                    'attach_start_frame': int(self.attachment_plan.attach_start_frame),
                    'attached_to': self.attachment_plan.attached_to,
                    'contact_point_local': None if self.attachment_plan.contact_point_local is None else np.asarray(self.attachment_plan.contact_point_local, dtype=np.float32).reshape(-1).tolist(),
                    'source': str(self.attachment_plan.source),
                    'frame_range': None if self.attachment_plan.frame_range is None else list(self.attachment_plan.frame_range),
                    'meta': dict(self.attachment_plan.meta),
                },
                **dict(self.asset.meta),
            },
        )

    def scene_request(self, *, frame_idx: int | None = None) -> dict[str, Any]:
        resolved_frame = 0 if frame_idx is None else int(frame_idx)
        role_state = self.role_at_frame(resolved_frame)
        pose_state = self.state_at_frame(resolved_frame)
        frame_state = self._frame_state_for_role(role_state.role, resolved_frame)
        motion_descriptor = self.motion_descriptor()
        return {
            "object_id": str(self.object_id),
            "asset": self.asset,
            "role_state": role_state,
            "pose_state": pose_state,
            "frame_state": frame_state,
            "role_bbox": self.role_bboxes.get(str(role_state.role)),
            "motion_descriptor": motion_descriptor,
            "attachment_state": self.attachment_state,
            "attachment_plan": self.attachment_plan,
        }


__all__ = [
    "BaseObjectEntity",
    "ObjectAssetRef",
    "ObjectMotionPolicy",
    "ObjectPoseState",
    "ObjectRole",
    "ObjectRoleState",
    "ObjectAttachmentState",
    "ObjectAttachmentPlan",
    "ObjectAttachmentPlanningResult",
    "ObjectMotionDescriptor",
    "RoleGeometryObjectEntity",
]
