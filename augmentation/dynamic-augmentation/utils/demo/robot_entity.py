"""机械臂对象壳。

当前目标不是立刻重写 planner / IK / runtime，而是先把 DynamicAug 现有的：
- articulated runtime
- articulated geometry asset
- planner backend
- attach/detach 语义入口

收口成一个最小机械臂对象边界，方便后续逐步把 augment_two_stage.py 中的
机械臂 glue 逻辑迁出。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from . import articulated_geometry_edit, robot_articulation_runtime


@dataclass(frozen=True)
class RobotAssetRef:
    name: str
    urdf_path: str | None
    srdf_path: str | None
    base_pose_world: np.ndarray | None
    link_mesh_map: dict[str, str] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RobotKinematicState:
    joint_state: np.ndarray | None
    endpose_row: np.ndarray | None
    ee_world_pose: np.ndarray | None
    gripper_state: np.ndarray | float | None = None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RobotControlSchedule:
    ee_rotation_schedule: np.ndarray | None = None
    gripper_schedule: np.ndarray | None = None
    ee_rotation_source: str = ''
    gripper_source: str = ''
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RobotAttachmentCoordination:
    attach_start_frame: int | None = None
    attached_object_id: str | None = None
    source: str = ''
    meta: dict[str, Any] = field(default_factory=dict)


class IKBackend(Protocol):
    def solve(self, target_pose: np.ndarray, seed_qpos: np.ndarray | None = None) -> np.ndarray:
        ...


class MotionPlannerBackend(Protocol):
    def plan(self, start_state: np.ndarray, target_pose_or_state: np.ndarray, **kwargs) -> dict[str, Any]:
        ...


class BaseRobotArmEntity(ABC):
    asset: RobotAssetRef

    @abstractmethod
    def current_state(self) -> RobotKinematicState:
        ...

    @abstractmethod
    def state_at_frame(self, frame_idx: int) -> RobotKinematicState:
        ...

    @abstractmethod
    def set_ik_backend(self, backend: IKBackend | None) -> None:
        ...

    @abstractmethod
    def set_motion_planner(self, planner: MotionPlannerBackend | None) -> None:
        ...

    @abstractmethod
    def bind_control_schedule(
        self,
        *,
        ee_rotation_schedule: np.ndarray | None = None,
        gripper_schedule: np.ndarray | None = None,
        ee_rotation_source: str = '',
        gripper_source: str = '',
        meta: dict[str, Any] | None = None,
    ) -> None:
        ...

    @abstractmethod
    def bind_attachment_coordination(
        self,
        *,
        attach_start_frame: int | None,
        attached_object_id: str | None = None,
        source: str = '',
        meta: dict[str, Any] | None = None,
    ) -> None:
        ...

    @abstractmethod
    def ee_rotation_at_source_frame(self, frame_idx: int) -> np.ndarray:
        ...

    @abstractmethod
    def gripper_state_at_source_frame(self, frame_idx: int) -> float | None:
        ...

    @abstractmethod
    def attach_object(self, obj: Any) -> None:
        ...

    @abstractmethod
    def detach_object(self, obj: Any) -> None:
        ...

    @abstractmethod
    def articulated_scene_request(self, *, frame_idx: int | None = None) -> dict[str, Any]:
        ...


@dataclass
class FrozenRobotArticulationEntity(BaseRobotArmEntity):
    """静态/冻结 articulated robot entity。

    用于 inactive arm 这类不参与 runtime/planner，但需要正式作为 scene robot
    成员注册到 controller 的场景。
    """

    asset: RobotAssetRef
    state: RobotKinematicState
    articulated_asset: articulated_geometry_edit.ArticulatedRoleAsset
    articulated_frame_state: articulated_geometry_edit.ArticulatedRoleFrameState
    runtime_meta: dict[str, Any] = field(default_factory=dict)
    attached_object_ids: list[str] = field(default_factory=list)

    def current_state(self) -> RobotKinematicState:
        return self.state

    def state_at_frame(self, frame_idx: int) -> RobotKinematicState:
        del frame_idx
        return self.state

    def set_ik_backend(self, backend: IKBackend | None) -> None:
        del backend

    def set_motion_planner(self, planner: MotionPlannerBackend | None) -> None:
        del planner

    def bind_control_schedule(
        self,
        *,
        ee_rotation_schedule: np.ndarray | None = None,
        gripper_schedule: np.ndarray | None = None,
        ee_rotation_source: str = '',
        gripper_source: str = '',
        meta: dict[str, Any] | None = None,
    ) -> None:
        del ee_rotation_schedule, gripper_schedule, ee_rotation_source, gripper_source, meta

    def bind_attachment_coordination(
        self,
        *,
        attach_start_frame: int | None,
        attached_object_id: str | None = None,
        source: str = '',
        meta: dict[str, Any] | None = None,
    ) -> None:
        del attach_start_frame, attached_object_id, source, meta

    def ee_rotation_at_source_frame(self, frame_idx: int) -> np.ndarray:
        del frame_idx
        return np.eye(3, dtype=np.float32)

    def gripper_state_at_source_frame(self, frame_idx: int) -> float | None:
        del frame_idx
        return None if self.state.gripper_state is None else float(np.asarray(self.state.gripper_state, dtype=np.float32).reshape(-1)[0])

    def attach_object(self, obj: Any) -> None:
        object_id = str(getattr(obj, 'object_id', obj))
        if object_id not in self.attached_object_ids:
            self.attached_object_ids.append(object_id)

    def detach_object(self, obj: Any) -> None:
        object_id = str(getattr(obj, 'object_id', obj))
        self.attached_object_ids = [item for item in self.attached_object_ids if str(item) != object_id]

    def articulated_scene_request(self, *, frame_idx: int | None = None) -> dict[str, Any]:
        resolved_frame = 0 if frame_idx is None else int(frame_idx)
        return {
            'robot_id': str(self.asset.name),
            'asset': self.asset,
            'runtime': None,
            'state': self.state,
            'frame_idx': int(resolved_frame),
            'attached_object_ids': list(self.attached_object_ids),
            'articulated_asset': self.articulated_asset,
            'articulated_frame_state': self.articulated_frame_state,
            'runtime_meta': {
                'enabled': False,
                'frozen': True,
                **dict(self.runtime_meta or {}),
            },
            'planner_backend': None,
            'ik_backend': None,
            'control_schedule': None,
            'attachment_coordination': None,
        }


@dataclass
class RobotArticulationRuntimeEntity(BaseRobotArmEntity):
    """基于现有 RobotArticulationRuntimeState 的最小机械臂对象壳。"""

    asset: RobotAssetRef
    runtime: robot_articulation_runtime.RobotArticulationRuntimeState
    ik_backend: IKBackend | None = None
    planner_backend: MotionPlannerBackend | None = None
    articulated_edit_result: articulated_geometry_edit.ArticulatedRoleEditResult | None = None
    attached_object_ids: list[str] = field(default_factory=list)
    frame_state_overrides: dict[int, RobotKinematicState] = field(default_factory=dict)
    # 当前帧的 articulated frame state 单独缓存，避免 controller 继续依赖外部 mainline
    # 直接传 active_robot_states 作为 scene 真相。
    articulated_frame_state_overrides: dict[int, articulated_geometry_edit.ArticulatedRoleFrameState] = field(default_factory=dict)
    default_state: RobotKinematicState | None = None
    control_schedule: RobotControlSchedule | None = None
    attachment_coordination: RobotAttachmentCoordination | None = None

    def current_state(self) -> RobotKinematicState:
        if self.default_state is not None:
            return self.default_state
        return RobotKinematicState(
            joint_state=None if self.runtime.prev_seed_qpos is None else np.asarray(self.runtime.prev_seed_qpos, dtype=np.float32),
            endpose_row=None,
            ee_world_pose=None,
            meta={
                'source': 'robot_articulation_runtime_entity.current_state',
                'resolved_active_arm': str(self.runtime.resolved_active_arm),
                'runtime_enabled': bool(self.runtime.enabled),
            },
        )

    def state_at_frame(self, frame_idx: int) -> RobotKinematicState:
        frame = int(frame_idx)
        override = self.frame_state_overrides.get(frame, None)
        if override is not None:
            return override
        if self.articulated_edit_result is not None and len(self.articulated_edit_result.frame_states) > 0:
            idx = min(max(frame, 0), len(self.articulated_edit_result.frame_states) - 1)
            frame_state = self.articulated_edit_result.frame_states[idx]
            return RobotKinematicState(
                joint_state=None,
                endpose_row=None,
                ee_world_pose=np.asarray(frame_state.base_world_pose, dtype=np.float32) if frame_state.base_world_pose is not None else None,
                meta={
                    'source': 'robot_articulated_edit_result',
                    'frame_idx': int(frame),
                    'role': str(frame_state.role),
                },
            )
        return self.current_state()

    def set_ik_backend(self, backend: IKBackend | None) -> None:
        self.ik_backend = backend

    def set_motion_planner(self, planner: MotionPlannerBackend | None) -> None:
        self.planner_backend = planner

    def bind_articulated_frame_state(
        self,
        *,
        frame_idx: int,
        frame_state: articulated_geometry_edit.ArticulatedRoleFrameState | None,
    ) -> None:
        frame = int(frame_idx)
        if frame_state is None:
            self.articulated_frame_state_overrides.pop(frame, None)
            return
        self.articulated_frame_state_overrides[frame] = frame_state

    def articulated_frame_state_at_frame(self, frame_idx: int):
        frame = int(frame_idx)
        override = self.articulated_frame_state_overrides.get(frame, None)
        if override is not None:
            return override
        if self.articulated_edit_result is not None and len(self.articulated_edit_result.frame_states) > 0:
            idx = min(max(frame, 0), len(self.articulated_edit_result.frame_states) - 1)
            return self.articulated_edit_result.frame_states[idx]
        return None

    def bind_control_schedule(
        self,
        *,
        ee_rotation_schedule: np.ndarray | None = None,
        gripper_schedule: np.ndarray | None = None,
        ee_rotation_source: str = '',
        gripper_source: str = '',
        meta: dict[str, Any] | None = None,
    ) -> None:
        self.control_schedule = RobotControlSchedule(
            ee_rotation_schedule=None if ee_rotation_schedule is None else np.asarray(ee_rotation_schedule, dtype=np.float32),
            gripper_schedule=None if gripper_schedule is None else np.asarray(gripper_schedule, dtype=np.float32).reshape(-1),
            ee_rotation_source=str(ee_rotation_source),
            gripper_source=str(gripper_source),
            meta=dict(meta or {}),
        )

    def bind_attachment_coordination(
        self,
        *,
        attach_start_frame: int | None,
        attached_object_id: str | None = None,
        source: str = '',
        meta: dict[str, Any] | None = None,
    ) -> None:
        self.attachment_coordination = RobotAttachmentCoordination(
            attach_start_frame=(None if attach_start_frame is None else int(attach_start_frame)),
            attached_object_id=None if attached_object_id in (None, '') else str(attached_object_id),
            source=str(source),
            meta=dict(meta or {}),
        )

    def ee_rotation_at_source_frame(self, frame_idx: int) -> np.ndarray:
        schedule = None if self.control_schedule is None else self.control_schedule.ee_rotation_schedule
        if schedule is None or np.asarray(schedule).ndim != 3 or np.asarray(schedule).shape[0] <= 0:
            return np.eye(3, dtype=np.float32)
        arr = np.asarray(schedule, dtype=np.float32)
        idx = min(max(int(frame_idx), 0), arr.shape[0] - 1)
        return np.asarray(arr[idx], dtype=np.float32).reshape(3, 3)

    def gripper_state_at_source_frame(self, frame_idx: int) -> float | None:
        schedule = None if self.control_schedule is None else self.control_schedule.gripper_schedule
        if schedule is None:
            return None
        arr = np.asarray(schedule, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return None
        idx = min(max(int(frame_idx), 0), arr.shape[0] - 1)
        value = float(arr[idx])
        return None if not np.isfinite(value) else value

    def attach_object(self, obj: Any) -> None:
        object_id = str(getattr(obj, 'object_id', obj))
        if object_id not in self.attached_object_ids:
            self.attached_object_ids.append(object_id)

    def detach_object(self, obj: Any) -> None:
        object_id = str(getattr(obj, 'object_id', obj))
        self.attached_object_ids = [item for item in self.attached_object_ids if str(item) != object_id]

    def articulated_scene_request(self, *, frame_idx: int | None = None) -> dict[str, Any]:
        resolved_frame = 0 if frame_idx is None else int(frame_idx)
        runtime_meta = {
            **dict(self.runtime.to_meta_dict()),
            'enabled': bool(self.runtime.enabled),
            'frozen': False,
            'arm_side': str(self.runtime.resolved_active_arm),
            'arm_label': str(self.runtime.resolved_active_arm),
        }
        return {
            'robot_id': str(self.asset.name),
            'asset': self.asset,
            'runtime': self.runtime,
            'state': self.state_at_frame(resolved_frame),
            'frame_idx': int(resolved_frame),
            'attached_object_ids': list(self.attached_object_ids),
            'articulated_asset': self.runtime.asset,
            # scene/controller 以后统一只认 request 中携带的 articulated frame state，
            # 不再让 active 走 mainline 外部直连、inactive 走 frozen request 的不对称路径。
            'articulated_frame_state': self.articulated_frame_state_at_frame(resolved_frame),
            'runtime_meta': runtime_meta,
            'planner_backend': None if self.planner_backend is None else type(self.planner_backend).__name__,
            'ik_backend': None if self.ik_backend is None else type(self.ik_backend).__name__,
            'control_schedule': None if self.control_schedule is None else {
                'ee_rotation_source': str(self.control_schedule.ee_rotation_source),
                'gripper_source': str(self.control_schedule.gripper_source),
                'ee_rotation_frame_count': 0 if self.control_schedule.ee_rotation_schedule is None else int(np.asarray(self.control_schedule.ee_rotation_schedule).shape[0]),
                'gripper_frame_count': 0 if self.control_schedule.gripper_schedule is None else int(np.asarray(self.control_schedule.gripper_schedule).reshape(-1).shape[0]),
                'gripper_state_at_frame': self.gripper_state_at_source_frame(resolved_frame),
                'meta': dict(self.control_schedule.meta),
            },
            'attachment_coordination': None if self.attachment_coordination is None else {
                'attach_start_frame': self.attachment_coordination.attach_start_frame,
                'attached_object_id': self.attachment_coordination.attached_object_id,
                'source': str(self.attachment_coordination.source),
                'meta': dict(self.attachment_coordination.meta),
            },
        }


__all__ = [
    'BaseRobotArmEntity',
    'FrozenRobotArticulationEntity',
    'IKBackend',
    'MotionPlannerBackend',
    'RobotArticulationRuntimeEntity',
    'RobotAssetRef',
    'RobotAttachmentCoordination',
    'RobotControlSchedule',
    'RobotKinematicState',
]
