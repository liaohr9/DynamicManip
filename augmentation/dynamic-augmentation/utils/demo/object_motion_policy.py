"""物体运动策略。

这里把物体“这一帧在哪里”的读取主语收回到 object 侧。任务层可以继续给出
阶段图 / replay 窗口 / attachment 结果，但最终由 ObjectMotionPolicy 统一回答
role、pose 与 scene 可消费的 frame state。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from . import object_entity, role_geometry_edit


@dataclass(frozen=True)
class RoleFrameStateMotionPolicy:
    """直接由 role edit result 驱动的基础物体运动策略。"""

    role_edit_results: dict[str, role_geometry_edit.RoleGeometryEditResult]
    default_role: str
    role_frame_offsets: dict[str, int] = field(default_factory=dict)
    source: str = 'role_frame_state_motion_policy'
    kind: str = 'role_frame_state'
    meta: dict[str, Any] = field(default_factory=dict)

    def role_at_frame(self, frame_idx: int) -> object_entity.ObjectRoleState:
        del frame_idx
        return object_entity.ObjectRoleState(
            role=str(self.default_role),
            meta={'source': str(self.source), **dict(self.meta)},
        )

    def frame_state_at_frame(self, frame_idx: int) -> role_geometry_edit.RoleGeometryFrameState:
        role = str(self.role_at_frame(frame_idx).role)
        return _frame_state_for_role(
            role_edit_results=self.role_edit_results,
            role_frame_offsets=self.role_frame_offsets,
            role=role,
            frame_idx=int(frame_idx),
            source=str(self.source),
        )

    def state_at_frame(self, frame_idx: int) -> object_entity.ObjectPoseState:
        return _pose_state_from_frame_state(self.frame_state_at_frame(frame_idx), source=str(self.source))

    def descriptor_meta(self) -> dict[str, Any]:
        return {
            'available_roles': sorted(str(role) for role in self.role_edit_results.keys()),
            'default_role': str(self.default_role),
            **dict(self.meta),
        }


@dataclass(frozen=True)
class ProceduralMotionPolicy:
    """由过程函数直接给出 ObjectPoseState 的物体运动策略。"""

    state_provider: Callable[[int], object_entity.ObjectPoseState]
    role_provider: Callable[[int], str] | None = None
    frame_state_provider: Callable[[int], role_geometry_edit.RoleGeometryFrameState] | None = None
    default_role: str = 'target'
    source: str = 'procedural_motion_policy'
    kind: str = 'procedural'
    meta: dict[str, Any] = field(default_factory=dict)

    def role_at_frame(self, frame_idx: int) -> object_entity.ObjectRoleState:
        role = str(self.default_role if self.role_provider is None else self.role_provider(int(frame_idx)))
        return object_entity.ObjectRoleState(
            role=role,
            meta={'source': str(self.source), **dict(self.meta)},
        )

    def frame_state_at_frame(self, frame_idx: int) -> role_geometry_edit.RoleGeometryFrameState | None:
        if self.frame_state_provider is None:
            return None
        return self.frame_state_provider(int(frame_idx))

    def state_at_frame(self, frame_idx: int) -> object_entity.ObjectPoseState:
        state = self.state_provider(int(frame_idx))
        return object_entity.ObjectPoseState(
            world_pose=np.asarray(state.world_pose, dtype=np.float32),
            center_world_xyz=np.asarray(state.center_world_xyz, dtype=np.float32).reshape(3),
            linear_velocity_world=state.linear_velocity_world,
            angular_velocity_world=state.angular_velocity_world,
            meta={
                'source': str(self.source),
                **dict(state.meta),
            },
        )

    def descriptor_meta(self) -> dict[str, Any]:
        return dict(self.meta)


@dataclass(frozen=True)
class AttachmentDerivedMotionPolicy:
    """由 attachment transform schedule 驱动的物体运动策略。"""

    transform_schedule: np.ndarray
    object_center_local: np.ndarray
    point_cloud_local: np.ndarray | None = None
    role: str = 'object'
    source: str = 'attachment_derived_motion_policy'
    kind: str = 'attachment_derived'
    meta: dict[str, Any] = field(default_factory=dict)

    def role_at_frame(self, frame_idx: int) -> object_entity.ObjectRoleState:
        del frame_idx
        return object_entity.ObjectRoleState(
            role=str(self.role),
            meta={'source': str(self.source), **dict(self.meta)},
        )

    def _transform_at_frame(self, frame_idx: int) -> np.ndarray:
        schedule = np.asarray(self.transform_schedule, dtype=np.float32)
        if schedule.ndim != 3 or schedule.shape[1:] != (4, 4) or schedule.shape[0] <= 0:
            raise ValueError(f'attachment transform schedule 非法: shape={schedule.shape}')
        idx = min(max(int(frame_idx), 0), schedule.shape[0] - 1)
        return np.asarray(schedule[idx], dtype=np.float32).reshape(4, 4)

    def frame_state_at_frame(self, frame_idx: int) -> role_geometry_edit.RoleGeometryFrameState | None:
        if self.point_cloud_local is None:
            return None
        transform = self._transform_at_frame(frame_idx)
        point_cloud_world = _transform_point_cloud(self.point_cloud_local, transform)
        return role_geometry_edit.RoleGeometryFrameState(
            role=str(self.role),
            frame_idx=int(frame_idx),
            point_cloud_world=point_cloud_world,
            world_from_local=transform,
            meta={'source': str(self.source), **dict(self.meta)},
        )

    def state_at_frame(self, frame_idx: int) -> object_entity.ObjectPoseState:
        transform = self._transform_at_frame(frame_idx)
        center_local = np.asarray(self.object_center_local, dtype=np.float32).reshape(3)
        center_world = np.asarray(transform[:3, :3] @ center_local + transform[:3, 3], dtype=np.float32)
        return object_entity.ObjectPoseState(
            world_pose=transform,
            center_world_xyz=center_world,
            meta={'role': str(self.role), 'source': str(self.source), **dict(self.meta)},
        )

    def descriptor_meta(self) -> dict[str, Any]:
        schedule = np.asarray(self.transform_schedule)
        return {
            'role': str(self.role),
            'frame_count': int(schedule.shape[0]) if schedule.ndim == 3 else 0,
            **dict(self.meta),
        }


@dataclass(frozen=True)
class ReplayDrivenMotionPolicy:
    """由 replay semantic window 驱动的单物理实例切角色策略。

    replay conveyor-pick 的 red_block 在同一条 episode 内经历 target -> object ->
    target。这里把“按 frame 读 target 还是 object”的决定收回到物体 policy，
    task/scene 不再分别猜测物体当前几何来源。
    """

    role_edit_results: dict[str, role_geometry_edit.RoleGeometryEditResult]
    semantic_windows: tuple[Any, ...]
    stage_roles: dict[str, str]
    default_role: str = 'target'
    role_frame_offsets: dict[str, int] = field(default_factory=dict)
    source: str = 'replay_driven_motion_policy'
    kind: str = 'replay_driven'
    meta: dict[str, Any] = field(default_factory=dict)

    def semantic_stage_at_frame(self, frame_idx: int) -> str:
        frame = int(frame_idx)
        for window in self.semantic_windows:
            start = int(getattr(window, 'start'))
            end = int(getattr(window, 'end'))
            if start <= frame < end:
                return str(getattr(window, 'name'))
        return ''

    def role_at_frame(self, frame_idx: int) -> object_entity.ObjectRoleState:
        semantic_stage = self.semantic_stage_at_frame(frame_idx)
        role = str(self.stage_roles.get(semantic_stage, self.default_role))
        return object_entity.ObjectRoleState(
            role=role,
            meta={
                'source': str(self.source),
                'semantic_stage': str(semantic_stage),
                **dict(self.meta),
            },
        )

    def frame_state_at_frame(self, frame_idx: int) -> role_geometry_edit.RoleGeometryFrameState:
        role_state = self.role_at_frame(frame_idx)
        return _frame_state_for_role(
            role_edit_results=self.role_edit_results,
            role_frame_offsets=self.role_frame_offsets,
            role=str(role_state.role),
            frame_idx=int(frame_idx),
            source=str(self.source),
        )

    def state_at_frame(self, frame_idx: int) -> object_entity.ObjectPoseState:
        return _pose_state_from_frame_state(self.frame_state_at_frame(frame_idx), source=str(self.source))

    def descriptor_meta(self) -> dict[str, Any]:
        return {
            'semantic_windows': [
                {
                    'name': str(getattr(window, 'name')),
                    'start': int(getattr(window, 'start')),
                    'end': int(getattr(window, 'end')),
                    'role': str(self.stage_roles.get(str(getattr(window, 'name')), self.default_role)),
                }
                for window in self.semantic_windows
            ],
            'stage_roles': {str(k): str(v) for k, v in self.stage_roles.items()},
            'default_role': str(self.default_role),
            **dict(self.meta),
        }


def _frame_state_for_role(
    *,
    role_edit_results: dict[str, role_geometry_edit.RoleGeometryEditResult],
    role_frame_offsets: dict[str, int],
    role: str,
    frame_idx: int,
    source: str,
) -> role_geometry_edit.RoleGeometryFrameState:
    result = role_edit_results.get(str(role), None)
    if result is None or len(result.frame_states) == 0:
        raise ValueError(f'ObjectMotionPolicy 缺少 role={role!r} 的 frame states，source={source}')
    state_idx = min(max(int(frame_idx) - int(role_frame_offsets.get(str(role), 0)), 0), len(result.frame_states) - 1)
    return result.frame_states[state_idx]


def _pose_state_from_frame_state(
    frame_state: role_geometry_edit.RoleGeometryFrameState,
    *,
    source: str,
) -> object_entity.ObjectPoseState:
    world_from_local = np.asarray(frame_state.world_from_local, dtype=np.float32)
    return object_entity.ObjectPoseState(
        world_pose=world_from_local,
        center_world_xyz=np.asarray(world_from_local[:3, 3], dtype=np.float32),
        meta={
            'role': str(frame_state.role),
            'frame_idx': int(frame_state.frame_idx),
            'source': str(source),
            **dict(getattr(frame_state, 'meta', {}) or {}),
        },
    )


def _transform_point_cloud(point_cloud_local: np.ndarray, transform: np.ndarray) -> np.ndarray:
    pcd = np.asarray(point_cloud_local, dtype=np.float32)
    if pcd.ndim != 2 or pcd.shape[1] < 3:
        raise ValueError(f'point_cloud_local shape 非法: {pcd.shape}')
    out = pcd.copy()
    xyz = np.asarray(pcd[:, :3], dtype=np.float64)
    ones = np.ones((xyz.shape[0], 1), dtype=np.float64)
    out[:, :3] = (np.concatenate([xyz, ones], axis=1) @ np.asarray(transform, dtype=np.float64).T)[:, :3].astype(np.float32)
    return out


__all__ = [
    'AttachmentDerivedMotionPolicy',
    'ProceduralMotionPolicy',
    'ReplayDrivenMotionPolicy',
    'RoleFrameStateMotionPolicy',
]
