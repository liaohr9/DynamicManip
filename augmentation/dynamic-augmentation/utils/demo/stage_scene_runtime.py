from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional, Sequence

import numpy as np

from . import articulated_geometry_edit, dynamic_trajectory_edit, role_geometry_edit, scene_edit


def _coerce_translation_schedule(schedule, *, name: str) -> np.ndarray | None:
    if schedule is None:
        return None
    arr = np.asarray(schedule, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] < 3:
        raise ValueError(f'{name} 必须是 (T,3+) schedule，当前 shape={arr.shape}')
    return arr[:, :3]


@dataclass(frozen=True)
class AsynchronousSceneEditSpec:
    target_schedule: np.ndarray | None = None
    tool_schedule: np.ndarray | None = None
    robot_schedule: np.ndarray | None = None
    attachment_state_schedule: dynamic_trajectory_edit.AttachmentStateSchedule | None = None
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, 'target_schedule', _coerce_translation_schedule(self.target_schedule, name='target_schedule'))
        object.__setattr__(self, 'tool_schedule', _coerce_translation_schedule(self.tool_schedule, name='tool_schedule'))
        object.__setattr__(self, 'robot_schedule', _coerce_translation_schedule(self.robot_schedule, name='robot_schedule'))

    def translation_for_frame(self, frame_idx: int, *, default_translation=None) -> np.ndarray:
        frame = int(frame_idx)

        def _pick(schedule):
            if schedule is None or schedule.shape[0] == 0:
                return None
            idx = min(max(frame, 0), schedule.shape[0] - 1)
            return np.asarray(schedule[idx], dtype=np.float32)

        for schedule in (self.robot_schedule, self.tool_schedule, self.target_schedule):
            picked = _pick(schedule)
            if picked is not None:
                return picked

        if default_translation is None:
            return np.zeros((3,), dtype=np.float32)
        return np.asarray(default_translation, dtype=np.float32).reshape(3)

    def attachment_state_for_frame(self, frame_idx: int) -> str | None:
        if self.attachment_state_schedule is None:
            return None
        return str(self.attachment_state_schedule.state_at_frame(frame_idx).value)

    def debug_summary(self) -> dict:
        def _shape(schedule):
            return None if schedule is None else list(schedule.shape)

        return {
            'target_schedule_shape': _shape(self.target_schedule),
            'tool_schedule_shape': _shape(self.tool_schedule),
            'robot_schedule_shape': _shape(self.robot_schedule),
            'attachment_state_summary': None if self.attachment_state_schedule is None else self.attachment_state_schedule.summary(),
            'meta': dict(self.meta),
        }


def compose_stage_scene(
    ctx,
    source_pcd: np.ndarray,
    *,
    articulated_role_states: Optional[Sequence[articulated_geometry_edit.ArticulatedRoleFrameState]],
    rigid_role_states: Optional[Sequence[role_geometry_edit.RoleGeometryFrameState]],
    movable_translation: np.ndarray,
    frame_idx: int,
    role_removal_bboxes: Optional[Sequence[np.ndarray]] = None,
    extra_movable_bbox: Optional[np.ndarray] = None,
    extra_parts: Optional[Iterable[np.ndarray]] = None,
    source_removal_reference_point_clouds: Optional[Sequence[np.ndarray]] = None,
    source_removal_radius: Optional[float] = None,
    debug_hook: Optional[Callable[[dict], None]] = None,
    base_scene_builder: Optional[Callable[[], np.ndarray]] = None,
) -> np.ndarray:
    articulated_states = list(articulated_role_states or [])
    rigid_states = list(rigid_role_states or [])
    extra_parts_list = list(extra_parts or [])

    if articulated_states:
        merged_extra_parts = list(extra_parts_list)
        if rigid_states:
            merged_extra_parts.insert(
                0,
                scene_edit.concat_role_frame_states(rigid_states, reference=source_pcd),
            )
        return scene_edit.build_robot_scene_with_articulated_role_frame_states(
            ctx,
            source_pcd,
            articulated_states,
            movable_translation,
            frame_idx,
            role_removal_bboxes=role_removal_bboxes,
            source_removal_reference_point_clouds=source_removal_reference_point_clouds,
            source_removal_radius=source_removal_radius,
            extra_movable_bbox=extra_movable_bbox,
            extra_parts=merged_extra_parts,
            debug_hook=debug_hook,
        )

    if rigid_states:
        return scene_edit.build_robot_scene_with_role_frame_states(
            ctx,
            source_pcd,
            rigid_states,
            movable_translation,
            frame_idx,
            role_removal_bboxes=role_removal_bboxes,
            extra_movable_bbox=extra_movable_bbox,
            extra_parts=extra_parts_list,
            debug_hook=debug_hook,
        )

    if base_scene_builder is None:
        raise ValueError('base_scene_builder 不能为空；当前 stage 没有 articulated/rigid role states 可用于直接组装。')

    return base_scene_builder()


def compose_async_stage_scene(
    ctx,
    source_pcd: np.ndarray,
    *,
    async_spec: AsynchronousSceneEditSpec,
    articulated_role_states: Optional[Sequence[articulated_geometry_edit.ArticulatedRoleFrameState]],
    rigid_role_states: Optional[Sequence[role_geometry_edit.RoleGeometryFrameState]],
    frame_idx: int,
    role_removal_bboxes: Optional[Sequence[np.ndarray]] = None,
    extra_movable_bbox: Optional[np.ndarray] = None,
    extra_parts: Optional[Iterable[np.ndarray]] = None,
    source_removal_reference_point_clouds: Optional[Sequence[np.ndarray]] = None,
    source_removal_radius: Optional[float] = None,
    debug_hook: Optional[Callable[[dict], None]] = None,
    base_scene_builder: Optional[Callable[[], np.ndarray]] = None,
    default_movable_translation: Optional[np.ndarray] = None,
) -> np.ndarray:
    movable_translation = async_spec.translation_for_frame(
        frame_idx,
        default_translation=default_movable_translation,
    )
    if debug_hook is not None:
        debug_hook({
            'event': 'async_scene_spec',
            'frame_idx': int(frame_idx),
            'movable_translation': np.asarray(movable_translation, dtype=np.float32),
            'attachment_state': async_spec.attachment_state_for_frame(frame_idx),
            'async_summary': async_spec.debug_summary(),
        })
    return compose_stage_scene(
        ctx,
        source_pcd,
        articulated_role_states=articulated_role_states,
        rigid_role_states=rigid_role_states,
        movable_translation=movable_translation,
        frame_idx=frame_idx,
        role_removal_bboxes=role_removal_bboxes,
        extra_movable_bbox=extra_movable_bbox,
        extra_parts=extra_parts,
        source_removal_reference_point_clouds=source_removal_reference_point_clouds,
        source_removal_radius=source_removal_radius,
        debug_hook=debug_hook,
        base_scene_builder=base_scene_builder,
    )


__all__ = ['AsynchronousSceneEditSpec', 'compose_async_stage_scene', 'compose_stage_scene']