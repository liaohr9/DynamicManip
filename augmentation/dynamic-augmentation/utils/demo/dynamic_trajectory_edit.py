"""Trajectory editing helpers for dynamic follow / commit / hover / recover stages."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Sequence

import numpy as np

from .dynamic_target_runtime import MovingTargetSchedule
from . import motion_plan_adapter


def _normalize_frame_range(frame_range: Sequence[int] | None) -> tuple[int, int] | None:
    if frame_range is None:
        return None
    if len(frame_range) != 2:
        raise ValueError(f'frame_range 需要长度为 2，当前={frame_range}')
    start = int(frame_range[0])
    end = int(frame_range[1])
    if end < start:
        raise ValueError(f'非法 frame_range: {frame_range}')
    return start, end


def _coerce_schedule_xyz(schedule, *, name: str) -> np.ndarray:
    arr = np.asarray(schedule, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] < 3:
        raise ValueError(f'{name} 必须是 (T,3+) 轨迹，当前 shape={arr.shape}')
    return arr[:, :3]


class AttachmentState(str, Enum):
    HOVER = 'hover'
    COMMIT = 'commit'
    ATTACHED = 'attached'
    DETACHED = 'detached'
    RECOVER = 'recover'


@dataclass(frozen=True)
class FollowEditSpec:
    reaction_delay: int = 0
    follow_stride: int = 1
    follow_speed: float = 0.15
    align_threshold_xy: float = 0.01
    descent_step: float = 0.01
    recover_step: float = 0.01
    retry_budget: int = 0
    max_step_xy: float = 0.040
    deadband_xy: float = 0.0048
    near_step_xy: float = 0.0050
    damping_near: float = 0.5
    speed_match_min: float = 2.50
    speed_match_max: float = 4.0
    control_horizon: float = 0.15
    accel_rate: float = 4.2
    post_stop_speed_floor: float = 0.28
    motion_speed_epsilon: float = 0.01
    near_smooth_range_xy: float = 0.036
    output_smooth_alpha: float = 0.55
    stop_output_smooth_alpha: float = 0.50
    output_max_delta_xy: float = 0.010
    meta: dict[str, Any] = field(default_factory=dict)

    def metadata_summary(self) -> dict[str, Any]:
        return {
            'reaction_delay': int(self.reaction_delay),
            'follow_stride': int(self.follow_stride),
            'follow_speed': float(self.follow_speed),
            'align_threshold_xy': float(self.align_threshold_xy),
            'descent_step': float(self.descent_step),
            'recover_step': float(self.recover_step),
            'retry_budget': int(self.retry_budget),
            'max_step_xy': float(self.max_step_xy),
            'deadband_xy': float(self.deadband_xy),
            'near_step_xy': float(self.near_step_xy),
            'damping_near': float(self.damping_near),
            'speed_match_min': float(self.speed_match_min),
            'speed_match_max': float(self.speed_match_max),
            'control_horizon': float(self.control_horizon),
            'accel_rate': float(self.accel_rate),
            'post_stop_speed_floor': float(self.post_stop_speed_floor),
            'motion_speed_epsilon': float(self.motion_speed_epsilon),
            'near_smooth_range_xy': float(self.near_smooth_range_xy),
            'output_smooth_alpha': float(self.output_smooth_alpha),
            'stop_output_smooth_alpha': float(self.stop_output_smooth_alpha),
            'output_max_delta_xy': float(self.output_max_delta_xy),
            'meta': dict(self.meta),
        }


def _follow_branch_meta(
    follow_spec: FollowEditSpec,
    *,
    mode: str,
    branch_kwargs: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    meta = dict(follow_spec.meta)
    meta['follow_branch_mode'] = str(mode)
    if branch_kwargs:
        meta.update({str(k): v for k, v in dict(branch_kwargs).items()})
    return meta


def _compute_adaptive_follow_xy(
    xy_err: np.ndarray,
    *,
    base_speed: float,
    progress: float,
    stop_phase: bool,
    prev_follow_xy_cmd: np.ndarray,
    follow_spec: FollowEditSpec,
) -> np.ndarray:
    err = np.asarray(xy_err, dtype=np.float64).reshape(2)
    err_norm = float(np.linalg.norm(err))
    if err_norm < float(follow_spec.deadband_xy):
        return np.zeros((2,), dtype=np.float64)

    direction = err / max(err_norm, 1e-8)
    accel_progress = 1.0 if stop_phase else float(np.clip(progress, 0.0, 1.0))
    speed_ratio = float(follow_spec.speed_match_min) + (
        float(follow_spec.speed_match_max) - float(follow_spec.speed_match_min)
    ) * accel_progress
    desired_speed = speed_ratio * max(float(base_speed), 0.0)

    raw_step = desired_speed * float(follow_spec.control_horizon)
    raw_step *= 1.0 + float(follow_spec.accel_rate) * float(np.clip(progress, 0.0, 1.0)) * 0.1
    raw_step = float(np.clip(raw_step, float(follow_spec.near_step_xy), float(follow_spec.max_step_xy)))
    step_mag = min(err_norm, raw_step)
    raw_cmd = direction * step_mag

    near_alpha = float(np.clip(err_norm / max(float(follow_spec.near_smooth_range_xy), 1e-6), 0.0, 1.0))
    smooth_keep = float(follow_spec.damping_near) * (1.0 - near_alpha) ** 2
    smooth_keep = float(np.clip(smooth_keep, 0.0, 0.35))
    return smooth_keep * np.asarray(prev_follow_xy_cmd, dtype=np.float64).reshape(2) + (1.0 - smooth_keep) * raw_cmd


def _smooth_follow_xy_command(
    follow_xy_cmd: np.ndarray,
    *,
    last_follow_xy_sent: np.ndarray,
    stop_phase: bool,
    follow_spec: FollowEditSpec,
) -> np.ndarray:
    target_xy = np.asarray(follow_xy_cmd, dtype=np.float64).reshape(2)
    target_norm = float(np.linalg.norm(target_xy))
    if target_norm < 1e-9:
        return np.zeros((2,), dtype=np.float64)

    alpha = float(follow_spec.stop_output_smooth_alpha if stop_phase else follow_spec.output_smooth_alpha)
    alpha = float(np.clip(alpha, 0.0, 0.95))
    last_xy = np.asarray(last_follow_xy_sent, dtype=np.float64).reshape(2)
    smoothed_xy = alpha * last_xy + (1.0 - alpha) * target_xy
    delta_xy = smoothed_xy - last_xy
    delta_norm = float(np.linalg.norm(delta_xy))
    if delta_norm > float(follow_spec.output_max_delta_xy):
        smoothed_xy = last_xy + delta_xy * (float(follow_spec.output_max_delta_xy) / max(delta_norm, 1e-8))

    smoothed_norm = float(np.linalg.norm(smoothed_xy))
    if smoothed_norm > float(follow_spec.max_step_xy):
        smoothed_xy *= float(follow_spec.max_step_xy) / max(smoothed_norm, 1e-8)
    return smoothed_xy


@dataclass(frozen=True)
class CommitHitSpec:
    start_frame: int
    end_frame: int
    descent_axis: int = 2
    descent_step: float = 0.01
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def frame_range(self) -> tuple[int, int]:
        return int(self.start_frame), int(self.end_frame)


@dataclass(frozen=True)
class RecoverSpec:
    start_frame: int
    end_frame: int
    recover_axis: int = 2
    recover_step: float = 0.01
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def frame_range(self) -> tuple[int, int]:
        return int(self.start_frame), int(self.end_frame)


@dataclass(frozen=True)
class AttachmentStateSchedule:
    states: tuple[AttachmentState, ...]
    meta: dict[str, Any] = field(default_factory=dict)

    def state_at_frame(self, frame_idx: int) -> AttachmentState:
        frame = int(frame_idx)
        if frame <= 0:
            return self.states[0]
        if frame >= len(self.states):
            return self.states[-1]
        return self.states[frame]

    def summary(self) -> dict[str, Any]:
        counts: dict[str, int] = {}
        for state in self.states:
            key = str(state.value)
            counts[key] = counts.get(key, 0) + 1
        return {
            'num_frames': int(len(self.states)),
            'counts': counts,
            'meta': dict(self.meta),
        }

    def debug_series(self) -> dict[str, Any]:
        return {
            'visualization_group': 'dynamic_debug',
            'suggested_subdir': 'dynamic_debug/attachment_state',
            'attachment_state': [state.value for state in self.states],
            'summary': self.summary(),
        }


@dataclass(frozen=True)
class DynamicTrajectoryEditResult:
    edited_ee_xyz_schedule: np.ndarray
    follow_xyz_schedule: np.ndarray
    attachment_state_schedule: AttachmentStateSchedule
    commit_frame_range: tuple[int, int] | None = None
    recover_frame_range: tuple[int, int] | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def metadata_summary(self, follow_spec: FollowEditSpec | None = None) -> dict[str, Any]:
        follow_enabled = follow_spec is not None
        return {
            'dynamic_follow_enabled': bool(follow_enabled),
            'follow_spec': None if follow_spec is None else follow_spec.metadata_summary(),
            'follow_reaction_delay': None if follow_spec is None else int(follow_spec.reaction_delay),
            'follow_stride': None if follow_spec is None else int(follow_spec.follow_stride),
            'follow_speed': None if follow_spec is None else float(follow_spec.follow_speed),
            'follow_align_threshold_xy': None if follow_spec is None else float(follow_spec.align_threshold_xy),
            'commit_frame_range': None if self.commit_frame_range is None else list(self.commit_frame_range),
            'recover_frame_range': None if self.recover_frame_range is None else list(self.recover_frame_range),
            'retry_budget': 0 if follow_spec is None else int(follow_spec.retry_budget),
            'attachment_state_summary': self.attachment_state_schedule.summary(),
            'meta': dict(self.meta),
        }

    def debug_series(self) -> dict[str, Any]:
        edited = np.asarray(self.edited_ee_xyz_schedule, dtype=np.float32)
        follow = np.asarray(self.follow_xyz_schedule, dtype=np.float32)
        diff = edited - follow
        return {
            'visualization_group': 'dynamic_debug',
            'suggested_subdir': 'dynamic_debug/follow_edit',
            'edited_ee_xyz': edited.tolist(),
            'follow_xyz': follow.tolist(),
            'follow_edit_delta_xyz': diff.tolist(),
            'attachment_state': [state.value for state in self.attachment_state_schedule.states],
            'commit_frame_range': None if self.commit_frame_range is None else list(self.commit_frame_range),
            'recover_frame_range': None if self.recover_frame_range is None else list(self.recover_frame_range),
            'meta': dict(self.meta),
        }


def follow(
    target_schedule: MovingTargetSchedule | np.ndarray,
    source_ee_xyz_schedule: np.ndarray,
    *,
    follow_spec: FollowEditSpec,
    follow_frame_range: Sequence[int] | None = None,
    anchor_xyz: np.ndarray | None = None,
) -> np.ndarray:
    source_xyz = _coerce_schedule_xyz(source_ee_xyz_schedule, name='source_ee_xyz_schedule')
    if isinstance(target_schedule, MovingTargetSchedule):
        target_xyz = target_schedule.translation_array()
    else:
        target_xyz = _coerce_schedule_xyz(target_schedule, name='target_schedule')

    total_frames = min(int(source_xyz.shape[0]), int(target_xyz.shape[0]))
    if total_frames <= 0:
        return np.zeros((0, 3), dtype=np.float32)

    followed = np.asarray(source_xyz[:total_frames], dtype=np.float32).copy()
    normalized_follow_range = _normalize_frame_range(follow_frame_range)
    if normalized_follow_range is None:
        active_start = 0
        active_end = total_frames - 1
    else:
        active_start = max(int(normalized_follow_range[0]), 0)
        active_end = min(int(normalized_follow_range[1]), total_frames - 1)
    if active_end <= active_start:
        return followed

    if anchor_xyz is not None and 0 <= active_start < total_frames:
        anchor = np.asarray(anchor_xyz, dtype=np.float32).reshape(3)
        if np.all(np.isfinite(anchor)):
            followed[active_start] = anchor

    stride = max(int(follow_spec.follow_stride), 1)
    delay = max(int(follow_spec.reaction_delay), 0)
    prev_follow_xy_cmd = np.zeros((2,), dtype=np.float64)
    last_follow_xy_sent = np.zeros((2,), dtype=np.float64)

    for frame_idx in range(max(active_start + 1, 1), active_end + 1):
        prev = followed[frame_idx - 1].copy()
        followed[frame_idx] = prev
        if frame_idx <= active_start + delay:
            followed[frame_idx, 2] = source_xyz[min(frame_idx, source_xyz.shape[0] - 1), 2]
            continue

        target_idx = int(np.clip(frame_idx - delay, active_start, active_end))
        if frame_idx % stride != 0:
            followed[frame_idx, 2] = source_xyz[min(frame_idx, source_xyz.shape[0] - 1), 2]
            continue

        desired_xy = np.asarray(target_xyz[target_idx, :2], dtype=np.float64)
        xy_err = desired_xy - np.asarray(prev[:2], dtype=np.float64)
        progress = 0.0 if active_end <= active_start else float(np.clip((target_idx - active_start) / max(active_end - active_start, 1), 0.0, 1.0))
        target_vel_xy = np.zeros((2,), dtype=np.float64)
        if target_idx > active_start:
            target_vel_xy = np.asarray(target_xyz[target_idx, :2] - target_xyz[target_idx - 1, :2], dtype=np.float64)
        target_speed = float(np.linalg.norm(target_vel_xy))
        stop_phase = bool(target_speed <= float(follow_spec.motion_speed_epsilon) and target_idx > active_start)
        base_speed = float(follow_spec.follow_speed)
        if stop_phase:
            base_speed = max(base_speed, float(follow_spec.post_stop_speed_floor))

        raw_cmd = _compute_adaptive_follow_xy(
            xy_err,
            base_speed=base_speed,
            progress=progress,
            stop_phase=stop_phase,
            prev_follow_xy_cmd=prev_follow_xy_cmd,
            follow_spec=follow_spec,
        )
        prev_follow_xy_cmd = np.asarray(raw_cmd, dtype=np.float64)
        smoothed_cmd = _smooth_follow_xy_command(
            raw_cmd,
            last_follow_xy_sent=last_follow_xy_sent,
            stop_phase=stop_phase,
            follow_spec=follow_spec,
        )
        last_follow_xy_sent = np.asarray(smoothed_cmd, dtype=np.float64)
        if float(np.linalg.norm(smoothed_cmd)) >= float(follow_spec.deadband_xy):
            followed[frame_idx, :2] = prev[:2] + np.asarray(smoothed_cmd, dtype=np.float32)
        followed[frame_idx, 2] = source_xyz[min(frame_idx, source_xyz.shape[0] - 1), 2]

    return followed


def _follow_branch_with_meta(
    target_schedule: MovingTargetSchedule | np.ndarray,
    source_ee_xyz_schedule: np.ndarray,
    *,
    follow_spec: FollowEditSpec,
    follow_frame_range: Sequence[int] | None = None,
    anchor_xyz: np.ndarray | None = None,
    mode: str = 'legacy',
    motion_plan_ctx=None,
    motion_plan_target_rpy_schedule: np.ndarray | None = None,
    motion_plan_seed_endpose_row: np.ndarray | None = None,
    motion_plan_active_arm: str | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    branch_mode = str(mode or 'legacy').strip().lower()
    if branch_mode in {'', 'legacy'}:
        return follow(
            target_schedule,
            source_ee_xyz_schedule,
            follow_spec=follow_spec,
            follow_frame_range=follow_frame_range,
            anchor_xyz=anchor_xyz,
        ), {
            'follow_branch_mode': 'legacy',
            'motion_plan_status': 'not_requested',
        }
    if branch_mode == 'motion_plan':
        if motion_plan_ctx is None or motion_plan_target_rpy_schedule is None:
            raise ValueError('motion_plan mode 缺少 planner 上下文或目标姿态序列')
        if isinstance(target_schedule, MovingTargetSchedule):
            target_xyz = target_schedule.translation_array()
        else:
            target_xyz = _coerce_schedule_xyz(target_schedule, name='target_schedule')
        base_xyz = _coerce_schedule_xyz(source_ee_xyz_schedule, name='source_ee_xyz_schedule')
        target_rpy = np.asarray(motion_plan_target_rpy_schedule, dtype=np.float32)
        total_frames = min(int(target_xyz.shape[0]), int(base_xyz.shape[0]), int(target_rpy.shape[0]))
        if total_frames <= 0:
            return np.zeros((0, 3), dtype=np.float32), {
                'follow_branch_mode': 'motion_plan',
                'motion_plan_status': 'empty_schedule',
            }
        target_xyz = np.asarray(target_xyz[:total_frames], dtype=np.float32).copy()
        target_xyz[-1, 2] = float(base_xyz[total_frames - 1, 2])
        target_z_offset = float(getattr(motion_plan_ctx, 'dynamic_motion_plan_target_z_offset', 0.0) or 0.0)
        if abs(target_z_offset) > 1e-8:
            target_xyz[:, 2] += target_z_offset
        target_rpy = np.asarray(target_rpy[:total_frames], dtype=np.float32)
        planner_metadata = dict(getattr(follow_spec, 'meta', {}) or {})
        planner_metadata.update({
            'stage': 'follow',
            'mode': 'motion_plan',
            'follow_frame_range': None if follow_frame_range is None else [int(follow_frame_range[0]), int(follow_frame_range[1])],
            'target_z_mode': 'source_terminal_frame',
            'follow_cycle_idx': planner_metadata.get('follow_cycle_idx', None),
        })
        plan_result = motion_plan_adapter.plan_xyz_schedule(
            ctx=motion_plan_ctx,
            active_arm=str(motion_plan_active_arm or 'auto'),
            target_xyz_schedule=target_xyz,
            target_rpy_schedule=target_rpy,
            seed_endpose_row=None if motion_plan_seed_endpose_row is None else np.asarray(motion_plan_seed_endpose_row, dtype=np.float32),
            anchor_xyz=anchor_xyz,
            include_anchor_frame=anchor_xyz is not None,
            metadata=planner_metadata,
        )
        if plan_result.ok:
            return np.asarray(plan_result.xyz_schedule, dtype=np.float32), {
                'follow_branch_mode': 'motion_plan',
                'motion_plan_status': 'success',
                'motion_plan_meta': dict(plan_result.meta),
            }
        fallback_meta = dict(getattr(follow_spec, 'meta', {}) or {})
        fallback_meta['motion_plan_fallback_reason'] = str(plan_result.meta.get('reason', 'unknown'))
        fallback_meta['motion_plan_meta'] = dict(plan_result.meta)
        fallback_spec = FollowEditSpec(
            reaction_delay=follow_spec.reaction_delay,
            follow_stride=follow_spec.follow_stride,
            follow_speed=follow_spec.follow_speed,
            align_threshold_xy=follow_spec.align_threshold_xy,
            descent_step=follow_spec.descent_step,
            recover_step=follow_spec.recover_step,
            retry_budget=follow_spec.retry_budget,
            max_step_xy=follow_spec.max_step_xy,
            deadband_xy=follow_spec.deadband_xy,
            near_step_xy=follow_spec.near_step_xy,
            damping_near=follow_spec.damping_near,
            speed_match_min=follow_spec.speed_match_min,
            speed_match_max=follow_spec.speed_match_max,
            control_horizon=follow_spec.control_horizon,
            accel_rate=follow_spec.accel_rate,
            post_stop_speed_floor=follow_spec.post_stop_speed_floor,
            motion_speed_epsilon=follow_spec.motion_speed_epsilon,
            near_smooth_range_xy=follow_spec.near_smooth_range_xy,
            output_smooth_alpha=follow_spec.output_smooth_alpha,
            stop_output_smooth_alpha=follow_spec.stop_output_smooth_alpha,
            output_max_delta_xy=follow_spec.output_max_delta_xy,
            meta=fallback_meta,
        )
        return follow(
            target_schedule,
            source_ee_xyz_schedule,
            follow_spec=fallback_spec,
            follow_frame_range=follow_frame_range,
            anchor_xyz=anchor_xyz,
        ), {
            'follow_branch_mode': 'motion_plan',
            'motion_plan_status': 'fallback_legacy',
            'motion_plan_fallback_reason': str(plan_result.meta.get('reason', 'unknown')),
            'motion_plan_meta': dict(plan_result.meta),
        }
    raise ValueError(f'未知 follow branch mode: {mode}')



def follow_branch(
    target_schedule: MovingTargetSchedule | np.ndarray,
    source_ee_xyz_schedule: np.ndarray,
    *,
    follow_spec: FollowEditSpec,
    follow_frame_range: Sequence[int] | None = None,
    anchor_xyz: np.ndarray | None = None,
    mode: str = 'legacy',
    motion_plan_ctx=None,
    motion_plan_target_rpy_schedule: np.ndarray | None = None,
    motion_plan_seed_endpose_row: np.ndarray | None = None,
    motion_plan_active_arm: str | None = None,
) -> np.ndarray:
    schedule, _branch_runtime_meta = _follow_branch_with_meta(
        target_schedule,
        source_ee_xyz_schedule,
        follow_spec=follow_spec,
        follow_frame_range=follow_frame_range,
        anchor_xyz=anchor_xyz,
        mode=mode,
        motion_plan_ctx=motion_plan_ctx,
        motion_plan_target_rpy_schedule=motion_plan_target_rpy_schedule,
        motion_plan_seed_endpose_row=motion_plan_seed_endpose_row,
        motion_plan_active_arm=motion_plan_active_arm,
    )
    return schedule


def build_follow_xyz_schedule(
    target_schedule: MovingTargetSchedule | np.ndarray,
    source_ee_xyz_schedule: np.ndarray,
    *,
    follow_spec: FollowEditSpec,
    follow_frame_range: Sequence[int] | None = None,
    anchor_xyz: np.ndarray | None = None,
) -> np.ndarray:
    return follow(
        target_schedule,
        source_ee_xyz_schedule,
        follow_spec=follow_spec,
        follow_frame_range=follow_frame_range,
        anchor_xyz=anchor_xyz,
    )


def build_follow_xyz_schedule_branch(
    target_schedule: MovingTargetSchedule | np.ndarray,
    source_ee_xyz_schedule: np.ndarray,
    *,
    follow_spec: FollowEditSpec,
    follow_frame_range: Sequence[int] | None = None,
    anchor_xyz: np.ndarray | None = None,
    mode: str = 'legacy',
) -> np.ndarray:
    return follow_branch(
        target_schedule,
        source_ee_xyz_schedule,
        follow_spec=follow_spec,
        follow_frame_range=follow_frame_range,
        anchor_xyz=anchor_xyz,
        mode=mode,
    )


def build_commit_window(base_schedule: np.ndarray, commit_spec: CommitHitSpec) -> np.ndarray:
    edited = _coerce_schedule_xyz(base_schedule, name='base_schedule').copy()
    start, end = commit_spec.frame_range
    start = max(start, 0)
    end = min(end, edited.shape[0] - 1)
    for frame_idx in range(start, end + 1):
        step_idx = frame_idx - start + 1
        edited[frame_idx, commit_spec.descent_axis] -= float(commit_spec.descent_step) * step_idx
    return edited


def build_recover_window(base_schedule: np.ndarray, recover_spec: RecoverSpec) -> np.ndarray:
    edited = _coerce_schedule_xyz(base_schedule, name='base_schedule').copy()
    start, end = recover_spec.frame_range
    start = max(start, 0)
    end = min(end, edited.shape[0] - 1)
    for frame_idx in range(start, end + 1):
        step_idx = frame_idx - start + 1
        edited[frame_idx, recover_spec.recover_axis] += float(recover_spec.recover_step) * step_idx
    return edited


def build_attachment_state_schedule(
    *,
    total_frames: int,
    commit_frame_range: Sequence[int] | None = None,
    commit_frame_ranges: Sequence[Sequence[int]] | None = None,
    hover_frame_range: Sequence[int] | None = None,
    hover_frame_ranges: Sequence[Sequence[int]] | None = None,
    recover_frame_range: Sequence[int] | None = None,
    recover_frame_ranges: Sequence[Sequence[int]] | None = None,
    attached_frame_range: Sequence[int] | None = None,
    meta: Mapping[str, Any] | None = None,
) -> AttachmentStateSchedule:
    num_frames = max(int(total_frames), 0)
    states = [AttachmentState.HOVER for _ in range(num_frames)]

    def _fill(frame_range: tuple[int, int] | None, value: AttachmentState):
        if frame_range is None:
            return
        start, end = frame_range
        if num_frames <= 0:
            return
        start = max(int(start), 0)
        end = min(int(end), num_frames - 1)
        for idx in range(start, end + 1):
            states[idx] = value

    normalized_commit_ranges: list[tuple[int, int]] = []
    if commit_frame_range is not None:
        normalized = _normalize_frame_range(commit_frame_range)
        if normalized is not None:
            normalized_commit_ranges.append(normalized)
    for frame_range in commit_frame_ranges or ():
        normalized = _normalize_frame_range(frame_range)
        if normalized is not None:
            normalized_commit_ranges.append(normalized)

    normalized_hover_ranges: list[tuple[int, int]] = []
    if hover_frame_range is not None:
        normalized = _normalize_frame_range(hover_frame_range)
        if normalized is not None:
            normalized_hover_ranges.append(normalized)
    for frame_range in hover_frame_ranges or ():
        normalized = _normalize_frame_range(frame_range)
        if normalized is not None:
            normalized_hover_ranges.append(normalized)

    normalized_recover_ranges: list[tuple[int, int]] = []
    if recover_frame_range is not None:
        normalized = _normalize_frame_range(recover_frame_range)
        if normalized is not None:
            normalized_recover_ranges.append(normalized)
    for frame_range in recover_frame_ranges or ():
        normalized = _normalize_frame_range(frame_range)
        if normalized is not None:
            normalized_recover_ranges.append(normalized)

    for frame_range in normalized_commit_ranges:
        _fill(frame_range, AttachmentState.COMMIT)
    _fill(_normalize_frame_range(attached_frame_range), AttachmentState.ATTACHED)
    for frame_range in normalized_hover_ranges:
        _fill(frame_range, AttachmentState.HOVER)
    for frame_range in normalized_recover_ranges:
        _fill(frame_range, AttachmentState.RECOVER)
    return AttachmentStateSchedule(states=tuple(states), meta=dict(meta or {}))


def apply_follow_edit_to_generated_ee_schedule(
    generated_ee_schedule: np.ndarray,
    *,
    target_schedule: MovingTargetSchedule | np.ndarray,
    follow_spec: FollowEditSpec,
    follow_frame_range: Sequence[int] | None = None,
    anchor_xyz: np.ndarray | None = None,
    commit_spec: CommitHitSpec | None = None,
    recover_spec: RecoverSpec | None = None,
    attached_frame_range: Sequence[int] | None = None,
    meta: Mapping[str, Any] | None = None,
    mode: str = 'legacy',
    motion_plan_ctx=None,
    motion_plan_target_rpy_schedule: np.ndarray | None = None,
    motion_plan_seed_endpose_row: np.ndarray | None = None,
    motion_plan_active_arm: str | None = None,
) -> DynamicTrajectoryEditResult:
    base_schedule = _coerce_schedule_xyz(generated_ee_schedule, name='generated_ee_schedule')
    merged_follow_spec_meta = {
        **dict(getattr(follow_spec, 'meta', {}) or {}),
        **dict(meta or {}),
    }
    runtime_follow_spec = FollowEditSpec(
        reaction_delay=follow_spec.reaction_delay,
        follow_stride=follow_spec.follow_stride,
        follow_speed=follow_spec.follow_speed,
        align_threshold_xy=follow_spec.align_threshold_xy,
        descent_step=follow_spec.descent_step,
        recover_step=follow_spec.recover_step,
        retry_budget=follow_spec.retry_budget,
        max_step_xy=follow_spec.max_step_xy,
        deadband_xy=follow_spec.deadband_xy,
        near_step_xy=follow_spec.near_step_xy,
        damping_near=follow_spec.damping_near,
        speed_match_min=follow_spec.speed_match_min,
        speed_match_max=follow_spec.speed_match_max,
        control_horizon=follow_spec.control_horizon,
        accel_rate=follow_spec.accel_rate,
        post_stop_speed_floor=follow_spec.post_stop_speed_floor,
        motion_speed_epsilon=follow_spec.motion_speed_epsilon,
        near_smooth_range_xy=follow_spec.near_smooth_range_xy,
        output_smooth_alpha=follow_spec.output_smooth_alpha,
        stop_output_smooth_alpha=follow_spec.stop_output_smooth_alpha,
        output_max_delta_xy=follow_spec.output_max_delta_xy,
        meta=merged_follow_spec_meta,
    )
    branch_meta = _follow_branch_meta(
        runtime_follow_spec,
        mode=mode,
    )
    # motion-plan follow 需要显式拿到上一帧锚点，才能保证输出首帧继承前序阶段末端，
    # 否则 planner 重采样后的第一帧会直接从 joint path 起点开始，视觉上像瞬移。
    follow_schedule, branch_runtime_meta = _follow_branch_with_meta(
        target_schedule,
        base_schedule,
        follow_spec=runtime_follow_spec,
        follow_frame_range=follow_frame_range,
        anchor_xyz=None if anchor_xyz is None else np.asarray(anchor_xyz, dtype=np.float32),
        mode=mode,
        motion_plan_ctx=motion_plan_ctx,
        motion_plan_target_rpy_schedule=motion_plan_target_rpy_schedule,
        motion_plan_seed_endpose_row=motion_plan_seed_endpose_row,
        motion_plan_active_arm=motion_plan_active_arm,
    )
    edited = follow_schedule.copy()
    if commit_spec is not None:
        edited = build_commit_window(edited, commit_spec)
    if recover_spec is not None:
        edited = build_recover_window(edited, recover_spec)

    merged_meta = {
        **dict(meta or {}),
        'follow_branch_mode': str(mode or 'legacy').strip().lower() or 'legacy',
        **branch_runtime_meta,
    }
    attachment_state_schedule = build_attachment_state_schedule(
        total_frames=int(edited.shape[0]),
        commit_frame_range=None if commit_spec is None else commit_spec.frame_range,
        recover_frame_range=None if recover_spec is None else recover_spec.frame_range,
        attached_frame_range=attached_frame_range,
        meta={
            'source': 'dynamic_trajectory_edit',
            **merged_meta,
        },
    )
    return DynamicTrajectoryEditResult(
        edited_ee_xyz_schedule=edited,
        follow_xyz_schedule=follow_schedule,
        attachment_state_schedule=attachment_state_schedule,
        commit_frame_range=None if commit_spec is None else commit_spec.frame_range,
        recover_frame_range=None if recover_spec is None else recover_spec.frame_range,
        meta={
            **merged_meta,
            'follow_spec_meta': branch_meta,
        },
    )


__all__ = [
    'AttachmentState',
    'AttachmentStateSchedule',
    'CommitHitSpec',
    'DynamicTrajectoryEditResult',
    'FollowEditSpec',
    'RecoverSpec',
    'apply_follow_edit_to_generated_ee_schedule',
    'build_attachment_state_schedule',
    'build_commit_window',
    'build_follow_xyz_schedule',
    'build_follow_xyz_schedule_branch',
    'build_recover_window',
    'follow',
    'follow_branch',
]