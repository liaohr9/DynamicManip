"""Reusable recover-stage helpers.

Recover is implemented as a single outward-facing stage. Legacy mode keeps the
historical bridge-then-replay behavior, while motion-plan mode can directly plan
from the current anchor state into a reset arm joint state without replaying
source motion3. Gripper state is preserved because the planner only operates on
active-arm revolute joints and the final endpose rows keep the source gripper
columns unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from utils.demo import trajectory_edit, motion_plan_adapter


@dataclass(frozen=True)
class RecoverStageWindow:
    start: int
    end: int

    @property
    def length(self) -> int:
        return max(0, int(self.end) - int(self.start))


@dataclass(frozen=True)
class RecoverExecutionPlan:
    schedule: np.ndarray
    source_frame_schedule: np.ndarray
    bridge_frame_count: int
    replay_start_frame: int
    meta: dict[str, Any] | None = None
    joint_path_schedule: np.ndarray | None = None


def build_recover_stage_window(stage_plan) -> RecoverStageWindow | None:
    motion3_window = getattr(stage_plan, 'motion_3', None)
    if motion3_window is None:
        return None
    return RecoverStageWindow(start=int(motion3_window.start), end=int(motion3_window.end))


def build_source_recover_template(source_demo: dict, *, recover_window: RecoverStageWindow, ee_slice: slice) -> np.ndarray:
    schedule = np.zeros((int(recover_window.length), 3), dtype=np.float32)
    for local_idx, frame_idx in enumerate(range(int(recover_window.start), int(recover_window.end))):
        schedule[int(local_idx)] = trajectory_edit.source_frame_xyz(source_demo, int(frame_idx), ee_slice)
    return schedule.astype(np.float32)


def resolve_recover_bridge_frame_count(
    source_recover_template: np.ndarray,
    *,
    anchor_xyz: np.ndarray,
    max_step_xy: float,
    max_step_z: float,
    min_bridge_frame_count: int = 1,
) -> int:
    source_template = np.asarray(source_recover_template, dtype=np.float32)
    if source_template.ndim != 2 or source_template.shape[1] < 3:
        raise ValueError(f'source_recover_template 必须是 (T,3+) 轨迹，当前 shape={source_template.shape}')
    total_frames = int(source_template.shape[0])
    if total_frames <= 0:
        return 0

    anchor = np.asarray(anchor_xyz, dtype=np.float32).reshape(3)
    recover_entry_xyz = np.asarray(source_template[0, :3], dtype=np.float32)
    delta_xyz = recover_entry_xyz - anchor
    delta_xy = float(np.linalg.norm(delta_xyz[:2]))
    delta_z = float(abs(delta_xyz[2]))

    safe_max_step_xy = max(float(max_step_xy), 1e-6)
    safe_max_step_z = max(float(max_step_z), 1e-6)
    required_xy_frames = max(int(np.ceil(delta_xy / safe_max_step_xy)), 1)
    required_z_frames = max(int(np.ceil(delta_z / safe_max_step_z)), 1)
    required_frames = max(required_xy_frames, required_z_frames, int(min_bridge_frame_count))
    return int(np.clip(required_frames, 1, total_frames))


def _build_reset_joint_goal_from_seed_q(seed_active_q: np.ndarray) -> np.ndarray:
    return np.zeros_like(np.asarray(seed_active_q, dtype=np.float32).reshape(-1), dtype=np.float32)


def _build_reset_joint_goal_from_ctx(motion_plan_ctx, active_side: str, seed_active_q: np.ndarray | None = None) -> np.ndarray:
    if seed_active_q is not None:
        return _build_reset_joint_goal_from_seed_q(seed_active_q)
    joint_names = motion_plan_adapter._get_active_joint_names(motion_plan_ctx, active_side)
    return np.zeros((len(joint_names),), dtype=np.float32)


def _build_endpose_linear_joint_reset_fallback(
    *,
    recover_window: RecoverStageWindow,
    anchor_xyz: np.ndarray,
    motion_plan_ctx,
    active_side: str,
    goal_q: np.ndarray,
    reason: str,
    planner_meta: dict[str, Any],
) -> RecoverExecutionPlan:
    """CuRobo 失败时仍保持 movingboal 主链语义：从真实 recover anchor 直接走到目标，不回放源 recover。"""
    total_frames = int(recover_window.length)
    anchor = np.asarray(anchor_xyz, dtype=np.float32).reshape(3)
    goal = np.asarray(goal_q, dtype=np.float32).reshape(-1)
    target_xyz = motion_plan_adapter._fk_endpose_xyz_from_active_q(
        motion_plan_ctx,
        active_q=goal,
        active_arm=str(active_side),
    )
    schedule = np.zeros((max(total_frames, 0), 3), dtype=np.float32)
    for local_idx in range(max(total_frames, 0)):
        schedule[int(local_idx)] = trajectory_edit.interpolate_motion_xyz(
            anchor,
            np.asarray(target_xyz, dtype=np.float32).reshape(3),
            int(local_idx),
            max(total_frames, 1),
        ).astype(np.float32)
    source_frame_schedule = np.full(
        (max(total_frames, 0),),
        max(int(recover_window.start) - 1, 0),
        dtype=np.int32,
    )
    planner_goal_type = str(planner_meta.get('planner_goal_type', planner_meta.get('planner_target_mode', 'joint_reset')) or 'joint_reset')
    target_joint_source = str(planner_meta.get('target_joint_source', '') or '').strip()
    if target_joint_source:
        fallback_target_semantic = target_joint_source
    elif planner_goal_type == 'joint_reset':
        fallback_target_semantic = 'active_arm_zero_joint_fk_endpose'
    else:
        fallback_target_semantic = planner_goal_type
    return RecoverExecutionPlan(
        schedule=schedule,
        source_frame_schedule=source_frame_schedule,
        bridge_frame_count=int(total_frames),
        replay_start_frame=int(recover_window.start + total_frames),
        meta={
            'recover_mode': 'motion_plan',
            'recover_strategy': 'direct_target_endpose_linear_fallback',
            'replay_removed': True,
            'gripper_policy': 'hold_from_source_frame_schedule',
            'bridge_frame_count': int(total_frames),
            'planner_status': 'fallback_endpose_linear',
            'planner_backend': 'curobo',
            'planner_fallback_reason': str(reason),
            'legacy_recover_fallback_disabled': True,
            'source_recover_replay_removed_on_planner_failure': True,
            'linear_fallback_target_semantic': str(fallback_target_semantic),
            'linear_fallback_target_active_q': goal.tolist(),
            'linear_fallback_target_xyz': np.asarray(target_xyz, dtype=np.float32).tolist(),
            'planner_meta': dict(planner_meta),
        },
    )


def _build_legacy_recover_execution_plan(
    source_recover_template: np.ndarray,
    *,
    recover_window: RecoverStageWindow,
    anchor_xyz: np.ndarray,
    max_step_xy: float,
    max_step_z: float,
    min_bridge_frame_count: int = 1,
    meta: dict[str, Any] | None = None,
) -> RecoverExecutionPlan:
    source_template = np.asarray(source_recover_template, dtype=np.float32)
    bridge_steps = resolve_recover_bridge_frame_count(
        source_template,
        anchor_xyz=anchor_xyz,
        max_step_xy=max_step_xy,
        max_step_z=max_step_z,
        min_bridge_frame_count=min_bridge_frame_count,
    )
    bridge_target_local_idx = max(int(bridge_steps) - 1, 0)
    bridge_target = np.asarray(source_template[bridge_target_local_idx, :3], dtype=np.float32)
    bridge_anchor = np.asarray(anchor_xyz, dtype=np.float32).reshape(3)
    bridge_schedule = np.zeros((bridge_steps, 3), dtype=np.float32)
    recover_meta: dict[str, Any] = {
        'recover_mode': 'legacy',
        'bridge_frame_count': int(bridge_steps),
    }
    if isinstance(meta, dict):
        recover_meta.update(dict(meta))
        recover_meta['bridge_frame_count'] = int(bridge_steps)
    for local_step_idx in range(bridge_steps):
        bridge_schedule[local_step_idx] = trajectory_edit.interpolate_motion_xyz(
            bridge_anchor,
            bridge_target,
            local_step_idx,
            bridge_steps,
        ).astype(np.float32)

    replay_schedule = np.asarray(source_template[bridge_steps:, :3], dtype=np.float32)
    if replay_schedule.shape[0] == 0:
        schedule = bridge_schedule.astype(np.float32)
    else:
        schedule = np.concatenate([bridge_schedule, replay_schedule], axis=0).astype(np.float32)

    source_frame_schedule = np.arange(int(recover_window.start), int(recover_window.end), dtype=np.int32)
    if int(schedule.shape[0]) != int(source_frame_schedule.shape[0]):
        raise ValueError(
            f'recover schedule/source_frame_schedule 长度不一致: schedule={schedule.shape[0]} source={source_frame_schedule.shape[0]}'
        )

    return RecoverExecutionPlan(
        schedule=schedule,
        source_frame_schedule=source_frame_schedule,
        bridge_frame_count=int(bridge_steps),
        replay_start_frame=int(recover_window.start + bridge_steps),
        meta=recover_meta,
    )


def _build_direct_motion_plan_recover(
    source_recover_template: np.ndarray,
    *,
    recover_window: RecoverStageWindow,
    anchor_xyz: np.ndarray,
    max_step_xy: float,
    max_step_z: float,
    min_bridge_frame_count: int = 1,
    motion_plan_ctx=None,
    motion_plan_seed_endpose_row: np.ndarray | None = None,
    motion_plan_seed_joint_row: np.ndarray | None = None,
    motion_plan_target_joint_row: np.ndarray | None = None,
    motion_plan_target_joint_source: str = 'source_joint_state',
    motion_plan_target_frame: int | None = None,
    motion_plan_active_arm: str | None = None,
) -> RecoverExecutionPlan:
    total_frames = int(recover_window.length)
    anchor = np.asarray(anchor_xyz, dtype=np.float32).reshape(3)

    if total_frames <= 0:
        return RecoverExecutionPlan(
            schedule=np.zeros((0, 3), dtype=np.float32),
            source_frame_schedule=np.zeros((0,), dtype=np.int32),
            bridge_frame_count=0,
            replay_start_frame=int(recover_window.start),
            meta={
                'recover_mode': 'motion_plan',
                'recover_strategy': 'direct_joint_reset',
                'replay_removed': True,
                'planner_status': 'empty_schedule',
                'gripper_policy': 'hold_from_source_frame_schedule',
            },
        )

    recover_meta: dict[str, Any] = {
        'recover_mode': 'motion_plan',
        'recover_strategy': 'direct_joint_reset',
        'replay_removed': True,
        'gripper_policy': 'hold_from_source_frame_schedule',
        'bridge_frame_count': int(total_frames),
    }

    fallback_meta_base: dict[str, Any] = {
        **recover_meta,
        'recover_mode': 'motion_plan',
        'recover_strategy': 'direct_joint_reset',
        'replay_removed': False,
        'gripper_policy': 'source_replay',
        'planner_status': 'fallback_legacy',
    }

    if motion_plan_ctx is None:
        return _build_legacy_recover_execution_plan(
            source_recover_template,
            recover_window=recover_window,
            anchor_xyz=anchor,
            max_step_xy=max_step_xy,
            max_step_z=max_step_z,
            min_bridge_frame_count=min_bridge_frame_count,
            meta={
                **fallback_meta_base,
                'planner_fallback_reason': 'missing planner ctx',
            },
        )

    active_side = motion_plan_adapter._resolve_active_side(motion_plan_ctx, motion_plan_active_arm)
    if motion_plan_seed_joint_row is not None:
        seed_active_q = motion_plan_adapter._extract_active_qpos(
            motion_plan_ctx,
            np.asarray(motion_plan_seed_joint_row, dtype=np.float32),
            active_side,
        )
        seed_meta = {
            'seed_joint_shape': list(np.asarray(motion_plan_seed_joint_row, dtype=np.float32).reshape(-1).shape),
            'seed_source': 'source_joint_state',
        }
        if seed_active_q is None:
            seed_meta = {
                'reason': '无法从 motion_plan_seed_joint_row 提取 active_q',
                'seed_joint_shape': list(np.asarray(motion_plan_seed_joint_row, dtype=np.float32).reshape(-1).shape),
                'seed_source': 'source_joint_state',
            }
    else:
        seed_active_q, seed_meta = motion_plan_adapter._solve_seed_active_q_from_endpose_row(
            motion_plan_ctx,
            None if motion_plan_seed_endpose_row is None else np.asarray(motion_plan_seed_endpose_row, dtype=np.float32),
            active_side,
        )
    if seed_active_q is None:
        if motion_plan_target_joint_row is None:
            goal_q = _build_reset_joint_goal_from_ctx(motion_plan_ctx, active_side)
            return _build_endpose_linear_joint_reset_fallback(
                recover_window=recover_window,
                anchor_xyz=anchor,
                motion_plan_ctx=motion_plan_ctx,
                active_side=active_side,
                goal_q=goal_q,
                reason=str(seed_meta.get('reason', 'recover seed IK failed')),
                planner_meta={
                    'stage': 'recover',
                    'mode': 'motion_plan',
                    'planner_goal_type': 'joint_reset',
                    'planner_target_mode': 'joint_reset',
                    'planner_reset_joint_target': np.asarray(goal_q, dtype=np.float32).tolist(),
                    'planner_reset_joint_dim': int(goal_q.shape[0]),
                    **dict(seed_meta),
                },
            )
        return _build_legacy_recover_execution_plan(
            source_recover_template,
            recover_window=recover_window,
            anchor_xyz=anchor,
            max_step_xy=max_step_xy,
            max_step_z=max_step_z,
            min_bridge_frame_count=min_bridge_frame_count,
            meta={
                **fallback_meta_base,
                'planner_fallback_reason': str(seed_meta.get('reason', 'recover seed IK failed')),
                'planner_meta': dict(seed_meta),
            },
        )

    yml_path = motion_plan_adapter._resolve_curobo_yml_path(motion_plan_ctx)
    if not yml_path:
        return _build_legacy_recover_execution_plan(
            source_recover_template,
            recover_window=recover_window,
            anchor_xyz=anchor,
            max_step_xy=max_step_xy,
            max_step_z=max_step_z,
            min_bridge_frame_count=min_bridge_frame_count,
            meta={
                **fallback_meta_base,
                'planner_fallback_reason': '未找到可用 curobo.yml',
                'planner_meta': dict(seed_meta),
            },
        )

    robot_pose = getattr(motion_plan_ctx, f'ik_robot_pose_{active_side}', None)
    if robot_pose is None:
        return _build_legacy_recover_execution_plan(
            source_recover_template,
            recover_window=recover_window,
            anchor_xyz=anchor,
            max_step_xy=max_step_xy,
            max_step_z=max_step_z,
            min_bridge_frame_count=min_bridge_frame_count,
            meta={
                **fallback_meta_base,
                'planner_fallback_reason': f'缺少 ik_robot_pose_{active_side}',
                'planner_meta': dict(seed_meta),
            },
        )

    active_joint_names = motion_plan_adapter._get_active_joint_names(motion_plan_ctx)
    planner, planner_cache_hit = motion_plan_adapter._get_or_create_planner(
        robot_pose=np.asarray(robot_pose, dtype=np.float64).reshape(-1),
        active_joint_names=active_joint_names,
        yml_path=yml_path,
    )

    target_joint_source = str(motion_plan_target_joint_source or 'source_joint_state')
    target_active_q = None
    if motion_plan_target_joint_row is not None:
        target_active_q = motion_plan_adapter._extract_active_qpos(
            motion_plan_ctx,
            np.asarray(motion_plan_target_joint_row, dtype=np.float32),
            active_side,
        )
        if target_active_q is None:
            return _build_legacy_recover_execution_plan(
                source_recover_template,
                recover_window=recover_window,
                anchor_xyz=anchor,
                max_step_xy=max_step_xy,
                max_step_z=max_step_z,
                min_bridge_frame_count=min_bridge_frame_count,
                meta={
                    **fallback_meta_base,
                    'planner_fallback_reason': '无法从 motion_plan_target_joint_row 提取 active_q',
                    'planner_meta': {
                        **seed_meta,
                        'target_joint_shape': list(np.asarray(motion_plan_target_joint_row, dtype=np.float32).reshape(-1).shape),
                        'target_joint_source': target_joint_source,
                    },
                },
            )

    if target_active_q is not None:
        goal_q = np.asarray(target_active_q, dtype=np.float32)
        plan_result = planner.plan_joint_path(np.asarray(seed_active_q, dtype=np.float32), goal_q)
        common_meta = motion_plan_adapter._build_motion_plan_meta(
            meta={
                'stage': 'recover',
                'mode': 'motion_plan',
                'planner_goal_type': 'joint_target',
            },
            planner_cache_hit=planner_cache_hit,
            target_mode='joint_target',
            yml_path=yml_path,
            active_side=active_side,
            seed_meta=seed_meta,
            extra={
                'recover_target_frame': (None if motion_plan_target_frame is None else int(motion_plan_target_frame)),
                'planner_target_active_q': np.asarray(goal_q, dtype=np.float32).tolist(),
                'target_joint_source': target_joint_source,
            },
        )
        recover_meta.update({
            'recover_strategy': 'joint_target',
            'gripper_policy': 'hold_from_recover_source_frame_schedule',
            'target_joint_source': target_joint_source,
        })
        fallback_meta_base.update({
            'recover_strategy': 'joint_target',
        })
    else:
        goal_q = _build_reset_joint_goal_from_seed_q(seed_active_q)
        plan_result = planner.plan_joint_path(np.asarray(seed_active_q, dtype=np.float32), goal_q)
        common_meta = motion_plan_adapter._build_motion_plan_meta(
            meta={
                'stage': 'recover',
                'mode': 'motion_plan',
                'planner_goal_type': 'joint_reset',
            },
            planner_cache_hit=planner_cache_hit,
            target_mode='joint_reset',
            yml_path=yml_path,
            active_side=active_side,
            seed_meta=seed_meta,
            extra={
                'planner_reset_joint_target': np.asarray(goal_q, dtype=np.float32).tolist(),
                'planner_reset_joint_dim': int(goal_q.shape[0]),
            },
        )
    status = str(plan_result.get('status', 'Fail'))
    if status.lower() != 'success':
        reason = str(plan_result.get('reason', 'planner failed'))
        fallback_extra = {
            'reason': reason,
        }
        if motion_plan_target_frame is not None:
            fallback_extra['recover_target_frame'] = int(motion_plan_target_frame)
        if motion_plan_target_joint_row is not None:
            fallback_extra['target_joint_source'] = target_joint_source
            fallback_extra['target_joint_shape'] = list(np.asarray(motion_plan_target_joint_row, dtype=np.float32).reshape(-1).shape)
        return _build_endpose_linear_joint_reset_fallback(
            recover_window=recover_window,
            anchor_xyz=anchor,
            motion_plan_ctx=motion_plan_ctx,
            active_side=active_side,
            goal_q=goal_q,
            reason=reason,
            planner_meta={
                **common_meta,
                **fallback_extra,
            },
        )

    joint_path = np.asarray(plan_result.get('position', np.zeros((0, goal_q.shape[0]), dtype=np.float32)), dtype=np.float32)
    if joint_path.ndim != 2 or joint_path.shape[0] == 0:
        reason = 'planner 返回空 joint path'
        return _build_endpose_linear_joint_reset_fallback(
            recover_window=recover_window,
            anchor_xyz=anchor,
            motion_plan_ctx=motion_plan_ctx,
            active_side=active_side,
            goal_q=goal_q,
            reason=reason,
            planner_meta={
                **common_meta,
                'reason': reason,
            },
        )

    source_frame_schedule = (
        np.full((max(total_frames, 0),), int(motion_plan_target_frame), dtype=np.int32)
        if motion_plan_target_frame is not None
        else np.full((max(total_frames, 0),), max(int(recover_window.start) - 1, 0), dtype=np.int32)
    )
    sampled_joint_path, schedule = motion_plan_adapter._joint_path_to_xyz_schedule(
        motion_plan_ctx,
        joint_path=joint_path,
        target_len=total_frames,
        active_side=active_side,
        anchor_xyz=anchor,
        include_anchor_frame=True,
    )
    recover_meta.update({
        'planner_status': 'success',
        'planner_backend': 'curobo',
        'planner_meta': {
            **common_meta,
            'planner_joint_path_steps': int(joint_path.shape[0]),
            'planner_resampled_steps': int(sampled_joint_path.shape[0]),
        },
    })
    return RecoverExecutionPlan(
        schedule=np.asarray(schedule, dtype=np.float32),
        source_frame_schedule=source_frame_schedule,
        bridge_frame_count=int(total_frames),
        replay_start_frame=int(recover_window.start + total_frames),
        meta=recover_meta,
        joint_path_schedule=np.asarray(sampled_joint_path, dtype=np.float32),
    )


def build_recover_execution_plan(
    source_recover_template: np.ndarray,
    *,
    recover_window: RecoverStageWindow,
    anchor_xyz: np.ndarray,
    max_step_xy: float,
    max_step_z: float,
    min_bridge_frame_count: int = 1,
    mode: str = 'legacy',
    motion_plan_ctx=None,
    motion_plan_target_rpy_schedule: np.ndarray | None = None,
    motion_plan_seed_endpose_row: np.ndarray | None = None,
    motion_plan_seed_joint_row: np.ndarray | None = None,
    motion_plan_target_joint_row: np.ndarray | None = None,
    motion_plan_target_joint_source: str = 'source_joint_state',
    motion_plan_target_frame: int | None = None,
    motion_plan_active_arm: str | None = None,
) -> RecoverExecutionPlan:
    source_template = np.asarray(source_recover_template, dtype=np.float32)
    if source_template.ndim != 2 or source_template.shape[1] < 3:
        raise ValueError(f'source_recover_template 必须是 (T,3+) 轨迹，当前 shape={source_template.shape}')
    if int(source_template.shape[0]) == 0:
        return RecoverExecutionPlan(
            schedule=np.zeros((0, 3), dtype=np.float32),
            source_frame_schedule=np.zeros((0,), dtype=np.int32),
            bridge_frame_count=0,
            replay_start_frame=int(recover_window.start),
            meta={'recover_mode': str(mode or 'legacy')},
        )

    branch_mode = str(mode or 'legacy').strip().lower()
    if branch_mode == 'motion_plan':
        return _build_direct_motion_plan_recover(
            source_recover_template,
            recover_window=recover_window,
            anchor_xyz=anchor_xyz,
            max_step_xy=max_step_xy,
            max_step_z=max_step_z,
            min_bridge_frame_count=min_bridge_frame_count,
            motion_plan_ctx=motion_plan_ctx,
            motion_plan_seed_endpose_row=motion_plan_seed_endpose_row,
            motion_plan_seed_joint_row=motion_plan_seed_joint_row,
            motion_plan_target_joint_row=motion_plan_target_joint_row,
            motion_plan_target_joint_source=str(motion_plan_target_joint_source or 'source_joint_state'),
            motion_plan_target_frame=motion_plan_target_frame,
            motion_plan_active_arm=motion_plan_active_arm,
        )

    return _build_legacy_recover_execution_plan(
        source_recover_template,
        recover_window=recover_window,
        anchor_xyz=anchor_xyz,
        max_step_xy=max_step_xy,
        max_step_z=max_step_z,
        min_bridge_frame_count=min_bridge_frame_count,
        meta={
            'recover_mode': str(branch_mode or 'legacy'),
        },
    )


def build_recover_schedule(
    source_recover_template: np.ndarray,
    *,
    anchor_xyz: np.ndarray,
    recover_window: RecoverStageWindow,
    max_step_xy: float,
    max_step_z: float,
    min_bridge_frame_count: int = 1,
    mode: str = 'legacy',
    motion_plan_ctx=None,
    motion_plan_target_rpy_schedule: np.ndarray | None = None,
    motion_plan_seed_endpose_row: np.ndarray | None = None,
    motion_plan_seed_joint_row: np.ndarray | None = None,
    motion_plan_target_joint_row: np.ndarray | None = None,
    motion_plan_target_joint_source: str = 'source_joint_state',
    motion_plan_target_frame: int | None = None,
    motion_plan_active_arm: str | None = None,
) -> np.ndarray:
    return build_recover_execution_plan(
        source_recover_template,
        recover_window=recover_window,
        anchor_xyz=anchor_xyz,
        max_step_xy=max_step_xy,
        max_step_z=max_step_z,
        min_bridge_frame_count=min_bridge_frame_count,
        mode=mode,
        motion_plan_ctx=motion_plan_ctx,
        motion_plan_target_rpy_schedule=motion_plan_target_rpy_schedule,
        motion_plan_seed_endpose_row=motion_plan_seed_endpose_row,
        motion_plan_seed_joint_row=motion_plan_seed_joint_row,
        motion_plan_target_joint_row=motion_plan_target_joint_row,
        motion_plan_target_joint_source=str(motion_plan_target_joint_source or 'source_joint_state'),
        motion_plan_target_frame=motion_plan_target_frame,
        motion_plan_active_arm=motion_plan_active_arm,
    ).schedule


def build_recover_source_frame_schedule(*, recover_window: RecoverStageWindow) -> np.ndarray:
    if int(recover_window.length) <= 0:
        return np.zeros((0,), dtype=np.int32)
    return np.arange(int(recover_window.start), int(recover_window.end), dtype=np.int32)


def apply_recover_execution_plan(
    generated: np.ndarray,
    *,
    ctx,
    source_demo: dict[str, Any],
    stage_plan,
    ee_slice: slice,
    anchor_xyz: np.ndarray,
    target_rpy_schedule: np.ndarray,
    seed_endpose_row: np.ndarray,
    resolved_active_arm: str,
) -> np.ndarray:
    """把 recover 阶段写入全长 EE schedule。

    recover 的 bridge/replay/motion-plan 细节归 recover 阶段模块负责；任务主链只提供
    当前 anchor、planner seed 与 active arm。
    """
    updated = np.asarray(generated, dtype=np.float32).copy()
    recover_window = build_recover_stage_window(stage_plan)
    if recover_window is None:
        return updated
    source_recover_template = build_source_recover_template(
        source_demo,
        recover_window=recover_window,
        ee_slice=ee_slice,
    )
    recover_plan = build_recover_execution_plan(
        source_recover_template,
        recover_window=recover_window,
        anchor_xyz=np.asarray(anchor_xyz, dtype=np.float32),
        max_step_xy=float(getattr(ctx, 'dynamic_recover_max_step_xy', getattr(ctx, 'dynamic_follow_max_step_xy', 0.040)) or 0.040),
        max_step_z=float(getattr(ctx, 'dynamic_recover_max_step_z', getattr(ctx, 'dynamic_hit_recover_step', 0.020)) or 0.020),
        min_bridge_frame_count=int(getattr(ctx, 'dynamic_recover_min_bridge_frame_count', 1) or 1),
        mode=str(getattr(ctx, 'dynamic_recover_mode', 'legacy') or 'legacy').strip().lower() or 'legacy',
        motion_plan_ctx=ctx,
        motion_plan_target_rpy_schedule=np.asarray(target_rpy_schedule, dtype=np.float32),
        motion_plan_seed_endpose_row=np.asarray(seed_endpose_row, dtype=np.float32),
        motion_plan_active_arm=str(resolved_active_arm),
    )
    recover_schedule = np.asarray(recover_plan.schedule, dtype=np.float32)
    if int(recover_schedule.shape[0]) != int(recover_window.length):
        raise ValueError(
            f'recover schedule 长度与 source motion3 窗口不一致: recover={recover_schedule.shape[0]} motion3={recover_window.length}'
        )
    for local_step_idx, source_frame_idx in enumerate(range(int(recover_window.start), int(recover_window.end))):
        updated[int(source_frame_idx)] = np.asarray(recover_schedule[int(local_step_idx)], dtype=np.float32)
    return updated


__all__ = [
    'RecoverExecutionPlan',
    'RecoverStageWindow',
    'build_recover_execution_plan',
    'build_recover_stage_window',
    'build_recover_schedule',
    'build_recover_source_frame_schedule',
    'build_source_recover_template',
    'resolve_recover_bridge_frame_count',
    'apply_recover_execution_plan',
]
