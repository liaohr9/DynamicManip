"""BBHL loop1 acceptance 专属动态运行时。

这个文件从通用 dynamic runtime 拷贝而来，只承载 loop1 后续会变化的物块运动
和 interact 编排；目标轨迹、stage runtime、通用 follow/interact/recover 仍复用共享模块。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from utils.augment.common_stages import interact as interact_stage, recover as recover_stage
from utils.demo import dynamic_stage_runtime, dynamic_target_runtime, dynamic_trajectory_edit, stage_scene_runtime


def _joint_state_row_for_source_frame(parsed_source, ctx, frame_idx: int) -> np.ndarray | None:
    candidates = [getattr(parsed_source, 'source_joint_state', None), getattr(ctx, '_source_joint_state', None)]
    for candidate in candidates:
        if candidate is None:
            continue
        arr = np.asarray(candidate, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] == 0:
            continue
        idx = int(np.clip(int(frame_idx), 0, arr.shape[0] - 1))
        return np.asarray(arr[idx], dtype=np.float32)
    return None


def _bbhd_recover_movingboal_home_joint_row(ctx, source_joint_row: np.ndarray | None, *, active_arm: str) -> np.ndarray | None:
    """BBHD recover 对齐真机抓瓶归位：active arm 参考对侧臂姿态，并让第六关节额外减 pi。"""
    if source_joint_row is None:
        return None
    row = np.asarray(source_joint_row, dtype=np.float32).reshape(-1).copy()
    arm_dof = max(int(len(list(getattr(ctx, 'ik_revolute_joint_names', None) or [])) or int(getattr(ctx, 'ik_arm_dof', 6) or 6)), 6)
    active_side = str(active_arm or getattr(ctx, 'source_single_arm_active_side', 'right') or 'right').strip().lower()
    if row.size >= arm_dof * 2 + 2:
        ref_start = 0 if active_side == 'right' else arm_dof + 1
        target_start = arm_dof + 1 if active_side == 'right' else 0
        target_q = np.asarray(row[ref_start:ref_start + arm_dof], dtype=np.float32).copy()
        target_q[min(5, arm_dof - 1)] = float(target_q[min(5, arm_dof - 1)] - np.pi)
        bounds = list(getattr(ctx, '_ik_rev_bounds', None) or [])
        for idx in range(min(int(target_q.shape[0]), len(bounds))):
            bound = bounds[int(idx)]
            if bound is None:
                continue
            try:
                lo, hi = float(bound[0]), float(bound[1])
            except Exception:
                continue
            target_q[int(idx)] = float(np.clip(float(target_q[int(idx)]), lo, hi))
        row[target_start:target_start + arm_dof] = target_q[:arm_dof]
        return row.astype(np.float32)

    if row.size < arm_dof + 1:
        padded = np.zeros((arm_dof + 1,), dtype=np.float32)
        padded[: min(int(row.size), int(padded.size))] = row[: min(int(row.size), int(padded.size))]
        row = padded
    target_q = np.zeros((arm_dof,), dtype=np.float32)
    target_q[min(5, arm_dof - 1)] = float(-np.pi)
    row[:arm_dof] = target_q
    return row.astype(np.float32)


def _is_bbhd_no_legacy_recover_semantic(recover_target_semantic: str) -> bool:
    semantic = str(recover_target_semantic or '').strip().lower()
    return semantic in {
        'joint_reset_zero',
        'movingboal_home',
        'movingboal_recover_home',
        'active_arm_matches_inactive_arm_minus_joint6_pi',
        'right_arm_matches_left_arm_position_minus_joint6_pi_keep_source_gripper',
    }


def _annotate_and_enforce_strict_recover_plan(
    recover_plan: recover_stage.RecoverExecutionPlan,
    *,
    recover_target_semantic: str,
    recover_target_joint_source: str,
    recover_source_target_frame_reference: int | None,
    recover_planner_target_frame: int | None,
    strict_no_legacy_fallback: bool,
) -> None:
    """BBHD recover-zero 对齐 movingboal 主链：允许 endpose 直连兜底，但禁止回放源 recover。"""
    if not isinstance(recover_plan.meta, dict):
        return
    recover_plan.meta.update({
        'recover_target_semantic': str(recover_target_semantic),
        'recover_target_joint_source': str(recover_target_joint_source),
        'recover_source_target_frame_reference': None if recover_source_target_frame_reference is None else int(recover_source_target_frame_reference),
        'recover_planner_target_frame': recover_planner_target_frame,
        'strict_no_legacy_fallback': bool(strict_no_legacy_fallback),
        'strict_reference_task': 'movingboal_mainline_recover',
    })
    if not bool(strict_no_legacy_fallback):
        return
    planner_status = str(recover_plan.meta.get('planner_status', '') or '').strip().lower()
    replay_removed = bool(recover_plan.meta.get('replay_removed', False))
    if planner_status == 'fallback_legacy' or not replay_removed:
        raise RuntimeError(f"BBHD recover 禁止 fallback legacy/source replay；recover_meta={recover_plan.meta}")


@dataclass(frozen=True)
class DynamicReferenceWorkspaceConfig:
    min_shift_xy: float
    sampling_mode: str
    block_motion_x_min: float
    block_motion_x_max: float
    block_motion_y_min: float
    block_motion_y_max: float
    target_x_margin: float
    target_y_margin: float
    target_y_max: float
    block_half_center_margin: float
    block_speed_min: float
    block_speed_max: float
    block_left_start_x_min: float
    block_left_start_x_max: float
    block_right_start_x_min: float
    block_right_start_x_max: float
    block_start_y_min: float
    block_start_y_max: float
    direction_tilt_degree: float
    motion_direction_candidate_count: int



@dataclass(frozen=True)
class DynamicFollowLoopRuntimeResult:
    """动态 follow/interact/recover 主体的聚合结果。

    这个对象刻意只表达动态主链运行时产物，避免 augment_two_stage.py 继续
    手写循环汇总、事件触发、recover 拼接和 scene spec 组装。
    """
    moving_target_schedule: dynamic_target_runtime.MovingTargetSchedule
    moving_target_schedules: tuple[dynamic_target_runtime.MovingTargetSchedule, ...]
    moving_target_cycle_summaries: list[dict[str, object]]
    target_translation_schedule: np.ndarray
    target_rotation_schedule: np.ndarray
    target_world_xyz_schedule: np.ndarray
    follow_spec: dynamic_trajectory_edit.FollowEditSpec
    follow_reference_offset_xy: np.ndarray
    follow_ee_target_world_schedule: np.ndarray
    trajectory_result: dynamic_trajectory_edit.DynamicTrajectoryEditResult
    dynamic_stage_plan: dynamic_stage_runtime.DynamicStagePlan
    async_scene_spec: stage_scene_runtime.AsynchronousSceneEditSpec
    dynamic_mode: str
    source_frame_schedule: np.ndarray
    follow_cycle_count: int
    loop_follow_frame_ranges: tuple[tuple[int, int], ...]
    loop_interact_frame_ranges: tuple[tuple[int, int], ...]
    commit_frame_ranges: tuple[tuple[int, int], ...]
    hover_frame_ranges: tuple[tuple[int, int], ...]
    recover_frame_range: tuple[int, int]
    initial_interact_frame_range: tuple[int, int] | None
    recover_bridge_frame_count: int
    recover_replay_start_frame: int
    recover_plan_meta: dict[str, Any]
    recover_replay_source_frame_range: tuple[int, int]

    def to_legacy_bundle(self, *, target_dynamic_edit_result=None, target_dynamic_asset=None) -> dict[str, Any]:
        """返回旧主链仍消费的 dict 形态。

        迁移期下游还按 dict 读取；把转换集中在这里，可以继续削弱神类闭包。
        """
        return {
            'moving_target_schedule': self.moving_target_schedule,
            'moving_target_schedules': tuple(self.moving_target_schedules),
            'moving_target_cycle_summaries': self.moving_target_cycle_summaries,
            'target_translation_schedule': self.target_translation_schedule,
            'target_rotation_schedule': self.target_rotation_schedule,
            'target_world_xyz_schedule': self.target_world_xyz_schedule,
            'follow_spec': self.follow_spec,
            'follow_reference_offset_xy': self.follow_reference_offset_xy,
            'follow_ee_target_world_schedule': self.follow_ee_target_world_schedule,
            'trajectory_result': self.trajectory_result,
            'dynamic_stage_plan': self.dynamic_stage_plan,
            'target_dynamic_edit_result': target_dynamic_edit_result,
            'target_dynamic_asset': target_dynamic_asset,
            'async_scene_spec': self.async_scene_spec,
            'dynamic_mode': self.dynamic_mode,
            'source_frame_schedule': self.source_frame_schedule,
            'follow_cycle_count': int(self.follow_cycle_count),
            'loop_follow_frame_ranges': tuple(self.loop_follow_frame_ranges),
            'loop_interact_frame_ranges': tuple(self.loop_interact_frame_ranges),
            'commit_frame_ranges': tuple(self.commit_frame_ranges),
            'hover_frame_ranges': tuple(self.hover_frame_ranges),
            'recover_frame_range': tuple(self.recover_frame_range),
            'initial_interact_frame_range': self.initial_interact_frame_range,
            'recover_bridge_frame_count': int(self.recover_bridge_frame_count),
            'recover_replay_start_frame': int(self.recover_replay_start_frame),
            'recover_plan_meta': dict(self.recover_plan_meta),
            'recover_replay_source_frame_range': tuple(self.recover_replay_source_frame_range),
        }


@dataclass(frozen=True)
class DynamicFollowRuntimeConfig:
    follow_spec: dynamic_trajectory_edit.FollowEditSpec
    follow_branch_mode: str
    recover_branch_mode: str
    settle_threshold_xy: float
    hover_height: float
    hover_frame_count: int
    post_stop_follow_frames: int
    settle_max_extra_frames: int


def ctx_scalar(ctx, name: str, default, cast_fn=float):
    value = getattr(ctx, name, None)
    if value is None or value == '':
        return default
    try:
        return cast_fn(value)
    except Exception:
        return default


def _dynamic_target_request_seed(
    ctx,
    *,
    source_demo_idx: int,
    cycle_idx: int = 0,
    request_slot: int = 0,
    seed_retry_idx: int = 0,
    stream_offset: int = 0,
) -> int:
    """为动态 target 采样显式混入 request slot / retry 维度。"""
    seed = (
        int(getattr(ctx, 'dynamic_target_seed', 0) or 0)
        + int(source_demo_idx) * 9973
        + int(cycle_idx) * 7919
        + int(request_slot) * 104729
        + int(seed_retry_idx) * 130363
        + int(stream_offset)
    )
    return int(seed) & 0xFFFFFFFF


def dynamic_target_request_rng(
    ctx,
    *,
    source_demo_idx: int,
    cycle_idx: int = 0,
    request_slot: int = 0,
    seed_retry_idx: int = 0,
    stream_offset: int = 0,
) -> np.random.Generator:
    return np.random.default_rng(_dynamic_target_request_seed(
        ctx,
        source_demo_idx=int(source_demo_idx),
        cycle_idx=int(cycle_idx),
        request_slot=int(request_slot),
        seed_retry_idx=int(seed_retry_idx),
        stream_offset=int(stream_offset),
    ))


def reference_workspace_config_from_ctx(ctx) -> DynamicReferenceWorkspaceConfig:
    return DynamicReferenceWorkspaceConfig(
        min_shift_xy=float(ctx_scalar(ctx, 'dynamic_reference_min_shift_xy', 0.02, float)),
        sampling_mode=str(getattr(ctx, 'dynamic_target_sampling_mode', 'expert_workspace') or 'expert_workspace').strip().lower(),
        block_motion_x_min=float(ctx_scalar(ctx, 'dynamic_reference_block_motion_x_min', -0.25, float)),
        block_motion_x_max=float(ctx_scalar(ctx, 'dynamic_reference_block_motion_x_max', 0.18, float)),
        block_motion_y_min=float(ctx_scalar(ctx, 'dynamic_reference_block_motion_y_min', 0.03, float)),
        block_motion_y_max=float(ctx_scalar(ctx, 'dynamic_reference_block_motion_y_max', 0.18, float)),
        target_x_margin=float(ctx_scalar(ctx, 'dynamic_reference_target_x_margin', 0.0, float)),
        target_y_margin=float(ctx_scalar(ctx, 'dynamic_reference_target_y_margin', 0.0, float)),
        target_y_max=float(ctx_scalar(ctx, 'dynamic_reference_target_y_max', 0.18, float)),
        block_half_center_margin=float(ctx_scalar(ctx, 'dynamic_reference_block_half_center_margin', 0.005, float)),
        block_speed_min=float(ctx_scalar(ctx, 'dynamic_reference_block_speed_min', 0.022, float)),
        block_speed_max=float(ctx_scalar(ctx, 'dynamic_reference_block_speed_max', 0.036, float)),
        block_left_start_x_min=float(ctx_scalar(ctx, 'dynamic_reference_block_left_start_x_min', -0.07, float)),
        block_left_start_x_max=float(ctx_scalar(ctx, 'dynamic_reference_block_left_start_x_max', 0.01, float)),
        block_right_start_x_min=float(ctx_scalar(ctx, 'dynamic_reference_block_right_start_x_min', 0.04, float)),
        block_right_start_x_max=float(ctx_scalar(ctx, 'dynamic_reference_block_right_start_x_max', 0.10, float)),
        block_start_y_min=float(ctx_scalar(ctx, 'dynamic_reference_block_start_y_min', 0.00, float)),
        block_start_y_max=float(ctx_scalar(ctx, 'dynamic_reference_block_start_y_max', 0.095, float)),
        direction_tilt_degree=float(ctx_scalar(ctx, 'dynamic_reference_direction_tilt_degree', 25.0, float)),
        motion_direction_candidate_count=max(1, int(ctx_scalar(ctx, 'dynamic_reference_motion_direction_candidate_count', 8, int))),
    )


def _estimate_motion_runway_distance(position_xy: np.ndarray, direction_xy: np.ndarray, config: DynamicReferenceWorkspaceConfig) -> float:
    position_xy = np.asarray(position_xy, dtype=np.float64).reshape(2)
    direction_xy = np.asarray(direction_xy, dtype=np.float64).reshape(2)
    norm = float(np.linalg.norm(direction_xy))
    if norm <= 1e-8:
        return 0.0
    direction_xy = direction_xy / norm
    candidate_distances = []
    bounds = (
        (float(config.block_motion_x_min), float(config.block_motion_x_max)),
        (float(config.block_motion_y_min), float(config.block_motion_y_max)),
    )
    for axis, axis_bounds in enumerate(bounds):
        component = float(direction_xy[axis])
        if abs(component) <= 1e-8:
            continue
        boundary = float(axis_bounds[1] if component > 0.0 else axis_bounds[0])
        distance = (boundary - float(position_xy[axis])) / component
        if distance >= 0.0:
            candidate_distances.append(float(distance))
    if not candidate_distances:
        return 0.0
    return float(max(0.0, min(candidate_distances)))


def sample_reference_block_motion(
    *,
    source_demo_idx: int,
    cycle_idx: int,
    request_slot: int = 0,
    seed_retry_idx: int = 0,
    current_anchor_world: np.ndarray,
    config: DynamicReferenceWorkspaceConfig,
    seed: int,
) -> dict[str, Any]:
    """按专家脚本的起点/速度/方向约束采样物块运动，只影响 target schedule。"""
    current_anchor = np.asarray(current_anchor_world, dtype=np.float32).reshape(3)
    # 这里显式混入 request slot / retry 维度；否则单源 episode 下 cycle0 的专家式物块轨迹会跨样本复用同一个 RNG。
    rng_seed = (
        int(seed)
        + int(source_demo_idx) * 9973
        + int(cycle_idx) * 7919
        + int(request_slot) * 104729
        + int(seed_retry_idx) * 130363
    )
    rng = np.random.default_rng(int(rng_seed))
    speed_min, speed_max = sorted([float(config.block_speed_min), float(config.block_speed_max)])
    block_speed = float(rng.uniform(speed_min, speed_max)) if abs(speed_max - speed_min) > 1e-8 else float(speed_min)
    start_side = 'left' if float(rng.uniform()) < 0.5 else 'right'
    if start_side == 'left':
        x_min, x_max = sorted([float(config.block_left_start_x_min), float(config.block_left_start_x_max)])
        base_angle = 0.0
    else:
        x_min, x_max = sorted([float(config.block_right_start_x_min), float(config.block_right_start_x_max)])
        base_angle = float(np.pi)
    y_min, y_max = sorted([float(config.block_start_y_min), float(config.block_start_y_max)])
    start_world = current_anchor.copy()
    start_world[0] = float(rng.uniform(x_min, x_max))
    start_world[1] = float(rng.uniform(y_min, y_max))
    # 初始加载位置必须严格保留专家脚本的 start range；运动边界只用于后续 runway/轨迹约束，
    # 不能在这里把 y<0.03 的合法初始样本提前 clip 到 BLOCK_Y_BOUND 下界。

    tilt = float(np.deg2rad(float(config.direction_tilt_degree)))
    best_direction = None
    best_runway_sec = -1.0
    best_runway_distance = 0.0
    sample_count = max(1, int(config.motion_direction_candidate_count))
    for sample_idx in range(sample_count):
        angle = float(base_angle) if sample_idx == 0 else float(rng.uniform(float(base_angle) - tilt, float(base_angle) + tilt))
        direction = np.asarray([np.cos(angle), np.sin(angle)], dtype=np.float64)
        runway_distance = _estimate_motion_runway_distance(start_world[:2], direction, config)
        runway_sec = float(runway_distance / max(float(block_speed), 1e-8))
        if runway_sec > best_runway_sec:
            best_direction = direction
            best_runway_sec = runway_sec
            best_runway_distance = runway_distance
    if best_direction is None:
        best_direction = np.asarray([np.cos(base_angle), np.sin(base_angle)], dtype=np.float64)
        best_runway_sec = 0.0
        best_runway_distance = 0.0
    velocity_xy = np.asarray(best_direction, dtype=np.float64) * float(block_speed)
    return {
        'start_world': np.asarray(start_world, dtype=np.float32),
        'start_translation': np.asarray(start_world - current_anchor, dtype=np.float32),
        'block_speed': float(block_speed),
        'block_velocity_xy': np.asarray(velocity_xy, dtype=np.float32),
        'block_start_side': str(start_side),
        'block_direction_angle': float(np.arctan2(float(best_direction[1]), float(best_direction[0]))),
        'block_motion_runway_sec': float(best_runway_sec),
        'block_motion_runway_distance': float(best_runway_distance),
        'block_motion_target_corner': np.asarray(start_world[:2] + best_direction * float(best_runway_distance), dtype=np.float32),
        'rng_seed': int(rng_seed),
        'request_slot': int(request_slot),
        'seed_retry_idx': int(seed_retry_idx),
    }


def advance_reference_block_motion(start_world: np.ndarray, velocity_xy: np.ndarray, *, frame_offsets: np.ndarray, capture_frame_sec: float, config: DynamicReferenceWorkspaceConfig, clip_to_bounds: bool = True) -> np.ndarray:
    start = np.asarray(start_world, dtype=np.float32).reshape(3)
    velocity = np.asarray(velocity_xy, dtype=np.float32).reshape(2)
    offsets = np.asarray(frame_offsets, dtype=np.float32).reshape(-1)
    schedule = np.repeat(start[None, :], int(offsets.shape[0]), axis=0).astype(np.float32)
    if offsets.size == 0:
        return schedule
    delta_xy = offsets[:, None] * float(capture_frame_sec) * velocity[None, :]
    schedule[:, :2] = np.asarray(schedule[:, :2] + delta_xy, dtype=np.float32)
    if bool(clip_to_bounds):
        schedule[:, 0] = np.clip(schedule[:, 0], float(config.block_motion_x_min), float(config.block_motion_x_max))
        schedule[:, 1] = np.clip(schedule[:, 1], float(config.block_motion_y_min), float(config.block_motion_y_max))
    return schedule.astype(np.float32)


def _build_expert_like_first_cycle_target_plan(
    *,
    ctx,
    source_demo_idx: int,
    cycle_idx: int,
    request_slot: int = 0,
    seed_retry_idx: int = 0,
    current_target_anchor_world: np.ndarray,
    reference_config: DynamicReferenceWorkspaceConfig,
    capture_frame_sec: float,
    follow_stage_start: int,
    follow_frame_count: int,
    interact_frame_count: int,
) -> dict[str, Any]:
    motion = sample_reference_block_motion(
        source_demo_idx=int(source_demo_idx),
        cycle_idx=int(cycle_idx),
        request_slot=int(request_slot),
        seed_retry_idx=int(seed_retry_idx),
        current_anchor_world=np.asarray(current_target_anchor_world, dtype=np.float32),
        config=reference_config,
        seed=int(getattr(ctx, 'dynamic_target_seed', 0) or 0),
    )
    follow_offsets = np.arange(
        int(follow_stage_start),
        int(follow_stage_start) + max(int(follow_frame_count), 1),
        dtype=np.float32,
    )
    follow_world_schedule = advance_reference_block_motion(
        motion['start_world'],
        motion['block_velocity_xy'],
        frame_offsets=follow_offsets,
        capture_frame_sec=float(capture_frame_sec),
        config=reference_config,
        clip_to_bounds=False,
    )
    interact_offsets = np.arange(
        int(follow_stage_start) + max(int(follow_frame_count), 1),
        int(follow_stage_start) + max(int(follow_frame_count), 1) + max(int(interact_frame_count), 0),
        dtype=np.float32,
    )
    interact_world_schedule = advance_reference_block_motion(
        motion['start_world'],
        motion['block_velocity_xy'],
        frame_offsets=interact_offsets,
        capture_frame_sec=float(capture_frame_sec),
        config=reference_config,
        clip_to_bounds=False,
    )
    prefix_offsets = np.arange(max(int(follow_stage_start), 0), dtype=np.float32)
    prefix_world_schedule = advance_reference_block_motion(
        motion['start_world'],
        motion['block_velocity_xy'],
        frame_offsets=prefix_offsets,
        capture_frame_sec=float(capture_frame_sec),
        config=reference_config,
        clip_to_bounds=False,
    )
    start_translation = np.asarray(motion['start_translation'], dtype=np.float32)
    target_terminal_world = np.asarray(
        interact_world_schedule[-1] if int(interact_world_schedule.shape[0]) > 0 else follow_world_schedule[-1],
        dtype=np.float32,
    )
    terminal_translation = np.asarray(target_terminal_world - np.asarray(current_target_anchor_world, dtype=np.float32).reshape(3), dtype=np.float32)
    moving_target_spec = dynamic_target_runtime.MovingTargetScheduleSpec.from_inputs(
        kind='linear',
        start_frame=0,
        end_frame=max(int(follow_stage_start) + int(follow_frame_count) + int(interact_frame_count) - 1, 0),
        start_translation=start_translation,
        end_translation=terminal_translation,
        waypoints=[],
        jitter_scale=0.0,
        seed=int(motion['rng_seed']),
        meta={
            'source': 'bbhl_loop1_dynamic_runtime.expert_like_block_motion',
            'source_demo_idx': int(source_demo_idx),
            'cycle_idx': int(cycle_idx),
            'request_slot': int(request_slot),
            'seed_retry_idx': int(seed_retry_idx),
            'motion_profile': 'expert_like_grasp_start_target_motion',
            'target_motion_start_frame': 0,
            'start_frame_semantics': 'target_starts_moving_at_first_grasp_frame',
            'reference_env': 'beat_block_hammer_dynamic_loopbreaker_model',
            'block_speed_range_mps': [float(reference_config.block_speed_min), float(reference_config.block_speed_max)],
            'block_speed_mps': float(motion['block_speed']),
            'block_velocity_xy_mps': np.asarray(motion['block_velocity_xy'], dtype=np.float32).tolist(),
            'block_start_side': str(motion['block_start_side']),
            'block_direction_angle_rad': float(motion['block_direction_angle']),
            'block_direction_tilt_degree': float(reference_config.direction_tilt_degree),
            'block_motion_candidate_count': int(reference_config.motion_direction_candidate_count),
            'rng_seed': int(motion['rng_seed']),
            'block_motion_runway_sec': float(motion['block_motion_runway_sec']),
            'block_motion_runway_distance_m': float(motion['block_motion_runway_distance']),
            'clip_to_expert_bounds_during_schedule': False,
            'bounds_note': 'bounds are used for expert-like direction/runway selection; DynamicAug keeps the replayed source-scene coordinate frame without clipping.',
            'block_motion_target_corner_xy_m': np.asarray(motion['block_motion_target_corner'], dtype=np.float32).tolist(),
            'block_bounds_x_m': [float(reference_config.block_motion_x_min), float(reference_config.block_motion_x_max)],
            'block_bounds_y_m': [float(reference_config.block_motion_y_min), float(reference_config.block_motion_y_max)],
            'block_start_world_xyz_m': np.asarray(motion['start_world'], dtype=np.float32).tolist(),
            'follow_start_frame': int(follow_stage_start),
            'follow_frame_count': int(follow_frame_count),
            'interact_frame_count': int(interact_frame_count),
            'follow_phase_target_semantics': 'continue_expert_like_motion_through_follow1',
            'interact_phase_target_semantics': 'continue_expert_like_motion_through_interact1',
            'robot_behavior_note': 'target schedule changes only; follow/recover motion-plan calls are unchanged.',
            'capture_frame_sec': float(capture_frame_sec),
        },
    )
    moving_target_schedule = dynamic_target_runtime.build_moving_target_schedule(moving_target_spec)
    expected_pose_count = int(prefix_world_schedule.shape[0]) + int(follow_world_schedule.shape[0]) + int(interact_world_schedule.shape[0])
    if expected_pose_count == int(moving_target_schedule.translation_array().shape[0]):
        poses = []
        combined_world_schedule = np.concatenate([prefix_world_schedule, follow_world_schedule, interact_world_schedule], axis=0).astype(np.float32)
        combined_translation_schedule = np.asarray(combined_world_schedule - np.asarray(current_target_anchor_world, dtype=np.float32).reshape(1, 3), dtype=np.float32)
        follow_end_frame = int(follow_stage_start) + int(follow_frame_count)
        for local_idx, frame_idx in enumerate(range(int(moving_target_spec.start_frame), int(moving_target_spec.end_frame) + 1)):
            if int(frame_idx) < int(follow_stage_start):
                phase = 'grasp_prefix'
            elif int(frame_idx) < int(follow_end_frame):
                phase = 'follow1'
            else:
                phase = 'interact1'
            poses.append(
                dynamic_target_runtime.MovingTargetPose(
                    frame_idx=int(frame_idx),
                    translation=np.asarray(combined_translation_schedule[local_idx], dtype=np.float32),
                    rotation=None,
                    meta={
                        'schedule_kind': 'expert_like_constant_velocity',
                        'phase': str(phase),
                    },
                )
            )
        moving_target_schedule = dynamic_target_runtime.MovingTargetSchedule(spec=moving_target_spec, poses=tuple(poses))
    return {
        'motion': motion,
        'moving_target_schedule': moving_target_schedule,
        'prefix_world_schedule': prefix_world_schedule,
        'follow_world_schedule': follow_world_schedule,
        'interact_world_schedule': interact_world_schedule,
        'start_translation': start_translation,
        'terminal_translation': terminal_translation,
    }


def sample_reference_target(
    *,
    current_anchor_world: np.ndarray,
    tar_trans_vec: np.ndarray,
    resolved_active_arm: str,
    config: DynamicReferenceWorkspaceConfig,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """按参考 workspace 采样目标位置。

    返回 sampled_target_world_xyz、相对当前 anchor 的 translation，以及 xy 位移长度。
    """
    current_anchor = np.asarray(current_anchor_world, dtype=np.float32).reshape(3)
    sampled_target_world = current_anchor.copy()
    final_translation = np.asarray(tar_trans_vec, dtype=np.float32).reshape(3)

    if config.sampling_mode in {'expert_workspace', 'expert', 'reference_workspace'}:
        if str(resolved_active_arm) == 'left':
            sample_x_min = config.block_motion_x_min + config.target_x_margin
            sample_x_max = -config.block_half_center_margin - config.target_x_margin
        else:
            sample_x_min = config.block_half_center_margin + config.target_x_margin
            sample_x_max = config.block_motion_x_max - config.target_x_margin
        sample_y_min = config.block_motion_y_min + config.target_y_margin
        sample_y_max = min(config.block_motion_y_max - config.target_y_margin, config.target_y_max)

        if sample_x_max >= sample_x_min and sample_y_max >= sample_y_min:
            sampler = rng if rng is not None else np.random
            for _ in range(64):
                candidate_world = current_anchor.copy()
                candidate_world[0] = float(sampler.uniform(sample_x_min, sample_x_max))
                candidate_world[1] = float(sampler.uniform(sample_y_min, sample_y_max))
                candidate_translation = np.asarray(candidate_world - current_anchor, dtype=np.float32)
                if float(np.linalg.norm(candidate_translation[:2])) >= float(config.min_shift_xy):
                    sampled_target_world = np.asarray(candidate_world, dtype=np.float32)
                    final_translation = candidate_translation
                    break

    final_shift_xy = float(np.linalg.norm(final_translation[:2]))
    if config.sampling_mode not in {'expert_workspace', 'expert', 'reference_workspace'} and 1e-6 < final_shift_xy < float(config.min_shift_xy):
        final_translation[:2] *= float(config.min_shift_xy / final_shift_xy)
        final_shift_xy = float(config.min_shift_xy)

    if final_shift_xy > 1e-6:
        sampled_target_world = np.asarray(current_anchor + final_translation, dtype=np.float32)

    return sampled_target_world.astype(np.float32), final_translation.astype(np.float32), float(final_shift_xy)


def resolve_schedule_kind(ctx, target_translation: np.ndarray) -> str:
    default_kind = 'linear' if float(np.linalg.norm(np.asarray(target_translation, dtype=np.float32)[:2])) > 1e-6 else 'static'
    return str(getattr(ctx, 'dynamic_target_schedule_kind', default_kind) or default_kind).strip().lower()


def resolve_waypoints(ctx, target_translation: np.ndarray, schedule_kind: str) -> list[np.ndarray]:
    configured_waypoints = list(getattr(ctx, 'dynamic_target_waypoints', []) or [])
    waypoints = [np.asarray(item, dtype=np.float32).reshape(3) for item in configured_waypoints]
    translation = np.asarray(target_translation, dtype=np.float32).reshape(3)
    if (not waypoints) and str(schedule_kind) in {'piecewise', 'waypoint', 'waypoints'} and float(np.linalg.norm(translation[:2])) > 1e-6:
        waypoint = np.asarray(translation, dtype=np.float32) * 0.55
        if abs(float(translation[1])) < 1e-6:
            waypoint[1] = float(np.clip(np.linalg.norm(translation[:2]) * 0.18, 0.0, 0.012))
        waypoints.append(waypoint.astype(np.float32))
    return waypoints


def _sample_xy_from_range(rng: np.random.Generator, x_range, y_range) -> np.ndarray:
    x_bounds = np.asarray(x_range, dtype=np.float32).reshape(2)
    y_bounds = np.asarray(y_range, dtype=np.float32).reshape(2)
    x_min, x_max = sorted(float(v) for v in x_bounds.tolist())
    y_min, y_max = sorted(float(v) for v in y_bounds.tolist())
    return np.asarray([
        float(rng.uniform(x_min, x_max)),
        float(rng.uniform(y_min, y_max)),
    ], dtype=np.float32)


def _optional_positive_range(value, *, name: str) -> tuple[float, float] | None:
    if value is None or value == '':
        return None
    bounds = np.asarray(value, dtype=np.float32).reshape(-1)
    if bounds.shape[0] != 2:
        raise ValueError(f'{name} 必须是 [min, max] 两个正数，当前 shape={bounds.shape}')
    lo, hi = sorted(float(v) for v in bounds.tolist())
    if lo <= 0.0 or hi <= 0.0:
        raise ValueError(f'{name} 必须为正数范围，当前值={[lo, hi]}')
    return float(lo), float(hi)


def _sample_positive_range(rng: np.random.Generator, bounds: tuple[float, float] | None, default: float) -> float:
    if bounds is None:
        return float(default)
    lo, hi = bounds
    if abs(float(hi) - float(lo)) < 1e-8:
        return float(lo)
    return float(rng.uniform(float(lo), float(hi)))


def build_realworld_ab_target_motion_plan(
    *,
    ctx,
    source_demo_idx: int,
    request_slot: int = 0,
    seed_retry_idx: int = 0,
    task_entrypoint: str,
    frame_count: int,
    source_target_anchor_world: np.ndarray,
    initial_target_yaw_rad: float,
) -> dict[str, Any] | None:
    profile = str(getattr(ctx, 'dynamic_target_motion_profile', '') or '').strip().lower()
    sampling_mode = str(getattr(ctx, 'dynamic_target_sampling_mode', '') or '').strip().lower()
    if profile not in {'realworld_ab_independent', 'ab_independent', 'realworld_ab'} and sampling_mode not in {'realworld_ab_independent', 'ab_independent', 'realworld_ab'}:
        return None

    frame_count = int(frame_count)
    if frame_count <= 0:
        raise ValueError('realworld_ab_independent 需要正数 frame_count。')
    request_slot = int(request_slot or 0)
    seed_retry_idx = int(seed_retry_idx or 0)
    source_anchor = np.asarray(source_target_anchor_world, dtype=np.float32).reshape(3)
    rng_seed = _dynamic_target_request_seed(
        ctx,
        source_demo_idx=int(source_demo_idx),
        request_slot=int(request_slot),
        seed_retry_idx=int(seed_retry_idx),
        stream_offset=17,
    )
    rng = np.random.default_rng(int(rng_seed))
    region_a_xy = _sample_xy_from_range(
        rng,
        getattr(ctx, 'dynamic_target_region_a_x_range', [0.1, 0.45]),
        getattr(ctx, 'dynamic_target_region_a_y_range', [0.4, 0.5]),
    )
    region_b_xy = _sample_xy_from_range(
        rng,
        getattr(ctx, 'dynamic_target_region_b_x_range', [0.2, 0.45]),
        getattr(ctx, 'dynamic_target_region_b_y_range', [-0.1, 0.1]),
    )
    start_world = source_anchor.copy()
    waypoint_world = source_anchor.copy()
    end_world = source_anchor.copy()
    start_world[:2] = region_a_xy
    waypoint_world[:2] = region_b_xy
    end_world[:2] = region_a_xy

    mid_alpha = float(np.clip(float(getattr(ctx, 'dynamic_target_ab_mid_alpha', 0.5) or 0.5), 1e-3, 1.0 - 1e-3))
    ab_speed_multiplier_range = _optional_positive_range(
        getattr(ctx, 'dynamic_target_ab_speed_multiplier_range', None),
        name='dynamic_target_ab_speed_multiplier_range',
    )
    ba_speed_multiplier_range = _optional_positive_range(
        getattr(ctx, 'dynamic_target_ba_speed_multiplier_range', None),
        name='dynamic_target_ba_speed_multiplier_range',
    )
    ab_speed_multiplier = _sample_positive_range(rng, ab_speed_multiplier_range, 1.0)
    ba_speed_multiplier = _sample_positive_range(rng, ba_speed_multiplier_range, 1.0)
    if ab_speed_multiplier_range is not None or ba_speed_multiplier_range is not None:
        old_ab_fraction = mid_alpha
        old_ba_fraction = 1.0 - mid_alpha
        new_ab_fraction = old_ab_fraction / float(ab_speed_multiplier)
        new_ba_fraction = old_ba_fraction / float(ba_speed_multiplier)
        mid_alpha = float(np.clip(new_ab_fraction, 1e-3, 1.0 - 1e-3))
        end_alpha = float(np.clip(new_ab_fraction + new_ba_fraction, mid_alpha + 1e-3, 1.0))
    else:
        end_alpha = 1.0
    start_translation = np.asarray(start_world - source_anchor, dtype=np.float32)
    waypoint_translation = np.asarray(waypoint_world - source_anchor, dtype=np.float32)
    end_translation = np.asarray(end_world - source_anchor, dtype=np.float32)
    schedule_waypoints = [waypoint_translation]
    anchor_alphas = [0.0, float(mid_alpha), 1.0]
    if float(end_alpha) < 1.0:
        schedule_waypoints.append(end_translation)
        anchor_alphas = [0.0, float(mid_alpha), float(end_alpha), 1.0]
    moving_target_spec = dynamic_target_runtime.MovingTargetScheduleSpec.from_inputs(
        kind='piecewise',
        start_frame=0,
        end_frame=frame_count - 1,
        start_translation=start_translation,
        end_translation=end_translation,
        waypoints=schedule_waypoints,
        jitter_scale=0.0,
        seed=int(rng_seed),
        meta={
            'source': 'bbhl_loop1_dynamic_runtime.realworld_ab_independent',
            'source_demo_idx': int(source_demo_idx),
            'request_slot': int(request_slot),
            'seed_retry_idx': int(seed_retry_idx),
            'rng_seed': int(rng_seed),
            'task_entrypoint': str(task_entrypoint),
            'motion_profile': 'realworld_ab_independent',
            'decoupled_from_robot_motion': True,
            'start_frame_semantics': 'target_starts_moving_at_frame_0',
            'region_a_xy_bounds': [
                list(getattr(ctx, 'dynamic_target_region_a_x_range', [0.1, 0.45])),
                list(getattr(ctx, 'dynamic_target_region_a_y_range', [0.4, 0.5])),
            ],
            'region_b_xy_bounds': [
                list(getattr(ctx, 'dynamic_target_region_b_x_range', [0.2, 0.45])),
                list(getattr(ctx, 'dynamic_target_region_b_y_range', [-0.1, 0.1])),
            ],
            'sampled_region_a_world_xyz': start_world.tolist(),
            'sampled_region_b_world_xyz': waypoint_world.tolist(),
            'mid_alpha': float(mid_alpha),
            'end_alpha': float(end_alpha),
            'ab_speed_multiplier': float(ab_speed_multiplier),
            'ba_speed_multiplier': float(ba_speed_multiplier),
            'ab_speed_multiplier_range': None if ab_speed_multiplier_range is None else [float(ab_speed_multiplier_range[0]), float(ab_speed_multiplier_range[1])],
            'ba_speed_multiplier_range': None if ba_speed_multiplier_range is None else [float(ba_speed_multiplier_range[0]), float(ba_speed_multiplier_range[1])],
            'motion_completion_semantics': 'hold_region_a_after_ba_return' if float(end_alpha) < 1.0 else 'motion_spans_full_episode',
            'initial_target_yaw_rad': float(initial_target_yaw_rad),
        },
    )
    moving_target_schedule = dynamic_target_runtime.build_moving_target_schedule_with_anchor_alphas(
        moving_target_spec,
        anchor_alphas=np.asarray(anchor_alphas, dtype=np.float32),
    )
    target_translation_schedule = np.asarray(moving_target_schedule.translation_array(), dtype=np.float32)
    target_rotation_schedule = target_rotation_schedule_from_moving_target_schedule(
        moving_target_schedule,
        frame_count=frame_count,
        fallback_yaw_rad=float(initial_target_yaw_rad),
    )
    return {
        'moving_target_schedule': moving_target_schedule,
        'target_translation_schedule': target_translation_schedule,
        'target_rotation_schedule': target_rotation_schedule,
        'target_world_xyz_schedule': source_anchor[None, :] + target_translation_schedule,
        'meta': dict(moving_target_spec.meta),
    }


def _build_target_tracking_rpy_schedule(active_ee_rpy_schedule: np.ndarray, *, source_frame_idx: int, frame_count: int) -> np.ndarray:
    rpy_schedule = np.asarray(active_ee_rpy_schedule, dtype=np.float32)
    if rpy_schedule.ndim != 2 or rpy_schedule.shape[0] == 0 or rpy_schedule.shape[1] < 3:
        return np.zeros((max(int(frame_count), 0), 3), dtype=np.float32)
    src_idx = int(np.clip(int(source_frame_idx), 0, rpy_schedule.shape[0] - 1))
    return np.repeat(np.asarray(rpy_schedule[src_idx, :3], dtype=np.float32)[None, :], max(int(frame_count), 0), axis=0)


def _replan_follow_ranges_for_target_schedule(
    output_ee_schedule: np.ndarray,
    target_world_xyz_schedule: np.ndarray,
    loop_follow_frame_ranges: tuple[tuple[int, int], ...] | list[tuple[int, int]],
    *,
    follow_reference_offset_xy: np.ndarray,
    follow_spec: dynamic_trajectory_edit.FollowEditSpec,
    follow_branch_mode: str,
    ctx,
    source_demo_idx: int,
    task_entrypoint: str,
    active_ee_rpy_schedule: np.ndarray,
    grasp_frame_end: int,
    generated_endpose_seed_row_builder,
    resolved_active_arm: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """在全局 target 轨迹替换后，重新让各段 follow 追逐帧物块位置。"""
    updated = np.asarray(output_ee_schedule, dtype=np.float32).copy()
    target_schedule = np.asarray(target_world_xyz_schedule, dtype=np.float32)
    if updated.ndim != 2 or updated.shape[1] < 3:
        raise ValueError(f'output_ee_schedule 必须是 (T,3+) 轨迹，当前 shape={updated.shape}')
    if target_schedule.ndim != 2 or target_schedule.shape[1] < 3 or int(target_schedule.shape[0]) != int(updated.shape[0]):
        raise ValueError(
            f'follow target schedule 长度不一致: ee={updated.shape} target={target_schedule.shape}'
        )

    follow_target_schedule = np.full((int(updated.shape[0]), 3), np.nan, dtype=np.float32)
    meta: dict[str, Any] = {
        'enabled': False,
        'mode': 'replan_follow_against_global_target_schedule',
        'range_count': 0,
        'follow_branch_mode': str(follow_branch_mode),
        'max_terminal_proxy_error_l2_m': 0.0,
        'max_abs_terminal_proxy_error_xy_m': 0.0,
        'frame_ranges': [],
    }
    ranges = []
    for start_raw, end_raw in tuple(loop_follow_frame_ranges or ()):  # end-exclusive
        start = int(np.clip(int(start_raw), 0, int(updated.shape[0])))
        end = int(np.clip(int(end_raw), start, int(updated.shape[0])))
        if end > start:
            ranges.append((start, end))
    ranges = sorted(ranges, key=lambda item: (int(item[0]), int(item[1])))

    for range_idx, (start, end) in enumerate(ranges):
        follow_len = int(end - start)
        target_ee_schedule = np.asarray(target_schedule[start:end, :3], dtype=np.float32).copy()
        target_ee_schedule[:, :2] -= np.asarray(follow_reference_offset_xy, dtype=np.float32).reshape(1, 2)
        follow_target_schedule[start:end] = target_ee_schedule[:follow_len]
        anchor_idx = max(int(start) - 1, 0)
        anchor_xyz = np.asarray(updated[anchor_idx], dtype=np.float32)
        base_schedule = np.repeat(anchor_xyz[None, :], follow_len, axis=0).astype(np.float32)
        follow_result = dynamic_trajectory_edit.apply_follow_edit_to_generated_ee_schedule(
            generated_ee_schedule=base_schedule,
            target_schedule=target_ee_schedule,
            follow_spec=follow_spec,
            follow_frame_range=(0, follow_len - 1),
            anchor_xyz=anchor_xyz,
            commit_spec=None,
            recover_spec=None,
            attached_frame_range=(0, follow_len - 1),
            meta={
                'source_demo_idx': int(source_demo_idx),
                'task_entrypoint': str(task_entrypoint),
                'dynamic_segment': 'follow_replan_global_target',
                'follow_range_idx': int(range_idx),
                'follow_cycle_idx': int(range_idx),
                'follow_update_mode_override': 'multi_update',
                'allow_first_follow_multi_update': True,
            },
            mode=str(follow_branch_mode),
            motion_plan_ctx=ctx,
            motion_plan_target_rpy_schedule=_build_target_tracking_rpy_schedule(
                active_ee_rpy_schedule,
                source_frame_idx=max(int(grasp_frame_end) - 1, 0),
                frame_count=follow_len,
            ),
            motion_plan_seed_endpose_row=generated_endpose_seed_row_builder(anchor_idx, anchor_xyz),
            motion_plan_active_arm=resolved_active_arm,
        )
        replanned = np.asarray(follow_result.edited_ee_xyz_schedule, dtype=np.float32)
        if int(replanned.shape[0]) != follow_len:
            raise ValueError(f'follow 重规划长度不一致: expected={follow_len}, got={replanned.shape[0]}')
        runtime_meta = dict(getattr(follow_result, 'meta', {}) or {})
        motion_status = str(runtime_meta.get('motion_plan_status', '') or '').strip().lower()
        if motion_status == 'success':
            runtime_meta['follow_replan_output_source'] = 'motion_plan_multi_update'
            runtime_meta['legacy_speed_limited_fallback_applied'] = False
        else:
            runtime_meta['follow_replan_output_source'] = 'legacy_speed_limited_fallback'
            runtime_meta['legacy_speed_limited_fallback_applied'] = True
        updated[start:end] = replanned
        proxy_terminal_xy = np.asarray(updated[end - 1, :2] + np.asarray(follow_reference_offset_xy, dtype=np.float32), dtype=np.float32)
        target_terminal_xy = np.asarray(target_schedule[end - 1, :2], dtype=np.float32)
        terminal_error_xy = np.asarray(proxy_terminal_xy - target_terminal_xy, dtype=np.float32)
        terminal_error_l2 = float(np.linalg.norm(terminal_error_xy))
        proxy_error = np.linalg.norm(
            np.asarray(
                updated[start:end, :2] + np.asarray(follow_reference_offset_xy, dtype=np.float32).reshape(1, 2) - target_schedule[start:end, :2],
                dtype=np.float32,
            ),
            axis=1,
        )
        meta['range_count'] = int(meta['range_count']) + 1
        meta['max_terminal_proxy_error_l2_m'] = max(float(meta['max_terminal_proxy_error_l2_m']), terminal_error_l2)
        meta['max_abs_terminal_proxy_error_xy_m'] = max(
            float(meta['max_abs_terminal_proxy_error_xy_m']),
            float(np.max(np.abs(terminal_error_xy))) if terminal_error_xy.size != 0 else 0.0,
        )
        meta['max_framewise_proxy_error_l2_m'] = max(
            float(meta.get('max_framewise_proxy_error_l2_m', 0.0)),
            float(np.max(proxy_error)) if proxy_error.size != 0 else 0.0,
        )
        meta['frame_ranges'].append({
            'start': int(start),
            'end_exclusive': int(end),
            'follow_len': int(follow_len),
            'target_start_xyz_m': np.asarray(target_schedule[start], dtype=np.float32).tolist(),
            'target_end_xyz_m': np.asarray(target_schedule[end - 1], dtype=np.float32).tolist(),
            'terminal_proxy_xy_m': proxy_terminal_xy.tolist(),
            'terminal_target_xy_m': target_terminal_xy.tolist(),
            'terminal_proxy_error_xy_m': terminal_error_xy.tolist(),
            'terminal_proxy_error_l2_m': float(terminal_error_l2),
            'framewise_proxy_error_l2_max_m': float(np.max(proxy_error)) if proxy_error.size != 0 else 0.0,
            'follow_runtime_meta': runtime_meta,
        })
    meta['enabled'] = bool(int(meta['range_count']) > 0)
    return updated.astype(np.float32), follow_target_schedule.astype(np.float32), meta


def _reanchor_interact_ranges_to_follow_terminals(
    output_ee_schedule: np.ndarray,
    loop_follow_frame_ranges: tuple[tuple[int, int], ...] | list[tuple[int, int]],
    loop_interact_frame_ranges: tuple[tuple[int, int], ...] | list[tuple[int, int]],
    *,
    source_interact_template: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """把每段 interact 重新锚定到前置 follow 的末帧，避免 follow 重规划后边界脱节。"""
    updated = np.asarray(output_ee_schedule, dtype=np.float32).copy()
    source_template = np.asarray(source_interact_template, dtype=np.float32)
    meta: dict[str, Any] = {
        'enabled': False,
        'mode': 'reanchor_interact_to_follow_terminal',
        'range_count': 0,
        'max_boundary_delta_l2_m_before': 0.0,
        'max_boundary_delta_l2_m_after': 0.0,
        'frame_ranges': [],
    }
    if source_template.ndim != 2 or source_template.shape[0] == 0 or source_template.shape[1] < 3:
        return updated.astype(np.float32), meta

    for range_idx, (follow_range, interact_range) in enumerate(zip(tuple(loop_follow_frame_ranges or ()), tuple(loop_interact_frame_ranges or ()))):
        follow_start, follow_end = int(follow_range[0]), int(follow_range[1])
        interact_start, interact_end = int(interact_range[0]), int(interact_range[1])
        follow_start = int(np.clip(follow_start, 0, int(updated.shape[0])))
        follow_end = int(np.clip(follow_end, follow_start, int(updated.shape[0])))
        interact_start = int(np.clip(interact_start, 0, int(updated.shape[0])))
        interact_end = int(np.clip(interact_end, interact_start, int(updated.shape[0])))
        if follow_end <= follow_start or interact_end <= interact_start:
            continue
        anchor_idx = int(follow_end - 1)
        anchor_xyz = np.asarray(updated[anchor_idx, :3], dtype=np.float32).reshape(3)
        before_start_xyz = np.asarray(updated[interact_start, :3], dtype=np.float32).reshape(3)
        before_delta = np.asarray(before_start_xyz - anchor_xyz, dtype=np.float32)
        interact_len = int(interact_end - interact_start)
        template_len = min(interact_len, int(source_template.shape[0]))
        anchored_interact = interact_stage.build_target_offset_interact_schedule(
            np.asarray(source_template[:template_len], dtype=np.float32),
            anchor_xyz=anchor_xyz,
        )
        updated[interact_start:interact_start + template_len, :3] = np.asarray(anchored_interact, dtype=np.float32)
        after_start_xyz = np.asarray(updated[interact_start, :3], dtype=np.float32).reshape(3)
        after_delta = np.asarray(after_start_xyz - anchor_xyz, dtype=np.float32)
        before_l2 = float(np.linalg.norm(before_delta))
        after_l2 = float(np.linalg.norm(after_delta))
        meta['range_count'] = int(meta['range_count']) + 1
        meta['max_boundary_delta_l2_m_before'] = max(float(meta['max_boundary_delta_l2_m_before']), before_l2)
        meta['max_boundary_delta_l2_m_after'] = max(float(meta['max_boundary_delta_l2_m_after']), after_l2)
        meta['frame_ranges'].append({
            'range_idx': int(range_idx),
            'follow_frame_range': [int(follow_start), int(follow_end)],
            'interact_frame_range': [int(interact_start), int(interact_end)],
            'follow_terminal_frame_idx': int(anchor_idx),
            'boundary_delta_xyz_m_before': before_delta.tolist(),
            'boundary_delta_l2_m_before': float(before_l2),
            'boundary_delta_xyz_m_after': after_delta.tolist(),
            'boundary_delta_l2_m_after': float(after_l2),
        })
    meta['enabled'] = bool(int(meta['range_count']) > 0)
    return updated.astype(np.float32), meta


def _resolve_interact_hit_local_idx(source_interact_template: np.ndarray, mode: str) -> int:
    template = np.asarray(source_interact_template, dtype=np.float32)
    if template.ndim != 2 or template.shape[0] == 0 or template.shape[1] < 3:
        raise ValueError(f'source_interact_template 必须是非空 (T,3+) 轨迹，当前 shape={template.shape}')
    mode_key = str(mode or 'min_ee_z').strip().lower()
    if mode_key in {'min_ee_z', 'min_z', 'lowest_z', 'ee_lowest_z'}:
        return int(np.argmin(template[:, 2]))
    if mode_key in {'start', 'first'}:
        return 0
    if mode_key in {'middle', 'center'}:
        return int(template.shape[0] // 2)
    raise ValueError(f'未知 interact hit frame mode: {mode}')


def apply_interact_target_motion_compensation(
    output_ee_schedule: np.ndarray,
    target_world_xyz_schedule: np.ndarray,
    interact_frame_ranges: tuple[tuple[int, int], ...] | list[tuple[int, int]],
    *,
    follow_frame_ranges: tuple[tuple[int, int], ...] | list[tuple[int, int]] | None = None,
    source_interact_template: np.ndarray | None = None,
    source_target_anchor_world: np.ndarray | None = None,
    strike_align_mode: str = '',
    strike_hit_frame_mode: str = 'min_ee_z',
    strike_xy_bias=None,
    hardcoded_strike_delta_xy_by_range=None,
    carry_forward_between_ranges: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """把 interact 阶段的 EE 轨迹叠加目标物体的逐帧累计位移。"""
    updated = np.asarray(output_ee_schedule, dtype=np.float32).copy()
    target_schedule = np.asarray(target_world_xyz_schedule, dtype=np.float32)
    if updated.ndim != 2 or updated.shape[1] < 3:
        raise ValueError(f'output_ee_schedule 必须是 (T,3+) 轨迹，当前 shape={updated.shape}')
    if target_schedule.ndim != 2 or target_schedule.shape[1] < 3:
        raise ValueError(f'target_world_xyz_schedule 必须是 (T,3+) 轨迹，当前 shape={target_schedule.shape}')
    if int(updated.shape[0]) != int(target_schedule.shape[0]):
        raise ValueError(
            f'interact motion compensation 长度不一致: ee={updated.shape[0]} target={target_schedule.shape[0]}'
        )

    meta: dict[str, Any] = {
        'enabled': False,
        'mode': 'integrated_target_delta_from_interact_start_with_carry_forward',
        'carry_forward_terminal_interact_delta': bool(carry_forward_between_ranges),
        'range_count': 0,
        'nonzero_range_count': 0,
        'max_compensation_l2_m': 0.0,
        'max_target_velocity_l2_m_per_frame': 0.0,
        'terminal_carry_xyz_m': [0.0, 0.0, 0.0],
        'strike_align_enabled': False,
        'strike_align_mode': str(strike_align_mode or ''),
        'strike_hit_frame_mode': str(strike_hit_frame_mode or 'min_ee_z'),
        'strike_hit_local_idx': None,
        'strike_proxy_offset_xy_m': None,
        'max_abs_strike_proxy_error_xy_m': 0.0,
        'max_strike_proxy_error_l2_m': 0.0,
        'follow_strike_delta_enabled': False,
        'frame_ranges': [],
    }
    frame_count = int(updated.shape[0])
    strike_mode = str(strike_align_mode or '').strip().lower()
    strike_align_enabled = strike_mode in {'hit_frame_proxy', 'hit_proxy', 'strike_proxy'}
    source_template = None if source_interact_template is None else np.asarray(source_interact_template, dtype=np.float32)
    strike_hit_local_idx = 0
    strike_proxy_offset_xy = np.zeros((2,), dtype=np.float32)
    strike_xy_bias_arr = np.zeros((2,), dtype=np.float32)
    if strike_xy_bias is not None:
        strike_xy_bias_arr = np.asarray(strike_xy_bias, dtype=np.float32).reshape(-1)[:2]
        if strike_xy_bias_arr.shape[0] != 2:
            raise ValueError(f'dynamic_interact_strike_xy_bias 必须是 2 维，当前 shape={strike_xy_bias_arr.shape}')
    if strike_align_enabled:
        if source_template is None:
            raise ValueError('hit_frame_proxy 对齐需要 source_interact_template')
        if source_target_anchor_world is None:
            raise ValueError('hit_frame_proxy 对齐需要 source_target_anchor_world')
        strike_hit_local_idx = _resolve_interact_hit_local_idx(source_template, strike_hit_frame_mode)
        source_anchor = np.asarray(source_target_anchor_world, dtype=np.float32).reshape(3)
        strike_proxy_offset_xy = np.asarray(source_anchor[:2] - source_template[strike_hit_local_idx, :2], dtype=np.float32)
        strike_proxy_offset_xy = np.asarray(strike_proxy_offset_xy + strike_xy_bias_arr, dtype=np.float32)
        meta.update({
            'strike_align_enabled': True,
            'strike_hit_local_idx': int(strike_hit_local_idx),
            'strike_proxy_offset_xy_m': strike_proxy_offset_xy.tolist(),
            'strike_xy_bias_m': strike_xy_bias_arr.tolist(),
        })
    ranges = []
    for start_raw, end_raw in tuple(interact_frame_ranges or ()):  # end-exclusive
        start = int(np.clip(int(start_raw), 0, frame_count))
        end = int(np.clip(int(end_raw), start, frame_count))
        if end > start:
            ranges.append((start, end))
    ranges = sorted(ranges, key=lambda item: (int(item[0]), int(item[1])))
    follow_ranges = []
    for start_raw, end_raw in tuple(follow_frame_ranges or ()):  # end-exclusive
        start = int(np.clip(int(start_raw), 0, frame_count))
        end = int(np.clip(int(end_raw), start, frame_count))
        follow_ranges.append((start, end) if end > start else None)
    meta['follow_strike_delta_enabled'] = bool(strike_align_enabled and len(follow_ranges) > 0)
    hardcoded_delta_ranges: list[np.ndarray | None] = []
    if hardcoded_strike_delta_xy_by_range is not None:
        raw_hardcoded = list(hardcoded_strike_delta_xy_by_range)
        for raw_delta in raw_hardcoded:
            try:
                delta_arr = np.asarray(raw_delta, dtype=np.float32).reshape(-1)[:2]
                if int(delta_arr.shape[0]) != 2:
                    raise ValueError
                hardcoded_delta_ranges.append(np.asarray(delta_arr, dtype=np.float32))
            except Exception as exc:
                raise ValueError(
                    f'dynamic_interact_hardcoded_strike_delta_xy_by_range 必须是 [[x,y], ...]，当前项={raw_delta}'
                ) from exc
    meta['hardcoded_strike_delta_enabled'] = bool(len(hardcoded_delta_ranges) > 0)
    if hardcoded_delta_ranges:
        meta['hardcoded_strike_delta_xy_by_range_m'] = [delta.tolist() for delta in hardcoded_delta_ranges]

    carry = np.zeros((3,), dtype=np.float32)
    cursor = 0
    for range_idx, (start, end) in enumerate(ranges):
        if start > cursor and bool(carry_forward_between_ranges):
            updated[cursor:start, :3] = np.asarray(updated[cursor:start, :3] + carry[None, :], dtype=np.float32)
        target_segment = np.asarray(target_schedule[start:end, :3], dtype=np.float32)
        local_compensation = np.asarray(target_segment - target_segment[0:1], dtype=np.float32)
        effective_carry = np.asarray(carry if bool(carry_forward_between_ranges) else np.zeros((3,), dtype=np.float32), dtype=np.float32)
        compensation = np.asarray(effective_carry[None, :] + local_compensation, dtype=np.float32)
        range_meta_extra: dict[str, Any] = {}
        if strike_align_enabled:
            hit_local_idx = int(np.clip(strike_hit_local_idx, 0, max(int(end - start) - 1, 0)))
            hit_frame = int(start + hit_local_idx)
            target_at_hit_xy = np.asarray(target_schedule[hit_frame, :2], dtype=np.float32)
            ee_before_hit_xy = np.asarray(updated[hit_frame, :2], dtype=np.float32)
            proxy_before_hit_xy = np.asarray(ee_before_hit_xy + strike_proxy_offset_xy, dtype=np.float32)
            # strike_delta 要补偿“最终写入后的 hit 帧代理点”，不能只看原始 interact 模板。
            base_hit_compensation_xy = np.asarray(compensation[hit_local_idx, :2], dtype=np.float32)
            proxy_after_base_hit_xy = np.asarray(proxy_before_hit_xy + base_hit_compensation_xy, dtype=np.float32)
            computed_strike_delta_xy = np.asarray(target_at_hit_xy - proxy_after_base_hit_xy, dtype=np.float32)
            hardcoded_strike_delta_xy = None
            if range_idx < len(hardcoded_delta_ranges):
                hardcoded_strike_delta_xy = np.asarray(hardcoded_delta_ranges[range_idx], dtype=np.float32)
            strike_delta_xy = np.asarray(
                hardcoded_strike_delta_xy if hardcoded_strike_delta_xy is not None else computed_strike_delta_xy,
                dtype=np.float32,
            )
            compensation[:, :2] = np.asarray(compensation[:, :2] + strike_delta_xy[None, :], dtype=np.float32)
            follow_delta_applied = False
            follow_delta_range = None
            if range_idx < len(follow_ranges) and follow_ranges[range_idx] is not None:
                follow_start, follow_end = follow_ranges[range_idx]
                follow_len = int(follow_end - follow_start)
                if follow_len > 0:
                    # follow 的起点必须严格继承上一阶段末帧；只在 follow 内渐变到 interact
                    # 对齐所需的 strike_delta，避免整段平移造成 grasp->follow 边界跳变。
                    ramp = np.linspace(0.0, 1.0, follow_len, dtype=np.float32).reshape(-1, 1)
                    updated[follow_start:follow_end, :2] = np.asarray(
                        updated[follow_start:follow_end, :2] + ramp * strike_delta_xy[None, :],
                        dtype=np.float32,
                    )
                    follow_delta_applied = True
                    follow_delta_range = [int(follow_start), int(follow_end)]
            proxy_after_hit_xy = np.asarray(proxy_after_base_hit_xy + strike_delta_xy, dtype=np.float32)
            strike_error_xy = np.asarray(proxy_after_hit_xy - target_at_hit_xy, dtype=np.float32)
            strike_error_l2 = float(np.linalg.norm(strike_error_xy))
            meta['max_abs_strike_proxy_error_xy_m'] = max(
                float(meta['max_abs_strike_proxy_error_xy_m']),
                float(np.max(np.abs(strike_error_xy))) if strike_error_xy.size != 0 else 0.0,
            )
            meta['max_strike_proxy_error_l2_m'] = max(float(meta['max_strike_proxy_error_l2_m']), strike_error_l2)
            range_meta_extra = {
                'strike_hit_local_idx': int(hit_local_idx),
                'strike_hit_frame_idx': int(hit_frame),
                'strike_target_at_hit_xy_m': target_at_hit_xy.tolist(),
                'strike_proxy_before_hit_xy_m': proxy_before_hit_xy.tolist(),
                'strike_base_compensation_at_hit_xy_m': base_hit_compensation_xy.tolist(),
                'strike_proxy_after_base_hit_xy_m': proxy_after_base_hit_xy.tolist(),
                'strike_anchor_delta_xy_m': strike_delta_xy.tolist(),
                'strike_anchor_delta_computed_xy_m': computed_strike_delta_xy.tolist(),
                'strike_anchor_delta_hardcoded_xy_m': None if hardcoded_strike_delta_xy is None else hardcoded_strike_delta_xy.tolist(),
                'strike_anchor_delta_source': 'hardcoded' if hardcoded_strike_delta_xy is not None else 'computed',
                'follow_strike_delta_applied': bool(follow_delta_applied),
                'follow_strike_delta_frame_range': follow_delta_range,
                'strike_proxy_after_hit_xy_m': proxy_after_hit_xy.tolist(),
                'strike_proxy_error_xy_m': strike_error_xy.tolist(),
                'strike_proxy_error_l2_m': float(strike_error_l2),
            }
        updated[start:end, :3] = np.asarray(updated[start:end, :3] + compensation, dtype=np.float32)
        comp_norm = np.linalg.norm(compensation, axis=1) if compensation.size != 0 else np.zeros((0,), dtype=np.float32)
        velocity = np.diff(target_segment, axis=0) if target_segment.shape[0] > 1 else np.zeros((0, 3), dtype=np.float32)
        velocity_norm = np.linalg.norm(velocity, axis=1) if velocity.size != 0 else np.zeros((0,), dtype=np.float32)
        max_comp = float(np.max(comp_norm)) if comp_norm.size != 0 else 0.0
        max_velocity = float(np.max(velocity_norm)) if velocity_norm.size != 0 else 0.0
        carry = np.asarray(carry + local_compensation[-1], dtype=np.float32) if bool(carry_forward_between_ranges) else np.zeros((3,), dtype=np.float32)
        cursor = int(end)
        meta['range_count'] = int(meta['range_count']) + 1
        meta['nonzero_range_count'] = int(meta['nonzero_range_count']) + int(max_comp > 1e-8)
        meta['max_compensation_l2_m'] = max(float(meta['max_compensation_l2_m']), max_comp)
        meta['max_target_velocity_l2_m_per_frame'] = max(float(meta['max_target_velocity_l2_m_per_frame']), max_velocity)
        range_meta = {
            'start': int(start),
            'end_exclusive': int(end),
            'max_compensation_l2_m': float(max_comp),
            'terminal_compensation_xyz_m': np.asarray(compensation[-1], dtype=np.float32).tolist(),
            'terminal_local_compensation_xyz_m': np.asarray(local_compensation[-1], dtype=np.float32).tolist(),
            'carry_after_range_xyz_m': np.asarray(carry, dtype=np.float32).tolist(),
            'target_start_xyz_m': np.asarray(target_segment[0], dtype=np.float32).tolist(),
            'target_end_xyz_m': np.asarray(target_segment[-1], dtype=np.float32).tolist(),
        }
        range_meta.update(range_meta_extra)
        meta['frame_ranges'].append(range_meta)
    if cursor < frame_count and bool(carry_forward_between_ranges):
        updated[cursor:frame_count, :3] = np.asarray(updated[cursor:frame_count, :3] + carry[None, :], dtype=np.float32)
    meta['enabled'] = bool(int(meta['range_count']) > 0)
    meta['terminal_carry_xyz_m'] = np.asarray(carry, dtype=np.float32).tolist()
    return updated.astype(np.float32), meta

def follow_runtime_config_from_ctx(ctx, *, source_interact_template: np.ndarray, capture_frame_sec: float, first_skill2_len: int) -> DynamicFollowRuntimeConfig:
    """解析 follow/recover 运行时参数。

    这些参数只依赖 ctx 和 source interact 模板，不应该继续塞在神类闭包里。
    """
    follow_spec = dynamic_trajectory_edit.FollowEditSpec(
        reaction_delay=int(getattr(ctx, 'dynamic_follow_reaction_delay', 2) or 2),
        follow_stride=int(getattr(ctx, 'dynamic_follow_stride', 1) or 1),
        follow_speed=float(getattr(ctx, 'dynamic_follow_speed', 0.15) or 0.15),
        align_threshold_xy=float(getattr(ctx, 'dynamic_follow_align_threshold_xy', 0.014) or 0.014),
        descent_step=float(getattr(ctx, 'dynamic_hit_descent_step', 0.016) or 0.016),
        recover_step=float(getattr(ctx, 'dynamic_hit_recover_step', 0.050) or 0.050),
        retry_budget=int(getattr(ctx, 'dynamic_retry_budget', 1) or 1),
        max_step_xy=float(getattr(ctx, 'dynamic_follow_max_step_xy', 0.040) or 0.040),
        deadband_xy=float(getattr(ctx, 'dynamic_follow_deadband_xy', 0.0048) or 0.0048),
        near_step_xy=float(getattr(ctx, 'dynamic_follow_near_step_xy', 0.0050) or 0.0050),
        damping_near=float(getattr(ctx, 'dynamic_follow_damping_near', 0.5) or 0.5),
        speed_match_min=float(getattr(ctx, 'dynamic_follow_speed_match_min', 2.50) or 2.50),
        speed_match_max=float(getattr(ctx, 'dynamic_follow_speed_match_max', 4.0) or 4.0),
        control_horizon=float(getattr(ctx, 'dynamic_follow_control_horizon', 0.15) or 0.15),
        accel_rate=float(getattr(ctx, 'dynamic_follow_accel_rate', 4.2) or 4.2),
        post_stop_speed_floor=float(getattr(ctx, 'dynamic_follow_post_stop_speed_floor', 0.28) or 0.28),
        motion_speed_epsilon=float(getattr(ctx, 'dynamic_motion_speed_epsilon', 0.01) or 0.01),
        near_smooth_range_xy=float(getattr(ctx, 'dynamic_follow_near_smooth_range_xy', 0.036) or 0.036),
        output_smooth_alpha=float(getattr(ctx, 'dynamic_follow_output_smooth_alpha', 0.55) or 0.55),
        stop_output_smooth_alpha=float(getattr(ctx, 'dynamic_follow_stop_output_smooth_alpha', 0.50) or 0.50),
        output_max_delta_xy=float(getattr(ctx, 'dynamic_follow_output_max_delta_xy', 0.010) or 0.010),
        meta={
            'source': 'bbhl_loop1_dynamic_runtime',
            'reference_env': 'beat_block_hammer_dynamic',
            'mode': 'looped_follow_skill2',
        },
    )
    follow_branch_mode = str(getattr(ctx, 'dynamic_follow_branch_mode', 'legacy') or 'legacy').strip().lower() or 'legacy'
    recover_branch_mode = str(getattr(ctx, 'dynamic_recover_mode', follow_branch_mode) or follow_branch_mode).strip().lower() or 'legacy'
    default_settle_threshold_xy = min(float(follow_spec.align_threshold_xy), 0.006)
    settle_threshold_xy = float(getattr(ctx, 'dynamic_follow_settle_threshold_xy', default_settle_threshold_xy) or default_settle_threshold_xy)
    source_interact = np.asarray(source_interact_template, dtype=np.float32)
    default_hover_height = max(float(source_interact[0, 2] - source_interact[-1, 2]), 0.0)
    hover_height = float(getattr(ctx, 'dynamic_follow_hover_height', default_hover_height) or default_hover_height)
    default_hover_frame_count = max(int(follow_spec.reaction_delay), 1)
    hover_frame_count = int(getattr(ctx, 'dynamic_follow_hover_frame_count', default_hover_frame_count) or default_hover_frame_count)
    hover_frame_count = max(hover_frame_count, 1)
    reference_post_stop_window = float(getattr(ctx, 'dynamic_reference_post_stop_window', 0.40) or 0.40)
    default_post_stop_follow_frames = max(1, int(np.ceil(reference_post_stop_window / max(float(capture_frame_sec), 1e-6))))
    post_stop_follow_frames = int(getattr(ctx, 'dynamic_post_stop_follow_frame_count', default_post_stop_follow_frames) or default_post_stop_follow_frames)
    post_stop_follow_frames = max(post_stop_follow_frames, 1)
    default_settle_extra_frames = max(12, int(first_skill2_len))
    settle_max_extra_frames = int(getattr(ctx, 'dynamic_follow_settle_max_extra_frames', default_settle_extra_frames) or default_settle_extra_frames)
    settle_max_extra_frames = max(settle_max_extra_frames, 1)
    return DynamicFollowRuntimeConfig(
        follow_spec=follow_spec,
        follow_branch_mode=follow_branch_mode,
        recover_branch_mode=recover_branch_mode,
        settle_threshold_xy=settle_threshold_xy,
        hover_height=hover_height,
        hover_frame_count=hover_frame_count,
        post_stop_follow_frames=post_stop_follow_frames,
        settle_max_extra_frames=settle_max_extra_frames,
    )


def build_follow_interact_cycle(
    *,
    ctx,
    source_demo_idx: int,
    request_slot: int = 0,
    seed_retry_idx: int = 0,
    task_entrypoint: str,
    cycle_idx: int,
    follow_stage_start: int,
    follow_anchor_xyz: np.ndarray,
    current_target_anchor_world: np.ndarray,
    initial_target_anchor_world: np.ndarray,
    source_target_anchor_world: np.ndarray,
    tar_trans_vec: np.ndarray,
    resolved_active_arm: str,
    reference_config: DynamicReferenceWorkspaceConfig,
    reference_block_speed: float,
    capture_frame_sec: float,
    follow_reference_offset_xy: np.ndarray,
    source_interact_template: np.ndarray,
    follow_runtime_config: DynamicFollowRuntimeConfig,
    source_frame_count: int,
    active_ee_rpy_schedule: np.ndarray,
    grasp_frame_end: int,
    generated_endpose_seed_row_builder,
) -> dict[str, Any]:
    """构造一个 follow->interact cycle。

    这是高收益外移点：原先整个 cycle 的 hover/settle/follow/interact 逻辑都在
    augment_two_stage.py 闭包里。这里仍通过少量回调接入主链必要状态，避免一次性
    重写 motion-plan 细节。
    """
    request_slot = int(request_slot or 0)
    seed_retry_idx = int(seed_retry_idx or 0)
    follow_spec = follow_runtime_config.follow_spec
    follow_branch_mode = follow_runtime_config.follow_branch_mode
    sampled_target_world_xyz, final_target_translation, final_target_shift_xy = sample_reference_target(
        current_anchor_world=current_target_anchor_world,
        tar_trans_vec=tar_trans_vec,
        resolved_active_arm=resolved_active_arm,
        config=reference_config,
        rng=dynamic_target_request_rng(
            ctx,
            source_demo_idx=int(source_demo_idx),
            cycle_idx=int(cycle_idx),
            request_slot=int(request_slot),
            seed_retry_idx=int(seed_retry_idx),
            stream_offset=101,
        ),
    )
    configured_schedule_kind = resolve_schedule_kind(ctx, final_target_translation)
    configured_waypoints = resolve_waypoints(ctx, final_target_translation, configured_schedule_kind)
    is_first_follow_static = bool(int(cycle_idx) == 0)
    effective_follow_anchor_xyz = np.asarray(follow_anchor_xyz, dtype=np.float32).copy()
    cycle_follow_hover_height = 0.0 if is_first_follow_static else float(follow_runtime_config.hover_height)
    cycle_follow_hover_frame_count = 0 if is_first_follow_static else int(follow_runtime_config.hover_frame_count)

    if is_first_follow_static:
        schedule_kind = 'static'
        waypoints = []
        expert_move_duration = 0.0
        move_frames = 1
        sampled_target_world_xyz = np.asarray(current_target_anchor_world, dtype=np.float32).copy()
        final_target_translation = np.asarray(current_target_anchor_world - initial_target_anchor_world, dtype=np.float32)
        final_target_shift_xy = float(np.linalg.norm(final_target_translation[:2]))
        moving_target_start_translation = np.asarray(final_target_translation, dtype=np.float32)
        moving_target_end_translation = np.asarray(final_target_translation, dtype=np.float32)
    else:
        schedule_kind = str(configured_schedule_kind)
        waypoints = list(configured_waypoints)
        expert_move_duration = float(final_target_shift_xy / max(float(reference_block_speed), 1e-6))
        default_move_frames = max(2, int(np.ceil(expert_move_duration / max(float(capture_frame_sec), 1e-6))) + 1)
        move_frames = int(getattr(ctx, 'dynamic_target_motion_frame_count', default_move_frames) or default_move_frames)
        move_frames = max(move_frames, 2)
        moving_target_start_translation = np.zeros((3,), dtype=np.float32)
        moving_target_end_translation = np.asarray(final_target_translation, dtype=np.float32)

    follow_move_end = int(follow_stage_start + move_frames - 1)
    motion_plan_follow_update_mode = str(getattr(ctx, 'dynamic_motion_plan_follow_update_mode', 'terminal_only') or 'terminal_only').strip().lower()
    require_post_stop_motion_plan_update = bool(
        str(follow_branch_mode).strip().lower() == 'motion_plan'
        and motion_plan_follow_update_mode == 'multi_update'
    )
    min_follow_frame_count = int(move_frames + (1 if require_post_stop_motion_plan_update else 0))

    moving_target_spec = dynamic_target_runtime.MovingTargetScheduleSpec.from_inputs(
        kind=schedule_kind,
        start_frame=follow_stage_start,
        end_frame=follow_move_end,
        start_translation=moving_target_start_translation,
        end_translation=moving_target_end_translation,
        waypoints=waypoints,
        jitter_scale=float(getattr(ctx, 'dynamic_target_jitter_scale', 0.0) or 0.0),
        seed=_dynamic_target_request_seed(
            ctx,
            source_demo_idx=int(source_demo_idx),
            cycle_idx=int(cycle_idx),
            request_slot=int(request_slot),
            seed_retry_idx=int(seed_retry_idx),
            stream_offset=211,
        ),
        meta={
            'source_demo_idx': int(source_demo_idx),
            'request_slot': int(request_slot),
            'seed_retry_idx': int(seed_retry_idx),
            'task_entrypoint': str(task_entrypoint),
            'dynamic_layout': 'follow_interact_loop_recover',
            'cycle_idx': int(cycle_idx),
            'hit_idx': int(cycle_idx + 1),
            'configured_schedule_kind': str(configured_schedule_kind),
            'effective_schedule_kind': str(schedule_kind),
            'first_follow_static_override': bool(is_first_follow_static),
            'configured_waypoint_count': int(len(configured_waypoints)),
            'effective_waypoint_count': int(len(waypoints)),
            'reference_block_speed': float(reference_block_speed),
            'reference_capture_frame_sec': float(capture_frame_sec),
            'reference_min_shift_xy': float(reference_config.min_shift_xy),
            'target_sampling_mode': str(reference_config.sampling_mode),
            'sampled_target_world_xyz': np.asarray(sampled_target_world_xyz, dtype=np.float32).tolist(),
            'sampled_target_translation_xyz': np.asarray(final_target_translation, dtype=np.float32).tolist(),
            'source_target_anchor_world_xyz': np.asarray(source_target_anchor_world, dtype=np.float32).tolist(),
            'initial_target_anchor_world_xyz': np.asarray(initial_target_anchor_world, dtype=np.float32).tolist(),
            'expert_move_duration': float(expert_move_duration),
            'move_frames': int(move_frames),
            'post_stop_follow_budget': int(follow_runtime_config.post_stop_follow_frames),
            'motion_plan_follow_update_mode': str(motion_plan_follow_update_mode),
            'require_post_stop_motion_plan_update': bool(require_post_stop_motion_plan_update),
            'min_follow_frame_count': int(min_follow_frame_count),
        },
    )
    moving_target_schedule = dynamic_target_runtime.build_moving_target_schedule(moving_target_spec)

    def _expand_partial_translation_schedule(partial_schedule, *, frame_count: int) -> np.ndarray:
        expanded = np.zeros((int(frame_count), 3), dtype=np.float32)
        start_frame, end_frame = partial_schedule.frame_range
        translation_array = partial_schedule.translation_array()
        expanded[int(start_frame):int(end_frame) + 1] = translation_array
        if int(end_frame) + 1 < int(frame_count):
            expanded[int(end_frame) + 1:] = translation_array[-1]
        return expanded.astype(np.float32)

    def _build_follow_window(total_follow_frames: int):
        total_follow_frames = max(int(total_follow_frames), int(move_frames))
        full_follow_frame_count = int(follow_stage_start + total_follow_frames)
        target_translation_schedule_full = _expand_partial_translation_schedule(moving_target_schedule, frame_count=full_follow_frame_count)
        target_world_xyz_schedule_full = np.asarray(current_target_anchor_world, dtype=np.float32)[None, :] + target_translation_schedule_full
        follow_base_schedule = np.repeat(np.asarray(effective_follow_anchor_xyz, dtype=np.float32)[None, :], total_follow_frames, axis=0)
        follow_target_world_schedule = np.asarray(target_world_xyz_schedule_full[follow_stage_start:follow_stage_start + total_follow_frames], dtype=np.float32)
        follow_ee_target_world_schedule = np.asarray(follow_target_world_schedule, dtype=np.float32).copy()
        follow_ee_target_world_schedule[:, :2] -= np.asarray(follow_reference_offset_xy, dtype=np.float32)[None, :]
        follow_result = dynamic_trajectory_edit.apply_follow_edit_to_generated_ee_schedule(
            generated_ee_schedule=follow_base_schedule,
            target_schedule=follow_ee_target_world_schedule,
            follow_spec=follow_spec,
            follow_frame_range=(0, int(follow_base_schedule.shape[0]) - 1),
            anchor_xyz=np.asarray(effective_follow_anchor_xyz, dtype=np.float32),
            commit_spec=None,
            recover_spec=None,
            attached_frame_range=(0, int(follow_base_schedule.shape[0]) - 1),
            meta={
                'source_demo_idx': int(source_demo_idx),
                'task_entrypoint': str(task_entrypoint),
                'dynamic_segment': 'follow_interact_cycle',
                'cycle_idx': int(cycle_idx),
                'hit_idx': int(cycle_idx + 1),
                'follow_cycle_idx': int(cycle_idx),
            },
            mode=follow_branch_mode,
            motion_plan_ctx=ctx,
            motion_plan_target_rpy_schedule=np.asarray([
                np.asarray(active_ee_rpy_schedule[min(max(int(np.clip(src_idx, 0, source_frame_count - 1)), 0), active_ee_rpy_schedule.shape[0] - 1)], dtype=np.float32)
                for src_idx in np.repeat(np.asarray([grasp_frame_end - 1], dtype=np.int32), int(follow_base_schedule.shape[0])).tolist()
            ], dtype=np.float32),
            motion_plan_seed_endpose_row=generated_endpose_seed_row_builder(int(follow_stage_start - 1), np.asarray(effective_follow_anchor_xyz, dtype=np.float32)),
            motion_plan_active_arm=resolved_active_arm,
        )
        follow_schedule_with_hover = np.asarray(follow_result.edited_ee_xyz_schedule, dtype=np.float32).copy()
        hover_frame_count_effective = min(int(cycle_follow_hover_frame_count), int(follow_schedule_with_hover.shape[0]))
        hover_frame_range = None
        if float(cycle_follow_hover_height) > 1e-8 and hover_frame_count_effective > 0:
            hover_offsets = np.linspace(
                float(cycle_follow_hover_height) / float(hover_frame_count_effective),
                float(cycle_follow_hover_height),
                hover_frame_count_effective,
                dtype=np.float32,
            )
            follow_schedule_with_hover[:hover_frame_count_effective, 2] += hover_offsets
            if hover_frame_count_effective < int(follow_schedule_with_hover.shape[0]):
                follow_schedule_with_hover[hover_frame_count_effective:, 2] += float(cycle_follow_hover_height)
            hover_frame_range = (int(follow_stage_start), int(follow_stage_start + hover_frame_count_effective))

        target_stop_world_xy = np.asarray(follow_target_world_schedule[move_frames - 1, :2], dtype=np.float32)
        settle_local_idx = None
        for local_idx in range(max(move_frames - 1, 0), int(follow_schedule_with_hover.shape[0])):
            ee_xy = np.asarray(follow_schedule_with_hover[local_idx, :2], dtype=np.float32)
            strike_proxy_xy = np.asarray(ee_xy + np.asarray(follow_reference_offset_xy, dtype=np.float32), dtype=np.float32)
            if float(np.linalg.norm(strike_proxy_xy - target_stop_world_xy)) <= float(follow_runtime_config.settle_threshold_xy):
                settle_local_idx = int(local_idx)
                break

        return {
            'target_translation_schedule_full': target_translation_schedule_full,
            'target_world_xyz_schedule_full': target_world_xyz_schedule_full,
            'follow_target_world_schedule': follow_target_world_schedule,
            'follow_ee_target_world_schedule': follow_ee_target_world_schedule,
            'follow_schedule_with_hover': follow_schedule_with_hover,
            'follow_runtime_meta': dict(getattr(follow_result, 'meta', {}) or {}),
            'hover_frame_range': hover_frame_range,
            'settle_local_idx': settle_local_idx,
        }

    follow_total_frame_count = int(move_frames + follow_runtime_config.post_stop_follow_frames)
    max_follow_total_frame_count = int(move_frames + follow_runtime_config.post_stop_follow_frames + follow_runtime_config.settle_max_extra_frames)
    follow_window = _build_follow_window(follow_total_frame_count)
    while follow_window['settle_local_idx'] is None and follow_total_frame_count < max_follow_total_frame_count:
        follow_total_frame_count += 1
        follow_window = _build_follow_window(follow_total_frame_count)

    expert_like_first_cycle_plan = None

    settle_local_idx = follow_window['settle_local_idx']
    if settle_local_idx is None:
        settle_local_idx = int(follow_window['follow_schedule_with_hover'].shape[0]) - 1
    follow_frame_count = int(max(settle_local_idx + 1, min_follow_frame_count))
    follow_frame_count = min(follow_frame_count, int(follow_window['follow_schedule_with_hover'].shape[0]))
    interact_start = int(follow_stage_start + follow_frame_count)
    interact_end = int(interact_start + int(source_interact_template.shape[0]))

    if is_first_follow_static:
        expert_like_first_cycle_plan = _build_expert_like_first_cycle_target_plan(
            ctx=ctx,
            source_demo_idx=int(source_demo_idx),
            cycle_idx=int(cycle_idx),
            request_slot=int(request_slot),
            seed_retry_idx=int(seed_retry_idx),
            current_target_anchor_world=np.asarray(current_target_anchor_world, dtype=np.float32),
            reference_config=reference_config,
            capture_frame_sec=float(capture_frame_sec),
            follow_stage_start=int(follow_stage_start),
            follow_frame_count=int(follow_frame_count),
            interact_frame_count=int(source_interact_template.shape[0]),
        )
        moving_target_schedule = expert_like_first_cycle_plan['moving_target_schedule']
        sampled_target_world_xyz = np.asarray(
            expert_like_first_cycle_plan['interact_world_schedule'][-1]
            if int(expert_like_first_cycle_plan['interact_world_schedule'].shape[0]) > 0
            else expert_like_first_cycle_plan['follow_world_schedule'][-1],
            dtype=np.float32,
        )
        final_target_translation = np.asarray(sampled_target_world_xyz - initial_target_anchor_world, dtype=np.float32)
        final_target_shift_xy = float(np.linalg.norm(final_target_translation[:2]))
        expert_move_duration = float((int(follow_stage_start) + int(follow_frame_count) + int(source_interact_template.shape[0])) * float(capture_frame_sec))
        follow_motion_frame_count = int(follow_frame_count)
        move_frames = max(int(follow_stage_start) + 1, 1)
        min_follow_frame_count = max(int(min_follow_frame_count), 1)
        follow_window['target_translation_schedule_full'] = np.asarray(
            expert_like_first_cycle_plan['follow_world_schedule'] - np.asarray(current_target_anchor_world, dtype=np.float32)[None, :],
            dtype=np.float32,
        )
        follow_window['target_world_xyz_schedule_full'] = np.asarray(expert_like_first_cycle_plan['follow_world_schedule'], dtype=np.float32)
        follow_window['follow_target_world_schedule'] = np.asarray(expert_like_first_cycle_plan['follow_world_schedule'], dtype=np.float32)
        follow_window['follow_ee_target_world_schedule'] = np.asarray(expert_like_first_cycle_plan['follow_world_schedule'], dtype=np.float32).copy()
        follow_window['follow_ee_target_world_schedule'][:, :2] -= np.asarray(follow_reference_offset_xy, dtype=np.float32)[None, :]

    skill2_anchor = np.asarray(follow_window['follow_schedule_with_hover'][follow_frame_count - 1], dtype=np.float32)
    interact_schedule = interact_stage.build_target_offset_interact_schedule(source_interact_template, anchor_xyz=skill2_anchor)
    interact_target_world_schedule = None if expert_like_first_cycle_plan is None else np.asarray(expert_like_first_cycle_plan['interact_world_schedule'], dtype=np.float32)

    return {
        'moving_target_schedule': moving_target_schedule,
        'sampled_target_world_xyz': np.asarray(sampled_target_world_xyz, dtype=np.float32),
        'sampled_target_translation_xyz': np.asarray(final_target_translation, dtype=np.float32),
        'expert_move_duration': float(expert_move_duration),
        'move_frames': int(move_frames),
        'follow_motion_frame_count': int(follow_motion_frame_count) if is_first_follow_static else int(move_frames),
        'follow_frame_count': int(follow_frame_count),
        'follow_schedule': np.asarray(follow_window['follow_schedule_with_hover'][:follow_frame_count], dtype=np.float32),
        'follow_target_world_schedule': np.asarray(follow_window['follow_target_world_schedule'][:follow_frame_count], dtype=np.float32),
        'follow_ee_target_world_schedule': np.asarray(follow_window['follow_ee_target_world_schedule'][:follow_frame_count], dtype=np.float32),
        'interact_target_world_schedule': interact_target_world_schedule,
        'prefix_target_world_schedule': None if expert_like_first_cycle_plan is None else np.asarray(expert_like_first_cycle_plan['prefix_world_schedule'], dtype=np.float32),
        'expert_like_first_cycle_target_plan_meta': None if expert_like_first_cycle_plan is None else dict(getattr(expert_like_first_cycle_plan['moving_target_schedule'].spec, 'meta', {}) or {}),
        'hover_frame_range': None if follow_window['hover_frame_range'] is None else tuple(follow_window['hover_frame_range']),
        'follow_hover_height': float(cycle_follow_hover_height),
        'follow_hover_frame_count': int(cycle_follow_hover_frame_count),
        'first_follow_hover_disabled': bool(is_first_follow_static),
        'interact_schedule': np.asarray(interact_schedule, dtype=np.float32),
        'interact_frame_range': (int(interact_start), int(interact_end)),
        'follow_frame_range': (int(follow_stage_start), int(interact_start)),
        'cycle_total_frames': int(follow_frame_count + int(source_interact_template.shape[0])),
        'follow_runtime_meta': dict(follow_window.get('follow_runtime_meta', {}) or {}),
    }


def expand_partial_translation_schedule(partial_schedule: dynamic_target_runtime.MovingTargetSchedule, *, frame_count: int) -> np.ndarray:
    """把局部 moving-target schedule 展开成 episode 全长平移表。"""
    expanded = np.zeros((int(frame_count), 3), dtype=np.float32)
    start_frame, end_frame = partial_schedule.frame_range
    translation_array = partial_schedule.translation_array()
    expanded[int(start_frame):int(end_frame) + 1] = np.asarray(translation_array, dtype=np.float32)
    if int(end_frame) + 1 < int(frame_count):
        expanded[int(end_frame) + 1:] = np.asarray(translation_array[-1], dtype=np.float32)
    return expanded.astype(np.float32)


def expand_partial_rotation_schedule(partial_schedule: dynamic_target_runtime.MovingTargetSchedule, *, frame_count: int) -> np.ndarray | None:
    """把局部 moving-target 旋转表展开；无旋转时返回 None。"""
    rotation_array = partial_schedule.rotation_array()
    if rotation_array is None:
        return None
    expanded = np.repeat(np.asarray(rotation_array[0], dtype=np.float32)[None, ...], int(frame_count), axis=0)
    start_frame, end_frame = partial_schedule.frame_range
    expanded[int(start_frame):int(end_frame) + 1] = np.asarray(rotation_array, dtype=np.float32)
    if int(end_frame) + 1 < int(frame_count):
        expanded[int(end_frame) + 1:] = np.asarray(rotation_array[-1], dtype=np.float32)
    return expanded.astype(np.float32)


def target_rotation_schedule_from_moving_target_schedule(
    partial_schedule: dynamic_target_runtime.MovingTargetSchedule,
    *,
    frame_count: int,
    fallback_yaw_rad: float,
) -> np.ndarray:
    expanded = expand_partial_rotation_schedule(partial_schedule, frame_count=frame_count)
    if expanded is not None:
        return np.asarray(expanded, dtype=np.float32)
    return _target_rotation_schedule_for_frames(frame_count, fallback_yaw_rad)


def build_initial_dynamic_target_motion_plan(
    *,
    ctx,
    source_demo_idx: int,
    request_slot: int = 0,
    seed_retry_idx: int = 0,
    task_entrypoint: str,
    stage_plan,
    frame_count: int,
    source_target_anchor_world: np.ndarray,
    tar_trans_vec: np.ndarray,
    resolved_active_arm: str,
    reference_config: DynamicReferenceWorkspaceConfig,
    initial_target_yaw_rad: float,
) -> dict[str, Any]:
    """构造 target-only moving 分支的初始目标运动计划。

    该函数只管 target 自身运动 schedule，不碰 mesh 建模，避免任务主链继续重复
    写 workspace 采样、waypoint 推导和全长 schedule 展开逻辑。
    """
    frame_count = int(frame_count)
    request_slot = int(request_slot or 0)
    seed_retry_idx = int(seed_retry_idx or 0)
    current_target_anchor_world = np.asarray(source_target_anchor_world, dtype=np.float32).reshape(3)
    sampled_target_world_xyz, final_target_translation, _ = sample_reference_target(
        current_anchor_world=current_target_anchor_world,
        tar_trans_vec=np.asarray(tar_trans_vec, dtype=np.float32).reshape(3),
        resolved_active_arm=str(resolved_active_arm),
        config=reference_config,
        rng=dynamic_target_request_rng(
            ctx,
            source_demo_idx=int(source_demo_idx),
            request_slot=int(request_slot),
            seed_retry_idx=int(seed_retry_idx),
            stream_offset=307,
        ),
    )
    schedule_kind = resolve_schedule_kind(ctx, final_target_translation)
    waypoints = resolve_waypoints(ctx, final_target_translation, schedule_kind)

    default_schedule_start = int(stage_plan.motion_2.start)
    default_schedule_end = max(default_schedule_start, int(stage_plan.skill_2.end) - 1)
    configured_schedule_start = getattr(ctx, 'dynamic_target_start_frame', None)
    configured_schedule_end = getattr(ctx, 'dynamic_target_end_frame', None)
    schedule_start = default_schedule_start if configured_schedule_start is None else int(configured_schedule_start)
    schedule_end = default_schedule_end if configured_schedule_end is None else int(configured_schedule_end)
    schedule_start = int(np.clip(schedule_start, 0, max(frame_count - 1, 0)))
    schedule_end = int(np.clip(schedule_end, schedule_start, max(frame_count - 1, 0)))

    moving_target_spec = dynamic_target_runtime.MovingTargetScheduleSpec.from_inputs(
        kind=schedule_kind,
        start_frame=schedule_start,
        end_frame=schedule_end,
        start_translation=np.zeros((3,), dtype=np.float32),
        end_translation=np.asarray(final_target_translation, dtype=np.float32),
        waypoints=waypoints,
        jitter_scale=float(getattr(ctx, 'dynamic_target_jitter_scale', 0.0) or 0.0),
        seed=_dynamic_target_request_seed(
            ctx,
            source_demo_idx=int(source_demo_idx),
            request_slot=int(request_slot),
            seed_retry_idx=int(seed_retry_idx),
            stream_offset=409,
        ),
        meta={
            'source_demo_idx': int(source_demo_idx),
            'request_slot': int(request_slot),
            'seed_retry_idx': int(seed_retry_idx),
            'task_entrypoint': str(task_entrypoint),
            'reference_env_diff': 'beat_block_hammer_loop -> beat_block_hammer_dynamic',
            'configured_schedule_start': int(schedule_start),
            'configured_schedule_end': int(schedule_end),
            'configured_schedule_kind': str(schedule_kind),
            'configured_waypoint_count': int(len(waypoints)),
            'target_sampling_mode': str(reference_config.sampling_mode),
            'initial_target_yaw_rad': float(initial_target_yaw_rad),
            'sampled_target_world_xyz': np.asarray(sampled_target_world_xyz, dtype=np.float32).tolist(),
            'sampled_target_translation_xyz': np.asarray(final_target_translation, dtype=np.float32).tolist(),
        },
    )
    moving_target_schedule = dynamic_target_runtime.build_moving_target_schedule(moving_target_spec)
    target_translation_schedule = expand_partial_translation_schedule(moving_target_schedule, frame_count=frame_count)
    target_rotation_schedule = target_rotation_schedule_from_moving_target_schedule(
        moving_target_schedule,
        frame_count=frame_count,
        fallback_yaw_rad=float(initial_target_yaw_rad),
    )
    return {
        'moving_target_schedule': moving_target_schedule,
        'target_translation_schedule': target_translation_schedule,
        'target_rotation_schedule': target_rotation_schedule,
        'target_world_xyz_schedule': current_target_anchor_world[None, :] + target_translation_schedule,
    }


def build_target_only_moving_runtime_bundle(
    *,
    source_demo_idx: int,
    task_entrypoint: str,
    stage_plan,
    frame_count: int,
    generated_ee_xyz_schedule: np.ndarray,
    object_attach_start_frame: int,
    initial_dynamic_target_plan: dict[str, Any],
) -> dict[str, Any]:
    """构造 target-only moving 的动态运行时 bundle。"""
    moving_target_schedule = initial_dynamic_target_plan['moving_target_schedule']
    target_translation_schedule = np.asarray(initial_dynamic_target_plan['target_translation_schedule'], dtype=np.float32)
    target_world_xyz_schedule = np.asarray(initial_dynamic_target_plan['target_world_xyz_schedule'], dtype=np.float32)
    schedule_start = int(moving_target_schedule.frame_range[0])
    motion_profile = str(getattr(moving_target_schedule.spec, 'meta', {}).get('motion_profile', 'target_only_moving'))
    decoupled_target_motion = bool(getattr(moving_target_schedule.spec, 'meta', {}).get('decoupled_from_robot_motion', False))
    attachment_state_schedule = dynamic_trajectory_edit.build_attachment_state_schedule(
        total_frames=int(frame_count),
        attached_frame_range=(int(object_attach_start_frame), int(frame_count) - 1),
        meta={
            'source_demo_idx': int(source_demo_idx),
            'task_entrypoint': str(task_entrypoint),
            'dynamic_mode': motion_profile,
            'target_motion_decoupled_from_robot': bool(decoupled_target_motion),
        },
    )
    trajectory_result = dynamic_trajectory_edit.DynamicTrajectoryEditResult(
        edited_ee_xyz_schedule=np.asarray(generated_ee_xyz_schedule, dtype=np.float32).copy(),
        follow_xyz_schedule=np.asarray(generated_ee_xyz_schedule, dtype=np.float32).copy(),
        attachment_state_schedule=attachment_state_schedule,
        meta={
            'source_demo_idx': int(source_demo_idx),
            'task_entrypoint': str(task_entrypoint),
            'dynamic_mode': motion_profile,
            'target_motion_decoupled_from_robot': bool(decoupled_target_motion),
            'target_motion_meta': dict(getattr(moving_target_schedule.spec, 'meta', {}) or {}),
        },
    )
    event_triggers = [
        dynamic_stage_runtime.EventTriggerRecord(
            name='target_motion_start',
            frame_idx=schedule_start,
            payload={'kind': moving_target_schedule.spec.kind},
        ),
    ]
    stage_runtime_plan = dynamic_stage_runtime.build_dynamic_stage_plan(
        total_frames=int(frame_count),
        attachment_state_schedule=trajectory_result.attachment_state_schedule,
        hover_frame_range=(int(stage_plan.skill_1.start), max(int(stage_plan.motion_2.start) - 1, int(stage_plan.skill_1.start))),
        event_triggers=event_triggers,
        meta={
            'reference_env': 'beat_block_hammer_dynamic',
            'dynamic_mode': motion_profile,
            'target_motion_decoupled_from_robot': bool(decoupled_target_motion),
            'retry_budget': 0,
        },
    )
    async_scene_spec = stage_scene_runtime.AsynchronousSceneEditSpec(
        target_schedule=target_translation_schedule,
        tool_schedule=np.zeros_like(target_translation_schedule, dtype=np.float32),
        robot_schedule=np.zeros_like(target_translation_schedule, dtype=np.float32),
        attachment_state_schedule=trajectory_result.attachment_state_schedule,
        meta={
            'source': 'bbhl_loop1_dynamic_runtime_target_only',
            'stage_plan': 'full_episode' if motion_profile == 'realworld_ab_independent' else 'motion2+skill2',
            'dynamic_mode': motion_profile,
            'target_motion_decoupled_from_robot': bool(decoupled_target_motion),
        },
    )
    return {
        'moving_target_schedule': moving_target_schedule,
        'target_translation_schedule': target_translation_schedule,
        'target_world_xyz_schedule': target_world_xyz_schedule,
        'follow_spec': None,
        'trajectory_result': trajectory_result,
        'dynamic_stage_plan': stage_runtime_plan,
        'async_scene_spec': async_scene_spec,
        'dynamic_mode': motion_profile,
        'source_frame_schedule': np.arange(int(frame_count), dtype=np.int32),
    }


def build_follow_loop_runtime_result(
    *,
    ctx,
    source_demo_idx: int,
    request_slot: int = 0,
    seed_retry_idx: int = 0,
    task_entrypoint: str,
    stage_plan,
    source_demo: dict[str, Any],
    parsed_source,
    ee_slice: slice,
    source_frame_count: int,
    generated_ee_xyz_schedule: np.ndarray,
    source_target_anchor_world: np.ndarray,
    source_target_anchor_meta: dict[str, Any] | None = None,
    initial_target_anchor_world: np.ndarray,
    tar_trans_vec: np.ndarray,
    object_attach_start_frame: int,
    initial_target_yaw_rad: float,
    resolved_active_arm: str,
    reference_config: DynamicReferenceWorkspaceConfig,
    generated_endpose_seed_row_builder,
) -> DynamicFollowLoopRuntimeResult:
    """构造 BBHL 动态 follow/interact 循环与最终 recover。

    这里承接原 augment_two_stage.py 中的循环汇总层：cycle 拼接、事件触发、
    recover 桥接、attachment schedule、stage plan 与 async scene spec。任务主链
    只保留输入准备和 target mesh 建模，避免继续充当动态运行时神类。
    """
    frame_count = int(source_frame_count)
    grasp_frame_end = int(stage_plan.motion_2.start)
    first_skill2_start = int(stage_plan.skill_2.start)
    first_skill2_end = int(stage_plan.skill_2.end)

    recover_window = recover_stage.build_recover_stage_window(stage_plan)
    if recover_window is None:
        raise ValueError('recover window 缺失，无法生成 BBHD recover 段。')
    recover_max_step_xy = float(
        getattr(ctx, 'dynamic_recover_max_step_xy', getattr(ctx, 'dynamic_follow_max_step_xy', 0.040)) or 0.040
    )
    recover_max_step_z = float(
        getattr(ctx, 'dynamic_recover_max_step_z', getattr(ctx, 'dynamic_hit_recover_step', 0.020)) or 0.020
    )
    recover_min_bridge_frame_count = int(
        getattr(ctx, 'dynamic_recover_min_bridge_frame_count', 1) or 1
    )
    source_recover_template = recover_stage.build_source_recover_template(
        source_demo,
        recover_window=recover_window,
        ee_slice=ee_slice,
    )
    active_ee_rpy_schedule = np.zeros((frame_count, 3), dtype=np.float32)
    if getattr(parsed_source, 'source_ee_rotation_schedule', None) is not None:
        parsed_rpy = np.asarray(getattr(parsed_source, 'source_ee_rotation_schedule'), dtype=np.float32)
        if parsed_rpy.ndim == 2 and parsed_rpy.shape[1] >= 3:
            usable_rpy = min(frame_count, int(parsed_rpy.shape[0]))
            active_ee_rpy_schedule[:usable_rpy] = np.asarray(parsed_rpy[:usable_rpy, :3], dtype=np.float32)
    source_recover_target_rpy_schedule = np.asarray([
        np.asarray(active_ee_rpy_schedule[min(max(int(src_idx), 0), active_ee_rpy_schedule.shape[0] - 1)], dtype=np.float32)
        for src_idx in np.arange(int(recover_window.start), int(recover_window.end), dtype=np.int32).tolist()
    ], dtype=np.float32)

    first_skill2_len = max(int(first_skill2_end - first_skill2_start), 1)
    follow_cycle_count = max(int(getattr(ctx, 'dynamic_loop_times', 2) or 2), 1)

    reference_scene_timestep = float(getattr(ctx, 'dynamic_reference_scene_timestep', 1.0 / 250.0) or (1.0 / 250.0))
    reference_save_freq = int(getattr(ctx, 'dynamic_reference_save_freq', 30) or 30)
    reference_block_speed = float(getattr(ctx, 'dynamic_reference_block_speed', 0.12) or 0.12)
    capture_frame_sec = max(reference_scene_timestep * max(reference_save_freq, 1), 1e-6)
    source_interact_template = interact_stage.build_source_interact_template(
        source_demo,
        interact_window=interact_stage.build_interact_stage_window(stage_plan),
        ee_slice=ee_slice,
    )
    # 注意：这里必须使用“源 interact 原始 EE 模板”，不能切 generated_ee_xyz_schedule。
    # generated 模板已经被 follow 末端 re-anchor，若再拿它计算 source target anchor -> EE proxy
    # 会把 BBHL/BBHD 源示教里的锤头-物块相对几何抹掉，导致 interact 对齐偏到 EE 轨迹锚点。
    if source_interact_template.shape[0] == 0:
        raise ValueError('source interact 模板为空，无法生成循环 interact。')

    initial_target_anchor_world = np.asarray(initial_target_anchor_world, dtype=np.float32).reshape(3)
    source_target_anchor_world = np.asarray(source_target_anchor_world, dtype=np.float32).reshape(3)
    source_target_anchor_meta = dict(source_target_anchor_meta or {})
    follow_reference_offset_xy = np.asarray(
        source_target_anchor_world[:2] - source_interact_template[0, :2],
        dtype=np.float32,
    )

    follow_runtime_config = follow_runtime_config_from_ctx(
        ctx,
        source_interact_template=source_interact_template,
        capture_frame_sec=capture_frame_sec,
        first_skill2_len=int(first_skill2_len),
    )
    follow_spec = follow_runtime_config.follow_spec
    follow_branch_mode = follow_runtime_config.follow_branch_mode
    recover_branch_mode = follow_runtime_config.recover_branch_mode

    def _build_follow_cycle(*, cycle_idx: int, follow_stage_start_local: int, follow_anchor_xyz_local: np.ndarray, current_target_anchor_world_local: np.ndarray):
        return build_follow_interact_cycle(
            ctx=ctx,
            source_demo_idx=int(source_demo_idx),
            request_slot=int(request_slot),
            seed_retry_idx=int(seed_retry_idx),
            task_entrypoint=str(task_entrypoint),
            cycle_idx=int(cycle_idx),
            follow_stage_start=int(follow_stage_start_local),
            follow_anchor_xyz=np.asarray(follow_anchor_xyz_local, dtype=np.float32),
            current_target_anchor_world=np.asarray(current_target_anchor_world_local, dtype=np.float32),
            initial_target_anchor_world=np.asarray(initial_target_anchor_world, dtype=np.float32),
            source_target_anchor_world=np.asarray(source_target_anchor_world, dtype=np.float32),
            tar_trans_vec=np.asarray(tar_trans_vec, dtype=np.float32),
            resolved_active_arm=str(resolved_active_arm),
            reference_config=reference_config,
            reference_block_speed=float(reference_block_speed),
            capture_frame_sec=float(capture_frame_sec),
            follow_reference_offset_xy=np.asarray(follow_reference_offset_xy, dtype=np.float32),
            source_interact_template=np.asarray(source_interact_template, dtype=np.float32),
            follow_runtime_config=follow_runtime_config,
            source_frame_count=int(frame_count),
            active_ee_rpy_schedule=np.asarray(active_ee_rpy_schedule, dtype=np.float32),
            grasp_frame_end=int(grasp_frame_end),
            generated_endpose_seed_row_builder=generated_endpose_seed_row_builder,
        )

    prefix_ee_schedule = np.asarray(generated_ee_xyz_schedule[:grasp_frame_end], dtype=np.float32)
    prefix_target_world_schedule = np.repeat(initial_target_anchor_world[None, :], prefix_ee_schedule.shape[0], axis=0).astype(np.float32)
    output_segments = [prefix_ee_schedule]
    target_world_segments = [prefix_target_world_schedule]
    source_frame_segments = [np.arange(grasp_frame_end, dtype=np.int32)]
    loop_follow_frame_ranges: list[tuple[int, int]] = []
    loop_interact_frame_ranges: list[tuple[int, int]] = []
    hover_frame_ranges: list[tuple[int, int]] = []
    event_triggers: list[dynamic_stage_runtime.EventTriggerRecord] = []
    moving_target_schedules: list[dynamic_target_runtime.MovingTargetSchedule] = []
    moving_target_cycle_summaries: list[dict[str, object]] = []

    current_target_anchor_world_loop = np.asarray(initial_target_anchor_world, dtype=np.float32).copy()
    current_follow_anchor_xyz = np.asarray(prefix_ee_schedule[-1], dtype=np.float32)
    current_output_frame = int(grasp_frame_end)

    for cycle_idx in range(int(follow_cycle_count)):
        cycle_result = _build_follow_cycle(
            cycle_idx=int(cycle_idx),
            follow_stage_start_local=int(current_output_frame),
            follow_anchor_xyz_local=current_follow_anchor_xyz,
            current_target_anchor_world_local=current_target_anchor_world_loop,
        )
        moving_target_schedule_local = cycle_result['moving_target_schedule']
        prefix_target_world_schedule_local = cycle_result.get('prefix_target_world_schedule')
        if int(cycle_idx) == 0 and prefix_target_world_schedule_local is not None:
            prefix_candidate = np.asarray(prefix_target_world_schedule_local, dtype=np.float32)
            if prefix_candidate.shape == prefix_target_world_schedule.shape:
                prefix_target_world_schedule = prefix_candidate
                target_world_segments[0] = prefix_target_world_schedule
        moving_target_schedules.append(moving_target_schedule_local)
        loop_follow_frame_ranges.append(tuple(cycle_result['follow_frame_range']))
        loop_interact_frame_ranges.append(tuple(cycle_result['interact_frame_range']))
        if cycle_result['hover_frame_range'] is not None:
            hover_frame_ranges.append(tuple(cycle_result['hover_frame_range']))

        output_segments.append(np.asarray(cycle_result['follow_schedule'], dtype=np.float32))
        output_segments.append(np.asarray(cycle_result['interact_schedule'], dtype=np.float32))
        target_world_segments.append(np.asarray(cycle_result['follow_target_world_schedule'], dtype=np.float32))
        interact_target_world_schedule = cycle_result.get('interact_target_world_schedule')
        if interact_target_world_schedule is None:
            interact_target_world_schedule = np.repeat(
                np.asarray(cycle_result['sampled_target_world_xyz'], dtype=np.float32)[None, :],
                first_skill2_len,
                axis=0,
            )
        else:
            interact_target_world_schedule = np.asarray(interact_target_world_schedule, dtype=np.float32)
            if int(interact_target_world_schedule.shape[0]) != int(first_skill2_len):
                raise ValueError(
                    f'interact target schedule 长度不一致: target={interact_target_world_schedule.shape[0]} interact={first_skill2_len}'
                )
        target_world_segments.append(np.asarray(interact_target_world_schedule, dtype=np.float32))
        source_frame_segments.append(np.repeat(np.asarray([grasp_frame_end - 1], dtype=np.int32), int(cycle_result['follow_frame_count'])))
        source_frame_segments.append(np.arange(first_skill2_start, first_skill2_end, dtype=np.int32))

        follow_start_local, follow_end_local = cycle_result['follow_frame_range']
        interact_start_local, interact_end_local = cycle_result['interact_frame_range']
        event_triggers.append(
            dynamic_stage_runtime.EventTriggerRecord(
                name=f'target_motion_start_{int(cycle_idx) + 1}',
                frame_idx=0 if int(cycle_idx) == 0 else int(follow_start_local),
                payload={
                    'cycle_idx': int(cycle_idx),
                    'hit_idx': int(cycle_idx + 1),
                    'kind': moving_target_schedule_local.spec.kind,
                    'frame_range': [0 if int(cycle_idx) == 0 else int(follow_start_local), int(interact_end_local - 1)],
                },
            )
        )
        event_triggers.append(
            dynamic_stage_runtime.EventTriggerRecord(
                name=f'follow_delay_end_{int(cycle_idx) + 1}',
                frame_idx=min(int(follow_start_local + int(follow_spec.reaction_delay)), int(interact_start_local - 1)),
                payload={
                    'cycle_idx': int(cycle_idx),
                    'hit_idx': int(cycle_idx + 1),
                    'reaction_delay_frames': int(follow_spec.reaction_delay),
                    'follow_branch_mode': str(follow_branch_mode),
                },
            )
        )
        event_triggers.append(
            dynamic_stage_runtime.EventTriggerRecord(
                name=f'interact_start_{int(cycle_idx) + 1}',
                frame_idx=int(interact_start_local),
                payload={'cycle_idx': int(cycle_idx), 'hit_idx': int(cycle_idx + 1), 'frame_range': [int(interact_start_local), int(interact_end_local - 1)]},
            )
        )

        moving_target_cycle_summaries.append({
            'cycle_idx': int(cycle_idx),
            'hit_idx': int(cycle_idx + 1),
            'request_slot': int(request_slot),
            'seed_retry_idx': int(seed_retry_idx),
            'first_follow_static_override': bool(int(cycle_idx) == 0),
            'first_follow_target_motion_profile': 'expert_like_grasp_start_continue_through_follow1_interact1' if int(cycle_idx) == 0 else None,
            'first_follow_hover_disabled': bool(cycle_result['first_follow_hover_disabled']),
            'follow_branch_mode': str(follow_branch_mode),
            'recover_mode': str(recover_branch_mode),
            'follow_runtime_meta': dict(cycle_result.get('follow_runtime_meta', {}) or {}),
            'follow_frame_range': [int(follow_start_local), int(interact_start_local - 1)],
            'interact_frame_range': [int(interact_start_local), int(interact_end_local - 1)],
            'hover_frame_range': None if cycle_result['hover_frame_range'] is None else [int(cycle_result['hover_frame_range'][0]), int(cycle_result['hover_frame_range'][1] - 1)],
            'sampled_target_world_xyz': np.asarray(cycle_result['sampled_target_world_xyz'], dtype=np.float32).tolist(),
            'sampled_target_translation_xyz': np.asarray(cycle_result['sampled_target_translation_xyz'], dtype=np.float32).tolist(),
            'move_frames': int(cycle_result['move_frames']),
            'follow_motion_frame_count': int(cycle_result.get('follow_motion_frame_count', cycle_result['move_frames'])),
            'follow_frames': int(cycle_result['follow_frame_count']),
            'interact_target_motion_enabled': bool(cycle_result.get('interact_target_world_schedule') is not None),
            'expert_move_duration': float(cycle_result['expert_move_duration']),
            'follow_hover_height': float(cycle_result['follow_hover_height']),
            'follow_hover_frame_count': int(cycle_result['follow_hover_frame_count']),
            'moving_target_schedule': moving_target_schedule_local.metadata_summary(),
            'expert_like_first_cycle_target_plan': cycle_result.get('expert_like_first_cycle_target_plan_meta'),
        })

        current_target_anchor_world_loop = np.asarray(interact_target_world_schedule[-1], dtype=np.float32)
        current_follow_anchor_xyz = np.asarray(cycle_result['interact_schedule'][-1], dtype=np.float32)
        current_output_frame = int(interact_end_local)

    final_recover_start = int(current_output_frame)
    final_recover_end = int(final_recover_start)
    recover_target_frame = getattr(stage_plan, 'recover_target_frame', None)
    # 当前 BBHD 主链按用户要求直接砍掉最终 recover：episode 在最后一次 interact 后结束。
    # legacy bundle 仍返回半开空区间 (start, start)，让 mainline 自然跳过 recover stage。
    recover_removed_meta: dict[str, Any] = {
        'recover_removed': True,
        'recover_frame_count': 0,
        'reason': 'user_requested_no_recover_segment',
        'recover_mode_before_removal': str(recover_branch_mode),
        'recover_source_target_frame_reference': None if recover_target_frame is None else int(recover_target_frame),
        'recover_source_window': [int(recover_window.start), int(recover_window.end)],
    }

    output_ee_schedule = np.asarray(np.concatenate(output_segments, axis=0), dtype=np.float32)
    target_world_xyz_schedule = np.asarray(np.concatenate(target_world_segments, axis=0), dtype=np.float32)
    target_translation_schedule = np.asarray(target_world_xyz_schedule - source_target_anchor_world[None, :], dtype=np.float32)
    target_rotation_schedule = _target_rotation_schedule_for_frames(output_ee_schedule.shape[0], float(initial_target_yaw_rad))
    source_frame_schedule = np.asarray(np.concatenate(source_frame_segments, axis=0), dtype=np.int32)
    output_frame_count = int(output_ee_schedule.shape[0])
    follow_ee_target_world_schedule = None
    follow_target_replan_meta: dict[str, Any] = {
        'enabled': False,
        'reason': 'target_motion_coupled_to_original_follow',
    }
    interact_reanchor_meta: dict[str, Any] = {
        'enabled': False,
        'reason': 'target_motion_coupled_to_original_follow',
    }

    independent_target_motion_plan = build_realworld_ab_target_motion_plan(
        ctx=ctx,
        source_demo_idx=int(source_demo_idx),
        request_slot=int(request_slot),
        seed_retry_idx=int(seed_retry_idx),
        task_entrypoint=str(task_entrypoint),
        frame_count=int(output_frame_count),
        source_target_anchor_world=np.asarray(source_target_anchor_world, dtype=np.float32),
        initial_target_yaw_rad=float(initial_target_yaw_rad),
    )
    if independent_target_motion_plan is not None:
        target_translation_schedule = np.asarray(independent_target_motion_plan['target_translation_schedule'], dtype=np.float32)
        target_rotation_schedule = np.asarray(independent_target_motion_plan['target_rotation_schedule'], dtype=np.float32)
        target_world_xyz_schedule = np.asarray(independent_target_motion_plan['target_world_xyz_schedule'], dtype=np.float32)
        if len(moving_target_schedules) == 0:
            moving_target_schedules.append(independent_target_motion_plan['moving_target_schedule'])
        else:
            moving_target_schedules[0] = independent_target_motion_plan['moving_target_schedule']

    # first-cycle 的专家式目标轨迹会在 cycle 内替换目标表；等全局 target 表最终确定后，
    # 再重规划 follow，并用新 follow 末帧重锚 interact，避免机器人继续追旧静态目标。
    output_ee_schedule, follow_ee_target_world_schedule, follow_target_replan_meta = _replan_follow_ranges_for_target_schedule(
        output_ee_schedule,
        target_world_xyz_schedule,
        tuple(loop_follow_frame_ranges),
        follow_reference_offset_xy=np.asarray(follow_reference_offset_xy, dtype=np.float32),
        follow_spec=follow_spec,
        follow_branch_mode=str(follow_branch_mode),
        ctx=ctx,
        source_demo_idx=int(source_demo_idx),
        task_entrypoint=str(task_entrypoint),
        active_ee_rpy_schedule=np.asarray(active_ee_rpy_schedule, dtype=np.float32),
        grasp_frame_end=int(grasp_frame_end),
        generated_endpose_seed_row_builder=generated_endpose_seed_row_builder,
        resolved_active_arm=str(resolved_active_arm),
    )
    output_ee_schedule, interact_reanchor_meta = _reanchor_interact_ranges_to_follow_terminals(
        output_ee_schedule,
        tuple(loop_follow_frame_ranges),
        tuple(loop_interact_frame_ranges),
        source_interact_template=np.asarray(source_interact_template, dtype=np.float32),
    )
    output_ee_schedule, interact_motion_compensation_meta = apply_interact_target_motion_compensation(
        output_ee_schedule,
        target_world_xyz_schedule,
        tuple(loop_interact_frame_ranges),
        follow_frame_ranges=tuple(loop_follow_frame_ranges),
        source_interact_template=np.asarray(source_interact_template, dtype=np.float32),
        source_target_anchor_world=np.asarray(source_target_anchor_world, dtype=np.float32),
        strike_align_mode=str(getattr(ctx, 'dynamic_interact_strike_align_mode', '') or ''),
        strike_hit_frame_mode=str(getattr(ctx, 'dynamic_interact_hit_frame_mode', 'min_ee_z') or 'min_ee_z'),
        strike_xy_bias=getattr(ctx, 'dynamic_interact_strike_xy_bias', None),
        hardcoded_strike_delta_xy_by_range=getattr(ctx, 'dynamic_interact_hardcoded_strike_delta_xy_by_range', None),
        carry_forward_between_ranges=not bool(independent_target_motion_plan is not None),
    )
    interact_motion_compensation_meta['recover_replanned_from_compensated_interact_anchor'] = False

    if follow_ee_target_world_schedule is None:
        follow_ee_target_world_schedule = np.full((output_frame_count, 3), np.nan, dtype=np.float32)
        for follow_start_local, follow_end_local in loop_follow_frame_ranges:
            follow_len_local = int(follow_end_local - follow_start_local)
            if follow_len_local <= 0:
                continue
            cycle_follow_ee_target = np.asarray(
                target_world_xyz_schedule[int(follow_start_local):int(follow_end_local)],
                dtype=np.float32,
            ).copy()
            cycle_follow_ee_target[:, :2] -= follow_reference_offset_xy[None, :]
            follow_ee_target_world_schedule[int(follow_start_local):int(follow_end_local)] = cycle_follow_ee_target[:follow_len_local]

    attachment_state_schedule = dynamic_trajectory_edit.build_attachment_state_schedule(
        total_frames=output_frame_count,
        hover_frame_ranges=tuple((int(start), int(end - 1)) for start, end in hover_frame_ranges),
        recover_frame_range=None,
        attached_frame_range=(int(object_attach_start_frame), output_frame_count - 1),
        meta={
            'source_demo_idx': int(source_demo_idx),
            'task_entrypoint': str(task_entrypoint),
            'dynamic_mode': 'follow_target_loop_interact',
        },
    )
    trajectory_result = dynamic_trajectory_edit.DynamicTrajectoryEditResult(
        edited_ee_xyz_schedule=np.asarray(output_ee_schedule, dtype=np.float32),
        follow_xyz_schedule=np.asarray(output_ee_schedule, dtype=np.float32),
        attachment_state_schedule=attachment_state_schedule,
        commit_frame_range=None,
        recover_frame_range=None,
        meta={
            'source_demo_idx': int(source_demo_idx),
            'request_slot': int(request_slot),
            'seed_retry_idx': int(seed_retry_idx),
            'task_entrypoint': str(task_entrypoint),
            'dynamic_segment': 'follow_interact_loop',
            'follow_cycle_count': int(follow_cycle_count),
            'target_motion_profile': 'realworld_ab_independent' if independent_target_motion_plan is not None else 'follow_coupled_reference',
            'target_motion_decoupled_from_robot': bool(independent_target_motion_plan is not None),
            'loop_follow_frame_ranges': [[int(s), int(e - 1)] for s, e in loop_follow_frame_ranges],
            'loop_interact_frame_ranges': [[int(s), int(e - 1)] for s, e in loop_interact_frame_ranges],
            'follow_branch_mode': str(follow_branch_mode),
            'recover_mode': str(recover_branch_mode),
            'hover_frame_ranges': [[int(s), int(e - 1)] for s, e in hover_frame_ranges],
            'recover_frame_range': [int(final_recover_start), int(final_recover_end)],
            'recover_bridge_frame_count': 0,
            'recover_replay_start_frame': int(final_recover_start),
            'recover_target_semantic': 'removed',
            'recover_target_joint_source': None,
            'recover_source_target_frame_reference': None if recover_target_frame is None else int(recover_target_frame),
            'recover_planner_target_frame': None,
            'recover_plan_meta': dict(recover_removed_meta),
            'interact_target_motion_compensation': dict(interact_motion_compensation_meta),
            'interact_reanchor_to_follow_terminal': dict(interact_reanchor_meta),
            'follow_target_replan': dict(follow_target_replan_meta),
            'follow_reference_offset_xy': np.asarray(follow_reference_offset_xy, dtype=np.float32).tolist(),
            'follow_reference_source_target_anchor_world_xy': np.asarray(source_target_anchor_world[:2], dtype=np.float32).tolist(),
            'source_target_anchor_meta': dict(source_target_anchor_meta),
            'source_anchor_semantic': str(source_target_anchor_meta.get('source_target_anchor_source', source_target_anchor_meta.get('source', 'bbox_top_center')) or 'bbox_top_center'),
            'follow_reference_initial_target_anchor_world_xy': np.asarray(initial_target_anchor_world[:2], dtype=np.float32).tolist(),
            'follow_hover_height': float(follow_runtime_config.hover_height),
            'follow_hover_frame_count': int(follow_runtime_config.hover_frame_count),
        },
    )

    source_ee_output_schedule = np.asarray([
        np.asarray(parsed_source.source_ee_xyz_schedule[int(np.clip(src_idx, 0, parsed_source.source_ee_xyz_schedule.shape[0] - 1))], dtype=np.float32)
        for src_idx in source_frame_schedule.tolist()
    ], dtype=np.float32)
    robot_translation_schedule = np.asarray(output_ee_schedule - source_ee_output_schedule[:, :3], dtype=np.float32)

    overall_follow_frame_range = None
    if len(loop_follow_frame_ranges) != 0 and len(loop_interact_frame_ranges) != 0:
        overall_follow_frame_range = (int(loop_follow_frame_ranges[0][0]), int(loop_interact_frame_ranges[-1][1] - 1))

    stage_runtime_plan = dynamic_stage_runtime.build_dynamic_stage_plan(
        total_frames=output_frame_count,
        attachment_state_schedule=trajectory_result.attachment_state_schedule,
        follow_frame_range=overall_follow_frame_range,
        hover_frame_range=(int(stage_plan.skill_1.start), max(int(stage_plan.motion_2.start) - 1, int(stage_plan.skill_1.start))),
        hover_frame_ranges=tuple((int(start), int(end - 1)) for start, end in hover_frame_ranges),
        recover_frame_range=None,
        event_triggers=event_triggers,
        meta={
            'reference_env': 'beat_block_hammer_dynamic',
            'retry_budget': int(follow_spec.retry_budget),
            'dynamic_layout': 'grasp_then_follow_interact_loop_no_recover',
            'interact_semantic_enabled': True,
            'interact_target_motion_compensation': dict(interact_motion_compensation_meta),
            'interact_reanchor_to_follow_terminal': dict(interact_reanchor_meta),
            'follow_target_replan': dict(follow_target_replan_meta),
            'follow_cycle_count': int(follow_cycle_count),
        },
    )

    async_scene_spec = stage_scene_runtime.AsynchronousSceneEditSpec(
        target_schedule=target_translation_schedule,
        tool_schedule=robot_translation_schedule,
        robot_schedule=robot_translation_schedule,
        attachment_state_schedule=trajectory_result.attachment_state_schedule,
        meta={
            'source': 'bbhl_loop1_dynamic_runtime_follow_interact',
            'stage_plan': 'grasp->(follow->interact)*N',
            'dynamic_mode': 'follow_target_loop_interact',
            'target_motion_profile': 'realworld_ab_independent' if independent_target_motion_plan is not None else 'follow_coupled_reference',
            'target_motion_decoupled_from_robot': bool(independent_target_motion_plan is not None),
            'interact_target_motion_compensation': dict(interact_motion_compensation_meta),
            'interact_reanchor_to_follow_terminal': dict(interact_reanchor_meta),
            'follow_target_replan': dict(follow_target_replan_meta),
        },
    )

    initial_interact_frame_range = None if len(loop_interact_frame_ranges) == 0 else tuple(loop_interact_frame_ranges[0])
    return DynamicFollowLoopRuntimeResult(
        moving_target_schedule=moving_target_schedules[0],
        moving_target_schedules=tuple(moving_target_schedules),
        moving_target_cycle_summaries=moving_target_cycle_summaries,
        target_translation_schedule=target_translation_schedule,
        target_rotation_schedule=target_rotation_schedule,
        target_world_xyz_schedule=target_world_xyz_schedule,
        follow_spec=follow_spec,
        follow_reference_offset_xy=np.asarray(follow_reference_offset_xy, dtype=np.float32),
        follow_ee_target_world_schedule=np.asarray(follow_ee_target_world_schedule, dtype=np.float32),
        trajectory_result=trajectory_result,
        dynamic_stage_plan=stage_runtime_plan,
        async_scene_spec=async_scene_spec,
        dynamic_mode='follow_target_loop_interact',
        source_frame_schedule=source_frame_schedule,
        follow_cycle_count=int(follow_cycle_count),
        loop_follow_frame_ranges=tuple(loop_follow_frame_ranges),
        loop_interact_frame_ranges=tuple(loop_interact_frame_ranges),
        commit_frame_ranges=(),
        hover_frame_ranges=tuple(hover_frame_ranges),
        recover_frame_range=(int(final_recover_start), int(final_recover_end)),
        initial_interact_frame_range=initial_interact_frame_range,
        recover_bridge_frame_count=0,
        recover_replay_start_frame=int(final_recover_start),
        recover_plan_meta={
            **dict(recover_removed_meta),
            'recover_target_semantic': 'removed',
            'recover_target_joint_source': None,
            'recover_source_target_frame_reference': None if recover_target_frame is None else int(recover_target_frame),
            'recover_planner_target_frame': None,
        },
        recover_replay_source_frame_range=(int(recover_window.start), int(recover_window.end)),
    )


def _target_rotation_schedule_for_frames(frame_count: int, yaw_rad: float) -> np.ndarray:
    c = float(np.cos(float(yaw_rad)))
    s = float(np.sin(float(yaw_rad)))
    rot = np.asarray([
        [c, -s, 0.0],
        [s, c, 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float32)
    return np.repeat(np.asarray(rot, dtype=np.float32)[None, ...], int(frame_count), axis=0)


__all__ = [
    'DynamicFollowLoopRuntimeResult',
    'DynamicFollowRuntimeConfig',
    'DynamicReferenceWorkspaceConfig',
    'apply_interact_target_motion_compensation',
    'build_follow_interact_cycle',
    'build_follow_loop_runtime_result',
    'build_initial_dynamic_target_motion_plan',
    'build_realworld_ab_target_motion_plan',
    'build_target_only_moving_runtime_bundle',
    'ctx_scalar',
    'expand_partial_rotation_schedule',
    'expand_partial_translation_schedule',
    'follow_runtime_config_from_ctx',
    'reference_workspace_config_from_ctx',
    'resolve_schedule_kind',
    'resolve_waypoints',
    'sample_reference_target',
    'target_rotation_schedule_from_moving_target_schedule',
]
