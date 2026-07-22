"""动态增强运行时的轻量辅助函数。

这些函数原本散落在 augment_two_stage.py 的 _build_dynamic_runtime_bundle 里。
先把纯参数解析 / 目标采样 / waypoint 推导外移，避免神类继续承载
不依赖主链闭包状态的工具逻辑。
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from utils.augment.common_stages import interact as interact_stage, recover as recover_stage
from utils.augment.task_orchestration import bbhd_aplus_yaw_patch
from . import dynamic_stage_runtime, dynamic_target_runtime, dynamic_trajectory_edit, stage_scene_runtime
from ..ik import ik_utils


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
    patched_ee_rotation_schedule: np.ndarray | None = None
    patched_ee_rpy_schedule: np.ndarray | None = None
    aplus_yaw_patch_meta: dict[str, Any] | None = None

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
            'patched_ee_rotation_schedule': self.patched_ee_rotation_schedule,
            'patched_ee_rpy_schedule': self.patched_ee_rpy_schedule,
            'aplus_yaw_patch_meta': dict(self.aplus_yaw_patch_meta or {}),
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
    """为动态 target 采样显式混入运行基座 / request slot / retry 维度。"""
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
        block_motion_x_min=float(ctx_scalar(ctx, 'dynamic_reference_block_motion_x_min', -0.30, float)),
        block_motion_x_max=float(ctx_scalar(ctx, 'dynamic_reference_block_motion_x_max', 0.30, float)),
        block_motion_y_min=float(ctx_scalar(ctx, 'dynamic_reference_block_motion_y_min', -0.04, float)),
        block_motion_y_max=float(ctx_scalar(ctx, 'dynamic_reference_block_motion_y_max', 0.16, float)),
        target_x_margin=float(ctx_scalar(ctx, 'dynamic_reference_target_x_margin', 0.0, float)),
        target_y_margin=float(ctx_scalar(ctx, 'dynamic_reference_target_y_margin', 0.01, float)),
        target_y_max=float(ctx_scalar(ctx, 'dynamic_reference_target_y_max', 0.08, float)),
        block_half_center_margin=float(ctx_scalar(ctx, 'dynamic_reference_block_half_center_margin', 0.005, float)),
    )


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


def _range_bounds(value) -> tuple[float, float]:
    bounds = np.asarray(value, dtype=np.float32).reshape(2)
    lo, hi = sorted(float(v) for v in bounds.tolist())
    return float(lo), float(hi)


def _range_or_default(value, default: tuple[float, float]) -> tuple[float, float]:
    if value is None or (isinstance(value, str) and value == ''):
        return float(default[0]), float(default[1])
    return _range_bounds(value)


def _range_as_list(bounds: tuple[float, float] | None) -> list[float] | None:
    if bounds is None:
        return None
    return [float(bounds[0]), float(bounds[1])]


def _intersect_range(lhs: tuple[float, float], rhs: tuple[float, float]) -> tuple[float, float] | None:
    lhs_lo, lhs_hi = _range_bounds(lhs)
    rhs_lo, rhs_hi = _range_bounds(rhs)
    lo = max(float(lhs_lo), float(rhs_lo))
    hi = min(float(lhs_hi), float(rhs_hi))
    if hi < lo - 1e-8:
        return None
    return float(lo), float(max(lo, hi))


def _sample_float_range(rng: np.random.Generator, bounds: tuple[float, float]) -> float:
    lo, hi = _range_bounds(bounds)
    if abs(float(hi) - float(lo)) < 1e-8:
        return float(lo)
    return float(rng.uniform(float(lo), float(hi)))


def _sample_signed_range(rng: np.random.Generator, bounds, default: tuple[float, float]) -> float:
    if bounds is None or bounds == '':
        lo, hi = default
    else:
        lo, hi = _range_bounds(bounds)
    if abs(float(hi) - float(lo)) < 1e-8:
        return float(lo)
    return float(rng.uniform(float(lo), float(hi)))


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


def _sample_frame_delay_range(rng: np.random.Generator, bounds: tuple[float, float] | None) -> int:
    if bounds is None:
        return 0
    lo, hi = bounds
    lo_i = max(0, int(np.floor(float(lo))))
    hi_i = max(lo_i, int(np.ceil(float(hi))))
    if hi_i <= lo_i:
        return int(lo_i)
    return int(rng.integers(lo_i, hi_i + 1))


def _xy_in_configured_region(ctx, xy: np.ndarray, *, region_name: str, margin: float = 0.0) -> bool:
    key = str(region_name or '').strip().lower()
    if key not in {'a', 'b'}:
        raise ValueError(f'未知 target region: {region_name}')
    x_range = getattr(ctx, f'dynamic_target_region_{key}_x_range')
    y_range = getattr(ctx, f'dynamic_target_region_{key}_y_range')
    x_bounds = np.asarray(x_range, dtype=np.float32).reshape(2)
    y_bounds = np.asarray(y_range, dtype=np.float32).reshape(2)
    x_min, x_max = sorted(float(v) for v in x_bounds.tolist())
    y_min, y_max = sorted(float(v) for v in y_bounds.tolist())
    xy_arr = np.asarray(xy, dtype=np.float32).reshape(-1)[:2]
    return bool(
        x_min - float(margin) <= float(xy_arr[0]) <= x_max + float(margin)
        and y_min - float(margin) <= float(xy_arr[1]) <= y_max + float(margin)
    )


def _ab_follow_destination_region(cycle_idx: int) -> str:
    # A->B->A->B 三段运动分别对应 follow1 进入 B+、follow2 进入 A+、follow3 进入 B+。
    return 'b' if int(cycle_idx) % 2 == 0 else 'a'


def _xy_in_ab_plus_halfspace(ctx, xy: np.ndarray, *, region_name: str, margin: float = 0.0) -> bool:
    key = str(region_name or '').strip().lower()
    if key not in {'a', 'b'}:
        raise ValueError(f'未知 target region: {region_name}')
    xy_arr = np.asarray(xy, dtype=np.float32).reshape(2)
    y_split = float(getattr(ctx, 'dynamic_follow_ab_plus_y_split', 0.3) or 0.3)
    if key == 'a':
        return bool(float(xy_arr[1]) >= y_split - float(margin))
    return bool(float(xy_arr[1]) <= y_split + float(margin))


def _is_realworld_ab_profile(ctx) -> bool:
    profile = str(getattr(ctx, 'dynamic_target_motion_profile', '') or '').strip().lower()
    sampling_mode = str(getattr(ctx, 'dynamic_target_sampling_mode', '') or '').strip().lower()
    return bool(
        profile in {'realworld_ab_independent', 'ab_independent', 'realworld_ab'}
        or sampling_mode in {'realworld_ab_independent', 'ab_independent', 'realworld_ab'}
    )


def _realworld_ab_transition_gate(ctx) -> str:
    return str(getattr(ctx, 'dynamic_target_transition_gate', 'follow_settle') or 'follow_settle').strip().lower()


def _realworld_ab_uses_follow_gate(ctx) -> bool:
    return bool(_is_realworld_ab_profile(ctx) and _realworld_ab_transition_gate(ctx) in {'follow_settle', 'follow_settle_or_max', 'gated', 'follow_gated'})


def _sample_realworld_ab_motion_layout(
    ctx,
    *,
    source_demo_idx: int,
    source_target_anchor_world: np.ndarray,
    request_slot: int = 0,
    seed_retry_idx: int = 0,
) -> dict[str, Any]:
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
    region_b_x_range = getattr(ctx, 'dynamic_target_region_b_x_range', [0.2, 0.45])
    region_b_y_range = getattr(ctx, 'dynamic_target_region_b_y_range', [-0.1, 0.1])
    endpoint_sampling_mode = str(getattr(ctx, 'dynamic_target_ab_endpoint_sampling_mode', 'independent') or 'independent').strip().lower()
    sampled_delta_xy = None
    delta_component = None
    unclipped_region_b_xy = None
    endpoint_sampling_boundary_policy = 'independent_b_region_sample'
    feasible_delta_x_range = None
    feasible_delta_y_range = None
    configured_delta_x_range = None
    configured_delta_y_range = None
    endpoint_sampling_preferred_delta_component = None
    endpoint_sampling_retry_count = 0
    endpoint_sampling_fallback_applied = False
    endpoint_sampling_fallback_reason = ''
    endpoint_clipping_applied = False
    if endpoint_sampling_mode in {'correlated_delta', 'delta', 'a_to_b_delta', 'correlated'}:
        endpoint_sampling_boundary_policy = 'feasible_delta_intersection'
        left_bias_prob = min(max(float(getattr(ctx, 'dynamic_target_ab_delta_left_bias_probability', 0.0) or 0.0), 0.0), 1.0)
        b_x_min, b_x_max = _range_bounds(region_b_x_range)
        b_y_min, b_y_max = _range_bounds(region_b_y_range)
        main_delta_x_range = _range_or_default(getattr(ctx, 'dynamic_target_ab_delta_x_range', None), (0.04, 0.16))
        left_delta_x_range = _range_or_default(getattr(ctx, 'dynamic_target_ab_delta_x_left_bias_range', None), (-0.03, 0.03))
        delta_y_range = _range_or_default(getattr(ctx, 'dynamic_target_ab_delta_y_range', None), (-0.39, -0.28))

        def _try_feasible_delta(candidate_a_xy: np.ndarray, *, preferred_component: str):
            # 对当前 A 点，把配置 delta 与 B bounds - A 做交集；正常路径不再靠 clip 修正 B。
            branch_order = [str(preferred_component)]
            other_component = 'left_bias' if str(preferred_component) == 'main' else 'main'
            if other_component not in branch_order:
                branch_order.append(other_component)
            b_x_delta_range = (float(b_x_min) - float(candidate_a_xy[0]), float(b_x_max) - float(candidate_a_xy[0]))
            b_y_delta_range = (float(b_y_min) - float(candidate_a_xy[1]), float(b_y_max) - float(candidate_a_xy[1]))
            for component in branch_order:
                candidate_delta_x_range = left_delta_x_range if component == 'left_bias' else main_delta_x_range
                dx_feasible = _intersect_range(candidate_delta_x_range, b_x_delta_range)
                dy_feasible = _intersect_range(delta_y_range, b_y_delta_range)
                if dx_feasible is None or dy_feasible is None:
                    continue
                delta_x = _sample_float_range(rng, dx_feasible)
                delta_y = _sample_float_range(rng, dy_feasible)
                return {
                    'component': str(component),
                    'delta_xy': np.asarray([float(delta_x), float(delta_y)], dtype=np.float32),
                    'feasible_delta_x_range': dx_feasible,
                    'feasible_delta_y_range': dy_feasible,
                    'configured_delta_x_range': candidate_delta_x_range,
                    'configured_delta_y_range': delta_y_range,
                }
            return None

        max_endpoint_sampling_attempts = 16
        last_preferred_component = 'main'
        feasible_sample = None
        for attempt_idx in range(int(max_endpoint_sampling_attempts)):
            if int(attempt_idx) > 0:
                region_a_xy = _sample_xy_from_range(
                    rng,
                    getattr(ctx, 'dynamic_target_region_a_x_range', [0.1, 0.45]),
                    getattr(ctx, 'dynamic_target_region_a_y_range', [0.4, 0.5]),
                )
            use_left_bias = bool(float(rng.uniform(0.0, 1.0)) < float(left_bias_prob))
            last_preferred_component = 'left_bias' if use_left_bias else 'main'
            endpoint_sampling_preferred_delta_component = str(last_preferred_component)
            feasible_sample = _try_feasible_delta(region_a_xy, preferred_component=last_preferred_component)
            endpoint_sampling_retry_count = int(attempt_idx)
            if feasible_sample is not None:
                break

        if feasible_sample is not None:
            delta_component = str(feasible_sample['component'])
            sampled_delta_xy = np.asarray(feasible_sample['delta_xy'], dtype=np.float32)
            feasible_delta_x_range = feasible_sample['feasible_delta_x_range']
            feasible_delta_y_range = feasible_sample['feasible_delta_y_range']
            configured_delta_x_range = feasible_sample['configured_delta_x_range']
            configured_delta_y_range = feasible_sample['configured_delta_y_range']
            region_b_xy = np.asarray(region_a_xy + sampled_delta_xy, dtype=np.float32)
            unclipped_region_b_xy = np.asarray(region_b_xy, dtype=np.float32)
        else:
            endpoint_sampling_fallback_applied = True
            endpoint_sampling_fallback_reason = 'no_feasible_delta_range_after_a_resampling'
            delta_component = 'fallback_independent_b'
            endpoint_sampling_preferred_delta_component = str(last_preferred_component)
            region_b_xy = _sample_xy_from_range(
                rng,
                region_b_x_range,
                region_b_y_range,
            )
            sampled_delta_xy = np.asarray(region_b_xy - region_a_xy, dtype=np.float32)
            unclipped_region_b_xy = np.asarray(region_b_xy, dtype=np.float32)
            configured_delta_x_range = main_delta_x_range
            configured_delta_y_range = delta_y_range
    else:
        endpoint_sampling_mode = 'independent'
        region_b_xy = _sample_xy_from_range(
            rng,
            region_b_x_range,
            region_b_y_range,
        )
        sampled_delta_xy = np.asarray(region_b_xy - region_a_xy, dtype=np.float32)
        unclipped_region_b_xy = np.asarray(region_b_xy, dtype=np.float32)
        delta_component = 'independent'
        configured_delta_x_range = None
        configured_delta_y_range = None
    region_a_world = source_anchor.copy()
    region_b_world = source_anchor.copy()
    region_a_world[:2] = region_a_xy
    region_b_world[:2] = region_b_xy
    first_ab_speed_multiplier_range = _optional_positive_range(
        getattr(ctx, 'dynamic_target_first_ab_speed_multiplier_range', None),
        name='dynamic_target_first_ab_speed_multiplier_range',
    )
    ab_speed_multiplier_range = _optional_positive_range(
        getattr(ctx, 'dynamic_target_ab_speed_multiplier_range', None),
        name='dynamic_target_ab_speed_multiplier_range',
    )
    ba_speed_multiplier_range = _optional_positive_range(
        getattr(ctx, 'dynamic_target_ba_speed_multiplier_range', None),
        name='dynamic_target_ba_speed_multiplier_range',
    )
    return {
        'source_anchor_world': source_anchor.astype(np.float32),
        'region_a_world': region_a_world.astype(np.float32),
        'region_b_world': region_b_world.astype(np.float32),
        'ab_speed_multiplier': float(_sample_positive_range(rng, first_ab_speed_multiplier_range or ab_speed_multiplier_range, 1.0)),
        'ba_speed_multiplier': float(_sample_positive_range(rng, ba_speed_multiplier_range, 1.0)),
        'final_ab_speed_multiplier': float(_sample_positive_range(rng, ab_speed_multiplier_range, 1.0)),
        'endpoint_sampling_mode': str(endpoint_sampling_mode),
        'sampled_delta_xy': np.asarray(sampled_delta_xy, dtype=np.float32),
        'unclipped_region_b_xy': np.asarray(unclipped_region_b_xy, dtype=np.float32),
        'delta_component': str(delta_component),
        'delta_left_bias_probability': float(getattr(ctx, 'dynamic_target_ab_delta_left_bias_probability', 0.0) or 0.0),
        'endpoint_sampling_boundary_policy': str(endpoint_sampling_boundary_policy),
        'feasible_delta_x_range': _range_as_list(feasible_delta_x_range),
        'feasible_delta_y_range': _range_as_list(feasible_delta_y_range),
        'configured_delta_x_range': _range_as_list(configured_delta_x_range),
        'configured_delta_y_range': _range_as_list(configured_delta_y_range),
        'endpoint_sampling_preferred_delta_component': None if endpoint_sampling_preferred_delta_component is None else str(endpoint_sampling_preferred_delta_component),
        'endpoint_sampling_retry_count': int(endpoint_sampling_retry_count),
        'endpoint_sampling_fallback_applied': bool(endpoint_sampling_fallback_applied),
        'endpoint_sampling_fallback_reason': str(endpoint_sampling_fallback_reason),
        'endpoint_clipping_applied': bool(endpoint_clipping_applied),
        'first_ab_speed_multiplier_range': first_ab_speed_multiplier_range,
        'ab_speed_multiplier_range': ab_speed_multiplier_range,
        'ba_speed_multiplier_range': ba_speed_multiplier_range,
        'rng_seed': int(rng_seed),
        'request_slot': int(request_slot),
        'seed_retry_idx': int(seed_retry_idx),
    }


def _realworld_ab_cycle_speed_multiplier(layout: dict[str, Any], cycle_idx: int) -> float:
    if int(cycle_idx) == 0:
        return float(layout.get('ab_speed_multiplier', 1.0))
    if int(cycle_idx) % 2 == 0:
        return float(layout.get('final_ab_speed_multiplier', layout.get('ab_speed_multiplier', 1.0)))
    return float(layout.get('ba_speed_multiplier', 1.0))


def _build_grasp_started_first_ab_schedule(
    *,
    ctx,
    realworld_ab_layout: dict[str, Any],
    reference_block_speed: float,
    capture_frame_sec: float,
    min_frame_count: int,
    first_follow_start_frame: int,
) -> dict[str, Any]:
    """构造第一段 A->B 物块轨迹。

    BBHD realworld 允许物块先静止一小段时间，再启动 A->B；A+/B+ 门控下，
    首段会自动延后到 follow1 附近跨过中线，保证敲击时物块仍在移动。
    """
    source_anchor = np.asarray(realworld_ab_layout['source_anchor_world'], dtype=np.float32).reshape(3)
    region_a_world = np.asarray(realworld_ab_layout['region_a_world'], dtype=np.float32).reshape(3)
    region_b_world = np.asarray(realworld_ab_layout['region_b_world'], dtype=np.float32).reshape(3)
    speed_multiplier = _realworld_ab_cycle_speed_multiplier(realworld_ab_layout, 0)
    configured_initial_hold_frames = max(0, int(getattr(ctx, 'dynamic_target_initial_hold_frames', 0) or 0))
    shift_xy = float(np.linalg.norm(np.asarray(region_b_world[:2] - region_a_world[:2], dtype=np.float32)))
    move_duration = float(shift_xy / max(float(reference_block_speed) * max(float(speed_multiplier), 1e-6), 1e-6))
    move_frames = max(2, int(np.ceil(move_duration / max(float(capture_frame_sec), 1e-6))) + 1)
    configured_move_frames = getattr(ctx, 'dynamic_target_motion_frame_count', None)
    if configured_move_frames is not None:
        move_frames = max(2, int(configured_move_frames))
    # A+/B+ 门控要让首段在 follow1 期间跨过 y 中线，而不是在 grasp 中提前到 B 后静止等待。
    y0 = float(region_a_world[1])
    y1 = float(region_b_world[1])
    y_split = float(getattr(ctx, 'dynamic_follow_ab_plus_y_split', 0.3) or 0.3)
    if abs(y1 - y0) > 1e-8:
        split_alpha = float(np.clip((y_split - y0) / (y1 - y0), 0.0, 1.0))
    else:
        split_alpha = 1.0
    split_local_frame = int(np.ceil(split_alpha * float(max(int(move_frames) - 1, 1))))
    auto_hold_frames = max(0, int(first_follow_start_frame) - int(split_local_frame))
    initial_hold_frames = max(int(configured_initial_hold_frames), int(auto_hold_frames))
    frame_count = max(int(min_frame_count), int(initial_hold_frames) + int(move_frames))
    move_frame_idx = np.maximum(np.arange(int(frame_count), dtype=np.float32) - float(initial_hold_frames), 0.0)
    alphas = np.clip(
        move_frame_idx / float(max(int(move_frames) - 1, 1)),
        0.0,
        1.0,
    )
    target_world_schedule = (
        region_a_world[None, :] * (1.0 - alphas[:, None])
        + region_b_world[None, :] * alphas[:, None]
    ).astype(np.float32)
    target_translation_schedule = np.asarray(target_world_schedule - source_anchor[None, :], dtype=np.float32)
    spec = dynamic_target_runtime.MovingTargetScheduleSpec.from_inputs(
        kind='linear',
        start_frame=int(initial_hold_frames),
        end_frame=int(initial_hold_frames) + max(int(move_frames) - 1, 0),
        start_translation=np.asarray(region_a_world - source_anchor, dtype=np.float32),
        end_translation=np.asarray(region_b_world - source_anchor, dtype=np.float32),
        waypoints=[],
        jitter_scale=0.0,
        seed=int(realworld_ab_layout.get('rng_seed', _dynamic_target_request_seed(
            ctx,
            source_demo_idx=0,
            stream_offset=503,
        ))),
        meta={
            'source': 'dynamic_runtime_support.realworld_ab_follow_gated_grasp_start',
            'motion_profile': 'realworld_ab_independent',
            'motion_sequence': 'A->B->A->B',
            'target_motion_start_frame': int(initial_hold_frames),
            'target_motion_start_stage': 'grasp',
            'target_initial_hold_frames': int(initial_hold_frames),
            'target_configured_initial_hold_frames': int(configured_initial_hold_frames),
            'target_auto_hold_frames_for_ab_plus_gate': int(auto_hold_frames),
            'target_first_follow_start_frame': int(first_follow_start_frame),
            'target_ab_plus_split_local_frame': int(split_local_frame),
            'target_ab_plus_y_split': float(y_split),
            'grasp_started_target_motion': True,
            'first_follow_uses_precomputed_grasp_started_target': True,
            'first_ab_motion_global_move_frames': int(move_frames),
            'speed_multiplier': float(speed_multiplier),
            'rng_seed': int(realworld_ab_layout.get('rng_seed', -1)),
            'request_slot': int(realworld_ab_layout.get('request_slot', 0)),
            'seed_retry_idx': int(realworld_ab_layout.get('seed_retry_idx', 0)),
            'first_ab_speed_multiplier_range': None if realworld_ab_layout.get('first_ab_speed_multiplier_range') is None else [float(realworld_ab_layout['first_ab_speed_multiplier_range'][0]), float(realworld_ab_layout['first_ab_speed_multiplier_range'][1])],
            'endpoint_sampling_mode': str(realworld_ab_layout.get('endpoint_sampling_mode', 'independent')),
            'sampled_delta_xy': np.asarray(realworld_ab_layout.get('sampled_delta_xy', region_b_world[:2] - region_a_world[:2]), dtype=np.float32).tolist(),
            'unclipped_region_b_xy': np.asarray(realworld_ab_layout.get('unclipped_region_b_xy', region_b_world[:2]), dtype=np.float32).tolist(),
            'delta_component': str(realworld_ab_layout.get('delta_component', 'independent')),
            'delta_left_bias_probability': float(realworld_ab_layout.get('delta_left_bias_probability', 0.0) or 0.0),
            'endpoint_sampling_boundary_policy': str(realworld_ab_layout.get('endpoint_sampling_boundary_policy', 'independent_b_region_sample')),
            'feasible_delta_x_range': realworld_ab_layout.get('feasible_delta_x_range'),
            'feasible_delta_y_range': realworld_ab_layout.get('feasible_delta_y_range'),
            'configured_delta_x_range': realworld_ab_layout.get('configured_delta_x_range'),
            'configured_delta_y_range': realworld_ab_layout.get('configured_delta_y_range'),
            'endpoint_sampling_preferred_delta_component': realworld_ab_layout.get('endpoint_sampling_preferred_delta_component'),
            'endpoint_sampling_retry_count': int(realworld_ab_layout.get('endpoint_sampling_retry_count', 0) or 0),
            'endpoint_sampling_fallback_applied': bool(realworld_ab_layout.get('endpoint_sampling_fallback_applied', False)),
            'endpoint_sampling_fallback_reason': str(realworld_ab_layout.get('endpoint_sampling_fallback_reason', '')),
            'endpoint_clipping_applied': bool(realworld_ab_layout.get('endpoint_clipping_applied', False)),
            'reference_block_speed': float(reference_block_speed),
            'reference_capture_frame_sec': float(capture_frame_sec),
            'sampled_region_a_world_xyz': region_a_world.tolist(),
            'sampled_region_b_world_xyz': region_b_world.tolist(),
        },
    )
    moving_target_schedule = dynamic_target_runtime.build_moving_target_schedule(spec)
    return {
        'moving_target_schedule': moving_target_schedule,
        'target_world_xyz_schedule': target_world_schedule,
        'target_translation_schedule': target_translation_schedule,
        'move_frames': int(move_frames),
        'initial_hold_frames': int(initial_hold_frames),
        'configured_initial_hold_frames': int(configured_initial_hold_frames),
        'auto_hold_frames_for_ab_plus_gate': int(auto_hold_frames),
        'ab_plus_split_local_frame': int(split_local_frame),
        'ab_plus_y_split': float(y_split),
        'speed_multiplier': float(speed_multiplier),
        'move_duration': float(move_duration),
    }


def _build_realworld_ab_global_independent_schedule(
    *,
    ctx,
    realworld_ab_layout: dict[str, Any],
    reference_block_speed: float,
    capture_frame_sec: float,
    frame_count: int,
    first_follow_start_frame: int,
    follow_cycle_count: int,
    interact_frame_count: int,
    initial_target_yaw_rad: float,
) -> dict[str, Any]:
    """一次性构造 A->B->A->B target 时间轴。

    A+/B+ 只作为机械臂 follow->interact 的读表触发条件；物块不会因为进入 A+/B+
    停止，也不会在每个 follow 段重新生成一段局部 target schedule。
    """
    source_anchor = np.asarray(realworld_ab_layout['source_anchor_world'], dtype=np.float32).reshape(3)
    region_a_world = np.asarray(realworld_ab_layout['region_a_world'], dtype=np.float32).reshape(3)
    region_b_world = np.asarray(realworld_ab_layout['region_b_world'], dtype=np.float32).reshape(3)
    frame_count = max(int(frame_count), 1)
    configured_initial_hold_frames = max(0, int(getattr(ctx, 'dynamic_target_initial_hold_frames', 0) or 0))
    y_split = float(getattr(ctx, 'dynamic_follow_ab_plus_y_split', 0.3) or 0.3)
    schedule_rng_seed = (int(realworld_ab_layout.get('rng_seed', 0)) + 20011) & 0xFFFFFFFF
    schedule_rng = np.random.default_rng(int(schedule_rng_seed))
    path_jitter_xy_max = max(0.0, float(ctx_scalar(ctx, 'dynamic_target_ab_path_jitter_xy_m', 0.0, float)))
    path_jitter_smooth_window = max(1, int(ctx_scalar(ctx, 'dynamic_target_ab_path_jitter_smooth_window_frames', 1, int)))
    speed_jitter_range = _optional_positive_range(
        getattr(ctx, 'dynamic_target_ab_speed_jitter_multiplier_range', None),
        name='dynamic_target_ab_speed_jitter_multiplier_range',
    )
    follow_delay_range = _optional_positive_range(
        getattr(ctx, 'dynamic_follow_reaction_delay_frame_range', None),
        name='dynamic_follow_reaction_delay_frame_range',
    )
    turn_pause_range = _optional_positive_range(
        getattr(ctx, 'dynamic_target_ab_turn_pause_frame_range', None),
        name='dynamic_target_ab_turn_pause_frame_range',
    )

    def _sample_turn_pause_frames() -> int:
        if turn_pause_range is None:
            return 0
        lo, hi = turn_pause_range
        lo_i = max(0, int(np.floor(float(lo))))
        hi_i = max(lo_i, int(np.ceil(float(hi))))
        if hi_i <= lo_i:
            return int(lo_i)
        return int(schedule_rng.integers(lo_i, hi_i + 1))

    def _smooth_path_jitter_xy(frame_len: int) -> np.ndarray:
        frame_len = max(int(frame_len), 0)
        if frame_len <= 2 or float(path_jitter_xy_max) <= 0.0:
            return np.zeros((frame_len, 2), dtype=np.float32)
        jitter = schedule_rng.uniform(
            -float(path_jitter_xy_max),
            float(path_jitter_xy_max),
            size=(frame_len, 2),
        ).astype(np.float32)
        if int(path_jitter_smooth_window) > 1:
            window = min(int(path_jitter_smooth_window), int(frame_len))
            kernel = np.ones(int(window), dtype=np.float32) / float(window)
            for axis in range(2):
                jitter[:, axis] = np.convolve(jitter[:, axis], kernel, mode='same').astype(np.float32)
        # 端点固定在真实 A/B 采样点；中间帧加入平滑扰动，避免白噪声式抖动。
        fade = np.sin(np.linspace(0.0, np.pi, int(frame_len))).astype(np.float32)
        jitter *= fade[:, None]
        jitter[0, :] = 0.0
        jitter[-1, :] = 0.0
        return np.clip(jitter, -float(path_jitter_xy_max), float(path_jitter_xy_max)).astype(np.float32)

    def _raw_segment_frames(start_world: np.ndarray, end_world: np.ndarray, speed_multiplier: float) -> tuple[int, float]:
        shift_xy = float(np.linalg.norm(np.asarray(end_world[:2] - start_world[:2], dtype=np.float32)))
        move_duration = float(shift_xy / max(float(reference_block_speed) * max(float(speed_multiplier), 1e-6), 1e-6))
        move_frames = max(2, int(np.ceil(move_duration / max(float(capture_frame_sec), 1e-6))) + 1)
        configured_move_frames = getattr(ctx, 'dynamic_target_motion_frame_count', None)
        if configured_move_frames is not None:
            move_frames = max(2, int(configured_move_frames))
        return int(move_frames), float(move_duration)

    base_speed_multipliers = [
        float(_realworld_ab_cycle_speed_multiplier(realworld_ab_layout, 0)),
        float(_realworld_ab_cycle_speed_multiplier(realworld_ab_layout, 1)),
        float(_realworld_ab_cycle_speed_multiplier(realworld_ab_layout, 2)),
    ]
    speed_jitter_multipliers = [
        float(_sample_positive_range(schedule_rng, speed_jitter_range, 1.0))
        for _ in range(3)
    ]
    speed_multipliers = [
        float(base_speed_multipliers[idx]) * float(speed_jitter_multipliers[idx])
        for idx in range(3)
    ]
    # follow 反应延迟和速度扰动共用同一个 schedule_rng，并且一段 A/B 运动只采样一次。
    follow_reaction_delay_frames = [
        int(_sample_frame_delay_range(schedule_rng, follow_delay_range))
        for _ in range(3)
    ]
    failure_teaching_enabled = bool(getattr(ctx, 'dynamic_follow_failure_teaching_v1_enabled', False))
    failure_hold_range = _optional_positive_range(
        getattr(ctx, 'dynamic_follow_failure_post_interact_hold_frame_range', None),
        name='dynamic_follow_failure_post_interact_hold_frame_range',
    ) if failure_teaching_enabled else None
    failure_lag_range = _optional_positive_range(
        getattr(ctx, 'dynamic_follow_failure_lag_frame_range', None),
        name='dynamic_follow_failure_lag_frame_range',
    ) if failure_teaching_enabled else None
    failure_lag_front_ratio = min(max(float(getattr(ctx, 'dynamic_follow_failure_lag_front_ratio', 0.5) or 0.5), 0.0), 1.0)
    # V1 只影响机器人 follow 目标：interact 后短暂停顿，下一段 follow 先追滞后目标，再在后半段追回。
    failure_hold_frames = [
        int(_sample_frame_delay_range(schedule_rng, failure_hold_range)) if failure_teaching_enabled and segment_idx > 0 else 0
        for segment_idx in range(3)
    ]
    failure_lag_frames = [
        int(_sample_frame_delay_range(schedule_rng, failure_lag_range)) if failure_teaching_enabled else 0
        for _ in range(3)
    ]
    turn_pause_frames = [int(_sample_turn_pause_frames()), int(_sample_turn_pause_frames())]
    raw_segments = [
        _raw_segment_frames(region_a_world, region_b_world, speed_multipliers[0]),
        _raw_segment_frames(region_b_world, region_a_world, speed_multipliers[1]),
        _raw_segment_frames(region_a_world, region_b_world, speed_multipliers[2]),
    ]
    raw_move_frames = np.asarray([item[0] for item in raw_segments], dtype=np.float32)
    raw_pause_frames = np.asarray(turn_pause_frames, dtype=np.float32)
    nominal_follow_frames = max(2, int(getattr(ctx, 'dynamic_follow_expand_step_frames', 12) or 12) * 2)
    planned_motion_end_frame = max(
        int(configured_initial_hold_frames) + int(np.sum(raw_move_frames)) + int(np.sum(raw_pause_frames)) - 1,
        int(first_follow_start_frame) + int(follow_cycle_count) * (int(interact_frame_count) + int(nominal_follow_frames)) - 1,
    )
    frame_count = max(int(frame_count), int(planned_motion_end_frame) + 1)
    available_motion_frames = max(
        int(planned_motion_end_frame) - int(configured_initial_hold_frames) + 1,
        int(np.sum(raw_pause_frames)) + 6,
    )
    available_move_frames = max(6, int(available_motion_frames) - int(np.sum(raw_pause_frames)))
    segment_ratios = raw_move_frames / max(float(np.sum(raw_move_frames)), 1.0)
    scaled_segment_frames = np.maximum(2, np.rint(segment_ratios * float(available_move_frames)).astype(np.int32))
    frame_delta = int(available_move_frames) - int(np.sum(scaled_segment_frames))
    scaled_segment_frames[-1] = max(2, int(scaled_segment_frames[-1]) + int(frame_delta))

    target_world_schedule = np.empty((int(frame_count), 3), dtype=np.float32)
    target_world_schedule[:] = region_b_world[None, :]
    hold_end = min(int(configured_initial_hold_frames), int(frame_count))
    if hold_end > 0:
        target_world_schedule[:hold_end] = region_a_world[None, :]
    cursor = int(configured_initial_hold_frames)
    segment_defs = [
        ('A->B', region_a_world, region_b_world, int(scaled_segment_frames[0]), float(raw_segments[0][1])),
        ('B->A', region_b_world, region_a_world, int(scaled_segment_frames[1]), float(raw_segments[1][1])),
        ('A->B', region_a_world, region_b_world, int(scaled_segment_frames[2]), float(raw_segments[2][1])),
    ]
    segments_meta: list[dict[str, Any]] = []
    first_split_local_frame = 0
    for segment_idx, (name, start_world, end_world, move_frames, raw_duration) in enumerate(segment_defs):
        segment_start = int(cursor)
        segment_end_exclusive = min(int(frame_count), int(segment_start + move_frames))
        full_local_idx = np.arange(int(move_frames), dtype=np.float32)
        full_alphas = np.clip(full_local_idx / float(max(int(move_frames) - 1, 1)), 0.0, 1.0)
        full_segment_path = (
            np.asarray(start_world, dtype=np.float32)[None, :] * (1.0 - full_alphas[:, None])
            + np.asarray(end_world, dtype=np.float32)[None, :] * full_alphas[:, None]
        ).astype(np.float32)
        jitter_xy = _smooth_path_jitter_xy(int(move_frames))
        if int(move_frames) > 0:
            full_segment_path[:, :2] += jitter_xy
        if segment_end_exclusive > segment_start:
            target_world_schedule[segment_start:segment_end_exclusive] = full_segment_path[:segment_end_exclusive - segment_start]
        cursor = int(segment_start + move_frames)
        if cursor < int(frame_count):
            target_world_schedule[cursor:] = np.asarray(end_world, dtype=np.float32)[None, :]
        pause_frames = int(turn_pause_frames[segment_idx]) if int(segment_idx) < len(turn_pause_frames) else 0
        pause_start = int(cursor)
        pause_end_exclusive = min(int(frame_count), int(pause_start + pause_frames))
        if pause_end_exclusive > pause_start:
            target_world_schedule[pause_start:pause_end_exclusive] = np.asarray(end_world, dtype=np.float32)[None, :]
        cursor = int(pause_start + pause_frames)
        if cursor < int(frame_count):
            target_world_schedule[cursor:] = np.asarray(end_world, dtype=np.float32)[None, :]
        destination_region = _ab_follow_destination_region(int(segment_idx))
        if destination_region == 'a':
            split_candidates = np.flatnonzero(full_segment_path[:, 1] >= float(y_split))
        else:
            split_candidates = np.flatnonzero(full_segment_path[:, 1] <= float(y_split))
        split_local_frame = int(split_candidates[0]) if int(split_candidates.size) > 0 else int(move_frames) - 1
        if segment_idx == 0:
            first_split_local_frame = int(split_local_frame)
        jitter_l2 = np.linalg.norm(jitter_xy, axis=1) if int(jitter_xy.shape[0]) > 0 else np.zeros((0,), dtype=np.float32)
        segments_meta.append({
            'segment_idx': int(segment_idx),
            'name': str(name),
            'frame_range': [int(segment_start), int(segment_start + move_frames - 1)],
            'move_frames': int(move_frames),
            'raw_reference_move_frames': int(raw_segments[segment_idx][0]),
            'raw_reference_move_duration_s': float(raw_duration),
            'base_speed_multiplier': float(base_speed_multipliers[segment_idx]),
            'speed_jitter_multiplier': float(speed_jitter_multipliers[segment_idx]),
            'speed_multiplier': float(speed_multipliers[segment_idx]),
            'follow_reaction_delay_frames': int(follow_reaction_delay_frames[segment_idx]),
            'follow_reaction_delay_frame_range': None if follow_delay_range is None else [int(np.floor(float(follow_delay_range[0]))), int(np.ceil(float(follow_delay_range[1])))],
            'failure_teaching_v1_enabled': bool(failure_teaching_enabled),
            'ee_hold_frames': int(failure_hold_frames[segment_idx]),
            'object_timeline_hold_applied': False,
            'ee_follow_hold_applied': bool(failure_teaching_enabled and int(failure_hold_frames[segment_idx]) > 0),
            'lag_frames': int(failure_lag_frames[segment_idx]),
            'lag_front_ratio': float(failure_lag_front_ratio),
            'lag_decay_semantic': 'front_fixed_then_linear_decay_to_zero',
            'ab_plus_split_frame': int(segment_start + split_local_frame),
            'turn_pause_after_frames': int(pause_frames),
            'turn_pause_frame_range': None if int(pause_frames) <= 0 else [int(pause_start), int(pause_start + pause_frames - 1)],
            'path_jitter_max_abs_xy_m': float(np.max(np.abs(jitter_xy))) if int(jitter_xy.size) > 0 else 0.0,
            'path_jitter_max_l2_m': float(np.max(jitter_l2)) if int(jitter_l2.size) > 0 else 0.0,
            'start_world_xyz': np.asarray(start_world, dtype=np.float32).tolist(),
            'end_world_xyz': np.asarray(end_world, dtype=np.float32).tolist(),
        })

    target_translation_schedule = np.asarray(target_world_schedule - source_anchor[None, :], dtype=np.float32)
    target_rotation_schedule = _target_rotation_schedule_for_frames(int(frame_count), float(initial_target_yaw_rad))
    spec_meta = {
        'source': 'dynamic_runtime_support.realworld_ab_global_independent',
        'motion_profile': 'realworld_ab_independent',
        'motion_sequence': 'A->B->A->B',
        'decoupled_from_robot_motion': True,
        'target_schedule_stage_coupling': 'global_time_axis_not_follow_interact_segments',
        'ab_plus_semantics': 'follow_transition_gate_only',
        'target_does_not_stop_at_ab_plus': True,
        'target_motion_start_frame': int(configured_initial_hold_frames),
        'target_motion_start_stage': 'global_schedule',
        'target_initial_hold_frames': int(configured_initial_hold_frames),
        'target_configured_initial_hold_frames': int(configured_initial_hold_frames),
        'target_auto_hold_frames_for_ab_plus_gate': 0,
        'target_first_follow_start_frame': int(first_follow_start_frame),
        'target_ab_plus_split_local_frame': int(first_split_local_frame),
        'target_ab_plus_y_split': float(y_split),
        'first_ab_motion_global_move_frames': int(scaled_segment_frames[0]),
        'global_motion_planned_end_frame': int(planned_motion_end_frame),
        'global_motion_segment_meta': segments_meta,
        'position_jitter_semantic': 'per_frame_smooth_xy_offset_on_linear_motion_segments',
        'position_jitter_applies_to': 'movement_segments_only_not_initial_hold_or_turn_pause',
        'position_jitter_endpoint_policy': 'true_ab_endpoints_are_pinned',
        'position_jitter_xy_max_m': float(path_jitter_xy_max),
        'position_jitter_smooth_window_frames': int(path_jitter_smooth_window),
        'speed_jitter_multiplier_range': None if speed_jitter_range is None else [float(speed_jitter_range[0]), float(speed_jitter_range[1])],
        'base_speed_multipliers': [float(item) for item in base_speed_multipliers],
        'speed_jitter_multipliers': [float(item) for item in speed_jitter_multipliers],
        'speed_multipliers': [float(item) for item in speed_multipliers],
        'follow_reaction_delay_semantic': 'target_schedule_side_delay_sampled_once_per_ab_motion_segment',
        'follow_reaction_delay_frame_range': None if follow_delay_range is None else [int(np.floor(float(follow_delay_range[0]))), int(np.ceil(float(follow_delay_range[1])))],
        'follow_reaction_delay_frames': [int(item) for item in follow_reaction_delay_frames],
        'failure_teaching_v1_enabled': bool(failure_teaching_enabled),
        'failure_teaching_v1_semantic': 'ee_output_prefix_hold_plus_front_half_lag_decay_follow_only',
        'failure_teaching_v1_hold_application': 'ee_output_prefix_only_not_object_timeline',
        'failure_teaching_v1_hold_frame_range': None if failure_hold_range is None else [int(np.floor(float(failure_hold_range[0]))), int(np.ceil(float(failure_hold_range[1])))],
        'failure_teaching_v1_lag_frame_range': None if failure_lag_range is None else [int(np.floor(float(failure_lag_range[0]))), int(np.ceil(float(failure_lag_range[1])))],
        'failure_teaching_v1_ee_hold_frames': [int(item) for item in failure_hold_frames],
        'failure_teaching_v1_hold_frames': [int(item) for item in failure_hold_frames],
        'failure_teaching_v1_object_timeline_hold_applied': False,
        'failure_teaching_v1_lag_frames': [int(item) for item in failure_lag_frames],
        'failure_teaching_v1_lag_front_ratio': float(failure_lag_front_ratio),
        'turn_pause_semantic': 'true_ab_turnaround_only_not_ab_plus_gate',
        'turn_pause_frame_range': None if turn_pause_range is None else [int(np.floor(float(turn_pause_range[0]))), int(np.ceil(float(turn_pause_range[1])))],
        'turn_pause_frames': [int(item) for item in turn_pause_frames],
        'sampled_region_a_world_xyz': region_a_world.tolist(),
        'sampled_region_b_world_xyz': region_b_world.tolist(),
        'endpoint_sampling_mode': str(realworld_ab_layout.get('endpoint_sampling_mode', 'independent')),
        'sampled_delta_xy': np.asarray(realworld_ab_layout.get('sampled_delta_xy', region_b_world[:2] - region_a_world[:2]), dtype=np.float32).tolist(),
        'unclipped_region_b_xy': np.asarray(realworld_ab_layout.get('unclipped_region_b_xy', region_b_world[:2]), dtype=np.float32).tolist(),
        'delta_component': str(realworld_ab_layout.get('delta_component', 'independent')),
        'delta_left_bias_probability': float(realworld_ab_layout.get('delta_left_bias_probability', 0.0) or 0.0),
        'endpoint_sampling_boundary_policy': str(realworld_ab_layout.get('endpoint_sampling_boundary_policy', 'independent_b_region_sample')),
        'feasible_delta_x_range': realworld_ab_layout.get('feasible_delta_x_range'),
        'feasible_delta_y_range': realworld_ab_layout.get('feasible_delta_y_range'),
        'configured_delta_x_range': realworld_ab_layout.get('configured_delta_x_range'),
        'configured_delta_y_range': realworld_ab_layout.get('configured_delta_y_range'),
        'endpoint_sampling_preferred_delta_component': realworld_ab_layout.get('endpoint_sampling_preferred_delta_component'),
        'endpoint_sampling_retry_count': int(realworld_ab_layout.get('endpoint_sampling_retry_count', 0) or 0),
        'endpoint_sampling_fallback_applied': bool(realworld_ab_layout.get('endpoint_sampling_fallback_applied', False)),
        'endpoint_sampling_fallback_reason': str(realworld_ab_layout.get('endpoint_sampling_fallback_reason', '')),
        'endpoint_clipping_applied': bool(realworld_ab_layout.get('endpoint_clipping_applied', False)),
        'initial_target_yaw_rad': float(initial_target_yaw_rad),
        'schedule_rng_seed': int(schedule_rng_seed),
        'rng_seed': int(realworld_ab_layout.get('rng_seed', -1)),
        'request_slot': int(realworld_ab_layout.get('request_slot', 0)),
        'seed_retry_idx': int(realworld_ab_layout.get('seed_retry_idx', 0)),
    }
    spec = dynamic_target_runtime.MovingTargetScheduleSpec.from_inputs(
        kind='realworld_ab_independent_global',
        start_frame=0,
        end_frame=int(frame_count) - 1,
        start_translation=np.asarray(target_translation_schedule[0], dtype=np.float32),
        end_translation=np.asarray(target_translation_schedule[-1], dtype=np.float32),
        waypoints=[],
        jitter_scale=0.0,
        seed=int(realworld_ab_layout.get('rng_seed', _dynamic_target_request_seed(ctx, source_demo_idx=0, stream_offset=709))),
        meta=spec_meta,
    )
    poses = tuple(
        dynamic_target_runtime.MovingTargetPose(
            frame_idx=int(frame_idx),
            translation=np.asarray(target_translation_schedule[int(frame_idx)], dtype=np.float32),
            rotation=None,
            meta={'schedule_kind': 'realworld_ab_independent_global'},
        )
        for frame_idx in range(int(frame_count))
    )
    moving_target_schedule = dynamic_target_runtime.MovingTargetSchedule(spec=spec, poses=poses)
    return {
        'moving_target_schedule': moving_target_schedule,
        'target_world_xyz_schedule': target_world_schedule,
        'target_translation_schedule': target_translation_schedule,
        'target_rotation_schedule': target_rotation_schedule,
        'move_frames': int(scaled_segment_frames[0]),
        'initial_hold_frames': int(configured_initial_hold_frames),
        'configured_initial_hold_frames': int(configured_initial_hold_frames),
        'auto_hold_frames_for_ab_plus_gate': 0,
        'ab_plus_split_local_frame': int(first_split_local_frame),
        'ab_plus_y_split': float(y_split),
        'speed_multiplier': float(speed_multipliers[0]),
        'move_duration': float(raw_segments[0][1]),
        'meta': spec_meta,
    }


def _extend_target_world_schedule(schedule: np.ndarray, *, frame_count: int) -> np.ndarray:
    """把已生成的 target world schedule 扩展到指定长度，末尾保持最后一帧。"""
    arr = np.asarray(schedule, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] < 3 or int(arr.shape[0]) == 0:
        raise ValueError(f'target world schedule 必须是非空 (T,3+) 数组，当前 shape={arr.shape}')
    requested = max(int(frame_count), 0)
    if int(arr.shape[0]) >= requested:
        return np.asarray(arr[:requested, :3], dtype=np.float32)
    pad = np.repeat(np.asarray(arr[-1:, :3], dtype=np.float32), requested - int(arr.shape[0]), axis=0)
    return np.concatenate([np.asarray(arr[:, :3], dtype=np.float32), pad], axis=0).astype(np.float32)


def _extend_target_rotation_schedule(schedule: np.ndarray, *, frame_count: int) -> np.ndarray:
    """把 target rotation schedule 对齐到输出长度，避免 target mesh 写盘时越界。"""
    arr = np.asarray(schedule, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[1:] != (3, 3) or int(arr.shape[0]) == 0:
        raise ValueError(f'target rotation schedule 必须是非空 (T,3,3) 数组，当前 shape={arr.shape}')
    requested = max(int(frame_count), 0)
    if int(arr.shape[0]) >= requested:
        return np.asarray(arr[:requested], dtype=np.float32)
    pad = np.repeat(np.asarray(arr[-1:], dtype=np.float32), requested - int(arr.shape[0]), axis=0)
    return np.concatenate([np.asarray(arr, dtype=np.float32), pad], axis=0).astype(np.float32)


def _retime_realworld_ab_global_schedule_for_inter_cycle_pause(
    target_world_xyz_schedule: np.ndarray,
    *,
    global_ab_schedule_meta: dict[str, Any],
    loop_follow_frame_ranges: tuple[tuple[int, int], ...] | list[tuple[int, int]],
    loop_interact_frame_ranges: tuple[tuple[int, int], ...] | list[tuple[int, int]],
    output_frame_count: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """按真实 follow/interact 边界延后后续 A/B 运动段。"""
    output_frame_count = max(int(output_frame_count), 0)
    base_schedule = np.asarray(target_world_xyz_schedule, dtype=np.float32)
    meta = dict(global_ab_schedule_meta or {})
    segment_meta = [dict(item or {}) for item in list(meta.get('global_motion_segment_meta', []) or [])]
    pause_meta: dict[str, Any] = {
        'enabled': False,
        'semantic': 'next_segment_starts_after_previous_interact_and_next_follow_entered',
        'application': 'final_target_schedule_retime_after_cycle_boundaries',
        'replans_follow': False,
        'applied_segments': [],
    }
    if output_frame_count <= 0 or base_schedule.ndim != 2 or base_schedule.shape[1] < 3 or int(base_schedule.shape[0]) == 0:
        pause_meta['reason'] = 'empty_target_schedule'
        meta['inter_cycle_target_pause'] = pause_meta
        meta['inter_cycle_target_pause_enabled'] = False
        return np.zeros((output_frame_count, 3), dtype=np.float32), meta
    if len(segment_meta) < 3:
        pause_meta['reason'] = 'missing_global_motion_segment_meta'
        meta['inter_cycle_target_pause'] = pause_meta
        meta['inter_cycle_target_pause_enabled'] = False
        return _extend_target_world_schedule(base_schedule, frame_count=output_frame_count), meta

    follow_ranges = [tuple(map(int, item)) for item in tuple(loop_follow_frame_ranges or ())]
    interact_ranges = [tuple(map(int, item)) for item in tuple(loop_interact_frame_ranges or ())]
    if len(follow_ranges) < 3 or len(interact_ranges) < 2:
        pause_meta['reason'] = 'insufficient_cycle_boundaries'
        meta['inter_cycle_target_pause'] = pause_meta
        meta['inter_cycle_target_pause_enabled'] = False
        return _extend_target_world_schedule(base_schedule, frame_count=output_frame_count), meta

    max_source_end = 0
    for item in segment_meta:
        try:
            frame_range = list(item.get('frame_range', []))
            max_source_end = max(int(max_source_end), int(frame_range[1]))
        except Exception:
            continue
    source_schedule = _extend_target_world_schedule(base_schedule, frame_count=max(int(base_schedule.shape[0]), int(max_source_end) + 1, 1))
    retimed = np.repeat(np.asarray(source_schedule[0:1, :3], dtype=np.float32), int(output_frame_count), axis=0)

    # 只延后第 1/2 段。第 0 段保持原始启动时机，避免顺手改掉 Copilot 暂缓的问题。
    cumulative_delay = 0
    previous_fill_end = 0
    updated_segments: list[dict[str, Any]] = []
    applied_segments: list[dict[str, Any]] = []
    for segment_idx, item in enumerate(segment_meta):
        segment = dict(item)
        frame_range = list(segment.get('frame_range', []))
        if len(frame_range) != 2:
            updated_segments.append(segment)
            continue
        original_start = int(frame_range[0])
        original_end = int(frame_range[1])
        move_frames = max(1, int(segment.get('move_frames', original_end - original_start + 1) or (original_end - original_start + 1)))
        source_end_exclusive = min(int(source_schedule.shape[0]), int(original_start + move_frames))
        if source_end_exclusive <= original_start:
            segment_path = np.repeat(np.asarray(source_schedule[min(max(original_start, 0), source_schedule.shape[0] - 1):min(max(original_start, 0), source_schedule.shape[0] - 1) + 1, :3], dtype=np.float32), int(move_frames), axis=0)
        else:
            segment_path = np.asarray(source_schedule[original_start:source_end_exclusive, :3], dtype=np.float32)
            if int(segment_path.shape[0]) < int(move_frames):
                pad = np.repeat(np.asarray(segment_path[-1:, :3], dtype=np.float32), int(move_frames) - int(segment_path.shape[0]), axis=0)
                segment_path = np.concatenate([segment_path, pad], axis=0).astype(np.float32)
        shifted_original_start = int(original_start + cumulative_delay)
        required_start = int(shifted_original_start)
        previous_cycle_idx = None
        next_cycle_idx = None
        previous_interact_end_frame = None
        next_follow_start_frame = None
        if int(segment_idx) in (1, 2):
            previous_cycle_idx = int(segment_idx - 1)
            next_cycle_idx = int(segment_idx)
            previous_interact_end_frame = int(interact_ranges[previous_cycle_idx][1]) - 1
            next_follow_start_frame = int(follow_ranges[next_cycle_idx][0])
            required_start = max(
                int(shifted_original_start),
                int(previous_interact_end_frame) + 1,
                int(next_follow_start_frame) + 1,
            )
        new_start = int(required_start)
        inserted_hold_frames = max(0, int(new_start - shifted_original_start))
        new_end_exclusive = int(new_start + move_frames)
        new_end_inclusive = int(new_end_exclusive - 1)

        if output_frame_count > 0 and previous_fill_end < min(new_start, output_frame_count):
            hold_idx = int(np.clip(previous_fill_end - 1, 0, int(retimed.shape[0]) - 1))
            retimed[previous_fill_end:min(new_start, output_frame_count)] = retimed[hold_idx:hold_idx + 1]
        copy_start = max(int(new_start), 0)
        copy_end = min(int(new_end_exclusive), int(output_frame_count))
        if copy_end > copy_start:
            retimed[copy_start:copy_end] = segment_path[:copy_end - copy_start]
        if output_frame_count > 0 and copy_end < output_frame_count:
            endpoint = segment_path[min(max(copy_end - copy_start - 1, 0), int(segment_path.shape[0]) - 1)]
            retimed[copy_end:] = np.asarray(endpoint, dtype=np.float32)[None, :]
        previous_fill_end = max(int(previous_fill_end), min(int(new_end_exclusive), int(output_frame_count)))

        original_split = segment.get('ab_plus_split_frame')
        if original_split is not None:
            try:
                segment['ab_plus_split_frame'] = int(new_start + (int(original_split) - int(original_start)))
            except Exception:
                pass
        pause_frames = max(0, int(segment.get('turn_pause_after_frames', 0) or 0))
        if pause_frames > 0:
            pause_start = int(new_end_exclusive)
            segment['turn_pause_frame_range'] = [int(pause_start), int(pause_start + pause_frames - 1)]
        else:
            segment['turn_pause_frame_range'] = None
        if 'original_frame_range' not in segment:
            segment['original_frame_range'] = [int(original_start), int(original_end)]
        segment['frame_range'] = [int(new_start), int(new_end_inclusive)]
        segment['inter_cycle_pause_before_frames'] = int(inserted_hold_frames)
        segment['inter_cycle_pause_required_start_frame'] = int(required_start)
        segment['inter_cycle_pause_shift_frames'] = int(new_start - original_start)
        segment['inter_cycle_pause_truncated_by_output_frame_count'] = bool(new_end_exclusive > output_frame_count)

        if int(segment_idx) in (1, 2):
            pause_record = {
                'segment_idx': int(segment_idx),
                'name': str(segment.get('name', '')),
                'original_frame_range': [int(original_start), int(original_end)],
                'updated_frame_range': [int(new_start), int(new_end_inclusive)],
                'required_start_frame': int(required_start),
                'previous_cycle_idx': int(previous_cycle_idx),
                'previous_interact_end_frame': int(previous_interact_end_frame),
                'next_cycle_idx': int(next_cycle_idx),
                'next_follow_start_frame': int(next_follow_start_frame),
                'next_object_motion_start_frame': int(new_start),
                'object_timeline_hold_applied': False,
                'object_timeline_pause_source': 'inter_cycle_pause_only',
                'ee_follow_hold_applied': bool(segment.get('ee_follow_hold_applied', False)),
                'ee_hold_frames': int(segment.get('ee_hold_frames', 0) or 0),
                'decouple_check_passed': bool(
                    int(new_start) > int(previous_interact_end_frame)
                    and int(new_start) > int(next_follow_start_frame)
                ),
                'inserted_hold_frames': int(inserted_hold_frames),
                'pause_before_frame_range': None if int(inserted_hold_frames) <= 0 else [int(shifted_original_start), int(new_start - 1)],
                'constraint_previous_interact_satisfied': bool(int(new_start) > int(previous_interact_end_frame)),
                'constraint_next_follow_satisfied': bool(int(new_start) > int(next_follow_start_frame)),
                'truncated_by_output_frame_count': bool(new_end_exclusive > output_frame_count),
            }
            applied_segments.append(pause_record)
            segment.update({
                'inter_cycle_pause_previous_cycle_idx': int(previous_cycle_idx),
                'inter_cycle_pause_previous_interact_end_frame': int(previous_interact_end_frame),
                'inter_cycle_pause_next_cycle_idx': int(next_cycle_idx),
                'inter_cycle_pause_next_follow_start_frame': int(next_follow_start_frame),
                'object_timeline_hold_applied': False,
                'object_timeline_pause_source': 'inter_cycle_pause_only',
                'next_object_motion_start_frame': int(new_start),
                'decouple_check_passed': bool(
                    (not bool(segment.get('object_timeline_hold_applied', False)))
                    and int(new_start) > int(previous_interact_end_frame)
                    and int(new_start) > int(next_follow_start_frame)
                ),
                'ee_follow_hold_applied': bool(segment.get('ee_follow_hold_applied', False)),
                'ee_hold_frames': int(segment.get('ee_hold_frames', 0) or 0),
                'inter_cycle_pause_constraint_previous_interact_satisfied': bool(pause_record['constraint_previous_interact_satisfied']),
                'inter_cycle_pause_constraint_next_follow_satisfied': bool(pause_record['constraint_next_follow_satisfied']),
                'inter_cycle_pause_before_frame_range': pause_record['pause_before_frame_range'],
            })
        cumulative_delay = int(new_start - original_start)
        updated_segments.append(segment)

    pause_meta.update({
        'enabled': True,
        'reason': 'applied',
        'applied_segments': applied_segments,
        'segment_count': int(len(updated_segments)),
        'output_frame_count': int(output_frame_count),
        'replans_follow': False,
        'follow_replan_policy': 'not_replanned_after_target_schedule_retime',
    })
    all_constraints_satisfied = all(
        bool(item.get('constraint_previous_interact_satisfied', False)) and bool(item.get('constraint_next_follow_satisfied', False))
        for item in applied_segments
    ) if len(applied_segments) != 0 else False
    meta['global_motion_segment_meta'] = updated_segments
    meta['inter_cycle_target_pause'] = pause_meta
    meta['inter_cycle_target_pause_enabled'] = True
    meta['inter_cycle_target_pause_semantic'] = str(pause_meta['semantic'])
    meta['inter_cycle_target_pause_application'] = str(pause_meta['application'])
    meta['inter_cycle_target_pause_replans_follow'] = False
    meta['inter_cycle_target_pause_applied_segments'] = applied_segments
    meta['inter_cycle_target_pause_all_constraints_satisfied'] = bool(all_constraints_satisfied)
    meta['global_motion_original_planned_end_frame'] = int(meta.get('global_motion_planned_end_frame', updated_segments[-1].get('original_frame_range', [0, 0])[1]) or 0)
    meta['global_motion_planned_end_frame'] = int(max(int(item.get('frame_range', [0, 0])[1]) for item in updated_segments))
    return np.asarray(retimed[:, :3], dtype=np.float32), meta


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
    if not _is_realworld_ab_profile(ctx):
        return None

    frame_count = int(frame_count)
    if frame_count <= 0:
        raise ValueError('realworld_ab_independent 需要正数 frame_count。')
    layout = _sample_realworld_ab_motion_layout(
        ctx,
        source_demo_idx=int(source_demo_idx),
        request_slot=int(request_slot),
        seed_retry_idx=int(seed_retry_idx),
        source_target_anchor_world=source_target_anchor_world,
    )
    source_anchor = np.asarray(layout['source_anchor_world'], dtype=np.float32).reshape(3)
    start_world = np.asarray(layout['region_a_world'], dtype=np.float32).reshape(3)
    region_b_world = np.asarray(layout['region_b_world'], dtype=np.float32).reshape(3)
    region_a_return_world = np.asarray(layout['region_a_world'], dtype=np.float32).reshape(3)
    end_world = np.asarray(layout['region_b_world'], dtype=np.float32).reshape(3)

    mid_alpha = float(np.clip(float(getattr(ctx, 'dynamic_target_ab_mid_alpha', 0.5) or 0.5), 1e-3, 1.0 - 1e-3))
    ab_speed_multiplier_range = layout.get('ab_speed_multiplier_range')
    ba_speed_multiplier_range = layout.get('ba_speed_multiplier_range')
    ab_speed_multiplier = float(layout.get('ab_speed_multiplier', 1.0))
    ba_speed_multiplier = float(layout.get('ba_speed_multiplier', 1.0))
    final_ab_speed_multiplier = float(layout.get('final_ab_speed_multiplier', ab_speed_multiplier))
    if ab_speed_multiplier_range is not None or ba_speed_multiplier_range is not None:
        # 旧 mid_alpha 表达 A->B 和 B->A 的相对时长；现在扩展为 A->B->A->B，
        # 第三段 A->B 需要重新独立采样速度倍率。若三段提前走完，后续保持在 B 区域。
        base_ab_fraction = float(mid_alpha) / 2.0
        base_ba_fraction = float(1.0 - mid_alpha)
        new_ab_fraction = base_ab_fraction / float(ab_speed_multiplier)
        new_ba_fraction = base_ba_fraction / float(ba_speed_multiplier)
        final_ab_fraction = base_ab_fraction / float(final_ab_speed_multiplier)
        first_b_alpha = float(np.clip(new_ab_fraction, 1e-3, 1.0 - 1e-3))
        return_a_alpha = float(np.clip(new_ab_fraction + new_ba_fraction, first_b_alpha + 1e-3, 1.0 - 1e-3))
        final_b_alpha = float(np.clip(new_ab_fraction + new_ba_fraction + final_ab_fraction, return_a_alpha + 1e-3, 1.0))
    else:
        first_b_alpha = float(np.clip(mid_alpha / 2.0, 1e-3, 1.0 - 1e-3))
        return_a_alpha = float(np.clip(mid_alpha, first_b_alpha + 1e-3, 1.0 - 1e-3))
        final_b_alpha = 1.0
    start_translation = np.asarray(start_world - source_anchor, dtype=np.float32)
    first_b_translation = np.asarray(region_b_world - source_anchor, dtype=np.float32)
    return_a_translation = np.asarray(region_a_return_world - source_anchor, dtype=np.float32)
    end_translation = np.asarray(end_world - source_anchor, dtype=np.float32)
    schedule_waypoints = [first_b_translation, return_a_translation]
    anchor_alphas = [0.0, float(first_b_alpha), float(return_a_alpha), 1.0]
    if float(final_b_alpha) < 1.0:
        schedule_waypoints.append(end_translation)
        anchor_alphas = [0.0, float(first_b_alpha), float(return_a_alpha), float(final_b_alpha), 1.0]
    moving_target_spec = dynamic_target_runtime.MovingTargetScheduleSpec.from_inputs(
        kind='piecewise',
        start_frame=0,
        end_frame=frame_count - 1,
        start_translation=start_translation,
        end_translation=end_translation,
        waypoints=schedule_waypoints,
        jitter_scale=0.0,
        seed=int(layout.get('rng_seed', _dynamic_target_request_seed(
            ctx,
            source_demo_idx=int(source_demo_idx),
            request_slot=int(request_slot),
            seed_retry_idx=int(seed_retry_idx),
            stream_offset=607,
        ))),
        meta={
            'source': 'dynamic_runtime_support.realworld_ab_independent',
            'source_demo_idx': int(source_demo_idx),
            'request_slot': int(request_slot),
            'seed_retry_idx': int(seed_retry_idx),
            'rng_seed': int(layout.get('rng_seed', -1)),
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
            'sampled_region_b_world_xyz': region_b_world.tolist(),
            'endpoint_sampling_mode': str(layout.get('endpoint_sampling_mode', 'independent')),
            'sampled_delta_xy': np.asarray(layout.get('sampled_delta_xy', region_b_world[:2] - start_world[:2]), dtype=np.float32).tolist(),
            'unclipped_region_b_xy': np.asarray(layout.get('unclipped_region_b_xy', region_b_world[:2]), dtype=np.float32).tolist(),
            'delta_component': str(layout.get('delta_component', 'independent')),
            'delta_left_bias_probability': float(layout.get('delta_left_bias_probability', 0.0) or 0.0),
            'endpoint_sampling_boundary_policy': str(layout.get('endpoint_sampling_boundary_policy', 'independent_b_region_sample')),
            'feasible_delta_x_range': layout.get('feasible_delta_x_range'),
            'feasible_delta_y_range': layout.get('feasible_delta_y_range'),
            'configured_delta_x_range': layout.get('configured_delta_x_range'),
            'configured_delta_y_range': layout.get('configured_delta_y_range'),
            'endpoint_sampling_preferred_delta_component': layout.get('endpoint_sampling_preferred_delta_component'),
            'endpoint_sampling_retry_count': int(layout.get('endpoint_sampling_retry_count', 0) or 0),
            'endpoint_sampling_fallback_applied': bool(layout.get('endpoint_sampling_fallback_applied', False)),
            'endpoint_sampling_fallback_reason': str(layout.get('endpoint_sampling_fallback_reason', '')),
            'endpoint_clipping_applied': bool(layout.get('endpoint_clipping_applied', False)),
            'motion_sequence': 'A->B->A->B',
            'first_b_alpha': float(first_b_alpha),
            'return_a_alpha': float(return_a_alpha),
            'final_b_alpha': float(final_b_alpha),
            'ab_speed_multiplier': float(ab_speed_multiplier),
            'ba_speed_multiplier': float(ba_speed_multiplier),
            'final_ab_speed_multiplier': float(final_ab_speed_multiplier),
            'first_ab_speed_multiplier_range': None if layout.get('first_ab_speed_multiplier_range') is None else [float(layout['first_ab_speed_multiplier_range'][0]), float(layout['first_ab_speed_multiplier_range'][1])],
            'ab_speed_multiplier_range': None if ab_speed_multiplier_range is None else [float(ab_speed_multiplier_range[0]), float(ab_speed_multiplier_range[1])],
            'ba_speed_multiplier_range': None if ba_speed_multiplier_range is None else [float(ba_speed_multiplier_range[0]), float(ba_speed_multiplier_range[1])],
            'motion_completion_semantics': 'hold_region_b_after_final_ab' if float(final_b_alpha) < 1.0 else 'motion_spans_full_episode',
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


def _quat_wxyz_to_rpy(quat: np.ndarray) -> np.ndarray:
    q = np.asarray(quat, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(q))
    if norm <= 1e-12:
        return np.zeros((3,), dtype=np.float32)
    return np.asarray(ik_utils.rot_to_euler_xyz(ik_utils.quat2mat(q / norm)), dtype=np.float32)


def _source_rpy_at(active_ee_rpy_schedule: np.ndarray, frame_idx: int) -> np.ndarray:
    rpy_schedule = np.asarray(active_ee_rpy_schedule, dtype=np.float32)
    if rpy_schedule.ndim != 2 or rpy_schedule.shape[0] == 0 or rpy_schedule.shape[1] < 3:
        return np.zeros((3,), dtype=np.float32)
    src_idx = int(np.clip(int(frame_idx), 0, rpy_schedule.shape[0] - 1))
    return np.asarray(rpy_schedule[src_idx, :3], dtype=np.float32)


def _source_rpy_schedule_from_parsed_source(parsed_source, *, frame_count: int) -> np.ndarray:
    out = np.zeros((max(int(frame_count), 0), 3), dtype=np.float32)
    parsed_rotation = getattr(parsed_source, 'source_ee_rotation_schedule', None)
    if parsed_rotation is None:
        return out
    arr = np.asarray(parsed_rotation, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return out
    usable = min(int(out.shape[0]), int(arr.shape[0]))
    if usable <= 0:
        return out
    rotation_format = str(getattr(parsed_source, 'source_endpose_rotation_format', 'auto') or 'auto').strip().lower()
    if rotation_format == 'quat_wxyz' or (rotation_format == 'auto' and arr.shape[1] >= 4):
        for idx in range(int(usable)):
            out[idx] = _quat_wxyz_to_rpy(arr[idx, :4])
    elif rotation_format == 'quat_xyzw' and arr.shape[1] >= 4:
        for idx in range(int(usable)):
            xyzw = np.asarray(arr[idx, :4], dtype=np.float32)
            out[idx] = _quat_wxyz_to_rpy(np.asarray([xyzw[3], xyzw[0], xyzw[1], xyzw[2]], dtype=np.float32))
    elif arr.shape[1] >= 3:
        out[:usable] = np.asarray(arr[:usable, :3], dtype=np.float32)
    return out


def _build_interact_terminal_rpy_schedule(
    active_ee_rpy_schedule: np.ndarray,
    *,
    interact_start_source_frame_idx: int,
    frame_count: int,
) -> np.ndarray:
    terminal_rpy = _source_rpy_at(active_ee_rpy_schedule, int(interact_start_source_frame_idx))
    return np.repeat(terminal_rpy[None, :], max(int(frame_count), 0), axis=0).astype(np.float32)


def _build_generated_endpose_seed_row(
    generated_endpose_seed_row_builder,
    frame_idx: int,
    xyz: np.ndarray,
) -> np.ndarray:
    xyz_arr = np.asarray(xyz, dtype=np.float32)
    return np.asarray(generated_endpose_seed_row_builder(int(frame_idx), xyz_arr), dtype=np.float32)


def _build_source_mapped_rpy_schedule(active_ee_rpy_schedule: np.ndarray, source_frame_schedule: np.ndarray) -> np.ndarray:
    source_frames = np.asarray(source_frame_schedule, dtype=np.int32).reshape(-1)
    return np.asarray([_source_rpy_at(active_ee_rpy_schedule, int(src_idx)) for src_idx in source_frames.tolist()], dtype=np.float32)


def _rpy_schedule_to_rotation_schedule(rpy_schedule: np.ndarray) -> np.ndarray:
    rpy = np.asarray(rpy_schedule, dtype=np.float32)
    if rpy.ndim != 2 or rpy.shape[1] < 3:
        return np.zeros((0, 3, 3), dtype=np.float32)
    out = np.repeat(np.eye(3, dtype=np.float32)[None, ...], int(rpy.shape[0]), axis=0)
    for idx in range(int(rpy.shape[0])):
        out[int(idx)] = np.asarray(
            ik_utils.euler_xyz_to_rot(float(rpy[int(idx), 0]), float(rpy[int(idx), 1]), float(rpy[int(idx), 2])),
            dtype=np.float32,
        )
    return out


def _robot_base_xy_from_ctx(ctx, *, resolved_active_arm: str) -> np.ndarray:
    pose_meta = getattr(ctx, '_robot_base_pose_yaml_override', None)
    if isinstance(pose_meta, dict):
        key = 'derived_world_from_left_base' if str(resolved_active_arm).lower() == 'left' else 'derived_world_from_right_base'
        raw_tf = pose_meta.get(key, None)
        if raw_tf is not None:
            try:
                tf = np.asarray(raw_tf, dtype=np.float32).reshape(4, 4)
                return np.asarray(tf[:2, 3], dtype=np.float32)
            except Exception:
                pass
    return np.zeros((2,), dtype=np.float32)


def _apply_aplus_yaw_patch_to_rpy_schedule(
    *,
    ctx,
    output_ee_schedule: np.ndarray,
    target_world_xyz_schedule: np.ndarray,
    planner_rpy_schedule: np.ndarray,
    active_ee_rpy_schedule: np.ndarray,
    loop_follow_frame_ranges: tuple[tuple[int, int], ...] | list[tuple[int, int]],
    loop_interact_frame_ranges: tuple[tuple[int, int], ...] | list[tuple[int, int]],
    source_ee_xyz_schedule: np.ndarray,
    source_target_anchor_world: np.ndarray,
    resolved_active_arm: str,
    interact_start_source_frame_idx: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    patched_xyz = np.asarray(output_ee_schedule, dtype=np.float32).copy()
    patched = np.asarray(planner_rpy_schedule, dtype=np.float32).copy()
    meta: dict[str, Any] = bbhd_aplus_yaw_patch.disabled_meta(ctx, reason='preset_switch_off')
    if not bool(getattr(ctx, 'dynamic_interact_aplus_yaw_patch_enabled', False)):
        return patched_xyz, patched, meta
    reference = bbhd_aplus_yaw_patch.build_reference(
        ctx=ctx,
        active_ee_rpy_schedule=np.asarray(active_ee_rpy_schedule, dtype=np.float32),
        source_ee_xyz_schedule=np.asarray(source_ee_xyz_schedule, dtype=np.float32),
        source_target_anchor_world=np.asarray(source_target_anchor_world, dtype=np.float32),
        source_base_xy=_robot_base_xy_from_ctx(ctx, resolved_active_arm=str(resolved_active_arm)),
    )
    if reference is None:
        return patched_xyz, patched, bbhd_aplus_yaw_patch.disabled_meta(ctx, reason='reference_unavailable')
    target_schedule = np.asarray(target_world_xyz_schedule, dtype=np.float32)
    ee_schedule = np.asarray(output_ee_schedule, dtype=np.float32)
    base_xy = _robot_base_xy_from_ctx(ctx, resolved_active_arm=str(resolved_active_arm))
    apply_follow = bool(getattr(ctx, 'dynamic_interact_aplus_yaw_patch_apply_follow', True))
    apply_interact = bool(getattr(ctx, 'dynamic_interact_aplus_yaw_patch_apply_interact', True))
    records: list[dict[str, Any]] = []
    applied_count = 0
    max_abs_theta_error = 0.0
    max_abs_yaw_delta = 0.0
    # A+ 段 interact 内会持有一个 yaw/XY 补丁量；下一段 follow 必须从这个补丁量平滑释放，
    # 否则 endpose/attached hammer 会在 interact_end -> next_follow_start 发生瞬时转向。
    pending_release_yaw_delta = 0.0
    pending_release_xy_delta = np.zeros((2,), dtype=np.float32)
    pending_release_from_range_idx: int | None = None
    for range_idx, (follow_range, interact_range) in enumerate(zip(tuple(loop_follow_frame_ranges or ()), tuple(loop_interact_frame_ranges or ()))):
        follow_start, follow_end = int(follow_range[0]), int(follow_range[1])
        interact_start, interact_end = int(interact_range[0]), int(interact_range[1])
        release_record: dict[str, Any] | None = None
        if pending_release_from_range_idx is not None and int(follow_end) > int(follow_start):
            follow_len = int(follow_end - follow_start)
            release_ramp = np.linspace(1.0, 0.0, follow_len, dtype=np.float32)
            patched[int(follow_start):int(follow_end), 2] = np.asarray(
                patched[int(follow_start):int(follow_end), 2] + release_ramp * float(pending_release_yaw_delta),
                dtype=np.float32,
            )
            patched_xyz[int(follow_start):int(follow_end), :2] = np.asarray(
                patched_xyz[int(follow_start):int(follow_end), :2] + release_ramp.reshape(-1, 1) * pending_release_xy_delta[None, :],
                dtype=np.float32,
            )
            release_record = {
                'release_from_range_idx': int(pending_release_from_range_idx),
                'release_frame_range': [int(follow_start), int(follow_end)],
                'release_yaw_delta_start_rad': float(pending_release_yaw_delta),
                'release_xy_delta_start_m': np.asarray(pending_release_xy_delta, dtype=np.float32).tolist(),
                'release_mode': 'next_follow_linear_ramp_out',
            }
            pending_release_yaw_delta = 0.0
            pending_release_xy_delta = np.zeros((2,), dtype=np.float32)
            pending_release_from_range_idx = None
        if interact_end <= interact_start or interact_start >= int(target_schedule.shape[0]):
            continue
        hit_idx = int(np.clip(int(reference.reference_frame) - int(interact_start_source_frame_idx), 0, max(interact_end - interact_start - 1, 0)))
        hit_frame = int(np.clip(interact_start + hit_idx, 0, int(target_schedule.shape[0]) - 1))
        target_xy = np.asarray(target_schedule[hit_frame, :2], dtype=np.float32)
        should_apply, disabled_reason = bbhd_aplus_yaw_patch.should_apply_for_target(
            ctx=ctx,
            target_xy=target_xy,
            halfspace_checker=_xy_in_ab_plus_halfspace,
        )
        if not should_apply:
            record = {
                'range_idx': int(range_idx),
                'follow_frame_range': [int(follow_start), int(follow_end)],
                'interact_frame_range': [int(interact_start), int(interact_end)],
                'hit_frame_idx': int(hit_frame),
                'aplus_yaw_patch_applied': False,
                'aplus_yaw_patch_disabled_reason': str(disabled_reason),
                'target_xy_m': target_xy.tolist(),
            }
            if release_record is not None:
                record['aplus_yaw_patch_release'] = release_record
            records.append(record)
            continue
        base_yaw = float(patched[hit_frame, 2]) if hit_frame < int(patched.shape[0]) else 0.0
        result = bbhd_aplus_yaw_patch.solve_yaw_for_target(
            reference=reference,
            target_xy=target_xy,
            base_xy=base_xy,
            base_yaw_rad=float(base_yaw),
        )
        if not result.applied:
            records.append({
                'range_idx': int(range_idx),
                **dict(result.meta),
            })
            continue
        yaw_delta = float(result.yaw_delta_rad)
        if apply_interact:
            patched[int(interact_start):int(interact_end), 2] = np.asarray(
                patched[int(interact_start):int(interact_end), 2] + yaw_delta,
                dtype=np.float32,
            )
            p_world = np.asarray(result.proxy_world_xy_m, dtype=np.float32).reshape(2)
            desired_hit_ee_xy = np.asarray(target_xy - p_world, dtype=np.float32)
            current_hit_ee_xy = np.asarray(patched_xyz[int(hit_frame), :2], dtype=np.float32)
            xy_delta = np.asarray(desired_hit_ee_xy - current_hit_ee_xy, dtype=np.float32)
            patched_xyz[int(interact_start):int(interact_end), :2] = np.asarray(
                patched_xyz[int(interact_start):int(interact_end), :2] + xy_delta[None, :],
                dtype=np.float32,
            )
        else:
            xy_delta = np.zeros((2,), dtype=np.float32)
        if apply_interact:
            pending_release_yaw_delta = float(yaw_delta)
            pending_release_xy_delta = np.asarray(xy_delta, dtype=np.float32).reshape(2)
            pending_release_from_range_idx = int(range_idx)
        if apply_follow and int(follow_end) > int(follow_start):
            follow_len = int(follow_end - follow_start)
            ramp = np.linspace(0.0, 1.0, follow_len, dtype=np.float32)
            patched[int(follow_start):int(follow_end), 2] = np.asarray(
                patched[int(follow_start):int(follow_end), 2] + ramp * float(yaw_delta),
                dtype=np.float32,
            )
            if apply_interact:
                patched_xyz[int(follow_start):int(follow_end), :2] = np.asarray(
                    patched_xyz[int(follow_start):int(follow_end), :2] + ramp.reshape(-1, 1) * xy_delta[None, :],
                    dtype=np.float32,
                )
        applied_count += 1
        max_abs_theta_error = max(max_abs_theta_error, abs(float(result.theta_error_rad or 0.0)))
        max_abs_yaw_delta = max(max_abs_yaw_delta, abs(float(yaw_delta)))
        record = dict(result.meta)
        record.update({
            'range_idx': int(range_idx),
            'follow_frame_range': [int(follow_start), int(follow_end)],
            'interact_frame_range': [int(interact_start), int(interact_end)],
            'hit_frame_idx': int(hit_frame),
            'target_xy_m': target_xy.tolist(),
            'base_yaw_before_rad': float(base_yaw),
            'base_yaw_after_rad': float(base_yaw + yaw_delta),
            'ee_xy_delta_for_attached_proxy_hit_m': np.asarray(xy_delta, dtype=np.float32).tolist(),
            'apply_follow': bool(apply_follow),
            'apply_interact': bool(apply_interact),
        })
        if release_record is not None:
            record['aplus_yaw_patch_release'] = release_record
        records.append(record)
    meta = {
        'aplus_yaw_patch_enabled': True,
        'aplus_yaw_patch_applied': bool(applied_count > 0),
        'aplus_yaw_patch_region': 'a_plus',
        'aplus_yaw_patch_reference_frame': int(reference.reference_frame),
        'aplus_yaw_patch_theta_ref_rad': float(reference.theta_ref_rad),
        'aplus_yaw_patch_proxy_local_xy_m': np.asarray(reference.proxy_local_xy_m, dtype=np.float32).tolist(),
        'aplus_yaw_patch_attach_semantics': 'hammer_follows_endpose_yaw',
        'aplus_yaw_patch_disabled_reason': None if applied_count > 0 else 'no_a_plus_interact_range',
        'range_count': int(len(records)),
        'applied_range_count': int(applied_count),
        'max_abs_theta_error_rad': float(max_abs_theta_error),
        'max_abs_yaw_delta_rad': float(max_abs_yaw_delta),
        'frame_ranges': records,
    }
    return patched_xyz.astype(np.float32), patched.astype(np.float32), meta


def _summarize_follow_interact_planner_rpy(
    planner_rpy_schedule: np.ndarray,
    loop_follow_frame_ranges: tuple[tuple[int, int], ...] | list[tuple[int, int]],
    loop_interact_frame_ranges: tuple[tuple[int, int], ...] | list[tuple[int, int]],
) -> dict[str, Any]:
    rpy = np.asarray(planner_rpy_schedule, dtype=np.float32)
    meta: dict[str, Any] = {
        'enabled': False,
        'mode': 'follow_planner_targets_source_interact_first_rpy',
        'scope': 'planner_target_only_not_hdf5_writeback',
        'range_count': 0,
        'frame_ranges': [],
    }
    if rpy.ndim != 2 or rpy.shape[1] < 3:
        return meta
    for range_idx, (follow_range, interact_range) in enumerate(zip(tuple(loop_follow_frame_ranges or ()), tuple(loop_interact_frame_ranges or ()))):
        follow_start, follow_end = int(follow_range[0]), int(follow_range[1])
        interact_start, interact_end = int(interact_range[0]), int(interact_range[1])
        if follow_end <= follow_start or interact_end <= interact_start:
            continue
        if follow_end - 1 < 0 or follow_end - 1 >= int(rpy.shape[0]) or interact_start >= int(rpy.shape[0]):
            continue
        meta['enabled'] = True
        meta['range_count'] = int(meta['range_count']) + 1
        meta['frame_ranges'].append({
            'range_idx': int(range_idx),
            'follow_frame_range': [int(follow_start), int(follow_end)],
            'interact_frame_range': [int(interact_start), int(interact_end)],
            'follow_terminal_planner_rpy_rad': np.asarray(rpy[int(follow_end) - 1, :3], dtype=np.float32).tolist(),
            'interact_start_source_rpy_rad': np.asarray(rpy[int(interact_start), :3], dtype=np.float32).tolist(),
        })
    return meta


def _build_target_tracking_rpy_schedule(active_ee_rpy_schedule: np.ndarray, *, source_frame_idx: int, frame_count: int) -> np.ndarray:
    rpy_schedule = np.asarray(active_ee_rpy_schedule, dtype=np.float32)
    if rpy_schedule.ndim != 2 or rpy_schedule.shape[0] == 0 or rpy_schedule.shape[1] < 3:
        return np.zeros((max(int(frame_count), 0), 3), dtype=np.float32)
    src_idx = int(np.clip(int(source_frame_idx), 0, rpy_schedule.shape[0] - 1))
    return np.repeat(np.asarray(rpy_schedule[src_idx, :3], dtype=np.float32)[None, :], max(int(frame_count), 0), axis=0)


def _resolve_follow_output_max_xyz_delta_per_frame(ctx) -> float:
    explicit = getattr(ctx, 'dynamic_follow_output_max_xyz_delta_per_frame', None)
    if explicit is None:
        explicit = getattr(ctx, 'dynamic_motion_plan_follow_max_xyz_delta_per_frame', 0.0)
    return float(max(float(explicit or 0.0), 0.0))


def _apply_follow_output_xyz_delta_limit(
    xyz_schedule: np.ndarray,
    *,
    max_xyz_delta_per_frame: float,
    anchor_xyz: np.ndarray | None,
) -> tuple[np.ndarray, dict[str, Any]]:
    xyz = np.asarray(xyz_schedule, dtype=np.float32)
    max_delta = float(max(float(max_xyz_delta_per_frame or 0.0), 0.0))
    # 下游 IK/写盘会引入极小浮点扰动，这里预留 0.5% 裕量，保证最终 HDF5 真实步长仍不超过配置上限。
    effective_max_delta = float(max_delta * 0.995)
    meta: dict[str, Any] = {
        'enabled': False,
        'max_xyz_delta_per_frame': float(max_delta),
        'effective_max_xyz_delta_per_frame': float(effective_max_delta),
        'clipped_steps': 0,
        'max_step_before_m': 0.0,
        'max_step_after_m': 0.0,
    }
    if xyz.ndim != 2 or xyz.shape[0] == 0 or max_delta <= 0.0:
        return np.asarray(xyz, dtype=np.float32).copy(), meta

    desired = np.asarray(xyz[:, :3], dtype=np.float32).copy()
    if anchor_xyz is not None and desired.shape[0] > 0:
        # follow 段首帧必须继承上一阶段末端，然后从第二帧开始做最终硬限速。
        desired[0] = np.asarray(anchor_xyz, dtype=np.float32).reshape(3)
    before_steps = np.linalg.norm(np.diff(desired, axis=0), axis=1) if desired.shape[0] > 1 else np.zeros((0,), dtype=np.float32)
    limited = np.asarray(desired, dtype=np.float32).copy()
    clipped_steps = 0
    for idx in range(1, int(limited.shape[0])):
        prev = np.asarray(limited[idx - 1], dtype=np.float32)
        curr = np.asarray(limited[idx], dtype=np.float32)
        delta = np.asarray(curr - prev, dtype=np.float32)
        dist = float(np.linalg.norm(delta))
        if dist > effective_max_delta and dist > 1e-8:
            limited[idx] = np.asarray(prev + (delta / dist) * effective_max_delta, dtype=np.float32)
            clipped_steps += 1
    after_steps = np.linalg.norm(np.diff(limited, axis=0), axis=1) if limited.shape[0] > 1 else np.zeros((0,), dtype=np.float32)

    updated = np.asarray(xyz, dtype=np.float32).copy()
    updated[:, :3] = limited
    meta.update({
        'enabled': True,
        'clipped_steps': int(clipped_steps),
        'max_step_before_m': float(np.max(before_steps)) if before_steps.size != 0 else 0.0,
        'max_step_after_m': float(np.max(after_steps)) if after_steps.size != 0 else 0.0,
    })
    return updated.astype(np.float32), meta


def _resolve_follow_reach_guard_config(ctx) -> dict[str, Any]:
    def _bool_attr(name: str, default: bool) -> bool:
        value = getattr(ctx, name, default)
        if isinstance(value, bool):
            return bool(value)
        return str(value).strip().lower() in {'1', 'true', 'yes', 'on'}

    def _range_attr(name: str, default: tuple[float, float]) -> tuple[float, float]:
        try:
            return _range_bounds(getattr(ctx, name, default))
        except Exception:
            return float(default[0]), float(default[1])

    def _float_attr(name: str, default: float) -> float:
        try:
            return float(getattr(ctx, name, default) or default)
        except Exception:
            return float(default)

    def _int_attr(name: str, default: int) -> int:
        try:
            return int(getattr(ctx, name, default) or default)
        except Exception:
            return int(default)

    return {
        'enabled': _bool_attr('dynamic_follow_reach_guard_enabled', False),
        'threshold_source': 'bbhd_realworld_50_source_endpose_envelope',
        'soft_x_range': _range_attr('dynamic_follow_reach_guard_soft_x_range', (0.051, 0.316)),
        'soft_y_range': _range_attr('dynamic_follow_reach_guard_soft_y_range', (-0.041, 0.409)),
        'soft_z_range': _range_attr('dynamic_follow_reach_guard_soft_z_range', (0.127, 0.362)),
        'hard_x_range': _range_attr('dynamic_follow_reach_guard_hard_x_range', (0.05, 0.35)),
        'hard_y_range': _range_attr('dynamic_follow_reach_guard_hard_y_range', (-0.06, 0.43)),
        'hard_z_range': _range_attr('dynamic_follow_reach_guard_hard_z_range', (0.12, 0.40)),
        'highx_threshold': _float_attr('dynamic_follow_reach_guard_highx_threshold', 0.24),
        'highx_y_cap': _float_attr('dynamic_follow_reach_guard_highx_y_cap', 0.355),
        'near_limit_target_y_margin': _float_attr('dynamic_follow_near_limit_target_y_margin', 0.03),
        'near_limit_endpose_y_margin': _float_attr('dynamic_follow_near_limit_endpose_y_margin', 0.015),
        'near_limit_persist_frames': max(1, _int_attr('dynamic_follow_near_limit_persist_frames', 2)),
        'near_limit_joint_delta_threshold': _float_attr('dynamic_follow_near_limit_joint_delta_threshold', 0.09),
        'near_limit_step_scale': float(np.clip(_float_attr('dynamic_follow_near_limit_step_scale', 0.6), 0.0, 1.0)),
    }


def _follow_reach_guard_y_cap_for_x(x_value: float, guard_config: dict[str, Any]) -> float:
    soft_y = guard_config['soft_y_range']
    cap = float(soft_y[1])
    if float(x_value) >= float(guard_config['highx_threshold']):
        cap = min(float(cap), float(guard_config['highx_y_cap']))
    return float(cap)


def _persistent_true_indices(mask: np.ndarray, *, persist_frames: int) -> list[int]:
    flags = np.asarray(mask, dtype=bool).reshape(-1)
    required = max(1, int(persist_frames))
    out: list[int] = []
    run_start = None
    for idx, value in enumerate(flags.tolist()):
        if bool(value) and run_start is None:
            run_start = int(idx)
        if (not bool(value)) and run_start is not None:
            if int(idx) - int(run_start) >= required:
                out.extend(range(int(run_start), int(idx)))
            run_start = None
    if run_start is not None and int(flags.shape[0]) - int(run_start) >= required:
        out.extend(range(int(run_start), int(flags.shape[0])))
    return [int(v) for v in out]


def _follow_reach_guard_base_meta(guard_config: dict[str, Any], *, schedule_role: str, frame_start: int) -> dict[str, Any]:
    return {
        'enabled': bool(guard_config.get('enabled', False)),
        'schedule_role': str(schedule_role),
        'threshold_source': str(guard_config.get('threshold_source', '')),
        'frame_start': int(frame_start),
        'soft_x_range': _range_as_list(guard_config['soft_x_range']),
        'soft_y_range': _range_as_list(guard_config['soft_y_range']),
        'soft_z_range': _range_as_list(guard_config['soft_z_range']),
        'hard_x_range': _range_as_list(guard_config['hard_x_range']),
        'hard_y_range': _range_as_list(guard_config['hard_y_range']),
        'hard_z_range': _range_as_list(guard_config['hard_z_range']),
        'highx_threshold': float(guard_config['highx_threshold']),
        'highx_y_cap': float(guard_config['highx_y_cap']),
        'clamp_priority': 'local_highx_y_cap_then_global_soft_guard',
        'projected_frame_count': 0,
        'projected_local_indices': [],
        'projected_global_frames': [],
        'hard_violation_before_count': 0,
        'hard_violation_after_count': 0,
        'max_xyz_delta_l2_m': 0.0,
        'max_y_excess_over_cap_m': 0.0,
    }


def _apply_follow_reach_guard_to_xyz_schedule(
    xyz_schedule: np.ndarray,
    *,
    guard_config: dict[str, Any],
    frame_start: int,
    schedule_role: str,
    target_y_trigger_local_indices: list[int] | None = None,
    apply_near_limit_step_scale: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    arr = np.asarray(xyz_schedule, dtype=np.float32)
    meta = _follow_reach_guard_base_meta(guard_config, schedule_role=schedule_role, frame_start=int(frame_start))
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 3 or not bool(guard_config.get('enabled', False)):
        return np.asarray(arr, dtype=np.float32).copy(), meta

    raw = np.asarray(arr[:, :3], dtype=np.float32).copy()
    updated_xyz = np.asarray(raw, dtype=np.float32).copy()
    soft_x = guard_config['soft_x_range']
    soft_y = guard_config['soft_y_range']
    soft_z = guard_config['soft_z_range']
    hard_x = guard_config['hard_x_range']
    hard_y = guard_config['hard_y_range']
    hard_z = guard_config['hard_z_range']

    y_caps = np.asarray([_follow_reach_guard_y_cap_for_x(float(row[0]), guard_config) for row in raw], dtype=np.float32)
    y_excess = np.asarray(raw[:, 1] - y_caps, dtype=np.float32)
    hard_before = (
        (raw[:, 0] < float(hard_x[0])) | (raw[:, 0] > float(hard_x[1])) |
        (raw[:, 1] < float(hard_y[0])) | (raw[:, 1] > float(hard_y[1])) |
        (raw[:, 2] < float(hard_z[0])) | (raw[:, 2] > float(hard_z[1]))
    )

    # 先按 high-x 局部 y 上限投影，再进入全局 soft xyz 包络；hard 包络只做防御性兜底和诊断。
    updated_xyz[:, 1] = np.minimum(updated_xyz[:, 1], y_caps)
    updated_xyz[:, 0] = np.clip(updated_xyz[:, 0], float(soft_x[0]), float(soft_x[1]))
    updated_xyz[:, 1] = np.clip(updated_xyz[:, 1], float(soft_y[0]), float(soft_y[1]))
    updated_xyz[:, 2] = np.clip(updated_xyz[:, 2], float(soft_z[0]), float(soft_z[1]))

    endpose_excess_mask = y_excess > float(guard_config['near_limit_endpose_y_margin'])
    persistent_endpose_indices = _persistent_true_indices(
        endpose_excess_mask,
        persist_frames=int(guard_config['near_limit_persist_frames']),
    )
    target_trigger_indices = sorted({
        int(v) for v in list(target_y_trigger_local_indices or [])
        if 0 <= int(v) < int(raw.shape[0])
    })
    near_limit_indices = sorted(set(target_trigger_indices) | set(persistent_endpose_indices))
    if bool(apply_near_limit_step_scale) and len(near_limit_indices) != 0:
        step_scale = float(guard_config['near_limit_step_scale'])
        for idx in near_limit_indices:
            if int(idx) <= 0:
                continue
            prev = np.asarray(updated_xyz[int(idx) - 1], dtype=np.float32)
            desired = np.asarray(updated_xyz[int(idx)], dtype=np.float32)
            updated_xyz[int(idx)] = np.asarray(prev + (desired - prev) * step_scale, dtype=np.float32)
        scaled_caps = np.asarray([_follow_reach_guard_y_cap_for_x(float(row[0]), guard_config) for row in updated_xyz], dtype=np.float32)
        updated_xyz[:, 1] = np.minimum(updated_xyz[:, 1], scaled_caps)
        updated_xyz[:, 0] = np.clip(updated_xyz[:, 0], float(soft_x[0]), float(soft_x[1]))
        updated_xyz[:, 1] = np.clip(updated_xyz[:, 1], float(soft_y[0]), float(soft_y[1]))
        updated_xyz[:, 2] = np.clip(updated_xyz[:, 2], float(soft_z[0]), float(soft_z[1]))

    hard_after = (
        (updated_xyz[:, 0] < float(hard_x[0])) | (updated_xyz[:, 0] > float(hard_x[1])) |
        (updated_xyz[:, 1] < float(hard_y[0])) | (updated_xyz[:, 1] > float(hard_y[1])) |
        (updated_xyz[:, 2] < float(hard_z[0])) | (updated_xyz[:, 2] > float(hard_z[1]))
    )
    if bool(np.any(hard_after)):
        updated_xyz[:, 0] = np.clip(updated_xyz[:, 0], float(hard_x[0]), float(hard_x[1]))
        updated_xyz[:, 1] = np.clip(updated_xyz[:, 1], float(hard_y[0]), float(hard_y[1]))
        updated_xyz[:, 2] = np.clip(updated_xyz[:, 2], float(hard_z[0]), float(hard_z[1]))

    delta = np.asarray(updated_xyz - raw, dtype=np.float32)
    changed_mask = np.linalg.norm(delta, axis=1) > 1e-8
    changed_indices = [int(v) for v in np.nonzero(changed_mask)[0].tolist()]
    target_y_trigger_mask = y_excess > float(guard_config['near_limit_target_y_margin'])
    target_y_trigger_indices = [int(v) for v in np.nonzero(target_y_trigger_mask)[0].tolist()]

    meta.update({
        'frame_count': int(raw.shape[0]),
        'projected_frame_count': int(len(changed_indices)),
        'projected_local_indices': changed_indices[:80],
        'projected_global_frames': [int(frame_start) + int(v) for v in changed_indices[:80]],
        'hard_violation_before_count': int(np.count_nonzero(hard_before)),
        'hard_violation_after_count': int(np.count_nonzero(hard_after)),
        'max_xyz_delta_l2_m': float(np.max(np.linalg.norm(delta, axis=1))) if int(raw.shape[0]) > 0 else 0.0,
        'max_y_excess_over_cap_m': float(max(0.0, float(np.max(y_excess)))) if int(y_excess.shape[0]) > 0 else 0.0,
        'highx_local_cap_frame_count': int(np.count_nonzero(raw[:, 0] >= float(guard_config['highx_threshold']))),
        'target_y_trigger_margin_m': float(guard_config['near_limit_target_y_margin']),
        'target_y_trigger_count': int(len(target_y_trigger_indices)),
        'target_y_trigger_local_indices': target_y_trigger_indices[:80],
        'target_y_trigger_global_frames': [int(frame_start) + int(v) for v in target_y_trigger_indices[:80]],
        'endpose_y_persist_margin_m': float(guard_config['near_limit_endpose_y_margin']),
        'endpose_y_persist_frames': int(guard_config['near_limit_persist_frames']),
        'endpose_y_persist_trigger_count': int(len(persistent_endpose_indices)),
        'endpose_y_persist_trigger_local_indices': persistent_endpose_indices[:80],
        'endpose_y_persist_trigger_global_frames': [int(frame_start) + int(v) for v in persistent_endpose_indices[:80]],
        'near_limit_guard': {
            'enabled': bool(apply_near_limit_step_scale),
            'trigger_count': int(len(near_limit_indices)),
            'trigger_local_indices': near_limit_indices[:80],
            'trigger_global_frames': [int(frame_start) + int(v) for v in near_limit_indices[:80]],
            'target_y_trigger_count': int(len(target_trigger_indices)),
            'endpose_y_persist_trigger_count': int(len(persistent_endpose_indices)),
            'joint_delta_threshold_rad': float(guard_config['near_limit_joint_delta_threshold']),
            'joint_delta_checked_stage': 'post_ik_mainline_diagnostic',
            'step_scale': float(guard_config['near_limit_step_scale']),
            'step_scale_applied': bool(apply_near_limit_step_scale and len(near_limit_indices) != 0),
        },
    })

    out = np.asarray(arr, dtype=np.float32).copy()
    out[:, :3] = updated_xyz
    return out.astype(np.float32), meta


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
    base_rpy_schedule: np.ndarray | None = None,
    grasp_frame_end: int,
    generated_endpose_seed_row_builder,
    resolved_active_arm: str,
    interact_start_source_frame_idx: int,
    follow_prestrike_z: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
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
    if base_rpy_schedule is not None:
        follow_rpy_schedule = np.asarray(base_rpy_schedule, dtype=np.float32).copy()
        if follow_rpy_schedule.ndim != 2 or follow_rpy_schedule.shape[0] != int(updated.shape[0]) or follow_rpy_schedule.shape[1] < 3:
            follow_rpy_schedule = _build_source_mapped_rpy_schedule(
                active_ee_rpy_schedule,
                np.arange(int(updated.shape[0]), dtype=np.int32),
            )
    else:
        follow_rpy_schedule = _build_source_mapped_rpy_schedule(
            active_ee_rpy_schedule,
            np.arange(int(updated.shape[0]), dtype=np.int32),
        )
    follow_prestrike_z_value = None if follow_prestrike_z is None else float(follow_prestrike_z)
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
        if follow_prestrike_z_value is not None:
            target_ee_schedule[:, 2] = float(follow_prestrike_z_value)
        follow_target_schedule[start:end] = target_ee_schedule[:follow_len]
        anchor_idx = max(int(start) - 1, 0)
        anchor_xyz = np.asarray(updated[anchor_idx], dtype=np.float32)
        target_rpy_schedule = _build_interact_terminal_rpy_schedule(
            active_ee_rpy_schedule,
            interact_start_source_frame_idx=int(interact_start_source_frame_idx),
            frame_count=follow_len,
        )
        follow_rpy_schedule[start:end] = target_rpy_schedule[:follow_len]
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
                'follow_prestrike_z_m': None if follow_prestrike_z_value is None else float(follow_prestrike_z_value),
                'follow_target_z_mode': 'source_interact_first_z_plus_offset' if follow_prestrike_z_value is not None else 'target_anchor_z',
            },
            mode=str(follow_branch_mode),
            motion_plan_ctx=ctx,
            motion_plan_target_rpy_schedule=np.asarray(target_rpy_schedule, dtype=np.float32),
            motion_plan_seed_endpose_row=_build_generated_endpose_seed_row(
                generated_endpose_seed_row_builder,
                anchor_idx,
                anchor_xyz,
            ),
            motion_plan_active_arm=resolved_active_arm,
        )
        replanned = np.asarray(follow_result.edited_ee_xyz_schedule, dtype=np.float32)
        if int(replanned.shape[0]) != follow_len:
            raise ValueError(f'follow 重规划长度不一致: expected={follow_len}, got={replanned.shape[0]}')
        runtime_meta = dict(getattr(follow_result, 'meta', {}) or {})
        if follow_prestrike_z_value is not None and int(replanned.shape[0]) > 0:
            replanned[:, 2] = float(follow_prestrike_z_value)
            runtime_meta['follow_output_z_mode'] = 'absolute_source_interact_first_z_plus_offset'
            runtime_meta['follow_output_prestrike_z_m'] = float(follow_prestrike_z_value)
            runtime_meta['follow_output_z_stage'] = 'before_output_delta_limit'
        motion_status = str(runtime_meta.get('motion_plan_status', '') or '').strip().lower()
        runtime_meta['direct_target_proxy_fallback_applied'] = False
        if motion_status == 'success':
            runtime_meta['follow_replan_output_source'] = 'motion_plan_multi_update'
            runtime_meta['legacy_speed_limited_fallback_applied'] = False
        else:
            # planner 失败时只保留 dynamic_trajectory_edit.follow 的限速追踪兜底，避免逐帧贴死物块。
            runtime_meta['follow_replan_output_source'] = 'legacy_speed_limited_fallback'
            runtime_meta['legacy_speed_limited_fallback_applied'] = True
        max_follow_delta = _resolve_follow_output_max_xyz_delta_per_frame(ctx)
        replanned, output_limit_meta = _apply_follow_output_xyz_delta_limit(
            replanned,
            max_xyz_delta_per_frame=max_follow_delta,
            anchor_xyz=anchor_xyz,
        )
        runtime_meta['follow_output_xyz_delta_limit'] = output_limit_meta
        updated[start:end] = replanned
        if follow_prestrike_z_value is not None:
            updated[start:end, 2] = float(follow_prestrike_z_value)
        proxy_terminal_xy = np.asarray(updated[end - 1, :2] + np.asarray(follow_reference_offset_xy, dtype=np.float32), dtype=np.float32)
        target_terminal_xy = np.asarray(target_schedule[end - 1, :2], dtype=np.float32)
        terminal_error_xy = np.asarray(proxy_terminal_xy - target_terminal_xy, dtype=np.float32)
        terminal_error_l2 = float(np.linalg.norm(terminal_error_xy))
        meta['range_count'] = int(meta['range_count']) + 1
        meta['max_terminal_proxy_error_l2_m'] = max(float(meta['max_terminal_proxy_error_l2_m']), terminal_error_l2)
        meta['max_abs_terminal_proxy_error_xy_m'] = max(
            float(meta['max_abs_terminal_proxy_error_xy_m']),
            float(np.max(np.abs(terminal_error_xy))) if terminal_error_xy.size != 0 else 0.0,
        )
        meta['frame_ranges'].append({
            'start': int(start),
            'end_exclusive': int(end),
            'follow_len': int(follow_len),
            'follow_target_z_mode': 'source_interact_first_z_plus_offset' if follow_prestrike_z_value is not None else 'target_anchor_z',
            'follow_prestrike_z_m': None if follow_prestrike_z_value is None else float(follow_prestrike_z_value),
            'target_start_xyz_m': np.asarray(target_schedule[start], dtype=np.float32).tolist(),
            'target_end_xyz_m': np.asarray(target_schedule[end - 1], dtype=np.float32).tolist(),
            'terminal_proxy_xy_m': proxy_terminal_xy.tolist(),
            'terminal_target_xy_m': target_terminal_xy.tolist(),
            'terminal_proxy_error_xy_m': terminal_error_xy.tolist(),
            'terminal_proxy_error_l2_m': float(terminal_error_l2),
            'follow_runtime_meta': runtime_meta,
            'follow_rpy_mode': 'planner_target_source_interact_first_rpy',
            'follow_rpy_scope': 'motion_plan_input_only',
            'follow_start_rpy_rad': np.asarray(target_rpy_schedule[0], dtype=np.float32).tolist() if int(target_rpy_schedule.shape[0]) > 0 else None,
            'follow_terminal_rpy_rad': np.asarray(target_rpy_schedule[-1], dtype=np.float32).tolist() if int(target_rpy_schedule.shape[0]) > 0 else None,
        })
    meta['enabled'] = bool(int(meta['range_count']) > 0)
    return updated.astype(np.float32), follow_target_schedule.astype(np.float32), follow_rpy_schedule.astype(np.float32), meta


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
        follow_terminal_xyz = np.asarray(updated[anchor_idx, :3], dtype=np.float32).reshape(3)
        anchor_xyz = np.asarray(source_template[0, :3], dtype=np.float32).reshape(3).copy()
        anchor_xyz[:2] = follow_terminal_xyz[:2]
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
            'follow_terminal_xyz_m': follow_terminal_xyz.tolist(),
            'interact_anchor_mode': 'follow_terminal_xy_source_interact_z',
            'interact_anchor_xyz_m': anchor_xyz.tolist(),
            'source_interact_first_z_m': float(source_template[0, 2]),
            'boundary_delta_xyz_m_before': before_delta.tolist(),
            'boundary_delta_l2_m_before': float(before_l2),
            'boundary_delta_xyz_m_after': after_delta.tolist(),
            'boundary_delta_l2_m_after': float(after_l2),
        })
    meta['enabled'] = bool(int(meta['range_count']) > 0)
    return updated.astype(np.float32), meta


def _resolve_interact_hit_local_idx(source_interact_template: np.ndarray, mode: str, *, source_frame_start: int | None = None) -> int:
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
    if mode_key.startswith(('manual:', 'idx:', 'local:', 'global:')) or mode_key.lstrip('+-').isdigit():
        parts = mode_key.split(':', 1)
        prefix = parts[0] if len(parts) == 2 else 'local'
        raw_value = parts[1] if len(parts) == 2 else parts[0]
        try:
            frame_idx = int(raw_value)
        except ValueError as exc:
            raise ValueError(f'人工 interact hit frame 非法: {mode}') from exc
        if prefix == 'global':
            if source_frame_start is None:
                raise ValueError('global interact hit frame 需要 source_frame_start')
            frame_idx -= int(source_frame_start)
        return int(np.clip(frame_idx, 0, int(template.shape[0]) - 1))
    raise ValueError(f'未知 interact hit frame mode: {mode}')


def apply_interact_target_motion_compensation(
    output_ee_schedule: np.ndarray,
    target_world_xyz_schedule: np.ndarray,
    interact_frame_ranges: tuple[tuple[int, int], ...] | list[tuple[int, int]],
    *,
    follow_frame_ranges: tuple[tuple[int, int], ...] | list[tuple[int, int]] | None = None,
    source_interact_template: np.ndarray | None = None,
    source_target_anchor_world: np.ndarray | None = None,
    source_target_anchor_meta: dict[str, Any] | None = None,
    strike_align_mode: str = '',
    strike_hit_frame_mode: str = 'min_ee_z',
    strike_hit_source_frame_start: int | None = None,
    strike_xy_bias=None,
    strike_z_offset: float = 0.0,
    strike_z_offset_window: int = 0,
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

    source_anchor_meta = dict(source_target_anchor_meta or {})
    source_anchor_semantic = str(source_anchor_meta.get('source_target_anchor_source', source_anchor_meta.get('source', 'bbox_top_center')) or 'bbox_top_center')
    meta: dict[str, Any] = {
        'enabled': False,
        'mode': 'integrated_target_delta_from_interact_start_with_carry_forward',
        'carry_forward_terminal_interact_delta': bool(carry_forward_between_ranges),
        'range_count': 0,
        'nonzero_range_count': 0,
        'max_compensation_l2_m': 0.0,
        'max_target_velocity_l2_m_per_frame': 0.0,
        'terminal_carry_xyz_m': [0.0, 0.0, 0.0],
        'source_anchor_semantic': source_anchor_semantic,
        'strike_align_enabled': False,
        'strike_align_mode': str(strike_align_mode or ''),
        'strike_hit_frame_mode': str(strike_hit_frame_mode or 'min_ee_z'),
        'strike_hit_source_frame_start': None if strike_hit_source_frame_start is None else int(strike_hit_source_frame_start),
        'strike_z_offset_m': float(strike_z_offset or 0.0),
        'strike_z_offset_window': int(strike_z_offset_window or 0),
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
        strike_hit_local_idx = _resolve_interact_hit_local_idx(
            source_template,
            strike_hit_frame_mode,
            source_frame_start=int(strike_hit_source_frame_start) if strike_hit_source_frame_start is not None else None,
        )
        source_anchor = np.asarray(source_target_anchor_world, dtype=np.float32).reshape(3)
        strike_proxy_offset_xy = np.asarray(source_anchor[:2] - source_template[strike_hit_local_idx, :2], dtype=np.float32)
        strike_proxy_offset_xy = np.asarray(strike_proxy_offset_xy + strike_xy_bias_arr, dtype=np.float32)
        meta.update({
            'strike_align_enabled': True,
            'strike_hit_local_idx': int(strike_hit_local_idx),
            'strike_proxy_offset_xy_m': strike_proxy_offset_xy.tolist(),
            'strike_xy_bias_m': strike_xy_bias_arr.tolist(),
            'source_target_anchor_world_xyz': source_anchor.tolist(),
            'source_target_anchor_xy_m': source_anchor[:2].tolist(),
            'source_to_current_target_delta_xy_m': None,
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
            source_to_current_delta_xy = np.asarray(target_at_hit_xy - source_anchor[:2], dtype=np.float32)
            meta['source_to_current_target_delta_xy_m'] = source_to_current_delta_xy.tolist()
            ee_before_hit_xy = np.asarray(updated[hit_frame, :2], dtype=np.float32)
            proxy_before_hit_xy = np.asarray(ee_before_hit_xy + strike_proxy_offset_xy, dtype=np.float32)
            # strike_delta 要补偿“最终写入后的 hit 帧代理点”，不能只看原始 interact 模板。
            base_hit_compensation_xy = np.asarray(compensation[hit_local_idx, :2], dtype=np.float32)
            proxy_after_base_hit_xy = np.asarray(proxy_before_hit_xy + base_hit_compensation_xy, dtype=np.float32)
            strike_delta_xy = np.asarray(target_at_hit_xy - proxy_after_base_hit_xy, dtype=np.float32)
            compensation[:, :2] = np.asarray(compensation[:, :2] + strike_delta_xy[None, :], dtype=np.float32)
            z_offset_profile = np.zeros((int(end - start),), dtype=np.float32)
            z_offset_value = float(strike_z_offset or 0.0)
            z_offset_window = max(int(strike_z_offset_window or 0), 0)
            if abs(z_offset_value) > 1e-8:
                if z_offset_window <= 0:
                    z_offset_profile[hit_local_idx] = float(z_offset_value)
                else:
                    local_ids = np.arange(int(end - start), dtype=np.float32)
                    dist = np.abs(local_ids - float(hit_local_idx))
                    weights = np.clip(1.0 - dist / max(float(z_offset_window), 1.0), 0.0, 1.0)
                    z_offset_profile = np.asarray(weights * float(z_offset_value), dtype=np.float32)
                compensation[:, 2] = np.asarray(compensation[:, 2] + z_offset_profile, dtype=np.float32)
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
                'strike_source_anchor_xy_m': source_anchor[:2].tolist(),
                'strike_source_to_current_target_delta_xy_m': source_to_current_delta_xy.tolist(),
                'strike_target_at_hit_xy_m': target_at_hit_xy.tolist(),
                'strike_proxy_before_hit_xy_m': proxy_before_hit_xy.tolist(),
                'strike_base_compensation_at_hit_xy_m': base_hit_compensation_xy.tolist(),
                'strike_proxy_after_base_hit_xy_m': proxy_after_base_hit_xy.tolist(),
                'strike_anchor_delta_xy_m': strike_delta_xy.tolist(),
                'strike_z_offset_m': float(z_offset_value),
                'strike_z_offset_window': int(z_offset_window),
                'strike_z_offset_at_hit_m': float(z_offset_profile[hit_local_idx]) if z_offset_profile.size else 0.0,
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


def _smoothstep01(alpha: float) -> float:
    alpha = float(np.clip(float(alpha), 0.0, 1.0))
    return float(alpha * alpha * (3.0 - 2.0 * alpha))


def _smooth_mutable_segment_head_to_previous(
    schedule: np.ndarray,
    start: int,
    end: int,
    *,
    bridge_frames: int,
    label: str,
) -> dict[str, Any] | None:
    """只改可变段开头，把它平滑接到前一帧；interact 段不调用这个 helper。"""
    arr = np.asarray(schedule, dtype=np.float32)
    frame_count = int(arr.shape[0])
    start = int(np.clip(int(start), 0, frame_count))
    end = int(np.clip(int(end), start, frame_count))
    if start <= 0 or end <= start:
        return None
    seg_len = int(end - start)
    original = np.asarray(arr[:, :3], dtype=np.float32).copy()
    anchor = np.asarray(arr[start - 1, :3], dtype=np.float32)
    before = float(np.linalg.norm(np.asarray(arr[start, :3] - anchor, dtype=np.float32)))
    if seg_len <= 1:
        arr[start, :3] = anchor
        after = float(np.linalg.norm(np.asarray(arr[start, :3] - anchor, dtype=np.float32)))
        return {
            'label': str(label),
            'mode': 'head_to_previous_single_frame',
            'start': int(start),
            'end_exclusive': int(end),
            'bridge_frame_count': 1,
            'boundary_delta_l2_before_m': before,
            'boundary_delta_l2_after_m': after,
        }
    k = max(1, min(int(bridge_frames), seg_len - 1))
    pivot_idx = int(start + k)
    pivot = np.asarray(original[pivot_idx], dtype=np.float32)
    for local_idx in range(k + 1):
        alpha = _smoothstep01(float(local_idx) / float(k))
        arr[start + local_idx, :3] = np.asarray((1.0 - alpha) * anchor + alpha * pivot, dtype=np.float32)
    after = float(np.linalg.norm(np.asarray(arr[start, :3] - anchor, dtype=np.float32)))
    return {
        'label': str(label),
        'mode': 'head_to_previous',
        'start': int(start),
        'end_exclusive': int(end),
        'bridge_frame_count': int(k + 1),
        'pivot_frame': int(pivot_idx),
        'boundary_delta_l2_before_m': before,
        'boundary_delta_l2_after_m': after,
    }


def _smooth_mutable_segment_tail_to_next(
    schedule: np.ndarray,
    start: int,
    end: int,
    next_start: int,
    *,
    bridge_frames: int,
    label: str,
) -> dict[str, Any] | None:
    """只改可变段尾部，把 follow 尾帧平滑贴到下一段 interact 首帧。"""
    arr = np.asarray(schedule, dtype=np.float32)
    frame_count = int(arr.shape[0])
    start = int(np.clip(int(start), 0, frame_count))
    end = int(np.clip(int(end), start, frame_count))
    next_start = int(np.clip(int(next_start), 0, frame_count - 1 if frame_count > 0 else 0))
    if end <= start or next_start <= 0 or next_start >= frame_count:
        return None
    seg_len = int(end - start)
    original = np.asarray(arr[:, :3], dtype=np.float32).copy()
    target = np.asarray(arr[next_start, :3], dtype=np.float32)
    before = float(np.linalg.norm(np.asarray(arr[end - 1, :3] - target, dtype=np.float32)))
    if seg_len <= 1:
        arr[end - 1, :3] = target
        after = float(np.linalg.norm(np.asarray(arr[end - 1, :3] - target, dtype=np.float32)))
        return {
            'label': str(label),
            'mode': 'tail_to_next_single_frame',
            'start': int(start),
            'end_exclusive': int(end),
            'next_start': int(next_start),
            'bridge_frame_count': 1,
            'boundary_delta_l2_before_m': before,
            'boundary_delta_l2_after_m': after,
        }
    k = max(1, min(int(bridge_frames), seg_len - 1))
    pivot_idx = int(end - 1 - k)
    pivot = np.asarray(original[pivot_idx], dtype=np.float32)
    for local_idx in range(k + 1):
        alpha = _smoothstep01(float(local_idx) / float(k))
        arr[pivot_idx + local_idx, :3] = np.asarray((1.0 - alpha) * pivot + alpha * target, dtype=np.float32)
    after = float(np.linalg.norm(np.asarray(arr[end - 1, :3] - target, dtype=np.float32)))
    return {
        'label': str(label),
        'mode': 'tail_to_next',
        'start': int(start),
        'end_exclusive': int(end),
        'next_start': int(next_start),
        'bridge_frame_count': int(k + 1),
        'pivot_frame': int(pivot_idx),
        'boundary_delta_l2_before_m': before,
        'boundary_delta_l2_after_m': after,
    }


def _merge_numeric_max(meta: dict[str, Any], source: dict[str, Any], key: str) -> None:
    if key in source:
        meta[key] = max(float(meta.get(key, 0.0)), float(source.get(key, 0.0) or 0.0))


def _rebuild_independent_follow_interact_sequence_from_boundaries(
    output_ee_schedule: np.ndarray,
    target_world_xyz_schedule: np.ndarray,
    loop_follow_frame_ranges: tuple[tuple[int, int], ...] | list[tuple[int, int]],
    loop_interact_frame_ranges: tuple[tuple[int, int], ...] | list[tuple[int, int]],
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
    interact_start_source_frame_idx: int,
    source_interact_template: np.ndarray,
    source_target_anchor_world: np.ndarray,
    source_target_anchor_meta: dict[str, Any] | None = None,
    strike_align_mode: str,
    strike_hit_frame_mode: str,
    strike_xy_bias,
    strike_z_offset: float = 0.0,
    strike_z_offset_window: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any], dict[str, Any], dict[str, Any]]:
    """按输出时间顺序重建 follow->interact，保证每段从前一段末端起步。

    realworld_ab_independent 会在循环生成后整体替换 target schedule；这会让已经补偿过的
    interact 末端和下一段旧 follow 锚点脱节。这里像真机传送带抓取主链一样，逐段使用
    “当前已写入的上一段末帧”作为 follow motion-plan seed，再重新锚定紧随其后的 interact。
    """
    updated = np.asarray(output_ee_schedule, dtype=np.float32).copy()
    target_schedule = np.asarray(target_world_xyz_schedule, dtype=np.float32)
    frame_count = int(updated.shape[0])
    follow_target_schedule = np.full((frame_count, 3), np.nan, dtype=np.float32)
    planner_rpy_schedule = _build_source_mapped_rpy_schedule(
        active_ee_rpy_schedule,
        np.arange(int(frame_count), dtype=np.int32),
    )
    follow_replan_meta: dict[str, Any] = {
        'enabled': False,
        'mode': 'sequential_replan_follow_from_previous_stage_terminal',
        'range_count': 0,
        'follow_branch_mode': str(follow_branch_mode),
        'max_terminal_proxy_error_l2_m': 0.0,
        'max_abs_terminal_proxy_error_xy_m': 0.0,
        'frame_ranges': [],
    }
    interact_reanchor_meta: dict[str, Any] = {
        'enabled': False,
        'mode': 'sequential_reanchor_interact_to_current_follow_terminal',
        'range_count': 0,
        'max_boundary_delta_l2_m_before': 0.0,
        'max_boundary_delta_l2_m_after': 0.0,
        'frame_ranges': [],
    }
    interact_comp_meta: dict[str, Any] = {
        'enabled': False,
        'mode': 'sequential_integrated_target_delta_from_interact_start',
        'carry_forward_terminal_interact_delta': False,
        'range_count': 0,
        'nonzero_range_count': 0,
        'max_compensation_l2_m': 0.0,
        'max_target_velocity_l2_m_per_frame': 0.0,
        'terminal_carry_xyz_m': [0.0, 0.0, 0.0],
        'source_anchor_semantic': str((source_target_anchor_meta or {}).get('source_target_anchor_source', (source_target_anchor_meta or {}).get('source', 'bbox_top_center')) or 'bbox_top_center'),
        'source_target_anchor_meta': dict(source_target_anchor_meta or {}),
        'strike_align_enabled': False,
        'strike_align_mode': str(strike_align_mode or ''),
        'strike_hit_frame_mode': str(strike_hit_frame_mode or 'min_ee_z'),
        'strike_z_offset_m': float(strike_z_offset or 0.0),
        'strike_z_offset_window': int(strike_z_offset_window or 0),
        'strike_hit_local_idx': None,
        'strike_proxy_offset_xy_m': None,
        'max_abs_strike_proxy_error_xy_m': 0.0,
        'max_strike_proxy_error_l2_m': 0.0,
        'follow_strike_delta_enabled': False,
        'frame_ranges': [],
    }

    boundary_smoothing_meta: dict[str, Any] = {
        'enabled': False,
        'mode': 'mutable_follow_recover_only_interact_frozen',
        'bridge_frames': int(getattr(ctx, 'dynamic_follow_recover_boundary_smooth_frames', 6) or 6),
        'max_boundary_delta_l2_before_m': 0.0,
        'max_boundary_delta_l2_after_m': 0.0,
        'records': [],
    }

    paired_ranges: list[tuple[int, int, int, int, int]] = []
    for range_idx, (follow_range, interact_range) in enumerate(zip(tuple(loop_follow_frame_ranges or ()), tuple(loop_interact_frame_ranges or ()))):
        follow_start, follow_end = int(follow_range[0]), int(follow_range[1])
        interact_start, interact_end = int(interact_range[0]), int(interact_range[1])
        follow_start = int(np.clip(follow_start, 0, frame_count))
        follow_end = int(np.clip(follow_end, follow_start, frame_count))
        interact_start = int(np.clip(interact_start, 0, frame_count))
        interact_end = int(np.clip(interact_end, interact_start, frame_count))
        if follow_end > follow_start and interact_end > interact_start:
            paired_ranges.append((int(range_idx), follow_start, follow_end, interact_start, interact_end))
    paired_ranges = sorted(paired_ranges, key=lambda item: (item[1], item[3]))

    for _, follow_start, follow_end, interact_start, interact_end in paired_ranges:
        updated, single_follow_target_schedule, single_follow_rpy_schedule, single_follow_meta = _replan_follow_ranges_for_target_schedule(
            updated,
            target_schedule,
            [(int(follow_start), int(follow_end))],
            follow_reference_offset_xy=np.asarray(follow_reference_offset_xy, dtype=np.float32),
            follow_spec=follow_spec,
            follow_branch_mode=str(follow_branch_mode),
            ctx=ctx,
            source_demo_idx=int(source_demo_idx),
            task_entrypoint=str(task_entrypoint),
            active_ee_rpy_schedule=np.asarray(active_ee_rpy_schedule, dtype=np.float32),
            base_rpy_schedule=np.asarray(planner_rpy_schedule, dtype=np.float32),
            grasp_frame_end=int(grasp_frame_end),
            generated_endpose_seed_row_builder=generated_endpose_seed_row_builder,
            resolved_active_arm=str(resolved_active_arm),
            interact_start_source_frame_idx=int(interact_start_source_frame_idx),
            follow_prestrike_z=float(source_interact_template[0, 2]) + float(getattr(ctx, 'dynamic_follow_target_anchor_z_offset', 0.0) or 0.0),
        )
        follow_target_schedule[int(follow_start):int(follow_end)] = np.asarray(
            single_follow_target_schedule[int(follow_start):int(follow_end)],
            dtype=np.float32,
        )
        planner_rpy_schedule[int(follow_start):int(follow_end)] = np.asarray(
            single_follow_rpy_schedule[int(follow_start):int(follow_end)],
            dtype=np.float32,
        )
        follow_replan_meta['enabled'] = bool(follow_replan_meta['enabled'] or single_follow_meta.get('enabled', False))
        follow_replan_meta['range_count'] = int(follow_replan_meta['range_count']) + int(single_follow_meta.get('range_count', 0) or 0)
        _merge_numeric_max(follow_replan_meta, single_follow_meta, 'max_terminal_proxy_error_l2_m')
        _merge_numeric_max(follow_replan_meta, single_follow_meta, 'max_abs_terminal_proxy_error_xy_m')
        follow_replan_meta['frame_ranges'].extend(list(single_follow_meta.get('frame_ranges', []) or []))

        if int(follow_start) > 0:
            # planner/fallback 可能仍会重采样首帧；边界处必须硬继承上一段 endpose。
            updated[int(follow_start), :3] = np.asarray(updated[int(follow_start) - 1, :3], dtype=np.float32)
            planner_rpy_schedule[int(follow_start), :3] = np.asarray(planner_rpy_schedule[int(follow_start) - 1, :3], dtype=np.float32)
            single_follow_limit_meta = dict(
                single_follow_meta.get('frame_ranges', [{}])[-1].get('follow_runtime_meta', {}).get('follow_output_xyz_delta_limit', {})
                if single_follow_meta.get('frame_ranges') else {}
            )
            if single_follow_limit_meta:
                follow_replan_meta['frame_ranges'][-1]['follow_runtime_meta']['follow_output_xyz_delta_limit'] = single_follow_limit_meta
            if any(int(prev_interact_end) == int(follow_start) for _, _, _, _, prev_interact_end in paired_ranges):
                smooth_meta = _smooth_mutable_segment_head_to_previous(
                    updated,
                    int(follow_start),
                    int(follow_end),
                    bridge_frames=int(boundary_smoothing_meta['bridge_frames']),
                    label='interact_to_follow',
                )
                if smooth_meta is not None:
                    boundary_smoothing_meta['enabled'] = True
                    boundary_smoothing_meta['records'].append(smooth_meta)
                    boundary_smoothing_meta['max_boundary_delta_l2_before_m'] = max(
                        float(boundary_smoothing_meta['max_boundary_delta_l2_before_m']),
                        float(smooth_meta.get('boundary_delta_l2_before_m', 0.0) or 0.0),
                    )
                    boundary_smoothing_meta['max_boundary_delta_l2_after_m'] = max(
                        float(boundary_smoothing_meta['max_boundary_delta_l2_after_m']),
                        float(smooth_meta.get('boundary_delta_l2_after_m', 0.0) or 0.0),
                    )

        updated, single_reanchor_meta = _reanchor_interact_ranges_to_follow_terminals(
            updated,
            [(int(follow_start), int(follow_end))],
            [(int(interact_start), int(interact_end))],
            source_interact_template=np.asarray(source_interact_template, dtype=np.float32),
        )
        interact_reanchor_meta['enabled'] = bool(interact_reanchor_meta['enabled'] or single_reanchor_meta.get('enabled', False))
        interact_reanchor_meta['range_count'] = int(interact_reanchor_meta['range_count']) + int(single_reanchor_meta.get('range_count', 0) or 0)
        _merge_numeric_max(interact_reanchor_meta, single_reanchor_meta, 'max_boundary_delta_l2_m_before')
        _merge_numeric_max(interact_reanchor_meta, single_reanchor_meta, 'max_boundary_delta_l2_m_after')
        interact_reanchor_meta['frame_ranges'].extend(list(single_reanchor_meta.get('frame_ranges', []) or []))

        updated, single_comp_meta = apply_interact_target_motion_compensation(
            updated,
            target_schedule,
            [(int(interact_start), int(interact_end))],
            follow_frame_ranges=[(int(follow_start), int(follow_end))],
            source_interact_template=np.asarray(source_interact_template, dtype=np.float32),
            source_target_anchor_world=np.asarray(source_target_anchor_world, dtype=np.float32),
            source_target_anchor_meta=dict(source_target_anchor_meta or {}),
            strike_align_mode=str(strike_align_mode or ''),
            strike_hit_frame_mode=str(strike_hit_frame_mode or 'min_ee_z'),
            strike_hit_source_frame_start=int(interact_start_source_frame_idx),
            strike_xy_bias=strike_xy_bias,
            strike_z_offset=float(strike_z_offset or 0.0),
            strike_z_offset_window=int(strike_z_offset_window or 0),
            carry_forward_between_ranges=False,
        )
        if int(follow_start) > 0:
            updated[int(follow_start), :3] = np.asarray(updated[int(follow_start) - 1, :3], dtype=np.float32)
            if any(int(prev_interact_end) == int(follow_start) for _, _, _, _, prev_interact_end in paired_ranges):
                smooth_meta = _smooth_mutable_segment_head_to_previous(
                    updated,
                    int(follow_start),
                    int(follow_end),
                    bridge_frames=int(boundary_smoothing_meta['bridge_frames']),
                    label='interact_to_follow_after_compensation',
                )
                if smooth_meta is not None:
                    boundary_smoothing_meta['enabled'] = True
                    boundary_smoothing_meta['records'].append(smooth_meta)
                    boundary_smoothing_meta['max_boundary_delta_l2_before_m'] = max(
                        float(boundary_smoothing_meta['max_boundary_delta_l2_before_m']),
                        float(smooth_meta.get('boundary_delta_l2_before_m', 0.0) or 0.0),
                    )
                    boundary_smoothing_meta['max_boundary_delta_l2_after_m'] = max(
                        float(boundary_smoothing_meta['max_boundary_delta_l2_after_m']),
                        float(smooth_meta.get('boundary_delta_l2_after_m', 0.0) or 0.0),
                    )
        interact_comp_meta['enabled'] = bool(interact_comp_meta['enabled'] or single_comp_meta.get('enabled', False))
        interact_comp_meta['range_count'] = int(interact_comp_meta['range_count']) + int(single_comp_meta.get('range_count', 0) or 0)
        interact_comp_meta['nonzero_range_count'] = int(interact_comp_meta['nonzero_range_count']) + int(single_comp_meta.get('nonzero_range_count', 0) or 0)
        _merge_numeric_max(interact_comp_meta, single_comp_meta, 'max_compensation_l2_m')
        _merge_numeric_max(interact_comp_meta, single_comp_meta, 'max_target_velocity_l2_m_per_frame')
        _merge_numeric_max(interact_comp_meta, single_comp_meta, 'max_abs_strike_proxy_error_xy_m')
        _merge_numeric_max(interact_comp_meta, single_comp_meta, 'max_strike_proxy_error_l2_m')
        interact_comp_meta['follow_strike_delta_enabled'] = bool(interact_comp_meta['follow_strike_delta_enabled'] or single_comp_meta.get('follow_strike_delta_enabled', False))
        for key in ('strike_align_enabled', 'strike_proxy_offset_xy_m', 'strike_hit_local_idx', 'strike_xy_bias_m', 'source_anchor_semantic', 'source_target_anchor_world_xyz', 'source_target_anchor_xy_m', 'source_target_anchor_meta'):
            if key in single_comp_meta and single_comp_meta.get(key) is not None:
                interact_comp_meta[key] = single_comp_meta.get(key)
        interact_comp_meta['frame_ranges'].extend(list(single_comp_meta.get('frame_ranges', []) or []))
        smooth_meta = _smooth_mutable_segment_tail_to_next(
            updated,
            int(follow_start),
            int(follow_end),
            int(interact_start),
            bridge_frames=int(boundary_smoothing_meta['bridge_frames']),
            label='follow_to_interact',
        )
        if smooth_meta is not None:
            boundary_smoothing_meta['enabled'] = True
            boundary_smoothing_meta['records'].append(smooth_meta)
            boundary_smoothing_meta['max_boundary_delta_l2_before_m'] = max(
                float(boundary_smoothing_meta['max_boundary_delta_l2_before_m']),
                float(smooth_meta.get('boundary_delta_l2_before_m', 0.0) or 0.0),
            )
            boundary_smoothing_meta['max_boundary_delta_l2_after_m'] = max(
                float(boundary_smoothing_meta['max_boundary_delta_l2_after_m']),
                float(smooth_meta.get('boundary_delta_l2_after_m', 0.0) or 0.0),
            )

    planner_rpy_meta = _summarize_follow_interact_planner_rpy(
        planner_rpy_schedule,
        tuple(loop_follow_frame_ranges),
        tuple(loop_interact_frame_ranges),
    )
    follow_replan_meta['follow_interact_planner_rpy'] = dict(planner_rpy_meta)
    follow_replan_meta['boundary_smoothing'] = dict(boundary_smoothing_meta)
    return (
        updated.astype(np.float32),
        follow_target_schedule.astype(np.float32),
        planner_rpy_schedule.astype(np.float32),
        follow_replan_meta,
        interact_reanchor_meta,
        interact_comp_meta,
    )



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
            'source': 'dynamic_runtime_support',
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
    follow_target_anchor_z_offset: float,
    source_interact_template: np.ndarray,
    follow_prestrike_z: float,
    follow_runtime_config: DynamicFollowRuntimeConfig,
    active_ee_rpy_schedule: np.ndarray,
    grasp_frame_end: int,
    interact_start_source_frame_idx: int,
    generated_endpose_seed_row_builder,
    realworld_ab_layout: dict[str, Any] | None = None,
    precomputed_target_world_schedule: np.ndarray | None = None,
    precomputed_moving_target_schedule: dynamic_target_runtime.MovingTargetSchedule | None = None,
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
    follow_reach_guard_config = _resolve_follow_reach_guard_config(ctx)
    source_anchor = np.asarray(source_target_anchor_world, dtype=np.float32).reshape(3)
    realworld_ab_follow_gated = bool(realworld_ab_layout is not None and _realworld_ab_uses_follow_gate(ctx))
    global_motion_segment_meta = []
    if precomputed_moving_target_schedule is not None:
        global_motion_segment_meta = list(dict(getattr(precomputed_moving_target_schedule.spec, 'meta', {}) or {}).get('global_motion_segment_meta', []) or [])
    if realworld_ab_follow_gated and len(global_motion_segment_meta) == 0:
        raise ValueError('realworld_ab follow 需要全局 A/B segment meta 才能按段采样 follow delay')
    if realworld_ab_follow_gated and int(cycle_idx) >= len(global_motion_segment_meta):
        raise ValueError(f'realworld_ab follow cycle_idx={cycle_idx} 缺少对应 segment meta，当前数量={len(global_motion_segment_meta)}')
    cycle_segment_meta = dict(global_motion_segment_meta[int(cycle_idx)]) if realworld_ab_follow_gated and int(cycle_idx) < len(global_motion_segment_meta) else {}
    follow_reaction_delay_frames = max(int(cycle_segment_meta.get('follow_reaction_delay_frames', 0) or 0), 0)
    failure_teaching_enabled = bool(cycle_segment_meta.get('failure_teaching_v1_enabled', False))
    failure_hold_frames = max(int(cycle_segment_meta.get('ee_hold_frames', cycle_segment_meta.get('hold_frames', 0)) or 0), 0) if failure_teaching_enabled else 0
    failure_lag_frames = max(int(cycle_segment_meta.get('lag_frames', 0) or 0), 0) if failure_teaching_enabled else 0
    failure_lag_front_ratio = min(max(float(cycle_segment_meta.get('lag_front_ratio', 0.5) or 0.5), 0.0), 1.0)
    if realworld_ab_follow_gated:
        region_a_world = np.asarray(realworld_ab_layout['region_a_world'], dtype=np.float32).reshape(3)
        region_b_world = np.asarray(realworld_ab_layout['region_b_world'], dtype=np.float32).reshape(3)
        segment_end_world = region_b_world if _ab_follow_destination_region(cycle_idx) == 'b' else region_a_world
        if precomputed_target_world_schedule is not None:
            target_world_at_follow = _extend_target_world_schedule(
                precomputed_target_world_schedule,
                frame_count=int(follow_stage_start) + 1,
            )
            segment_start_world = np.asarray(target_world_at_follow[int(follow_stage_start)], dtype=np.float32).reshape(3)
        else:
            segment_start_world = np.asarray(current_target_anchor_world, dtype=np.float32).reshape(3)
        sampled_target_world_xyz = np.asarray(segment_end_world, dtype=np.float32)
        final_target_translation = np.asarray(segment_end_world - segment_start_world, dtype=np.float32)
        final_target_shift_xy = float(np.linalg.norm(final_target_translation[:2]))
    else:
        sampled_target_world_xyz, final_target_translation, final_target_shift_xy = sample_reference_target(
            current_anchor_world=current_target_anchor_world,
            tar_trans_vec=tar_trans_vec,
            resolved_active_arm=resolved_active_arm,
            config=reference_config,
            rng=np.random.default_rng(_dynamic_target_request_seed(
                ctx,
                source_demo_idx=int(source_demo_idx),
                cycle_idx=int(cycle_idx),
                request_slot=int(request_slot),
                seed_retry_idx=int(seed_retry_idx),
                stream_offset=101,
            )),
        )
    configured_schedule_kind = resolve_schedule_kind(ctx, final_target_translation)
    configured_waypoints = resolve_waypoints(ctx, final_target_translation, configured_schedule_kind)
    is_first_follow_static = bool(int(cycle_idx) == 0 and not realworld_ab_follow_gated)
    effective_follow_anchor_xyz = np.asarray(follow_anchor_xyz, dtype=np.float32).copy()
    source_interact_first_z = float(np.asarray(source_interact_template, dtype=np.float32)[0, 2])
    follow_prestrike_z = float(follow_prestrike_z)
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
        speed_multiplier = _realworld_ab_cycle_speed_multiplier(realworld_ab_layout, int(cycle_idx)) if realworld_ab_follow_gated else 1.0
        expert_move_duration = float(final_target_shift_xy / max(float(reference_block_speed) * max(float(speed_multiplier), 1e-6), 1e-6))
        default_move_frames = max(2, int(np.ceil(expert_move_duration / max(float(capture_frame_sec), 1e-6))) + 1)
        move_frames = int(getattr(ctx, 'dynamic_target_motion_frame_count', default_move_frames) or default_move_frames)
        move_frames = max(move_frames, 2)
        if realworld_ab_follow_gated:
            moving_target_start_translation = np.asarray(segment_start_world - source_anchor, dtype=np.float32)
            moving_target_end_translation = np.asarray(segment_end_world - source_anchor, dtype=np.float32)
        else:
            moving_target_start_translation = np.zeros((3,), dtype=np.float32)
            moving_target_end_translation = np.asarray(final_target_translation, dtype=np.float32)

    follow_move_end = int(follow_stage_start + move_frames - 1)
    motion_plan_follow_update_mode = str(getattr(ctx, 'dynamic_motion_plan_follow_update_mode', 'terminal_only') or 'terminal_only').strip().lower()
    require_post_stop_motion_plan_update = bool(
        str(follow_branch_mode).strip().lower() == 'motion_plan'
        and motion_plan_follow_update_mode == 'multi_update'
    )
    transition_gate = _realworld_ab_transition_gate(ctx) if realworld_ab_follow_gated else ''
    min_follow_frame_count = int(move_frames + (1 if require_post_stop_motion_plan_update else 0))
    if realworld_ab_follow_gated and transition_gate in {'follow_settle', 'follow_settle_or_max', 'gated', 'follow_gated'}:
        # A+/B+ 门控本身就是“已经追随过”的下限；不要再用整段 move_frames 把 interact 推到物块停稳后。
        min_follow_frame_count = 1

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
            'realworld_ab_follow_gated': bool(realworld_ab_follow_gated),
            'target_transition_gate': transition_gate if realworld_ab_follow_gated else None,
            'speed_multiplier': float(speed_multiplier) if 'speed_multiplier' in locals() else 1.0,
            'follow_max_frame_count': int(getattr(ctx, 'dynamic_follow_max_frame_count', 0) or 0),
            'motion_plan_follow_update_mode': str(motion_plan_follow_update_mode),
            'require_post_stop_motion_plan_update': bool(require_post_stop_motion_plan_update),
            'min_follow_frame_count': int(min_follow_frame_count),
            'min_follow_frame_count_semantic': 'ab_plus_gate_only' if int(min_follow_frame_count) == 1 and realworld_ab_follow_gated else 'target_move_frames',
            'first_follow_uses_precomputed_grasp_started_target': bool(precomputed_target_world_schedule is not None),
            'grasp_started_target_motion': bool(precomputed_target_world_schedule is not None),
            'target_motion_start_frame': 0 if precomputed_target_world_schedule is not None else int(follow_stage_start),
            'target_motion_start_stage': 'global_schedule' if precomputed_target_world_schedule is not None else 'follow',
        },
    )
    moving_target_schedule = precomputed_moving_target_schedule if precomputed_moving_target_schedule is not None else dynamic_target_runtime.build_moving_target_schedule(moving_target_spec)
    cycle_follow_spec = follow_spec
    if int(follow_reaction_delay_frames) > 0:
        # BBHD 新延迟已经烙进 target schedule；legacy fallback 不再额外用 FollowEditSpec delay 二次滞后。
        cycle_follow_spec = replace(
            follow_spec,
            reaction_delay=0,
            meta={
                **dict(getattr(follow_spec, 'meta', {}) or {}),
                'target_side_reaction_delay_frames': int(follow_reaction_delay_frames),
                'target_side_reaction_delay_applied': True,
            },
        )

    def _expand_partial_translation_schedule(partial_schedule, *, frame_count: int) -> np.ndarray:
        expanded = np.zeros((int(frame_count), 3), dtype=np.float32)
        start_frame, end_frame = partial_schedule.frame_range
        translation_array = np.asarray(partial_schedule.translation_array(), dtype=np.float32)
        dst_start = min(max(int(start_frame), 0), int(frame_count))
        dst_end = min(max(int(end_frame) + 1, dst_start), int(frame_count))
        if dst_end > dst_start:
            expanded[dst_start:dst_end] = translation_array[:dst_end - dst_start]
        if int(end_frame) + 1 < int(frame_count):
            expanded[int(end_frame) + 1:] = translation_array[-1]
        return expanded.astype(np.float32)

    def _build_follow_window(total_follow_frames: int):
        total_follow_frames = max(int(total_follow_frames), 1)
        full_follow_frame_count = int(follow_stage_start + total_follow_frames)
        if precomputed_target_world_schedule is not None:
            target_world_xyz_schedule_full = _extend_target_world_schedule(
                precomputed_target_world_schedule,
                frame_count=full_follow_frame_count,
            )
            target_translation_schedule_full = np.asarray(target_world_xyz_schedule_full - source_anchor[None, :], dtype=np.float32)
        else:
            target_translation_schedule_full = _expand_partial_translation_schedule(moving_target_schedule, frame_count=full_follow_frame_count)
            target_world_xyz_schedule_full = source_anchor[None, :] + target_translation_schedule_full if realworld_ab_follow_gated else np.asarray(current_target_anchor_world, dtype=np.float32)[None, :] + target_translation_schedule_full
        follow_base_schedule = np.repeat(np.asarray(effective_follow_anchor_xyz, dtype=np.float32)[None, :], total_follow_frames, axis=0)
        follow_target_world_schedule = np.asarray(target_world_xyz_schedule_full[follow_stage_start:follow_stage_start + total_follow_frames], dtype=np.float32)
        follow_ee_target_world_schedule_full = np.asarray(target_world_xyz_schedule_full, dtype=np.float32).copy()
        follow_ee_target_world_schedule_full[:, :2] -= np.asarray(follow_reference_offset_xy, dtype=np.float32)[None, :]
        follow_ee_target_world_schedule_full[:, 2] = float(follow_prestrike_z)

        # FIXME: v1-decouple-fix (2026-05-21): Apply reach guard BEFORE lag offset sampling
        # 对完整轨迹应用reach guard，确保lag decay衰减的是已保护的轨迹
        follow_ee_target_world_schedule_full_guarded, _ = _apply_follow_reach_guard_to_xyz_schedule(
            follow_ee_target_world_schedule_full,
            guard_config=follow_reach_guard_config,
            frame_start=0,  # full schedule是全局帧，从0开始
            schedule_role='follow_ee_target_full_before_lag_sampling',
            apply_near_limit_step_scale=False,
        )

        if int(failure_lag_frames) > 0:
            # failure-teaching V1 只改机械臂追踪视角：前段固定看滞后目标，后段线性衰减到 0，真实物块时间轴不变。
            global_indices = np.arange(
                int(follow_stage_start),
                int(follow_stage_start + total_follow_frames),
                dtype=np.int32,
            )
            front_count = int(np.floor(float(total_follow_frames) * float(failure_lag_front_ratio)))
            front_count = min(max(int(front_count), 0), int(total_follow_frames))
            lag_offsets = np.zeros((int(total_follow_frames),), dtype=np.float32)
            if front_count > 0:
                lag_offsets[:front_count] = float(failure_lag_frames)
            decay_count = int(total_follow_frames) - int(front_count)
            if decay_count > 0:
                lag_offsets[front_count:] = np.linspace(float(failure_lag_frames), 0.0, int(decay_count), dtype=np.float32)
            lag_offsets_int = np.rint(lag_offsets).astype(np.int32)
            source_indices = np.maximum(global_indices - lag_offsets_int, 0)
            follow_ee_target_world_schedule = np.asarray(follow_ee_target_world_schedule_full_guarded[source_indices], dtype=np.float32)
            lag_decay_start_local = int(front_count)
            lag_decay_end_local = int(total_follow_frames - 1)
            lag_decay_start_frame = int(follow_stage_start + lag_decay_start_local)
            lag_decay_end_frame = int(follow_stage_start + lag_decay_end_local)
        elif int(follow_reaction_delay_frames) > 0:
            # 只滞后机械臂看到的 target，不改真实物块时间轴；planner 在延迟后的目标上重新规划。
            global_indices = np.arange(
                int(follow_stage_start),
                int(follow_stage_start + total_follow_frames),
                dtype=np.int32,
            )
            source_indices = np.maximum(global_indices - int(follow_reaction_delay_frames), 0)
            follow_ee_target_world_schedule = np.asarray(follow_ee_target_world_schedule_full[source_indices], dtype=np.float32)
            lag_offsets_int = np.full((int(total_follow_frames),), int(follow_reaction_delay_frames), dtype=np.int32)
            lag_decay_start_local = None
            lag_decay_end_local = None
            lag_decay_start_frame = None
            lag_decay_end_frame = None
        else:
            follow_ee_target_world_schedule = np.asarray(
                follow_ee_target_world_schedule_full[follow_stage_start:follow_stage_start + total_follow_frames],
                dtype=np.float32,
            )
            lag_offsets_int = np.zeros((int(total_follow_frames),), dtype=np.int32)
            lag_decay_start_local = None
            lag_decay_end_local = None
            lag_decay_start_frame = None
            lag_decay_end_frame = None
        # FIXME: v1-decouple-fix (2026-05-21): reach guard is already applied to full schedule before lag sampling
        # No need to apply it again here; target_reach_guard_meta comes from full schedule guard
        target_reach_guard_meta = {'near_limit_guard': {}, 'target_y_trigger_local_indices': []}
        near_limit_target_indices = list(
            dict(target_reach_guard_meta.get('near_limit_guard', {}) or {}).get('trigger_local_indices', [])
            or target_reach_guard_meta.get('target_y_trigger_local_indices', [])
            or []
        )
        follow_result = dynamic_trajectory_edit.apply_follow_edit_to_generated_ee_schedule(
            generated_ee_schedule=follow_base_schedule,
            target_schedule=follow_ee_target_world_schedule,
            follow_spec=cycle_follow_spec,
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
                'follow_reaction_delay_frames': int(follow_reaction_delay_frames),
                'follow_reaction_delay_source': 'global_ab_motion_segment_meta',
                'follow_reaction_delay_application': 'target_schedule_side_before_follow_planning',
                'follow_reaction_delay_segment_meta': dict(cycle_segment_meta),
                'follow_target_anchor_z_offset_m': float(follow_target_anchor_z_offset),
                'source_interact_first_z_m': float(source_interact_first_z),
                'follow_prestrike_z_m': float(follow_prestrike_z),
                'follow_target_z_mode': 'source_interact_first_z_plus_offset',
            },
            mode=follow_branch_mode,
            motion_plan_ctx=ctx,
            motion_plan_target_rpy_schedule=_build_interact_terminal_rpy_schedule(
                active_ee_rpy_schedule,
                interact_start_source_frame_idx=int(interact_start_source_frame_idx),
                frame_count=int(follow_base_schedule.shape[0]),
            ),
            motion_plan_seed_endpose_row=_build_generated_endpose_seed_row(
                generated_endpose_seed_row_builder,
                int(follow_stage_start - 1),
                np.asarray(effective_follow_anchor_xyz, dtype=np.float32),
            ),
            motion_plan_active_arm=resolved_active_arm,
        )
        follow_schedule_with_hover = np.asarray(follow_result.edited_ee_xyz_schedule, dtype=np.float32).copy()
        follow_runtime_meta = dict(getattr(follow_result, 'meta', {}) or {})
        follow_runtime_meta['follow_reaction_delay_frames'] = int(follow_reaction_delay_frames)
        follow_runtime_meta['follow_reaction_delay_source'] = 'global_ab_motion_segment_meta'
        follow_runtime_meta['follow_reaction_delay_application'] = 'target_schedule_side_before_follow_planning'
        follow_runtime_meta['follow_reaction_delay_segment_meta'] = dict(cycle_segment_meta)
        follow_runtime_meta['failure_teaching_v1'] = {
            'enabled': bool(failure_teaching_enabled),
            'lag_frames': int(failure_lag_frames),
            'lag_front_ratio': float(failure_lag_front_ratio),
            'lag_front_fixed_frame_count': int(np.sum(lag_offsets_int == int(failure_lag_frames))) if int(failure_lag_frames) > 0 else 0,
            'lag_decay_start_local': None if lag_decay_start_local is None else int(lag_decay_start_local),
            'lag_decay_end_local': None if lag_decay_end_local is None else int(lag_decay_end_local),
            'lag_decay_start_frame': None if lag_decay_start_frame is None else int(lag_decay_start_frame),
            'lag_decay_end_frame': None if lag_decay_end_frame is None else int(lag_decay_end_frame),
            'lag_offsets_first_half_mean': float(np.mean(lag_offsets_int[:max(1, int(total_follow_frames) // 2)])) if int(total_follow_frames) > 0 else 0.0,
            'lag_offsets_second_half_mean': float(np.mean(lag_offsets_int[max(1, int(total_follow_frames) // 2):])) if int(total_follow_frames) > 1 else 0.0,
            'lag_offsets_head': [int(v) for v in lag_offsets_int[:min(8, int(lag_offsets_int.shape[0]))].tolist()],
            'lag_offsets_tail': [int(v) for v in lag_offsets_int[max(0, int(lag_offsets_int.shape[0]) - 8):].tolist()],
        }
        follow_runtime_meta['follow_spec_reaction_delay_frames_effective'] = int(cycle_follow_spec.reaction_delay)
        follow_runtime_meta['follow_spec_reaction_delay_frames_original'] = int(follow_spec.reaction_delay)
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

        if int(follow_schedule_with_hover.shape[0]) > 0:
            # follow 是敲击前的预备高度：固定到源 interact 首帧 Z + 配置偏移，不能在上一轮输出上累加。
            follow_schedule_with_hover[:, 2] = float(follow_prestrike_z)
            follow_runtime_meta['follow_output_z_mode'] = 'absolute_source_interact_first_z_plus_offset'
            follow_runtime_meta['source_interact_first_z_m'] = float(source_interact_first_z)
            follow_runtime_meta['follow_output_prestrike_z_m'] = float(follow_prestrike_z)
            follow_runtime_meta['follow_output_z_offset_m'] = float(follow_target_anchor_z_offset)
            follow_runtime_meta['follow_output_z_stage'] = 'before_output_delta_limit'

        ee_hold_frame_count = min(max(int(failure_hold_frames), 0), int(follow_schedule_with_hover.shape[0]))
        ee_hold_start_frame = int(follow_stage_start) if int(ee_hold_frame_count) > 0 else None
        ee_hold_end_frame = int(follow_stage_start + ee_hold_frame_count - 1) if int(ee_hold_frame_count) > 0 else None
        if int(ee_hold_frame_count) > 0:
            # V1 hold 只冻结 EE 输出开头几帧；target/object schedule 继续按全局时间轴和 inter-cycle pause 运行。
            follow_schedule_with_hover[:ee_hold_frame_count] = np.asarray(effective_follow_anchor_xyz, dtype=np.float32)[None, :]

        failure_meta = dict(follow_runtime_meta.get('failure_teaching_v1', {}) or {})
        failure_meta.update({
            'hold_frames_requested': int(failure_hold_frames),
            'hold_frames_effective': int(ee_hold_frame_count),
            'ee_hold_start_frame': None if ee_hold_start_frame is None else int(ee_hold_start_frame),
            'ee_hold_end_frame': None if ee_hold_end_frame is None else int(ee_hold_end_frame),
            'ee_follow_hold_applied': bool(int(ee_hold_frame_count) > 0),
            'object_timeline_hold_applied': False,
            'hold_application': 'ee_output_prefix_only_before_output_delta_limit',
        })
        follow_runtime_meta['failure_teaching_v1'] = failure_meta

        follow_schedule_with_hover, output_reach_guard_meta = _apply_follow_reach_guard_to_xyz_schedule(
            follow_schedule_with_hover,
            guard_config=follow_reach_guard_config,
            frame_start=int(follow_stage_start),
            schedule_role='follow_output_before_delta_limit',
            target_y_trigger_local_indices=near_limit_target_indices,
            apply_near_limit_step_scale=True,
        )
        follow_runtime_meta['follow_reach_guard'] = {
            'enabled': bool(follow_reach_guard_config.get('enabled', False)),
            'threshold_source': str(follow_reach_guard_config.get('threshold_source', '')),
            'target_projection': dict(target_reach_guard_meta),
            'output_projection': dict(output_reach_guard_meta),
            'near_limit_guard': dict(output_reach_guard_meta.get('near_limit_guard', {}) or {}),
        }

        max_follow_delta = _resolve_follow_output_max_xyz_delta_per_frame(ctx)
        follow_schedule_with_hover, output_limit_meta = _apply_follow_output_xyz_delta_limit(
            follow_schedule_with_hover,
            max_xyz_delta_per_frame=max_follow_delta,
            anchor_xyz=np.asarray(effective_follow_anchor_xyz, dtype=np.float32),
        )
        follow_runtime_meta['follow_output_xyz_delta_limit'] = output_limit_meta

        target_stop_idx = min(max(int(move_frames) - 1, 0), max(int(follow_target_world_schedule.shape[0]) - 1, 0))
        target_stop_world_xy = np.asarray(follow_target_world_schedule[target_stop_idx, :2], dtype=np.float32)
        destination_region = str(_ab_follow_destination_region(cycle_idx))
        region_margin = float(getattr(ctx, 'dynamic_follow_ab_plus_y_margin', getattr(ctx, 'dynamic_follow_target_region_margin', 0.0)) or 0.0)
        ab_plus_y_split = float(getattr(ctx, 'dynamic_follow_ab_plus_y_split', 0.3) or 0.3)
        settle_local_idx = None
        settle_requires_region_gate = bool(_is_realworld_ab_profile(ctx))
        if settle_requires_region_gate:
            # A+/B+ 只表达“已经追随到目标半场且足够接近”，不要沿用极严命中阈值把 interact 推迟到物块停稳。
            settle_threshold_xy = float(getattr(ctx, 'dynamic_follow_ab_plus_settle_threshold_xy', 0.02) or 0.02)
        else:
            settle_threshold_xy = float(follow_runtime_config.settle_threshold_xy)
        last_xy_error = None
        last_region_arrived = False
        min_xy_error = None
        for local_idx in range(0, int(follow_schedule_with_hover.shape[0])):
            ee_xy = np.asarray(follow_schedule_with_hover[local_idx, :2], dtype=np.float32)
            strike_proxy_xy = np.asarray(ee_xy + np.asarray(follow_reference_offset_xy, dtype=np.float32), dtype=np.float32)
            target_xy = np.asarray(follow_target_world_schedule[min(local_idx, int(follow_target_world_schedule.shape[0]) - 1), :2], dtype=np.float32)
            xy_error = float(np.linalg.norm(strike_proxy_xy - target_xy))
            xy_settled = bool(xy_error <= float(settle_threshold_xy))
            region_arrived = True
            if settle_requires_region_gate:
                region_arrived = _xy_in_ab_plus_halfspace(ctx, target_xy, region_name=destination_region, margin=region_margin)
            min_xy_error = xy_error if min_xy_error is None else min(float(min_xy_error), xy_error)
            last_xy_error = xy_error
            last_region_arrived = bool(region_arrived)
            if xy_settled and region_arrived:
                settle_local_idx = int(local_idx)
                break

        return {
            'target_translation_schedule_full': target_translation_schedule_full,
            'target_world_xyz_schedule_full': target_world_xyz_schedule_full,
            'follow_target_world_schedule': follow_target_world_schedule,
            'follow_ee_target_world_schedule': follow_ee_target_world_schedule,
            'follow_schedule_with_hover': follow_schedule_with_hover,
            'follow_runtime_meta': dict(follow_runtime_meta),
            'hover_frame_range': hover_frame_range,
            'settle_local_idx': settle_local_idx,
            'settle_condition': 'xy_threshold_and_ab_plus_halfspace' if settle_requires_region_gate else 'xy_threshold',
            'settle_destination_region': destination_region if settle_requires_region_gate else None,
            'settle_region_semantic': f'{destination_region.upper()}+ halfspace' if settle_requires_region_gate else None,
            'settle_ab_plus_y_split': float(ab_plus_y_split) if settle_requires_region_gate else None,
            'settle_ab_plus_y_margin': float(region_margin) if settle_requires_region_gate else None,
            'settle_threshold_xy_m': float(settle_threshold_xy),
            'target_stop_world_xy': np.asarray(target_stop_world_xy, dtype=np.float32).tolist(),
            'last_xy_error_m': None if last_xy_error is None else float(last_xy_error),
            'min_xy_error_m': None if min_xy_error is None else float(min_xy_error),
            'last_region_arrived': bool(last_region_arrived),
        }

    initial_follow_frame_count = int(move_frames + follow_runtime_config.post_stop_follow_frames)
    if realworld_ab_follow_gated and transition_gate in {'follow_settle', 'follow_settle_or_max', 'gated', 'follow_gated'}:
        # A+/B+ 门控按短窗逐步扩张，避免第一次规划就把 follow 目标推到完整 A/B 终点。
        initial_follow_frame_count = max(2, min(int(initial_follow_frame_count), int(getattr(ctx, 'dynamic_follow_expand_step_frames', 12) or 12), int(move_frames)))
    configured_max_follow_frame_count = int(getattr(ctx, 'dynamic_follow_max_frame_count', 0) or 0)
    default_max_follow_frame_count = int(initial_follow_frame_count + follow_runtime_config.settle_max_extra_frames)
    # 必须始终保留默认上限；否则 motion-plan fallback 未收敛时会在 setup_dynamic_runtime 内无限扩窗重规划。
    max_follow_frame_count = configured_max_follow_frame_count if configured_max_follow_frame_count > 0 else default_max_follow_frame_count
    max_follow_frame_count = max(int(max_follow_frame_count), int(min_follow_frame_count), 1)
    follow_total_frame_count = min(int(initial_follow_frame_count), int(max_follow_frame_count))
    follow_window = _build_follow_window(follow_total_frame_count)
    settled_by_max_frame_count = False
    first_precomputed_grasp_started_follow = bool(precomputed_target_world_schedule is not None and int(cycle_idx) == 0)
    expansion_step = max(1, int(getattr(ctx, 'dynamic_follow_expand_step_frames', 12) or 12))
    while follow_window['settle_local_idx'] is None and int(follow_total_frame_count) < int(max_follow_frame_count):
        # 物块到达目标区域后先保持不动，直到机械臂也满足 XY 阈值；超出上限则结束当前段，避免反复触发 CuRobo。
        next_follow_frame_count = min(int(follow_total_frame_count + expansion_step), int(max_follow_frame_count))
        if next_follow_frame_count <= int(follow_total_frame_count):
            break
        follow_total_frame_count = int(next_follow_frame_count)
        follow_window = _build_follow_window(follow_total_frame_count)
    if follow_window['settle_local_idx'] is None and int(follow_total_frame_count) >= int(max_follow_frame_count):
        settled_by_max_frame_count = True

    settle_local_idx = follow_window['settle_local_idx']
    if settle_local_idx is None:
        settle_local_idx = int(follow_window['follow_schedule_with_hover'].shape[0]) - 1
    if first_precomputed_grasp_started_follow:
        # 第一段 A->B 已在 grasp 内启动；进入 follow 后只等真实 settle，避免物块先到 B 后还被 move_frames 撑出静止尾巴。
        follow_frame_count = int(settle_local_idx + 1)
        min_follow_frame_count_applied = False
    else:
        follow_frame_count = int(max(settle_local_idx + 1, min_follow_frame_count))
        min_follow_frame_count_applied = True
    follow_frame_count = min(follow_frame_count, int(follow_window['follow_schedule_with_hover'].shape[0]))
    interact_start = int(follow_stage_start + follow_frame_count)
    interact_end = int(interact_start + int(source_interact_template.shape[0]))

    def _target_world_schedule_for_range(start_frame: int, end_frame: int) -> np.ndarray:
        if int(end_frame) <= int(start_frame):
            return np.zeros((0, 3), dtype=np.float32)
        if precomputed_target_world_schedule is not None:
            target_world_full = _extend_target_world_schedule(
                precomputed_target_world_schedule,
                frame_count=int(end_frame),
            )
        else:
            target_translation_full = _expand_partial_translation_schedule(moving_target_schedule, frame_count=int(end_frame))
            if realworld_ab_follow_gated:
                target_world_full = source_anchor[None, :] + target_translation_full
            else:
                target_world_full = np.asarray(current_target_anchor_world, dtype=np.float32)[None, :] + target_translation_full
        return np.asarray(target_world_full[int(start_frame):int(end_frame)], dtype=np.float32)

    interact_target_world_schedule = _target_world_schedule_for_range(interact_start, interact_end)
    cycle_terminal_target_world_xyz = (
        np.asarray(interact_target_world_schedule[-1], dtype=np.float32)
        if int(interact_target_world_schedule.shape[0]) > 0
        else np.asarray(follow_window['follow_target_world_schedule'][follow_frame_count - 1], dtype=np.float32)
    )

    follow_terminal_xyz = np.asarray(follow_window['follow_schedule_with_hover'][follow_frame_count - 1], dtype=np.float32)
    skill2_anchor = np.asarray(source_interact_template[0, :3], dtype=np.float32).copy()
    skill2_anchor[:2] = follow_terminal_xyz[:2]
    interact_schedule = interact_stage.build_target_offset_interact_schedule(source_interact_template, anchor_xyz=skill2_anchor)
    failure_meta_final = dict(dict(follow_window.get('follow_runtime_meta', {}) or {}).get('failure_teaching_v1', {}) or {})

    return {
        'moving_target_schedule': moving_target_schedule,
        'sampled_target_world_xyz': np.asarray(sampled_target_world_xyz, dtype=np.float32),
        'sampled_target_translation_xyz': np.asarray(final_target_translation, dtype=np.float32),
        'expert_move_duration': float(expert_move_duration),
        'move_frames': int(move_frames),
        'follow_frame_count': int(follow_frame_count),
        'follow_schedule': np.asarray(follow_window['follow_schedule_with_hover'][:follow_frame_count], dtype=np.float32),
        'follow_target_world_schedule': np.asarray(follow_window['follow_target_world_schedule'][:follow_frame_count], dtype=np.float32),
        'interact_target_world_schedule': np.asarray(interact_target_world_schedule, dtype=np.float32),
        'cycle_terminal_target_world_xyz': np.asarray(cycle_terminal_target_world_xyz, dtype=np.float32),
        'follow_ee_target_world_schedule': np.asarray(follow_window['follow_ee_target_world_schedule'][:follow_frame_count], dtype=np.float32),
        'hover_frame_range': None if follow_window['hover_frame_range'] is None else tuple(follow_window['hover_frame_range']),
        'follow_hover_height': float(cycle_follow_hover_height),
        'follow_hover_frame_count': int(cycle_follow_hover_frame_count),
        'follow_target_anchor_z_offset_m': float(follow_target_anchor_z_offset),
        'source_interact_first_z_m': float(source_interact_first_z),
        'follow_prestrike_z_m': float(follow_prestrike_z),
        'interact_anchor_mode': 'follow_terminal_xy_source_interact_z',
        'interact_anchor_xyz_m': np.asarray(skill2_anchor, dtype=np.float32).tolist(),
        'interact_anchor_follow_terminal_xyz_m': np.asarray(follow_terminal_xyz, dtype=np.float32).tolist(),
        'first_follow_hover_disabled': bool(is_first_follow_static),
        'first_follow_static_override': bool(is_first_follow_static),
        'interact_schedule': np.asarray(interact_schedule, dtype=np.float32),
        'interact_frame_range': (int(interact_start), int(interact_end)),
        'follow_frame_range': (int(follow_stage_start), int(interact_start)),
        'cycle_total_frames': int(follow_frame_count + int(source_interact_template.shape[0])),
        'follow_runtime_meta': dict(follow_window.get('follow_runtime_meta', {}) or {}),
        'failure_teaching_v1_enabled': bool(failure_teaching_enabled),
        'failure_teaching_v1': dict(failure_meta_final),
        'hold_frames': int(failure_meta_final.get('hold_frames_effective', 0) or 0),
        'ee_hold_frames': int(failure_meta_final.get('hold_frames_effective', 0) or 0),
        'ee_hold_start_frame': failure_meta_final.get('ee_hold_start_frame'),
        'ee_hold_end_frame': failure_meta_final.get('ee_hold_end_frame'),
        'ee_follow_hold_applied': bool(failure_meta_final.get('ee_follow_hold_applied', False)),
        'object_timeline_hold_applied': bool(failure_meta_final.get('object_timeline_hold_applied', False)),
        'decouple_check_passed': bool(not bool(failure_meta_final.get('object_timeline_hold_applied', False))),
        'lag_frames': int(failure_lag_frames),
        'lag_front_ratio': float(failure_lag_front_ratio),
        'lag_decay_start_frame': dict(follow_window.get('follow_runtime_meta', {}) or {}).get('failure_teaching_v1', {}).get('lag_decay_start_frame'),
        'lag_decay_end_frame': dict(follow_window.get('follow_runtime_meta', {}) or {}).get('failure_teaching_v1', {}).get('lag_decay_end_frame'),
        'follow_reaction_delay_frames': int(follow_reaction_delay_frames),
        'follow_reaction_delay_application': 'target_schedule_side_before_follow_planning',
        'follow_reaction_delay_segment_meta': dict(cycle_segment_meta),
        'settle_condition': str(follow_window.get('settle_condition', 'xy_threshold')),
        'settle_destination_region': follow_window.get('settle_destination_region'),
        'settle_region_semantic': follow_window.get('settle_region_semantic'),
        'settle_ab_plus_y_split': follow_window.get('settle_ab_plus_y_split'),
        'settle_ab_plus_y_margin': follow_window.get('settle_ab_plus_y_margin'),
        'settle_threshold_xy_m': follow_window.get('settle_threshold_xy_m'),
        'target_stop_world_xy': follow_window.get('target_stop_world_xy'),
        'settled_by_max_frame_count': bool(settled_by_max_frame_count),
        'follow_max_frame_count': int(max_follow_frame_count),
        'follow_expansion_step_frames': int(expansion_step),
        'settle_local_idx': int(settle_local_idx),
        'min_follow_frame_count': int(min_follow_frame_count),
        'min_follow_frame_count_semantic': 'ab_plus_gate_only' if int(min_follow_frame_count) == 1 and realworld_ab_follow_gated else 'target_move_frames',
        'min_follow_frame_count_applied': bool(min_follow_frame_count_applied),
        'first_follow_uses_precomputed_grasp_started_target': bool(first_precomputed_grasp_started_follow),
        'last_xy_error_m': follow_window.get('last_xy_error_m'),
        'min_xy_error_m': follow_window.get('min_xy_error_m'),
        'last_region_arrived': bool(follow_window.get('last_region_arrived', False)),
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
    current_target_anchor_world = np.asarray(source_target_anchor_world, dtype=np.float32).reshape(3)
    sampled_target_world_xyz, final_target_translation, _ = sample_reference_target(
        current_anchor_world=current_target_anchor_world,
        tar_trans_vec=np.asarray(tar_trans_vec, dtype=np.float32).reshape(3),
        resolved_active_arm=str(resolved_active_arm),
        config=reference_config,
        rng=np.random.default_rng(_dynamic_target_request_seed(
            ctx,
            source_demo_idx=int(source_demo_idx),
            request_slot=int(request_slot),
            seed_retry_idx=int(seed_retry_idx),
            stream_offset=307,
        )),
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
            'source': 'dynamic_runtime_support_target_only',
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
    request_slot = int(request_slot or 0)
    seed_retry_idx = int(seed_retry_idx or 0)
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
    active_ee_rpy_schedule = _source_rpy_schedule_from_parsed_source(parsed_source, frame_count=frame_count)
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
    follow_target_anchor_z_offset = float(getattr(ctx, 'dynamic_follow_target_anchor_z_offset', 0.0) or 0.0)
    source_interact_first_z = float(source_interact_template[0, 2])
    follow_prestrike_z = source_interact_first_z + float(follow_target_anchor_z_offset)

    follow_runtime_config = follow_runtime_config_from_ctx(
        ctx,
        source_interact_template=source_interact_template,
        capture_frame_sec=capture_frame_sec,
        first_skill2_len=int(first_skill2_len),
    )
    follow_spec = follow_runtime_config.follow_spec
    follow_branch_mode = follow_runtime_config.follow_branch_mode
    recover_branch_mode = follow_runtime_config.recover_branch_mode

    realworld_ab_layout = None
    precomputed_first_ab_motion_plan = None
    planned_global_target_frame_count = int(
        grasp_frame_end
        + int(follow_cycle_count) * (
            int(getattr(ctx, 'dynamic_follow_max_frame_count', 0) or 0)
            + int(first_skill2_len)
        )
        + int(source_recover_template.shape[0])
        + 1
    )
    if _realworld_ab_uses_follow_gate(ctx):
        realworld_ab_layout = _sample_realworld_ab_motion_layout(
            ctx,
            source_demo_idx=int(source_demo_idx),
            request_slot=int(request_slot),
            seed_retry_idx=int(seed_retry_idx),
            source_target_anchor_world=np.asarray(source_target_anchor_world, dtype=np.float32),
        )
        initial_target_anchor_world = np.asarray(realworld_ab_layout['region_a_world'], dtype=np.float32).reshape(3)
        precomputed_first_ab_motion_plan = _build_realworld_ab_global_independent_schedule(
            ctx=ctx,
            realworld_ab_layout=realworld_ab_layout,
            reference_block_speed=float(reference_block_speed),
            capture_frame_sec=float(capture_frame_sec),
            frame_count=int(planned_global_target_frame_count),
            first_follow_start_frame=int(grasp_frame_end),
            follow_cycle_count=int(follow_cycle_count),
            interact_frame_count=int(first_skill2_len),
            initial_target_yaw_rad=float(initial_target_yaw_rad),
        )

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
            follow_target_anchor_z_offset=float(follow_target_anchor_z_offset),
            source_interact_template=np.asarray(source_interact_template, dtype=np.float32),
            follow_prestrike_z=float(follow_prestrike_z),
            follow_runtime_config=follow_runtime_config,
            active_ee_rpy_schedule=np.asarray(active_ee_rpy_schedule, dtype=np.float32),
            grasp_frame_end=int(grasp_frame_end),
            interact_start_source_frame_idx=int(first_skill2_start),
            generated_endpose_seed_row_builder=generated_endpose_seed_row_builder,
            realworld_ab_layout=realworld_ab_layout,
            precomputed_target_world_schedule=None if precomputed_first_ab_motion_plan is None else precomputed_first_ab_motion_plan['target_world_xyz_schedule'],
            precomputed_moving_target_schedule=None if precomputed_first_ab_motion_plan is None else precomputed_first_ab_motion_plan['moving_target_schedule'],
        )

    prefix_ee_schedule = np.asarray(generated_ee_xyz_schedule[:grasp_frame_end], dtype=np.float32)
    output_segments = [prefix_ee_schedule]
    if precomputed_first_ab_motion_plan is not None:
        prefix_target_world_schedule = _extend_target_world_schedule(
            precomputed_first_ab_motion_plan['target_world_xyz_schedule'],
            frame_count=int(grasp_frame_end),
        )
        target_world_segments = [prefix_target_world_schedule]
    else:
        target_world_segments = [np.repeat(initial_target_anchor_world[None, :], prefix_ee_schedule.shape[0], axis=0)]
    source_frame_segments = [np.arange(grasp_frame_end, dtype=np.int32)]
    loop_follow_frame_ranges: list[tuple[int, int]] = []
    loop_interact_frame_ranges: list[tuple[int, int]] = []
    hover_frame_ranges: list[tuple[int, int]] = []
    event_triggers: list[dynamic_stage_runtime.EventTriggerRecord] = []
    moving_target_schedules: list[dynamic_target_runtime.MovingTargetSchedule] = []
    moving_target_cycle_summaries: list[dict[str, object]] = []
    follow_ee_target_segments = [np.full((int(prefix_ee_schedule.shape[0]), 3), np.nan, dtype=np.float32)]

    current_target_anchor_world_loop = np.asarray(initial_target_anchor_world, dtype=np.float32).copy()
    current_follow_anchor_xyz = np.asarray(prefix_ee_schedule[-1], dtype=np.float32)
    current_output_frame = int(grasp_frame_end)

    def _target_world_for_final_length(frame_count_needed: int) -> np.ndarray:
        if precomputed_first_ab_motion_plan is None:
            return np.asarray(np.concatenate(target_world_segments, axis=0), dtype=np.float32)
        return _extend_target_world_schedule(
            precomputed_first_ab_motion_plan['target_world_xyz_schedule'],
            frame_count=int(frame_count_needed),
        )

    for cycle_idx in range(int(follow_cycle_count)):
        cycle_result = _build_follow_cycle(
            cycle_idx=int(cycle_idx),
            follow_stage_start_local=int(current_output_frame),
            follow_anchor_xyz_local=current_follow_anchor_xyz,
            current_target_anchor_world_local=current_target_anchor_world_loop,
        )
        moving_target_schedule_local = cycle_result['moving_target_schedule']
        moving_target_schedules.append(moving_target_schedule_local)
        loop_follow_frame_ranges.append(tuple(cycle_result['follow_frame_range']))
        loop_interact_frame_ranges.append(tuple(cycle_result['interact_frame_range']))
        if cycle_result['hover_frame_range'] is not None:
            hover_frame_ranges.append(tuple(cycle_result['hover_frame_range']))

        output_segments.append(np.asarray(cycle_result['follow_schedule'], dtype=np.float32))
        output_segments.append(np.asarray(cycle_result['interact_schedule'], dtype=np.float32))
        target_world_segments.append(np.asarray(cycle_result['follow_target_world_schedule'], dtype=np.float32))
        target_world_segments.append(np.asarray(cycle_result['interact_target_world_schedule'], dtype=np.float32))
        follow_ee_target_segments.append(np.asarray(cycle_result['follow_ee_target_world_schedule'], dtype=np.float32))
        follow_ee_target_segments.append(np.full((int(cycle_result['interact_schedule'].shape[0]), 3), np.nan, dtype=np.float32))
        source_frame_segments.append(np.repeat(np.asarray([grasp_frame_end - 1], dtype=np.int32), int(cycle_result['follow_frame_count'])))
        source_frame_segments.append(np.arange(first_skill2_start, first_skill2_end, dtype=np.int32))

        follow_start_local, follow_end_local = cycle_result['follow_frame_range']
        interact_start_local, interact_end_local = cycle_result['interact_frame_range']
        event_triggers.append(
            dynamic_stage_runtime.EventTriggerRecord(
                name=f'target_motion_start_{int(cycle_idx) + 1}',
                frame_idx=0 if precomputed_first_ab_motion_plan is not None else int(follow_start_local),
                payload={
                    'cycle_idx': int(cycle_idx),
                    'hit_idx': int(cycle_idx + 1),
                    'kind': moving_target_schedule_local.spec.kind,
                    'frame_range': [0 if precomputed_first_ab_motion_plan is not None else int(follow_start_local), int(interact_start_local - 1)],
                    'started_during_grasp': bool(precomputed_first_ab_motion_plan is not None),
                    'target_schedule_stage_coupling': 'global_time_axis' if precomputed_first_ab_motion_plan is not None else 'follow_segment',
                },
            )
        )
        event_triggers.append(
            dynamic_stage_runtime.EventTriggerRecord(
                name=f'follow_delay_end_{int(cycle_idx) + 1}',
                frame_idx=min(int(follow_start_local + int(cycle_result.get('follow_reaction_delay_frames', follow_spec.reaction_delay) or 0)), int(interact_start_local - 1)),
                payload={
                    'cycle_idx': int(cycle_idx),
                    'hit_idx': int(cycle_idx + 1),
                    'reaction_delay_frames': int(cycle_result.get('follow_reaction_delay_frames', follow_spec.reaction_delay) or 0),
                    'follow_spec_reaction_delay_frames': int(follow_spec.reaction_delay),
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
            'first_follow_static_override': bool(cycle_result['first_follow_static_override']),
            'first_follow_hover_disabled': bool(cycle_result['first_follow_hover_disabled']),
            'follow_branch_mode': str(follow_branch_mode),
            'recover_mode': str(recover_branch_mode),
            'follow_runtime_meta': dict(cycle_result.get('follow_runtime_meta', {}) or {}),
            'failure_teaching_v1_enabled': bool(cycle_result.get('failure_teaching_v1_enabled', False)),
            'ee_hold_frames': int(cycle_result.get('ee_hold_frames', cycle_result.get('hold_frames', 0)) or 0),
            'hold_frames': int(cycle_result.get('hold_frames', 0) or 0),
            'ee_hold_start_frame': cycle_result.get('ee_hold_start_frame'),
            'ee_hold_end_frame': cycle_result.get('ee_hold_end_frame'),
            'ee_follow_hold_applied': bool(cycle_result.get('ee_follow_hold_applied', False)),
            'object_timeline_hold_applied': bool(cycle_result.get('object_timeline_hold_applied', False)),
            'decouple_check_passed': bool(cycle_result.get('decouple_check_passed', True)),
            'lag_frames': int(cycle_result.get('lag_frames', 0) or 0),
            'lag_front_ratio': float(cycle_result.get('lag_front_ratio', 0.0) or 0.0),
            'lag_decay_start_frame': cycle_result.get('lag_decay_start_frame'),
            'lag_decay_end_frame': cycle_result.get('lag_decay_end_frame'),
            'follow_reaction_delay_frames': int(cycle_result.get('follow_reaction_delay_frames', 0) or 0),
            'follow_reaction_delay_application': str(cycle_result.get('follow_reaction_delay_application', 'target_schedule_side_before_follow_planning')),
            'follow_reaction_delay_segment_meta': dict(cycle_result.get('follow_reaction_delay_segment_meta', {}) or {}),
            'follow_settle_condition': str(cycle_result.get('settle_condition', 'xy_threshold')),
            'follow_settle_destination_region': cycle_result.get('settle_destination_region'),
            'follow_settle_region_semantic': cycle_result.get('settle_region_semantic'),
            'follow_settle_ab_plus_y_split': cycle_result.get('settle_ab_plus_y_split'),
            'follow_settle_ab_plus_y_margin': cycle_result.get('settle_ab_plus_y_margin'),
            'follow_settle_threshold_xy_m': cycle_result.get('settle_threshold_xy_m'),
            'target_stop_world_xy': cycle_result.get('target_stop_world_xy'),
            'follow_frame_range': [int(follow_start_local), int(interact_start_local - 1)],
            'interact_frame_range': [int(interact_start_local), int(interact_end_local - 1)],
            'hover_frame_range': None if cycle_result['hover_frame_range'] is None else [int(cycle_result['hover_frame_range'][0]), int(cycle_result['hover_frame_range'][1] - 1)],
            'sampled_target_world_xyz': np.asarray(cycle_result['sampled_target_world_xyz'], dtype=np.float32).tolist(),
            'sampled_target_translation_xyz': np.asarray(cycle_result['sampled_target_translation_xyz'], dtype=np.float32).tolist(),
            'move_frames': int(cycle_result['move_frames']),
            'follow_frames': int(cycle_result['follow_frame_count']),
            'expert_move_duration': float(cycle_result['expert_move_duration']),
            'follow_hover_height': float(cycle_result['follow_hover_height']),
            'follow_hover_frame_count': int(cycle_result['follow_hover_frame_count']),
            'follow_target_anchor_z_offset_m': float(cycle_result.get('follow_target_anchor_z_offset_m', 0.0) or 0.0),
            'source_interact_first_z_m': float(cycle_result.get('source_interact_first_z_m', source_interact_first_z)),
            'follow_prestrike_z_m': float(cycle_result.get('follow_prestrike_z_m', follow_prestrike_z)),
            'interact_anchor_mode': str(cycle_result.get('interact_anchor_mode', 'follow_terminal_xy_source_interact_z')),
            'interact_anchor_xyz_m': np.asarray(cycle_result.get('interact_anchor_xyz_m', []), dtype=np.float32).tolist() if cycle_result.get('interact_anchor_xyz_m') is not None else None,
            'interact_anchor_follow_terminal_xyz_m': np.asarray(cycle_result.get('interact_anchor_follow_terminal_xyz_m', []), dtype=np.float32).tolist() if cycle_result.get('interact_anchor_follow_terminal_xyz_m') is not None else None,
            'moving_target_schedule': moving_target_schedule_local.metadata_summary(),
            'settled_by_max_frame_count': bool(cycle_result.get('settled_by_max_frame_count', False)),
            'follow_max_frame_count': int(cycle_result.get('follow_max_frame_count', 0) or 0),
            'settle_local_idx': int(cycle_result.get('settle_local_idx', cycle_result['follow_frame_count'] - 1)),
            'min_follow_frame_count': int(cycle_result.get('min_follow_frame_count', 0) or 0),
            'min_follow_frame_count_semantic': cycle_result.get('min_follow_frame_count_semantic'),
            'min_follow_frame_count_applied': bool(cycle_result.get('min_follow_frame_count_applied', True)),
            'first_follow_uses_precomputed_grasp_started_target': bool(cycle_result.get('first_follow_uses_precomputed_grasp_started_target', False)),
            'last_xy_error_m': cycle_result.get('last_xy_error_m'),
            'min_xy_error_m': cycle_result.get('min_xy_error_m'),
            'last_region_arrived': bool(cycle_result.get('last_region_arrived', False)),
        })

        current_target_anchor_world_loop = np.asarray(cycle_result['cycle_terminal_target_world_xyz'], dtype=np.float32)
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
    output_frame_count = int(output_ee_schedule.shape[0])
    follow_ee_target_world_schedule = np.asarray(np.concatenate(follow_ee_target_segments, axis=0), dtype=np.float32)
    target_world_xyz_schedule = _target_world_for_final_length(int(output_frame_count))
    global_ab_schedule_meta = dict(precomputed_first_ab_motion_plan.get('meta', {}) or {}) if precomputed_first_ab_motion_plan is not None else {}
    if realworld_ab_layout is not None and precomputed_first_ab_motion_plan is not None:
        target_world_xyz_schedule, global_ab_schedule_meta = _retime_realworld_ab_global_schedule_for_inter_cycle_pause(
            precomputed_first_ab_motion_plan['target_world_xyz_schedule'],
            global_ab_schedule_meta=global_ab_schedule_meta,
            loop_follow_frame_ranges=tuple(loop_follow_frame_ranges),
            loop_interact_frame_ranges=tuple(loop_interact_frame_ranges),
            output_frame_count=int(output_frame_count),
        )
    target_translation_schedule = np.asarray(target_world_xyz_schedule - source_target_anchor_world[None, :], dtype=np.float32)
    segment_by_idx = {
        int(item.get('segment_idx', idx)): dict(item or {})
        for idx, item in enumerate(list(global_ab_schedule_meta.get('global_motion_segment_meta', []) or []))
        if isinstance(item, dict)
    }
    for summary in moving_target_cycle_summaries:
        cycle_idx = int(summary.get('cycle_idx', -1))
        segment_meta = dict(segment_by_idx.get(cycle_idx, {}) or {})
        failure_meta = dict(dict(summary.get('follow_runtime_meta', {}) or {}).get('failure_teaching_v1', {}) or {})
        previous_interact_end_frame = segment_meta.get('inter_cycle_pause_previous_interact_end_frame')
        next_follow_start_frame = segment_meta.get('inter_cycle_pause_next_follow_start_frame')
        next_object_motion_start_frame = None
        frame_range = segment_meta.get('frame_range')
        if isinstance(frame_range, (list, tuple)) and len(frame_range) >= 1:
            next_object_motion_start_frame = int(frame_range[0])
        decouple_check_passed = bool(
            not bool(failure_meta.get('object_timeline_hold_applied', segment_meta.get('object_timeline_hold_applied', False)))
        )
        if previous_interact_end_frame is not None and next_follow_start_frame is not None and next_object_motion_start_frame is not None:
            decouple_check_passed = bool(
                decouple_check_passed
                and int(next_object_motion_start_frame) > int(previous_interact_end_frame)
                and int(next_object_motion_start_frame) > int(next_follow_start_frame)
            )
        summary.update({
            'ee_hold_frames': int(failure_meta.get('hold_frames_effective', summary.get('ee_hold_frames', 0)) or 0),
            'hold_frames': int(failure_meta.get('hold_frames_effective', summary.get('hold_frames', 0)) or 0),
            'ee_hold_start_frame': failure_meta.get('ee_hold_start_frame'),
            'ee_hold_end_frame': failure_meta.get('ee_hold_end_frame'),
            'ee_follow_hold_applied': bool(failure_meta.get('ee_follow_hold_applied', False)),
            'object_timeline_hold_applied': bool(failure_meta.get('object_timeline_hold_applied', segment_meta.get('object_timeline_hold_applied', False))),
            'object_timeline_pause_source': str(segment_meta.get('object_timeline_pause_source', 'inter_cycle_pause_only' if realworld_ab_layout is not None else 'none')),
            'previous_interact_end_frame': None if previous_interact_end_frame is None else int(previous_interact_end_frame),
            'next_follow_start_frame': None if next_follow_start_frame is None else int(next_follow_start_frame),
            'next_object_motion_start_frame': None if next_object_motion_start_frame is None else int(next_object_motion_start_frame),
            'decouple_check_passed': bool(decouple_check_passed),
        })
    target_rotation_schedule = (
        _extend_target_rotation_schedule(precomputed_first_ab_motion_plan['target_rotation_schedule'], frame_count=int(output_frame_count))
        if precomputed_first_ab_motion_plan is not None and precomputed_first_ab_motion_plan.get('target_rotation_schedule') is not None
        else _target_rotation_schedule_for_frames(output_frame_count, float(initial_target_yaw_rad))
    )
    source_frame_schedule = np.asarray(np.concatenate(source_frame_segments, axis=0), dtype=np.int32)
    planner_rpy_schedule = _build_source_mapped_rpy_schedule(active_ee_rpy_schedule, source_frame_schedule)
    for follow_range, interact_range in zip(loop_follow_frame_ranges, loop_interact_frame_ranges):
        follow_start, follow_end = int(follow_range[0]), int(follow_range[1])
        interact_start, interact_end = int(interact_range[0]), int(interact_range[1])
        if follow_end > follow_start:
            planner_rpy_schedule[follow_start:follow_end] = _build_interact_terminal_rpy_schedule(
                active_ee_rpy_schedule,
                interact_start_source_frame_idx=int(first_skill2_start),
                frame_count=int(follow_end - follow_start),
            )
        if interact_end > interact_start:
            planner_rpy_schedule[interact_start:interact_end] = _build_source_mapped_rpy_schedule(
                active_ee_rpy_schedule,
                np.arange(int(first_skill2_start), int(first_skill2_start) + int(interact_end - interact_start), dtype=np.int32),
            )
    planner_rpy_meta = _summarize_follow_interact_planner_rpy(
        planner_rpy_schedule,
        tuple(loop_follow_frame_ranges),
        tuple(loop_interact_frame_ranges),
    )
    aplus_yaw_patch_meta: dict[str, Any] = bbhd_aplus_yaw_patch.disabled_meta(ctx, reason='preset_switch_off')
    patched_ee_rpy_schedule: np.ndarray | None = None
    patched_ee_rotation_schedule: np.ndarray | None = None
    output_frame_count = int(output_ee_schedule.shape[0])
    if realworld_ab_layout is not None:
        # 最终写盘 schedule 需要保留全局 A/B 轨迹的随机扰动与转向停顿参数；
        # per-cycle schedule summary 只描述 follow/interact 读表窗口，不能替代全局 schedule meta。
        realworld_meta = dict(global_ab_schedule_meta)
        realworld_meta.update({
            'motion_profile': 'realworld_ab_independent',
            'motion_sequence': 'A->B->A->B',
            'global_motion_segment_meta': list(global_ab_schedule_meta.get('global_motion_segment_meta', []) or []),
            'inter_cycle_target_pause': dict(global_ab_schedule_meta.get('inter_cycle_target_pause', {}) or {}),
            'inter_cycle_target_pause_enabled': bool(global_ab_schedule_meta.get('inter_cycle_target_pause_enabled', False)),
            'inter_cycle_target_pause_semantic': global_ab_schedule_meta.get('inter_cycle_target_pause_semantic'),
            'inter_cycle_target_pause_application': global_ab_schedule_meta.get('inter_cycle_target_pause_application'),
            'inter_cycle_target_pause_replans_follow': bool(global_ab_schedule_meta.get('inter_cycle_target_pause_replans_follow', False)),
            'inter_cycle_target_pause_applied_segments': list(global_ab_schedule_meta.get('inter_cycle_target_pause_applied_segments', []) or []),
            'inter_cycle_target_pause_all_constraints_satisfied': bool(global_ab_schedule_meta.get('inter_cycle_target_pause_all_constraints_satisfied', False)),
            'request_slot': int(request_slot),
            'seed_retry_idx': int(seed_retry_idx),
            'transition_gate': _realworld_ab_transition_gate(ctx),
            'follow_max_frame_count': int(getattr(ctx, 'dynamic_follow_max_frame_count', 0) or 0),
            'sampled_region_a_world_xyz': np.asarray(realworld_ab_layout['region_a_world'], dtype=np.float32).tolist(),
            'sampled_region_b_world_xyz': np.asarray(realworld_ab_layout['region_b_world'], dtype=np.float32).tolist(),
            'ab_speed_multiplier': float(realworld_ab_layout.get('ab_speed_multiplier', 1.0)),
            'ba_speed_multiplier': float(realworld_ab_layout.get('ba_speed_multiplier', 1.0)),
            'final_ab_speed_multiplier': float(realworld_ab_layout.get('final_ab_speed_multiplier', realworld_ab_layout.get('ab_speed_multiplier', 1.0))),
            'first_ab_speed_multiplier_range': None if realworld_ab_layout.get('first_ab_speed_multiplier_range') is None else [float(realworld_ab_layout['first_ab_speed_multiplier_range'][0]), float(realworld_ab_layout['first_ab_speed_multiplier_range'][1])],
            'ab_speed_multiplier_range': None if realworld_ab_layout.get('ab_speed_multiplier_range') is None else [float(realworld_ab_layout['ab_speed_multiplier_range'][0]), float(realworld_ab_layout['ab_speed_multiplier_range'][1])],
            'ba_speed_multiplier_range': None if realworld_ab_layout.get('ba_speed_multiplier_range') is None else [float(realworld_ab_layout['ba_speed_multiplier_range'][0]), float(realworld_ab_layout['ba_speed_multiplier_range'][1])],
            'target_motion_start_frame': None if precomputed_first_ab_motion_plan is None else int(precomputed_first_ab_motion_plan.get('initial_hold_frames', 0)),
            'target_motion_start_stage': 'global_schedule' if precomputed_first_ab_motion_plan is not None else None,
            'target_initial_hold_frames': None if precomputed_first_ab_motion_plan is None else int(precomputed_first_ab_motion_plan.get('initial_hold_frames', 0)),
            'target_configured_initial_hold_frames': None if precomputed_first_ab_motion_plan is None else int(precomputed_first_ab_motion_plan.get('configured_initial_hold_frames', 0)),
            'target_auto_hold_frames_for_ab_plus_gate': None if precomputed_first_ab_motion_plan is None else int(precomputed_first_ab_motion_plan.get('auto_hold_frames_for_ab_plus_gate', 0)),
            'target_ab_plus_split_local_frame': None if precomputed_first_ab_motion_plan is None else int(precomputed_first_ab_motion_plan.get('ab_plus_split_local_frame', 0)),
            'target_ab_plus_y_split': None if precomputed_first_ab_motion_plan is None else float(precomputed_first_ab_motion_plan.get('ab_plus_y_split', 0.0) or 0.0),
            'grasp_started_target_motion': bool(precomputed_first_ab_motion_plan is not None),
            'first_ab_motion_global_move_frames': None if precomputed_first_ab_motion_plan is None else int(precomputed_first_ab_motion_plan['move_frames']),
        })
        realworld_spec = dynamic_target_runtime.MovingTargetScheduleSpec.from_inputs(
            kind='realworld_ab_independent_global',
            start_frame=0,
            end_frame=max(int(output_frame_count) - 1, 0),
            start_translation=np.asarray(target_translation_schedule[0], dtype=np.float32),
            end_translation=np.asarray(target_translation_schedule[-1], dtype=np.float32),
            waypoints=[],
            jitter_scale=0.0,
            seed=_dynamic_target_request_seed(
                ctx,
                source_demo_idx=int(source_demo_idx),
                request_slot=int(request_slot),
                seed_retry_idx=int(seed_retry_idx),
                stream_offset=701,
            ),
            meta=realworld_meta,
        )
        realworld_poses = tuple(
            dynamic_target_runtime.MovingTargetPose(
                frame_idx=int(frame_idx),
                translation=np.asarray(target_translation_schedule[int(frame_idx)], dtype=np.float32),
                rotation=None,
                meta={'schedule_kind': 'realworld_ab_independent_global'},
            )
            for frame_idx in range(int(output_frame_count))
        )
        realworld_schedule = dynamic_target_runtime.MovingTargetSchedule(spec=realworld_spec, poses=realworld_poses)
        moving_target_schedules = [realworld_schedule, *list(moving_target_schedules)]
    follow_target_replan_meta: dict[str, Any] = {
        'enabled': False,
        'reason': 'target_schedule_is_independent_global_time_axis' if realworld_ab_layout is not None else 'target_motion_coupled_to_original_follow',
    }
    interact_reanchor_meta: dict[str, Any] = {
        'enabled': False,
        'reason': 'target_schedule_is_independent_global_time_axis' if realworld_ab_layout is not None else 'target_motion_coupled_to_original_follow',
    }

    independent_target_motion_plan = None if realworld_ab_layout is not None else build_realworld_ab_target_motion_plan(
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
        (
            output_ee_schedule,
            follow_ee_target_world_schedule,
            planner_rpy_schedule,
            follow_target_replan_meta,
            interact_reanchor_meta,
            interact_motion_compensation_meta,
        ) = _rebuild_independent_follow_interact_sequence_from_boundaries(
            output_ee_schedule,
            target_world_xyz_schedule,
            tuple(loop_follow_frame_ranges),
            tuple(loop_interact_frame_ranges),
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
            interact_start_source_frame_idx=int(first_skill2_start),
            source_interact_template=np.asarray(source_interact_template, dtype=np.float32),
            source_target_anchor_world=np.asarray(source_target_anchor_world, dtype=np.float32),
            source_target_anchor_meta=dict(source_target_anchor_meta),
            strike_align_mode=str(getattr(ctx, 'dynamic_interact_strike_align_mode', '') or ''),
            strike_hit_frame_mode=str(getattr(ctx, 'dynamic_interact_hit_frame_mode', 'min_ee_z') or 'min_ee_z'),
            strike_xy_bias=getattr(ctx, 'dynamic_interact_strike_xy_bias', None),
            strike_z_offset=float(getattr(ctx, 'dynamic_interact_strike_z_offset', 0.0) or 0.0),
            strike_z_offset_window=int(getattr(ctx, 'dynamic_interact_strike_z_offset_window', 0) or 0),
        )
        planner_rpy_schedule = np.asarray(planner_rpy_schedule, dtype=np.float32)
    else:
        output_ee_schedule, interact_motion_compensation_meta = apply_interact_target_motion_compensation(
            output_ee_schedule,
            target_world_xyz_schedule,
            tuple(loop_interact_frame_ranges),
            follow_frame_ranges=tuple(loop_follow_frame_ranges),
            source_interact_template=np.asarray(source_interact_template, dtype=np.float32),
            source_target_anchor_world=np.asarray(source_target_anchor_world, dtype=np.float32),
            source_target_anchor_meta=dict(source_target_anchor_meta),
            strike_align_mode=str(getattr(ctx, 'dynamic_interact_strike_align_mode', '') or ''),
            strike_hit_frame_mode=str(getattr(ctx, 'dynamic_interact_hit_frame_mode', 'min_ee_z') or 'min_ee_z'),
            strike_hit_source_frame_start=int(first_skill2_start),
            strike_xy_bias=getattr(ctx, 'dynamic_interact_strike_xy_bias', None),
            strike_z_offset=float(getattr(ctx, 'dynamic_interact_strike_z_offset', 0.0) or 0.0),
            strike_z_offset_window=int(getattr(ctx, 'dynamic_interact_strike_z_offset_window', 0) or 0),
            carry_forward_between_ranges=True,
        )
        follow_target_replan_meta.setdefault('follow_interact_planner_rpy', dict(planner_rpy_meta))
        boundary_smoothing_meta: dict[str, Any] = {
            'enabled': False,
            'mode': 'mutable_follow_recover_only_interact_frozen',
            'bridge_frames': int(getattr(ctx, 'dynamic_follow_recover_boundary_smooth_frames', 6) or 6),
            'max_boundary_delta_l2_before_m': 0.0,
            'max_boundary_delta_l2_after_m': 0.0,
            'records': [],
        }
        paired_ranges = []
        for follow_range, interact_range in zip(tuple(loop_follow_frame_ranges or ()), tuple(loop_interact_frame_ranges or ())):
            follow_start, follow_end = int(follow_range[0]), int(follow_range[1])
            interact_start, interact_end = int(interact_range[0]), int(interact_range[1])
            if follow_end > follow_start and interact_end > interact_start:
                paired_ranges.append((follow_start, follow_end, interact_start, interact_end))
        for follow_start, follow_end, interact_start, _ in sorted(paired_ranges, key=lambda item: (item[0], item[2])):
            if any(int(prev_interact_end) == int(follow_start) for _, _, _, prev_interact_end in paired_ranges):
                smooth_meta = _smooth_mutable_segment_head_to_previous(
                    output_ee_schedule,
                    int(follow_start),
                    int(follow_end),
                    bridge_frames=int(boundary_smoothing_meta['bridge_frames']),
                    label='interact_to_follow_after_compensation',
                )
                if smooth_meta is not None:
                    boundary_smoothing_meta['enabled'] = True
                    boundary_smoothing_meta['records'].append(smooth_meta)
                    boundary_smoothing_meta['max_boundary_delta_l2_before_m'] = max(
                        float(boundary_smoothing_meta['max_boundary_delta_l2_before_m']),
                        float(smooth_meta.get('boundary_delta_l2_before_m', 0.0) or 0.0),
                    )
                    boundary_smoothing_meta['max_boundary_delta_l2_after_m'] = max(
                        float(boundary_smoothing_meta['max_boundary_delta_l2_after_m']),
                        float(smooth_meta.get('boundary_delta_l2_after_m', 0.0) or 0.0),
                    )
            smooth_meta = _smooth_mutable_segment_tail_to_next(
                output_ee_schedule,
                int(follow_start),
                int(follow_end),
                int(interact_start),
                bridge_frames=int(boundary_smoothing_meta['bridge_frames']),
                label='follow_to_interact',
            )
            if smooth_meta is not None:
                boundary_smoothing_meta['enabled'] = True
                boundary_smoothing_meta['records'].append(smooth_meta)
                boundary_smoothing_meta['max_boundary_delta_l2_before_m'] = max(
                    float(boundary_smoothing_meta['max_boundary_delta_l2_before_m']),
                    float(smooth_meta.get('boundary_delta_l2_before_m', 0.0) or 0.0),
                )
                boundary_smoothing_meta['max_boundary_delta_l2_after_m'] = max(
                    float(boundary_smoothing_meta['max_boundary_delta_l2_after_m']),
                    float(smooth_meta.get('boundary_delta_l2_after_m', 0.0) or 0.0),
                )
        follow_target_replan_meta['boundary_smoothing'] = dict(boundary_smoothing_meta)

    patched_output_ee_schedule, patched_ee_rpy_schedule, aplus_yaw_patch_meta = _apply_aplus_yaw_patch_to_rpy_schedule(
        ctx=ctx,
        output_ee_schedule=np.asarray(output_ee_schedule, dtype=np.float32),
        target_world_xyz_schedule=np.asarray(target_world_xyz_schedule, dtype=np.float32),
        planner_rpy_schedule=np.asarray(planner_rpy_schedule, dtype=np.float32),
        active_ee_rpy_schedule=np.asarray(active_ee_rpy_schedule, dtype=np.float32),
        loop_follow_frame_ranges=tuple(loop_follow_frame_ranges),
        loop_interact_frame_ranges=tuple(loop_interact_frame_ranges),
        source_ee_xyz_schedule=np.asarray(parsed_source.source_ee_xyz_schedule, dtype=np.float32),
        source_target_anchor_world=np.asarray(source_target_anchor_world, dtype=np.float32),
        resolved_active_arm=str(resolved_active_arm),
        interact_start_source_frame_idx=int(first_skill2_start),
    )
    if bool(aplus_yaw_patch_meta.get('aplus_yaw_patch_applied', False)):
        output_ee_schedule = np.asarray(patched_output_ee_schedule, dtype=np.float32)
        planner_rpy_schedule = np.asarray(patched_ee_rpy_schedule, dtype=np.float32)
        patched_ee_rotation_schedule = _rpy_schedule_to_rotation_schedule(planner_rpy_schedule)
        planner_rpy_meta = _summarize_follow_interact_planner_rpy(
            planner_rpy_schedule,
            tuple(loop_follow_frame_ranges),
            tuple(loop_interact_frame_ranges),
        )
    else:
        patched_ee_rpy_schedule = None
        patched_ee_rotation_schedule = None

    interact_motion_compensation_meta['aplus_yaw_patch'] = dict(aplus_yaw_patch_meta)
    follow_target_replan_meta['aplus_yaw_patch'] = dict(aplus_yaw_patch_meta)
    interact_motion_compensation_meta['recover_replanned_from_compensated_interact_anchor'] = False

    try:
        follow_ee_target_world_schedule = np.asarray(follow_ee_target_world_schedule, dtype=np.float32)
    except Exception:
        follow_ee_target_world_schedule = np.full((output_frame_count, 3), np.nan, dtype=np.float32)
    if int(follow_ee_target_world_schedule.shape[0]) != int(output_frame_count):
        resized_follow_target = np.full((output_frame_count, 3), np.nan, dtype=np.float32)
        copy_len = min(int(output_frame_count), int(follow_ee_target_world_schedule.shape[0]))
        if copy_len > 0:
            resized_follow_target[:copy_len] = follow_ee_target_world_schedule[:copy_len]
        follow_ee_target_world_schedule = resized_follow_target

    attachment_state_schedule = dynamic_trajectory_edit.build_attachment_state_schedule(
        total_frames=output_frame_count,
        hover_frame_ranges=tuple((int(start), int(end - 1)) for start, end in hover_frame_ranges),
        recover_frame_range=None,
        attached_frame_range=(int(object_attach_start_frame), output_frame_count - 1),
        meta={
            'source_demo_idx': int(source_demo_idx),
            'request_slot': int(request_slot),
            'seed_retry_idx': int(seed_retry_idx),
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
            'target_motion_profile': 'realworld_ab_independent' if realworld_ab_layout is not None else ('realworld_ab_independent' if independent_target_motion_plan is not None else 'follow_coupled_reference'),
            'target_motion_decoupled_from_robot': bool(independent_target_motion_plan is not None or realworld_ab_layout is not None),
            'target_schedule_stage_coupling': 'global_time_axis_not_follow_interact_segments' if realworld_ab_layout is not None else None,
            'target_does_not_stop_at_ab_plus': True if realworld_ab_layout is not None else None,
            'loop_follow_frame_ranges': [[int(s), int(e - 1)] for s, e in loop_follow_frame_ranges],
            'loop_interact_frame_ranges': [[int(s), int(e - 1)] for s, e in loop_interact_frame_ranges],
            'follow_branch_mode': str(follow_branch_mode),
            'recover_mode': str(recover_branch_mode),
            'hover_frame_ranges': [[int(s), int(e - 1)] for s, e in hover_frame_ranges],
            'recover_frame_range': [int(final_recover_start), int(final_recover_end)],
            'recover_bridge_frame_count': 0,
            'recover_replay_start_frame': int(final_recover_start),
            'recover_plan_meta': dict(recover_removed_meta),
            'interact_target_motion_compensation': dict(interact_motion_compensation_meta),
            'aplus_yaw_patch': dict(aplus_yaw_patch_meta),
            'interact_reanchor_to_follow_terminal': dict(interact_reanchor_meta),
            'follow_target_replan': dict(follow_target_replan_meta),
            'follow_interact_planner_rpy': dict(planner_rpy_meta),
            'target_transition_gate': _realworld_ab_transition_gate(ctx) if realworld_ab_layout is not None else None,
            'follow_max_frame_count': int(getattr(ctx, 'dynamic_follow_max_frame_count', 0) or 0),
            'target_motion_start_frame': None if precomputed_first_ab_motion_plan is None else int(precomputed_first_ab_motion_plan.get('initial_hold_frames', 0)),
            'target_motion_start_stage': 'global_schedule' if precomputed_first_ab_motion_plan is not None else None,
            'target_initial_hold_frames': None if precomputed_first_ab_motion_plan is None else int(precomputed_first_ab_motion_plan.get('initial_hold_frames', 0)),
            'target_configured_initial_hold_frames': None if precomputed_first_ab_motion_plan is None else int(precomputed_first_ab_motion_plan.get('configured_initial_hold_frames', 0)),
            'target_auto_hold_frames_for_ab_plus_gate': None if precomputed_first_ab_motion_plan is None else int(precomputed_first_ab_motion_plan.get('auto_hold_frames_for_ab_plus_gate', 0)),
            'target_ab_plus_split_local_frame': None if precomputed_first_ab_motion_plan is None else int(precomputed_first_ab_motion_plan.get('ab_plus_split_local_frame', 0)),
            'target_ab_plus_y_split': None if precomputed_first_ab_motion_plan is None else float(precomputed_first_ab_motion_plan.get('ab_plus_y_split', 0.0) or 0.0),
            'grasp_started_target_motion': bool(precomputed_first_ab_motion_plan is not None),
            'first_ab_motion_global_move_frames': None if precomputed_first_ab_motion_plan is None else int(precomputed_first_ab_motion_plan['move_frames']),
            'global_ab_schedule_meta': dict(global_ab_schedule_meta),
            'inter_cycle_target_pause': dict(global_ab_schedule_meta.get('inter_cycle_target_pause', {}) or {}),
            'inter_cycle_target_pause_enabled': bool(global_ab_schedule_meta.get('inter_cycle_target_pause_enabled', False)),
            'inter_cycle_target_pause_semantic': global_ab_schedule_meta.get('inter_cycle_target_pause_semantic'),
            'inter_cycle_target_pause_application': global_ab_schedule_meta.get('inter_cycle_target_pause_application'),
            'inter_cycle_target_pause_replans_follow': bool(global_ab_schedule_meta.get('inter_cycle_target_pause_replans_follow', False)),
            'inter_cycle_target_pause_applied_segments': list(global_ab_schedule_meta.get('inter_cycle_target_pause_applied_segments', []) or []),
            'inter_cycle_target_pause_all_constraints_satisfied': bool(global_ab_schedule_meta.get('inter_cycle_target_pause_all_constraints_satisfied', False)),
            'source_target_anchor_meta': dict(source_target_anchor_meta),
            'realworld_ab_motion_layout': None if realworld_ab_layout is None else {
                'region_a_world_xyz': np.asarray(realworld_ab_layout['region_a_world'], dtype=np.float32).tolist(),
                'region_b_world_xyz': np.asarray(realworld_ab_layout['region_b_world'], dtype=np.float32).tolist(),
                'ab_speed_multiplier': float(realworld_ab_layout.get('ab_speed_multiplier', 1.0)),
                'ba_speed_multiplier': float(realworld_ab_layout.get('ba_speed_multiplier', 1.0)),
                'final_ab_speed_multiplier': float(realworld_ab_layout.get('final_ab_speed_multiplier', realworld_ab_layout.get('ab_speed_multiplier', 1.0))),
                'first_ab_speed_multiplier_range': None if realworld_ab_layout.get('first_ab_speed_multiplier_range') is None else [float(realworld_ab_layout['first_ab_speed_multiplier_range'][0]), float(realworld_ab_layout['first_ab_speed_multiplier_range'][1])],
                'endpoint_sampling_mode': str(realworld_ab_layout.get('endpoint_sampling_mode', 'independent')),
                'sampled_delta_xy': np.asarray(realworld_ab_layout.get('sampled_delta_xy', np.asarray(realworld_ab_layout['region_b_world'], dtype=np.float32)[:2] - np.asarray(realworld_ab_layout['region_a_world'], dtype=np.float32)[:2]), dtype=np.float32).tolist(),
                'unclipped_region_b_xy': np.asarray(realworld_ab_layout.get('unclipped_region_b_xy', np.asarray(realworld_ab_layout['region_b_world'], dtype=np.float32)[:2]), dtype=np.float32).tolist(),
                'delta_component': str(realworld_ab_layout.get('delta_component', 'independent')),
                'delta_left_bias_probability': float(realworld_ab_layout.get('delta_left_bias_probability', 0.0) or 0.0),
                'endpoint_sampling_boundary_policy': str(realworld_ab_layout.get('endpoint_sampling_boundary_policy', 'independent_b_region_sample')),
                'feasible_delta_x_range': realworld_ab_layout.get('feasible_delta_x_range'),
                'feasible_delta_y_range': realworld_ab_layout.get('feasible_delta_y_range'),
                'configured_delta_x_range': realworld_ab_layout.get('configured_delta_x_range'),
                'configured_delta_y_range': realworld_ab_layout.get('configured_delta_y_range'),
                'endpoint_sampling_preferred_delta_component': realworld_ab_layout.get('endpoint_sampling_preferred_delta_component'),
                'endpoint_sampling_retry_count': int(realworld_ab_layout.get('endpoint_sampling_retry_count', 0) or 0),
                'endpoint_sampling_fallback_applied': bool(realworld_ab_layout.get('endpoint_sampling_fallback_applied', False)),
                'endpoint_sampling_fallback_reason': str(realworld_ab_layout.get('endpoint_sampling_fallback_reason', '')),
                'endpoint_clipping_applied': bool(realworld_ab_layout.get('endpoint_clipping_applied', False)),
            },
            'follow_reference_offset_xy': np.asarray(follow_reference_offset_xy, dtype=np.float32).tolist(),
            'follow_target_anchor_z_offset_m': float(follow_target_anchor_z_offset),
            'source_interact_first_z_m': float(source_interact_first_z),
            'follow_prestrike_z_m': float(follow_prestrike_z),
            'follow_target_z_mode': 'source_interact_first_z_plus_offset',
            'interact_anchor_mode': 'follow_terminal_xy_source_interact_z',
            'follow_reference_source_target_anchor_world_xy': np.asarray(source_target_anchor_world[:2], dtype=np.float32).tolist(),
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
            'aplus_yaw_patch': dict(aplus_yaw_patch_meta),
            'interact_reanchor_to_follow_terminal': dict(interact_reanchor_meta),
            'follow_target_replan': dict(follow_target_replan_meta),
            'follow_cycle_count': int(follow_cycle_count),
            'source_interact_first_z_m': float(source_interact_first_z),
            'follow_prestrike_z_m': float(follow_prestrike_z),
            'follow_target_z_mode': 'source_interact_first_z_plus_offset',
            'interact_anchor_mode': 'follow_terminal_xy_source_interact_z',
            'source_target_anchor_meta': dict(source_target_anchor_meta),
            'global_ab_schedule_meta': dict(global_ab_schedule_meta),
            'inter_cycle_target_pause': dict(global_ab_schedule_meta.get('inter_cycle_target_pause', {}) or {}),
            'inter_cycle_target_pause_enabled': bool(global_ab_schedule_meta.get('inter_cycle_target_pause_enabled', False)),
            'inter_cycle_target_pause_semantic': global_ab_schedule_meta.get('inter_cycle_target_pause_semantic'),
            'inter_cycle_target_pause_application': global_ab_schedule_meta.get('inter_cycle_target_pause_application'),
            'inter_cycle_target_pause_replans_follow': bool(global_ab_schedule_meta.get('inter_cycle_target_pause_replans_follow', False)),
            'inter_cycle_target_pause_applied_segments': list(global_ab_schedule_meta.get('inter_cycle_target_pause_applied_segments', []) or []),
            'inter_cycle_target_pause_all_constraints_satisfied': bool(global_ab_schedule_meta.get('inter_cycle_target_pause_all_constraints_satisfied', False)),
        },
    )

    async_scene_spec = stage_scene_runtime.AsynchronousSceneEditSpec(
        target_schedule=target_translation_schedule,
        tool_schedule=robot_translation_schedule,
        robot_schedule=robot_translation_schedule,
        attachment_state_schedule=trajectory_result.attachment_state_schedule,
        meta={
            'source': 'dynamic_runtime_support_follow_interact',
            'stage_plan': 'grasp->(follow->interact)*N',
            'dynamic_mode': 'follow_target_loop_interact',
            'target_motion_profile': 'realworld_ab_independent' if realworld_ab_layout is not None else ('realworld_ab_independent' if independent_target_motion_plan is not None else 'follow_coupled_reference'),
            'target_motion_decoupled_from_robot': bool(independent_target_motion_plan is not None or realworld_ab_layout is not None),
            'target_schedule_stage_coupling': 'global_time_axis_not_follow_interact_segments' if realworld_ab_layout is not None else None,
            'target_does_not_stop_at_ab_plus': True if realworld_ab_layout is not None else None,
            'interact_target_motion_compensation': dict(interact_motion_compensation_meta),
            'aplus_yaw_patch': dict(aplus_yaw_patch_meta),
            'interact_reanchor_to_follow_terminal': dict(interact_reanchor_meta),
            'follow_target_replan': dict(follow_target_replan_meta),
            'follow_interact_planner_rpy': dict(planner_rpy_meta),
            'target_transition_gate': _realworld_ab_transition_gate(ctx) if realworld_ab_layout is not None else None,
            'follow_max_frame_count': int(getattr(ctx, 'dynamic_follow_max_frame_count', 0) or 0),
            'target_motion_start_frame': None if precomputed_first_ab_motion_plan is None else int(precomputed_first_ab_motion_plan.get('initial_hold_frames', 0)),
            'target_motion_start_stage': 'global_schedule' if precomputed_first_ab_motion_plan is not None else None,
            'target_initial_hold_frames': None if precomputed_first_ab_motion_plan is None else int(precomputed_first_ab_motion_plan.get('initial_hold_frames', 0)),
            'target_configured_initial_hold_frames': None if precomputed_first_ab_motion_plan is None else int(precomputed_first_ab_motion_plan.get('configured_initial_hold_frames', 0)),
            'target_auto_hold_frames_for_ab_plus_gate': None if precomputed_first_ab_motion_plan is None else int(precomputed_first_ab_motion_plan.get('auto_hold_frames_for_ab_plus_gate', 0)),
            'target_ab_plus_split_local_frame': None if precomputed_first_ab_motion_plan is None else int(precomputed_first_ab_motion_plan.get('ab_plus_split_local_frame', 0)),
            'target_ab_plus_y_split': None if precomputed_first_ab_motion_plan is None else float(precomputed_first_ab_motion_plan.get('ab_plus_y_split', 0.0) or 0.0),
            'grasp_started_target_motion': bool(precomputed_first_ab_motion_plan is not None),
            'first_ab_motion_global_move_frames': None if precomputed_first_ab_motion_plan is None else int(precomputed_first_ab_motion_plan['move_frames']),
            'global_ab_schedule_meta': dict(global_ab_schedule_meta),
            'inter_cycle_target_pause': dict(global_ab_schedule_meta.get('inter_cycle_target_pause', {}) or {}),
            'inter_cycle_target_pause_enabled': bool(global_ab_schedule_meta.get('inter_cycle_target_pause_enabled', False)),
            'inter_cycle_target_pause_semantic': global_ab_schedule_meta.get('inter_cycle_target_pause_semantic'),
            'inter_cycle_target_pause_application': global_ab_schedule_meta.get('inter_cycle_target_pause_application'),
            'inter_cycle_target_pause_replans_follow': bool(global_ab_schedule_meta.get('inter_cycle_target_pause_replans_follow', False)),
            'inter_cycle_target_pause_applied_segments': list(global_ab_schedule_meta.get('inter_cycle_target_pause_applied_segments', []) or []),
            'inter_cycle_target_pause_all_constraints_satisfied': bool(global_ab_schedule_meta.get('inter_cycle_target_pause_all_constraints_satisfied', False)),
            'source_target_anchor_meta': dict(source_target_anchor_meta),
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
        recover_plan_meta=dict(recover_removed_meta),
        recover_replay_source_frame_range=(int(recover_window.start), int(recover_window.end)),
        patched_ee_rotation_schedule=patched_ee_rotation_schedule,
        patched_ee_rpy_schedule=patched_ee_rpy_schedule,
        aplus_yaw_patch_meta=dict(aplus_yaw_patch_meta),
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
