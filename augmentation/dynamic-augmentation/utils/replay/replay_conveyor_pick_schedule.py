"""Replay conveyor-pick 的 EE frame schedule 构造逻辑。

这部分原来内联在 augment_two_stage.py 中，既包含 recover motion-plan、
follow 追踪、pre-attach block 连续运动，又包含 stage frame / role switch index
的拼装。现在集中到这里，避免 replay 专属调度继续撑大神类主链。
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from utils.augment.common_stages import recover as recover_stage
from utils.demo import robot_articulation_runtime, trajectory_edit


def _load_common_follow_stage():
    """延迟导入通用 follow 模块，避免 demo/augment 在模块导入阶段互相回卷。"""
    from utils.augment.common_stages import follow as common_follow_stage

    return common_follow_stage


def _build_bridge_xyz_schedule(start_xyz: np.ndarray, end_xyz: np.ndarray, frame_count: int) -> np.ndarray:
    start_vec = np.asarray(start_xyz, dtype=np.float32).reshape(3)
    end_vec = np.asarray(end_xyz, dtype=np.float32).reshape(3)
    steps = max(int(frame_count), 0)
    if steps <= 0:
        return np.zeros((0, 3), dtype=np.float32)
    if steps == 1:
        return np.asarray(end_vec, dtype=np.float32).reshape(1, 3)
    schedule = np.zeros((steps, 3), dtype=np.float32)
    for local_idx in range(steps):
        schedule[local_idx] = trajectory_edit.interpolate_motion_xyz(
            start_vec,
            end_vec,
            local_idx,
            steps,
        ).astype(np.float32)
    return schedule.astype(np.float32)


def _build_source_frame_bridge_schedule(start_frame: int, end_frame: int, frame_count: int, *, source_frame_count: int) -> np.ndarray:
    steps = max(int(frame_count), 0)
    if steps <= 0:
        return np.zeros((0,), dtype=np.int32)
    if steps == 1:
        return np.asarray([int(end_frame)], dtype=np.int32)
    raw = np.rint(np.linspace(float(start_frame), float(end_frame), steps)).astype(np.int32)
    return np.clip(raw, 0, max(int(source_frame_count) - 1, 0)).astype(np.int32)


def _retarget_source_xyz_schedule_from_anchor(source_xyz_schedule: np.ndarray, anchor_xyz: np.ndarray) -> np.ndarray:
    source_xyz = np.asarray(source_xyz_schedule, dtype=np.float32).reshape(-1, 3)
    if int(source_xyz.shape[0]) <= 0:
        return np.zeros((0, 3), dtype=np.float32)
    anchor = np.asarray(anchor_xyz, dtype=np.float32).reshape(3)
    return np.asarray(anchor[None, :] + (source_xyz - source_xyz[0:1]), dtype=np.float32)


def _source_joint_state_schedule(ctx, source_demo: dict) -> np.ndarray:
    source_joint_state_schedule = getattr(ctx, '_source_joint_state', None)
    if source_joint_state_schedule is None:
        source_joint_state_schedule = source_demo.get('joint_state', None)
    if isinstance(source_joint_state_schedule, dict):
        source_joint_state_schedule = source_joint_state_schedule.get('vector', None)
    if source_joint_state_schedule is None:
        source_joint_state_schedule = source_demo.get('qpos', None)
    source_joint_state_schedule = None if source_joint_state_schedule is None else np.asarray(source_joint_state_schedule, dtype=np.float32)
    if source_joint_state_schedule is None or source_joint_state_schedule.ndim != 2 or int(source_joint_state_schedule.shape[0]) <= 0:
        raise ValueError('replay recover motion_plan 缺少可用 source joint_state/qpos schedule。')
    return source_joint_state_schedule


def _recover_bridge_frame_count(ctx, recover_name: str | None = None) -> int:
    # replay recover 预算现在允许按 recover1/recover2 分段覆盖；
    # 若某一段没单独配置，就继续回退到旧的共享 recover_bridge 配置。
    recover_key = str(recover_name or '').strip().lower() or None
    sampled_attr = (
        f'_replay_conveyor_pick_sampled_{recover_key}_bridge_frame_count'
        if recover_key is not None
        else '_replay_conveyor_pick_sampled_recover_bridge_frame_count'
    )
    sampled_value = getattr(ctx, sampled_attr, None)
    if sampled_value is not None:
        return max(int(sampled_value), 2)

    shared_base_value = int(
        getattr(
            ctx,
            'replay_conveyor_pick_recover_bridge_frame_count',
            getattr(ctx, 'dynamic_follow_recover_frame_count', getattr(ctx, 'dynamic_follow_hover_frame_count', 3) or 3),
        )
        or 3
    )
    shared_min_value = getattr(ctx, 'replay_conveyor_pick_recover_bridge_frame_count_min', None)
    shared_max_value = getattr(ctx, 'replay_conveyor_pick_recover_bridge_frame_count_max', None)

    if recover_key is not None:
        base_attr = f'replay_conveyor_pick_{recover_key}_bridge_frame_count'
        stage_base_value = getattr(ctx, base_attr, None)
        fallback_value = shared_base_value if stage_base_value in {None, ''} else int(stage_base_value)
        stage_min_value = getattr(ctx, f'{base_attr}_min', None)
        stage_max_value = getattr(ctx, f'{base_attr}_max', None)
        min_value = shared_min_value if stage_min_value in {None, ''} else int(stage_min_value)
        max_value = shared_max_value if stage_max_value in {None, ''} else int(stage_max_value)
    else:
        fallback_value = shared_base_value
        min_value = shared_min_value
        max_value = shared_max_value

    if min_value is not None or max_value is not None:
        lo = fallback_value if min_value is None else int(min_value)
        hi = fallback_value if max_value is None else int(max_value)
        lo, hi = sorted((max(int(lo), 2), max(int(hi), 2)))
        sampled_value = int(np.random.randint(int(lo), int(hi) + 1))
        setattr(ctx, sampled_attr, sampled_value)
        return sampled_value

    return max(int(fallback_value), 2)


def _build_recover_schedule(
    *,
    ctx,
    source_demo: dict,
    source_frame_count: int,
    ee_slice: slice,
    resolved_active_arm: str,
    recover_name: str,
    source_ee_xyz_schedule: np.ndarray,
    source_ee_rotation_schedule: np.ndarray,
    source_joint_state_schedule: np.ndarray,
    source_start_frame: int,
    source_end_frame: int,
    source_target_frame: int,
    anchor_xyz: np.ndarray,
    seed_endpose_row: np.ndarray,
    recover_frame_count: int | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    del source_demo, ee_slice
    recover_frame_count = int(
        recover_frame_count
        if recover_frame_count is not None
        else _recover_bridge_frame_count(ctx, recover_name)
    )
    recover_window = recover_stage.RecoverStageWindow(start=0, end=int(recover_frame_count))
    source_recover_template = _build_bridge_xyz_schedule(
        source_ee_xyz_schedule[int(source_start_frame)],
        source_ee_xyz_schedule[int(source_end_frame)],
        recover_frame_count,
    )
    recover_target_rpy_schedule = np.repeat(
        np.asarray(source_ee_rotation_schedule[int(source_end_frame)], dtype=np.float32).reshape(1, -1),
        int(recover_frame_count),
        axis=0,
    )
    recover_execution_plan = recover_stage.build_recover_execution_plan(
        source_recover_template,
        recover_window=recover_window,
        anchor_xyz=np.asarray(anchor_xyz, dtype=np.float32),
        max_step_xy=float(getattr(ctx, 'dynamic_recover_max_step_xy', getattr(ctx, 'dynamic_follow_max_step_xy', 0.040)) or 0.040),
        max_step_z=float(getattr(ctx, 'dynamic_recover_max_step_z', getattr(ctx, 'dynamic_hit_recover_step', 0.020)) or 0.020),
        min_bridge_frame_count=int(recover_frame_count),
        mode='motion_plan',
        motion_plan_ctx=ctx,
        motion_plan_target_rpy_schedule=recover_target_rpy_schedule,
        motion_plan_seed_endpose_row=np.asarray(seed_endpose_row, dtype=np.float32),
        motion_plan_target_joint_row=np.asarray(source_joint_state_schedule[int(source_target_frame)], dtype=np.float32),
        motion_plan_target_frame=int(source_target_frame),
        motion_plan_active_arm=resolved_active_arm,
    )
    recover_schedule = np.asarray(recover_execution_plan.schedule, dtype=np.float32)
    if recover_schedule.ndim != 2 or recover_schedule.shape[1] < 3:
        raise ValueError(f'{recover_name} recover schedule 形状非法: {recover_schedule.shape}')
    if int(recover_schedule.shape[0]) > 0:
        recover_schedule[0] = np.asarray(anchor_xyz, dtype=np.float32).reshape(3)
    recover_source_frames = _build_source_frame_bridge_schedule(
        int(source_start_frame),
        int(source_end_frame),
        int(recover_schedule.shape[0]),
        source_frame_count=source_frame_count,
    )
    recover_meta = dict(getattr(recover_execution_plan, 'meta', {}) or {})
    recover_meta.update({
        'recover_name': str(recover_name),
        'source_start_frame': int(source_start_frame),
        'source_end_frame': int(source_end_frame),
        'source_target_frame': int(source_target_frame),
        'target_joint_source': 'source_joint_state',
    })
    return recover_schedule, recover_source_frames, recover_meta


def _build_explicit_follow_schedule(
    *,
    ctx,
    source_demo: dict,
    ee_slice: slice,
    resolved_active_arm: str,
    source_ee_xyz_schedule: np.ndarray,
    follow_source_frames: np.ndarray,
    anchor_xyz: np.ndarray,
    follow_target_world_schedule: np.ndarray,
    source_target_anchor_world: np.ndarray,
    interact_anchor_source_frame: int,
    source_ee_rotation_schedule: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    if follow_source_frames.size == 0:
        return np.zeros((0, 3), dtype=np.float32), {
            'follow_kind': 'explicit_generated_follow',
            'follow_schedule_source': 'empty_follow_window',
        }
    common_follow_stage = _load_common_follow_stage()
    source_follow_xyz = np.asarray(source_ee_xyz_schedule[follow_source_frames], dtype=np.float32).reshape(-1, 3)
    frame_count = int(source_follow_xyz.shape[0])
    anchor_vec = np.asarray(anchor_xyz, dtype=np.float32).reshape(3)
    block_world_schedule = np.asarray(follow_target_world_schedule, dtype=np.float32).reshape(-1, 3)
    if int(block_world_schedule.shape[0]) != int(frame_count):
        raise ValueError(
            f'replay follow target schedule 长度与 follow_source_frames 不一致: '
            f'target={block_world_schedule.shape[0]} follow={frame_count}'
        )
    if frame_count <= 0:
        return np.zeros((0, 3), dtype=np.float32), {
            'follow_kind': 'explicit_generated_follow',
            'follow_schedule_source': 'empty_follow_window',
        }

    source_target_anchor = np.asarray(source_target_anchor_world, dtype=np.float32).reshape(3)
    interact_anchor_source_frame = int(np.clip(int(interact_anchor_source_frame), 0, max(int(source_ee_xyz_schedule.shape[0]) - 1, 0)))
    interact_anchor_ee_xyz = np.asarray(source_ee_xyz_schedule[int(interact_anchor_source_frame)], dtype=np.float32).reshape(3)
    default_follow_target_y_offset_m = float(getattr(ctx, 'replay_conveyor_pick_interact1_target_y_offset_m', -0.025) or -0.025)
    follow_target_y_offset_m = float(getattr(ctx, 'replay_conveyor_pick_follow_target_y_offset_m', default_follow_target_y_offset_m) or default_follow_target_y_offset_m)
    follow_target_y_patch_m = float(getattr(ctx, 'replay_conveyor_pick_follow_target_y_patch_m', -0.033) or -0.033)
    follow_target_z_patch_m = float(getattr(ctx, 'replay_conveyor_pick_follow_target_z_patch_m', -0.009) or -0.009)
    # follow1 仍然只显式改 y/z；x 保持 source follow 原始轨迹，避免把 x 也拉离
    # 当前 source follow 的主链。这里在现有 target y 基础上再叠一层经验补丁，
    # 用来缩小 follow1 -> interact1 入口处观测到的 y/z 跳变。
    target_schedule = np.asarray(source_follow_xyz, dtype=np.float32).copy()
    target_schedule[:, 1] = np.asarray(block_world_schedule[:, 1], dtype=np.float32) + float(follow_target_y_offset_m) + float(follow_target_y_patch_m)
    target_schedule[:, 2] = np.asarray(target_schedule[:, 2], dtype=np.float32) + float(follow_target_z_patch_m)

    # follow 求解的 base 轨迹保留 source follow 原始 z，避免 legacy/common follow
    # 在逐帧回写 z 时把整段压到单一平面。
    follow_base_xyz = np.asarray(source_follow_xyz, dtype=np.float32).copy()

    speed_scale_min = float(getattr(ctx, 'replay_conveyor_pick_follow_speed_scale_min', 1.6) or 1.6)
    speed_scale_max = float(getattr(ctx, 'replay_conveyor_pick_follow_speed_scale_max', 1.8) or 1.8)
    speed_scale_min, speed_scale_max = sorted((speed_scale_min, speed_scale_max))
    sampled_follow_speed_scale = float(np.random.uniform(speed_scale_min, speed_scale_max))
    # follow1 的速度倍率现在按 target schedule 的 xyz 邻帧位移估计，避免只看 xy
    # 时把 z 方向的几何变化完全排除在跟随步长预算之外。
    step_xyz = float(np.max(np.linalg.norm(np.diff(target_schedule[:, :3], axis=0), axis=1))) if frame_count > 1 else 1e-4
    step_xy = float(step_xyz) * sampled_follow_speed_scale
    step_xy = max(float(step_xy), 1e-4)
    replay_follow_rpy_schedule = np.zeros((frame_count, 3), dtype=np.float32)
    if source_ee_rotation_schedule is not None:
        src_rpy = np.asarray(source_ee_rotation_schedule[follow_source_frames], dtype=np.float32)
        if src_rpy.ndim == 2 and src_rpy.shape[1] >= 3 and int(src_rpy.shape[0]) >= int(frame_count):
            replay_follow_rpy_schedule = np.asarray(src_rpy[:frame_count, :3], dtype=np.float32)

    # follow1 现在显式经由 common follow 模块暴露的接口执行，避免继续直连
    # dynamic_trajectory_edit 私有函数；同时保留 conveyor-pick 现有的 motion_plan 分支语义。
    follow_spec = replace(
        common_follow_stage.build_known_target_tracking_spec(
            per_frame_step_xy=step_xy,
            source='replay_conveyor_pick_schedule',
        ),
        meta={
            'source': 'replay_conveyor_pick_schedule',
            'stage': 'follow1',
            'mode': 'replay_conveyor_pick_explicit_follow',
            'target_schedule_source': 'source_target_anchor_world_xy_translation',
        },
    )
    follow_schedule, replay_follow_plan_meta = common_follow_stage.follow_with_meta(
        target_schedule,
        follow_base_xyz,
        follow_spec=follow_spec,
        follow_frame_range=(0, frame_count - 1),
        anchor_xyz=anchor_vec,
        mode=str(getattr(ctx, 'dynamic_follow_branch_mode', 'legacy') or 'legacy').strip().lower() or 'legacy',
        motion_plan_ctx=ctx,
        motion_plan_target_rpy_schedule=replay_follow_rpy_schedule,
        motion_plan_seed_endpose_row=robot_articulation_runtime.compose_generated_endpose_row(
            np.asarray(source_demo['end_pose'][int(follow_source_frames[0])], dtype=np.float32),
            ee_slice,
            anchor_vec,
        ),
        motion_plan_active_arm=resolved_active_arm,
    )
    follow_schedule = np.asarray(follow_schedule, dtype=np.float32)
    replay_follow_plan_meta = dict(replay_follow_plan_meta or {})

    default_settle_threshold_xy = min(float(getattr(ctx, 'dynamic_follow_align_threshold_xy', 0.014) or 0.014), 0.006)
    settle_threshold_xy = float(getattr(ctx, 'dynamic_follow_settle_threshold_xy', default_settle_threshold_xy) or default_settle_threshold_xy)
    settle_consecutive_frames = max(int(getattr(ctx, 'replay_conveyor_pick_follow_settle_consecutive_frames', 1) or 1), 1)
    follow_reference_offset_xy_schedule = np.zeros((frame_count, 2), dtype=np.float32)
    strike_proxy_xy_schedule = np.asarray(follow_schedule[:, :2], dtype=np.float32)
    # follow 收敛判定不再只看 y；为了避免 follow1 还没走到 interact1 起点的 x/z
    # 几何位置就被提前截断，这里同时要求：
    # 1) target_y - ee_y 已经足够小；
    # 2) ee 的 x/z 已经接近 source interact1 起点的 x/z。
    follow_geometry_error_xy = np.asarray(target_schedule[:, 1] - strike_proxy_xy_schedule[:, 1], dtype=np.float32)
    interact_anchor_xz = np.asarray(interact_anchor_ee_xyz[[0, 2]], dtype=np.float32)
    follow_geometry_error_xz = np.linalg.norm(
        np.asarray(follow_schedule[:, [0, 2]], dtype=np.float32) - interact_anchor_xz.reshape(1, 2),
        axis=1,
    ).astype(np.float32)
    default_settle_threshold_xz = max(float(settle_threshold_xy), 0.01)
    settle_threshold_xz = float(getattr(ctx, 'dynamic_follow_settle_threshold_xz', default_settle_threshold_xz) or default_settle_threshold_xz)

    settle_local_idx = None
    settle_run = 0
    for local_idx, (error_xy, error_xz) in enumerate(zip(np.asarray(follow_geometry_error_xy, dtype=np.float32).tolist(), np.asarray(follow_geometry_error_xz, dtype=np.float32).tolist())):
        if float(error_xy) <= float(settle_threshold_xy) and float(error_xz) <= float(settle_threshold_xz):
            settle_run += 1
            if settle_run >= int(settle_consecutive_frames):
                settle_local_idx = int(local_idx)
                break
        else:
            settle_run = 0

    follow_actual_frame_count = int(frame_count if settle_local_idx is None else (settle_local_idx + 1))
    follow_schedule = np.asarray(follow_schedule[:follow_actual_frame_count], dtype=np.float32)
    target_schedule = np.asarray(target_schedule[:follow_actual_frame_count], dtype=np.float32)
    block_world_schedule = np.asarray(block_world_schedule[:follow_actual_frame_count], dtype=np.float32)
    follow_reference_offset_xy_schedule = np.asarray(follow_reference_offset_xy_schedule[:follow_actual_frame_count], dtype=np.float32)
    strike_proxy_xy_schedule = np.asarray(strike_proxy_xy_schedule[:follow_actual_frame_count], dtype=np.float32)
    follow_geometry_error_xy = np.asarray(follow_geometry_error_xy[:follow_actual_frame_count], dtype=np.float32)
    follow_geometry_error_xz = np.asarray(follow_geometry_error_xz[:follow_actual_frame_count], dtype=np.float32)

    return follow_schedule, {
        'follow_kind': 'explicit_generated_follow',
        'follow_schedule_source': str('motion_plan_success' if replay_follow_plan_meta.get('motion_plan_status') == 'success' else 'source_interact_anchor_xz_plus_block_y'),
        'follow_source_frame_range': [int(follow_source_frames[0]), int(follow_source_frames[min(max(follow_actual_frame_count - 1, 0), max(int(follow_source_frames.shape[0]) - 1, 0))])],
        'follow_budget_frame_count': int(frame_count),
        'follow_actual_frame_count': int(follow_actual_frame_count),
        'follow_converged': bool(settle_local_idx is not None),
        'follow_settle_local_idx': None if settle_local_idx is None else int(settle_local_idx),
        'follow_settle_threshold_xy': float(settle_threshold_xy),
        'follow_settle_threshold_xz': float(settle_threshold_xz),
        'follow_speed_scale': float(sampled_follow_speed_scale),
        'follow_speed_scale_range': [float(speed_scale_min), float(speed_scale_max)],
        'follow_step_xy': float(step_xy),
        'follow_settle_consecutive_frames': int(settle_consecutive_frames),
        'follow_reference_source_target_anchor_world_xy': np.asarray(source_target_anchor[:2], dtype=np.float32).tolist(),
        'follow_interact_anchor_source_frame': int(interact_anchor_source_frame),
        'follow_interact_anchor_ee_xyz': np.asarray(interact_anchor_ee_xyz, dtype=np.float32).tolist(),
        'follow_target_y_offset_m': float(follow_target_y_offset_m),
        'follow_target_y_patch_m': float(follow_target_y_patch_m),
        'follow_target_z_patch_m': float(follow_target_z_patch_m),
        'follow_target_z_mode': 'source_follow_z_plus_patch',
        'follow_target_anchor_xy': np.asarray(target_schedule[0, :2], dtype=np.float32).tolist(),
        'follow_terminal_target_xy': np.asarray(target_schedule[-1, :2], dtype=np.float32).tolist(),
        'follow_translation_anchor_xy': [0.0, float(target_schedule[0, 1] - interact_anchor_ee_xyz[1])],
        'follow_translation_terminal_xy': [0.0, float(target_schedule[-1, 1] - interact_anchor_ee_xyz[1])],
        'follow_geometry_error_xy_mode': 'signed_target_y_minus_ee_y',
        'follow_geometry_error_xy_last': float(follow_geometry_error_xy[-1]) if follow_geometry_error_xy.size != 0 else None,
        'follow_geometry_error_xy_min': float(np.min(follow_geometry_error_xy)) if follow_geometry_error_xy.size != 0 else None,
        'follow_geometry_error_xz_mode': 'l2_to_interact1_anchor_xz',
        'follow_geometry_error_xz_last': float(follow_geometry_error_xz[-1]) if follow_geometry_error_xz.size != 0 else None,
        'follow_geometry_error_xz_min': float(np.min(follow_geometry_error_xz)) if follow_geometry_error_xz.size != 0 else None,
        'follow_strike_proxy_anchor_xy': np.asarray(strike_proxy_xy_schedule[0], dtype=np.float32).tolist(),
        'follow_strike_proxy_terminal_xy': np.asarray(strike_proxy_xy_schedule[-1], dtype=np.float32).tolist(),
        'follow_runtime_meta': replay_follow_plan_meta,
    }


def _pre_attach_block_world_schedule(*, total_frames: int, x0: float, y0: float, speed_m_per_frame: float, bottom_center_z: float) -> np.ndarray:
    total_frames = max(int(total_frames), 0)
    if total_frames <= 0:
        return np.zeros((0, 3), dtype=np.float32)
    schedule = np.zeros((total_frames, 3), dtype=np.float32)
    for local_idx in range(total_frames):
        schedule[int(local_idx)] = np.asarray([
            float(x0),
            float(y0) + float(speed_m_per_frame) * float(local_idx),
            float(bottom_center_z),
        ], dtype=np.float32)
    return schedule.astype(np.float32)


def build_replay_conveyor_pick_frame_schedule(
    *,
    ctx,
    parsed_source,
    source_demo: dict,
    ee_slice: slice,
    source_frame_count: int,
    resolved_active_arm: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, tuple[int, int]], dict[str, int], dict[str, Any]]:
    """构造 replay conveyor-pick 的 source-frame / generated-EE schedule。

    这仍然是 replay 专属逻辑，但不再占用 augment_two_stage.py 主链主体。
    """
    source_ee_xyz_schedule = np.asarray(getattr(parsed_source, 'source_ee_xyz_schedule'), dtype=np.float32)
    source_ee_rotation_schedule = np.asarray(getattr(parsed_source, 'source_ee_rotation_schedule'), dtype=np.float32)
    source_joint_state_schedule = _source_joint_state_schedule(ctx, source_demo)
    if source_ee_xyz_schedule.ndim != 2 or source_ee_xyz_schedule.shape[1] < 3:
        raise ValueError(f'replay source_ee_xyz_schedule 形状非法: {source_ee_xyz_schedule.shape}')

    recover1 = int(getattr(ctx, 'replay_conveyor_pick_recover1_frame', 55) or 55)
    interact1_start = int(getattr(ctx, 'replay_conveyor_pick_interact1_start', 83) or 83)
    interact1_end = int(getattr(ctx, 'replay_conveyor_pick_interact1_end', 126) or 126)
    recover2 = int(getattr(ctx, 'replay_conveyor_pick_recover2_frame', 180) or 180)
    interact2_start = int(getattr(ctx, 'replay_conveyor_pick_interact2_start', 181) or 181)
    interact2_end = int(getattr(ctx, 'replay_conveyor_pick_interact2_end', 256) or 256)
    attach_idx = int(getattr(ctx, 'replay_conveyor_pick_attach_switch_chain1_index', 59) or 59)
    release_idx = int(getattr(ctx, 'replay_conveyor_pick_release_switch_interact2_index', 2) or 2)
    follow_start = int(recover1 + 1)
    follow_end = int(max(interact1_start - 1, follow_start - 1))

    recover1_bridge_frame_count = _recover_bridge_frame_count(ctx, 'recover1')
    recover2_bridge_frame_count = _recover_bridge_frame_count(ctx, 'recover2')
    follow_budget_frame_count = max(int(getattr(ctx, 'replay_conveyor_pick_follow_max_frame_count', 100) or 100), 1)
    pregrasp_x0_m = float(np.random.uniform(
        float(getattr(ctx, 'replay_conveyor_pick_pregrasp_x_min', 0.1) or 0.1),
        float(getattr(ctx, 'replay_conveyor_pick_pregrasp_x_max', 0.15) or 0.15),
    ))
    pregrasp_y0_m = float(np.random.uniform(
        float(getattr(ctx, 'replay_conveyor_pick_pregrasp_y_min', -5.0) or -5.0) / 100.0,
        float(getattr(ctx, 'replay_conveyor_pick_pregrasp_y_max', 0.0) or 0.0) / 100.0,
    ))
    pregrasp_speed_m_per_frame = float(np.random.uniform(
        float(getattr(ctx, 'replay_conveyor_pick_pregrasp_speed_min_cm_per_frame', 0.3) or 0.3) / 100.0,
        float(getattr(ctx, 'replay_conveyor_pick_pregrasp_speed_max_cm_per_frame', 0.32) or 0.32) / 100.0,
    ))
    source_static_ref_y = float(getattr(ctx, 'replay_conveyor_pick_source_static_ref_y', 0.25) or 0.25)
    bottom_center_z_m = float(getattr(ctx, 'replay_conveyor_pick_pregrasp_bottom_center_z', 0.073) or 0.073)

    follow_source_frames = (
        np.arange(int(follow_start), int(follow_end) + 1, dtype=np.int32)
        if int(follow_end) >= int(follow_start)
        else np.zeros((0,), dtype=np.int32)
    )
    if int(follow_source_frames.shape[0]) > 0:
        follow_source_frames = np.asarray(
            np.arange(int(follow_source_frames[0]), int(follow_source_frames[0]) + int(follow_budget_frame_count), dtype=np.int32),
            dtype=np.int32,
        )
        follow_source_frames = np.clip(follow_source_frames, 0, max(int(source_frame_count) - 1, 0)).astype(np.int32)
    interact1_source_frames = np.arange(int(interact1_start), int(interact1_end) + 1, dtype=np.int32)
    interact2_source_frames = np.arange(int(interact2_start), int(interact2_end) + 1, dtype=np.int32)

    attach_source_frame = int(recover1 + attach_idx - 1)
    pre_attach_interact1_count = int(np.sum(np.asarray(interact1_source_frames, dtype=np.int32) < int(attach_source_frame)))
    pre_attach_interact1_count = int(np.clip(pre_attach_interact1_count, 0, int(interact1_source_frames.shape[0])))
    pre_attach_total_frames = int(recover1_bridge_frame_count) + int(follow_source_frames.shape[0]) + int(pre_attach_interact1_count)
    pre_attach_block_world_schedule = _pre_attach_block_world_schedule(
        total_frames=pre_attach_total_frames,
        x0=pregrasp_x0_m,
        y0=pregrasp_y0_m,
        speed_m_per_frame=pregrasp_speed_m_per_frame,
        bottom_center_z=bottom_center_z_m,
    )
    recover1_block_world_schedule = np.asarray(pre_attach_block_world_schedule[: int(recover1_bridge_frame_count)], dtype=np.float32)
    follow1_block_start = int(recover1_bridge_frame_count)
    follow1_block_end = int(follow1_block_start + follow_source_frames.shape[0])
    follow1_block_world_schedule = np.asarray(pre_attach_block_world_schedule[follow1_block_start:follow1_block_end], dtype=np.float32)
    interact1_pre_attach_block_world_schedule = np.asarray(pre_attach_block_world_schedule[follow1_block_end:follow1_block_end + pre_attach_interact1_count], dtype=np.float32)

    recover1_target_frame = int(follow_source_frames[0]) if follow_source_frames.size != 0 else int(interact1_start)
    source_target_anchor_world = np.asarray([
        float((parsed_source.object_bbox[0, 0] + parsed_source.object_bbox[1, 0]) * 0.5),
        float((parsed_source.object_bbox[0, 1] + parsed_source.object_bbox[1, 1]) * 0.5),
        float(parsed_source.object_bbox[1, 2]),
    ], dtype=np.float32)
    recover1_seed_endpose_row = robot_articulation_runtime.compose_generated_endpose_row(
        np.asarray(source_demo['end_pose'][0], dtype=np.float32),
        ee_slice,
        np.asarray(source_ee_xyz_schedule[0], dtype=np.float32),
    )
    recover1_xyz_schedule, recover1_source_frames, recover1_meta = _build_recover_schedule(
        ctx=ctx,
        source_demo=source_demo,
        source_frame_count=source_frame_count,
        ee_slice=ee_slice,
        resolved_active_arm=resolved_active_arm,
        recover_name='recover1',
        source_ee_xyz_schedule=source_ee_xyz_schedule,
        source_ee_rotation_schedule=source_ee_rotation_schedule,
        source_joint_state_schedule=source_joint_state_schedule,
        source_start_frame=0,
        source_end_frame=int(recover1_target_frame),
        source_target_frame=int(recover1_target_frame),
        anchor_xyz=np.asarray(source_ee_xyz_schedule[0], dtype=np.float32),
        seed_endpose_row=recover1_seed_endpose_row,
        recover_frame_count=int(recover1_bridge_frame_count),
    )

    follow1_xyz_schedule, follow1_meta = _build_explicit_follow_schedule(
        ctx=ctx,
        source_demo=source_demo,
        ee_slice=ee_slice,
        resolved_active_arm=resolved_active_arm,
        source_ee_xyz_schedule=source_ee_xyz_schedule,
        follow_source_frames=follow_source_frames,
        anchor_xyz=np.asarray(recover1_xyz_schedule[-1], dtype=np.float32) if recover1_xyz_schedule.shape[0] != 0 else np.asarray(source_ee_xyz_schedule[0], dtype=np.float32),
        follow_target_world_schedule=follow1_block_world_schedule,
        source_target_anchor_world=source_target_anchor_world,
        interact_anchor_source_frame=int(interact1_start),
        source_ee_rotation_schedule=source_ee_rotation_schedule,
    )
    if int(follow1_xyz_schedule.shape[0]) > 0 and int(recover1_xyz_schedule.shape[0]) > 0:
        # follow1 的首帧必须严格继承 recover1 的末帧；motion_plan/fallback follow
        # 虽然都收到了 anchor_xyz，但求解结果首帧未必原样返回，容易在 stage 边界出现肉眼可见的 EE 跳变。
        follow1_xyz_schedule = np.asarray(follow1_xyz_schedule, dtype=np.float32).copy()
        follow1_xyz_schedule[0] = np.asarray(recover1_xyz_schedule[-1], dtype=np.float32)
    follow_actual_frame_count = int(follow1_meta.get('follow_actual_frame_count', int(follow_source_frames.shape[0])))
    if int(follow_source_frames.shape[0]) > int(follow_actual_frame_count):
        follow_source_frames = np.asarray(follow_source_frames[:follow_actual_frame_count], dtype=np.int32)
    follow1_block_end = int(recover1_bridge_frame_count + follow_source_frames.shape[0])
    follow1_block_world_schedule = np.asarray(pre_attach_block_world_schedule[int(recover1_bridge_frame_count):follow1_block_end], dtype=np.float32)
    interact1_pre_attach_block_world_schedule = np.asarray(
        pre_attach_block_world_schedule[follow1_block_end:follow1_block_end + pre_attach_interact1_count],
        dtype=np.float32,
    )
    interact1_xyz_schedule = np.asarray(source_ee_xyz_schedule[interact1_source_frames], dtype=np.float32)
    if int(interact1_xyz_schedule.shape[0]) > 0 and int(pre_attach_interact1_count) > 0:
        interact1_xyz_schedule = np.asarray(interact1_xyz_schedule, dtype=np.float32).copy()
        pre_attach_count_effective = min(int(pre_attach_interact1_count), int(interact1_pre_attach_block_world_schedule.shape[0]), int(interact1_xyz_schedule.shape[0]))
        interact1_target_y_offset_m = float(getattr(ctx, 'replay_conveyor_pick_interact1_target_y_offset_m', -0.025) or -0.025)
        interact1_translation_schedule_y = np.asarray(
            interact1_pre_attach_block_world_schedule[:pre_attach_count_effective, 1] + float(interact1_target_y_offset_m) - source_target_anchor_world[1],
            dtype=np.float32,
        )
        interact1_xyz_schedule[:pre_attach_count_effective, 1] = np.asarray(
            interact1_xyz_schedule[:pre_attach_count_effective, 1] + interact1_translation_schedule_y,
            dtype=np.float32,
        )
        interact1_translation_schedule_xy = np.zeros((pre_attach_count_effective, 2), dtype=np.float32)
        interact1_translation_schedule_xy[:, 1] = interact1_translation_schedule_y
    else:
        pre_attach_count_effective = 0
        interact1_translation_schedule_xy = np.zeros((0, 2), dtype=np.float32)

    attach_local_offset = int(np.clip(attach_source_frame - int(interact1_start), 0, max(int(interact1_xyz_schedule.shape[0]) - 1, 0)))
    # attach 在 interact1 局部帧里的语义起点，不能早于前面已经显式作为
    # pre-attach 连续搬运改写过的帧数；否则会把 pre-attach 段提前当成 attached。
    attach_local_offset = int(np.clip(max(pre_attach_count_effective, attach_local_offset), 0, max(int(interact1_xyz_schedule.shape[0]) - 1, 0)))
    interact1_attached_start = int(min(max(attach_local_offset, 0), max(int(interact1_xyz_schedule.shape[0]) - 1, 0)))
    if int(interact1_xyz_schedule.shape[0]) > int(interact1_attached_start):
        attach_seed_world = (
            np.asarray(interact1_pre_attach_block_world_schedule[int(pre_attach_count_effective) - 1], dtype=np.float32)
            if int(pre_attach_count_effective) > 0 and int(interact1_pre_attach_block_world_schedule.shape[0]) >= int(pre_attach_count_effective)
            else np.asarray(follow1_block_world_schedule[min(max(int(follow1_block_world_schedule.shape[0]) - 1, 0), max(int(follow1_block_world_schedule.shape[0]) - 1, 0))], dtype=np.float32)
        )
        attached_source_schedule = np.asarray(
            source_ee_xyz_schedule[interact1_source_frames[int(interact1_attached_start):]],
            dtype=np.float32,
        )
        attach_source_xyz = np.asarray(
            source_ee_xyz_schedule[int(interact1_source_frames[int(interact1_attached_start)])],
            dtype=np.float32,
        ).reshape(3)
        if int(interact1_attached_start) > 0:
            # attached 半段直接继承前半段最后一帧已经生成出的 EE 偏移，
            # 避免在边界处重新回到静态 target-anchor 参考系，导致同属 interact1 的两段看起来没接上。
            generated_prev_xyz = np.asarray(interact1_xyz_schedule[int(interact1_attached_start) - 1], dtype=np.float32).reshape(3)
            source_prev_xyz = np.asarray(
                source_ee_xyz_schedule[int(interact1_source_frames[int(interact1_attached_start) - 1])],
                dtype=np.float32,
            ).reshape(3)
            interact1_carry_translation = np.asarray(generated_prev_xyz - source_prev_xyz, dtype=np.float32)
            interact1_attached_schedule = np.asarray(
                attached_source_schedule + interact1_carry_translation.reshape(1, 3),
                dtype=np.float32,
            )
            interact1_attached_anchor = np.asarray(interact1_attached_schedule[0], dtype=np.float32)
        else:
            interact1_attached_anchor = np.asarray(attach_source_xyz, dtype=np.float32)
            interact1_attached_anchor[1] += float(attach_seed_world[1] - source_target_anchor_world[1])
            interact1_attached_schedule = _retarget_source_xyz_schedule_from_anchor(
                attached_source_schedule,
                interact1_attached_anchor,
            )
        interact1_xyz_schedule[int(interact1_attached_start):] = np.asarray(interact1_attached_schedule, dtype=np.float32)
    else:
        interact1_attached_anchor = None

    recover2_source_start = int(interact1_source_frames[-1]) if interact1_source_frames.size != 0 else int(recover1_target_frame)
    recover2_source_end = int(recover2)
    recover2_anchor_xyz = np.asarray(interact1_xyz_schedule[-1], dtype=np.float32) if int(interact1_xyz_schedule.shape[0]) > 0 else np.asarray(source_ee_xyz_schedule[int(recover2_source_start)], dtype=np.float32)
    recover2_source_frames = _build_source_frame_bridge_schedule(
        int(recover2_source_start),
        int(recover2_source_end),
        int(recover2_bridge_frame_count),
        source_frame_count=source_frame_count,
    )
    recover2_source_xyz_schedule = np.asarray(source_ee_xyz_schedule[recover2_source_frames], dtype=np.float32)
    recover2_xyz_schedule = np.asarray(recover2_source_xyz_schedule, dtype=np.float32).copy()
    if int(recover2_xyz_schedule.shape[0]) > 0:
        # recover2 的首帧必须严格继承“合成 interact1”的末帧，不能在进入 recover2
        # 的第一帧就先朝终点插值一步；否则视觉上会表现成 stage 边界没衔接好。
        recover2_xyz_schedule[0] = np.asarray(recover2_anchor_xyz, dtype=np.float32)
        if int(recover2_xyz_schedule.shape[0]) > 1:
            recover2_terminal_xyz = np.asarray(source_ee_xyz_schedule[int(recover2_source_end)], dtype=np.float32)
            recover2_xyz_schedule[1:] = _build_bridge_xyz_schedule(
                np.asarray(recover2_anchor_xyz, dtype=np.float32),
                recover2_terminal_xyz,
                int(recover2_xyz_schedule.shape[0]) - 1,
            )
    recover2_meta = {
        'recover_name': 'recover2',
        'recover_mode': 'bridge_from_generated_interact1_terminal',
        'source_start_frame': int(recover2_source_start),
        'source_end_frame': int(recover2_source_end),
        'source_target_frame': int(recover2_source_end),
        'target_joint_source': 'source_joint_state',
    }

    interact2_source_frames = np.arange(int(interact2_start), int(interact2_end) + 1, dtype=np.int32)
    interact2_xyz_schedule = np.asarray(source_ee_xyz_schedule[interact2_source_frames], dtype=np.float32)
    if int(interact2_xyz_schedule.shape[0]) > 0:
        interact2_xyz_schedule = _retarget_source_xyz_schedule_from_anchor(
            interact2_xyz_schedule,
            np.asarray(recover2_xyz_schedule[-1], dtype=np.float32) if int(recover2_xyz_schedule.shape[0]) > 0 else np.asarray(interact2_xyz_schedule[0], dtype=np.float32),
        )

    release_source_frame = int(interact2_start + release_idx - 1)
    release_local_offset = int(np.clip(release_source_frame - int(interact2_start), 0, max(int(interact2_xyz_schedule.shape[0]) - 1, 0)))

    generated_segments: list[np.ndarray] = []
    source_segments: list[np.ndarray] = []
    stage_frames: dict[str, tuple[int, int]] = {}
    cursor = 0

    def _append_stage(name: str, xyz_schedule: np.ndarray, source_schedule: np.ndarray) -> None:
        nonlocal cursor
        xyz_arr = np.asarray(xyz_schedule, dtype=np.float32).reshape(-1, 3)
        source_arr = np.asarray(source_schedule, dtype=np.int32).reshape(-1)
        if int(xyz_arr.shape[0]) != int(source_arr.shape[0]):
            stage_len = min(int(xyz_arr.shape[0]), int(source_arr.shape[0]))
            xyz_arr = np.asarray(xyz_arr[:stage_len], dtype=np.float32)
            source_arr = np.asarray(source_arr[:stage_len], dtype=np.int32)
        start = int(cursor)
        cursor += int(xyz_arr.shape[0])
        stage_frames[str(name)] = (start, int(cursor))
        generated_segments.append(xyz_arr)
        source_segments.append(source_arr)

    _append_stage('recover1', recover1_xyz_schedule, recover1_source_frames)
    _append_stage('follow1', follow1_xyz_schedule, follow_source_frames)
    _append_stage('interact1', interact1_xyz_schedule, interact1_source_frames)
    _append_stage('recover2', recover2_xyz_schedule, recover2_source_frames)
    _append_stage('interact2', interact2_xyz_schedule, interact2_source_frames)

    generated_schedule = np.asarray(np.concatenate(generated_segments, axis=0), dtype=np.float32)
    source_frame_schedule = np.asarray(np.concatenate(source_segments, axis=0), dtype=np.int32)

    attach_local_offset = int(np.clip(attach_source_frame - int(interact1_start), 0, max(int(interact1_xyz_schedule.shape[0]) - 1, 0)))
    release_source_frame = int(interact2_start + release_idx - 1)
    release_local_offset = int(np.clip(release_source_frame - int(interact2_start), 0, max(int(interact2_xyz_schedule.shape[0]) - 1, 0)))
    global_indices = {
        'attach': int(stage_frames['interact1'][0] + attach_local_offset),
        'release': int(stage_frames['interact2'][0] + release_local_offset),
    }
    params = {
        'x_min': float(getattr(ctx, 'replay_conveyor_pick_pregrasp_x_min', 0.1) or 0.1),
        'x_max': float(getattr(ctx, 'replay_conveyor_pick_pregrasp_x_max', 0.15) or 0.15),
        'y_min_m': float(getattr(ctx, 'replay_conveyor_pick_pregrasp_y_min', -5.0) or -5.0) / 100.0,
        'y_max_m': float(getattr(ctx, 'replay_conveyor_pick_pregrasp_y_max', 0.0) or 0.0) / 100.0,
        'bottom_center_z_m': float(bottom_center_z_m),
        'speed_min_m_per_frame': float(getattr(ctx, 'replay_conveyor_pick_pregrasp_speed_min_cm_per_frame', 0.3) or 0.3) / 100.0,
        'speed_max_m_per_frame': float(getattr(ctx, 'replay_conveyor_pick_pregrasp_speed_max_cm_per_frame', 0.32) or 0.32) / 100.0,
        'source_static_ref_y': float(getattr(ctx, 'replay_conveyor_pick_source_static_ref_y', 0.25) or 0.25),
        'pregrasp_x0_m': float(pregrasp_x0_m),
        'pregrasp_y0_m': float(pregrasp_y0_m),
        'pregrasp_speed_m_per_frame': float(pregrasp_speed_m_per_frame),
        'recover_bridge_frame_count': int(recover2_bridge_frame_count),
        'recover_stage_frame_count': {
            'recover1': int(recover1_bridge_frame_count),
            'recover2': int(recover2_bridge_frame_count),
        },
        'follow_max_frame_count': int(follow_budget_frame_count),
        'recover_bridge_frame_count_min': int(getattr(ctx, 'replay_conveyor_pick_recover2_bridge_frame_count_min', getattr(ctx, 'replay_conveyor_pick_recover_bridge_frame_count_min', recover2_bridge_frame_count)) or recover2_bridge_frame_count),
        'recover_bridge_frame_count_max': int(getattr(ctx, 'replay_conveyor_pick_recover2_bridge_frame_count_max', getattr(ctx, 'replay_conveyor_pick_recover_bridge_frame_count_max', recover2_bridge_frame_count)) or recover2_bridge_frame_count),
        'follow1_meta': dict(follow1_meta),
        'pre_attach_schedule_source': 'shared_continuous_block_schedule',
        'pre_attach_stage_lengths': {
            'recover1': int(recover1_block_world_schedule.shape[0]),
            'follow1': int(follow1_block_world_schedule.shape[0]),
            'interact1_pre_attach': int(interact1_pre_attach_block_world_schedule.shape[0]),
        },
        'attach_source_frame': int(attach_source_frame),
        'release_source_frame': int(release_source_frame),
        'recover1_target_source_frame': int(recover1_target_frame),
        'recover2_target_source_frame': int(recover2),
        'recover2_anchor_xyz': np.asarray(recover2_anchor_xyz, dtype=np.float32),
        'generated_ee_xyz_schedule': np.asarray(generated_schedule, dtype=np.float32),
        'semantic_stage_order': ['recover1', 'follow1', 'interact1_pre_attach', 'interact1_attached', 'recover2', 'interact2_attached', 'interact2_post_release'],
        'attach_interact1_local_offset': int(attach_local_offset),
        'attach_interact1_pre_attach_count': int(pre_attach_count_effective),
        'recover1_block_world_schedule': np.asarray(recover1_block_world_schedule, dtype=np.float32),
        'follow1_block_world_schedule': np.asarray(follow1_block_world_schedule, dtype=np.float32),
        'interact1_pre_attach_block_world_schedule': np.asarray(interact1_pre_attach_block_world_schedule, dtype=np.float32),
        'interact1_pre_attach_translation_schedule_xy': np.asarray(interact1_translation_schedule_xy, dtype=np.float32),
        'interact1_target_y_offset_m': float(interact1_target_y_offset_m) if int(pre_attach_count_effective) > 0 else -0.025,
        'source_target_anchor_world': np.asarray(source_target_anchor_world, dtype=np.float32),
        'gravity': float(getattr(ctx, 'replay_conveyor_pick_postrelease_gravity', 9.8) or 9.8),
        'table_z_m': float(getattr(ctx, 'replay_conveyor_pick_postrelease_table_z_cm', 2.5) or 2.5) / 100.0,
        'recover_bridge_frame_count': int(recover2_bridge_frame_count),
        'recover_motion_plan_meta': {
            'recover1': dict(recover1_meta),
            'recover2': dict(recover2_meta),
        },
    }
    return source_frame_schedule, generated_schedule, stage_frames, global_indices, params


__all__ = ['build_replay_conveyor_pick_frame_schedule']
