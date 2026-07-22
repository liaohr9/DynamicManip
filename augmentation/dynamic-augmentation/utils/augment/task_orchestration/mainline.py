import json
import os
import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from scipy.spatial import cKDTree
from termcolor import cprint

from utils.demo import dynamic_runtime_support, dynamic_target_runtime, dynamic_trajectory_edit, generation_orchestrator, geometry_enhancement, joint_action_layout, object_scene_runtime, robot_articulation_runtime, robot_scene_composition, robot_scene_runtime, role_geometry_edit, role_scene_runtime, scene_controller, scene_edit, source_parsing, stage_scene_runtime, task_adapter, trajectory_edit
from utils.debug import target_flow_debug
from utils.replay import replay_conveyor_pick_gripper_policy, replay_conveyor_pick_runtime, replay_conveyor_pick_schedule
from utils.augment import object_attachment_mainline
from utils.augment.task_orchestration import bbhd_aplus_yaw_patch, ee_schedule as task_orchestration_ee_schedule, mesh_debug as task_orchestration_mesh_debug, motion_plan_acceptance as task_orchestration_motion_plan_acceptance, profiling as task_orchestration_profiling, runtime_config as task_orchestration_runtime_config
from utils.augment.common_stages import follow as common_follow_stage, grasp as common_grasp_stage, interact as common_interact_stage, recover as common_recover_stage, stage_runner, translated_target_scene as common_translated_target_scene
from utils.ik import ik_utils


def _normalize_profile_value(value):
    return task_orchestration_profiling.normalize_profile_value(value)


BuildEpisodeDraftProfiler = task_orchestration_profiling.BuildEpisodeDraftProfiler


def _apply_random_request_slot_seed(ctx, *, source_demo_idx: int, accepted_count: int, phase: str):
    apply_seed = getattr(ctx, '_apply_deterministic_scope_seed', None)
    if apply_seed is None:
        return None
    scope = f"{phase}|source={int(source_demo_idx)}|slot={int(accepted_count)}"
    return apply_seed(scope, 0)


def _env_flag_enabled(name: str) -> bool:
    return task_orchestration_runtime_config.env_flag_enabled(name)


def _is_bbhd_realworld_dynamic_task(ctx, task_entrypoint: str) -> bool:
    return task_orchestration_runtime_config.is_bbhd_realworld_dynamic_task(ctx, task_entrypoint)


def _is_bbhd_realworld_dynamic_acceptance_source(ctx) -> bool:
    return task_orchestration_runtime_config.is_bbhd_realworld_dynamic_acceptance_source(ctx)


def _bbhd_follow_post_ik_diagnostics(
    *,
    dynamic_runtime_bundle: dict[str, Any] | None,
    generated_joint_action: np.ndarray | None,
    final_end_poses: np.ndarray,
    ee_slice: slice,
    frame_start: int = 245,
    frame_end_inclusive: int = 260,
    joint_delta_threshold: float = 0.09,
) -> dict[str, Any]:
    meta: dict[str, Any] = {
        'enabled': bool(dynamic_runtime_bundle is not None),
        'frame_window': [int(frame_start), int(frame_end_inclusive)],
        'frame_window_semantic': 'inclusive_global_frames',
        'right_arm_delta_threshold_rad': float(joint_delta_threshold),
        'right_arm_delta_available': False,
        'right_arm_delta_exceeds_threshold': False,
        'right_arm_abs_delta_max': None,
        'right_arm_abs_delta_mean': None,
        'end_y_minus_target_y_available': False,
        'end_y_minus_target_y_max_m': None,
        'end_y_minus_target_y_mean_m': None,
        'end_y_minus_target_y_abs_max_m': None,
        'affected_follow_cycles': [],
    }
    if dynamic_runtime_bundle is None:
        meta['reason'] = 'missing_dynamic_runtime_bundle'
        return meta

    start = int(frame_start)
    end = int(frame_end_inclusive)
    if end < start:
        start, end = end, start
    end_poses_arr = np.asarray(final_end_poses, dtype=np.float32)
    frame_count = int(end_poses_arr.shape[0]) if end_poses_arr.ndim >= 2 else 0
    if frame_count <= 0:
        meta['reason'] = 'empty_final_end_poses'
        return meta
    win_start = int(np.clip(start, 0, frame_count - 1))
    win_end = int(np.clip(end, win_start, frame_count - 1))
    frame_indices = list(range(int(win_start), int(win_end) + 1))
    meta['clipped_frame_window'] = [int(win_start), int(win_end)]
    meta['frame_indices'] = frame_indices

    joint_arr = None if generated_joint_action is None else np.asarray(generated_joint_action, dtype=np.float32)
    if joint_arr is not None and joint_arr.ndim == 2 and joint_arr.shape[0] > win_start and joint_arr.shape[1] >= 14:
        right_arm = np.asarray(joint_arr[win_start:win_end + 1, 7:13], dtype=np.float32)
        if int(right_arm.shape[0]) >= 2:
            diffs = np.diff(right_arm, axis=0)
            abs_diffs = np.abs(diffs)
            per_step_max = np.max(abs_diffs, axis=1)
            meta.update({
                'right_arm_delta_available': True,
                'right_arm_abs_delta_max': float(np.max(per_step_max)),
                'right_arm_abs_delta_mean': float(np.mean(per_step_max)),
                'right_arm_delta_exceeds_threshold': bool(float(np.max(per_step_max)) > float(joint_delta_threshold)),
                'right_arm_abs_delta_per_step_max': np.asarray(per_step_max, dtype=np.float32).tolist(),
            })
    else:
        meta['right_arm_delta_reason'] = 'missing_or_short_joint_action_vector'

    try:
        ee_xyz = np.asarray(end_poses_arr[:, ee_slice], dtype=np.float32)
        target_schedule = np.asarray(dynamic_runtime_bundle.get('target_world_xyz_schedule', []), dtype=np.float32)
        if ee_xyz.ndim == 2 and ee_xyz.shape[1] >= 2 and target_schedule.ndim == 2 and target_schedule.shape[1] >= 2:
            target_end = min(win_end, int(target_schedule.shape[0]) - 1)
            target_start = min(win_start, target_end)
            if target_end >= target_start:
                ee_y = np.asarray(ee_xyz[target_start:target_end + 1, 1], dtype=np.float32)
                target_y = np.asarray(target_schedule[target_start:target_end + 1, 1], dtype=np.float32)
                delta_y = np.asarray(ee_y - target_y, dtype=np.float32)
                meta.update({
                    'end_y_minus_target_y_available': True,
                    'end_y_minus_target_y_max_m': float(np.max(delta_y)),
                    'end_y_minus_target_y_mean_m': float(np.mean(delta_y)),
                    'end_y_minus_target_y_abs_max_m': float(np.max(np.abs(delta_y))),
                    'end_y_minus_target_y_values_m': np.asarray(delta_y, dtype=np.float32).tolist(),
                })
    except Exception as exc:
        meta['end_y_minus_target_y_reason'] = str(exc)

    affected_cycles: list[int] = []
    for cycle in list(dynamic_runtime_bundle.get('moving_target_cycle_summaries', []) or []):
        if not isinstance(cycle, dict):
            continue
        follow_range = cycle.get('follow_frame_range')
        if follow_range is None or len(follow_range) < 2:
            continue
        follow_start = int(follow_range[0])
        follow_end_inclusive = int(follow_range[1])
        overlap_start = max(int(win_start), int(follow_start))
        overlap_end = min(int(win_end), int(follow_end_inclusive))
        if overlap_end < overlap_start:
            continue
        affected_cycles.append(int(cycle.get('cycle_idx', len(affected_cycles))))
        follow_runtime_meta = dict(cycle.get('follow_runtime_meta', {}) or {})
        post_ik_meta = {
            'frame_window': [int(overlap_start), int(overlap_end)],
            'right_arm_abs_delta_max': meta.get('right_arm_abs_delta_max'),
            'right_arm_abs_delta_mean': meta.get('right_arm_abs_delta_mean'),
            'right_arm_delta_threshold_rad': float(joint_delta_threshold),
            'right_arm_delta_exceeds_threshold': bool(meta.get('right_arm_delta_exceeds_threshold', False)),
            'end_y_minus_target_y_max_m': meta.get('end_y_minus_target_y_max_m'),
            'end_y_minus_target_y_mean_m': meta.get('end_y_minus_target_y_mean_m'),
            'end_y_minus_target_y_abs_max_m': meta.get('end_y_minus_target_y_abs_max_m'),
        }
        follow_runtime_meta['post_ik_window_diagnostics'] = post_ik_meta
        reach_guard_meta = dict(follow_runtime_meta.get('follow_reach_guard', {}) or {})
        near_limit_meta = dict(reach_guard_meta.get('near_limit_guard', {}) or {})
        near_limit_meta.update({
            'post_ik_joint_delta_available': bool(meta.get('right_arm_delta_available', False)),
            'post_ik_joint_delta_threshold_rad': float(joint_delta_threshold),
            'post_ik_joint_delta_max_rad': meta.get('right_arm_abs_delta_max'),
            'post_ik_joint_delta_exceeds_threshold': bool(meta.get('right_arm_delta_exceeds_threshold', False)),
        })
        reach_guard_meta['near_limit_guard'] = near_limit_meta
        follow_runtime_meta['follow_reach_guard'] = reach_guard_meta
        cycle['follow_runtime_meta'] = follow_runtime_meta
    meta['affected_follow_cycles'] = affected_cycles
    return meta


def _rotation_matrix_to_quat_wxyz(rotation: np.ndarray) -> np.ndarray:
    rot = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    tr = float(np.trace(rot))
    if tr > 0.0:
        s = np.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * s
        qx = (rot[2, 1] - rot[1, 2]) / s
        qy = (rot[0, 2] - rot[2, 0]) / s
        qz = (rot[1, 0] - rot[0, 1]) / s
    elif rot[0, 0] > rot[1, 1] and rot[0, 0] > rot[2, 2]:
        s = np.sqrt(max(1.0 + rot[0, 0] - rot[1, 1] - rot[2, 2], 0.0)) * 2.0
        qw = 0.0 if s <= 1e-12 else (rot[2, 1] - rot[1, 2]) / s
        qx = 0.25 * s
        qy = 0.0 if s <= 1e-12 else (rot[0, 1] + rot[1, 0]) / s
        qz = 0.0 if s <= 1e-12 else (rot[0, 2] + rot[2, 0]) / s
    elif rot[1, 1] > rot[2, 2]:
        s = np.sqrt(max(1.0 + rot[1, 1] - rot[0, 0] - rot[2, 2], 0.0)) * 2.0
        qw = 0.0 if s <= 1e-12 else (rot[0, 2] - rot[2, 0]) / s
        qx = 0.0 if s <= 1e-12 else (rot[0, 1] + rot[1, 0]) / s
        qy = 0.25 * s
        qz = 0.0 if s <= 1e-12 else (rot[1, 2] + rot[2, 1]) / s
    else:
        s = np.sqrt(max(1.0 + rot[2, 2] - rot[0, 0] - rot[1, 1], 0.0)) * 2.0
        qw = 0.0 if s <= 1e-12 else (rot[1, 0] - rot[0, 1]) / s
        qx = 0.0 if s <= 1e-12 else (rot[0, 2] + rot[2, 0]) / s
        qy = 0.0 if s <= 1e-12 else (rot[1, 2] + rot[2, 1]) / s
        qz = 0.25 * s
    quat = np.asarray([qw, qx, qy, qz], dtype=np.float64)
    norm = float(np.linalg.norm(quat))
    if norm <= 1e-12 or not np.all(np.isfinite(quat)):
        quat = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    else:
        quat = quat / norm
    if quat[0] < 0.0:
        quat *= -1.0
    return quat.astype(np.float32)


def _transform_schedule_to_pose7(schedule: np.ndarray) -> np.ndarray:
    arr = np.asarray(schedule, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[1:] != (4, 4):
        raise ValueError(f'transform_schedule shape 非法: {arr.shape}')
    out = np.zeros((int(arr.shape[0]), 7), dtype=np.float32)
    for frame_idx, transform in enumerate(arr):
        out[int(frame_idx), :3] = np.asarray(transform[:3, 3], dtype=np.float32)
        out[int(frame_idx), 3:7] = _rotation_matrix_to_quat_wxyz(transform[:3, :3])
    return out


def _transform_schedule_rotation_summary(schedule: np.ndarray | None, *, attach_start_frame: int | None) -> dict[str, Any]:
    if schedule is None:
        return {'available': False, 'reason': 'missing_transform_schedule'}
    arr = np.asarray(schedule, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[1:] != (4, 4) or arr.shape[0] <= 0:
        return {'available': False, 'reason': f'invalid_transform_schedule_shape:{arr.shape}'}
    attach = 0 if attach_start_frame is None else int(np.clip(int(attach_start_frame), 0, int(arr.shape[0]) - 1))
    ref_rot = np.asarray(arr[attach, :3, :3], dtype=np.float64)
    ref_xyz = np.asarray(arr[attach, :3, 3], dtype=np.float64).reshape(3)
    angle_deg = []
    for frame_idx in range(attach, int(arr.shape[0])):
        angle_deg.append(float(np.degrees(ik_utils.rotation_geodesic_distance(ref_rot, arr[frame_idx, :3, :3]))))
    xyz_delta = np.linalg.norm(np.asarray(arr[attach:, :3, 3], dtype=np.float64) - ref_xyz.reshape(1, 3), axis=1)
    return {
        'available': True,
        'frame_count': int(arr.shape[0]),
        'attach_start_frame': int(attach),
        'rotation_delta_deg_max': float(max(angle_deg) if angle_deg else 0.0),
        'rotation_delta_deg_last': float(angle_deg[-1] if angle_deg else 0.0),
        'translation_delta_m_max': float(np.max(xyz_delta) if xyz_delta.size else 0.0),
        'translation_delta_m_last': float(xyz_delta[-1] if xyz_delta.size else 0.0),
        'quat_wxyz_at_attach': _rotation_matrix_to_quat_wxyz(arr[attach, :3, :3]).tolist(),
        'quat_wxyz_last': _rotation_matrix_to_quat_wxyz(arr[-1, :3, :3]).tolist(),
    }


def _is_cbpp_realworld_conveyor_pick_source(ctx) -> bool:
    return task_orchestration_runtime_config.is_cbpp_realworld_conveyor_pick_source(ctx)


def _is_cbpp_realworld_conveyor_pick_task(ctx, task_entrypoint: str) -> bool:
    return task_orchestration_runtime_config.is_cbpp_realworld_conveyor_pick_task(ctx, task_entrypoint)


def _is_cbpp_realworld_conveyor_pick_replay_enabled(ctx) -> bool:
    return task_orchestration_runtime_config.is_cbpp_realworld_conveyor_pick_replay_enabled(ctx)


def _normalize_arm_side(arm: str | None) -> str | None:
    normalized = str(arm or '').strip().lower()
    if normalized not in {'left', 'right'}:
        return None
    return normalized


def _teleoperator_arm_name(arm: str | None) -> str | None:
    normalized = _normalize_arm_side(arm)
    if normalized is None:
        return None
    return f'teleoperator_view_{normalized}'


def _teleoperator_dual_arm_order() -> tuple[str, str]:
    return ('right', 'left')


TaskOrchestrationRuntimeConfig = task_orchestration_runtime_config.TaskOrchestrationRuntimeConfig


def _build_task_orchestration_runtime_config(ctx, adapter_config: task_adapter.TaskAdapterConfig, *, parsed_source, source_demo, tar_trans_vec) -> TaskOrchestrationRuntimeConfig:
    return task_orchestration_runtime_config.build_task_orchestration_runtime_config(
        ctx,
        adapter_config,
        parsed_source=parsed_source,
        source_demo=source_demo,
        tar_trans_vec=tar_trans_vec,
    )


@dataclass(frozen=True)
class TaskOrchestrationSceneBuildConfig:
    debug_enabled: bool
    resolved_active_arm: str
    point_cloud_target_count: int
    pointcloud_output_contract: str
    target_only_debug_include_remainder: bool
    inactive_robot_arm: str | None = None


@dataclass(frozen=True)
class TaskOrchestrationSceneBuildOps:
    pcd_divide: Callable[..., Any]
    pcd_translate: Callable[..., Any]
    source_point_cloud_for_output_frame: Callable[..., Any]
    prepare_source_pcd_for_output_frame: Callable[..., Any]
    target_role_frame_states_for_frame: Callable[..., Any]
    object_frame_states_for_frame: Callable[..., Any]
    robot_frame_states_for_frame: Callable[..., Any]
    split_left_static_points: Callable[..., Any] | None
    resample_pcd: Callable[..., Any] | None
    debugger_append: Callable[..., Any] | None
    profiler: BuildEpisodeDraftProfiler | None = None


def _resample_scene_if_needed(scene, *, target_n: int, resample_pcd: Callable[..., Any] | None, profiler: BuildEpisodeDraftProfiler | None = None, profile_prefix: str | None = None):
    if scene is None or int(target_n) <= 0 or resample_pcd is None:
        return scene
    if profiler is not None:
        profiler.record_event(
            str(profile_prefix or 'resample_scene_if_needed.input'),
            input_count=int(getattr(scene, 'shape', (0,))[0]) if getattr(scene, 'ndim', 0) >= 1 else 0,
            target_n=int(target_n),
            feature_dim=int(scene.shape[1]) if getattr(scene, 'ndim', 0) == 2 else -1,
            dtype=str(getattr(scene, 'dtype', type(scene))),
        )
    if getattr(scene, 'shape', (0,))[0] <= int(target_n):
        return scene
    return resample_pcd(scene, int(target_n), profiler=profiler, profile_prefix=profile_prefix)



class TaskOrchestrationTaskAdapter(task_adapter.TaskAdapter):
    """Task adapter for current task-orchestration augmentation tasks."""

    @property
    def task_name(self) -> str:
        return "task-orchestration"

    def build_source_parsing_config(self):
        return source_parsing.build_source_parsing_config(self.ctx)

    def build_source_parsing_ops(self):
        return source_parsing.build_source_parsing_ops(self.ctx)

    def parse_source_demo(self, demo_idx: int):
        return source_parsing.parse_multi_stage_source_demo(
            demo_idx,
            config=self.build_source_parsing_config(),
            ops=self.build_source_parsing_ops(),
        )

    def build_episode_draft(self, parsed_source, obj_trans_vec, tar_trans_vec, request_slot: int = 0, seed_retry_idx: int = 0) -> task_adapter.EpisodeDraft:
        draft_profiler = BuildEpisodeDraftProfiler(self.ctx)
        generation_orchestrator._clear_build_episode_draft_profile(self.ctx)
        draft_profiler.start()
        source_demo = parsed_source.source_demo
        seed_qpos = parsed_source.seed_qpos
        stage_plan = parsed_source.stages
        source_frame_count = int(len(source_demo['point_cloud']))
        obj_bbox = parsed_source.object_bbox
        tar_bbox = parsed_source.target_bbox
        source_demo_idx = int(parsed_source.source_demo_idx)
        request_slot = int(request_slot or 0)
        seed_retry_idx = int(seed_retry_idx or 0)
        with draft_profiler.time_block('role_runtime_normalization'):
            runtime_config = _build_task_orchestration_runtime_config(
                self.ctx,
                self.config,
                parsed_source=parsed_source,
                source_demo=source_demo,
                tar_trans_vec=tar_trans_vec,
            )
        resolved_active_arm = runtime_config.resolved_active_arm
        ee_sl = runtime_config.ee_sl
        debug_enabled = runtime_config.debug_enabled
        geometry_enhancement_enabled = runtime_config.geometry_enhancement_enabled
        geometry_enhancement_strict = runtime_config.geometry_enhancement_strict
        task_entrypoint = runtime_config.task_entrypoint
        dynamic_enhancement_enabled = runtime_config.dynamic_enhancement_enabled
        dynamic_target_probe_skip_mesh = runtime_config.dynamic_target_probe_skip_mesh
        dynamic_target_only_moving = runtime_config.dynamic_target_only_moving
        dynamic_mesh_enhancement_required = runtime_config.dynamic_mesh_enhancement_required
        robot_static_target_translation = np.asarray(runtime_config.robot_static_target_translation, dtype=np.float32)
        target_temporal_static_only = runtime_config.target_temporal_static_only
        object_temporal_modeled_only = runtime_config.object_temporal_modeled_only
        robot_articulated_active_arm_only = runtime_config.robot_articulated_active_arm_only
        object_modeled_motion1_only = runtime_config.object_modeled_motion1_only
        object_modeled_stage_scope = runtime_config.object_modeled_stage_scope
        target_only_debug_pointcloud = runtime_config.target_only_debug_pointcloud
        target_only_debug_include_remainder = runtime_config.target_only_debug_include_remainder
        robot_only_debug_pointcloud = runtime_config.robot_only_debug_pointcloud
        target_robot_new_space_debug_pointcloud = runtime_config.target_robot_new_space_debug_pointcloud
        pure_demogen_generation = runtime_config.pure_demogen_generation
        ablation_variant = str(getattr(self.ctx, 'ablation_variant', '') or '').strip().lower()
        replay_all_source_ee = _is_cbpp_realworld_conveyor_pick_task(self.ctx, task_entrypoint)
        replay_conveyor_pick_enabled = _is_cbpp_realworld_conveyor_pick_replay_enabled(self.ctx)
        cbpp_pure_edit_ablation = bool(
            replay_all_source_ee
            and replay_conveyor_pick_enabled
            and ablation_variant in {'pure_edit', 'pure-edit'}
        )
        rpc_enabled_raw = getattr(self.ctx, 'rpc_enabled', None)
        rpc_enabled_raw_str = str(rpc_enabled_raw).strip().lower() if rpc_enabled_raw is not None else ''
        if rpc_enabled_raw is None:
            rpc_enabled = False if ablation_variant in {'wo_rpc', 'wo-rpc', 'pure_edit', 'pure-edit'} else True
        elif rpc_enabled_raw_str in {'0', 'false', 'no', 'off'}:
            rpc_enabled = False
        elif rpc_enabled_raw_str in {'1', 'true', 'yes', 'on'}:
            rpc_enabled = True
        else:
            rpc_enabled = bool(rpc_enabled_raw)
        robot_pointcloud_source = str(getattr(self.ctx, 'robot_pointcloud_source', '') or '').strip().lower()
        if ablation_variant in {'wo_rpc', 'wo-rpc'} and robot_pointcloud_source == '':
            robot_pointcloud_source = 'source_observation_without_rpc'
        if cbpp_pure_edit_ablation and robot_pointcloud_source == '':
            robot_pointcloud_source = 'source_observation_without_rpc'
        wo_rpc_requested = bool(
            ablation_variant in {'wo_rpc', 'wo-rpc'}
            or (rpc_enabled is False and robot_pointcloud_source == 'source_observation_without_rpc')
        )
        wo_rpc_ablation_enabled = bool(
            replay_all_source_ee
            and replay_conveyor_pick_enabled
            and (not cbpp_pure_edit_ablation)
            and wo_rpc_requested
        )
        target_role_bbox = np.asarray(obj_bbox if (replay_all_source_ee and replay_conveyor_pick_enabled) else tar_bbox, dtype=np.float32)
        for stage_name in (
            'setup_robot_runtime',
            'build_generated_ee_xyz_schedule',
            'build_dynamic_runtime_bundle',
            'initial_dynamic_target_motion_planning',
            'build_static_target_edit_result',
            'build_modeled_object_edit_result',
            'target_only_scene_builder',
            'robot_only_scene_builder',
            'target_robot_new_space_scene_builder',
            'target_robot_new_space_reference',
            'target_robot_new_space_target_frame_states',
            'target_robot_new_space_object_frame_states',
            'target_robot_new_space_active_robot_frame_states',
            'target_robot_new_space_target_scene_concat',
            'target_robot_new_space_object_scene_concat',
            'target_robot_new_space_active_robot_scene_concat',
            'target_robot_new_space_inactive_robot_scene_concat',
            'target_robot_new_space_merge_parts',
            'target_robot_new_space_resample',
            'target_robot_new_space_debug_append',
            'metadata_handoff',
        ):
            draft_profiler.count(stage_name, 0)

        try:
            obj_static = bool(np.linalg.norm(np.asarray(obj_trans_vec, dtype=np.float32)) < 1e-6)
        except Exception:
            obj_static = False

        current_frame = 0
        traj_pcds = []
        traj_end_poses = []

        progress_callback = getattr(self.ctx, '_build_progress_callback', None)

        def _report_progress(message: str):
            if progress_callback is None:
                return
            try:
                progress_callback(str(message))
            except Exception:
                return

        replay_generated_endpose_row_override: dict[int, np.ndarray] = {}
        replay_generated_joint_state_seed_override: dict[int, np.ndarray] = {}

        def _extract_source_joint_state_row(frame_idx: int) -> np.ndarray | None:
            replay_override = replay_generated_joint_state_seed_override.get(int(frame_idx), None)
            if replay_override is not None:
                return np.asarray(replay_override, dtype=np.float32).reshape(-1)
            src_joint = getattr(self.ctx, '_source_joint_state', None)
            if src_joint is None:
                src_joint = source_demo.get('joint_state', None)
            if isinstance(src_joint, dict):
                src_joint = src_joint.get('vector', None)
            if src_joint is None:
                return None
            arr = np.asarray(src_joint, dtype=np.float32)
            if arr.ndim != 2 or int(arr.shape[0]) <= 0:
                return None
            source_idx = int(frame_idx)
            try:
                if replay_all_source_ee:
                    source_idx = _cached_source_frame_idx_for_output_frame(int(frame_idx))
            except Exception:
                source_idx = int(frame_idx)
            if source_idx < 0 or source_idx >= int(arr.shape[0]):
                return None
            return np.asarray(arr[int(source_idx)], dtype=np.float32).reshape(-1)
        def _extract_source_joint_state_gripper_row(frame_idx: int) -> float | None:
            row = _extract_source_joint_state_row(int(frame_idx))
            if row is None:
                return None
            joint_state_row = np.asarray(row, dtype=np.float32).reshape(-1)
            if joint_state_row.shape[0] >= 14:
                return float(joint_state_row[13])
            if joint_state_row.shape[0] >= 7:
                return float(joint_state_row[6])
            return None


        _report_progress('setup_robot_runtime')
        with draft_profiler.time_block('setup_robot_runtime'):
            robot_scene_runtime_bundle = robot_scene_runtime.build_robot_scene_runtime_bundle(
                self.ctx,
                enabled=robot_articulated_active_arm_only,
                resolved_active_arm=str(resolved_active_arm),
                seed_qpos=seed_qpos,
                robot_only_debug_pointcloud=bool(robot_only_debug_pointcloud),
                geometry_enhancement_strict=bool(geometry_enhancement_strict),
            )
            robot_articulated_runtime = robot_scene_runtime_bundle.runtime
            active_robot_entity = robot_scene_runtime_bundle.active_robot_entity

        target_debugger = target_flow_debug.TargetFlowDebugger(
            self.ctx,
            enabled=debug_enabled,
            source_demo_idx=source_demo_idx,
            target_bbox=target_role_bbox,
            resolved_active_arm=resolved_active_arm,
        )
        print_keyframe_mesh_reg = _env_flag_enabled('DYNAMICAUG_PRINT_KEYFRAME_MESH_REG')

        def _emit_keyframe_mesh_registration(role_name: str, modeled_result, *, cache_hit: bool, sampling_mode_override: str):
            return task_orchestration_mesh_debug.emit_keyframe_mesh_registration(
                role_name,
                modeled_result,
                cache_hit=cache_hit,
                sampling_mode_override=sampling_mode_override,
                enabled=print_keyframe_mesh_reg,
            )

        target_static_model_cache_hit = False
        target_dynamic_model_cache_hit = False
        object_modeled_model_cache_hit = False
        target_static_asset = None
        target_dynamic_asset = None
        object_modeled_asset = None
        target_dynamic_pivot_meta: dict[str, Any] = {
            'target_dynamic_pivot_source': 'not_built',
            'target_dynamic_pivot_world_xyz': None,
        }
        extra_static_scene_roles = tuple(
            str(role)
            for role in list(getattr(self.ctx, 'extra_static_scene_roles', []) or [])
            if role is not None and str(role).strip() != ''
        ) if _is_cbpp_realworld_conveyor_pick_task(self.ctx, task_entrypoint) else ()
        require_keyframe_mesh_model = _is_cbpp_realworld_conveyor_pick_task(self.ctx, task_entrypoint) and not cbpp_pure_edit_ablation
        extra_static_scene_model_cache_hits: dict[str, bool] = {}
        extra_static_scene_assets: dict[str, role_geometry_edit.RoleGeometryAsset] = {}
        extra_static_scene_edit_results: dict[str, role_geometry_edit.RoleGeometryEditResult] = {}
        extra_static_scene_bboxes: dict[str, np.ndarray] = {}

        def _require_keyframe_mesh_model(role_name: str, modeled_result):
            return task_orchestration_mesh_debug.require_keyframe_mesh_model(
                role_name,
                modeled_result,
                required=require_keyframe_mesh_model,
            )

        def _source_pointcloud_asset_center(role_pcd: np.ndarray, role_bbox: np.ndarray | None = None) -> np.ndarray:
            arr = np.asarray(role_pcd, dtype=np.float32)
            if role_bbox is not None:
                bbox_arr = np.asarray(role_bbox, dtype=np.float32)
                if bbox_arr.shape == (2, 3) and np.all(np.isfinite(bbox_arr)):
                    return np.asarray((bbox_arr[0] + bbox_arr[1]) * 0.5, dtype=np.float32)
            if arr.ndim != 2 or arr.shape[0] <= 0 or arr.shape[1] < 3:
                return np.zeros((3,), dtype=np.float32)
            xyz = np.asarray(arr[:, :3], dtype=np.float32)
            finite = np.all(np.isfinite(xyz), axis=1)
            if not np.any(finite):
                return np.zeros((3,), dtype=np.float32)
            return np.asarray(np.mean(xyz[finite], axis=0), dtype=np.float32)

        def _build_source_pointcloud_role_asset(role_name: str, role_pcd: np.ndarray, role_bbox: np.ndarray | None = None) -> tuple[role_geometry_edit.RoleGeometryAsset, np.ndarray]:
            """Pure Edit 只搬运源观测点云；这里把世界点云局部化，保留后续 stage schedule 语义。"""
            role = str(role_name)
            source_pcd = np.asarray(role_pcd, dtype=np.float32)
            if source_pcd.ndim != 2 or source_pcd.shape[0] <= 0 or source_pcd.shape[1] < 3:
                raise ValueError(f'{role} source pointcloud 为空，无法构造 Pure Edit role asset。')
            source_center_world = _source_pointcloud_asset_center(source_pcd, role_bbox)
            local_pcd = np.asarray(source_pcd, dtype=np.float32).copy()
            local_pcd[:, :3] = np.asarray(local_pcd[:, :3] - source_center_world.reshape(1, 3), dtype=np.float32)
            asset = role_geometry_edit.build_role_geometry_asset(
                role,
                local_pcd,
                anchor_frame_idx=0,
                renderable_mesh=None,
                meta={
                    'source_demo_idx': int(source_demo_idx),
                    'source_bbox': None if role_bbox is None else np.asarray(role_bbox, dtype=np.float32).tolist(),
                    'source_center_world_xyz': np.asarray(source_center_world, dtype=np.float32).tolist(),
                    'modeling_kind': 'source_pointcloud_role_geometry_asset',
                    'geometry_source': 'source_pointcloud',
                    'ablation_variant': 'pure_edit',
                    'icp_enabled': False,
                    'mesh_enhancement_enabled': False,
                    'renderable_mesh_enabled': False,
                },
            )
            return asset, np.asarray(source_center_world, dtype=np.float32)

        def _static_center_transform(center_world_xyz: np.ndarray) -> np.ndarray:
            transform = np.eye(4, dtype=np.float32)
            transform[:3, 3] = np.asarray(center_world_xyz, dtype=np.float32).reshape(3)
            return transform

        def _source_pointcloud_modeling_report(role_name: str, role_pcd: np.ndarray, role_bbox: np.ndarray | None, center_world: np.ndarray) -> dict[str, Any]:
            return {
                'role': str(role_name),
                'source_demo_idx': int(source_demo_idx),
                'source_pointcloud_count': int(np.asarray(role_pcd).shape[0]),
                'source_bbox': None if role_bbox is None else np.asarray(role_bbox, dtype=np.float32).tolist(),
                'source_center_world_xyz': np.asarray(center_world, dtype=np.float32).tolist(),
                'geometry_source': 'source_pointcloud',
                'icp_enabled': False,
                'mesh_enhancement_enabled': False,
                'renderable_mesh_enabled': False,
                'ablation_variant': 'pure_edit',
            }

        def _build_generated_ee_xyz_schedule() -> np.ndarray:
            return task_orchestration_ee_schedule.build_generated_ee_xyz_schedule(
                frame_count=source_frame_count,
                source_demo=source_demo,
                stage_plan=stage_plan,
                ee_slice=ee_sl,
                robot_static_target_translation=np.asarray(robot_static_target_translation, dtype=np.float32),
                plan_initial_dynamic_target_motion=_plan_initial_dynamic_target_motion,
                active_ee_rpy_schedule=np.asarray(active_ee_rpy_schedule, dtype=np.float32),
                compose_generated_endpose_seed_row=_compose_generated_endpose_seed_row,
                ctx=self.ctx,
                resolved_active_arm=str(resolved_active_arm),
                profiler=draft_profiler,
            )


        def _build_static_target_edit_result():
            nonlocal target_static_model_cache_hit, target_static_asset
            target_modeling_input = parsed_source.target_modeling_input
            if target_modeling_input is None:
                raise ValueError('target_modeling_input 缺失，无法初始化 BBHL target 静止时序编辑。')

            target_keyframe = target_modeling_input.keyframe
            sampling_mode_override = str(getattr(self.ctx, 'geometry_enhancement_target_keyframe_sampling_mode', '') or '').strip().lower() or 'full_surface'
            anchor_transform = np.eye(4, dtype=np.float32)
            anchor_transform[:3, 3] = np.asarray(tar_trans_vec, dtype=np.float32)
            modeled_target, cache_hit = geometry_enhancement.get_cached_keyframe_role_model(
                self.ctx,
                target_modeling_input,
                sampling_mode_override=sampling_mode_override,
                debug_hook=target_debugger.make_stage_debug_hook('target-keyframe', int(target_keyframe.frame_idx)),
            )
            target_static_model_cache_hit = bool(cache_hit)
            target_static_asset = modeled_target.asset
            request = role_geometry_edit.build_role_geometry_edit_request(
                modeled_target.asset,
                frame_count=len(source_demo['point_cloud']),
                stage_plan=stage_plan,
                edit_mode='static_world_pose',
                static_world_pose=anchor_transform,
                allow_source_frame_geometry=False,
                attachment='world_static',
                meta={
                    'semantic': 'target-static-from-keyframe',
                    'canonical_model_cache_hit': bool(cache_hit),
                    'sampling_mode_override': str(sampling_mode_override),
                    'modeling_report': modeled_target.to_dict(),
                },
            )
            result = role_geometry_edit.edit_role_geometry_over_episode(self.ctx, request)
            target_debugger.append(
                'target-keyframe',
                0,
                'target_static_role_edit_initialized',
                enhanced_target_frame0_count=int(modeled_target.modeled_pcd.shape[0]),
                initial_world_target_count=int(modeled_target.modeled_pcd.shape[0]),
                canonical_model_cache_hit=bool(cache_hit),
                sampling_mode_override=str(sampling_mode_override),
                modeled_target=modeled_target.to_dict(),
                report=result.report.to_dict(),
            )
            _emit_keyframe_mesh_registration(
                'target',
                modeled_target,
                cache_hit=bool(cache_hit),
                sampling_mode_override=str(sampling_mode_override),
            )
            return result

        def _build_extra_static_scene_role_edit_result(role_name: str):
            role = str(role_name)
            frame0_pcd = np.asarray(source_demo['point_cloud'][0], dtype=np.float32)
            role_pcd = np.asarray(self.ctx.get_objects_pcd_from_sam_mask(frame0_pcd, source_demo_idx, role, frame_idx=0), dtype=np.float32)
            selection_scene_pcd = np.asarray(frame0_pcd, dtype=np.float32)
            if source_parsing.uses_realworld_rgbd_mask_icp(self.ctx):
                role_pcd = np.asarray(source_parsing.get_realworld_rgbd_mask_role_pcd(self.ctx, source_demo_idx, role, frame_idx=0, target_n=512), dtype=np.float32)
                selection_scene_pcd = np.asarray(source_parsing.get_realworld_rgbd_full_scene_pcd(self.ctx, frame_idx=0), dtype=np.float32)
            if role_pcd.ndim != 2 or role_pcd.shape[0] <= 0:
                raise ValueError(f'{role} frame0 mask 点云为空，无法初始化静态 scene role。')
            role_bbox = np.asarray(
                self.ctx.pcd_bbox(
                    role_pcd,
                    relax=not _is_cbpp_realworld_conveyor_pick_task(self.ctx, task_entrypoint),
                ),
                dtype=np.float32,
            )
            if cbpp_pure_edit_ablation:
                asset, center_world = _build_source_pointcloud_role_asset(role, role_pcd, role_bbox)
                request = role_geometry_edit.build_role_geometry_edit_request(
                    asset,
                    frame_count=len(source_demo['point_cloud']),
                    stage_plan=stage_plan,
                    edit_mode='static_world_pose',
                    static_world_pose=_static_center_transform(center_world),
                    allow_source_frame_geometry=False,
                    attachment='world_static_source_pointcloud',
                    meta={
                        'semantic': f'{role}-static-scene-role-from-source-pointcloud',
                        'canonical_model_cache_hit': False,
                        'sampling_mode_override': 'source_pointcloud_no_icp',
                        'modeling_report': _source_pointcloud_modeling_report(role, role_pcd, role_bbox, center_world),
                        'source_bbox': np.asarray(role_bbox, dtype=np.float32).tolist(),
                        'ablation_variant': 'pure_edit',
                        'icp_enabled': False,
                        'mesh_enhancement_enabled': False,
                    },
                )
                result = role_geometry_edit.edit_role_geometry_over_episode(self.ctx, request)
                extra_static_scene_model_cache_hits[role] = False
                extra_static_scene_assets[role] = asset
                extra_static_scene_edit_results[role] = result
                extra_static_scene_bboxes[role] = role_bbox
                target_debugger.append(
                    f'{role}-keyframe',
                    0,
                    'extra_static_scene_role_edit_initialized_source_pointcloud',
                    role=role,
                    canonical_model_cache_hit=False,
                    sampling_mode_override='source_pointcloud_no_icp',
                    modeled_role=_source_pointcloud_modeling_report(role, role_pcd, role_bbox, center_world),
                    report=result.report.to_dict(),
                    source_bbox=np.asarray(role_bbox, dtype=np.float32).tolist(),
                    ablation_variant='pure_edit',
                )
                return result
            keyframe = source_parsing.RoleKeyframeObservation(
                role=role,
                frame_idx=0,
                point_cloud=role_pcd,
                bbox=role_bbox,
                source_demo_idx=int(source_demo_idx),
                meta={
                    'semantic': f'{role}-static-scene-keyframe-frame0',
                },
            )
            modeling_input = source_parsing.RoleModelingInput(
                role=role,
                keyframe=keyframe,
                selection_scene_pcd=selection_scene_pcd,
                source_demo_idx=int(source_demo_idx),
                meta={
                    'semantic': f'{role}-static-scene-modeling-input-frame0',
                },
            )
            sampling_mode_override = str(getattr(self.ctx, 'geometry_enhancement_target_keyframe_sampling_mode', '') or '').strip().lower() or 'full_surface'
            modeled_role, cache_hit = geometry_enhancement.get_cached_keyframe_role_model(
                self.ctx,
                modeling_input,
                sampling_mode_override=sampling_mode_override,
                debug_hook=target_debugger.make_stage_debug_hook(f'{role}-keyframe', int(keyframe.frame_idx)),
            )
            _require_keyframe_mesh_model(role, modeled_role)
            request = role_geometry_edit.build_role_geometry_edit_request(
                modeled_role.asset,
                frame_count=len(source_demo['point_cloud']),
                stage_plan=stage_plan,
                edit_mode='static_world_pose',
                static_world_pose=np.eye(4, dtype=np.float32),
                allow_source_frame_geometry=False,
                attachment='world_static',
                meta={
                    'semantic': f'{role}-static-scene-role-from-keyframe',
                    'canonical_model_cache_hit': bool(cache_hit),
                    'sampling_mode_override': str(sampling_mode_override),
                    'modeling_report': modeled_role.to_dict(),
                    'source_bbox': np.asarray(role_bbox, dtype=np.float32).tolist(),
                },
            )
            result = role_geometry_edit.edit_role_geometry_over_episode(self.ctx, request)
            extra_static_scene_model_cache_hits[role] = bool(cache_hit)
            extra_static_scene_assets[role] = modeled_role.asset
            extra_static_scene_edit_results[role] = result
            extra_static_scene_bboxes[role] = role_bbox
            target_debugger.append(
                f'{role}-keyframe',
                0,
                'extra_static_scene_role_edit_initialized',
                role=role,
                canonical_model_cache_hit=bool(cache_hit),
                sampling_mode_override=str(sampling_mode_override),
                modeled_role=modeled_role.to_dict(),
                report=result.report.to_dict(),
                source_bbox=np.asarray(role_bbox, dtype=np.float32).tolist(),
            )
            _emit_keyframe_mesh_registration(
                role,
                modeled_role,
                cache_hit=bool(cache_hit),
                sampling_mode_override=str(sampling_mode_override),
            )
            return result

        def _extra_static_scene_role_frame_states_for_frame(frame_idx: int):
            states = []
            frame_idx_clamped = int(max(frame_idx, 0))
            for role in extra_static_scene_roles:
                result = extra_static_scene_edit_results.get(str(role), None)
                if result is None:
                    continue
                role_states = list(getattr(result, 'frame_states', []) or ())
                if len(role_states) == 0:
                    continue
                state_idx = min(frame_idx_clamped, len(role_states) - 1)
                states.append(role_states[state_idx])
            return states

        def _sample_initial_target_yaw_rad() -> float:
            return float(np.random.uniform(-np.pi, np.pi))

        def _build_target_centered_world_transform(
            translation: np.ndarray,
            rotation: np.ndarray | None = None,
            pivot_world: np.ndarray | None = None,
        ) -> np.ndarray:
            translation_vec = np.asarray(translation, dtype=np.float32).reshape(3)
            transform = np.eye(4, dtype=np.float32)
            if rotation is None:
                transform[:3, 3] = translation_vec
                return transform

            rotation_mat = np.asarray(rotation, dtype=np.float32).reshape(3, 3)
            pivot_vec = np.zeros((3,), dtype=np.float32) if pivot_world is None else np.asarray(pivot_world, dtype=np.float32).reshape(3)
            transform[:3, :3] = rotation_mat
            transform[:3, 3] = translation_vec + pivot_vec - rotation_mat @ pivot_vec
            return transform

        def _target_top_anchor_world() -> np.ndarray:
            bbox_source = obj_bbox if (replay_all_source_ee and replay_conveyor_pick_enabled) else tar_bbox
            bbox = np.asarray(bbox_source, dtype=np.float32)
            center = np.asarray((bbox[0] + bbox[1]) * 0.5, dtype=np.float32)
            center[2] = float(bbox[1, 2])
            return center

        def _anchor_from_pcd_top_center(pcd: np.ndarray, *, fallback_z: float) -> np.ndarray | None:
            arr = np.asarray(pcd, dtype=np.float32)
            if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 3:
                return None
            xyz = np.asarray(arr[:, :3], dtype=np.float32)
            finite = np.all(np.isfinite(xyz), axis=1)
            if not np.any(finite):
                return None
            xyz = xyz[finite]
            anchor = np.asarray(np.mean(xyz[:, :3], axis=0), dtype=np.float32)
            # BBHD 的对齐只依赖 XY；Z 保持旧 top-anchor 语义，避免顺手改变 target mesh pivot。
            anchor[2] = float(fallback_z)
            return anchor

        def _resolve_target_alignment_anchor_world() -> tuple[np.ndarray, dict[str, Any]]:
            bbox_anchor = np.asarray(_target_top_anchor_world(), dtype=np.float32).reshape(3)
            meta: dict[str, Any] = {
                'source_target_anchor_source': 'bbox_top_center',
                'source_target_bbox_top_anchor_world_xyz': bbox_anchor.tolist(),
                'source_target_icp_anchor_world_xyz': None,
                'source_target_icp_anchor_delta_from_bbox_xyz': [0.0, 0.0, 0.0],
                'target_icp_world_transform_available': False,
            }
            if not source_parsing.uses_realworld_rgbd_mask_icp(self.ctx):
                return bbox_anchor, meta
            target_modeling_input = parsed_source.target_modeling_input
            if target_modeling_input is None:
                meta['source_target_anchor_source'] = 'bbox_top_center_fallback_no_target_modeling_input'
                return bbox_anchor, meta
            try:
                target_keyframe = target_modeling_input.keyframe
                sampling_mode_override = str(getattr(self.ctx, 'geometry_enhancement_target_keyframe_sampling_mode', '') or '').strip().lower() or 'full_surface'
                modeled_target, cache_hit = geometry_enhancement.get_cached_keyframe_role_model(
                    self.ctx,
                    target_modeling_input,
                    sampling_mode_override=sampling_mode_override,
                    debug_hook=target_debugger.make_stage_debug_hook('target-alignment-anchor', int(target_keyframe.frame_idx)),
                )
                anchor = _anchor_from_pcd_top_center(
                    np.asarray(modeled_target.modeled_pcd, dtype=np.float32),
                    fallback_z=float(bbox_anchor[2]),
                )
                if anchor is None:
                    meta['source_target_anchor_source'] = 'bbox_top_center_fallback_empty_icp_model'
                    return bbox_anchor, meta
                enhancement_result = getattr(modeled_target, 'enhancement_result', None)
                world_transform = None if enhancement_result is None else getattr(enhancement_result, 'world_transform', None)
                icp_transform = None if enhancement_result is None else getattr(enhancement_result, 'icp_transform', None)
                delta = np.asarray(anchor - bbox_anchor, dtype=np.float32)
                meta.update({
                    'source_target_anchor_source': 'icp_modeled_target_anchor',
                    'source_target_icp_anchor_world_xyz': anchor.tolist(),
                    'source_target_icp_anchor_delta_from_bbox_xyz': delta.tolist(),
                    'target_icp_world_transform_available': bool(world_transform is not None),
                    'target_icp_transform_available': bool(icp_transform is not None),
                    'target_alignment_model_cache_hit': bool(cache_hit),
                    'target_alignment_sampling_mode_override': str(sampling_mode_override),
                    'target_alignment_modeling_report': modeled_target.to_dict(),
                })
                return anchor.astype(np.float32), meta
            except Exception as exc:
                meta.update({
                    'source_target_anchor_source': 'bbox_top_center_fallback_icp_anchor_error',
                    'target_alignment_anchor_error': repr(exc),
                })
                if geometry_enhancement_strict:
                    raise
                return bbox_anchor, meta

        def _replay_conveyor_pick_role_flags(frame_idx: int, stage_name: str) -> tuple[bool, bool]:
            del stage_name
            if not (replay_all_source_ee and replay_conveyor_pick_enabled and replay_conveyor_pick_global_indices is not None):
                return False, False
            attach_idx = int(replay_conveyor_pick_global_indices.get('attach', 10**9))
            release_idx = int(replay_conveyor_pick_global_indices.get('release', 10**9))
            if int(frame_idx) < int(attach_idx):
                return True, False
            if int(frame_idx) >= int(release_idx):
                return True, False
            return False, True

        def _replay_conveyor_pick_stage_name(frame_idx: int, fallback_stage_name: str) -> str:
            if not (replay_all_source_ee and replay_conveyor_pick_enabled and replay_conveyor_pick_stage_frames is not None):
                return str(fallback_stage_name)
            for _name, (_start, _end) in replay_conveyor_pick_stage_frames.items():
                if int(_start) <= int(frame_idx) < int(_end):
                    return str(_name)
            return str(fallback_stage_name)

        def _replay_conveyor_pick_semantic_stage_name(frame_idx: int, fallback_stage_name: str) -> str:
            """把 replay conveyor-pick 的粗阶段名细分成真正驱动 scene role 的语义阶段名。

            replay_conveyor_pick_stage_frames 里只有 interact1 / interact2 这类粗窗口；
            但 object/target 单实例切 role 依赖的是 interact1_attached / interact2_attached
            这类细分名字。这里统一在 runtime 入口把粗名字映射成语义子阶段，避免
            recover2 正常、而 interact1/2 attached 段因为拿不到正确 stage key 而消失。
            """
            coarse_stage_name = _replay_conveyor_pick_stage_name(frame_idx, fallback_stage_name)
            if not (replay_all_source_ee and replay_conveyor_pick_enabled and replay_conveyor_pick_global_indices is not None):
                return str(coarse_stage_name)
            attach_idx = int(replay_conveyor_pick_global_indices.get('attach', 10**9))
            release_idx = int(replay_conveyor_pick_global_indices.get('release', 10**9))
            if str(coarse_stage_name) == 'interact1':
                return 'interact1_pre_attach' if int(frame_idx) < int(attach_idx) else 'interact1_attached'
            if str(coarse_stage_name) == 'interact2':
                return 'interact2_attached' if int(frame_idx) < int(release_idx) else 'interact2_post_release'
            return str(coarse_stage_name)

        initial_dynamic_target_motion_plan = None
        initial_target_yaw_rad = _sample_initial_target_yaw_rad()
        replay_conveyor_pick_schedule_debug: dict[str, Any] | None = None

        def _plan_replay_conveyor_pick_geometry():
            nonlocal replay_conveyor_pick_schedule_debug, replay_generated_endpose_row_override, replay_generated_joint_state_seed_override
            if not (replay_all_source_ee and replay_conveyor_pick_enabled and replay_conveyor_pick_stage_frames is not None and replay_conveyor_pick_global_indices is not None and replay_conveyor_pick_params is not None):
                return None
            if replay_conveyor_pick_schedule_debug is not None:
                return replay_conveyor_pick_schedule_debug
            if parsed_source.object_modeling_input is None and not cbpp_pure_edit_ablation:
                return None

            object_modeling_input = parsed_source.object_modeling_input
            if cbpp_pure_edit_ablation:
                object_source_pcd = np.asarray(parsed_source.object_pcd, dtype=np.float32)
                object_asset, object_source_center_world = _build_source_pointcloud_role_asset('object', object_source_pcd, obj_bbox)
                cache_hit = False
                sampling_mode_override = 'source_pointcloud_no_icp'
                object_modeling_report = _source_pointcloud_modeling_report('object', object_source_pcd, obj_bbox, object_source_center_world)
            else:
                sampling_mode_override = str(getattr(self.ctx, 'geometry_enhancement_object_keyframe_sampling_mode', '') or '').strip().lower() or 'full_surface'
                modeled_object, cache_hit = geometry_enhancement.get_cached_keyframe_role_model(
                    self.ctx,
                    object_modeling_input,
                    sampling_mode_override=sampling_mode_override,
                    debug_hook=target_debugger.make_stage_debug_hook('replay-conveyor-object-keyframe', int(object_modeling_input.keyframe.frame_idx)),
                )
                _require_keyframe_mesh_model('object', modeled_object)
                object_asset = modeled_object.asset
                object_modeling_report = modeled_object.to_dict()
            object_anchor_xyz = np.mean(np.asarray(object_asset.point_cloud_local[:, :3], dtype=np.float32), axis=0)
            object_contact_point_local = None
            if not cbpp_pure_edit_ablation:
                object_contact_point_local = object_attachment_mainline.resolve_modeled_object_contact_point_local(
                    self.ctx,
                    modeled_object=modeled_object,
                    asset=object_asset,
                    role='object',
                )
            if object_contact_point_local is None:
                object_contact_point_local = np.asarray(object_anchor_xyz, dtype=np.float32)
            object_center_local = np.asarray(object_anchor_xyz, dtype=np.float32).reshape(3)
            object_bottom_center_local = np.asarray(object_center_local, dtype=np.float32).copy()
            try:
                object_bottom_center_local[2] = float(np.min(np.asarray(object_asset.point_cloud_local, dtype=np.float32)[:, 2]))
            except Exception:
                pass
            center_offset_from_bottom = np.asarray(object_center_local - object_bottom_center_local, dtype=np.float32)

            frame_count = int(generated_ee_xyz_schedule.shape[0])
            if frame_count <= 0:
                return None
            source_len = int(np.asarray(getattr(parsed_source, 'source_ee_xyz_schedule'), dtype=np.float32).shape[0])
            source_end_pose_arr = np.asarray(source_demo['end_pose'], dtype=np.float32)
            source_rotation_raw = np.asarray(getattr(parsed_source, 'source_ee_rotation_schedule'), dtype=np.float32)
            source_rotation_is_quat = bool(source_rotation_raw.ndim == 2 and source_rotation_raw.shape[1] == 4)
            frame_dt = max(float(getattr(self.ctx, 'dynamic_reference_scene_timestep', 1.0 / 250.0) or (1.0 / 250.0)) * float(getattr(self.ctx, 'dynamic_reference_save_freq', 30) or 30), 1e-6)

            pregrasp_x0 = float(replay_conveyor_pick_params.get('pregrasp_x0_m', 0.0))
            pregrasp_y0 = float(replay_conveyor_pick_params.get('pregrasp_y0_m', 0.0))
            pregrasp_speed = float(replay_conveyor_pick_params.get('pregrasp_speed_m_per_frame', 0.0))
            pregrasp_center = np.asarray([
                pregrasp_x0 + center_offset_from_bottom[0],
                pregrasp_y0 + center_offset_from_bottom[1],
                float(replay_conveyor_pick_params['bottom_center_z_m']) + center_offset_from_bottom[2],
            ], dtype=np.float32)

            def _rotation_for_output_frame_local(frame_idx: int) -> np.ndarray:
                source_idx = _cached_source_frame_idx_for_output_frame(int(frame_idx))
                if source_rotation_raw.ndim != 2 or source_rotation_raw.shape[0] == 0:
                    return np.eye(3, dtype=np.float32)
                rot_idx = min(max(int(source_idx), 0), source_rotation_raw.shape[0] - 1)
                if source_rotation_is_quat:
                    quat = np.asarray(source_rotation_raw[rot_idx], dtype=np.float32).reshape(-1)
                    if quat.shape[0] == 4:
                        norm = float(np.linalg.norm(quat))
                        if norm > 1e-8:
                            return np.asarray(ik_utils.quat2mat(quat / norm), dtype=np.float32)
                    return np.eye(3, dtype=np.float32)
                if source_rotation_raw.shape[1] >= 3:
                    rpy = np.asarray(source_rotation_raw[rot_idx, :3], dtype=np.float32).reshape(3)
                    return np.asarray(ik_utils.euler_xyz_to_rot(float(rpy[0]), float(rpy[1]), float(rpy[2])), dtype=np.float32)
                return np.eye(3, dtype=np.float32)

            def _compose_center_transform(center_world_xyz: np.ndarray, rotation: np.ndarray | None = None) -> np.ndarray:
                rot = np.eye(3, dtype=np.float32) if rotation is None else np.asarray(rotation, dtype=np.float32).reshape(3, 3)
                transform = np.eye(4, dtype=np.float32)
                transform[:3, :3] = rot
                transform[:3, 3] = np.asarray(center_world_xyz, dtype=np.float32).reshape(3) - rot @ object_center_local
                return transform

            object_transform_schedule = np.repeat(np.eye(4, dtype=np.float32)[None, ...], frame_count, axis=0)
            target_transform_schedule = np.repeat(np.eye(4, dtype=np.float32)[None, ...], frame_count, axis=0)
            target_translation_schedule = np.zeros((frame_count, 3), dtype=np.float32)
            generated_end_pose_rows: list[np.ndarray] = []
            recover1_block_world_schedule = np.asarray(replay_conveyor_pick_params.get('recover1_block_world_schedule', np.zeros((0, 3), dtype=np.float32)), dtype=np.float32).reshape(-1, 3)
            follow1_block_world_schedule = np.asarray(replay_conveyor_pick_params.get('follow1_block_world_schedule', np.zeros((0, 3), dtype=np.float32)), dtype=np.float32).reshape(-1, 3)
            interact1_pre_attach_block_world_schedule = np.asarray(replay_conveyor_pick_params.get('interact1_pre_attach_block_world_schedule', np.zeros((0, 3), dtype=np.float32)), dtype=np.float32).reshape(-1, 3)
            replay_generated_ee_xyz_schedule = np.asarray(
                replay_conveyor_pick_params.get('generated_ee_xyz_schedule', generated_ee_xyz_schedule),
                dtype=np.float32,
            )
            if int(replay_generated_ee_xyz_schedule.shape[0]) != int(frame_count):
                replay_generated_ee_xyz_schedule = np.asarray(generated_ee_xyz_schedule, dtype=np.float32)
            generated_end_pose_rows: list[np.ndarray] = []
            generated_endpose_reference_source_frames: list[int] = []
            pre_attach_interact1_count = int(interact1_pre_attach_block_world_schedule.shape[0])
            release_center_world = None
            active_ee_rotation_schedule_for_attachment = np.repeat(np.eye(3, dtype=np.float32)[None, ...], int(frame_count), axis=0)
            for _frame_idx in range(int(frame_count)):
                active_ee_rotation_schedule_for_attachment[int(_frame_idx)] = _rotation_for_output_frame_local(int(_frame_idx))
            if int(pre_attach_interact1_count) > 0 and int(interact1_pre_attach_block_world_schedule.shape[0]) >= int(pre_attach_interact1_count):
                attach_seed_world = np.asarray(interact1_pre_attach_block_world_schedule[int(pre_attach_interact1_count) - 1], dtype=np.float32)
            elif int(follow1_block_world_schedule.shape[0]) > 0:
                attach_seed_world = np.asarray(follow1_block_world_schedule[-1], dtype=np.float32)
            else:
                attach_seed_world = np.asarray(pregrasp_center, dtype=np.float32)
            attachment_result = object_attachment_mainline.build_object_attachment_schedule(
                generated_ee_xyz_schedule=np.asarray(replay_generated_ee_xyz_schedule, dtype=np.float32),
                object_contact_point_local=np.asarray(object_contact_point_local, dtype=np.float32),
                object_center_local=np.asarray(object_center_local, dtype=np.float32),
                object_attach_start_frame=int(replay_conveyor_pick_global_indices['attach']),
                active_ee_rotation_schedule=np.asarray(active_ee_rotation_schedule_for_attachment, dtype=np.float32),
                stage_plan=type('ReplayConveyorPickAttachmentStagePlan', (), {
                    'motion_1': type('FrameWindow', (), {'start': 0, 'end': int(replay_conveyor_pick_global_indices['attach'])})(),
                    'skill_1': type('FrameWindow', (), {'start': int(replay_conveyor_pick_global_indices['attach']), 'end': int(frame_count)})(),
                })(),
            )
            attachment_transform_schedule = np.asarray(attachment_result.transform_schedule, dtype=np.float32)
            attachment_center_world_schedule = np.asarray(attachment_result.object_center_world_schedule, dtype=np.float32)
            attach_frame_idx = int(replay_conveyor_pick_global_indices['attach'])
            if int(attachment_transform_schedule.shape[0]) > int(attach_frame_idx):
                current_attach_center_world = np.asarray(
                    attachment_center_world_schedule[int(attach_frame_idx)],
                    dtype=np.float32,
                ).reshape(3)
                attachment_world_translation_delta = np.asarray(
                    attach_seed_world - current_attach_center_world,
                    dtype=np.float32,
                ).reshape(3)
                attachment_transform_schedule[int(attach_frame_idx):, :3, 3] = np.asarray(
                    attachment_transform_schedule[int(attach_frame_idx):, :3, 3] + attachment_world_translation_delta[None, :],
                    dtype=np.float32,
                )

            for frame_idx in range(frame_count):
                stage_name = _replay_conveyor_pick_semantic_stage_name(frame_idx, 'replay_conveyor_pick')
                source_idx = _cached_source_frame_idx_for_output_frame(frame_idx)
                source_row_idx = int(source_idx)
                source_row = np.asarray(source_end_pose_arr[min(max(int(source_row_idx), 0), max(source_end_pose_arr.shape[0] - 1, 0))], dtype=np.float32).copy()
                new_end_pose_xyz = np.asarray(replay_generated_ee_xyz_schedule[int(frame_idx)], dtype=np.float32)
                source_row = robot_articulation_runtime.compose_generated_endpose_row(source_row, ee_sl, new_end_pose_xyz)
                source_xyz = np.asarray(new_end_pose_xyz, dtype=np.float32).reshape(3)
                source_rot = _rotation_for_output_frame_local(frame_idx)
                attached_center_world = None

                if stage_name == 'recover1':
                    local_idx = int(frame_idx - replay_conveyor_pick_stage_frames['recover1'][0])
                    block_center_world = np.asarray(recover1_block_world_schedule[min(max(local_idx, 0), max(int(recover1_block_world_schedule.shape[0]) - 1, 0))], dtype=np.float32)
                elif stage_name == 'follow1':
                    local_idx = int(frame_idx - replay_conveyor_pick_stage_frames['follow1'][0])
                    block_center_world = np.asarray(follow1_block_world_schedule[min(max(local_idx, 0), max(int(follow1_block_world_schedule.shape[0]) - 1, 0))], dtype=np.float32)
                elif stage_name == 'interact1_pre_attach':
                    local_idx = int(frame_idx - replay_conveyor_pick_stage_frames['interact1'][0])
                    block_center_world = np.asarray(
                        interact1_pre_attach_block_world_schedule[
                            min(max(local_idx, 0), max(int(interact1_pre_attach_block_world_schedule.shape[0]) - 1, 0))
                        ],
                        dtype=np.float32,
                    )
                elif stage_name in {'interact1_attached', 'recover2', 'interact2_attached'}:
                    object_transform_schedule[frame_idx] = np.asarray(attachment_transform_schedule[int(frame_idx)], dtype=np.float32)
                    block_center_world = np.asarray(
                        object_transform_schedule[frame_idx][:3, :3] @ object_center_local + object_transform_schedule[frame_idx][:3, 3],
                        dtype=np.float32,
                    )
                elif stage_name == 'interact2_post_release':
                    if release_center_world is None:
                        release_transform = np.asarray(attachment_transform_schedule[max(int(frame_idx) - 1, 0)], dtype=np.float32)
                        release_center_world = np.asarray(release_transform[:3, :3] @ object_center_local + release_transform[:3, 3], dtype=np.float32)
                    fall_steps = int(frame_idx - int(replay_conveyor_pick_global_indices['release']))
                    z = float(release_center_world[2]) - 0.5 * float(replay_conveyor_pick_params['gravity']) * (float(max(fall_steps, 0)) * frame_dt) ** 2
                    if bool(getattr(self.ctx, 'replay_conveyor_pick_postrelease_strict_static', True)):
                        z = max(float(replay_conveyor_pick_params['table_z_m']), z)
                    block_center_world = np.asarray([float(release_center_world[0]), float(release_center_world[1]), float(z)], dtype=np.float32)
                else:
                    if release_center_world is None:
                        release_center_world = np.asarray(source_xyz, dtype=np.float32)
                    fall_steps = int(frame_idx - int(replay_conveyor_pick_global_indices['release']))
                    z = float(release_center_world[2]) - 0.5 * float(replay_conveyor_pick_params['gravity']) * (float(max(fall_steps, 0)) * frame_dt) ** 2
                    if bool(getattr(self.ctx, 'replay_conveyor_pick_postrelease_strict_static', True)):
                        z = max(float(replay_conveyor_pick_params['table_z_m']), z)
                    block_center_world = np.asarray([float(release_center_world[0]), float(release_center_world[1]), float(z)], dtype=np.float32)

                target_translation_schedule[frame_idx] = np.asarray(block_center_world - _target_top_anchor_world(), dtype=np.float32)
                if int(frame_idx) < int(replay_conveyor_pick_global_indices['attach']) or int(frame_idx) >= int(replay_conveyor_pick_global_indices['release']):
                    target_transform_schedule[frame_idx] = _compose_center_transform(block_center_world, None)
                elif np.allclose(object_transform_schedule[frame_idx], np.eye(4, dtype=np.float32)):
                    object_transform_schedule[frame_idx] = _compose_center_transform(block_center_world, source_rot)

                generated_row = np.asarray(source_row, dtype=np.float32)
                generated_end_pose_rows.append(np.asarray(generated_row, dtype=np.float32))

            generated_end_pose = np.asarray(generated_end_pose_rows, dtype=np.float32)
            replay_generated_endpose_row_override = {
                int(frame_idx): np.asarray(generated_end_pose[int(frame_idx)], dtype=np.float32).copy()
                for frame_idx in range(int(generated_end_pose.shape[0]))
            }
            gripper_plan = replay_conveyor_pick_gripper_policy.build_replay_conveyor_pick_gripper_plan(
                active_arm=str(resolved_active_arm),
                source_joint_state_gripper_schedule=np.asarray([
                    0.0 if (val is None or not np.isfinite(val)) else float(val)
                    for val in [_extract_source_joint_state_gripper_row(int(output_frame_idx)) for output_frame_idx in range(frame_count)]
                ], dtype=np.float32),
                source_frame_schedule=np.asarray(replay_conveyor_pick_frame_schedule, dtype=np.int32),
                stage_frames=dict(replay_conveyor_pick_stage_frames or {}),
                global_indices=dict(replay_conveyor_pick_global_indices or {}),
                params=dict(replay_conveyor_pick_params or {}),
                strict=bool(geometry_enhancement_strict),
            )
            source_joint_seed = getattr(self.ctx, '_source_joint_state', None)
            if source_joint_seed is None:
                source_joint_seed = source_demo.get('joint_state', None)
            if isinstance(source_joint_seed, dict):
                source_joint_seed = source_joint_seed.get('vector', None)
            try:
                init_qpos = None
                if source_joint_seed is not None:
                    source_joint_seed_arr = np.asarray(source_joint_seed, dtype=np.float32)
                    if source_joint_seed_arr.ndim == 2:
                        mapped_seed_rows = []
                        for output_frame_idx in range(frame_count):
                            seed_row = _extract_source_joint_state_row(int(output_frame_idx))
                            if seed_row is None:
                                mapped_seed_rows = []
                                break
                            mapped_seed_rows.append(np.asarray(seed_row, dtype=np.float32).reshape(-1))
                        if mapped_seed_rows:
                            init_qpos = np.stack(mapped_seed_rows, axis=0)
                            if gripper_plan is not None:
                                init_qpos = joint_action_layout.replace_active_gripper_schedule_in_vector(init_qpos, resolved_active_arm, gripper_plan.schedule)
                        else:
                            init_qpos = source_joint_seed_arr
                    else:
                        init_qpos = source_joint_seed_arr
                generated_joint_action, generated_joint_parts = self.ctx._synth_joint_action_vector_from_endpose(
                    generated_end_pose,
                    init_qpos=init_qpos,
                    active_arm=str(resolved_active_arm),
                )
                replay_generated_joint_state_seed_override = {
                    int(frame_idx): np.asarray(generated_joint_action[int(frame_idx)], dtype=np.float32).copy()
                    for frame_idx in range(int(generated_joint_action.shape[0]))
                }
                if gripper_plan is not None:
                    generated_joint_parts = replay_conveyor_pick_gripper_policy.apply_gripper_plan_to_joint_action_parts(generated_joint_parts, gripper_plan)
                    generated_joint_action = replay_conveyor_pick_gripper_policy.apply_gripper_plan_to_joint_action_vector(generated_joint_action, gripper_plan)
            except Exception as exc:
                raise RuntimeError(
                    'replay conveyor-pick joint_action synth failed: '
                    f'active_arm={resolved_active_arm!r}, '
                    f'generated_end_pose_shape={getattr(generated_end_pose, "shape", None)!r}, '
                    f'init_qpos_shape={None if init_qpos is None else tuple(np.asarray(init_qpos).shape)!r}, '
                    f'source_endpose_coordinate_mode={getattr(self.ctx, "source_endpose_coordinate_mode", None)!r}, '
                    f'source_endpose_rotation_format={getattr(self.ctx, "source_endpose_rotation_format", None)!r}, '
                    f'replay_stage_frames={dict(replay_conveyor_pick_stage_frames or {})!r}, '
                    f'replay_role_switch_indices={dict(replay_conveyor_pick_global_indices or {})!r}, '
                    f'gripper_policy_enabled={bool(gripper_plan is not None)!r}, '
                    f'original_error={exc!r}'
                ) from exc

            replay_conveyor_pick_schedule_debug = {
                'generated_end_pose': np.asarray(generated_end_pose, dtype=np.float32),
                'generated_joint_action': np.asarray(generated_joint_action, dtype=np.float32),
                'generated_joint_action_parts': dict(generated_joint_parts or {}),
                'gripper_policy_plan': gripper_plan,
                'gripper_policy_meta': None if gripper_plan is None else dict(gripper_plan.meta),
                'target_translation_schedule': np.asarray(target_translation_schedule, dtype=np.float32),
                'object_transform_schedule': np.asarray(object_transform_schedule, dtype=np.float32),
                'target_transform_schedule': np.asarray(target_transform_schedule, dtype=np.float32),
                'object_asset': object_asset,
                'target_asset': object_asset,
                'object_contact_point_local': np.asarray(object_contact_point_local, dtype=np.float32),
                'object_center_local': np.asarray(object_center_local, dtype=np.float32),
                'pregrasp_x0_m': float(pregrasp_x0),
                'pregrasp_y0_m': float(pregrasp_y0),
                'pregrasp_speed_m_per_frame': float(pregrasp_speed),
                'attach_switch_index_interact1': int(getattr(self.ctx, 'replay_conveyor_pick_attach_switch_chain1_index', 59) or 59),
                'release_switch_index_interact2': int(getattr(self.ctx, 'replay_conveyor_pick_release_switch_interact2_index', 2) or 2),
                'target_role_switch_sequence': ['target', 'object', 'target'],
                'target_motion_reference': 'replay_conveyor_pick_mainline_attachment_schedule',
                'attachment_schedule_source': 'object_attachment_mainline.build_object_attachment_schedule',
                'release_center_world': None if release_center_world is None else np.asarray(release_center_world, dtype=np.float32).tolist(),
                'frame_dt_s': float(frame_dt),
                'canonical_model_cache_hit': bool(cache_hit),
                'sampling_mode_override': str(sampling_mode_override),
                'object_modeling_report': object_modeling_report,
                'source_frame_schedule': np.asarray(replay_conveyor_pick_frame_schedule, dtype=np.int32),
                'generated_endpose_reference_source_frames': np.asarray(generated_endpose_reference_source_frames, dtype=np.int32),
                'ablation_variant': 'pure_edit' if cbpp_pure_edit_ablation else None,
                'icp_enabled': bool(not cbpp_pure_edit_ablation),
                'mesh_enhancement_enabled': bool(not cbpp_pure_edit_ablation),
                'edit_object_source': 'source_pointcloud' if cbpp_pure_edit_ablation else 'keyframe_icp_mesh',
            }
            return replay_conveyor_pick_schedule_debug

        def _build_replay_conveyor_pick_target_edit_result(schedule_debug: dict[str, Any]):
            nonlocal target_dynamic_model_cache_hit, target_dynamic_asset
            asset = schedule_debug.get('target_asset', None)
            if asset is None:
                return None
            target_dynamic_asset = asset
            target_dynamic_model_cache_hit = bool(schedule_debug.get('canonical_model_cache_hit', False))
            request = role_geometry_edit.build_role_geometry_edit_request(
                asset,
                frame_count=int(generated_ee_xyz_schedule.shape[0]),
                stage_plan=stage_plan,
                edit_mode='per_frame_transform_schedule',
                transform_schedule=np.asarray(schedule_debug['target_transform_schedule'], dtype=np.float32),
                allow_source_frame_geometry=False,
                attachment='bbhd-conveyor-pick-target-dynamic-schedule',
                meta={
                    'semantic': 'bbhd_conveyor_pick_target_schedule',
                    'pregrasp_speed_m_per_frame': float(schedule_debug.get('pregrasp_speed_m_per_frame', 0.0)),
                    'pregrasp_y0_m': float(schedule_debug.get('pregrasp_y0_m', 0.0)),
                    'attach_switch_index_interact1': int(schedule_debug.get('attach_switch_index_interact1', 59)),
                    'release_switch_index_interact2': int(schedule_debug.get('release_switch_index_interact2', 2)),
                    'postrelease_gravity_m_per_s2': float(replay_conveyor_pick_params['gravity']),
                    'postrelease_table_z_m': float(replay_conveyor_pick_params['table_z_m']),
                    'strict_static_after_landing': bool(getattr(self.ctx, 'replay_conveyor_pick_postrelease_strict_static', True)),
                },
            )
            return role_geometry_edit.edit_role_geometry_over_episode(self.ctx, request)

        def _plan_initial_dynamic_target_motion():
            nonlocal initial_dynamic_target_motion_plan
            if initial_dynamic_target_motion_plan is not None:
                return initial_dynamic_target_motion_plan
            if not dynamic_enhancement_enabled:
                return None
            if stage_plan.motion_2 is None or stage_plan.skill_2 is None:
                return None

            motion3_template_local = getattr(stage_plan, 'motion_3', None)
            if motion3_template_local is not None and not dynamic_target_only_moving:
                return None

            return dynamic_runtime_support.build_initial_dynamic_target_motion_plan(
                ctx=self.ctx,
                source_demo_idx=int(source_demo_idx),
                request_slot=int(request_slot),
                seed_retry_idx=int(seed_retry_idx),
                task_entrypoint=str(task_entrypoint),
                stage_plan=stage_plan,
                frame_count=int(source_frame_count),
                source_target_anchor_world=np.asarray(_target_top_anchor_world(), dtype=np.float32),
                tar_trans_vec=np.asarray(tar_trans_vec, dtype=np.float32),
                resolved_active_arm=str(resolved_active_arm),
                reference_config=dynamic_runtime_support.reference_workspace_config_from_ctx(self.ctx),
                initial_target_yaw_rad=float(initial_target_yaw_rad),
            )

        def _build_dynamic_target_edit_result(
            target_translation_schedule: np.ndarray,
            moving_target_schedule: dynamic_target_runtime.MovingTargetSchedule,
            target_rotation_schedule: np.ndarray | None = None,
            target_pivot_world: np.ndarray | None = None,
            target_pivot_meta: dict[str, Any] | None = None,
        ):
            nonlocal target_dynamic_model_cache_hit, target_dynamic_asset, target_dynamic_pivot_meta
            target_modeling_input = parsed_source.target_modeling_input
            if target_modeling_input is None:
                raise ValueError('target_modeling_input 缺失，无法初始化 dynamic target role edit。')

            target_keyframe = target_modeling_input.keyframe
            sampling_mode_override = str(getattr(self.ctx, 'geometry_enhancement_target_keyframe_sampling_mode', '') or '').strip().lower() or 'full_surface'
            modeled_target, cache_hit = geometry_enhancement.get_cached_keyframe_role_model(
                self.ctx,
                target_modeling_input,
                sampling_mode_override=sampling_mode_override,
                debug_hook=target_debugger.make_stage_debug_hook('dynamic-target-keyframe', int(target_keyframe.frame_idx)),
            )
            target_dynamic_model_cache_hit = bool(cache_hit)
            target_dynamic_asset = modeled_target.asset
            frame_count = int(np.asarray(target_translation_schedule, dtype=np.float32).shape[0])
            transform_schedule = np.repeat(np.eye(4, dtype=np.float32)[None, ...], frame_count, axis=0)
            if target_rotation_schedule is not None:
                target_rotation_schedule = np.asarray(target_rotation_schedule, dtype=np.float32)
            bbox_pivot_world = np.asarray(_target_top_anchor_world(), dtype=np.float32)
            resolved_pivot_world = bbox_pivot_world if target_pivot_world is None else np.asarray(target_pivot_world, dtype=np.float32).reshape(3)
            resolved_pivot_meta = dict(target_pivot_meta or {})
            if not resolved_pivot_meta:
                resolved_pivot_meta = {
                    'source_target_anchor_source': 'bbox_top_center_default',
                    'source_target_bbox_top_anchor_world_xyz': bbox_pivot_world.tolist(),
                }
            pivot_source = str(resolved_pivot_meta.get('source_target_anchor_source', 'bbox_top_center_default') or 'bbox_top_center_default')
            pivot_delta_from_bbox = np.asarray(resolved_pivot_world - bbox_pivot_world, dtype=np.float32)
            target_dynamic_pivot_meta = {
                **resolved_pivot_meta,
                'target_dynamic_pivot_source': pivot_source,
                'target_dynamic_pivot_world_xyz': resolved_pivot_world.tolist(),
                'target_dynamic_pivot_delta_from_bbox_xyz': pivot_delta_from_bbox.tolist(),
                'target_dynamic_pivot_delta_from_bbox_l2_m': float(np.linalg.norm(pivot_delta_from_bbox[:2])),
            }
            for frame_idx in range(frame_count):
                rotation = None if target_rotation_schedule is None else target_rotation_schedule[int(frame_idx)]
                transform_schedule[int(frame_idx)] = _build_target_centered_world_transform(
                    target_translation_schedule[int(frame_idx)],
                    rotation=rotation,
                    pivot_world=resolved_pivot_world,
                )

            request = role_geometry_edit.build_role_geometry_edit_request(
                modeled_target.asset,
                frame_count=frame_count,
                stage_plan=stage_plan,
                edit_mode='per_frame_transform_schedule',
                transform_schedule=transform_schedule,
                allow_source_frame_geometry=False,
                attachment='bbhl-target-dynamic-translation-schedule',
                meta={
                    'semantic': 'target-dynamic-from-keyframe',
                    'canonical_model_cache_hit': bool(cache_hit),
                    'sampling_mode_override': str(sampling_mode_override),
                    'moving_target_schedule': moving_target_schedule.metadata_summary(),
                    'moving_target_debug_series': moving_target_schedule.debug_series(),
                    'modeling_report': modeled_target.to_dict(),
                    'target_dynamic_pivot_meta': dict(target_dynamic_pivot_meta),
                },
            )
            result = role_geometry_edit.edit_role_geometry_over_episode(self.ctx, request)
            target_debugger.append(
                'dynamic-target-keyframe',
                0,
                'target_dynamic_role_edit_initialized',
                canonical_model_cache_hit=bool(cache_hit),
                sampling_mode_override=str(sampling_mode_override),
                moving_target_schedule=moving_target_schedule.metadata_summary(),
                target_dynamic_pivot_meta=dict(target_dynamic_pivot_meta),
                modeled_target=modeled_target.to_dict(),
                report=result.report.to_dict(),
            )
            _emit_keyframe_mesh_registration(
                'target',
                modeled_target,
                cache_hit=bool(cache_hit),
                sampling_mode_override=str(sampling_mode_override),
            )
            return result

        def _make_world_transform(translation: np.ndarray, rotation: np.ndarray | None = None) -> np.ndarray:
            transform = ik_utils.make_transform(
                translation=np.asarray(translation, dtype=np.float32).reshape(3),
                rotation=None if rotation is None else np.asarray(rotation, dtype=np.float32).reshape(3, 3),
            )
            return np.asarray(transform, dtype=np.float32)

        active_gripper_schedule, active_gripper_schedule_source = object_attachment_mainline.extract_active_gripper_schedule(
            ctx=self.ctx,
            parsed_source=parsed_source,
            source_demo=source_demo,
            resolved_active_arm=resolved_active_arm,
        )
        object_attach_start_frame = object_attachment_mainline.compute_object_attach_start_frame(
            stage_plan=stage_plan,
            gripper_schedule=active_gripper_schedule,
        )
        active_ee_rotation_schedule, active_ee_rotation_schedule_source = object_attachment_mainline.extract_active_ee_rotation_schedule(
            parsed_source=parsed_source,
            source_demo=source_demo,
            resolved_active_arm=resolved_active_arm,
        )
        robot_scene_runtime_bundle.bind_control_schedule(
            ee_rotation_schedule=active_ee_rotation_schedule,
            gripper_schedule=active_gripper_schedule,
            ee_rotation_source=str(active_ee_rotation_schedule_source),
            gripper_source=str(active_gripper_schedule_source),
            meta={
                'resolved_active_arm': str(resolved_active_arm),
                'source': 'task_orchestration.robot_control_schedule',
            },
        )
        robot_scene_runtime_bundle.bind_attachment_coordination(
            attach_start_frame=int(object_attach_start_frame),
            attached_object_id='primary_object',
            source='task_orchestration.robot_attachment_coordination',
            meta={
                'resolved_active_arm': str(resolved_active_arm),
            },
        )
        active_ee_rpy_schedule = np.zeros((active_ee_rotation_schedule.shape[0], 3), dtype=np.float32)
        for _rot_idx in range(int(active_ee_rotation_schedule.shape[0])):
            try:
                active_ee_rpy_schedule[_rot_idx] = np.asarray(
                    ik_utils.rot_to_euler_xyz(np.asarray(active_ee_rotation_schedule[_rot_idx], dtype=np.float64)),
                    dtype=np.float32,
                )
            except Exception:
                active_ee_rpy_schedule[_rot_idx] = np.zeros((3,), dtype=np.float32)
        dynamic_runtime_bundle = None
        patched_ee_rotation_schedule = None
        patched_ee_rpy_schedule = None
        dynamic_source_frame_schedule = np.empty((0,), dtype=np.int32)
        dynamic_target_translation_schedule = None
        target_robot_new_space_cache_stats = {
            'reference_hits': 0,
            'reference_misses': 0,
            'target_frame_states_hits': 0,
            'target_frame_states_misses': 0,
            'object_frame_states_hits': 0,
            'object_frame_states_misses': 0,
            'target_scene_hits': 0,
            'target_scene_misses': 0,
            'object_scene_hits': 0,
            'object_scene_misses': 0,
            'inactive_robot_scene_hits': 0,
            'inactive_robot_scene_misses': 0,
            'active_robot_frame_states_hits': 0,
            'active_robot_frame_states_misses': 0,
            'source_frame_idx_hits': 0,
            'source_frame_idx_misses': 0,
            'source_point_cloud_hits': 0,
            'source_point_cloud_misses': 0,
            'source_end_pose_hits': 0,
            'source_end_pose_misses': 0,
            'prepared_source_pcd_hits': 0,
            'prepared_source_pcd_misses': 0,
        }

        def _bump_target_robot_new_space_cache_stat(key: str) -> None:
            target_robot_new_space_cache_stats[key] = int(target_robot_new_space_cache_stats.get(key, 0)) + 1

        def _source_frame_idx_for_output_frame(frame_idx: int) -> int:
            if replay_all_source_ee and replay_conveyor_pick_enabled and replay_conveyor_pick_frame_schedule is not None and replay_conveyor_pick_frame_schedule.size != 0:
                idx = min(max(int(frame_idx), 0), replay_conveyor_pick_frame_schedule.shape[0] - 1)
                return int(np.clip(replay_conveyor_pick_frame_schedule[idx], 0, source_frame_count - 1))
            if dynamic_source_frame_schedule.size != 0:
                idx = min(max(int(frame_idx), 0), dynamic_source_frame_schedule.shape[0] - 1)
                return int(np.clip(dynamic_source_frame_schedule[idx], 0, source_frame_count - 1))
            return int(np.clip(frame_idx, 0, source_frame_count - 1))

        source_frame_idx_cache: dict[int, int] = {}
        source_point_cloud_cache: dict[int, np.ndarray] = {}
        source_end_pose_row_cache: dict[int, np.ndarray] = {}
        prepared_source_pcd_cache: dict[int, np.ndarray] = {}
        pure_edit_robot_segmented_source_cache: dict[int, np.ndarray] = {}
        pure_edit_robot_segmentation_records: dict[int, dict[str, Any]] = {}
        wo_rpc_source_robot_patch_cache: dict[int, np.ndarray] = {}
        wo_rpc_source_robot_patch_records: dict[int, dict[str, Any]] = {}
        wo_rpc_stage_aware_patch_cache: dict[tuple[int, str, tuple[float, float, float]], np.ndarray] = {}
        wo_rpc_stage_aware_patch_records: dict[tuple[int, str, tuple[float, float, float]], dict[str, Any]] = {}
        wo_rpc_stage_aware_source_path = 'source_observation_bbox_union_exclusion_stage_aware_right_arm_split'
        pure_edit_robot_split_axis = 'y'
        pure_edit_robot_split_value = 0.45
        pure_edit_robot_movable_x_min = 0.1
        pure_edit_robot_recover2_movable_y_min = 0.1
        pure_edit_robot_source_path = 'source_observation_without_rpc_role_exclusion_stage_aware_right_arm_split'
        if cbpp_pure_edit_ablation:
            # Pure Edit 的源观测机械臂不是“整段 source remainder”，而是先排除物块/篮子/传送带，
            # 再按阶段选择右臂可移动点：默认 y/x 联合阈值，recover2 放宽为 y 带宽。
            setattr(self.ctx, 'arm_split_enabled', True)
            setattr(self.ctx, 'arm_split_axis', pure_edit_robot_split_axis)
            setattr(self.ctx, 'arm_split_value', float(pure_edit_robot_split_value))
            setattr(self.ctx, 'arm_split_left_is_less', False)
            setattr(self.ctx, 'arm_split_movable_x_min', float(pure_edit_robot_movable_x_min))
            setattr(self.ctx, 'arm_split_recover2_movable_y_min', float(pure_edit_robot_recover2_movable_y_min))

        if wo_rpc_ablation_enabled:
            # w/o RPC 同样走 cc2 的机械臂切分阈值，只是不关闭 rigid ICP/mesh 主链。
            setattr(self.ctx, 'arm_split_enabled', True)
            setattr(self.ctx, 'arm_split_axis', pure_edit_robot_split_axis)
            setattr(self.ctx, 'arm_split_value', float(pure_edit_robot_split_value))
            setattr(self.ctx, 'arm_split_left_is_less', False)
            setattr(self.ctx, 'arm_split_movable_x_min', float(pure_edit_robot_movable_x_min))
            setattr(self.ctx, 'arm_split_recover2_movable_y_min', float(pure_edit_robot_recover2_movable_y_min))

        def _cached_source_frame_idx_for_output_frame(frame_idx: int) -> int:
            cache_key = int(frame_idx)
            source_idx = source_frame_idx_cache.get(cache_key, None)
            if source_idx is not None:
                _bump_target_robot_new_space_cache_stat('source_frame_idx_hits')
                return int(source_idx)
            source_idx = _source_frame_idx_for_output_frame(cache_key)
            source_frame_idx_cache[cache_key] = int(source_idx)
            _bump_target_robot_new_space_cache_stat('source_frame_idx_misses')
            return int(source_idx)

        def _source_point_cloud_for_output_frame(frame_idx: int) -> np.ndarray:
            cache_key = int(frame_idx)
            cached = source_point_cloud_cache.get(cache_key, None)
            if cached is not None:
                _bump_target_robot_new_space_cache_stat('source_point_cloud_hits')
                return cached
            source_idx = _cached_source_frame_idx_for_output_frame(cache_key)
            value = np.asarray(source_demo['point_cloud'][int(source_idx)])
            source_point_cloud_cache[cache_key] = value
            _bump_target_robot_new_space_cache_stat('source_point_cloud_misses')
            return value

        def _source_end_pose_row_for_output_frame(frame_idx: int) -> np.ndarray:
            cache_key = int(frame_idx)
            replay_override = replay_generated_endpose_row_override.get(cache_key, None)
            if replay_override is not None:
                return np.asarray(replay_override, dtype=np.float32).copy()
            cached = source_end_pose_row_cache.get(cache_key, None)
            if cached is not None:
                _bump_target_robot_new_space_cache_stat('source_end_pose_hits')
                return cached
            source_idx = _cached_source_frame_idx_for_output_frame(cache_key)
            value = np.asarray(source_demo['end_pose'][int(source_idx)], dtype=np.float32)
            source_end_pose_row_cache[cache_key] = value
            _bump_target_robot_new_space_cache_stat('source_end_pose_misses')
            return value

        def _source_end_pose_frame_for_output_frame(frame_idx: int, new_end_pose_xyz: np.ndarray) -> np.ndarray:
            if replay_all_source_ee:
                schedule_debug = _plan_replay_conveyor_pick_geometry() if replay_conveyor_pick_enabled else None
                if schedule_debug is not None:
                    return np.asarray(schedule_debug['generated_end_pose'][int(frame_idx)], dtype=np.float32).copy()
                return _source_end_pose_row_for_output_frame(int(frame_idx)).copy()
            row = robot_articulation_runtime.compose_generated_endpose_row(
                _source_end_pose_row_for_output_frame(int(frame_idx)),
                ee_sl,
                np.asarray(new_end_pose_xyz, dtype=np.float32),
            )
            if patched_ee_rotation_schedule is not None:
                rot_arr = np.asarray(patched_ee_rotation_schedule, dtype=np.float32)
                if rot_arr.ndim == 3 and int(frame_idx) < int(rot_arr.shape[0]):
                    quat = _rotation_matrix_to_quat_wxyz(rot_arr[int(frame_idx)])
                    fmt = str(getattr(self.ctx, 'source_endpose_rotation_format', 'auto') or 'auto').strip().lower()
                    if row.shape[0] == 7:
                        row[3:7] = quat
                    elif str(resolved_active_arm) == 'left':
                        if fmt == 'quat_xyzw':
                            row[3:7] = np.asarray([quat[1], quat[2], quat[3], quat[0]], dtype=np.float32)
                        else:
                            row[3:7] = quat
                    else:
                        if fmt == 'quat_xyzw':
                            row[10:14] = np.asarray([quat[1], quat[2], quat[3], quat[0]], dtype=np.float32)
                        else:
                            row[10:14] = quat
            return row

        def _compose_generated_endpose_seed_row(output_frame_idx: int, new_end_pose_xyz: np.ndarray) -> np.ndarray:
            return _source_end_pose_frame_for_output_frame(int(output_frame_idx), new_end_pose_xyz)

        def _ee_rotation_for_output_frame(frame_idx: int) -> np.ndarray:
            if patched_ee_rotation_schedule is not None:
                rot_arr = np.asarray(patched_ee_rotation_schedule, dtype=np.float32)
                if rot_arr.ndim == 3 and int(frame_idx) < int(rot_arr.shape[0]):
                    return np.asarray(rot_arr[int(frame_idx)], dtype=np.float32).reshape(3, 3)
            src_idx = _cached_source_frame_idx_for_output_frame(frame_idx)
            idx = min(max(int(src_idx), 0), active_ee_rotation_schedule.shape[0] - 1)
            return np.asarray(active_ee_rotation_schedule[idx], dtype=np.float32).reshape(3, 3)

        def _prepare_source_pcd_for_output_frame(frame_idx: int) -> np.ndarray:
            cache_key = int(frame_idx)
            cached = prepared_source_pcd_cache.get(cache_key, None)
            if cached is not None:
                _bump_target_robot_new_space_cache_stat('prepared_source_pcd_hits')
                return cached
            src_idx = _cached_source_frame_idx_for_output_frame(cache_key)
            value = scene_edit.prepare_source_pcd(self.ctx, _source_point_cloud_for_output_frame(cache_key), src_idx)
            prepared_source_pcd_cache[cache_key] = value
            _bump_target_robot_new_space_cache_stat('prepared_source_pcd_misses')
            return value

        def _bbox_mask_for_pure_edit_role(pcd: np.ndarray, bbox: np.ndarray | None) -> np.ndarray:
            arr = np.asarray(pcd)
            if arr.ndim != 2:
                return np.zeros((0,), dtype=bool)
            mask = scene_edit.bbox_contains_mask(arr, bbox)
            if mask is None or np.asarray(mask).shape[0] != arr.shape[0]:
                return np.zeros((arr.shape[0],), dtype=bool)
            return np.asarray(mask, dtype=bool)

        def _role_exclusion_bboxes_for_source_robot_patch() -> list[tuple[str, np.ndarray]]:
            role_bboxes: list[tuple[str, np.ndarray]] = []
            for role_name, bbox in (
                ('object', obj_bbox),
                ('target', tar_bbox),
                *[(str(role), extra_static_scene_bboxes.get(str(role), None)) for role in extra_static_scene_roles],
            ):
                if bbox is None:
                    continue
                role_bboxes.append((str(role_name), np.asarray(bbox, dtype=np.float32)))
            return role_bboxes

        def _pure_edit_role_exclusion_bboxes() -> list[tuple[str, np.ndarray]]:
            return _role_exclusion_bboxes_for_source_robot_patch()

        def _source_robot_patch_by_role_exclusion(frame_idx: int, *, patch_kind: str) -> tuple[np.ndarray, dict[str, Any]]:
            cache_key = int(frame_idx)
            source_scene = _prepare_source_pcd_for_output_frame(cache_key)
            source_arr = np.asarray(source_scene, dtype=np.float32)
            if source_arr.ndim != 2 or source_arr.shape[0] <= 0:
                empty = source_arr if source_arr.ndim == 2 else np.zeros((0, 6), dtype=np.float32)
                record = {
                    'frame_idx': int(cache_key),
                    'source_frame_idx': int(_cached_source_frame_idx_for_output_frame(cache_key)),
                    'source_count': 0,
                    'role_removed_count': 0,
                    'role_removed_counts': {},
                    'robot_patch_count': 0,
                    'robot_pointcloud_patch_kind': str(patch_kind),
                    'extraction_method': 'source_observation_bbox_union_exclusion',
                }
                return empty, record

            exclusion_mask = np.zeros((source_arr.shape[0],), dtype=bool)
            role_counts: dict[str, int] = {}
            for role_name, bbox in _role_exclusion_bboxes_for_source_robot_patch():
                role_mask = _bbox_mask_for_pure_edit_role(source_arr, bbox)
                role_counts[str(role_name)] = int(np.sum(role_mask))
                exclusion_mask |= role_mask

            robot_patch = source_arr[~exclusion_mask]
            if robot_patch.ndim != 2:
                robot_patch = np.zeros((0, source_arr.shape[1]), dtype=source_arr.dtype)
            record = {
                'frame_idx': int(cache_key),
                'source_frame_idx': int(_cached_source_frame_idx_for_output_frame(cache_key)),
                'source_count': int(source_arr.shape[0]),
                'role_removed_count': int(np.sum(exclusion_mask)),
                'role_removed_counts': role_counts,
                'robot_patch_count': int(robot_patch.shape[0]),
                'robot_pointcloud_patch_kind': str(patch_kind),
                'extraction_method': 'source_observation_bbox_union_exclusion',
            }
            return robot_patch, record

        def _pure_edit_robot_segmented_source_for_output_frame(frame_idx: int) -> np.ndarray:
            cache_key = int(frame_idx)
            cached = pure_edit_robot_segmented_source_cache.get(cache_key, None)
            if cached is not None:
                _bump_target_robot_new_space_cache_stat('pure_edit_robot_segmented_source_hits')
                return cached
            source_arr, base_record = _source_robot_patch_by_role_exclusion(cache_key, patch_kind='pure_edit_stage_aware_robot_source')
            if source_arr.ndim != 2 or source_arr.shape[0] <= 0:
                pure_edit_robot_segmented_source_cache[cache_key] = source_arr
                pure_edit_robot_segmentation_records[cache_key] = {
                    **dict(base_record),
                    'robot_remainder_count': 0,
                    'left_arm_static_count': 0,
                    'right_arm_movable_count': 0,
                    'right_arm_x_min': float(pure_edit_robot_movable_x_min),
                    'split_axis': pure_edit_robot_split_axis,
                    'split_value': float(pure_edit_robot_split_value),
                    'active_arm': str(resolved_active_arm),
                }
                return source_arr

            robot_remainder = source_arr
            if robot_remainder.ndim != 2:
                robot_remainder = np.zeros((0, source_arr.shape[1]), dtype=source_arr.dtype)
            stage_name_for_split = _replay_conveyor_pick_stage_name(cache_key, '')
            recover2_split_rule_active = str(stage_name_for_split) == 'recover2'
            if robot_remainder.shape[0] > 0 and robot_remainder.shape[1] > 1:
                y_coord = np.asarray(robot_remainder[:, 1], dtype=np.float32)
                x_coord = np.asarray(robot_remainder[:, 0], dtype=np.float32) if robot_remainder.shape[1] > 0 else np.zeros((robot_remainder.shape[0],), dtype=np.float32)
                if recover2_split_rule_active:
                    right_mask = (y_coord >= float(pure_edit_robot_recover2_movable_y_min)) & (y_coord <= float(pure_edit_robot_split_value))
                    x_filtered_static = np.zeros((0, robot_remainder.shape[1]), dtype=robot_remainder.dtype)
                else:
                    right_mask = (y_coord <= float(pure_edit_robot_split_value)) & (x_coord >= float(pure_edit_robot_movable_x_min))
                    x_filtered_static = robot_remainder[(~right_mask) & (y_coord <= float(pure_edit_robot_split_value))]
                left_mask = y_coord > float(pure_edit_robot_split_value)
            else:
                right_mask = np.zeros((robot_remainder.shape[0],), dtype=bool)
                left_mask = np.zeros((robot_remainder.shape[0],), dtype=bool)
                x_filtered_static = np.zeros((0, robot_remainder.shape[1]), dtype=robot_remainder.dtype)
            right_arm_movable = robot_remainder[right_mask]
            non_right_static = robot_remainder[~right_mask]
            left_arm_static = robot_remainder[left_mask]

            # source remainder 中只保留排除物体后的机械臂/背景点；真正可移动部分由 ctx 的阶段感知掩码限定。
            segmented = scene_edit.concat_point_cloud_parts([non_right_static, right_arm_movable], reference=source_arr)
            pure_edit_robot_segmented_source_cache[cache_key] = segmented
            pure_edit_robot_segmentation_records[cache_key] = {
                **dict(base_record),
                'robot_remainder_count': int(robot_remainder.shape[0]),
                'left_arm_static_count': int(left_arm_static.shape[0]),
                'right_arm_movable_count': int(right_arm_movable.shape[0]),
                'x_filtered_static_count': int(x_filtered_static.shape[0]),
                'non_right_static_count': int(non_right_static.shape[0]),
                'segmented_source_count': int(segmented.shape[0]),
                'split_axis': pure_edit_robot_split_axis,
                'split_value': float(pure_edit_robot_split_value),
                'recover2_split_rule_active': bool(recover2_split_rule_active),
                'right_arm_x_min': None if recover2_split_rule_active else float(pure_edit_robot_movable_x_min),
                'recover2_right_arm_y_min': float(pure_edit_robot_recover2_movable_y_min),
                'left_arm_rule': 'y > 0.45',
                'right_arm_rule': '0.1 <= y <= 0.45' if recover2_split_rule_active else 'y <= 0.45 and x >= 0.1',
                'static_remainder_rule': 'not (0.1 <= y <= 0.45)' if recover2_split_rule_active else 'not (y <= 0.45 and x >= 0.1)',
                'active_arm': str(resolved_active_arm),
                'robot_pointcloud_source_path': pure_edit_robot_source_path,
            }
            _bump_target_robot_new_space_cache_stat('pure_edit_robot_segmented_source_misses')
            return segmented

        def _wo_rpc_source_robot_patch_for_output_frame(frame_idx: int) -> tuple[np.ndarray, dict[str, Any]]:
            cache_key = int(frame_idx)
            cached = wo_rpc_source_robot_patch_cache.get(cache_key, None)
            if cached is not None:
                return cached, dict(wo_rpc_source_robot_patch_records.get(cache_key, {}) or {})
            patch, record = _source_robot_patch_by_role_exclusion(
                cache_key,
                patch_kind='wo_rpc_source_robot_role_exclusion_base_patch',
            )
            # w/o RPC 的基础 patch 只负责 cc2 同口径 bbox 排除；真正进入 route2 前，
            # 还会按 stage/endpose 做右臂可移动部分平移。
            wo_rpc_source_robot_patch_cache[cache_key] = patch
            wo_rpc_source_robot_patch_records[cache_key] = dict(record)
            return patch, dict(record)

        def _wo_rpc_semantic_stage_name_for_split(frame_idx: int, fallback_stage_name: str = '') -> str:
            # route2 调试分支可能传 robot-only/target-robot-new-space 这类组件名；
            # 机械臂切分必须回到 replay 的语义阶段，才能让 recover2 使用 cc2 的 y 带宽规则。
            return _replay_conveyor_pick_stage_name(int(frame_idx), str(fallback_stage_name))

        def _wo_rpc_stage_aware_robot_patch_for_output_frame(
            frame_idx: int,
            *,
            stage_name: str,
            stage_translation: np.ndarray,
        ) -> tuple[np.ndarray, dict[str, Any]]:
            cache_key = int(frame_idx)
            translation = np.asarray(stage_translation, dtype=np.float32).reshape(3)
            translation_key = tuple(float(f'{float(v):.6f}') for v in translation.tolist())
            requested_stage_key = str(stage_name or '')
            stage_key = _wo_rpc_semantic_stage_name_for_split(cache_key, requested_stage_key)
            patch_key = (cache_key, stage_key, translation_key)
            cached = wo_rpc_stage_aware_patch_cache.get(patch_key, None)
            if cached is not None:
                return cached, dict(wo_rpc_stage_aware_patch_records.get(patch_key, {}) or {})

            robot_remainder, base_record = _wo_rpc_source_robot_patch_for_output_frame(cache_key)
            arr = np.asarray(robot_remainder, dtype=np.float32)
            if arr.ndim != 2 or arr.shape[0] <= 0:
                empty = arr if arr.ndim == 2 else np.zeros((0, 6), dtype=np.float32)
                record = {
                    **dict(base_record),
                    'robot_pointcloud_patch_kind': 'wo_rpc_source_robot_stage_aware_right_arm_split',
                    'robot_pointcloud_source_path': wo_rpc_stage_aware_source_path,
                    'stage_name': stage_key,
                    'requested_stage_name': requested_stage_key,
                    'stage_translation': translation.tolist(),
                    'robot_remainder_count': 0,
                    'left_arm_static_count': 0,
                    'right_arm_movable_count': 0,
                    'translated_right_arm_count': 0,
                    'non_right_static_count': 0,
                    'recover2_split_rule_active': False,
                }
                wo_rpc_stage_aware_patch_cache[patch_key] = empty
                wo_rpc_stage_aware_patch_records[patch_key] = dict(record)
                return empty, dict(record)

            recover2_split_rule_active = str(stage_key) == 'recover2'
            if arr.shape[1] > 1:
                y_coord = np.asarray(arr[:, 1], dtype=np.float32)
                x_coord = np.asarray(arr[:, 0], dtype=np.float32) if arr.shape[1] > 0 else np.zeros((arr.shape[0],), dtype=np.float32)
                if recover2_split_rule_active:
                    right_mask = (y_coord >= float(pure_edit_robot_recover2_movable_y_min)) & (y_coord <= float(pure_edit_robot_split_value))
                    x_filtered_static = np.zeros((0, arr.shape[1]), dtype=arr.dtype)
                else:
                    right_mask = (y_coord <= float(pure_edit_robot_split_value)) & (x_coord >= float(pure_edit_robot_movable_x_min))
                    x_filtered_static = arr[(~right_mask) & (y_coord <= float(pure_edit_robot_split_value))]
                left_mask = y_coord > float(pure_edit_robot_split_value)
            else:
                right_mask = np.zeros((arr.shape[0],), dtype=bool)
                left_mask = np.zeros((arr.shape[0],), dtype=bool)
                x_filtered_static = np.zeros((0, arr.shape[1]), dtype=arr.dtype)

            right_arm_movable = arr[right_mask]
            non_right_static = arr[~right_mask]
            left_arm_static = arr[left_mask]
            translated_right_arm = self.ops.pcd_translate(right_arm_movable, translation) if right_arm_movable.shape[0] > 0 else right_arm_movable
            edited_patch = scene_edit.concat_point_cloud_parts([non_right_static, translated_right_arm], reference=arr)
            record = {
                **dict(base_record),
                'robot_pointcloud_patch_kind': 'wo_rpc_source_robot_stage_aware_right_arm_split',
                'robot_pointcloud_source_path': wo_rpc_stage_aware_source_path,
                'stage_name': stage_key,
                'requested_stage_name': requested_stage_key,
                'stage_translation': translation.tolist(),
                'stage_translation_norm': float(np.linalg.norm(translation)),
                'robot_remainder_count': int(arr.shape[0]),
                'left_arm_static_count': int(left_arm_static.shape[0]),
                'right_arm_movable_count': int(right_arm_movable.shape[0]),
                'translated_right_arm_count': int(translated_right_arm.shape[0]),
                'x_filtered_static_count': int(x_filtered_static.shape[0]),
                'non_right_static_count': int(non_right_static.shape[0]),
                'edited_patch_count': int(edited_patch.shape[0]),
                'split_axis': pure_edit_robot_split_axis,
                'split_value': float(pure_edit_robot_split_value),
                'recover2_split_rule_active': bool(recover2_split_rule_active),
                'right_arm_x_min': None if recover2_split_rule_active else float(pure_edit_robot_movable_x_min),
                'recover2_right_arm_y_min': float(pure_edit_robot_recover2_movable_y_min),
                'left_arm_rule': 'y > 0.45',
                'right_arm_rule': '0.1 <= y <= 0.45' if recover2_split_rule_active else 'y <= 0.45 and x >= 0.1',
                'active_arm': str(resolved_active_arm),
            }
            wo_rpc_stage_aware_patch_cache[patch_key] = edited_patch
            wo_rpc_stage_aware_patch_records[patch_key] = dict(record)
            return edited_patch, dict(record)

        def _scene_source_for_stage(frame_idx: int, *, raw_source_pcd: np.ndarray | None = None) -> np.ndarray:
            if cbpp_pure_edit_ablation:
                return _pure_edit_robot_segmented_source_for_output_frame(frame_idx)
            if raw_source_pcd is not None:
                return raw_source_pcd
            return _source_point_cloud_for_output_frame(frame_idx)

        def _scene_prepared_source_for_stage(frame_idx: int, *, prepared_source_pcd: np.ndarray | None = None) -> np.ndarray:
            if cbpp_pure_edit_ablation:
                return _pure_edit_robot_segmented_source_for_output_frame(frame_idx)
            if prepared_source_pcd is not None:
                return prepared_source_pcd
            return _prepare_source_pcd_for_output_frame(frame_idx)

        def _compute_trans_sofar_for_output_frame(new_end_pose_xyz: np.ndarray, frame_idx: int) -> np.ndarray:
            if cbpp_pure_edit_ablation or wo_rpc_ablation_enabled:
                # Pure Edit / w/o RPC 的源观测机械臂 patch 都必须以原始 source EE 为基准，
                # 再跟随生成后的 endpose 做传统编辑式平移。
                source_idx = _cached_source_frame_idx_for_output_frame(frame_idx)
                source_row = np.asarray(source_demo['end_pose'][int(source_idx)], dtype=np.float32)
            else:
                source_row = np.asarray(_source_end_pose_row_for_output_frame(frame_idx), dtype=np.float32)
            source_xyz = np.asarray(source_row[ee_sl], dtype=np.float32)
            return np.asarray(new_end_pose_xyz, dtype=np.float32) - source_xyz

        def _build_object_transform_schedule(generated_ee_xyz_schedule: np.ndarray, object_anchor_xyz: np.ndarray, object_contact_point_local: np.ndarray):
            frame_count = int(generated_ee_xyz_schedule.shape[0])
            schedule = np.repeat(np.eye(4, dtype=np.float32)[None, ...], int(frame_count), axis=0)

            anchor_xyz = np.asarray(object_anchor_xyz, dtype=np.float32).reshape(3)
            contact_point_local = np.asarray(object_contact_point_local, dtype=np.float32).reshape(3)
            grasp_initial_translation = np.zeros((3,), dtype=np.float32)
            if stage_plan.motion_1 is not None:
                for source_frame_idx in range(int(stage_plan.motion_1.start), int(stage_plan.motion_1.end)):
                    schedule[int(source_frame_idx)] = _make_world_transform(grasp_initial_translation)

            attach_frame = int(np.clip(object_attach_start_frame, 0, max(int(frame_count) - 1, 0)))
            object_contact_world_before_attach = contact_point_local + grasp_initial_translation
            if stage_plan.skill_1 is not None:
                pre_attach_end = min(max(attach_frame, int(stage_plan.skill_1.start)), int(stage_plan.skill_1.end))
                for source_frame_idx in range(int(stage_plan.skill_1.start), int(pre_attach_end)):
                    schedule[int(source_frame_idx)] = _make_world_transform(grasp_initial_translation)

            skill1_attach_contact_offset = None
            skill1_attach_rot_offset = None
            ee_anchor_xyz = np.asarray(generated_ee_xyz_schedule[int(attach_frame)], dtype=np.float32).reshape(3)
            skill1_attach_contact_offset = np.asarray(object_contact_world_before_attach - ee_anchor_xyz, dtype=np.float32)
            ee_anchor_rot = np.asarray(active_ee_rotation_schedule[int(attach_frame)], dtype=np.float32).reshape(3, 3)
            object_world_rot_before_attach = np.eye(3, dtype=np.float32)
            skill1_attach_rot_offset = np.asarray(object_world_rot_before_attach @ ee_anchor_rot.T, dtype=np.float32)

            for frame_idx in range(int(attach_frame), int(frame_count)):
                generated_xyz = np.asarray(generated_ee_xyz_schedule[int(frame_idx)], dtype=np.float32)
                if generated_xyz.shape[0] != 3 or not np.all(np.isfinite(generated_xyz)):
                    continue
                ee_rot = _ee_rotation_for_output_frame(int(frame_idx))
                object_world_rot = np.asarray(ee_rot @ skill1_attach_rot_offset, dtype=np.float32)
                contact_world_xyz = np.asarray(generated_xyz + skill1_attach_contact_offset, dtype=np.float32)
                object_translation = np.asarray(contact_world_xyz - object_world_rot @ contact_point_local, dtype=np.float32)
                trans_offset = np.asarray(object_translation, dtype=np.float32)
                schedule[int(frame_idx)] = _make_world_transform(trans_offset, object_world_rot)

            return schedule.astype(np.float32)

        replay_all_source_ee = _is_cbpp_realworld_conveyor_pick_task(self.ctx, task_entrypoint)
        replay_conveyor_pick_enabled = _is_cbpp_realworld_conveyor_pick_replay_enabled(self.ctx)
        replay_stage_names = ['replay_conveyor_pick'] if replay_all_source_ee else []
        replay_schedule_source = None

        replay_conveyor_pick_frame_schedule = None
        replay_conveyor_pick_stage_frames = None
        replay_conveyor_pick_global_indices = None
        replay_conveyor_pick_params = None
        if replay_all_source_ee:
            if replay_conveyor_pick_enabled:
                replay_conveyor_pick_frame_schedule, generated_ee_xyz_schedule, replay_conveyor_pick_stage_frames, replay_conveyor_pick_global_indices, replay_conveyor_pick_params = replay_conveyor_pick_schedule.build_replay_conveyor_pick_frame_schedule(
                    ctx=self.ctx,
                    parsed_source=parsed_source,
                    source_demo=source_demo,
                    ee_slice=ee_sl,
                    source_frame_count=int(source_frame_count),
                    resolved_active_arm=str(resolved_active_arm),
                )
                replay_stage_names = ['recover1', 'follow1', 'interact1', 'recover2', 'interact2']
                replay_schedule_source = 'replay_conveyor_pick_explicit_stage_schedule'
                if cbpp_pure_edit_ablation and replay_conveyor_pick_stage_frames is not None and 'recover2' in replay_conveyor_pick_stage_frames:
                    # 底层 scene_edit 的二次 split 需要知道 recover2 输出帧范围，才能只在该阶段放宽右臂 y 带宽规则。
                    setattr(self.ctx, 'arm_split_recover2_frame_range', tuple(int(v) for v in replay_conveyor_pick_stage_frames['recover2']))
            else:
                generated_ee_xyz_schedule = np.asarray(getattr(parsed_source, 'source_ee_xyz_schedule'), dtype=np.float32)
                if generated_ee_xyz_schedule.ndim != 2 or generated_ee_xyz_schedule.shape[1] < 3:
                    raise ValueError(f'replay source_ee_xyz_schedule 形状非法: {generated_ee_xyz_schedule.shape}')
                if int(generated_ee_xyz_schedule.shape[0]) != int(source_frame_count):
                    raise ValueError(
                        f'replay source_ee_xyz_schedule 帧数与 source_frame_count 不一致: '
                        f'schedule={generated_ee_xyz_schedule.shape[0]} source={source_frame_count}'
                    )
                replay_schedule_source = 'parsed_source.source_ee_xyz_schedule'
        else:
            generated_ee_xyz_schedule = _build_generated_ee_xyz_schedule()

        def _build_dynamic_runtime_bundle():
            if not dynamic_enhancement_enabled:
                return None
            if stage_plan.motion_2 is None or stage_plan.skill_2 is None:
                return None
            if (not dynamic_target_probe_skip_mesh) and parsed_source.target_modeling_input is None:
                return None

            frame_count = int(source_frame_count)
            motion3_template = getattr(stage_plan, 'motion_3', None)
            grasp_frame_end = int(stage_plan.motion_2.start)
            first_skill2_start = int(stage_plan.skill_2.start)
            first_skill2_end = int(stage_plan.skill_2.end)

            target_alignment_anchor_world, target_alignment_anchor_meta = _resolve_target_alignment_anchor_world()
            source_target_anchor_world = np.asarray(target_alignment_anchor_world, dtype=np.float32)
            reference_config = dynamic_runtime_support.reference_workspace_config_from_ctx(self.ctx)
            reference_min_shift_xy = float(reference_config.min_shift_xy)
            reference_sampling_mode = str(reference_config.sampling_mode)

            current_target_anchor_world = np.asarray(source_target_anchor_world, dtype=np.float32).copy()
            sampled_target_world_xyz = np.asarray(current_target_anchor_world, dtype=np.float32).copy()
            final_target_translation = np.asarray(tar_trans_vec, dtype=np.float32).reshape(3)

            if reference_sampling_mode in {'expert_workspace', 'expert', 'reference_workspace'}:
                sampled_target_world_xyz, final_target_translation, final_target_shift_xy = dynamic_runtime_support.sample_reference_target(
                    current_anchor_world=current_target_anchor_world,
                    tar_trans_vec=tar_trans_vec,
                    resolved_active_arm=resolved_active_arm,
                    config=reference_config,
                    rng=dynamic_runtime_support.dynamic_target_request_rng(
                        self.ctx,
                        source_demo_idx=int(source_demo_idx),
                        request_slot=int(request_slot),
                        seed_retry_idx=int(seed_retry_idx),
                        stream_offset=53,
                    ),
                )
                current_target_anchor_world = np.asarray(sampled_target_world_xyz, dtype=np.float32).copy()
            else:
                final_target_shift_xy = float(np.linalg.norm(final_target_translation[:2]))
                if 1e-6 < final_target_shift_xy < reference_min_shift_xy:
                    final_target_translation[:2] *= float(reference_min_shift_xy / final_target_shift_xy)
                    final_target_shift_xy = float(reference_min_shift_xy)
                if final_target_shift_xy > 1e-6:
                    sampled_target_world_xyz = np.asarray(current_target_anchor_world + final_target_translation, dtype=np.float32)
                    current_target_anchor_world = np.asarray(sampled_target_world_xyz, dtype=np.float32).copy()

            schedule_kind = dynamic_runtime_support.resolve_schedule_kind(self.ctx, final_target_translation)
            waypoints = dynamic_runtime_support.resolve_waypoints(self.ctx, final_target_translation, schedule_kind)

            if motion3_template is None or dynamic_target_only_moving:
                initial_dynamic_target_plan_local = _plan_initial_dynamic_target_motion()
                if initial_dynamic_target_plan_local is None:
                    raise ValueError('初始 dynamic target schedule 规划失败。')
                target_translation_schedule = np.asarray(initial_dynamic_target_plan_local['target_translation_schedule'], dtype=np.float32)
                moving_target_schedule = initial_dynamic_target_plan_local['moving_target_schedule']
                target_dynamic_edit_result = None if dynamic_target_probe_skip_mesh else _build_dynamic_target_edit_result(
                    target_translation_schedule,
                    moving_target_schedule,
                    initial_dynamic_target_plan_local.get('target_rotation_schedule', None),
                    np.asarray(target_alignment_anchor_world, dtype=np.float32),
                    dict(target_alignment_anchor_meta),
                )
                runtime_bundle = dynamic_runtime_support.build_target_only_moving_runtime_bundle(
                    source_demo_idx=int(source_demo_idx),
                    task_entrypoint=str(task_entrypoint),
                    stage_plan=stage_plan,
                    frame_count=int(frame_count),
                    generated_ee_xyz_schedule=np.asarray(generated_ee_xyz_schedule, dtype=np.float32),
                    object_attach_start_frame=int(object_attach_start_frame),
                    initial_dynamic_target_plan=initial_dynamic_target_plan_local,
                )
                runtime_bundle['target_dynamic_edit_result'] = target_dynamic_edit_result
                return runtime_bundle

            loop_runtime_result = dynamic_runtime_support.build_follow_loop_runtime_result(
                ctx=self.ctx,
                source_demo_idx=int(source_demo_idx),
                request_slot=int(request_slot),
                seed_retry_idx=int(seed_retry_idx),
                task_entrypoint=str(task_entrypoint),
                stage_plan=stage_plan,
                source_demo=source_demo,
                parsed_source=parsed_source,
                ee_slice=ee_sl,
                source_frame_count=int(source_frame_count),
                generated_ee_xyz_schedule=np.asarray(generated_ee_xyz_schedule, dtype=np.float32),
                source_target_anchor_world=np.asarray(source_target_anchor_world, dtype=np.float32),
                source_target_anchor_meta=dict(target_alignment_anchor_meta),
                initial_target_anchor_world=np.asarray(current_target_anchor_world, dtype=np.float32),
                tar_trans_vec=np.asarray(tar_trans_vec, dtype=np.float32),
                object_attach_start_frame=int(object_attach_start_frame),
                initial_target_yaw_rad=float(initial_target_yaw_rad),
                resolved_active_arm=str(resolved_active_arm),
                reference_config=reference_config,
                generated_endpose_seed_row_builder=_compose_generated_endpose_seed_row,
            )
            target_dynamic_edit_result = None if dynamic_target_probe_skip_mesh else _build_dynamic_target_edit_result(
                loop_runtime_result.target_translation_schedule,
                loop_runtime_result.moving_target_schedule,
                loop_runtime_result.target_rotation_schedule,
                np.asarray(target_alignment_anchor_world, dtype=np.float32),
                dict(target_alignment_anchor_meta),
            )
            return loop_runtime_result.to_legacy_bundle(
                target_dynamic_edit_result=target_dynamic_edit_result,
                target_dynamic_asset=target_dynamic_asset,
            )

        if replay_all_source_ee and replay_conveyor_pick_enabled:
            replay_schedule_debug = _plan_replay_conveyor_pick_geometry()
            if replay_schedule_debug is not None:
                replay_schedule_source = 'replay_conveyor_pick_explicit_stage_schedule'

        if dynamic_enhancement_enabled:
            try:
                _report_progress('setup_dynamic_runtime')
                with draft_profiler.time_block('build_dynamic_runtime_bundle'):
                    dynamic_runtime_bundle = _build_dynamic_runtime_bundle()
                if dynamic_runtime_bundle is not None:
                    dynamic_source_frame_schedule = np.asarray(dynamic_runtime_bundle.get('source_frame_schedule', []), dtype=np.int32).reshape(-1)
                    dynamic_target_translation_schedule = np.asarray(dynamic_runtime_bundle['target_translation_schedule'], dtype=np.float32)
                    patched_ee_rotation_schedule = dynamic_runtime_bundle.get('patched_ee_rotation_schedule', None)
                    patched_ee_rpy_schedule = dynamic_runtime_bundle.get('patched_ee_rpy_schedule', None)
                    if patched_ee_rotation_schedule is not None:
                        robot_scene_runtime_bundle.bind_control_schedule(
                            ee_rotation_schedule=np.asarray(patched_ee_rotation_schedule, dtype=np.float32),
                            gripper_schedule=active_gripper_schedule,
                            ee_rotation_source='dynamic_aplus_yaw_patch_output_frame_schedule',
                            gripper_source=str(active_gripper_schedule_source),
                            meta={
                                'resolved_active_arm': str(resolved_active_arm),
                                'source': 'task_orchestration.dynamic_aplus_yaw_patch_control_schedule',
                                'aplus_yaw_patch': dict(dynamic_runtime_bundle.get('aplus_yaw_patch_meta', {}) or {}),
                            },
                        )
                    source_frame_idx_cache.clear()
                    source_point_cloud_cache.clear()
                    source_end_pose_row_cache.clear()
                    prepared_source_pcd_cache.clear()
                    generated_ee_xyz_schedule = np.asarray(dynamic_runtime_bundle['trajectory_result'].edited_ee_xyz_schedule, dtype=np.float32)
            except Exception as exc:
                if geometry_enhancement_strict:
                    raise
                cprint(f"[WARN] dynamic enhancement 接线失败，回退静态主链：{exc}", 'yellow')
                target_debugger.append('dynamic-runtime', 0, 'dynamic_runtime_init_failed', error=repr(exc))
                dynamic_runtime_bundle = None
                dynamic_enhancement_enabled = False

        object_attachment_entities_by_object_id: dict[str, Any] = {}
        object_attachment_transform_schedule = None
        object_attachment_pose7 = None
        object_attachment_rotation_summary: dict[str, Any] = {'available': False, 'reason': 'not_built'}

        def _build_modeled_object_edit_result():
            nonlocal object_modeled_model_cache_hit, object_modeled_asset, object_attachment_transform_schedule, object_attachment_pose7, object_attachment_rotation_summary
            object_modeling_input = parsed_source.object_modeling_input
            if object_modeling_input is None:
                raise ValueError('object_modeling_input 缺失，无法初始化 BBHL object 关键帧建模。')

            object_keyframe = object_modeling_input.keyframe
            sampling_mode_override = str(getattr(self.ctx, 'geometry_enhancement_object_keyframe_sampling_mode', '') or '').strip().lower() or 'full_surface'
            modeled_object, cache_hit = geometry_enhancement.get_cached_keyframe_role_model(
                self.ctx,
                object_modeling_input,
                sampling_mode_override=sampling_mode_override,
                debug_hook=target_debugger.make_stage_debug_hook('object-keyframe', int(object_keyframe.frame_idx)),
            )
            object_modeled_model_cache_hit = bool(cache_hit)
            _require_keyframe_mesh_model('object', modeled_object)
            object_modeled_asset = modeled_object.asset
            object_anchor_xyz = np.mean(np.asarray(modeled_object.asset.point_cloud_local[:, :3], dtype=np.float32), axis=0)
            object_entity_for_attachment = object_scene_runtime.make_role_geometry_entity(
                object_id='primary_object',
                role='object',
                role_result=None,
                role_bbox=obj_bbox,
                source_demo_idx=int(source_demo_idx),
                task_entrypoint=str(task_entrypoint),
                semantic_mode='separate_object_instance',
            )
            attachment_planner = object_scene_runtime.BBHLHammerAttachmentPlanner(
                planning_ctx=object_scene_runtime.BBHLHammerAttachmentPlannerContext(
                    ctx=self.ctx,
                    robot_entity=active_robot_entity,
                    stage_plan=stage_plan,
                    generated_ee_xyz_schedule=np.asarray(generated_ee_xyz_schedule, dtype=np.float32),
                    source_frame_idx_for_output_frame=_cached_source_frame_idx_for_output_frame,
                ),
                compute_object_attach_start_frame=object_attachment_mainline.compute_object_attach_start_frame,
                resolve_modeled_object_contact_point_local=object_attachment_mainline.resolve_modeled_object_contact_point_local,
                build_object_attachment_schedule=object_attachment_mainline.build_object_attachment_schedule,
            )
            attachment_planning = object_entity_for_attachment.plan_attachment(
                planner=attachment_planner,
                attached_to='active_robot_arm',
                modeled_object=modeled_object,
                object_center_local=np.asarray(object_anchor_xyz, dtype=np.float32),
                role='object',
            )
            object_contact_point_local = np.asarray(
                attachment_planning.plan.contact_point_local,
                dtype=np.float32,
            )
            object_attachment_transform_schedule = np.asarray(attachment_planning.transform_schedule, dtype=np.float32)
            object_attachment_pose7 = _transform_schedule_to_pose7(object_attachment_transform_schedule)
            object_attachment_rotation_summary = _transform_schedule_rotation_summary(
                object_attachment_transform_schedule,
                attach_start_frame=int(attachment_planning.plan.attach_start_frame),
            )
            object_attachment_entities_by_object_id[str(object_entity_for_attachment.object_id)] = object_entity_for_attachment
            request = role_geometry_edit.build_role_geometry_edit_request(
                modeled_object.asset,
                frame_count=int(generated_ee_xyz_schedule.shape[0]),
                stage_plan=stage_plan,
                edit_mode='per_frame_transform_schedule',
                transform_schedule=object_attachment_transform_schedule,
                allow_source_frame_geometry=False,
                attachment='bbhl-object-stage-translation-schedule',
                meta={
                    'semantic': 'object-keyframe-full-surface-follow-synthetic-ee-attachment-pose-offset',
                    'canonical_model_cache_hit': bool(cache_hit),
                    'sampling_mode_override': str(sampling_mode_override),
                    'object_anchor_xyz': np.asarray(object_anchor_xyz, dtype=np.float32).tolist(),
                    'object_contact_point_local': np.asarray(attachment_planning.plan.contact_point_local, dtype=np.float32).tolist(),
                    'object_attach_start_frame': int(attachment_planning.plan.attach_start_frame),
                    'object_attach_source': str(attachment_planning.meta.get('gripper_schedule_source', active_gripper_schedule_source)),
                    'object_rotation_follow_enabled': True,
                    'object_rotation_source': str(attachment_planning.meta.get('active_ee_rotation_schedule_source', active_ee_rotation_schedule_source)),
                    'object_rotation_pivot': 'contact_point',
                    'object_attachment_plan_source': str(attachment_planning.plan.source),
                    'object_attachment_attached_to': attachment_planning.plan.attached_to,
                    'modeling_report': modeled_object.to_dict(),
                },
            )
            result = role_geometry_edit.edit_role_geometry_over_episode(self.ctx, request)
            target_debugger.append(
                'object-keyframe',
                0,
                'object_role_edit_initialized',
                modeled_object=modeled_object.to_dict(),
                report=result.report.to_dict(),
                canonical_model_cache_hit=bool(cache_hit),
                sampling_mode_override=str(sampling_mode_override),
                object_attach_start_frame=int(attachment_planning.plan.attach_start_frame),
            )
            _emit_keyframe_mesh_registration(
                'object',
                modeled_object,
                cache_hit=bool(cache_hit),
                sampling_mode_override=str(sampling_mode_override),
            )
            return result

        target_static_edit_result = None
        target_dynamic_edit_result = None
        replay_schedule_debug = _plan_replay_conveyor_pick_geometry() if (replay_all_source_ee and replay_conveyor_pick_enabled) else None
        if replay_schedule_debug is not None:
            target_dynamic_edit_result = _build_replay_conveyor_pick_target_edit_result(replay_schedule_debug)
        elif dynamic_runtime_bundle is not None:
            target_dynamic_edit_result = dynamic_runtime_bundle.get('target_dynamic_edit_result', None)
            if target_dynamic_asset is None:
                target_dynamic_asset = dynamic_runtime_bundle.get('target_dynamic_asset', None)
        if target_temporal_static_only:
            try:
                _report_progress('setup_target_model')
                with draft_profiler.time_block('build_static_target_edit_result'):
                    target_static_edit_result = _build_static_target_edit_result()
            except Exception as exc:
                if geometry_enhancement_strict:
                    raise
                cprint(f"[WARN] target static temporal mesh edit 初始化失败，回退旧 target 流程：{exc}", 'yellow')
                target_debugger.append('target-keyframe', 0, 'target_static_role_edit_init_failed', error=repr(exc))
                target_temporal_static_only = False

        object_modeled_edit_result = None
        replay_schedule_debug = _plan_replay_conveyor_pick_geometry() if (replay_all_source_ee and replay_conveyor_pick_enabled) else None
        if replay_schedule_debug is not None:
            object_modeled_edit_result = role_geometry_edit.edit_role_geometry_over_episode(
                self.ctx,
                role_geometry_edit.build_role_geometry_edit_request(
                    replay_schedule_debug['object_asset'],
                    frame_count=int(generated_ee_xyz_schedule.shape[0]),
                    stage_plan=stage_plan,
                    edit_mode='per_frame_transform_schedule',
                    transform_schedule=np.asarray(replay_schedule_debug['object_transform_schedule'], dtype=np.float32),
                    allow_source_frame_geometry=False,
                    attachment='bbhd-conveyor-pick-object-center-attachment',
                    meta={
                        'semantic': 'bbhd_conveyor_pick_object_schedule',
                        'canonical_model_cache_hit': bool(replay_schedule_debug.get('canonical_model_cache_hit', False)),
                        'sampling_mode_override': str(replay_schedule_debug.get('sampling_mode_override', 'full_surface')),
                        'object_contact_point_local': np.asarray(replay_schedule_debug['object_contact_point_local'], dtype=np.float32).tolist(),
                        'object_rotation_pivot': 'center',
                        'object_attach_start_frame': int(replay_conveyor_pick_global_indices.get('attach', 0) if replay_conveyor_pick_global_indices is not None else 0),
                        'modeling_report': dict(replay_schedule_debug.get('object_modeling_report', {})),
                    },
                ),
            )
            object_modeled_asset = replay_schedule_debug['object_asset']
            object_modeled_model_cache_hit = bool(replay_schedule_debug.get('canonical_model_cache_hit', False))
            object_attachment_transform_schedule = np.asarray(replay_schedule_debug['object_transform_schedule'], dtype=np.float32)
            object_attachment_pose7 = _transform_schedule_to_pose7(object_attachment_transform_schedule)
            object_attachment_rotation_summary = _transform_schedule_rotation_summary(
                object_attachment_transform_schedule,
                attach_start_frame=int(replay_conveyor_pick_global_indices.get('attach', 0) if replay_conveyor_pick_global_indices is not None else 0),
            )
        elif object_temporal_modeled_only:
            try:
                _report_progress('setup_object_model')
                with draft_profiler.time_block('build_modeled_object_edit_result'):
                    object_modeled_edit_result = _build_modeled_object_edit_result()
            except Exception as exc:
                if geometry_enhancement_strict:
                    raise
                cprint(f"[WARN] object temporal modeled mesh edit 初始化失败，回退旧 object 流程：{exc}", 'yellow')
                target_debugger.append('object-keyframe', 0, 'object_role_edit_init_failed', error=repr(exc))
                object_temporal_modeled_only = False

        for extra_role in extra_static_scene_roles:
            try:
                _report_progress(f'setup_{extra_role}_static_model')
                with draft_profiler.time_block(f'build_{extra_role}_static_edit_result'):
                    _build_extra_static_scene_role_edit_result(extra_role)
            except Exception as exc:
                if geometry_enhancement_strict:
                    raise
                cprint(f"[WARN] extra static scene role 初始化失败，role={extra_role}: {exc}", 'yellow')
                target_debugger.append(f'{extra_role}-keyframe', 0, 'extra_static_scene_role_edit_init_failed', role=str(extra_role), error=repr(exc))

        # replay conveyor-pick 的 attachment 状态与阶段窗口已外移，
        # 主链只保留调用，避免 replay 特判继续撑大神类。
        replay_runtime_plan = replay_conveyor_pick_runtime.build_replay_conveyor_pick_runtime_plan(
            enabled=bool(replay_all_source_ee and replay_conveyor_pick_enabled),
            source_demo_idx=int(source_demo_idx),
            task_entrypoint=str(task_entrypoint),
            total_frames=int(generated_ee_xyz_schedule.shape[0]),
            stage_frames=replay_conveyor_pick_stage_frames,
            global_indices=replay_conveyor_pick_global_indices,
        )
        replay_attachment_state_schedule = replay_runtime_plan.attachment_state_schedule
        replay_dynamic_stage_plan = replay_runtime_plan.dynamic_stage_plan

        pointcloud_output_contract = task_adapter.normalize_pointcloud_output_contract(self.config.pointcloud_output_contract)
        canonical_output_contract_enabled = pointcloud_output_contract in {
            task_adapter.ROUTE1_POINTCLOUD_OUTPUT_CONTRACT,
            task_adapter.ROUTE2_POINTCLOUD_OUTPUT_CONTRACT,
        }
        route2_output_contract_enabled = pointcloud_output_contract == task_adapter.ROUTE2_POINTCLOUD_OUTPUT_CONTRACT
        rigid_geometry_state_assets_by_state_id: dict[int, role_geometry_edit.RoleGeometryAsset] = {}
        rigid_geometry_state_assets_by_role: dict[str, role_geometry_edit.RoleGeometryAsset] = {}
        for result, asset in (
            (target_static_edit_result, target_static_asset),
            (target_dynamic_edit_result, target_dynamic_asset),
            (object_modeled_edit_result, object_modeled_asset),
            *[(extra_static_scene_edit_results.get(str(role), None), extra_static_scene_assets.get(str(role), None)) for role in extra_static_scene_roles],
        ):
            if result is None or asset is None:
                continue
            rigid_geometry_state_assets_by_role[str(getattr(asset, 'role', '') or '')] = asset
            for state in list(getattr(result, 'frame_states', []) or ()):
                rigid_geometry_state_assets_by_state_id[id(state)] = asset

        # 对象/scene 运行时拼装已经外移到 object_scene_runtime，
        # 这里仅保留一行调用，避免神类继续因为过渡期兼容代码膨胀。
        object_scene_runtime_bundle = object_scene_runtime.build_object_scene_runtime_bundle(
            ctx=self.ctx,
            source_demo_idx=int(source_demo_idx),
            task_entrypoint=str(task_entrypoint),
            replay_single_instance_role_switch=bool(replay_all_source_ee and replay_conveyor_pick_enabled),
            replay_conveyor_pick_stage_frames=replay_conveyor_pick_stage_frames,
            replay_conveyor_pick_global_indices=replay_conveyor_pick_global_indices,
            target_dynamic_edit_result=target_dynamic_edit_result,
            target_static_edit_result=target_static_edit_result,
            object_modeled_edit_result=object_modeled_edit_result,
            target_role_bbox=target_role_bbox,
            object_bbox=obj_bbox,
            existing_entities_by_object_id=object_attachment_entities_by_object_id,
        )
        scene_controller_runtime = object_scene_runtime_bundle.scene_controller
        scene_controller_runtime.bind_compose_context(
            scene_controller.SceneComposeContext(
                ctx=self.ctx,
                route2_output_contract_enabled=bool(route2_output_contract_enabled),
                route2_source_frame_idx_getter=lambda frame_idx: _cached_source_frame_idx_for_output_frame(frame_idx),
                rigid_geometry_assets_by_state_id=rigid_geometry_state_assets_by_state_id,
                rigid_geometry_assets_by_role=rigid_geometry_state_assets_by_role,
                articulated_asset=robot_scene_runtime_bundle.active_articulated_asset(),
                async_scene_spec=None if dynamic_runtime_bundle is None else dynamic_runtime_bundle['async_scene_spec'],
                robot_cleanup_radius=robot_scene_runtime_bundle.robot_cleanup_radius(),
            )
        )
        # controller 里的 robot 集合才是 scene 真正可见的 request 来源。
        # active arm 在这里先注册；后面如果 lazy 地生成了 inactive arm，必须通过
        # bundle 的统一同步入口补注册，不能再在 mainline 里到处手写遍历补丁。
        robot_scene_runtime_bundle.sync_scene_registration(scene_controller_runtime)
        object_instances_runtime = object_scene_runtime_bundle.object_instances

        role_runtime = role_scene_runtime.RoleSceneRuntimeState(
            target_temporal_static_only=bool(target_temporal_static_only),
            object_temporal_modeled_only=bool(object_temporal_modeled_only),
            object_modeled_motion1_only=bool(object_modeled_motion1_only),
            object_modeled_stage_scope=str(object_modeled_stage_scope),
            target_static_edit_result=target_static_edit_result,
            target_dynamic_edit_result=target_dynamic_edit_result,
            object_modeled_edit_result=object_modeled_edit_result,
            attachment_state_schedule=(
                replay_attachment_state_schedule
                if replay_attachment_state_schedule is not None
                else (None if dynamic_runtime_bundle is None else dynamic_runtime_bundle['trajectory_result'].attachment_state_schedule)
            ),
            dynamic_stage_plan=(
                replay_dynamic_stage_plan
                if replay_dynamic_stage_plan is not None
                else (None if dynamic_runtime_bundle is None else dynamic_runtime_bundle['dynamic_stage_plan'])
            ),
            object_instances=object_instances_runtime,
        )

        stage_bundle_total_frames = int(generated_ee_xyz_schedule.shape[0])

        def _build_stage_role_bundle_from_runtime(
            frame_idx: int,
            *,
            stage_name: str,
            default_extra_movable_bbox=None,
            force_target_only: bool = False,
            force_object_only: bool = False,
        ):
            """统一 scene controller 同步与主 stage bundle 构造。

            scene compose 正路径只消费 controller 产出的 bundle；语义阶段解析、
            role sync 与 extra static role 收集统一经由 object_scene_runtime 收口，
            避免这些胶水继续散落在 augment 主链里。
            """
            bundle_context = object_scene_runtime_bundle.build_stage_bundle_context(
                frame_idx,
                stage_name=stage_name,
                role_runtime=role_runtime,
                force_target_only=force_target_only,
                force_object_only=force_object_only,
                extra_static_scene_roles=extra_static_scene_roles,
                extra_static_scene_edit_results=extra_static_scene_edit_results,
                extra_static_scene_bboxes=extra_static_scene_bboxes,
                replay_conveyor_pick_stage_frames=replay_conveyor_pick_stage_frames,
                replay_conveyor_pick_global_indices=replay_conveyor_pick_global_indices,
                total_frames=stage_bundle_total_frames,
            )
            stage_bundle = scene_controller_runtime.stage_bundle_from_requests(
                frame_idx=frame_idx,
                extra_movable_bbox=default_extra_movable_bbox,
                attachment_state=bundle_context.attachment_state,
                dynamic_stage_kind=bundle_context.dynamic_stage_kind,
                extra_rigid_role_states=bundle_context.extra_rigid_role_states,
                extra_role_removal_bboxes=bundle_context.extra_role_removal_bboxes,
            )
            return bundle_context.resolved_stage_name, stage_bundle
        def _target_translation_for_frame(frame_idx: int) -> np.ndarray:
            if dynamic_target_translation_schedule is not None:
                idx = min(max(int(frame_idx), 0), dynamic_target_translation_schedule.shape[0] - 1)
                return np.asarray(dynamic_target_translation_schedule[idx], dtype=np.float32)
            return np.asarray(tar_trans_vec, dtype=np.float32)


        # 统一通过 role runtime 判断当前是否真的存在 target 语义角色，
        # 避免 scene builder 继续直接依赖旧的 target_static/target_dynamic 双槽位变量。
        target_role_available = bool(role_runtime.has_semantic_role('target'))

        target_robot_new_space_requested = bool(target_robot_new_space_debug_pointcloud)
        target_robot_new_space_fallback_reason = None
        target_robot_new_space_fallback_to_robot_only = False
        inactive_robot_arm = robot_scene_runtime_bundle.inactive_robot_arm
        if target_robot_new_space_debug_pointcloud:
            if _is_bbhd_realworld_dynamic_task(self.ctx, task_entrypoint):
                target_debugger.append(
                    'target-robot-new-space',
                    0,
                    'explicit_target_robot_new_space_enabled',
                    source_name=str(getattr(self.ctx, 'source_name', '') or ''),
                    task_entrypoint=str(task_entrypoint),
                )
            if not robot_scene_runtime_bundle.active_runtime_enabled():
                if geometry_enhancement_strict:
                    raise ValueError('target_robot_new_space_debug_pointcloud 需要可用的 robot articulated runtime。')
                cprint('[WARN] target+robot 新建3D空间模式缺少 active arm articulated runtime，回退普通主链。', 'yellow')
                target_robot_new_space_debug_pointcloud = False
                target_robot_new_space_fallback_reason = 'missing_active_robot_runtime'
                if _is_bbhd_realworld_dynamic_task(self.ctx, task_entrypoint):
                    robot_only_debug_pointcloud = True
                    target_robot_new_space_fallback_to_robot_only = True
                    target_debugger.append('target-robot-new-space', 0, 'fallback_to_robot_only', reason='missing_active_robot_runtime')
            elif not target_role_available:
                if geometry_enhancement_strict:
                    raise ValueError('target_robot_new_space_debug_pointcloud 需要 target role edit result。')
                cprint('[WARN] target+robot 新建3D空间模式缺少 target modeled state，回退普通主链。', 'yellow')
                target_robot_new_space_debug_pointcloud = False
                target_robot_new_space_fallback_reason = 'missing_target_modeled_state'
                if _is_bbhd_realworld_dynamic_task(self.ctx, task_entrypoint):
                    robot_only_debug_pointcloud = True
                    target_robot_new_space_fallback_to_robot_only = True
                    target_debugger.append('target-robot-new-space', 0, 'fallback_to_robot_only', reason='missing_target_modeled_state')
            else:
                try:
                    _report_progress(f'setup_{"left" if resolved_active_arm == "right" else "right"}_initial_arm')
                    robot_scene_runtime_bundle.prepare_inactive_arm_static_state(
                        self.ctx,
                        source_end_pose=getattr(parsed_source, 'end_pose', None),
                        resolved_active_arm=str(resolved_active_arm),
                        extract_source_joint_state_row=_extract_source_joint_state_row,
                        source_demo_idx=int(source_demo_idx),
                        task_entrypoint=str(task_entrypoint),
                    )
                    inactive_robot_arm = robot_scene_runtime_bundle.inactive_robot_arm
                    # inactive arm 的 state/entity 直到这里才真正构造出来。
                    # 因此只在更早时刻 add_robot(active) 是不够的；
                    # 这里统一走 bundle 的注册同步入口，让 controller request 集合成为唯一 scene 真相。
                    robot_scene_runtime_bundle.sync_scene_registration(scene_controller_runtime)
                except Exception as exc:
                    if geometry_enhancement_strict:
                        raise
                    cprint(f"[WARN] target+robot 新建3D空间模式初始化 {inactive_robot_arm} 初态失败，回退普通主链：{exc}", 'yellow')
                    target_debugger.append('target-robot-new-space', 0, 'inactive_arm_init_failed', inactive_arm=str(inactive_robot_arm), error=repr(exc))
                    target_robot_new_space_debug_pointcloud = False
                    target_robot_new_space_fallback_reason = 'inactive_arm_init_failed'
                    if _is_bbhd_realworld_dynamic_task(self.ctx, task_entrypoint):
                        robot_only_debug_pointcloud = True
                        target_robot_new_space_fallback_to_robot_only = True
                        target_debugger.append('target-robot-new-space', 0, 'fallback_to_robot_only', reason='inactive_arm_init_failed', inactive_arm=str(inactive_robot_arm))

        active_robot_frame_state_cache: dict[tuple[int, bytes], tuple[Any, ...]] = {}

        def _robot_frame_states_for_frame(frame_idx: int, new_end_pose_xyz: np.ndarray):
            pose_xyz = np.asarray(new_end_pose_xyz, dtype=np.float32).reshape(-1)
            cache_key = (int(frame_idx), pose_xyz.tobytes())
            cached = active_robot_frame_state_cache.get(cache_key, None)
            if cached is not None:
                target_robot_new_space_cache_stats['active_robot_frame_states_hits'] = int(target_robot_new_space_cache_stats.get('active_robot_frame_states_hits', 0)) + 1
                return list(cached)
            schedule_debug = _plan_replay_conveyor_pick_geometry() if (replay_all_source_ee and replay_conveyor_pick_enabled) else None
            joint_action_row_override = None
            joint_action_source = None
            if schedule_debug is not None:
                joint_action_row_override = np.asarray(schedule_debug['generated_joint_action'][int(frame_idx)], dtype=np.float32)
                if schedule_debug.get('gripper_policy_plan', None) is not None:
                    joint_action_source = 'replay_conveyor_pick_gripper_policy'
            # 这里必须传入已经写入 patched quaternion 的 endpose row。
            # 否则 articulated robot/IK 仍按源姿态生成夹爪点云，而 attachment 已按 patched yaw 旋转锤子，
            # 会出现“锤柄 yaw 了但左右爪指没跟着 yaw”的视觉/控制不一致。
            active_endpose_row = _source_end_pose_frame_for_output_frame(frame_idx, pose_xyz)
            states = robot_scene_runtime_bundle.synthesize_frame_states(
                self.ctx,
                frame_idx=frame_idx,
                source_endpose_row=active_endpose_row,
                ee_slice=ee_sl,
                new_end_pose_xyz=pose_xyz,
                source_seed_qpos=_extract_source_joint_state_row(frame_idx),
                joint_action_row_override=joint_action_row_override,
                joint_action_source=joint_action_source,
                fail_hard=robot_only_debug_pointcloud,
                strict=geometry_enhancement_strict,
            )
            active_robot_frame_state_cache[cache_key] = tuple(states)
            target_robot_new_space_cache_stats['active_robot_frame_states_misses'] = int(target_robot_new_space_cache_stats.get('active_robot_frame_states_misses', 0)) + 1
            return list(states)

        def _strip_target_leak_from_remainder(pcd_target: np.ndarray | None, pcd_remainder: np.ndarray | None):
            if pcd_target is None or pcd_remainder is None:
                return pcd_remainder, 0, 0.0
            if getattr(pcd_target, 'shape', (0,))[0] == 0 or getattr(pcd_remainder, 'shape', (0,))[0] == 0:
                return pcd_remainder, 0, 0.0
            try:
                target_xyz = np.asarray(pcd_target[:, :3], dtype=np.float32)
                remainder_xyz = np.asarray(pcd_remainder[:, :3], dtype=np.float32)
                bbox_extent = np.asarray(tar_bbox[1] - tar_bbox[0], dtype=np.float32)
                positive_extent = bbox_extent[np.isfinite(bbox_extent) & (bbox_extent > 1e-6)]
                base_extent = float(np.min(positive_extent)) if positive_extent.size > 0 else 0.03
                cleanup_radius = float(np.clip(base_extent * 0.25, 0.004, 0.012))
                tree = cKDTree(target_xyz)
                nearest_dist, _ = tree.query(remainder_xyz, k=1)
                keep_mask = np.asarray(nearest_dist > cleanup_radius, dtype=bool)
                removed_count = int(np.sum(~keep_mask))
                return pcd_remainder[keep_mask], removed_count, cleanup_radius
            except Exception:
                return pcd_remainder, 0, 0.0

        def _target_role_frame_states_for_frame(frame_idx: int):
            force_target_only = False
            force_object_only = False
            stage_name = 'target'
            if replay_all_source_ee and replay_conveyor_pick_enabled:
                force_target_only, force_object_only = _replay_conveyor_pick_role_flags(frame_idx, 'target')
                if force_object_only:
                    return []
                stage_name = _replay_conveyor_pick_semantic_stage_name(frame_idx, 'target')
            semantic_states = role_runtime.semantic_role_frame_states_for_frame(
                'target',
                frame_idx,
                stage_name=stage_name,
                force_target_only=force_target_only,
                force_object_only=force_object_only,
            )
            return [*semantic_states, *_extra_static_scene_role_frame_states_for_frame(frame_idx)]

        def _object_role_frame_states_for_frame(frame_idx: int):
            force_target_only = False
            force_object_only = False
            stage_name = 'object'
            if replay_all_source_ee and replay_conveyor_pick_enabled:
                force_target_only, force_object_only = _replay_conveyor_pick_role_flags(frame_idx, 'object')
                if force_target_only:
                    return []
                stage_name = _replay_conveyor_pick_semantic_stage_name(frame_idx, 'object')
            return [
                *role_runtime.semantic_role_frame_states_for_frame(
                    'object',
                    frame_idx,
                    stage_name=stage_name,
                    force_target_only=force_target_only,
                    force_object_only=force_object_only,
                ),
                *_extra_static_scene_role_frame_states_for_frame(frame_idx),
            ]


        scene_build_config = TaskOrchestrationSceneBuildConfig(
            debug_enabled=bool(debug_enabled),
            resolved_active_arm=str(resolved_active_arm),
            point_cloud_target_count=int(self.config.point_cloud_target_count),
            pointcloud_output_contract=str(self.config.pointcloud_output_contract),
            target_only_debug_include_remainder=bool(target_only_debug_include_remainder),
            inactive_robot_arm=None if robot_scene_runtime_bundle.inactive_robot_arm is None else str(robot_scene_runtime_bundle.inactive_robot_arm),
        )
        scene_build_ops = TaskOrchestrationSceneBuildOps(
            pcd_divide=self.ops.pcd_divide,
            pcd_translate=self.ops.pcd_translate,
            source_point_cloud_for_output_frame=_source_point_cloud_for_output_frame,
            prepare_source_pcd_for_output_frame=_prepare_source_pcd_for_output_frame,
            target_role_frame_states_for_frame=_target_role_frame_states_for_frame,
            object_frame_states_for_frame=_object_role_frame_states_for_frame,
            robot_frame_states_for_frame=_robot_frame_states_for_frame,
            split_left_static_points=self.ops.split_left_static_points,
            resample_pcd=self.ops.resample_pcd,
            debugger_append=target_debugger.append,
            profiler=draft_profiler,
        )

        teleoperator_arm_order = _teleoperator_dual_arm_order()
        teleoperator_arm_order_labels = [
            str(_teleoperator_arm_name(side))
            for side in teleoperator_arm_order
            if _teleoperator_arm_name(side) is not None
        ]
        active_robot_arm_label = _teleoperator_arm_name(resolved_active_arm)
        inactive_robot_arm_label = _teleoperator_arm_name(inactive_robot_arm)
        target_robot_new_space_reference_cache: dict[int, np.ndarray] = {}
        target_robot_new_space_target_frame_states_cache: dict[int, tuple[Any, ...]] = {}
        target_robot_new_space_object_frame_states_cache: dict[int, tuple[Any, ...]] = {}
        target_robot_new_space_target_scene_cache: dict[int, np.ndarray] = {}
        target_robot_new_space_object_scene_cache: dict[int, np.ndarray | None] = {}

        def _cached_target_robot_new_space_frame_value(cache: dict[int, Any], frame_idx: int, *, hit_key: str, miss_key: str, build_fn: Callable[[], Any]):
            cache_key = int(frame_idx)
            if cache_key in cache:
                _bump_target_robot_new_space_cache_stat(hit_key)
                return cache[cache_key]
            value = build_fn()
            cache[cache_key] = value
            _bump_target_robot_new_space_cache_stat(miss_key)
            return value

        def _compose_stage_scene_with_runtime(
            frame_idx: int,
            *,
            stage_name: str,
            source_pcd: np.ndarray,
            robot_states,
            stage_bundle,
            stage_translation: np.ndarray,
            base_scene_builder,
            debug_hook,
            route2_meta: dict[str, Any] | None = None,
            extra_parts=None,
            use_async_runtime: bool = False,
            route2_source_observation_scene: np.ndarray | None = None,
            route2_supplemental_pointcloud_parts=None,
            route2_articulated_geometry_states=None,
            route2_source_kind: str | None = None,
        ):
            scene_source_pcd = _scene_source_for_stage(frame_idx, raw_source_pcd=source_pcd)
            merged_route2_meta = None if route2_meta is None else dict(route2_meta)
            if cbpp_pure_edit_ablation:
                record = dict(pure_edit_robot_segmentation_records.get(int(frame_idx), {}) or {})
                if not record:
                    _pure_edit_robot_segmented_source_for_output_frame(frame_idx)
                    record = dict(pure_edit_robot_segmentation_records.get(int(frame_idx), {}) or {})
                merged_route2_meta = dict(merged_route2_meta or {})
                merged_route2_meta.update({
                    'ablation_variant': 'pure_edit',
                    'robot_pointcloud_source': 'source_observation_without_rpc',
                    'robot_pointcloud_source_path': pure_edit_robot_source_path,
                    'pure_edit_robot_segmentation': record,
                })
            return scene_controller_runtime.compose_stage_scene_with_runtime(
                frame_idx,
                stage_name=stage_name,
                source_pcd=scene_source_pcd,
                robot_states=robot_states,
                stage_bundle=stage_bundle,
                stage_translation=stage_translation,
                base_scene_builder=base_scene_builder,
                debug_hook=debug_hook,
                route2_meta=merged_route2_meta,
                extra_parts=extra_parts,
                use_async_runtime=use_async_runtime,
                route2_source_observation_scene=route2_source_observation_scene,
                route2_supplemental_pointcloud_parts=route2_supplemental_pointcloud_parts,
                route2_articulated_geometry_states=route2_articulated_geometry_states,
                route2_source_kind=route2_source_kind,
            )

        def _wo_rpc_route2_meta(extra: dict[str, Any] | None = None) -> dict[str, Any]:
            meta = {
                'ablation_variant': 'wo_rpc' if wo_rpc_ablation_enabled else ablation_variant,
                'rpc_enabled': bool(rpc_enabled),
                'robot_pointcloud_source': robot_pointcloud_source,
                'robot_pointcloud_source_path': wo_rpc_stage_aware_source_path,
                'rpc_articulated_robot_rendering_disabled': bool(wo_rpc_ablation_enabled),
                'endpose_generation_unchanged': True,
                'joint_action_ik_unchanged': True,
            }
            meta.update(dict(extra or {}))
            return meta

        def _source_scene_with_role_states(
            *,
            frame_idx: int,
            source_pcd: np.ndarray,
            role_states,
            role_removal_bboxes,
            movable_translation: np.ndarray,
            extra_movable_bbox=None,
            extra_parts=None,
            debug_hook=None,
        ):
            return scene_edit.build_robot_scene_with_role_frame_states(
                self.ctx,
                source_pcd,
                list(role_states or ()),
                np.asarray(movable_translation, dtype=np.float32),
                frame_idx,
                role_removal_bboxes=role_removal_bboxes,
                extra_movable_bbox=extra_movable_bbox,
                extra_parts=list(extra_parts or ()),
                debug_hook=debug_hook,
            )

        def _source_scene_for_component(
            *,
            frame_idx: int,
            reference: np.ndarray,
            rigid_frame_states,
            movable_translation: np.ndarray | None = None,
            role_removal_bboxes=None,
            extra_movable_bbox=None,
            extra_parts=None,
            debug_hook=None,
        ):
            return _source_scene_with_role_states(
                frame_idx=frame_idx,
                source_pcd=reference,
                role_states=list(rigid_frame_states or ()),
                role_removal_bboxes=role_removal_bboxes,
                movable_translation=np.zeros((3,), dtype=np.float32) if movable_translation is None else np.asarray(movable_translation, dtype=np.float32),
                extra_movable_bbox=extra_movable_bbox,
                extra_parts=list(extra_parts or ()),
                debug_hook=debug_hook,
            )

        def _wo_rpc_source_robot_points_for_stage(
            *,
            frame_idx: int,
            source_pcd: np.ndarray,
            stage_bundle,
            stage_translation: np.ndarray,
            extra_parts=None,
            debug_hook=None,
        ) -> tuple[np.ndarray, ...]:
            del source_pcd, extra_parts
            if not wo_rpc_ablation_enabled:
                return ()
            stage_name = _wo_rpc_semantic_stage_name_for_split(int(frame_idx), str(getattr(stage_bundle, 'stage_name', '') or ''))
            patch, record = _wo_rpc_stage_aware_robot_patch_for_output_frame(
                frame_idx,
                stage_name=stage_name,
                stage_translation=np.asarray(stage_translation, dtype=np.float32),
            )
            arr = np.asarray(patch, dtype=np.float32)
            if debug_hook is not None:
                try:
                    debug_hook({
                        'event': 'wo_rpc_stage_aware_source_robot_patch',
                        **dict(record),
                    })
                except Exception:
                    pass
            if arr.ndim != 2 or arr.shape[0] <= 0:
                return ()
            return (arr,)

        def _target_only_scene_builder(
            frame_idx: int,
            movable_translation: np.ndarray | None = None,
            *,
            scene_config: TaskOrchestrationSceneBuildConfig = scene_build_config,
            scene_ops: TaskOrchestrationSceneBuildOps = scene_build_ops,
        ):
            frame_states = scene_ops.target_role_frame_states_for_frame(frame_idx)
            reference = scene_ops.prepare_source_pcd_for_output_frame(frame_idx)
            target_only_scene = None if route2_output_contract_enabled else scene_edit.concat_role_frame_states(frame_states, reference=reference)
            pcd_remainder = None
            remainder_left_static = None
            remainder_movable = None
            translated_remainder = None
            remainder_removed_block_count = 0
            remainder_cleanup_radius = 0.0

            target_only_route2_meta = {
                'target_only_debug_include_remainder': bool(scene_config.target_only_debug_include_remainder),
                'route2_excludes_source_remainder': True,
            }
            if scene_config.target_only_debug_include_remainder:
                prepared_source_pcd = scene_ops.prepare_source_pcd_for_output_frame(frame_idx)
                _pcd_tar, pcd_remainder = scene_ops.pcd_divide(prepared_source_pcd, [tar_bbox])
                pcd_remainder, remainder_removed_block_count, remainder_cleanup_radius = _strip_target_leak_from_remainder(_pcd_tar, pcd_remainder)
                if movable_translation is None:
                    movable_translation = np.zeros((3,), dtype=np.float32)
                normalized_remainder = scene_edit.normalize_pcd_rgb255(pcd_remainder)
                if scene_ops.split_left_static_points is None:
                    remainder_left_static = normalized_remainder[:0]
                    remainder_movable = normalized_remainder
                else:
                    remainder_left_static, remainder_movable = scene_ops.split_left_static_points(
                        normalized_remainder,
                        active_arm=scene_config.resolved_active_arm,
                    )
                translated_remainder = scene_ops.pcd_translate(
                    remainder_movable,
                    np.asarray(movable_translation, dtype=np.float32),
                )
                merged_scene = None if route2_output_contract_enabled else scene_edit.concat_point_cloud_parts(
                    [remainder_left_static, translated_remainder, target_only_scene],
                    reference=reference,
                )
                target_only_route2_meta.update({
                    'remainder_removed_block_count': int(remainder_removed_block_count),
                    'remainder_cleanup_radius': float(remainder_cleanup_radius),
                })
                if str(self.config.pointcloud_output_contract) == 'debug_fuller_pointcloud':
                    merged_scene = _resample_scene_if_needed(
                        merged_scene,
                        target_n=scene_config.point_cloud_target_count,
                        resample_pcd=scene_ops.resample_pcd,
                        profiler=scene_ops.profiler,
                        profile_prefix='target_only.resample_detail',
                    )
            else:
                merged_scene = target_only_scene

            if scene_config.debug_enabled and scene_ops.debugger_append is not None:
                scene_ops.debugger_append(
                    'target-only',
                    frame_idx,
                    'target_only_scene',
                    target_only_count=int(target_only_scene.shape[0]) if target_only_scene is not None else 0,
                    remainder_count=int(pcd_remainder.shape[0]) if scene_config.target_only_debug_include_remainder and pcd_remainder is not None else 0,
                    translated_remainder_count=int(translated_remainder.shape[0]) if scene_config.target_only_debug_include_remainder and translated_remainder is not None else 0,
                    remainder_left_static_count=int(remainder_left_static.shape[0]) if scene_config.target_only_debug_include_remainder and remainder_left_static is not None else 0,
                    remainder_movable_count=int(remainder_movable.shape[0]) if scene_config.target_only_debug_include_remainder and remainder_movable is not None else 0,
                    merged_scene_count=int(merged_scene.shape[0]) if merged_scene is not None else 0,
                    remainder_removed_block_count=int(remainder_removed_block_count),
                    remainder_cleanup_radius=float(remainder_cleanup_radius),
                    movable_translation=np.asarray(movable_translation if movable_translation is not None else np.zeros((3,), dtype=np.float32), dtype=np.float32),
                    include_remainder=bool(scene_config.target_only_debug_include_remainder),
                    frame_state_count=int(len(frame_states)),
                )
            return scene_controller_runtime.finalize_component_scene(
                frame_idx,
                stage_name='target-only',
                source_kind='target_only_scene_components',
                scene=merged_scene,
                reference=reference,
                rigid_frame_states=frame_states,
                meta=target_only_route2_meta,
            )

        def _robot_only_scene_builder(
            frame_idx: int,
            new_end_pose_xyz: np.ndarray,
            *,
            scene_config: TaskOrchestrationSceneBuildConfig = scene_build_config,
            scene_ops: TaskOrchestrationSceneBuildOps = scene_build_ops,
        ):
            robot_states = scene_ops.robot_frame_states_for_frame(frame_idx, new_end_pose_xyz)
            reference = scene_ops.source_point_cloud_for_output_frame(frame_idx)
            if route2_output_contract_enabled:
                robot_scene = None
            elif robot_states:
                robot_scene = scene_edit.concat_articulated_role_frame_states(robot_states, reference=reference)
            else:
                robot_scene = role_geometry_edit.merge_role_frame_parts([], reference=reference)
            if str(self.config.pointcloud_output_contract) == 'debug_fuller_pointcloud':
                robot_scene = _resample_scene_if_needed(
                    robot_scene,
                    target_n=scene_config.point_cloud_target_count,
                    resample_pcd=scene_ops.resample_pcd,
                    profiler=scene_ops.profiler,
                    profile_prefix='robot_only.resample_detail',
                )

            if scene_config.debug_enabled and scene_ops.debugger_append is not None:
                scene_ops.debugger_append(
                    'robot-only',
                    frame_idx,
                    'robot_only_scene',
                    robot_scene_count=int(robot_scene.shape[0]) if robot_scene is not None else 0,
                    robot_frame_state_count=int(len(robot_states)),
                    sampling_mode=robot_scene_runtime_bundle.active_sampling_mode(),
                    sampled_link_names=robot_scene_runtime_bundle.active_sampled_link_names(),
                )
            if wo_rpc_ablation_enabled:
                source_robot_patch, source_robot_patch_record = _wo_rpc_stage_aware_robot_patch_for_output_frame(
                    frame_idx,
                    stage_name='robot-only',
                    stage_translation=_compute_trans_sofar_for_output_frame(new_end_pose_xyz, frame_idx),
                )
                return scene_controller_runtime.finalize_component_scene(
                    frame_idx,
                    stage_name='robot-only',
                    source_kind='robot_only_scene_components_without_rpc',
                    scene=None,
                    reference=reference,
                    articulated_geometry_states=(),
                    supplemental_pointcloud_parts=(source_robot_patch,),
                    meta=_wo_rpc_route2_meta({
                        'robot_frame_state_count': int(len(robot_states)),
                        'route2_excludes_source_remainder': True,
                        'wo_rpc_component': 'robot_only',
                        'wo_rpc_source_robot_patch': dict(source_robot_patch_record),
                    }),
                )
            return scene_controller_runtime.finalize_component_scene(
                frame_idx,
                stage_name='robot-only',
                source_kind='robot_only_scene_components',
                scene=robot_scene,
                reference=reference,
                articulated_frame_states=robot_states,
                meta={
                    'robot_frame_state_count': int(len(robot_states)),
                    'route2_excludes_source_remainder': True,
                },
            )

        def _target_robot_new_space_scene_builder(
            frame_idx: int,
            new_end_pose_xyz: np.ndarray,
            *,
            scene_config: TaskOrchestrationSceneBuildConfig = scene_build_config,
            scene_ops: TaskOrchestrationSceneBuildOps = scene_build_ops,
        ):
            with draft_profiler.time_block('target_robot_new_space.reference_fetch'):
                reference = _cached_target_robot_new_space_frame_value(
                    target_robot_new_space_reference_cache,
                    frame_idx,
                    hit_key='reference_hits',
                    miss_key='reference_misses',
                    build_fn=lambda: scene_ops.source_point_cloud_for_output_frame(frame_idx),
                )
            with draft_profiler.time_block('target_robot_new_space.target_frame_states_fetch'):
                target_frame_states = _cached_target_robot_new_space_frame_value(
                    target_robot_new_space_target_frame_states_cache,
                    frame_idx,
                    hit_key='target_frame_states_hits',
                    miss_key='target_frame_states_misses',
                    build_fn=lambda: tuple(scene_ops.target_role_frame_states_for_frame(frame_idx)),
                )
            with draft_profiler.time_block('target_robot_new_space.object_frame_states_fetch'):
                object_frame_states = _cached_target_robot_new_space_frame_value(
                    target_robot_new_space_object_frame_states_cache,
                    frame_idx,
                    hit_key='object_frame_states_hits',
                    miss_key='object_frame_states_misses',
                    build_fn=lambda: tuple(scene_ops.object_frame_states_for_frame(frame_idx)),
                )
            with draft_profiler.time_block('target_robot_new_space.active_robot_synthesis'):
                active_robot_states = scene_ops.robot_frame_states_for_frame(frame_idx, new_end_pose_xyz)

            target_scene = None
            object_scene = None
            active_robot_scene = None
            inactive_robot_scene = None
            merged_scene = None
            # active arm 当前帧 articulated state 在前面的 synthesis 阶段已经回写到 entity request；
            # 这里的双臂 resolution 统一只从 controller request 读取 scene truth。
            dual_arm_scene_resolution = robot_scene_composition.resolve_dual_arm_scene_resolution(
                scene_controller_runtime=scene_controller_runtime,
                robot_scene_runtime_bundle=robot_scene_runtime_bundle,
                resolved_active_arm=str(resolved_active_arm),
                teleoperator_arm_order=teleoperator_arm_order,
                teleoperator_arm_name_resolver=_teleoperator_arm_name,
                frame_idx=int(frame_idx),
                reference=reference,
                route2_output_contract_enabled=bool(route2_output_contract_enabled),
            )
            if not route2_output_contract_enabled:
                with draft_profiler.time_block('target_robot_new_space.target_scene_concat'):
                    target_scene = _cached_target_robot_new_space_frame_value(
                        target_robot_new_space_target_scene_cache,
                        frame_idx,
                        hit_key='target_scene_hits',
                        miss_key='target_scene_misses',
                        build_fn=lambda: scene_edit.concat_role_frame_states(list(target_frame_states), reference=reference),
                    )
                with draft_profiler.time_block('target_robot_new_space.object_scene_concat'):
                    object_scene = _cached_target_robot_new_space_frame_value(
                        target_robot_new_space_object_scene_cache,
                        frame_idx,
                        hit_key='object_scene_hits',
                        miss_key='object_scene_misses',
                        build_fn=lambda: (scene_edit.concat_role_frame_states(list(object_frame_states), reference=reference) if object_frame_states else None),
                    )
                with draft_profiler.time_block('target_robot_new_space.active_robot_scene_concat'):
                    active_robot_scene = dual_arm_scene_resolution.active_scene
                with draft_profiler.time_block('target_robot_new_space.inactive_robot_scene_reuse'):
                    inactive_robot_scene = dual_arm_scene_resolution.inactive_scene
                with draft_profiler.time_block('target_robot_new_space.merge'):
                    merged_scene = scene_edit.concat_point_cloud_parts(
                        [*dual_arm_scene_resolution.ordered_robot_scenes, target_scene, object_scene],
                        reference=reference,
                    )
            target_robot_new_space_route2_meta = None
            if route2_output_contract_enabled:
                ordered_articulated_inputs = list(dual_arm_scene_resolution.ordered_articulated_inputs)
                arm_slots = list(dual_arm_scene_resolution.arm_slots)
                active_input_count = int(dual_arm_scene_resolution.active_input_count)
                inactive_input_count = int(dual_arm_scene_resolution.inactive_input_count)
                target_robot_new_space_route2_meta = {
                    'target_frame_state_count': int(len(target_frame_states)),
                    'object_frame_state_count': int(len(object_frame_states)),
                    'active_robot_frame_state_count': int(len(active_robot_states)),
                    'inactive_robot_frame_state_count': int(inactive_input_count),
                    'active_robot_articulated_input_count': int(active_input_count),
                    'inactive_robot_articulated_input_count': int(inactive_input_count),
                    'resolved_active_arm': str(resolved_active_arm),
                    'resolved_active_arm_label': active_robot_arm_label,
                    'inactive_robot_arm': scene_config.inactive_robot_arm,
                    'inactive_robot_arm_label': inactive_robot_arm_label,
                    'teleoperator_dual_arm_order': list(teleoperator_arm_order),
                    'teleoperator_dual_arm_order_labels': list(teleoperator_arm_order_labels),
                    'articulated_arm_slots': list(arm_slots),
                    'cache_stats': dict(target_robot_new_space_cache_stats),
                    'route2_excludes_source_remainder': True,
                }
            else:
                ordered_articulated_inputs = ()
            with draft_profiler.time_block('target_robot_new_space.resample'):
                if str(self.config.pointcloud_output_contract) == 'debug_fuller_pointcloud':
                    merged_scene = _resample_scene_if_needed(
                        merged_scene,
                        target_n=scene_config.point_cloud_target_count,
                        resample_pcd=scene_ops.resample_pcd,
                        profiler=scene_ops.profiler,
                        profile_prefix='target_robot_new_space.resample_detail',
                    )

            source_robot_patch = None
            if wo_rpc_ablation_enabled:
                source_robot_patch, source_robot_patch_record = _wo_rpc_stage_aware_robot_patch_for_output_frame(
                    frame_idx,
                    stage_name='target-robot-new-space',
                    stage_translation=_compute_trans_sofar_for_output_frame(new_end_pose_xyz, frame_idx),
                )
                if target_robot_new_space_route2_meta is None:
                    target_robot_new_space_route2_meta = {}
                target_robot_new_space_route2_meta.update({
                    'active_robot_articulated_input_count': 0,
                    'inactive_robot_articulated_input_count': 0,
                    'wo_rpc_component': 'target_robot_new_space',
                    'route2_excludes_source_remainder': True,
                    'wo_rpc_source_robot_patch': dict(source_robot_patch_record),
                })
                ordered_articulated_inputs = ()

            if scene_config.debug_enabled and scene_ops.debugger_append is not None:
                scene_ops.debugger_append(
                    'target-robot-new-space',
                    frame_idx,
                    'target_robot_new_space_scene',
                    target_scene_count=int(target_scene.shape[0]) if target_scene is not None else 0,
                    object_scene_count=int(object_scene.shape[0]) if object_scene is not None else 0,
                    active_robot_scene_count=int(active_robot_scene.shape[0]) if active_robot_scene is not None else 0,
                    inactive_robot_scene_count=int(inactive_robot_scene.shape[0]) if inactive_robot_scene is not None else 0,
                    active_robot_frame_state_count=int(len(active_robot_states)),
                    merged_scene_count=int(merged_scene.shape[0]) if merged_scene is not None else 0,
                    resolved_active_arm=str(resolved_active_arm),
                    resolved_active_arm_label=active_robot_arm_label,
                    inactive_robot_arm=scene_config.inactive_robot_arm,
                    inactive_robot_arm_label=inactive_robot_arm_label,
                    teleoperator_dual_arm_order=list(teleoperator_arm_order),
                    teleoperator_dual_arm_order_labels=list(teleoperator_arm_order_labels),
                    cache_stats=dict(target_robot_new_space_cache_stats),
                )
            if wo_rpc_ablation_enabled:
                return scene_controller_runtime.finalize_component_scene(
                    frame_idx,
                    stage_name='target-robot-new-space',
                    source_kind='target_robot_new_space_components_without_rpc',
                    scene=merged_scene,
                    reference=reference,
                    rigid_frame_states=[*list(target_frame_states), *list(object_frame_states)],
                    articulated_geometry_states=ordered_articulated_inputs,
                    supplemental_pointcloud_parts=(source_robot_patch,),
                    meta=_wo_rpc_route2_meta(target_robot_new_space_route2_meta),
                )
            return scene_controller_runtime.finalize_component_scene(
                frame_idx,
                stage_name='target-robot-new-space',
                source_kind='target_robot_new_space_components',
                scene=merged_scene,
                reference=reference,
                rigid_frame_states=[*list(target_frame_states), *list(object_frame_states)],
                articulated_geometry_states=ordered_articulated_inputs,
                meta=target_robot_new_space_route2_meta,
            )

        def _profiled_target_only_scene_builder(frame_idx: int, movable_translation: np.ndarray | None = None):
            with draft_profiler.time_block('target_only_scene_builder'):
                return _target_only_scene_builder(frame_idx, movable_translation)

        def _profiled_robot_only_scene_builder(frame_idx: int, new_end_pose_xyz: np.ndarray):
            with draft_profiler.time_block('robot_only_scene_builder'):
                return _robot_only_scene_builder(frame_idx, new_end_pose_xyz)

        def _profiled_target_robot_new_space_scene_builder(frame_idx: int, new_end_pose_xyz: np.ndarray):
            with draft_profiler.time_block('target_robot_new_space_scene_builder'):
                return _target_robot_new_space_scene_builder(frame_idx, new_end_pose_xyz)

        def _maybe_build_debug_shortcut_scene(
            frame_idx: int,
            new_end_pose_xyz: np.ndarray,
            *,
            target_only_translation_builder: Callable[[], np.ndarray],
        ) -> np.ndarray | None:
            # 这里优先看 runtime 语义角色是否存在，而不是继续在 scene builder 中
            # 硬编码 target_static_edit_result / target_dynamic_edit_result 两套旧结果。
            if target_robot_new_space_debug_pointcloud and robot_scene_runtime_bundle.active_runtime_enabled() and target_role_available:
                return _profiled_target_robot_new_space_scene_builder(frame_idx, new_end_pose_xyz)
            if robot_only_debug_pointcloud and robot_scene_runtime_bundle.active_runtime_enabled():
                return _profiled_robot_only_scene_builder(frame_idx, new_end_pose_xyz)
            if target_only_debug_pointcloud and target_role_available:
                return _profiled_target_only_scene_builder(
                    frame_idx,
                    np.asarray(target_only_translation_builder(), dtype=np.float32),
                )
            return None

        def _build_translated_target_base_scene(stage_name: str, source_pcd: np.ndarray, movable_translation: np.ndarray, frame_idx: int):
            scene_source_pcd = _scene_prepared_source_for_stage(frame_idx, prepared_source_pcd=source_pcd)
            pcd_tar, pcd_obj_robot = self.ops.pcd_divide(scene_source_pcd, [tar_bbox])
            pcd_tar = self.ops.pcd_translate(pcd_tar, _target_translation_for_frame(frame_idx))
            return scene_edit.merge_static_and_translated_movable(
                self.ctx,
                pcd_obj_robot,
                movable_translation,
                frame_idx,
                extra_movable_bbox=obj_bbox,
                extra_parts=[pcd_tar],
                debug_hook=target_debugger.make_stage_debug_hook(stage_name, frame_idx),
            )

        def _record_target_flow_debug(
            stage_name: str,
            frame_idx: int,
            source_pcd: np.ndarray,
            *,
            bbox_list,
            target_mask_idx: int,
            scene_translation: np.ndarray,
            extra_movable_bbox,
        ) -> None:
            if not debug_enabled:
                return
            selected_masks, remainder_mask = target_debugger.compute_divide_masks(source_pcd, bbox_list)
            target_debugger.record_target_flow(
                stage_name,
                frame_idx,
                source_pcd,
                bbox_list=selected_masks,
                target_mask=selected_masks[int(target_mask_idx)],
                scene_mask=remainder_mask,
                scene_translation=scene_translation,
                target_translation=_target_translation_for_frame(frame_idx),
                extra_movable_bbox=extra_movable_bbox,
            )

        def _record_translated_target_integrity_debug(stage_name: str, frame_idx: int, scene: np.ndarray, *, prepared_pcd: np.ndarray):
            if debug_enabled and (not route2_output_contract_enabled):
                target_debugger.record_translated_target_integrity(
                    stage_name,
                    frame_idx,
                    scene,
                    prepared_pcd=prepared_pcd,
                    target_translation=_target_translation_for_frame(frame_idx),
                    ops=self.ops,
                )

        def _route2_output_scene(scene: np.ndarray, *, reference: np.ndarray) -> np.ndarray:
            return scene_controller_runtime.route2_output_scene(scene, reference=reference)

        def _build_translated_target_stage_scene(
            *,
            frame_idx: int,
            stage_name: str,
            stage_end_pose_xyz: np.ndarray,
            prepared_source_pcd: np.ndarray,
            source_scene_reference: np.ndarray,
            stage_translation: np.ndarray,
            compose_translation: np.ndarray | None = None,
            route2_meta_builder: Callable[[Any], dict[str, Any] | None] | None = None,
            use_async_runtime: bool = False,
        ) -> np.ndarray:
            return common_translated_target_scene.build_translated_target_stage_scene(
                frame_idx=frame_idx,
                stage_name=stage_name,
                stage_end_pose_xyz=stage_end_pose_xyz,
                prepared_source_pcd=prepared_source_pcd,
                source_scene_reference=source_scene_reference,
                stage_translation=stage_translation,
                record_target_flow_debug=lambda stage_name, frame_idx, prepared_source_pcd, stage_translation: _record_target_flow_debug(
                    stage_name,
                    frame_idx,
                    prepared_source_pcd,
                    bbox_list=[tar_bbox],
                    target_mask_idx=0,
                    scene_translation=stage_translation,
                    extra_movable_bbox=obj_bbox,
                ),
                resolve_stage_role_bundle=lambda frame_idx, stage_name: _build_stage_role_bundle_from_runtime(
                    frame_idx,
                    stage_name=stage_name,
                    default_extra_movable_bbox=obj_bbox,
                    force_target_only=_replay_conveyor_pick_role_flags(frame_idx, stage_name)[0],
                    force_object_only=_replay_conveyor_pick_role_flags(frame_idx, stage_name)[1],
                ),
                robot_frame_states_builder=_robot_frame_states_for_frame,
                compose_stage_scene=_compose_stage_scene_with_runtime,
                build_base_scene=_build_translated_target_base_scene,
                make_stage_debug_hook=target_debugger.make_stage_debug_hook,
                record_integrity_debug=lambda stage_name, frame_idx, scene, prepared_source_pcd: _record_translated_target_integrity_debug(
                    stage_name,
                    frame_idx,
                    scene,
                    prepared_pcd=prepared_source_pcd,
                ),
                route2_output_scene=_route2_output_scene,
                compose_translation=compose_translation,
                route2_meta_builder=(
                    route2_meta_builder
                    if not wo_rpc_ablation_enabled
                    else lambda stage_bundle: _wo_rpc_route2_meta(
                        None if route2_meta_builder is None else route2_meta_builder(stage_bundle)
                    )
                ),
                route2_supplemental_pointcloud_builder=(
                    None
                    if not wo_rpc_ablation_enabled
                    else lambda frame_idx, stage_name, source_pcd, stage_bundle, stage_translation, debug_hook: _wo_rpc_source_robot_points_for_stage(
                        frame_idx=frame_idx,
                        source_pcd=source_pcd,
                        stage_bundle=stage_bundle,
                        stage_translation=stage_translation,
                        extra_parts=[],
                        debug_hook=debug_hook,
                    )
                ),
                route2_articulated_geometry_states_builder=(None if not wo_rpc_ablation_enabled else lambda **_kwargs: ()),
                route2_source_kind=('stage_geometry_state_camera_components_without_rpc' if wo_rpc_ablation_enabled else None),
                use_async_runtime=use_async_runtime,
            )

        if not robot_only_debug_pointcloud:
            target_debugger.record_initial_target_frame0_debug(
                source_demo=source_demo,
                target_translation=_target_translation_for_frame(0),
                ops=self.ops,
            )

        grasp_window = common_grasp_stage.build_grasp_stage_window(stage_plan)
        grasp_xyz_schedule = common_grasp_stage.build_source_driven_grasp_schedule(
            source_demo,
            grasp_window=grasp_window,
            ee_slice=ee_sl,
        )

        def _build_grasp_motion1_scene(frame_idx, new_end_pose_xyz):
            shortcut_scene = _maybe_build_debug_shortcut_scene(
                frame_idx,
                new_end_pose_xyz,
                target_only_translation_builder=lambda: _compute_trans_sofar_for_output_frame(new_end_pose_xyz, frame_idx),
            )
            if shortcut_scene is not None:
                return shortcut_scene
            trans_offset = _compute_trans_sofar_for_output_frame(new_end_pose_xyz, frame_idx)
            raw_source_for_frame = source_demo["point_cloud"][frame_idx]
            scene_source_for_frame = _scene_source_for_stage(frame_idx, raw_source_pcd=raw_source_for_frame)
            prepared = _scene_prepared_source_for_stage(frame_idx) if (debug_enabled or route2_output_contract_enabled) else None
            _record_target_flow_debug(
                'motion1',
                frame_idx,
                prepared,
                bbox_list=[obj_bbox, tar_bbox],
                target_mask_idx=1,
                scene_translation=trans_offset,
                extra_movable_bbox=None,
            )
            extra_parts = []
            force_target_only, force_object_only = _replay_conveyor_pick_role_flags(frame_idx, 'motion1')
            _resolved_stage_name, stage_bundle = _build_stage_role_bundle_from_runtime(
                frame_idx,
                stage_name='motion1',
                default_extra_movable_bbox=None,
                force_target_only=force_target_only,
                force_object_only=force_object_only,
            )
            object_modeled_active = bool(stage_bundle.object_modeled_active)
            target_role_active = any(
                str(getattr(state, 'role', '') or '').strip().lower() == 'target'
                for state in list(stage_bundle.rigid_role_states or ())
            )

            if (not object_modeled_active) and target_role_active:
                source_pcd = prepared if prepared is not None else _scene_prepared_source_for_stage(frame_idx)
                pcd_obj, _pcd_tar_removed, _pcd_robot = self.ops.pcd_divide(source_pcd, [obj_bbox, tar_bbox])
                pcd_obj = self.ops.pcd_translate(pcd_obj, np.zeros((3,), dtype=np.float32))
                extra_parts.append(pcd_obj)

            robot_states = _robot_frame_states_for_frame(frame_idx, new_end_pose_xyz)
            scene = _compose_stage_scene_with_runtime(
                frame_idx,
                stage_name='motion1',
                source_pcd=scene_source_for_frame,
                robot_states=robot_states,
                stage_bundle=stage_bundle,
                stage_translation=trans_offset,
                base_scene_builder=lambda: scene_edit.build_object_target_robot_scene(
                    self.ctx,
                    scene_source_for_frame,
                    obj_bbox,
                    tar_bbox,
                    np.zeros((3,), dtype=np.float32),
                    tar_trans_vec,
                    trans_offset,
                    frame_idx,
                    debug_hook=target_debugger.make_stage_debug_hook('motion1', frame_idx),
                ),
                debug_hook=target_debugger.make_stage_debug_hook('motion1', frame_idx),
                route2_meta=(
                    _wo_rpc_route2_meta({
                        'background_extra_part_count': int(len(extra_parts)),
                        'stage_bundle_role_count': int(len(stage_bundle.rigid_role_states)),
                        'stage_bundle_robot_request_summary': dict(stage_bundle.robot_request_summary or {}),
                    })
                    if wo_rpc_ablation_enabled
                    else {
                        'background_extra_part_count': int(len(extra_parts)),
                        'stage_bundle_role_count': int(len(stage_bundle.rigid_role_states)),
                        'stage_bundle_robot_request_summary': dict(stage_bundle.robot_request_summary or {}),
                    }
                ),
                extra_parts=extra_parts,
                use_async_runtime=False,
                route2_supplemental_pointcloud_parts=(
                    None
                    if not wo_rpc_ablation_enabled
                    else _wo_rpc_source_robot_points_for_stage(
                        frame_idx=frame_idx,
                        source_pcd=scene_source_for_frame,
                        stage_bundle=stage_bundle,
                        stage_translation=trans_offset,
                        extra_parts=extra_parts,
                        debug_hook=target_debugger.make_stage_debug_hook('motion1', frame_idx),
                    )
                ),
                route2_articulated_geometry_states=(None if not wo_rpc_ablation_enabled else ()),
                route2_source_kind=('stage_geometry_state_camera_components_without_rpc' if wo_rpc_ablation_enabled else None),
            )
            if debug_enabled and prepared is not None and (not route2_output_contract_enabled):
                _record_translated_target_integrity_debug('motion1', frame_idx, scene, prepared_pcd=prepared)
                target_debugger.record_initial_pointwise_transform_consistency(
                    'motion1',
                    frame_idx,
                    scene,
                    source_demo=source_demo,
                    target_translation=_target_translation_for_frame(frame_idx),
                    ops=self.ops,
                )
            return scene_controller_runtime.route2_output_scene(scene, reference=source_demo["point_cloud"][frame_idx])

        def _build_grasp_skill1_scene(frame_idx, skill1_end_pose_xyz):
            trans_sofar_at_grasp_frame = _compute_trans_sofar_for_output_frame(skill1_end_pose_xyz, frame_idx)
            shortcut_scene = _maybe_build_debug_shortcut_scene(
                frame_idx,
                skill1_end_pose_xyz,
                target_only_translation_builder=lambda: trans_sofar_at_grasp_frame,
            )
            if shortcut_scene is not None:
                return shortcut_scene
            source_pcd = _scene_prepared_source_for_stage(frame_idx)
            # 这里直接复用 controller 产出的单一 stage bundle，
            # 并把 bundle 统计写进调试/验收元信息，方便继续压薄主链。
            return _build_translated_target_stage_scene(
                frame_idx=frame_idx,
                stage_name='skill1',
                stage_end_pose_xyz=np.asarray(skill1_end_pose_xyz, dtype=np.float32),
                prepared_source_pcd=source_pcd,
                source_scene_reference=_scene_source_for_stage(frame_idx),
                stage_translation=trans_sofar_at_grasp_frame,
                route2_meta_builder=lambda stage_bundle: {
                    'stage_bundle_role_count': int(len(stage_bundle.rigid_role_states)),
                    'stage_bundle_robot_request_summary': dict(stage_bundle.robot_request_summary or {}),
                },
                use_async_runtime=False,
            )



        def grasp_scene_builder(frame_idx, new_end_pose_xyz):
            if grasp_window.substage_name_for_frame(frame_idx) == 'motion1':
                return _build_grasp_motion1_scene(frame_idx, new_end_pose_xyz)
            return _build_grasp_skill1_scene(frame_idx, new_end_pose_xyz)

        canonical_pointcloud_stats = {
            'frame_count': 0,
            'underfilled_frame_indices': [],
            'visible_front_surface_counts': [],
            'sampling_impls': [],
            'fallback_reasons': [],
            'finalization_routes': [],
            'final_input_source_kinds': [],
            'route2_stage_names': [],
            'route2_source_frame_indices': [],
            'route2_output_frame_indices': [],
            'route2_rigid_geometry_state_counts': [],
            'route2_articulated_geometry_state_counts': [],
            'route2_rigid_role_counts': [],
            'route2_articulated_role_counts': [],
            'route2_renderable_scene_primitive_counts': [],
            'route2_source_observation_point_counts': [],
            'route2_supplemental_pointcloud_point_counts': [],
            'route2_dynamic_patch_raw_point_counts': [],
            'route2_dynamic_patch_sampled_point_counts': [],
            'route2_dynamic_patch_remaining_scene_target_counts': [],
            'route2_dynamic_patch_scene_allocation_used_flags': [],
            'route2_hybrid_supplemental_pointcloud_used_flags': [],
            'route2_rpc_articulated_robot_removed_flags': [],
            'route2_excludes_source_remainder_flags': [],
            'route2_robot_pointcloud_sources': [],
            'route2_robot_pointcloud_source_paths': [],
            'route2_ablation_variants': [],
            'route2_rpc_enabled_flags': [],
            'route2_endpose_generation_unchanged_flags': [],
            'route2_joint_action_ik_unchanged_flags': [],
            'route2_frozen_episode29_contract_flags': [],
            'route2_render_first_contract_satisfied_flags': [],
            'route2_one_pass_contract_satisfied_flags': [],
            'canonical_observation_contract_satisfied_flags': [],
            'canonical_pointcloud_fallback_used_flags': [],
            'route2_pointcloud_fallback_used_flags': [],
            'route2_final_sampler_impls': [],
            'canonical_observation_routes': [],
            'canonical_source_kinds': [],
            'canonical_sampling_orders': [],
            'canonical_valid_mask_impls': [],
            'route2_position_cap_samplers': [],
            'route2_position_cap_applied_frame_indices': [],
            'route2_position_fps_use_cuda_flags': [],
            'route2_position_fps_random_start_flags': [],
            'route2_articulated_position_color_sources': [],
            'route2_articulated_resolved_link_rgb': [],
            'route2_zero_point_diagnostics': [],
            'target_import_debug_series': [],
            'extra_role_import_debug_series': [],
            'route2_timing_sums': {},
            'route2_timing_counts': {},
        }

        def _finalize_output_pointcloud(frame_idx: int, scene: np.ndarray) -> np.ndarray:
            with draft_profiler.time_block('pointcloud_finalization.total'):
                finalized, finalize_metrics = scene_controller_runtime.finalize_output_pointcloud(
                    frame_idx,
                    scene,
                    output_contract=pointcloud_output_contract,
                    target_n=self.config.point_cloud_target_count,
                    canonical_sampling_mode=self.config.pointcloud_canonical_sampling_mode,
                )
            for timing_key in (
                'route2_finalize_total_s',
                'adapter_render_scene_ready_s',
                'adapter_lighting_s',
                'adapter_camera_spec_s',
                'adapter_actor_update_s',
                'adapter_prune_s',
                'adapter_camera_get_or_create_s',
                'adapter_scene_update_render_s',
                'adapter_extract_world_pcd_s',
                'adapter_import_debug_s',
            ):
                timing_value = finalize_metrics.get(timing_key, None)
                if timing_value is None:
                    continue
                canonical_pointcloud_stats['route2_timing_sums'][timing_key] = float(canonical_pointcloud_stats['route2_timing_sums'].get(timing_key, 0.0)) + float(timing_value)
                canonical_pointcloud_stats['route2_timing_counts'][timing_key] = int(canonical_pointcloud_stats['route2_timing_counts'].get(timing_key, 0)) + 1
            if canonical_output_contract_enabled:
                visible_count = int(finalize_metrics.get('post_resample_count', finalized.shape[0] if finalized is not None else 0))
                canonical_pointcloud_stats['frame_count'] += 1
                canonical_pointcloud_stats['visible_front_surface_counts'].append(visible_count)
                canonical_pointcloud_stats['sampling_impls'].append(str(finalize_metrics.get('strict_visible_surface_impl', 'unknown')))
                canonical_pointcloud_stats['finalization_routes'].append(str(finalize_metrics.get('pointcloud_finalization_route', 'unknown')))
                canonical_pointcloud_stats['final_input_source_kinds'].append(str(finalize_metrics.get('final_input_source_kind', 'unknown')))
                fallback_reason = str(finalize_metrics.get('position_fallback', finalize_metrics.get('clip_fallback', '')) or '').strip()
                if fallback_reason:
                    canonical_pointcloud_stats['fallback_reasons'].append({
                        'frame_idx': int(frame_idx),
                        'reason': fallback_reason,
                    })
                if visible_count < int(self.config.point_cloud_target_count):
                    canonical_pointcloud_stats['underfilled_frame_indices'].append(int(frame_idx))
                route2_meta = finalize_metrics.get('route2_meta', {}) or {}
                route2_stage_name = route2_meta.get('stage_name', None)
                if route2_stage_name not in (None, ''):
                    canonical_pointcloud_stats['route2_stage_names'].append(str(route2_stage_name))
                route2_source_frame_idx = finalize_metrics.get('route2_source_frame_idx', None)
                if route2_source_frame_idx is not None:
                    canonical_pointcloud_stats['route2_source_frame_indices'].append(int(route2_source_frame_idx))
                route2_output_frame_idx = finalize_metrics.get('route2_output_frame_idx', None)
                if route2_output_frame_idx is not None:
                    canonical_pointcloud_stats['route2_output_frame_indices'].append(int(route2_output_frame_idx))
                for metric_key, stats_key in (
                    ('route2_rigid_geometry_state_count', 'route2_rigid_geometry_state_counts'),
                    ('route2_articulated_geometry_state_count', 'route2_articulated_geometry_state_counts'),
                    ('route2_rigid_role_count', 'route2_rigid_role_counts'),
                    ('route2_articulated_role_count', 'route2_articulated_role_counts'),
                    ('route2_renderable_scene_primitive_count', 'route2_renderable_scene_primitive_counts'),
                    ('route2_source_observation_point_count', 'route2_source_observation_point_counts'),
                    ('route2_supplemental_pointcloud_point_count', 'route2_supplemental_pointcloud_point_counts'),
                    ('route2_dynamic_patch_raw_point_count', 'route2_dynamic_patch_raw_point_counts'),
                    ('route2_dynamic_patch_sampled_point_count', 'route2_dynamic_patch_sampled_point_counts'),
                    ('route2_dynamic_patch_remaining_scene_target_count', 'route2_dynamic_patch_remaining_scene_target_counts'),
                ):
                    metric_value = finalize_metrics.get(metric_key, None)
                    if metric_value is not None:
                        canonical_pointcloud_stats[stats_key].append(int(metric_value))
                if 'route2_rpc_articulated_robot_removed' in finalize_metrics:
                    canonical_pointcloud_stats['route2_rpc_articulated_robot_removed_flags'].append(bool(finalize_metrics.get('route2_rpc_articulated_robot_removed', False)))
                if 'route2_hybrid_supplemental_pointcloud_used' in finalize_metrics:
                    canonical_pointcloud_stats['route2_hybrid_supplemental_pointcloud_used_flags'].append(bool(finalize_metrics.get('route2_hybrid_supplemental_pointcloud_used', False)))
                if 'route2_dynamic_patch_scene_allocation_used' in finalize_metrics:
                    canonical_pointcloud_stats['route2_dynamic_patch_scene_allocation_used_flags'].append(bool(finalize_metrics.get('route2_dynamic_patch_scene_allocation_used', False)))
                if 'route2_excludes_source_remainder' in finalize_metrics:
                    canonical_pointcloud_stats['route2_excludes_source_remainder_flags'].append(bool(finalize_metrics.get('route2_excludes_source_remainder', False)))
                route2_ablation_variant = str(route2_meta.get('ablation_variant', '') or '').strip().lower()
                if route2_ablation_variant:
                    canonical_pointcloud_stats['route2_ablation_variants'].append(route2_ablation_variant)
                route2_robot_pointcloud_source = str(route2_meta.get('robot_pointcloud_source', '') or '').strip().lower()
                if route2_robot_pointcloud_source:
                    canonical_pointcloud_stats['route2_robot_pointcloud_sources'].append(route2_robot_pointcloud_source)
                route2_robot_pointcloud_source_path = str(route2_meta.get('robot_pointcloud_source_path', '') or '').strip()
                if route2_robot_pointcloud_source_path:
                    canonical_pointcloud_stats['route2_robot_pointcloud_source_paths'].append(route2_robot_pointcloud_source_path)
                if 'rpc_enabled' in route2_meta:
                    canonical_pointcloud_stats['route2_rpc_enabled_flags'].append(bool(route2_meta.get('rpc_enabled', True)))
                if 'endpose_generation_unchanged' in route2_meta:
                    canonical_pointcloud_stats['route2_endpose_generation_unchanged_flags'].append(bool(route2_meta.get('endpose_generation_unchanged', False)))
                if 'joint_action_ik_unchanged' in route2_meta:
                    canonical_pointcloud_stats['route2_joint_action_ik_unchanged_flags'].append(bool(route2_meta.get('joint_action_ik_unchanged', False)))
                if 'route2_frozen_episode29_contract' in finalize_metrics:
                    canonical_pointcloud_stats['route2_frozen_episode29_contract_flags'].append(bool(finalize_metrics.get('route2_frozen_episode29_contract', False)))
                if 'route2_render_first_contract_satisfied' in finalize_metrics:
                    canonical_pointcloud_stats['route2_render_first_contract_satisfied_flags'].append(bool(finalize_metrics.get('route2_render_first_contract_satisfied', False)))
                if 'route2_one_pass_contract_satisfied' in finalize_metrics:
                    canonical_pointcloud_stats['route2_one_pass_contract_satisfied_flags'].append(bool(finalize_metrics.get('route2_one_pass_contract_satisfied', False)))
                if 'canonical_observation_contract_satisfied' in finalize_metrics:
                    canonical_pointcloud_stats['canonical_observation_contract_satisfied_flags'].append(bool(finalize_metrics.get('canonical_observation_contract_satisfied', False)))
                if 'canonical_pointcloud_fallback_used' in finalize_metrics:
                    canonical_pointcloud_stats['canonical_pointcloud_fallback_used_flags'].append(bool(finalize_metrics.get('canonical_pointcloud_fallback_used', False)))
                if 'route2_pointcloud_fallback_used' in finalize_metrics:
                    canonical_pointcloud_stats['route2_pointcloud_fallback_used_flags'].append(bool(finalize_metrics.get('route2_pointcloud_fallback_used', False)))
                if 'route2_final_sampler_impl' in finalize_metrics:
                    canonical_pointcloud_stats['route2_final_sampler_impls'].append(str(finalize_metrics.get('route2_final_sampler_impl', 'unknown')))
                canonical_observation_route = finalize_metrics.get('canonical_observation_route', None)
                if canonical_observation_route not in (None, ''):
                    canonical_pointcloud_stats['canonical_observation_routes'].append(str(canonical_observation_route))
                canonical_source_kind = finalize_metrics.get('canonical_source_kind', None)
                if canonical_source_kind not in (None, ''):
                    canonical_pointcloud_stats['canonical_source_kinds'].append(str(canonical_source_kind))
                canonical_sampling_order = finalize_metrics.get('canonical_sampling_order', None)
                if canonical_sampling_order not in (None, ''):
                    canonical_pointcloud_stats['canonical_sampling_orders'].append(str(canonical_sampling_order))
                canonical_valid_mask_impl = finalize_metrics.get('canonical_valid_mask_impl', None)
                if canonical_valid_mask_impl not in (None, ''):
                    canonical_pointcloud_stats['canonical_valid_mask_impls'].append(str(canonical_valid_mask_impl))
                target_import_debug = finalize_metrics.get('target_import_debug', None)
                if target_import_debug not in (None, ''):
                    canonical_pointcloud_stats['target_import_debug_series'].append({
                        'frame_idx': int(frame_idx),
                        'value': target_import_debug,
                    })
                extra_role_import_debug = finalize_metrics.get('extra_role_import_debug', None)
                if isinstance(extra_role_import_debug, dict) and len(extra_role_import_debug) > 0:
                    canonical_pointcloud_stats['extra_role_import_debug_series'].append({
                        'frame_idx': int(frame_idx),
                        'value': extra_role_import_debug,
                    })
                route2_zero_point_diagnostic = finalize_metrics.get('route2_zero_point_diagnostic', None)
                if route2_zero_point_diagnostic not in (None, ''):
                    canonical_pointcloud_stats['route2_zero_point_diagnostics'].append({
                        'frame_idx': int(frame_idx),
                        'value': route2_zero_point_diagnostic,
                    })
                position_cap_sampler = finalize_metrics.get('position_cap_sampler', finalize_metrics.get('strict_downsample_mode', None))
                if position_cap_sampler not in (None, ''):
                    canonical_pointcloud_stats['route2_position_cap_samplers'].append(str(position_cap_sampler))
                if bool(finalize_metrics.get('position_cap_applied', False)):
                    canonical_pointcloud_stats['route2_position_cap_applied_frame_indices'].append(int(frame_idx))
                if 'position_fps_use_cuda' in finalize_metrics:
                    canonical_pointcloud_stats['route2_position_fps_use_cuda_flags'].append(bool(finalize_metrics.get('position_fps_use_cuda', False)))
                if 'position_fps_random_start' in finalize_metrics:
                    canonical_pointcloud_stats['route2_position_fps_random_start_flags'].append(bool(finalize_metrics.get('position_fps_random_start', False)))
                articulated_color_metrics = finalize_metrics.get('route2_renderable_articulated_metrics', None)
                if articulated_color_metrics is None:
                    color_sources = list(finalize_metrics.get('route2_articulated_position_color_sources', []) or [])
                    for color_source in color_sources:
                        color_source = str(color_source or '').strip()
                        if color_source:
                            canonical_pointcloud_stats['route2_articulated_position_color_sources'].append(color_source)
                    for resolved_link_rgb in list(finalize_metrics.get('route2_articulated_resolved_link_rgb_set', []) or []):
                        if resolved_link_rgb is not None:
                            canonical_pointcloud_stats['route2_articulated_resolved_link_rgb'].append(list(resolved_link_rgb))
                else:
                    for item in list(articulated_color_metrics or []):
                        color_source = str(item.get('position_color_source', '') or '').strip()
                        if color_source:
                            canonical_pointcloud_stats['route2_articulated_position_color_sources'].append(color_source)
                        resolved_link_rgb = item.get('resolved_link_rgb', None)
                        if resolved_link_rgb is not None:
                            canonical_pointcloud_stats['route2_articulated_resolved_link_rgb'].append(list(resolved_link_rgb))
            return finalized

        if not replay_all_source_ee:
            current_frame, _last_grasp_xyz = common_grasp_stage.run_source_driven_grasp_stage(
                source_demo=source_demo,
                grasp_window=grasp_window,
                current_frame=current_frame,
                traj_end_poses=traj_end_poses,
                traj_pcds=traj_pcds,
                ee_slice=ee_sl,
                xyz_schedule=grasp_xyz_schedule,
                scene_builder=grasp_scene_builder,
                pointcloud_finalizer=_finalize_output_pointcloud,
                stage_name='grasp',
                progress_callback=progress_callback,
            )

        def motion2_xyz_builder(step_idx, frame_idx):
            # motion2 已统一改为“已知 target schedule 下的 follow”，
            # 这里无论 static / dynamic 都直接消费统一 follow 接口生成出的 schedule。
            return np.asarray(generated_ee_xyz_schedule[int(frame_idx)], dtype=np.float32)

        def motion2_scene_builder(frame_idx, new_end_pose_xyz):
            shortcut_scene = _maybe_build_debug_shortcut_scene(
                frame_idx,
                new_end_pose_xyz,
                target_only_translation_builder=lambda: _compute_trans_sofar_for_output_frame(new_end_pose_xyz, frame_idx),
            )
            if shortcut_scene is not None:
                return shortcut_scene
            trans_offset = _compute_trans_sofar_for_output_frame(new_end_pose_xyz, frame_idx)
            source_pcd = _scene_prepared_source_for_stage(frame_idx)
            return _build_translated_target_stage_scene(
                frame_idx=frame_idx,
                stage_name='motion2',
                stage_end_pose_xyz=np.asarray(new_end_pose_xyz, dtype=np.float32),
                prepared_source_pcd=source_pcd,
                source_scene_reference=_scene_source_for_stage(frame_idx),
                stage_translation=trans_offset,
                route2_meta_builder=lambda _stage_bundle: {
                    'dynamic_runtime_enabled': bool(dynamic_runtime_bundle is not None),
                },
                use_async_runtime=bool(dynamic_runtime_bundle is not None),
            )



        trans_sofar_at_skill2_start = np.zeros((3,), dtype=np.float32)
        if replay_all_source_ee:
            if stage_plan.motion_2 is not None and stage_plan.skill_2 is not None and int(stage_plan.motion_2.length) > 0 and int(stage_plan.motion_2.end) < int(source_frame_count):
                last_motion2_xyz = np.asarray(generated_ee_xyz_schedule[int(stage_plan.motion_2.end) - 1], dtype=np.float32)
                trans_sofar_at_skill2_start = trajectory_edit.compute_stage_offset(
                    last_motion2_xyz,
                    source_demo,
                    int(stage_plan.motion_2.end),
                    ee_sl,
                )
        elif dynamic_runtime_bundle is None:
            current_frame, last_motion2_xyz = stage_runner.run_motion_stage(
                source_demo=source_demo,
                stage_window=stage_plan.motion_2,
                current_frame=current_frame,
                traj_end_poses=traj_end_poses,
                traj_pcds=traj_pcds,
                ee_slice=ee_sl,
                xyz_builder=motion2_xyz_builder,
                scene_builder=motion2_scene_builder,
                pointcloud_finalizer=_finalize_output_pointcloud,
                stage_name='follow_source_window',
                progress_callback=progress_callback,
            )

            trans_sofar_at_skill2_start = trajectory_edit.compute_stage_offset(
                last_motion2_xyz,
                source_demo,
                stage_plan.motion_2.end,
                ee_sl,
            )

        def _build_late_stage_scene(stage_name: str, frame_idx: int, new_end_pose_xyz: np.ndarray):
            stage_end_pose_xyz = np.asarray(new_end_pose_xyz, dtype=np.float32)
            shortcut_scene = _maybe_build_debug_shortcut_scene(
                frame_idx,
                stage_end_pose_xyz,
                target_only_translation_builder=lambda: _compute_trans_sofar_for_output_frame(stage_end_pose_xyz, frame_idx),
            )
            if shortcut_scene is not None:
                return shortcut_scene
            source_pcd = _scene_prepared_source_for_stage(frame_idx)
            stage_translation = _compute_trans_sofar_for_output_frame(stage_end_pose_xyz, frame_idx)
            return _build_translated_target_stage_scene(
                frame_idx=frame_idx,
                stage_name=stage_name,
                stage_end_pose_xyz=stage_end_pose_xyz,
                prepared_source_pcd=source_pcd,
                source_scene_reference=_scene_source_for_stage(frame_idx),
                stage_translation=stage_translation,
                # Pure Edit / w/o RPC 的右臂源观测点云必须跟随 replay 生成的逐帧 endpose delta；
                # 不能沿用非动态分支的 skill2 起点常量，否则 recover2 会退化成源点云重放。
                compose_translation=stage_translation if (dynamic_runtime_bundle is not None or cbpp_pure_edit_ablation or wo_rpc_ablation_enabled) else trans_sofar_at_skill2_start,
                route2_meta_builder=lambda _stage_bundle: {
                    'dynamic_runtime_enabled': bool(dynamic_runtime_bundle is not None),
                },
                use_async_runtime=bool(dynamic_runtime_bundle is not None),
            )



        def interact_scene_builder(frame_idx, new_end_pose_xyz):
            return _build_late_stage_scene('skill2' if replay_all_source_ee else 'interact', frame_idx, new_end_pose_xyz)

        def recover_scene_builder(frame_idx, new_end_pose_xyz):
            return _build_late_stage_scene('motion3' if replay_all_source_ee else 'recover', frame_idx, new_end_pose_xyz)

        def follow_scene_builder(frame_idx, new_end_pose_xyz):
            return _build_late_stage_scene('motion2' if replay_all_source_ee else 'follow', frame_idx, new_end_pose_xyz)

        def _replay_scene_builder(frame_idx: int, new_end_pose_xyz: np.ndarray):
            shortcut_scene = _maybe_build_debug_shortcut_scene(
                frame_idx,
                new_end_pose_xyz,
                target_only_translation_builder=lambda: _compute_trans_sofar_for_output_frame(new_end_pose_xyz, frame_idx),
            )
            if shortcut_scene is not None:
                return shortcut_scene
            stage_name = _replay_conveyor_pick_semantic_stage_name(frame_idx, 'replay_conveyor_pick')
            if stage_name in {'recover1', 'follow1', 'interact1_pre_attach'}:
                return grasp_scene_builder(frame_idx, new_end_pose_xyz)
            return _build_late_stage_scene(stage_name, frame_idx, new_end_pose_xyz)

        def _run_schedule_range(start_frame: int, end_frame: int, *, stage_name: str, scene_builder):
            nonlocal current_frame
            total_steps = max(int(end_frame) - int(start_frame), 0)
            if progress_callback is not None:
                try:
                    progress_callback(f"{stage_name} 0/{int(total_steps)}")
                except Exception:
                    pass
            completed = 0
            while current_frame < int(end_frame):
                new_end_pose_xyz = np.asarray(generated_ee_xyz_schedule[int(current_frame)], dtype=np.float32)
                traj_end_poses.append(_source_end_pose_frame_for_output_frame(current_frame, new_end_pose_xyz))
                with draft_profiler.time_block(f'behavior.{stage_name}.scene_build'):
                    scene = scene_builder(current_frame, new_end_pose_xyz)
                with draft_profiler.time_block(f'behavior.{stage_name}.pointcloud_finalization'):
                    traj_pcds.append(_finalize_output_pointcloud(current_frame, scene))
                current_frame += 1
                completed += 1
                if progress_callback is not None:
                    try:
                        progress_callback(f"{stage_name} {int(completed)}/{int(total_steps)}")
                    except Exception:
                        pass

        if replay_all_source_ee:
            if replay_conveyor_pick_enabled and replay_conveyor_pick_stage_frames is not None:
                for replay_stage_name in ('recover1', 'follow1', 'interact1', 'recover2', 'interact2'):
                    replay_stage_start, replay_stage_end = replay_conveyor_pick_stage_frames[replay_stage_name]
                    if current_frame < int(replay_stage_end):
                        _run_schedule_range(
                            int(replay_stage_start),
                            int(replay_stage_end),
                            stage_name=str(replay_stage_name),
                            scene_builder=_replay_scene_builder,
                        )
            else:
                total_steps = int(generated_ee_xyz_schedule.shape[0])
                if progress_callback is not None:
                    try:
                        progress_callback(f"replay_conveyor_pick 0/{int(total_steps)}")
                    except Exception:
                        pass
                while current_frame < int(generated_ee_xyz_schedule.shape[0]):
                    new_end_pose_xyz = np.asarray(generated_ee_xyz_schedule[int(current_frame)], dtype=np.float32)
                    traj_end_poses.append(_source_end_pose_frame_for_output_frame(current_frame, new_end_pose_xyz))
                    with draft_profiler.time_block('behavior.replay_conveyor_pick.scene_build'):
                        scene = _replay_scene_builder(current_frame, new_end_pose_xyz)
                    with draft_profiler.time_block('behavior.replay_conveyor_pick.pointcloud_finalization'):
                        traj_pcds.append(_finalize_output_pointcloud(current_frame, scene))
                    current_frame += 1
                    if progress_callback is not None:
                        try:
                            progress_callback(f"replay_conveyor_pick {int(current_frame)}/{int(total_steps)}")
                        except Exception:
                            pass
        elif dynamic_runtime_bundle is None:
            current_frame = common_interact_stage.run_target_offset_interact_stage(
                source_demo=source_demo,
                interact_window=common_interact_stage.build_interact_stage_window(stage_plan),
                current_frame=current_frame,
                traj_end_poses=traj_end_poses,
                traj_pcds=traj_pcds,
                ee_slice=ee_sl,
                xyz_schedule=generated_ee_xyz_schedule,
                scene_builder=interact_scene_builder,
                pointcloud_finalizer=_finalize_output_pointcloud,
                stage_name='interact',
                progress_callback=progress_callback,
            )

        if (not replay_all_source_ee) and dynamic_runtime_bundle is not None and len(dynamic_runtime_bundle.get('loop_follow_frame_ranges', ())) != 0:
            loop_follow_frame_ranges = list(dynamic_runtime_bundle.get('loop_follow_frame_ranges', ()))
            loop_interact_frame_ranges = list(dynamic_runtime_bundle.get('loop_interact_frame_ranges', ()))
            for cycle_idx, follow_frame_range in enumerate(loop_follow_frame_ranges):
                follow_start, follow_end = follow_frame_range
                if current_frame < int(follow_end):
                    _run_schedule_range(int(follow_start), int(follow_end), stage_name=f'follow{int(cycle_idx) + 1}', scene_builder=follow_scene_builder)
                if cycle_idx < len(loop_interact_frame_ranges):
                    interact_start, interact_end = loop_interact_frame_ranges[cycle_idx]
                    if current_frame < int(interact_end):
                        _run_schedule_range(int(interact_start), int(interact_end), stage_name=f'interact{int(cycle_idx) + 1}', scene_builder=interact_scene_builder)
            recover_start, recover_end = dynamic_runtime_bundle['recover_frame_range']
            if current_frame < int(recover_end):
                _run_schedule_range(int(recover_start), int(recover_end), stage_name='recover', scene_builder=recover_scene_builder)
        elif (not replay_all_source_ee) and getattr(stage_plan, 'motion_3', None) is not None:
            current_frame = stage_runner.run_schedule_skill_stage(
                source_demo=source_demo,
                stage_window=stage_plan.motion_3,
                current_frame=current_frame,
                traj_end_poses=traj_end_poses,
                traj_pcds=traj_pcds,
                ee_slice=ee_sl,
                xyz_schedule=generated_ee_xyz_schedule,
                scene_builder=recover_scene_builder,
                pointcloud_finalizer=_finalize_output_pointcloud,
                stage_name='recover',
                progress_callback=progress_callback,
            )

        _report_progress('finalize_episode')

        final_end_poses = np.array(traj_end_poses)
        if len(final_end_poses) != len(traj_pcds):
            cprint(f"[WARN] 生成的 end_pose/point_cloud 长度不一致：end_pose={len(final_end_poses)} point_cloud={len(traj_pcds)}，将截到共同最短长度。", "yellow")
            min_len = min(len(final_end_poses), len(traj_pcds))
            final_end_poses = final_end_poses[:min_len]
            traj_pcds = traj_pcds[:min_len]

        def _wo_rpc_stage_aware_patch_record_values() -> list[dict[str, Any]]:
            # cache key 含 translation，调试分支可能重复同一帧；metadata 汇总按实际 patch 记录去重即可。
            return [dict(v) for v in wo_rpc_stage_aware_patch_records.values()]

        def _wo_rpc_stage_aware_patch_records_sample(limit: int = 12) -> list[dict[str, Any]]:
            return [dict(wo_rpc_stage_aware_patch_records[key]) for key in sorted(wo_rpc_stage_aware_patch_records.keys())[:int(limit)]]

        def _wo_rpc_stage_aware_patch_summary() -> dict[str, Any] | None:
            records = _wo_rpc_stage_aware_patch_record_values()
            if not wo_rpc_ablation_enabled:
                return None
            recover2_records = [v for v in records if bool(v.get('recover2_split_rule_active', False))]
            translation_norms = [float(v.get('stage_translation_norm', 0.0) or 0.0) for v in records]
            return {
                'frame_count': int(len({int(v.get('frame_idx', -1)) for v in records if int(v.get('frame_idx', -1)) >= 0})),
                'record_count': int(len(records)),
                'source_path': wo_rpc_stage_aware_source_path,
                'patch_kind': 'wo_rpc_source_robot_stage_aware_right_arm_split',
                'role_removed_count_min': None if len(records) == 0 else int(min(int(v.get('role_removed_count', 0)) for v in records)),
                'role_removed_count_max': None if len(records) == 0 else int(max(int(v.get('role_removed_count', 0)) for v in records)),
                'robot_remainder_count_min': None if len(records) == 0 else int(min(int(v.get('robot_remainder_count', 0)) for v in records)),
                'robot_remainder_count_max': None if len(records) == 0 else int(max(int(v.get('robot_remainder_count', 0)) for v in records)),
                'left_arm_static_count_min': None if len(records) == 0 else int(min(int(v.get('left_arm_static_count', 0)) for v in records)),
                'left_arm_static_count_max': None if len(records) == 0 else int(max(int(v.get('left_arm_static_count', 0)) for v in records)),
                'right_arm_movable_count_min': None if len(records) == 0 else int(min(int(v.get('right_arm_movable_count', 0)) for v in records)),
                'right_arm_movable_count_max': None if len(records) == 0 else int(max(int(v.get('right_arm_movable_count', 0)) for v in records)),
                'translated_right_arm_count_min': None if len(records) == 0 else int(min(int(v.get('translated_right_arm_count', 0)) for v in records)),
                'translated_right_arm_count_max': None if len(records) == 0 else int(max(int(v.get('translated_right_arm_count', 0)) for v in records)),
                'non_right_static_count_min': None if len(records) == 0 else int(min(int(v.get('non_right_static_count', 0)) for v in records)),
                'non_right_static_count_max': None if len(records) == 0 else int(max(int(v.get('non_right_static_count', 0)) for v in records)),
                'stage_translation_norm_min': None if len(translation_norms) == 0 else float(min(translation_norms)),
                'stage_translation_norm_max': None if len(translation_norms) == 0 else float(max(translation_norms)),
                'recover2_rule_frame_count': int(len({int(v.get('frame_idx', -1)) for v in recover2_records if int(v.get('frame_idx', -1)) >= 0})),
                'recover2_right_arm_movable_count_min': None if len(recover2_records) == 0 else int(min(int(v.get('right_arm_movable_count', 0)) for v in recover2_records)),
                'recover2_right_arm_movable_count_max': None if len(recover2_records) == 0 else int(max(int(v.get('right_arm_movable_count', 0)) for v in recover2_records)),
            }

        def _wo_rpc_full_geometry_alignment_summary() -> dict[str, Any] | None:
            if not wo_rpc_ablation_enabled:
                return None
            expected_roles = ('object', 'target_dynamic', 'basket', 'conveyer_belt')
            expected_source = 'keyframe_icp_mesh'
            role_results = {
                'object': object_modeled_edit_result,
                'target_dynamic': target_dynamic_edit_result,
                'basket': extra_static_scene_edit_results.get('basket', None),
                'conveyer_belt': extra_static_scene_edit_results.get('conveyer_belt', None),
            }
            sources = {
                role: ('source_pointcloud' if cbpp_pure_edit_ablation else 'keyframe_icp_mesh')
                if role_results.get(role, None) is not None else None
                for role in expected_roles
            }
            report_success = {}
            for role in expected_roles:
                result = role_results.get(role, None)
                report = {} if result is None else dict(result.report.to_dict())
                report_success[role] = bool(report.get('success') in (True, 1))
            rigid_role_counts = [int(v) for v in canonical_pointcloud_stats['route2_rigid_role_counts']]
            missing_roles = [role for role in expected_roles if role_results.get(role, None) is None]
            wrong_sources = [role for role in expected_roles if sources.get(role) != expected_source]
            failed_reports = [role for role in expected_roles if not report_success.get(role, False)]
            required_static_roles = {'basket', 'conveyer_belt'}
            static_roles_present = required_static_roles.issubset({str(role) for role in extra_static_scene_roles})
            geometry_flags_ok = bool(geometry_enhancement_enabled and not cbpp_pure_edit_ablation)
            route2_rigid_roles_ok = bool(len(rigid_role_counts) > 0 and min(rigid_role_counts) > 0)
            satisfied = bool(
                geometry_flags_ok
                and static_roles_present
                and not missing_roles
                and not wrong_sources
                and not failed_reports
                and route2_rigid_roles_ok
            )
            return {
                'satisfied': bool(satisfied),
                'roles_checked': list(expected_roles),
                'geometry_sources': sources,
                'report_success': report_success,
                'missing_roles': missing_roles,
                'wrong_source_roles': wrong_sources,
                'failed_report_roles': failed_reports,
                'required_static_roles_present': bool(static_roles_present),
                'geometry_enhancement_enabled': bool(geometry_enhancement_enabled),
                'icp_enabled': bool(geometry_enhancement_enabled and not cbpp_pure_edit_ablation),
                'mesh_enhancement_enabled': bool(geometry_enhancement_enabled and not cbpp_pure_edit_ablation),
                'route2_rigid_role_count_min': None if len(rigid_role_counts) == 0 else int(min(rigid_role_counts)),
                'route2_rigid_role_count_max': None if len(rigid_role_counts) == 0 else int(max(rigid_role_counts)),
            }

        def _route2_timing_summary() -> dict[str, dict[str, float | int]]:
            timing_sums = dict(canonical_pointcloud_stats.get('route2_timing_sums', {}) or {})
            timing_counts = dict(canonical_pointcloud_stats.get('route2_timing_counts', {}) or {})
            return {
                str(key): {
                    'total_s': float(value),
                    'count': int(timing_counts.get(key, 0)),
                    'avg_s': (float(value) / float(timing_counts.get(key, 1) or 1)),
                }
                for key, value in sorted(timing_sums.items())
            }

        joint_action_post_ik_diagnostics: dict[str, Any] | None = None

        def _build_episode_meta() -> dict:
            motion_plan_screening = task_orchestration_motion_plan_acceptance.build_motion_plan_screening_summary(
                self.ctx,
                dynamic_runtime_bundle,
            )
            wo_rpc_full_geometry_alignment = _wo_rpc_full_geometry_alignment_summary()
            return {
                "skill_1_frame": int(parsed_source.frames.skill_1),
                "motion_2_frame": int(parsed_source.frames.motion_2),
                "skill_2_frame": int(parsed_source.frames.skill_2),
                "motion_3_frame": None if getattr(parsed_source.frames, 'motion_3', None) is None else int(parsed_source.frames.motion_3),
                "stage_semantics_source": "source_stage_annotations" if bool(getattr(stage_plan, 'semantic_stage_ranges', {})) else "legacy_parsing_frames",
                "source_stage_annotations": dict(getattr(stage_plan, 'semantic_stage_ranges', {}) or {}),
                "follow_source_range": None if getattr(stage_plan, 'follow_source_range', None) is None else list(stage_plan.follow_source_range),
                "recover_target_frame": None if getattr(stage_plan, 'recover_target_frame', None) is None else int(stage_plan.recover_target_frame),
                "grasp_frame_range": [int(grasp_window.start), int(grasp_window.end)],
                "grasp_attach_frame": int(grasp_window.attach_start),
                "obj_static": bool(obj_static),
                "ablation_variant": ablation_variant or None,
                "icp_enabled": bool(geometry_enhancement_enabled and not cbpp_pure_edit_ablation),
                "mesh_enhancement_enabled": bool(geometry_enhancement_enabled and not cbpp_pure_edit_ablation),
                "rpc_enabled": bool(rpc_enabled and robot_articulated_active_arm_only and not cbpp_pure_edit_ablation),
                "edit_object_source": "source_pointcloud" if cbpp_pure_edit_ablation else ("keyframe_icp_mesh" if geometry_enhancement_enabled else "legacy_source_pointcloud"),
                "robot_pointcloud_source": str(robot_pointcloud_source or ('source_observation_without_rpc' if (cbpp_pure_edit_ablation or wo_rpc_ablation_enabled) else ('rpc_fk_rendered_articulated_robot' if robot_articulated_active_arm_only else 'source_observation'))),
                "pure_edit_ablation_enabled": bool(cbpp_pure_edit_ablation),
                "pure_edit_ablation_metadata_satisfied": bool(
                    cbpp_pure_edit_ablation
                    and not bool(geometry_enhancement_enabled)
                    and not bool(robot_articulated_active_arm_only)
                    and str(pointcloud_output_contract) == task_adapter.DEBUG_POINTCLOUD_OUTPUT_CONTRACT
                ),
                "pure_edit_source_pointcloud_roles": ['object', *[str(role) for role in extra_static_scene_roles]] if cbpp_pure_edit_ablation else [],
                "pure_edit_robot_pointcloud_segmentation_enabled": bool(cbpp_pure_edit_ablation),
                "pure_edit_robot_pointcloud_segmentation_rule": None if not cbpp_pure_edit_ablation else {
                    "excluded_roles": ['object', 'target', *[str(role) for role in extra_static_scene_roles]],
                    "split_axis": pure_edit_robot_split_axis,
                    "split_value": float(pure_edit_robot_split_value),
                    "right_arm_x_min": float(pure_edit_robot_movable_x_min),
                    "recover2_right_arm_y_min": float(pure_edit_robot_recover2_movable_y_min),
                    "recover2_stage_rule": "0.1 <= y <= 0.45, x unrestricted",
                    "left_arm_rule": "y > 0.45",
                    "right_arm_rule": "default: y <= 0.45 and x >= 0.1; recover2: 0.1 <= y <= 0.45",
                    "static_remainder_rule": "default: not (y <= 0.45 and x >= 0.1); recover2: not (0.1 <= y <= 0.45)",
                    "active_arm": str(resolved_active_arm),
                    "robot_pointcloud_source_path": pure_edit_robot_source_path,
                },
                "pure_edit_robot_pointcloud_segmentation_records": [
                    dict(pure_edit_robot_segmentation_records[int(frame_idx)])
                    for frame_idx in sorted(pure_edit_robot_segmentation_records.keys())[:12]
                ] if cbpp_pure_edit_ablation else [],
                "pure_edit_robot_pointcloud_segmentation_summary": None if not cbpp_pure_edit_ablation else {
                    "frame_count": int(len(pure_edit_robot_segmentation_records)),
                    "role_removed_count_min": None if len(pure_edit_robot_segmentation_records) == 0 else int(min(int(v.get('role_removed_count', 0)) for v in pure_edit_robot_segmentation_records.values())),
                    "role_removed_count_max": None if len(pure_edit_robot_segmentation_records) == 0 else int(max(int(v.get('role_removed_count', 0)) for v in pure_edit_robot_segmentation_records.values())),
                    "left_arm_static_count_min": None if len(pure_edit_robot_segmentation_records) == 0 else int(min(int(v.get('left_arm_static_count', 0)) for v in pure_edit_robot_segmentation_records.values())),
                    "left_arm_static_count_max": None if len(pure_edit_robot_segmentation_records) == 0 else int(max(int(v.get('left_arm_static_count', 0)) for v in pure_edit_robot_segmentation_records.values())),
                    "right_arm_movable_count_min": None if len(pure_edit_robot_segmentation_records) == 0 else int(min(int(v.get('right_arm_movable_count', 0)) for v in pure_edit_robot_segmentation_records.values())),
                    "right_arm_movable_count_max": None if len(pure_edit_robot_segmentation_records) == 0 else int(max(int(v.get('right_arm_movable_count', 0)) for v in pure_edit_robot_segmentation_records.values())),
                    "x_filtered_static_count_min": None if len(pure_edit_robot_segmentation_records) == 0 else int(min(int(v.get('x_filtered_static_count', 0)) for v in pure_edit_robot_segmentation_records.values())),
                    "x_filtered_static_count_max": None if len(pure_edit_robot_segmentation_records) == 0 else int(max(int(v.get('x_filtered_static_count', 0)) for v in pure_edit_robot_segmentation_records.values())),
                    "recover2_right_arm_movable_count_min": None if len([v for v in pure_edit_robot_segmentation_records.values() if bool(v.get('recover2_split_rule_active', False))]) == 0 else int(min(int(v.get('right_arm_movable_count', 0)) for v in pure_edit_robot_segmentation_records.values() if bool(v.get('recover2_split_rule_active', False)))),
                    "recover2_right_arm_movable_count_max": None if len([v for v in pure_edit_robot_segmentation_records.values() if bool(v.get('recover2_split_rule_active', False))]) == 0 else int(max(int(v.get('right_arm_movable_count', 0)) for v in pure_edit_robot_segmentation_records.values() if bool(v.get('recover2_split_rule_active', False)))),
                    "recover2_rule_frame_count": int(sum(1 for v in pure_edit_robot_segmentation_records.values() if bool(v.get('recover2_split_rule_active', False)))),
                    "non_right_static_count_min": None if len(pure_edit_robot_segmentation_records) == 0 else int(min(int(v.get('non_right_static_count', 0)) for v in pure_edit_robot_segmentation_records.values())),
                    "non_right_static_count_max": None if len(pure_edit_robot_segmentation_records) == 0 else int(max(int(v.get('non_right_static_count', 0)) for v in pure_edit_robot_segmentation_records.values())),
                },
                "pure_demogen_generation": bool(pure_demogen_generation),
                "wo_rpc_robot_pointcloud_stage_aware_enabled": bool(wo_rpc_ablation_enabled),
                "wo_rpc_robot_pointcloud_segmentation_rule": None if not wo_rpc_ablation_enabled else {
                    "excluded_roles": ['object', 'target', *[str(role) for role in extra_static_scene_roles]],
                    "split_axis": pure_edit_robot_split_axis,
                    "split_value": float(pure_edit_robot_split_value),
                    "right_arm_x_min": float(pure_edit_robot_movable_x_min),
                    "recover2_right_arm_y_min": float(pure_edit_robot_recover2_movable_y_min),
                    "recover2_stage_rule": "0.1 <= y <= 0.45, x unrestricted",
                    "left_arm_rule": "y > 0.45",
                    "right_arm_rule": "default: y <= 0.45 and x >= 0.1; recover2: 0.1 <= y <= 0.45",
                    "static_remainder_rule": "default: not (y <= 0.45 and x >= 0.1); recover2: not (0.1 <= y <= 0.45)",
                    "translation_basis": "generated_endpose_xyz_minus_raw_source_demo_endpose_xyz",
                    "active_arm": str(resolved_active_arm),
                    "robot_pointcloud_source_path": wo_rpc_stage_aware_source_path,
                },
                "wo_rpc_robot_pointcloud_stage_aware_records": _wo_rpc_stage_aware_patch_records_sample() if wo_rpc_ablation_enabled else [],
                "wo_rpc_robot_pointcloud_stage_aware_summary": _wo_rpc_stage_aware_patch_summary(),
                "wo_rpc_full_geometry_alignment_satisfied": None if wo_rpc_full_geometry_alignment is None else bool(wo_rpc_full_geometry_alignment.get('satisfied', False)),
                "wo_rpc_full_geometry_roles_checked": [] if wo_rpc_full_geometry_alignment is None else list(wo_rpc_full_geometry_alignment.get('roles_checked', [])),
                "wo_rpc_full_geometry_sources": {} if wo_rpc_full_geometry_alignment is None else dict(wo_rpc_full_geometry_alignment.get('geometry_sources', {})),
                "wo_rpc_full_geometry_reports_success": {} if wo_rpc_full_geometry_alignment is None else dict(wo_rpc_full_geometry_alignment.get('report_success', {})),
                "wo_rpc_full_geometry_summary": wo_rpc_full_geometry_alignment,
                "wo_rpc_full_geometry_route2_rigid_role_count_min": None if wo_rpc_full_geometry_alignment is None else wo_rpc_full_geometry_alignment.get('route2_rigid_role_count_min', None),
                "wo_rpc_full_geometry_route2_rigid_role_count_max": None if wo_rpc_full_geometry_alignment is None else wo_rpc_full_geometry_alignment.get('route2_rigid_role_count_max', None),
                "geometry_enhancement_enabled": bool(geometry_enhancement_enabled),
                "dynamic_enhancement_enabled": bool(dynamic_runtime_bundle is not None),
                "dynamic_seed_request_slot": int(request_slot),
                "dynamic_seed_retry_idx": int(seed_retry_idx),
                "dynamic_follow_cycle_count": int(dynamic_runtime_bundle.get('follow_cycle_count', 0)) if dynamic_runtime_bundle is not None else 0,
                "dynamic_mesh_enhancement_required": bool(dynamic_mesh_enhancement_required),
                "dynamic_force_static_target": bool(getattr(self.ctx, 'dynamic_force_static_target', False)),
                "dynamic_target_probe_skip_mesh": bool(dynamic_target_probe_skip_mesh),
                "dynamic_target_only_moving": bool(dynamic_target_only_moving),
                "target_temporal_static_only": bool(target_temporal_static_only),
                "object_temporal_modeled_only": bool(object_temporal_modeled_only),
                "object_modeled_motion1_only": bool(object_modeled_motion1_only),
                "object_modeled_stage_scope": str(role_runtime.normalized_object_modeled_stage_scope()),
                "object_modeled_stage_runtime": dict(role_runtime.object_modeled_stage_runtime_summary()),
                "target_dynamic_runtime_enabled": bool(role_runtime.target_dynamic_runtime_summary().get('enabled', False)),
                "target_dynamic_runtime_summary": dict(role_runtime.target_dynamic_runtime_summary()),
                "attachment_state_runtime_summary": dict(role_runtime.attachment_state_runtime_summary()),
                "dynamic_stage_runtime_summary": dict(role_runtime.dynamic_stage_runtime_summary()),
                "object_instance_runtime_summary": dict(role_runtime.object_instance_runtime_summary()),
                "source_frame_count": int(source_frame_count),
                "output_frame_count": int(len(traj_pcds)),
                "pointcloud_output_contract": str(pointcloud_output_contract),
                "pointcloud_sampling_mode": str(self.config.pointcloud_canonical_sampling_mode if canonical_output_contract_enabled else 'legacy_builder_path'),
                "pointcloud_canonical_insufficient_policy": str(getattr(self.ctx, 'pointcloud_canonical_insufficient_policy', 'report')),
                "pointcloud_visibility_camera": str(scene_controller_runtime.build_camera_request_summary(frame_idx=0).get('active_camera_id', '') or ''),
                "source_camera_pose_yaml_override": None if getattr(self.ctx, '_source_camera_pose_yaml_override', None) is None else dict(getattr(self.ctx, '_source_camera_pose_yaml_override')),
                "robot_base_pose_yaml_override": None if getattr(self.ctx, '_robot_base_pose_yaml_override', None) is None else dict(getattr(self.ctx, '_robot_base_pose_yaml_override')),
                "source_endpose_coordinate_override": None if getattr(self.ctx, '_source_endpose_coordinate_override', None) is None else dict(getattr(self.ctx, '_source_endpose_coordinate_override')),
                "replay_mode": "source_ee_full_replay" if replay_all_source_ee else None,
                "replay_execution_mode": (
                    "explicit_stage_schedule_loop"
                    if (replay_all_source_ee and replay_conveyor_pick_enabled)
                    else ("single_pass_frame_loop" if replay_all_source_ee else None)
                ),
                "replay_stage_names": list(replay_stage_names),
                "replay_schedule_source": None if replay_schedule_source is None else str(replay_schedule_source),
                "replay_robot_state_source": "ik_from_raw_source_endpose" if replay_all_source_ee else None,
                "replay_endpose_source": "raw_source_end_pose" if replay_all_source_ee else None,
                "replay_endpose_module_semantics": "explicit_stage_schedule" if (replay_all_source_ee and replay_conveyor_pick_enabled) else None,
                "replay_conveyor_pick_enabled": bool(replay_conveyor_pick_enabled),
                "replay_conveyor_pick_stage_frames": None if replay_conveyor_pick_stage_frames is None else {
                    str(k): [int(v[0]), int(v[1])] for k, v in dict(replay_conveyor_pick_stage_frames).items()
                },
                "replay_conveyor_pick_role_switch_indices": None if replay_conveyor_pick_global_indices is None else {
                    str(k): int(v) for k, v in dict(replay_conveyor_pick_global_indices).items()
                },
                "replay_conveyor_pick_target_role_sequence": ['target', 'object', 'target'] if replay_conveyor_pick_enabled else None,
                "replay_conveyor_pick_target_motion_contract": None if not replay_conveyor_pick_enabled else {
                    'pregrasp': {
                        'x_init_range_m': [float(replay_conveyor_pick_params['x_min']), float(replay_conveyor_pick_params['x_max'])],
                        'y_init_range_m': [float(replay_conveyor_pick_params['y_min_m']), float(replay_conveyor_pick_params['y_max_m'])],
                        'bottom_center_z_m': float(replay_conveyor_pick_params['bottom_center_z_m']),
                        'speed_range_m_per_frame': [float(replay_conveyor_pick_params['speed_min_m_per_frame']), float(replay_conveyor_pick_params['speed_max_m_per_frame'])],
                    },
                    'postrelease': {
                        'gravity_m_per_s2': float(replay_conveyor_pick_params['gravity']),
                        'table_z_threshold_m': float(replay_conveyor_pick_params['table_z_m']),
                        'strict_static_after_landing': bool(getattr(self.ctx, 'replay_conveyor_pick_postrelease_strict_static', True)),
                    },
                    'recover_motion_plan_meta': dict(replay_conveyor_pick_params.get('recover_motion_plan_meta', {}) or {}),
                    'static_roles': ['basket', 'conveyer_belt'],
                },
                "replay_conveyor_pick_gripper_policy": (
                    None
                    if not replay_conveyor_pick_enabled
                    else (
                        None
                        if _plan_replay_conveyor_pick_geometry() is None
                        else _plan_replay_conveyor_pick_geometry().get('gripper_policy_meta', None)
                    )
                ),
                "replay_conveyor_pick_gripper_policy_summary": (
                    None
                    if not replay_conveyor_pick_enabled
                    else (
                        None
                        if _plan_replay_conveyor_pick_geometry() is None
                        else _plan_replay_conveyor_pick_geometry().get('gripper_policy_meta', None)
                    )
                ),
                "pcd_crop": bool(getattr(self.ctx, 'pcd_crop', False)),
                "pointcloud_target_count": int(self.config.point_cloud_target_count),
                "pointcloud_fixed_size": bool(canonical_output_contract_enabled and len(canonical_pointcloud_stats['underfilled_frame_indices']) == 0),
                "canonical_pointcloud_finalization_applied": bool(canonical_output_contract_enabled),
                "canonical_visible_surface_impls": [str(v) for v in canonical_pointcloud_stats['sampling_impls']],
                "canonical_visible_surface_impl": None if len(canonical_pointcloud_stats['sampling_impls']) == 0 else str(canonical_pointcloud_stats['sampling_impls'][-1]),
                "canonical_visible_front_surface_frame_count": int(canonical_pointcloud_stats['frame_count']),
                "canonical_visible_front_surface_min_count": None if len(canonical_pointcloud_stats['visible_front_surface_counts']) == 0 else int(min(canonical_pointcloud_stats['visible_front_surface_counts'])),
                "canonical_visible_front_surface_max_count": None if len(canonical_pointcloud_stats['visible_front_surface_counts']) == 0 else int(max(canonical_pointcloud_stats['visible_front_surface_counts'])),
                "canonical_underfilled_frame_count": int(len(canonical_pointcloud_stats['underfilled_frame_indices'])),
                "canonical_underfilled_frame_indices": [int(v) for v in canonical_pointcloud_stats['underfilled_frame_indices']],
                "canonical_visible_surface_fallback_reasons": list(canonical_pointcloud_stats['fallback_reasons']),
                "pointcloud_finalization_routes": [str(v) for v in canonical_pointcloud_stats['finalization_routes']],
                "pointcloud_finalization_route": None if len(canonical_pointcloud_stats['finalization_routes']) == 0 else str(canonical_pointcloud_stats['finalization_routes'][-1]),
                "pointcloud_final_input_source_kinds": [str(v) for v in canonical_pointcloud_stats['final_input_source_kinds']],
                "pointcloud_final_input_source_kind": None if len(canonical_pointcloud_stats['final_input_source_kinds']) == 0 else str(canonical_pointcloud_stats['final_input_source_kinds'][-1]),
                "route2_geometry_state_camera_enabled": bool(route2_output_contract_enabled),
                "route2_frozen_episode29_contract": (
                    None if len(canonical_pointcloud_stats['route2_frozen_episode29_contract_flags']) == 0
                    else bool(all(canonical_pointcloud_stats['route2_frozen_episode29_contract_flags']))
                ),
                "route2_render_first_contract_satisfied": (
                    None if len(canonical_pointcloud_stats['route2_render_first_contract_satisfied_flags']) == 0
                    else bool(all(canonical_pointcloud_stats['route2_render_first_contract_satisfied_flags']))
                ),
                "route2_one_pass_contract_satisfied": (
                    None if len(canonical_pointcloud_stats['route2_one_pass_contract_satisfied_flags']) == 0
                    else bool(all(canonical_pointcloud_stats['route2_one_pass_contract_satisfied_flags']))
                ),
                "canonical_observation_contract_satisfied": (
                    None if len(canonical_pointcloud_stats['canonical_observation_contract_satisfied_flags']) == 0
                    else bool(all(canonical_pointcloud_stats['canonical_observation_contract_satisfied_flags']))
                ),
                "canonical_pointcloud_fallback_used": (
                    None if len(canonical_pointcloud_stats['canonical_pointcloud_fallback_used_flags']) == 0
                    else bool(any(canonical_pointcloud_stats['canonical_pointcloud_fallback_used_flags']))
                ),
                "route2_pointcloud_fallback_used": (
                    None if len(canonical_pointcloud_stats['route2_pointcloud_fallback_used_flags']) == 0
                    else bool(any(canonical_pointcloud_stats['route2_pointcloud_fallback_used_flags']))
                ),
                "route2_final_sampler_impls": [str(v) for v in canonical_pointcloud_stats['route2_final_sampler_impls']],
                "route2_final_sampler_impl": None if len(canonical_pointcloud_stats['route2_final_sampler_impls']) == 0 else str(canonical_pointcloud_stats['route2_final_sampler_impls'][-1]),
                "canonical_observation_routes": [str(v) for v in canonical_pointcloud_stats['canonical_observation_routes']],
                "canonical_observation_route": None if len(canonical_pointcloud_stats['canonical_observation_routes']) == 0 else str(canonical_pointcloud_stats['canonical_observation_routes'][-1]),
                "canonical_source_kinds": [str(v) for v in canonical_pointcloud_stats['canonical_source_kinds']],
                "canonical_source_kind": None if len(canonical_pointcloud_stats['canonical_source_kinds']) == 0 else str(canonical_pointcloud_stats['canonical_source_kinds'][-1]),
                "canonical_sampling_orders": [str(v) for v in canonical_pointcloud_stats['canonical_sampling_orders']],
                "canonical_sampling_order": None if len(canonical_pointcloud_stats['canonical_sampling_orders']) == 0 else str(canonical_pointcloud_stats['canonical_sampling_orders'][-1]),
                "canonical_valid_mask_impls": [str(v) for v in canonical_pointcloud_stats['canonical_valid_mask_impls']],
                "canonical_valid_mask_impl": None if len(canonical_pointcloud_stats['canonical_valid_mask_impls']) == 0 else str(canonical_pointcloud_stats['canonical_valid_mask_impls'][-1]),
                "renderer_observation_adapter_used": None if len(canonical_pointcloud_stats['canonical_observation_routes']) == 0 else bool(any(str(v) == 'renderer_backed_head_camera_cuda' for v in canonical_pointcloud_stats['canonical_observation_routes'])),
                "route2_timing_summary": _route2_timing_summary(),
                "target_import_debug": None if len(canonical_pointcloud_stats['target_import_debug_series']) == 0 else canonical_pointcloud_stats['target_import_debug_series'][-1],
                "target_import_debug_series": list(canonical_pointcloud_stats['target_import_debug_series']),
                "extra_role_import_debug": None if len(canonical_pointcloud_stats['extra_role_import_debug_series']) == 0 else canonical_pointcloud_stats['extra_role_import_debug_series'][-1],
                "extra_role_import_debug_series": list(canonical_pointcloud_stats['extra_role_import_debug_series']),
                "route2_zero_point_diagnostic": None if len(canonical_pointcloud_stats['route2_zero_point_diagnostics']) == 0 else canonical_pointcloud_stats['route2_zero_point_diagnostics'][-1],
                "route2_zero_point_diagnostic_series": list(canonical_pointcloud_stats['route2_zero_point_diagnostics']),
                "route2_position_cap_sampler_set": list(dict.fromkeys(str(v) for v in canonical_pointcloud_stats['route2_position_cap_samplers'])),
                "route2_position_cap_sampler_when_applied": None if len(canonical_pointcloud_stats['route2_position_cap_samplers']) == 0 else str(canonical_pointcloud_stats['route2_position_cap_samplers'][-1]),
                "route2_position_cap_applied_frame_count": int(len(canonical_pointcloud_stats['route2_position_cap_applied_frame_indices'])),
                "route2_position_fps_use_cuda": (
                    None if len(canonical_pointcloud_stats['route2_position_fps_use_cuda_flags']) == 0
                    else bool(all(canonical_pointcloud_stats['route2_position_fps_use_cuda_flags']))
                ),
                "route2_position_fps_random_start": (
                    None if len(canonical_pointcloud_stats['route2_position_fps_random_start_flags']) == 0
                    else bool(any(canonical_pointcloud_stats['route2_position_fps_random_start_flags']))
                ),
                "route2_articulated_position_color_sources": list(dict.fromkeys(str(v) for v in canonical_pointcloud_stats['route2_articulated_position_color_sources'] if str(v).strip() != '')),
                "route2_articulated_position_color_source": None if len(canonical_pointcloud_stats['route2_articulated_position_color_sources']) == 0 else str(canonical_pointcloud_stats['route2_articulated_position_color_sources'][-1]),
                "route2_articulated_resolved_link_rgb_set": [list(v) for v in sorted({tuple(np.asarray(v, dtype=np.int32).tolist()) for v in canonical_pointcloud_stats['route2_articulated_resolved_link_rgb']})],
                "route2_stage_names": [str(v) for v in canonical_pointcloud_stats['route2_stage_names']],
                "route2_source_frame_indices": [int(v) for v in canonical_pointcloud_stats['route2_source_frame_indices']],
                "route2_output_frame_indices": [int(v) for v in canonical_pointcloud_stats['route2_output_frame_indices']],
                "wo_rpc_ablation_enabled": bool(wo_rpc_ablation_enabled),
                "route2_rigid_geometry_state_counts": [int(v) for v in canonical_pointcloud_stats['route2_rigid_geometry_state_counts']],
                "route2_articulated_geometry_state_counts": [int(v) for v in canonical_pointcloud_stats['route2_articulated_geometry_state_counts']],
                "route2_articulated_geometry_state_count_min": None if len(canonical_pointcloud_stats['route2_articulated_geometry_state_counts']) == 0 else int(min(canonical_pointcloud_stats['route2_articulated_geometry_state_counts'])),
                "route2_articulated_geometry_state_count_max": None if len(canonical_pointcloud_stats['route2_articulated_geometry_state_counts']) == 0 else int(max(canonical_pointcloud_stats['route2_articulated_geometry_state_counts'])),
                "route2_rigid_role_counts": [int(v) for v in canonical_pointcloud_stats['route2_rigid_role_counts']],
                "route2_articulated_role_counts": [int(v) for v in canonical_pointcloud_stats['route2_articulated_role_counts']],
                "route2_renderable_scene_primitive_counts": [int(v) for v in canonical_pointcloud_stats['route2_renderable_scene_primitive_counts']],
                "route2_source_observation_point_counts": [int(v) for v in canonical_pointcloud_stats['route2_source_observation_point_counts']],
                "route2_supplemental_pointcloud_point_counts": [int(v) for v in canonical_pointcloud_stats['route2_supplemental_pointcloud_point_counts']],
                "route2_dynamic_patch_raw_point_counts": [int(v) for v in canonical_pointcloud_stats['route2_dynamic_patch_raw_point_counts']],
                "route2_dynamic_patch_sampled_point_counts": [int(v) for v in canonical_pointcloud_stats['route2_dynamic_patch_sampled_point_counts']],
                "route2_dynamic_patch_remaining_scene_target_counts": [int(v) for v in canonical_pointcloud_stats['route2_dynamic_patch_remaining_scene_target_counts']],
                "route2_dynamic_patch_scene_allocation_used": None if len(canonical_pointcloud_stats['route2_dynamic_patch_scene_allocation_used_flags']) == 0 else bool(any(canonical_pointcloud_stats['route2_dynamic_patch_scene_allocation_used_flags'])),
                "route2_dynamic_patch_scene_allocation_used_flags": [bool(v) for v in canonical_pointcloud_stats['route2_dynamic_patch_scene_allocation_used_flags']],
                "route2_hybrid_supplemental_pointcloud_used": None if len(canonical_pointcloud_stats['route2_hybrid_supplemental_pointcloud_used_flags']) == 0 else bool(any(canonical_pointcloud_stats['route2_hybrid_supplemental_pointcloud_used_flags'])),
                "route2_hybrid_supplemental_pointcloud_used_flags": [bool(v) for v in canonical_pointcloud_stats['route2_hybrid_supplemental_pointcloud_used_flags']],
                "route2_source_observation_point_count_min": None if len(canonical_pointcloud_stats['route2_source_observation_point_counts']) == 0 else int(min(canonical_pointcloud_stats['route2_source_observation_point_counts'])),
                "route2_source_observation_point_count_max": None if len(canonical_pointcloud_stats['route2_source_observation_point_counts']) == 0 else int(max(canonical_pointcloud_stats['route2_source_observation_point_counts'])),
                "route2_rpc_articulated_robot_removed": None if len(canonical_pointcloud_stats['route2_rpc_articulated_robot_removed_flags']) == 0 else bool(all(canonical_pointcloud_stats['route2_rpc_articulated_robot_removed_flags'])),
                "route2_rpc_articulated_robot_removed_flags": [bool(v) for v in canonical_pointcloud_stats['route2_rpc_articulated_robot_removed_flags']],
                "route2_excludes_source_remainder_flags": [bool(v) for v in canonical_pointcloud_stats['route2_excludes_source_remainder_flags']],
                "route2_robot_pointcloud_sources": list(dict.fromkeys(str(v) for v in canonical_pointcloud_stats['route2_robot_pointcloud_sources'] if str(v).strip() != '')),
                "route2_robot_pointcloud_source_paths": list(dict.fromkeys(str(v) for v in canonical_pointcloud_stats['route2_robot_pointcloud_source_paths'] if str(v).strip() != '')),
                "route2_ablation_variants": list(dict.fromkeys(str(v) for v in canonical_pointcloud_stats['route2_ablation_variants'] if str(v).strip() != '')),
                "route2_rpc_enabled_flags": [bool(v) for v in canonical_pointcloud_stats['route2_rpc_enabled_flags']],
                "route2_endpose_generation_unchanged": None if len(canonical_pointcloud_stats['route2_endpose_generation_unchanged_flags']) == 0 else bool(all(canonical_pointcloud_stats['route2_endpose_generation_unchanged_flags'])),
                "route2_joint_action_ik_unchanged": None if len(canonical_pointcloud_stats['route2_joint_action_ik_unchanged_flags']) == 0 else bool(all(canonical_pointcloud_stats['route2_joint_action_ik_unchanged_flags'])),
                "wo_rpc_ablation_metadata_satisfied": bool(
                    wo_rpc_ablation_enabled
                    and str(ablation_variant) in {'wo_rpc', 'wo-rpc'}
                    and (not bool(rpc_enabled))
                    and str(robot_pointcloud_source) == 'source_observation_without_rpc'
                    and 'wo_rpc' in set(str(v) for v in canonical_pointcloud_stats['route2_ablation_variants'])
                    and 'source_observation_without_rpc' in set(str(v) for v in canonical_pointcloud_stats['route2_robot_pointcloud_sources'])
                    and wo_rpc_stage_aware_source_path in set(str(v) for v in canonical_pointcloud_stats['route2_robot_pointcloud_source_paths'])
                    and len(wo_rpc_stage_aware_patch_records) > 0
                    and any(int(v.get('right_arm_movable_count', 0)) > 0 for v in wo_rpc_stage_aware_patch_records.values())
                    and any(float(v.get('stage_translation_norm', 0.0) or 0.0) > 0.0 for v in wo_rpc_stage_aware_patch_records.values())
                    and len(canonical_pointcloud_stats['route2_articulated_geometry_state_counts']) > 0
                    and max(canonical_pointcloud_stats['route2_articulated_geometry_state_counts']) == 0
                    and len(canonical_pointcloud_stats['route2_source_observation_point_counts']) > 0
                    and min(canonical_pointcloud_stats['route2_source_observation_point_counts']) > 0
                    and len(canonical_pointcloud_stats['route2_supplemental_pointcloud_point_counts']) > 0
                    and min(canonical_pointcloud_stats['route2_supplemental_pointcloud_point_counts']) > 0
                    and len(canonical_pointcloud_stats['route2_hybrid_supplemental_pointcloud_used_flags']) > 0
                    and any(canonical_pointcloud_stats['route2_hybrid_supplemental_pointcloud_used_flags'])
                    and len(canonical_pointcloud_stats['route2_dynamic_patch_scene_allocation_used_flags']) > 0
                    and any(canonical_pointcloud_stats['route2_dynamic_patch_scene_allocation_used_flags'])
                    and len(canonical_pointcloud_stats['route2_dynamic_patch_sampled_point_counts']) > 0
                    and min(canonical_pointcloud_stats['route2_dynamic_patch_sampled_point_counts']) > 0
                    and len(canonical_pointcloud_stats['route2_dynamic_patch_remaining_scene_target_counts']) > 0
                    and max(canonical_pointcloud_stats['route2_dynamic_patch_remaining_scene_target_counts']) < int(self.config.point_cloud_target_count)
                    and len(canonical_pointcloud_stats['route2_rpc_articulated_robot_removed_flags']) > 0
                    and all(canonical_pointcloud_stats['route2_rpc_articulated_robot_removed_flags'])
                    and (not any(canonical_pointcloud_stats['route2_rpc_enabled_flags']))
                    and bool(all(canonical_pointcloud_stats['route2_endpose_generation_unchanged_flags']))
                    and bool(all(canonical_pointcloud_stats['route2_joint_action_ik_unchanged_flags']))
                ),
                "target_only_debug_pointcloud": bool(target_only_debug_pointcloud),
                "target_only_debug_include_remainder": bool(target_only_debug_include_remainder),
                "robot_only_debug_pointcloud": bool(robot_only_debug_pointcloud),
                "target_robot_new_space_debug_pointcloud": bool(target_robot_new_space_debug_pointcloud),
                "target_robot_new_space_requested": bool(target_robot_new_space_requested),
                "target_robot_new_space_fallback_reason": None if target_robot_new_space_fallback_reason is None else str(target_robot_new_space_fallback_reason),
                "target_robot_new_space_fallback_to_robot_only": bool(target_robot_new_space_fallback_to_robot_only),
                "target_robot_new_space_includes_hammer": bool(target_robot_new_space_debug_pointcloud and object_modeled_edit_result is not None),
                "target_robot_new_space_includes_object_role": bool(target_robot_new_space_debug_pointcloud and object_modeled_edit_result is not None),
                "extra_static_scene_roles": [str(role) for role in extra_static_scene_roles],
                "extra_static_scene_role_edits": {
                    str(role): {
                        "report": extra_static_scene_edit_results[str(role)].report.to_dict(),
                        "frame_state_count": int(len(extra_static_scene_edit_results[str(role)].frame_states)),
                        "canonical_model_cache_hit": bool(extra_static_scene_model_cache_hits.get(str(role), False)),
                        "sampling_mode_override": 'source_pointcloud_no_icp' if cbpp_pure_edit_ablation else (str(getattr(self.ctx, 'geometry_enhancement_target_keyframe_sampling_mode', '') or '').strip().lower() or 'full_surface'),
                        "source_bbox": None if extra_static_scene_bboxes.get(str(role), None) is None else np.asarray(extra_static_scene_bboxes[str(role)], dtype=np.float32).tolist(),
                        "geometry_source": 'source_pointcloud' if cbpp_pure_edit_ablation else 'keyframe_icp_mesh',
                    }
                    for role in extra_static_scene_roles
                    if extra_static_scene_edit_results.get(str(role), None) is not None
                },
                "robot_articulated_active_arm_only": bool(robot_articulated_active_arm_only),
                "resolved_active_arm": str(resolved_active_arm),
                "resolved_active_arm_label": active_robot_arm_label,
                "inactive_robot_arm": None if inactive_robot_arm is None else str(inactive_robot_arm),
                "inactive_robot_arm_label": inactive_robot_arm_label,
                "teleoperator_dual_arm_order": list(teleoperator_arm_order),
                "teleoperator_dual_arm_order_labels": list(teleoperator_arm_order_labels),
                "inactive_robot_static_initialized": bool(robot_scene_runtime_bundle.inactive_robot_entity is not None),
                "active_arm_resolution": dict(getattr(parsed_source, 'arm_resolution_meta', {}) or {}),
                "arm_split_runtime": dict(target_debugger.current_arm_split_config()),
                "robot_articulated_runtime": dict(robot_scene_runtime_bundle.runtime_meta(frame_idx=0).get('robot_articulated_runtime', {})),
                "robot_articulation_entity": dict(robot_scene_runtime_bundle.runtime_meta(frame_idx=0).get('robot_articulation_entity', {})),
                "object_modeled_role_edit": None if object_modeled_edit_result is None else {
                    "report": object_modeled_edit_result.report.to_dict(),
                    "frame_state_count": int(len(object_modeled_edit_result.frame_states)),
                    "canonical_model_cache_hit": bool(object_modeled_model_cache_hit),
                    "sampling_mode_override": 'source_pointcloud_no_icp' if cbpp_pure_edit_ablation else (str(getattr(self.ctx, 'geometry_enhancement_object_keyframe_sampling_mode', '') or '').strip().lower() or 'full_surface'),
                    "object_attach_start_frame": int(object_attach_start_frame),
                    "attachment_pose7_exported": bool(object_attachment_pose7 is not None),
                    "attachment_rotation_summary": dict(object_attachment_rotation_summary or {}),
                    "geometry_source": 'source_pointcloud' if cbpp_pure_edit_ablation else 'keyframe_icp_mesh',
                },
                "target_static_role_edit": None if target_static_edit_result is None else {
                    "report": target_static_edit_result.report.to_dict(),
                    "frame_state_count": int(len(target_static_edit_result.frame_states)),
                    "canonical_model_cache_hit": bool(target_static_model_cache_hit),
                    "sampling_mode_override": str(getattr(self.ctx, 'geometry_enhancement_target_keyframe_sampling_mode', '') or '').strip().lower() or 'full_surface',
                },
                "conveyer_belt_static_role_edit": None if extra_static_scene_edit_results.get('conveyer_belt', None) is None else {
                    "report": extra_static_scene_edit_results['conveyer_belt'].report.to_dict(),
                    "frame_state_count": int(len(extra_static_scene_edit_results['conveyer_belt'].frame_states)),
                    "canonical_model_cache_hit": bool(extra_static_scene_model_cache_hits.get('conveyer_belt', False)),
                    "sampling_mode_override": 'source_pointcloud_no_icp' if cbpp_pure_edit_ablation else (str(getattr(self.ctx, 'geometry_enhancement_target_keyframe_sampling_mode', '') or '').strip().lower() or 'full_surface'),
                    "source_bbox": None if extra_static_scene_bboxes.get('conveyer_belt', None) is None else np.asarray(extra_static_scene_bboxes['conveyer_belt'], dtype=np.float32).tolist(),
                    "geometry_source": 'source_pointcloud' if cbpp_pure_edit_ablation else 'keyframe_icp_mesh',
                },
                "target_dynamic_role_edit": None if target_dynamic_edit_result is None else {
                    "report": target_dynamic_edit_result.report.to_dict(),
                    "frame_state_count": int(len(target_dynamic_edit_result.frame_states)),
                    "canonical_model_cache_hit": bool(target_dynamic_model_cache_hit),
                    "sampling_mode_override": 'source_pointcloud_no_icp' if cbpp_pure_edit_ablation else (str(getattr(self.ctx, 'geometry_enhancement_target_keyframe_sampling_mode', '') or '').strip().lower() or 'full_surface'),
                    "target_dynamic_pivot_meta": dict(target_dynamic_pivot_meta),
                    "geometry_source": 'source_pointcloud' if cbpp_pure_edit_ablation else 'keyframe_icp_mesh',
                },
                **({} if dynamic_runtime_bundle is None else dynamic_runtime_bundle['moving_target_schedule'].metadata_summary()),
                **({} if dynamic_runtime_bundle is None else dynamic_runtime_bundle['trajectory_result'].metadata_summary(dynamic_runtime_bundle['follow_spec'])),
                **({} if dynamic_runtime_bundle is None else dynamic_runtime_bundle['dynamic_stage_plan'].summary()),
                "motion_plan_screening": motion_plan_screening,
                "dynamic_debug": None if dynamic_runtime_bundle is None else {
                    "target_schedule": {
                        **dynamic_runtime_bundle['moving_target_schedule'].debug_series(),
                        "follow_cycle_count": int(dynamic_runtime_bundle.get('follow_cycle_count', 0)),
                        "per_cycle": list(dynamic_runtime_bundle.get('moving_target_cycle_summaries', [])),
                        "translation_world_xyz": np.asarray(dynamic_runtime_bundle['target_world_xyz_schedule'], dtype=np.float32).tolist(),
                        "translation_offset_xyz": np.asarray(dynamic_runtime_bundle['target_translation_schedule'], dtype=np.float32).tolist(),
                        "target_anchor_world_xyz": np.asarray(target_dynamic_pivot_meta.get('target_dynamic_pivot_world_xyz') or _target_top_anchor_world(), dtype=np.float32).tolist(),
                        "target_bbox_top_anchor_world_xyz": np.asarray(_target_top_anchor_world(), dtype=np.float32).tolist(),
                        "target_anchor_source": str(target_dynamic_pivot_meta.get('target_dynamic_pivot_source', 'bbox_top_center') or 'bbox_top_center'),
                        "target_dynamic_pivot_meta": dict(target_dynamic_pivot_meta),
                        "global_ab_schedule_meta": dict(dynamic_runtime_bundle['trajectory_result'].meta.get('global_ab_schedule_meta', {}) or {}),
                        "inter_cycle_target_pause": dict(dynamic_runtime_bundle['trajectory_result'].meta.get('inter_cycle_target_pause', {}) or {}),
                        "reference_motion_law": "CycleManip BBHD eval adapter tabletop motion",
                    },
                    "follow_edit": dynamic_runtime_bundle['trajectory_result'].debug_series(),
                    "follow_reference_offset_xy": None if dynamic_runtime_bundle.get('follow_reference_offset_xy', None) is None else np.asarray(dynamic_runtime_bundle['follow_reference_offset_xy'], dtype=np.float32).tolist(),
                    "follow_ee_target_world_xyz": None if dynamic_runtime_bundle.get('follow_ee_target_world_schedule', None) is None else np.asarray(dynamic_runtime_bundle['follow_ee_target_world_schedule'], dtype=np.float32).tolist(),
                    "joint_action_diagnostics": joint_action_post_ik_diagnostics,
                    "attachment_state": dynamic_runtime_bundle['trajectory_result'].attachment_state_schedule.debug_series(),
                    "stage_runtime": dynamic_runtime_bundle['dynamic_stage_plan'].debug_series(),
                    "async_scene": dynamic_runtime_bundle['async_scene_spec'].debug_summary(),
                    "dynamic_mode": str(dynamic_runtime_bundle.get('dynamic_mode', 'follow_target')),
                    "interact_semantic_enabled": True,
                    "follow_cycle_count": int(dynamic_runtime_bundle.get('follow_cycle_count', 0)),
                    "source_frame_schedule": np.asarray(dynamic_runtime_bundle.get('source_frame_schedule', []), dtype=np.int32).tolist(),
                    "loop_follow_frame_ranges": [list(item) for item in dynamic_runtime_bundle.get('loop_follow_frame_ranges', ())],
                    "loop_interact_frame_ranges": [list(item) for item in dynamic_runtime_bundle.get('loop_interact_frame_ranges', ())],
                    "commit_frame_ranges": [list(item) for item in dynamic_runtime_bundle.get('commit_frame_ranges', ())],
                    "hover_frame_ranges": [list(item) for item in dynamic_runtime_bundle.get('hover_frame_ranges', ())],
                    "follow_frame_range": None if dynamic_runtime_bundle.get('loop_follow_frame_ranges', None) in (None, ()) else list(dynamic_runtime_bundle['loop_follow_frame_ranges'][0]),
                    "initial_interact_frame_range": None if dynamic_runtime_bundle.get('initial_interact_frame_range', None) is None else list(dynamic_runtime_bundle['initial_interact_frame_range']),
                    "recover_frame_range": None if dynamic_runtime_bundle.get('recover_frame_range', None) is None else list(dynamic_runtime_bundle['recover_frame_range']),
                    "recover_plan_meta": dict(dynamic_runtime_bundle.get('recover_plan_meta', {}) or {}),
                    "recover_bridge_frame_count": None if dynamic_runtime_bundle.get('recover_bridge_frame_count', None) is None else int(dynamic_runtime_bundle['recover_bridge_frame_count']),
                    "recover_replay_start_frame": None if dynamic_runtime_bundle.get('recover_replay_start_frame', None) is None else int(dynamic_runtime_bundle['recover_replay_start_frame']),
                    "recover_replay_source_frame_range": None if dynamic_runtime_bundle.get('recover_replay_source_frame_range', None) is None else list(dynamic_runtime_bundle['recover_replay_source_frame_range']),
                },
                **target_debugger.build_meta(),
            }

        with draft_profiler.time_block('metadata_handoff'):
            replay_schedule_debug = _plan_replay_conveyor_pick_geometry() if (replay_all_source_ee and replay_conveyor_pick_enabled) else None
            joint_action_payload = None
            if replay_schedule_debug is not None:
                joint_vec = np.asarray(replay_schedule_debug.get('generated_joint_action', np.zeros((len(final_end_poses), 14), dtype=np.float32)), dtype=np.float32)
                if joint_vec.shape[0] != len(final_end_poses):
                    joint_vec = joint_vec[:len(final_end_poses)]
                joint_parts = dict(replay_schedule_debug.get('generated_joint_action_parts', {}) or {})
                joint_action_payload = {'vector': joint_vec}
                for _name in ('left_arm', 'left_gripper', 'right_arm', 'right_gripper'):
                    if _name in joint_parts:
                        arr = np.asarray(joint_parts[_name], dtype=np.float32)
                        joint_action_payload[_name] = arr[:len(final_end_poses)]
            elif _is_bbhd_realworld_dynamic_task(self.ctx, task_entrypoint):
                try:
                    generated_joint_action, _generated_joint_parts = self.ctx._synth_joint_action_vector_from_endpose(
                        final_end_poses,
                        init_qpos=seed_qpos,
                        active_arm=str(resolved_active_arm),
                    )
                    generated_joint_action = np.asarray(generated_joint_action, dtype=np.float32)
                    if active_gripper_schedule is not None:
                        active_gripper_arr = np.asarray(active_gripper_schedule, dtype=np.float32).reshape(-1)
                        if active_gripper_arr.shape[0] > 0:
                            gripper_idx = np.clip(
                                np.arange(int(generated_joint_action.shape[0]), dtype=np.int64),
                                0,
                                int(active_gripper_arr.shape[0]) - 1,
                            )
                            active_gripper_output_schedule = np.asarray(active_gripper_arr[gripper_idx], dtype=np.float32)
                            generated_joint_action = joint_action_layout.replace_active_gripper_schedule_in_vector(
                                generated_joint_action,
                                resolved_active_arm,
                                active_gripper_output_schedule,
                            )
                    joint_action_post_ik_diagnostics = _bbhd_follow_post_ik_diagnostics(
                        dynamic_runtime_bundle=dynamic_runtime_bundle,
                        generated_joint_action=generated_joint_action,
                        final_end_poses=final_end_poses,
                        ee_slice=ee_sl,
                        joint_delta_threshold=float(getattr(self.ctx, 'dynamic_follow_near_limit_joint_delta_threshold', 0.09) or 0.09),
                    )
                    joint_action_payload = {'vector': generated_joint_action}
                except Exception as exc:
                    cprint(f"[WARN] bbhd_realworld joint_action writeback fallback failed，will keep legacy synthesized write path: {exc}", 'yellow')
            object_pos_payload = None
            if object_attachment_pose7 is not None:
                try:
                    hammer_object_name = str((getattr(self.ctx, 'mask_names', {}) or {}).get('object', 'hammer') or 'hammer')
                except Exception:
                    hammer_object_name = 'hammer'
                object_pos_payload = {hammer_object_name: np.asarray(object_attachment_pose7, dtype=np.float32)}
            episode_draft = task_adapter.EpisodeDraft(
                end_pose=final_end_poses,
                point_cloud=traj_pcds,
                seed_qpos=seed_qpos,
                source_demo_idx=int(parsed_source.source_demo_idx),
                stage_plan=stage_plan,
                transforms={
                    "object": np.asarray(obj_trans_vec, dtype=np.float32),
                    "target": np.asarray(tar_trans_vec, dtype=np.float32),
                },
                meta=_build_episode_meta(),
                joint_action=joint_action_payload,
                object_pos=object_pos_payload,
            )
        draft_profiler.finish(status='completed')
        return episode_draft


def _build_task_orchestration_request(
    source_demo_idx: int,
    obj_trans_vec,
    tar_trans_vec,
    *,
    request_slot: int = 0,
    seed_retry_idx: int = 0,
) -> generation_orchestrator.DraftBuildRequest:
    obj_vec = np.asarray(obj_trans_vec, dtype=np.float32).copy()
    tar_vec = np.asarray(tar_trans_vec, dtype=np.float32).copy()
    request_slot = int(request_slot or 0)
    seed_retry_idx = int(seed_retry_idx or 0)
    return generation_orchestrator.DraftBuildRequest(
        args=(obj_vec, tar_vec),
        kwargs={
            'request_slot': request_slot,
            'seed_retry_idx': seed_retry_idx,
        },
        render_name=(
            f"{source_demo_idx}_slot{request_slot}_retry{seed_retry_idx}"
            f"_obj[{np.round(obj_vec[0], 3)},{np.round(obj_vec[1], 3)}]"
            f"_tar[{np.round(tar_vec[0], 3)},{np.round(tar_vec[1], 3)}].mp4"
        ),
    )


def _resample_task_orchestration_request(ctx, source_demo_idx: int, base_request: generation_orchestrator.DraftBuildRequest):
    base_kwargs = dict(getattr(base_request, 'kwargs', {}) or {})
    request_slot = int(base_kwargs.get('request_slot', 0) or 0)
    seed_retry_idx = int(base_kwargs.get('seed_retry_idx', 0) or 0) + 1
    _apply_random_request_slot_seed(
        ctx,
        source_demo_idx=source_demo_idx,
        accepted_count=request_slot,
        phase=f'resample-task-orchestration-request-retry{seed_retry_idx}',
    )
    if ctx.gen_mode == 'random':
        obj_trans_vec = ctx.generate_trans_vectors(ctx.object_trans_range, 1, mode="random")[0]
        tar_trans_vec = ctx.generate_trans_vectors(ctx.target_trans_range, 1, mode="random")[0]
    else:
        obj_trans_vec, tar_trans_vec = base_request.args
    return _build_task_orchestration_request(
        source_demo_idx,
        obj_trans_vec,
        tar_trans_vec,
        request_slot=request_slot,
        seed_retry_idx=seed_retry_idx,
    )


def _build_task_orchestration_request_batch(parsed, source_demo_idx: int, trans_vectors) -> generation_orchestrator.SourceRequestBatch:
    return generation_orchestrator.SourceRequestBatch(
        requests=(
            _build_task_orchestration_request(
                source_demo_idx,
                trans_vec[:3],
                trans_vec[3:6],
                request_slot=request_slot,
            )
            for request_slot, trans_vec in enumerate(trans_vectors)
        ),
        total=len(trans_vectors),
        parse_summary=(
            f"技能1: {parsed.frames.skill_1}，"
            f"运动2: {parsed.frames.motion_2}，"
            f"技能2: {parsed.frames.skill_2}"
        ),
    )


def _build_random_task_orchestration_request_batch(ctx, parsed, source_demo_idx: int, n_demos: int) -> generation_orchestrator.SourceRequestBatch:
    return generation_orchestrator.SourceRequestBatch(
        request_factory=lambda _accepted_count: (
            _apply_random_request_slot_seed(
                ctx,
                source_demo_idx=source_demo_idx,
                accepted_count=_accepted_count,
                phase='random-task-orchestration-request',
            ),
            _build_task_orchestration_request(
                source_demo_idx,
                ctx.generate_trans_vectors(ctx.object_trans_range, 1, mode="random")[0],
                ctx.generate_trans_vectors(ctx.target_trans_range, 1, mode="random")[0],
                request_slot=int(_accepted_count),
            )
        )[1],
        total=int(n_demos),
        parse_summary=(
            f"技能1: {parsed.frames.skill_1}，"
            f"运动2: {parsed.frames.motion_2}，"
            f"技能2: {parsed.frames.skill_2}"
        ),
    )


def task_orchestration_augment(ctx, n_demos, render_video=False, gen_mode='random'):
    """
    DynamicAug 的双物体任务增强实现。任务包含 4 个子阶段：
      (1) 运动1, (2) 技能1, (3) 运动2, (4) 技能2。
    TODO: 重构以支持任意数量的物体与操作阶段。
    """
    # 准备平移向量
    trans_vectors = []
    if gen_mode == 'grid':
        def check_fourth_power(arr):
            fourth_roots = np.power(arr, 1/4)
            return np.isclose(fourth_roots, np.round(fourth_roots))
        assert check_fourth_power(n_demos), "n_demos must be a fourth power"
        sqrt_n_demos = int(np.sqrt(n_demos))
        obj_xyz = ctx.generate_trans_vectors(ctx.object_trans_range, sqrt_n_demos, mode="grid")
        targ_xyz = ctx.generate_trans_vectors(ctx.target_trans_range, sqrt_n_demos, mode="grid")
        for o_xyz in obj_xyz:
            for t_xyz in targ_xyz:
                trans_vectors.append(np.concatenate([o_xyz, t_xyz], axis=0))
    elif gen_mode != 'random':
        raise NotImplementedError

    adapter = TaskOrchestrationTaskAdapter(
        ctx,
        config=task_adapter.build_task_adapter_config(ctx),
        ops=task_adapter.build_task_adapter_ops(ctx),
    )
    handling_state = generation_orchestrator.build_handling_state(
        ctx,
        n_demos=n_demos,
    )
    generation_orchestrator.run_source_episode_requests(
        ctx,
        adapter=adapter,
        handling_state=handling_state,
        request_batch_factory=(
            (lambda parsed, source_demo_idx: _build_random_task_orchestration_request_batch(
                ctx,
                parsed,
                source_demo_idx,
                n_demos,
            ))
            if gen_mode == 'random'
            else (lambda parsed, source_demo_idx: _build_task_orchestration_request_batch(
                parsed,
                source_demo_idx,
                trans_vectors,
            ))
        ),
        retry_request_factory=lambda base_request, source_demo_idx: _resample_task_orchestration_request(
            ctx,
            source_demo_idx,
            base_request,
        ),
        render_video=render_video,
    )

    # task-orchestration 主入口在旧文件退场后也要继续显式 flush handling_state，
    # 否则 ik_l2_threshold=0 的任务会只显示 accepted=1/1，但不会把 buffered drafts
    # 真正落到 output_name 对应的数据集目录里，后续 --stage viz 就找不到生成结果。
    generation_orchestrator.persist_handling_state(
        ctx,
        handling_state=handling_state,
    )


TwoStageTaskAdapter = TaskOrchestrationTaskAdapter
TwoStageSceneBuildConfig = TaskOrchestrationSceneBuildConfig
TwoStageSceneBuildOps = TaskOrchestrationSceneBuildOps
two_stage_augment = task_orchestration_augment
_build_two_stage_request = _build_task_orchestration_request
_build_two_stage_request_batch = _build_task_orchestration_request_batch
_build_random_two_stage_request_batch = _build_random_task_orchestration_request_batch
_resample_two_stage_request = _resample_task_orchestration_request

__all__ = [
    'BuildEpisodeDraftProfiler',
    'TaskOrchestrationSceneBuildConfig',
    'TaskOrchestrationSceneBuildOps',
    'TaskOrchestrationTaskAdapter',
    'task_orchestration_augment',
    'TwoStageSceneBuildConfig',
    'TwoStageSceneBuildOps',
    'TwoStageTaskAdapter',
    '_build_random_task_orchestration_request_batch',
    '_build_task_orchestration_request_batch',
    '_resample_task_orchestration_request',
    'two_stage_augment',
    '_build_random_two_stage_request_batch',
    '_build_two_stage_request_batch',
    '_resample_two_stage_request',
]
