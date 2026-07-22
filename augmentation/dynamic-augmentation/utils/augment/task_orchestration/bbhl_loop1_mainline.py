"""BBHL loop1 acceptance 专属主链副本。

这个文件从当前 task_orchestration/mainline.py 拷贝而来；后续 block 运动
和 interact 编排只在这里及 bbhl_loop1_dynamic_runtime.py 中改，通用 scene、
robot、object、camera、route2 与 common_stages 仍继续复用共享模块。
"""

import json
import os
import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from scipy.spatial import cKDTree
from termcolor import cprint

from utils.demo import dynamic_target_runtime, dynamic_trajectory_edit, generation_orchestrator, geometry_enhancement, joint_action_layout, object_scene_runtime, robot_articulation_runtime, robot_scene_composition, robot_scene_runtime, role_geometry_edit, role_scene_runtime, scene_controller, scene_edit, source_parsing, stage_scene_runtime, task_adapter, trajectory_edit
from utils.debug import target_flow_debug
from utils.replay import replay_conveyor_pick_gripper_policy, replay_conveyor_pick_runtime, replay_conveyor_pick_schedule
from utils.augment import object_attachment_mainline
from utils.augment.task_orchestration import bbhl_loop1_dynamic_runtime as dynamic_runtime_support
from utils.augment.task_orchestration import ee_schedule as task_orchestration_ee_schedule, mesh_debug as task_orchestration_mesh_debug, motion_plan_acceptance as task_orchestration_motion_plan_acceptance, profiling as task_orchestration_profiling, runtime_config as task_orchestration_runtime_config
from utils.augment.common_stages import follow as common_follow_stage, grasp as common_grasp_stage, interact as common_interact_stage, recover as common_recover_stage, stage_runner, translated_target_scene as common_translated_target_scene
from utils.ik import ik_utils


def _normalize_profile_value(value):
    return task_orchestration_profiling.normalize_profile_value(value)


class BuildEpisodeDraftProfiler:
    def __init__(self, ctx):
        self.ctx = ctx
        self.enabled = generation_orchestrator.generation_profiling_enabled(ctx)
        self.stage_timings: dict[str, float] = {}
        self.call_counts: dict[str, int] = {}
        self.stage_order: list[str] = []
        self.events: list[dict[str, Any]] = []
        self.status = 'not_run'
        self.error = None
        self._wall_start = None
        self._published = False

    def start(self):
        if self.enabled:
            self._wall_start = time.perf_counter()
            self.status = 'running'

    def count(self, stage_name: str, amount: int = 1):
        if not self.enabled:
            return
        stage_key = str(stage_name)
        if stage_key not in self.call_counts and stage_key not in self.stage_order:
            self.stage_order.append(stage_key)
        self.call_counts[stage_key] = int(self.call_counts.get(stage_key, 0)) + int(amount)

    def add_timing(self, stage_name: str, duration_s: float):
        if not self.enabled:
            return
        stage_key = str(stage_name)
        if stage_key not in self.stage_timings and stage_key not in self.stage_order:
            self.stage_order.append(stage_key)
        self.stage_timings[stage_key] = float(self.stage_timings.get(stage_key, 0.0)) + float(duration_s)

    def time_block(self, stage_name: str):
        profiler = self

        class _Timer:
            def __enter__(self_inner):
                if profiler.enabled:
                    profiler.count(stage_name)
                    self_inner._start = time.perf_counter()
                else:
                    self_inner._start = None
                return self_inner

            def __exit__(self_inner, exc_type, exc, tb):
                if profiler.enabled and self_inner._start is not None:
                    profiler.add_timing(stage_name, time.perf_counter() - self_inner._start)
                return False

        return _Timer()

    def record_event(self, stage_name: str, **payload):
        if not self.enabled:
            return
        self.events.append({
            'stage': str(stage_name),
            **{str(k): _normalize_profile_value(v) for k, v in payload.items()},
        })

    def _publish(self, *, status: str, error=None):
        if not self.enabled or self._published:
            return
        self.status = str(status)
        self.error = None if error in (None, '') else str(error)
        total_s = 0.0 if self._wall_start is None else float(time.perf_counter() - self._wall_start)
        per_call_avg_s = {}
        for stage_name in self.stage_order:
            count = int(self.call_counts.get(stage_name, 0))
            if count > 0:
                per_call_avg_s[stage_name] = float(self.stage_timings.get(stage_name, 0.0)) / float(count)
        generation_orchestrator.publish_build_episode_draft_profile(self.ctx, {
            'schema_version': 'demogen_build_episode_draft_profile/v1',
            'status': self.status,
            'error': self.error,
            'total_s': float(total_s),
            'timings_s': dict(self.stage_timings),
            'call_counts': dict(self.call_counts),
            'per_call_avg_s': per_call_avg_s,
            'stage_order': list(self.stage_order),
            'events': list(self.events),
        })
        self._published = True

    def finish(self, *, status: str = 'completed', error=None):
        if not self.enabled:
            generation_orchestrator._clear_build_episode_draft_profile(self.ctx)
            return
        self._publish(status=status, error=error)

    def __del__(self):
        try:
            self._publish(status='failed', error='build_episode_draft_exited_without_finish')
        except Exception:
            return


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



class BBHLLoop1TaskAdapter(task_adapter.TaskAdapter):
    """Task adapter for bbhl_loop1_acceptance independent mainline."""

    @property
    def task_name(self) -> str:
        return "bbhl-loop1-acceptance"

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
        replay_all_source_ee = _is_cbpp_realworld_conveyor_pick_task(self.ctx, task_entrypoint)
        replay_conveyor_pick_enabled = _is_cbpp_realworld_conveyor_pick_replay_enabled(self.ctx)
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
        require_keyframe_mesh_model = _is_cbpp_realworld_conveyor_pick_task(self.ctx, task_entrypoint)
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
            # BBHD loop1 这里必须跟主链一致：yaw 的 XY pivot 来自 ICP 建模后的 target anchor；
            # Z 仍沿用旧 bbox top 语义，避免把黑块整体高度也一起改掉。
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
        initial_dynamic_target_motion_plan_anchor = None
        initial_target_yaw_rad = _sample_initial_target_yaw_rad()
        replay_conveyor_pick_schedule_debug: dict[str, Any] | None = None

        def _plan_replay_conveyor_pick_geometry():
            nonlocal replay_conveyor_pick_schedule_debug, replay_generated_endpose_row_override, replay_generated_joint_state_seed_override
            if not (replay_all_source_ee and replay_conveyor_pick_enabled and replay_conveyor_pick_stage_frames is not None and replay_conveyor_pick_global_indices is not None and replay_conveyor_pick_params is not None):
                return None
            if replay_conveyor_pick_schedule_debug is not None:
                return replay_conveyor_pick_schedule_debug
            if parsed_source.object_modeling_input is None:
                return None

            object_modeling_input = parsed_source.object_modeling_input
            sampling_mode_override = str(getattr(self.ctx, 'geometry_enhancement_object_keyframe_sampling_mode', '') or '').strip().lower() or 'full_surface'
            modeled_object, cache_hit = geometry_enhancement.get_cached_keyframe_role_model(
                self.ctx,
                object_modeling_input,
                sampling_mode_override=sampling_mode_override,
                debug_hook=target_debugger.make_stage_debug_hook('replay-conveyor-object-keyframe', int(object_modeling_input.keyframe.frame_idx)),
            )
            _require_keyframe_mesh_model('object', modeled_object)
            object_anchor_xyz = np.mean(np.asarray(modeled_object.asset.point_cloud_local[:, :3], dtype=np.float32), axis=0)
            object_contact_point_local = object_attachment_mainline.resolve_modeled_object_contact_point_local(
                self.ctx,
                modeled_object=modeled_object,
                asset=modeled_object.asset,
                role='object',
            )
            if object_contact_point_local is None:
                object_contact_point_local = np.asarray(object_anchor_xyz, dtype=np.float32)
            object_center_local = np.asarray(object_anchor_xyz, dtype=np.float32).reshape(3)
            object_bottom_center_local = np.asarray(object_center_local, dtype=np.float32).copy()
            try:
                object_bottom_center_local[2] = float(np.min(np.asarray(modeled_object.asset.point_cloud_local, dtype=np.float32)[:, 2]))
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
                'object_asset': modeled_object.asset,
                'target_asset': modeled_object.asset,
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
                'object_modeling_report': modeled_object.to_dict(),
                'source_frame_schedule': np.asarray(replay_conveyor_pick_frame_schedule, dtype=np.int32),
                'generated_endpose_reference_source_frames': np.asarray(generated_endpose_reference_source_frames, dtype=np.int32),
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

        def _plan_initial_dynamic_target_motion(source_target_anchor_world: np.ndarray | None = None):
            nonlocal initial_dynamic_target_motion_plan, initial_dynamic_target_motion_plan_anchor
            resolved_source_target_anchor_world = _target_top_anchor_world() if source_target_anchor_world is None else np.asarray(source_target_anchor_world, dtype=np.float32).reshape(3)
            if initial_dynamic_target_motion_plan is not None:
                cached_anchor = None if initial_dynamic_target_motion_plan_anchor is None else np.asarray(initial_dynamic_target_motion_plan_anchor, dtype=np.float32).reshape(3)
                if cached_anchor is None or np.allclose(cached_anchor, resolved_source_target_anchor_world, atol=1e-6):
                    return initial_dynamic_target_motion_plan
            if not dynamic_enhancement_enabled:
                return None
            if stage_plan.motion_2 is None or stage_plan.skill_2 is None:
                return None

            motion3_template_local = getattr(stage_plan, 'motion_3', None)
            if motion3_template_local is not None and not dynamic_target_only_moving:
                return None

            initial_dynamic_target_motion_plan = dynamic_runtime_support.build_initial_dynamic_target_motion_plan(
                ctx=self.ctx,
                source_demo_idx=int(source_demo_idx),
                request_slot=int(request_slot),
                seed_retry_idx=int(seed_retry_idx),
                task_entrypoint=str(task_entrypoint),
                stage_plan=stage_plan,
                frame_count=int(source_frame_count),
                source_target_anchor_world=np.asarray(resolved_source_target_anchor_world, dtype=np.float32),
                tar_trans_vec=np.asarray(tar_trans_vec, dtype=np.float32),
                resolved_active_arm=str(resolved_active_arm),
                reference_config=dynamic_runtime_support.reference_workspace_config_from_ctx(self.ctx),
                initial_target_yaw_rad=float(initial_target_yaw_rad),
            )
            initial_dynamic_target_motion_plan_anchor = np.asarray(resolved_source_target_anchor_world, dtype=np.float32).copy()
            return initial_dynamic_target_motion_plan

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
            return robot_articulation_runtime.compose_generated_endpose_row(
                _source_end_pose_row_for_output_frame(int(frame_idx)),
                ee_sl,
                np.asarray(new_end_pose_xyz, dtype=np.float32),
            )

        def _compose_generated_endpose_seed_row(output_frame_idx: int, new_end_pose_xyz: np.ndarray) -> np.ndarray:
            return _source_end_pose_frame_for_output_frame(int(output_frame_idx), new_end_pose_xyz)

        def _ee_rotation_for_output_frame(frame_idx: int) -> np.ndarray:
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

        def _compute_trans_sofar_for_output_frame(new_end_pose_xyz: np.ndarray, frame_idx: int) -> np.ndarray:
            source_xyz = np.asarray(_source_end_pose_row_for_output_frame(frame_idx)[ee_sl], dtype=np.float32)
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
            reference_config = dynamic_runtime_support.reference_workspace_config_from_ctx(self.ctx)
            source_target_anchor_world = np.asarray(target_alignment_anchor_world, dtype=np.float32)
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
                initial_dynamic_target_plan_local = _plan_initial_dynamic_target_motion(np.asarray(target_alignment_anchor_world, dtype=np.float32))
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
            states = robot_scene_runtime_bundle.synthesize_frame_states(
                self.ctx,
                frame_idx=frame_idx,
                source_endpose_row=_source_end_pose_row_for_output_frame(frame_idx),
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
            route2_articulated_geometry_states=None,
            route2_source_kind: str | None = None,
        ):
            return scene_controller_runtime.compose_stage_scene_with_runtime(
                frame_idx,
                stage_name=stage_name,
                source_pcd=source_pcd,
                robot_states=robot_states,
                stage_bundle=stage_bundle,
                stage_translation=stage_translation,
                base_scene_builder=base_scene_builder,
                debug_hook=debug_hook,
                route2_meta=route2_meta,
                extra_parts=extra_parts,
                use_async_runtime=use_async_runtime,
                route2_source_observation_scene=route2_source_observation_scene,
                route2_articulated_geometry_states=route2_articulated_geometry_states,
                route2_source_kind=route2_source_kind,
            )

        ablation_variant = str(getattr(self.ctx, 'ablation_variant', '') or '').strip().lower()
        rpc_enabled_raw = getattr(self.ctx, 'rpc_enabled', None)
        rpc_enabled_raw_str = str(rpc_enabled_raw).strip().lower() if rpc_enabled_raw is not None else ''
        if rpc_enabled_raw is None:
            rpc_enabled = False if ablation_variant == 'wo_rpc' else True
        elif rpc_enabled_raw_str in {'0', 'false', 'no', 'off'}:
            rpc_enabled = False
        elif rpc_enabled_raw_str in {'1', 'true', 'yes', 'on'}:
            rpc_enabled = True
        else:
            rpc_enabled = bool(rpc_enabled_raw)
        robot_pointcloud_source = str(getattr(self.ctx, 'robot_pointcloud_source', '') or '').strip().lower()
        if ablation_variant == 'wo_rpc' and robot_pointcloud_source == '':
            robot_pointcloud_source = 'source_observation_without_rpc'
        wo_rpc_ablation_enabled = bool(ablation_variant == 'wo_rpc' or (rpc_enabled is False and robot_pointcloud_source == 'source_observation_without_rpc'))

        def _wo_rpc_route2_meta(extra: dict[str, Any] | None = None) -> dict[str, Any]:
            meta = {
                'ablation_variant': ablation_variant if ablation_variant else ('wo_rpc' if wo_rpc_ablation_enabled else ''),
                'rpc_enabled': bool(rpc_enabled),
                'robot_pointcloud_source': robot_pointcloud_source,
                'robot_pointcloud_source_path': 'source_observation_traditional_edit_scene',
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

        def _wo_rpc_source_scene_for_stage(
            *,
            frame_idx: int,
            source_pcd: np.ndarray,
            stage_bundle,
            stage_translation: np.ndarray,
            extra_parts=None,
            debug_hook=None,
        ) -> np.ndarray | None:
            if not wo_rpc_ablation_enabled:
                return None
            return _source_scene_with_role_states(
                frame_idx=frame_idx,
                source_pcd=source_pcd,
                role_states=list(getattr(stage_bundle, 'rigid_role_states', ()) or ()),
                role_removal_bboxes=list(getattr(stage_bundle, 'role_removal_bboxes', ()) or ()),
                movable_translation=np.asarray(stage_translation, dtype=np.float32),
                extra_movable_bbox=getattr(stage_bundle, 'extra_movable_bbox', None),
                extra_parts=list(extra_parts or ()),
                debug_hook=debug_hook,
            )

        def _finalize_wo_rpc_component_scene(
            frame_idx: int,
            *,
            stage_name: str,
            source_kind: str,
            reference: np.ndarray,
            source_observation_scene: np.ndarray,
            rigid_frame_states,
            route2_meta: dict[str, Any] | None = None,
        ):
            return scene_controller_runtime.finalize_component_scene(
                frame_idx,
                stage_name=stage_name,
                source_kind=source_kind,
                scene=source_observation_scene,
                reference=source_observation_scene,
                rigid_frame_states=rigid_frame_states,
                articulated_geometry_states=(),
                source_observation_scene=source_observation_scene,
                meta=_wo_rpc_route2_meta(route2_meta),
            )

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
                source_observation_scene = scene_ops.prepare_source_pcd_for_output_frame(frame_idx)
                return _finalize_wo_rpc_component_scene(
                    frame_idx,
                    stage_name='robot-only',
                    source_kind='source_observation_without_rpc',
                    reference=source_observation_scene,
                    source_observation_scene=source_observation_scene,
                    rigid_frame_states=(),
                    route2_meta={
                        'robot_frame_state_count': int(len(robot_states)),
                        'route2_excludes_source_remainder': False,
                        'wo_rpc_component': 'robot_only',
                    },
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

            if wo_rpc_ablation_enabled:
                source_observation_scene = _source_scene_for_component(
                    frame_idx=frame_idx,
                    reference=reference,
                    rigid_frame_states=[*list(target_frame_states), *list(object_frame_states)],
                    movable_translation=np.zeros((3,), dtype=np.float32),
                    role_removal_bboxes=None,
                    extra_movable_bbox=None,
                    debug_hook=target_debugger.make_stage_debug_hook('target-robot-new-space-wo-rpc', frame_idx),
                )
                if target_robot_new_space_route2_meta is None:
                    target_robot_new_space_route2_meta = {}
                target_robot_new_space_route2_meta.update({
                    'active_robot_articulated_input_count': 0,
                    'inactive_robot_articulated_input_count': 0,
                    'wo_rpc_component': 'target_robot_new_space',
                    'route2_excludes_source_remainder': False,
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
                return _finalize_wo_rpc_component_scene(
                    frame_idx,
                    stage_name='target-robot-new-space',
                    source_kind='source_observation_without_rpc',
                    reference=source_observation_scene,
                    source_observation_scene=source_observation_scene,
                    rigid_frame_states=[*list(target_frame_states), *list(object_frame_states)],
                    route2_meta=target_robot_new_space_route2_meta,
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
            pcd_tar, pcd_obj_robot = self.ops.pcd_divide(source_pcd, [tar_bbox])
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
                route2_source_observation_builder=(
                    None
                    if not wo_rpc_ablation_enabled
                    else lambda frame_idx, stage_name, source_pcd, stage_bundle, stage_translation, debug_hook: _wo_rpc_source_scene_for_stage(
                        frame_idx=frame_idx,
                        source_pcd=source_pcd,
                        stage_bundle=stage_bundle,
                        stage_translation=stage_translation,
                        extra_parts=[],
                        debug_hook=debug_hook,
                    )
                ),
                route2_articulated_geometry_states_builder=(None if not wo_rpc_ablation_enabled else lambda **_kwargs: ()),
                route2_source_kind=('source_observation_without_rpc' if wo_rpc_ablation_enabled else None),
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
                target_only_translation_builder=lambda: trajectory_edit.compute_trans_sofar(new_end_pose_xyz, source_demo, frame_idx, ee_sl),
            )
            if shortcut_scene is not None:
                return shortcut_scene
            trans_offset = trajectory_edit.compute_trans_sofar(new_end_pose_xyz, source_demo, frame_idx, ee_sl)
            prepared = scene_edit.prepare_source_pcd(self.ctx, source_demo["point_cloud"][frame_idx], frame_idx) if (debug_enabled or route2_output_contract_enabled) else None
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
                source_pcd = prepared if prepared is not None else scene_edit.prepare_source_pcd(self.ctx, source_demo["point_cloud"][frame_idx], frame_idx)
                pcd_obj, _pcd_tar_removed, _pcd_robot = self.ops.pcd_divide(source_pcd, [obj_bbox, tar_bbox])
                pcd_obj = self.ops.pcd_translate(pcd_obj, np.zeros((3,), dtype=np.float32))
                extra_parts.append(pcd_obj)

            robot_states = _robot_frame_states_for_frame(frame_idx, new_end_pose_xyz)
            scene = _compose_stage_scene_with_runtime(
                frame_idx,
                stage_name='motion1',
                source_pcd=source_demo["point_cloud"][frame_idx],
                robot_states=robot_states,
                stage_bundle=stage_bundle,
                stage_translation=trans_offset,
                base_scene_builder=lambda: scene_edit.build_object_target_robot_scene(
                    self.ctx,
                    source_demo["point_cloud"][frame_idx],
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
                route2_source_observation_scene=(
                    None
                    if not wo_rpc_ablation_enabled
                    else _wo_rpc_source_scene_for_stage(
                        frame_idx=frame_idx,
                        source_pcd=source_demo["point_cloud"][frame_idx],
                        stage_bundle=stage_bundle,
                        stage_translation=trans_offset,
                        extra_parts=extra_parts,
                        debug_hook=target_debugger.make_stage_debug_hook('motion1', frame_idx),
                    )
                ),
                route2_articulated_geometry_states=(None if not wo_rpc_ablation_enabled else ()),
                route2_source_kind=('source_observation_without_rpc' if wo_rpc_ablation_enabled else None),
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
            trans_sofar_at_grasp_frame = trajectory_edit.compute_trans_sofar(skill1_end_pose_xyz, source_demo, frame_idx, ee_sl)
            shortcut_scene = _maybe_build_debug_shortcut_scene(
                frame_idx,
                skill1_end_pose_xyz,
                target_only_translation_builder=lambda: trans_sofar_at_grasp_frame,
            )
            if shortcut_scene is not None:
                return shortcut_scene
            source_pcd = scene_edit.prepare_source_pcd(self.ctx, source_demo["point_cloud"][frame_idx], frame_idx)
            # 这里直接复用 controller 产出的单一 stage bundle，
            # 并把 bundle 统计写进调试/验收元信息，方便继续压薄主链。
            return _build_translated_target_stage_scene(
                frame_idx=frame_idx,
                stage_name='skill1',
                stage_end_pose_xyz=np.asarray(skill1_end_pose_xyz, dtype=np.float32),
                prepared_source_pcd=source_pcd,
                source_scene_reference=source_demo["point_cloud"][frame_idx],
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
        }

        def _finalize_output_pointcloud(frame_idx: int, scene: np.ndarray) -> np.ndarray:
            finalized, finalize_metrics = scene_controller_runtime.finalize_output_pointcloud(
                frame_idx,
                scene,
                output_contract=pointcloud_output_contract,
                target_n=self.config.point_cloud_target_count,
                canonical_sampling_mode=self.config.pointcloud_canonical_sampling_mode,
            )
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
                ):
                    metric_value = finalize_metrics.get(metric_key, None)
                    if metric_value is not None:
                        canonical_pointcloud_stats[stats_key].append(int(metric_value))
                if 'route2_rpc_articulated_robot_removed' in finalize_metrics:
                    canonical_pointcloud_stats['route2_rpc_articulated_robot_removed_flags'].append(bool(finalize_metrics.get('route2_rpc_articulated_robot_removed', False)))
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
                target_only_translation_builder=lambda: trajectory_edit.compute_trans_sofar(new_end_pose_xyz, source_demo, frame_idx, ee_sl),
            )
            if shortcut_scene is not None:
                return shortcut_scene
            trans_offset = trajectory_edit.compute_trans_sofar(new_end_pose_xyz, source_demo, frame_idx, ee_sl)
            source_pcd = scene_edit.prepare_source_pcd(self.ctx, source_demo["point_cloud"][frame_idx], frame_idx)
            return _build_translated_target_stage_scene(
                frame_idx=frame_idx,
                stage_name='motion2',
                stage_end_pose_xyz=np.asarray(new_end_pose_xyz, dtype=np.float32),
                prepared_source_pcd=source_pcd,
                source_scene_reference=source_demo["point_cloud"][frame_idx],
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
            source_pcd = _prepare_source_pcd_for_output_frame(frame_idx)
            stage_translation = _compute_trans_sofar_for_output_frame(stage_end_pose_xyz, frame_idx)
            return _build_translated_target_stage_scene(
                frame_idx=frame_idx,
                stage_name=stage_name,
                stage_end_pose_xyz=stage_end_pose_xyz,
                prepared_source_pcd=source_pcd,
                source_scene_reference=_source_point_cloud_for_output_frame(frame_idx),
                stage_translation=stage_translation,
                compose_translation=stage_translation if dynamic_runtime_bundle is not None else trans_sofar_at_skill2_start,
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
                if replay_all_source_ee:
                    traj_end_poses.append(_source_end_pose_frame_for_output_frame(current_frame, new_end_pose_xyz))
                else:
                    trajectory_edit.append_end_pose_frame(
                        traj_end_poses,
                        _source_end_pose_row_for_output_frame(current_frame),
                        ee_sl,
                        new_end_pose_xyz,
                    )
                scene = scene_builder(current_frame, new_end_pose_xyz)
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
                    scene = _replay_scene_builder(current_frame, new_end_pose_xyz)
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

        def _build_episode_meta() -> dict:
            motion_plan_screening = task_orchestration_motion_plan_acceptance.build_motion_plan_screening_summary(
                self.ctx,
                dynamic_runtime_bundle,
            )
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
                "pure_demogen_generation": bool(pure_demogen_generation),
                "geometry_enhancement_enabled": bool(geometry_enhancement_enabled),
                "dynamic_enhancement_enabled": bool(dynamic_runtime_bundle is not None),
                "dynamic_seed_request_slot": int(request_slot),
                "dynamic_seed_retry_idx": int(seed_retry_idx),
                "dynamic_follow_cycle_count": int(dynamic_runtime_bundle.get('follow_cycle_count', 0)) if dynamic_runtime_bundle is not None else 0,
                "dynamic_mesh_enhancement_required": bool(dynamic_mesh_enhancement_required),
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
                "enable_visibility_clipping": bool(getattr(self.ctx, 'enable_visibility_clipping', False)),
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
                "ablation_variant": str(ablation_variant),
                "rpc_enabled": bool(rpc_enabled),
                "robot_pointcloud_source": str(robot_pointcloud_source),
                "wo_rpc_ablation_enabled": bool(wo_rpc_ablation_enabled),
                "route2_rigid_geometry_state_counts": [int(v) for v in canonical_pointcloud_stats['route2_rigid_geometry_state_counts']],
                "route2_articulated_geometry_state_counts": [int(v) for v in canonical_pointcloud_stats['route2_articulated_geometry_state_counts']],
                "route2_articulated_geometry_state_count_min": None if len(canonical_pointcloud_stats['route2_articulated_geometry_state_counts']) == 0 else int(min(canonical_pointcloud_stats['route2_articulated_geometry_state_counts'])),
                "route2_articulated_geometry_state_count_max": None if len(canonical_pointcloud_stats['route2_articulated_geometry_state_counts']) == 0 else int(max(canonical_pointcloud_stats['route2_articulated_geometry_state_counts'])),
                "route2_rigid_role_counts": [int(v) for v in canonical_pointcloud_stats['route2_rigid_role_counts']],
                "route2_articulated_role_counts": [int(v) for v in canonical_pointcloud_stats['route2_articulated_role_counts']],
                "route2_renderable_scene_primitive_counts": [int(v) for v in canonical_pointcloud_stats['route2_renderable_scene_primitive_counts']],
                "route2_source_observation_point_counts": [int(v) for v in canonical_pointcloud_stats['route2_source_observation_point_counts']],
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
                    and str(ablation_variant) == 'wo_rpc'
                    and (not bool(rpc_enabled))
                    and str(robot_pointcloud_source) == 'source_observation_without_rpc'
                    and 'wo_rpc' in set(str(v) for v in canonical_pointcloud_stats['route2_ablation_variants'])
                    and 'source_observation_without_rpc' in set(str(v) for v in canonical_pointcloud_stats['route2_robot_pointcloud_sources'])
                    and len(canonical_pointcloud_stats['route2_articulated_geometry_state_counts']) > 0
                    and max(canonical_pointcloud_stats['route2_articulated_geometry_state_counts']) == 0
                    and len(canonical_pointcloud_stats['route2_source_observation_point_counts']) > 0
                    and min(canonical_pointcloud_stats['route2_source_observation_point_counts']) > 0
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
                        "sampling_mode_override": str(getattr(self.ctx, 'geometry_enhancement_target_keyframe_sampling_mode', '') or '').strip().lower() or 'full_surface',
                        "source_bbox": None if extra_static_scene_bboxes.get(str(role), None) is None else np.asarray(extra_static_scene_bboxes[str(role)], dtype=np.float32).tolist(),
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
                    "sampling_mode_override": str(getattr(self.ctx, 'geometry_enhancement_object_keyframe_sampling_mode', '') or '').strip().lower() or 'full_surface',
                    "object_attach_start_frame": int(object_attach_start_frame),
                    "attachment_pose7_exported": bool(object_attachment_pose7 is not None),
                    "attachment_rotation_summary": dict(object_attachment_rotation_summary or {}),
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
                    "sampling_mode_override": str(getattr(self.ctx, 'geometry_enhancement_target_keyframe_sampling_mode', '') or '').strip().lower() or 'full_surface',
                    "source_bbox": None if extra_static_scene_bboxes.get('conveyer_belt', None) is None else np.asarray(extra_static_scene_bboxes['conveyer_belt'], dtype=np.float32).tolist(),
                },
                "target_dynamic_role_edit": None if target_dynamic_edit_result is None else {
                    "report": target_dynamic_edit_result.report.to_dict(),
                    "frame_state_count": int(len(target_dynamic_edit_result.frame_states)),
                    "canonical_model_cache_hit": bool(target_dynamic_model_cache_hit),
                    "sampling_mode_override": str(getattr(self.ctx, 'geometry_enhancement_target_keyframe_sampling_mode', '') or '').strip().lower() or 'full_surface',
                    "target_dynamic_pivot_meta": dict(target_dynamic_pivot_meta),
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
                        "reference_motion_law": "CycleManip BBHD eval adapter tabletop motion",
                    },
                    "follow_edit": dynamic_runtime_bundle['trajectory_result'].debug_series(),
                    "follow_reference_offset_xy": None if dynamic_runtime_bundle.get('follow_reference_offset_xy', None) is None else np.asarray(dynamic_runtime_bundle['follow_reference_offset_xy'], dtype=np.float32).tolist(),
                    "follow_ee_target_world_xyz": None if dynamic_runtime_bundle.get('follow_ee_target_world_schedule', None) is None else np.asarray(dynamic_runtime_bundle['follow_ee_target_world_schedule'], dtype=np.float32).tolist(),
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


def bbhl_loop1_augment(ctx, n_demos, render_video=False, gen_mode='random'):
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

    adapter = BBHLLoop1TaskAdapter(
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


# 兼容旧 orchestration 命名，但在这个副本里全部指向 loop1 专属 adapter / augment。
TaskOrchestrationTaskAdapter = BBHLLoop1TaskAdapter
TaskOrchestrationSceneBuildConfig = TaskOrchestrationSceneBuildConfig
TaskOrchestrationSceneBuildOps = TaskOrchestrationSceneBuildOps
task_orchestration_augment = bbhl_loop1_augment
BBHLLoop1SceneBuildConfig = TaskOrchestrationSceneBuildConfig
BBHLLoop1SceneBuildOps = TaskOrchestrationSceneBuildOps
TwoStageTaskAdapter = BBHLLoop1TaskAdapter
TwoStageSceneBuildConfig = TaskOrchestrationSceneBuildConfig
TwoStageSceneBuildOps = TaskOrchestrationSceneBuildOps
two_stage_augment = bbhl_loop1_augment
_build_two_stage_request = _build_task_orchestration_request
_build_two_stage_request_batch = _build_task_orchestration_request_batch
_build_random_two_stage_request_batch = _build_random_task_orchestration_request_batch
_resample_two_stage_request = _resample_task_orchestration_request

__all__ = [
    'BuildEpisodeDraftProfiler',
    'BBHLLoop1SceneBuildConfig',
    'BBHLLoop1SceneBuildOps',
    'BBHLLoop1TaskAdapter',
    'bbhl_loop1_augment',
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
