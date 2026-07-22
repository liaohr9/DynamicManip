"""Task-orchestration runtime configuration helpers.

该模块只解释 ctx / source / adapter config，产出 task-orchestration runtime config；
不生成轨迹，不构建 scene，也不触碰对象状态。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import numpy as np


BBHL_DYNAMIC_ENTRYPOINTS = {
    'beat_block_hammer_dynamic',
    'beat-block-hammer-dynamic',
    'bbhl_dynamic',
    'beat_block_hammer_loop1_acceptance',
    'bbhl_loop1_acceptance',
    'bbhl-loop1-acceptance',
    'beat_block_hammer_loop1',
}

BBHL_BASE_ENTRYPOINTS = {
    'beat_block_hammer',
    'beat-block-hammer',
    'bbhl',
}


@dataclass(frozen=True)
class TaskOrchestrationRuntimeConfig:
    resolved_active_arm: str
    ee_sl: slice
    debug_enabled: bool
    task_entrypoint: str
    task_is_bbhl: bool
    task_is_bbhl_dynamic: bool
    geometry_enhancement_enabled: bool
    geometry_enhancement_strict: bool
    dynamic_enhancement_enabled: bool
    dynamic_target_probe_skip_mesh: bool
    dynamic_target_only_moving: bool
    dynamic_mesh_enhancement_required: bool
    robot_static_target_translation: np.ndarray
    target_temporal_static_only: bool
    object_temporal_modeled_only: bool
    robot_articulated_active_arm_only: bool
    object_modeled_motion1_only: bool
    object_modeled_stage_scope: str
    target_only_debug_pointcloud: bool
    target_only_debug_include_remainder: bool
    robot_only_debug_pointcloud: bool
    target_robot_new_space_debug_pointcloud: bool
    pure_demogen_generation: bool


def env_flag_enabled(name: str) -> bool:
    return str(os.getenv(name, '')).strip().lower() in {'1', 'true', 'yes', 'on'}


def is_bbhd_realworld_dynamic_task(ctx, task_entrypoint: str) -> bool:
    normalized_entrypoint = str(task_entrypoint or '').strip().lower()
    if normalized_entrypoint not in BBHL_DYNAMIC_ENTRYPOINTS:
        return False
    source_name = str(getattr(ctx, 'source_name', '') or '').strip().lower()
    return 'realworld' in source_name


def is_bbhd_realworld_dynamic_acceptance_source(ctx) -> bool:
    source_name = str(getattr(ctx, 'source_name', '') or '').strip().lower()
    return source_name in {
        'beat_block_hammer_realworld_dynamic_motion_plan',
        'beat_block_hammer_realworld_conveyor_pick_dynamic',
        'bbhd_realworld',
    }


def is_cbpp_realworld_conveyor_pick_source(ctx) -> bool:
    source_name = str(getattr(ctx, 'source_name', '') or '').strip().lower()
    return source_name == 'cbpp_realworld_conveyor_pick'


def is_cbpp_realworld_conveyor_pick_task(ctx, task_entrypoint: str) -> bool:
    normalized_entrypoint = str(task_entrypoint or '').strip().lower()
    if normalized_entrypoint not in BBHL_BASE_ENTRYPOINTS:
        return False
    return is_cbpp_realworld_conveyor_pick_source(ctx)


def is_cbpp_realworld_conveyor_pick_replay_enabled(ctx) -> bool:
    if not is_cbpp_realworld_conveyor_pick_source(ctx):
        return False
    return bool(getattr(ctx, 'replay_conveyor_pick_enabled', False))


def build_task_orchestration_runtime_config(ctx, adapter_config, *, parsed_source, source_demo, tar_trans_vec) -> TaskOrchestrationRuntimeConfig:
    resolved_active_arm = str(getattr(parsed_source, 'resolved_active_arm', getattr(ctx, 'active_arm', 'right')) or 'right').lower()
    if resolved_active_arm not in {'left', 'right'}:
        resolved_active_arm = 'right'
    setattr(ctx, '_runtime_active_arm', resolved_active_arm)
    arr_end_pose = np.asarray(source_demo['end_pose'])
    if arr_end_pose.ndim == 2 and arr_end_pose.shape[1] == 7:
        ee_sl = slice(0, 3)
    elif resolved_active_arm == 'left':
        ee_sl = slice(0, 3)
    elif arr_end_pose.ndim == 2 and arr_end_pose.shape[1] >= 10:
        ee_sl = slice(7, 10)
    else:
        ee_sl = adapter_config.ee_xyz_slice

    geometry_enhancement_enabled = bool(getattr(ctx, 'geometry_enhancement_enabled', False))
    geometry_enhancement_strict = bool(getattr(ctx, 'geometry_enhancement_strict', False))
    debug_enabled = env_flag_enabled('DYNAMICAUG_DEBUG_TARGET_FLOW')
    task_entrypoint = str(getattr(ctx, 'task_entrypoint', '') or '').strip().lower()
    task_is_bbhl_dynamic = task_entrypoint in BBHL_DYNAMIC_ENTRYPOINTS
    task_is_bbhl = task_entrypoint in BBHL_BASE_ENTRYPOINTS or task_is_bbhl_dynamic
    task_is_bbhd_realworld_dynamic = is_bbhd_realworld_dynamic_task(ctx, task_entrypoint)
    task_is_cbpp_realworld_conveyor_pick = is_cbpp_realworld_conveyor_pick_task(ctx, task_entrypoint)
    task_is_bbhd_realworld_dynamic_acceptance = bool(
        task_is_bbhd_realworld_dynamic and is_bbhd_realworld_dynamic_acceptance_source(ctx)
    )
    dynamic_enhancement_enabled = bool(
        (not task_is_cbpp_realworld_conveyor_pick)
        and task_is_bbhl
        and (task_is_bbhl_dynamic or bool(getattr(ctx, 'dynamic_enhancement_enabled', False)))
    )
    dynamic_force_static_target = bool(getattr(ctx, 'dynamic_force_static_target', False))
    if dynamic_force_static_target:
        dynamic_enhancement_enabled = False
    dynamic_target_probe_skip_mesh = bool(getattr(ctx, 'dynamic_target_probe_skip_mesh', False))
    dynamic_target_only_moving = bool(getattr(ctx, 'dynamic_target_only_moving', False))
    dynamic_mesh_enhancement_required = bool(getattr(ctx, 'dynamic_mesh_enhancement_required', False))
    robot_static_target_translation = (
        np.zeros((3,), dtype=np.float32)
        if (dynamic_enhancement_enabled or dynamic_target_only_moving)
        else np.asarray(tar_trans_vec, dtype=np.float32)
    )
    target_temporal_static_only = (
        geometry_enhancement_enabled
        and bool(getattr(ctx, 'geometry_enhancement_temporal_static_target_only', False))
        and task_is_bbhl
    )
    object_temporal_modeled_only = (
        geometry_enhancement_enabled
        and bool(getattr(ctx, 'geometry_enhancement_temporal_modeled_object_only', False))
        and task_is_bbhl
    )
    robot_articulated_active_arm_only = (
        geometry_enhancement_enabled
        and bool(getattr(ctx, 'geometry_enhancement_robot_articulated_active_arm_only', False))
        and task_is_bbhl
    )
    object_modeled_motion1_only = bool(getattr(ctx, 'geometry_enhancement_object_modeled_motion1_only', False))
    object_modeled_stage_scope = str(getattr(ctx, 'geometry_enhancement_object_modeled_stage_scope', '') or '').strip().lower()
    target_only_debug_pointcloud = bool(getattr(ctx, 'target_only_debug_pointcloud', False))
    target_only_debug_include_remainder = bool(getattr(ctx, 'target_only_debug_include_remainder', False))
    robot_only_debug_pointcloud = bool(getattr(ctx, 'robot_only_debug_pointcloud', False))
    target_robot_new_space_debug_pointcloud = bool(getattr(ctx, 'target_robot_new_space_debug_pointcloud', False))
    pure_demogen_generation = not any([
        bool(dynamic_enhancement_enabled),
        bool(geometry_enhancement_enabled),
        bool(target_only_debug_pointcloud),
        bool(target_only_debug_include_remainder),
        bool(robot_only_debug_pointcloud),
        bool(target_robot_new_space_debug_pointcloud),
    ])

    if object_modeled_stage_scope in {'all', 'all_stages', 'all-stage', 'full', 'complete'}:
        object_modeled_motion1_only = False
    elif object_modeled_stage_scope in {'motion1', 'motion_1', 'motion-1', 'motion1_only', 'motion1-only'}:
        object_modeled_motion1_only = True

    if target_only_debug_pointcloud:
        object_temporal_modeled_only = False
    if robot_only_debug_pointcloud:
        target_temporal_static_only = False
        object_temporal_modeled_only = False
        target_only_debug_pointcloud = False
        target_only_debug_include_remainder = False
    if target_robot_new_space_debug_pointcloud:
        robot_articulated_active_arm_only = True
        target_temporal_static_only = True
        object_temporal_modeled_only = True
        object_modeled_motion1_only = False
        if not object_modeled_stage_scope:
            object_modeled_stage_scope = 'all_stages'
        target_only_debug_pointcloud = False
        target_only_debug_include_remainder = False
        robot_only_debug_pointcloud = False
    elif task_is_bbhd_realworld_dynamic and (not task_is_bbhd_realworld_dynamic_acceptance):
        robot_only_debug_pointcloud = True
    if dynamic_enhancement_enabled:
        target_temporal_static_only = False
        if dynamic_mesh_enhancement_required and not geometry_enhancement_enabled:
            raise ValueError('dynamic enhancement 当前要求 target/object 先经过 mesh 增强，禁止在未启用 geometry enhancement 时直接进入 dynamic 主链。')
    elif dynamic_force_static_target and geometry_enhancement_enabled and task_is_bbhl:
        target_temporal_static_only = True

    return TaskOrchestrationRuntimeConfig(
        resolved_active_arm=resolved_active_arm,
        ee_sl=ee_sl,
        debug_enabled=bool(debug_enabled),
        task_entrypoint=str(task_entrypoint),
        task_is_bbhl=bool(task_is_bbhl),
        task_is_bbhl_dynamic=bool(task_is_bbhl_dynamic),
        geometry_enhancement_enabled=bool(geometry_enhancement_enabled),
        geometry_enhancement_strict=bool(geometry_enhancement_strict),
        dynamic_enhancement_enabled=bool(dynamic_enhancement_enabled),
        dynamic_target_probe_skip_mesh=bool(dynamic_target_probe_skip_mesh),
        dynamic_target_only_moving=bool(dynamic_target_only_moving),
        dynamic_mesh_enhancement_required=bool(dynamic_mesh_enhancement_required),
        robot_static_target_translation=np.asarray(robot_static_target_translation, dtype=np.float32),
        target_temporal_static_only=bool(target_temporal_static_only),
        object_temporal_modeled_only=bool(object_temporal_modeled_only),
        robot_articulated_active_arm_only=bool(robot_articulated_active_arm_only),
        object_modeled_motion1_only=bool(object_modeled_motion1_only),
        object_modeled_stage_scope=str(object_modeled_stage_scope),
        target_only_debug_pointcloud=bool(target_only_debug_pointcloud),
        target_only_debug_include_remainder=bool(target_only_debug_include_remainder),
        robot_only_debug_pointcloud=bool(robot_only_debug_pointcloud),
        target_robot_new_space_debug_pointcloud=bool(target_robot_new_space_debug_pointcloud),
        pure_demogen_generation=bool(pure_demogen_generation),
    )


TwoStageRuntimeConfig = TaskOrchestrationRuntimeConfig
build_two_stage_runtime_config = build_task_orchestration_runtime_config

__all__ = [
    'TaskOrchestrationRuntimeConfig',
    'build_task_orchestration_runtime_config',
    'TwoStageRuntimeConfig',
    'build_two_stage_runtime_config',
    'env_flag_enabled',
    'is_bbhd_realworld_dynamic_acceptance_source',
    'is_bbhd_realworld_dynamic_task',
    'is_cbpp_realworld_conveyor_pick_replay_enabled',
    'is_cbpp_realworld_conveyor_pick_source',
    'is_cbpp_realworld_conveyor_pick_task',
]
