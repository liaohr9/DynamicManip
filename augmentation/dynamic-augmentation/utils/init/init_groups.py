import os
from pathlib import Path

import numpy as np
from termcolor import cprint

from utils.demo import task_adapter
from utils.demo import robot_loader_helper


WAM_MESH_MAINLINE_ENTRYPOINTS = {
    'whack_a_mole_modular_mesh',
    'whack-a-mole-modular-mesh',
    'wam_modular_mesh',
    'wam-modular-mesh',
    'wam_embodiment_aug_acceptance',
    'wam-embodiment-aug-acceptance',
    'wam_camera_aug_acceptance',
    'wam-camera-aug-acceptance',
    'wipe_table_stain_dynamic',
    'wipe-table-stain-dynamic',
}


def init_data_and_source(ctx, cfg):
    """数据源与基础参数相关初始化。"""
    ctx.data_root = cfg.data_root
    ctx.source_name = cfg.source_name
    try:
        _task_entrypoint = getattr(cfg, 'task_entrypoint', None)
    except Exception:
        _task_entrypoint = None
    ctx.task_entrypoint = None if _task_entrypoint is None or str(_task_entrypoint).strip() == "" else str(_task_entrypoint).strip().lower()
    strict = bool(getattr(cfg, 'strict_config', False))

    # 覆盖输出目录（避免重复运行追加 episode）
    try:
        ctx.overwrite_episodes = bool(getattr(cfg, 'overwrite_episodes', False))
    except Exception:
        ctx.overwrite_episodes = False

    # 可选：允许直接指定源数据路径（HDF5）
    # 避免在缺少预期 HDF5 时触发交互式输入。
    ctx.source_path = None
    try:
        ctx.source_path = getattr(cfg, 'source_path', None)
    except Exception:
        ctx.source_path = None
    if strict:
        if ctx.source_path is None or str(ctx.source_path).strip() == "":
            raise ValueError("strict_config=True 时必须显式提供 source_path。")

    ctx.task_n_object = cfg.task_n_object
    ctx.use_linear_interpolation = cfg.use_linear_interpolation
    ctx.interpolate_step_size = cfg.interpolate_step_size

    try:
        ctx.dynamic_target_probe_skip_mesh = bool(getattr(cfg, 'dynamic_target_probe_skip_mesh', False))
    except Exception:
        ctx.dynamic_target_probe_skip_mesh = False
    try:
        ctx.dynamic_target_only_moving = bool(getattr(cfg, 'dynamic_target_only_moving', False))
    except Exception:
        ctx.dynamic_target_only_moving = False
    try:
        ctx.dynamic_force_static_target = bool(getattr(cfg, 'dynamic_force_static_target', False))
    except Exception:
        ctx.dynamic_force_static_target = False
    try:
        ctx.dynamic_loop_times = max(int(getattr(cfg, 'dynamic_loop_times', 2) or 2), 1)
    except Exception:
        ctx.dynamic_loop_times = 2
    try:
        ctx.ablation_variant = str(getattr(cfg, 'ablation_variant', '') or '').strip().lower()
    except Exception:
        ctx.ablation_variant = ''
    try:
        raw_rpc_enabled = getattr(cfg, 'rpc_enabled', None)
        raw_rpc_enabled_str = str(raw_rpc_enabled).strip().lower() if raw_rpc_enabled is not None else ''
        if raw_rpc_enabled is None or raw_rpc_enabled_str == '':
            ctx.rpc_enabled = None
        elif raw_rpc_enabled_str in {'0', 'false', 'no', 'off'}:
            ctx.rpc_enabled = False
        elif raw_rpc_enabled_str in {'1', 'true', 'yes', 'on'}:
            ctx.rpc_enabled = True
        else:
            ctx.rpc_enabled = bool(raw_rpc_enabled)
    except Exception:
        ctx.rpc_enabled = None
    try:
        ctx.robot_pointcloud_source = str(getattr(cfg, 'robot_pointcloud_source', '') or '').strip().lower()
    except Exception:
        ctx.robot_pointcloud_source = ''
    try:
        raw_follow_hover_height = getattr(cfg, 'dynamic_follow_hover_height', None)
    except Exception:
        raw_follow_hover_height = None
    if raw_follow_hover_height in {None, ''}:
        try:
            raw_follow_hover_height = getattr(cfg, 'dynamic_follow_recover_height', None)
        except Exception:
            raw_follow_hover_height = None
    ctx.dynamic_follow_hover_height = None if raw_follow_hover_height in {None, ''} else float(raw_follow_hover_height)
    # 兼容旧字段名，后续新代码统一读 hover。
    ctx.dynamic_follow_recover_height = ctx.dynamic_follow_hover_height
    try:
        raw_follow_hover_frame_count = getattr(cfg, 'dynamic_follow_hover_frame_count', None)
    except Exception:
        raw_follow_hover_frame_count = None
    if raw_follow_hover_frame_count in {None, ''}:
        try:
            raw_follow_hover_frame_count = getattr(cfg, 'dynamic_follow_recover_frame_count', None)
        except Exception:
            raw_follow_hover_frame_count = None
    ctx.dynamic_follow_hover_frame_count = None if raw_follow_hover_frame_count in {None, ''} else max(int(raw_follow_hover_frame_count), 1)
    # 兼容旧字段名，后续新代码统一读 hover。
    ctx.dynamic_follow_recover_frame_count = ctx.dynamic_follow_hover_frame_count
    try:
        ctx.dynamic_target_schedule_kind = str(getattr(cfg, 'dynamic_target_schedule_kind', '') or '').strip().lower()
    except Exception:
        ctx.dynamic_target_schedule_kind = ''
    try:
        raw_waypoints = getattr(cfg, 'dynamic_target_waypoints', None)
    except Exception:
        raw_waypoints = None
    if raw_waypoints is None:
        ctx.dynamic_target_waypoints = []
    else:
        try:
            ctx.dynamic_target_waypoints = [list(item) for item in list(raw_waypoints)]
        except Exception:
            ctx.dynamic_target_waypoints = []
    try:
        raw_start_frame = getattr(cfg, 'dynamic_target_start_frame', None)
    except Exception:
        raw_start_frame = None
    ctx.dynamic_target_start_frame = None if raw_start_frame in {None, ''} else int(raw_start_frame)
    try:
        raw_end_frame = getattr(cfg, 'dynamic_target_end_frame', None)
    except Exception:
        raw_end_frame = None
    ctx.dynamic_target_end_frame = None if raw_end_frame in {None, ''} else int(raw_end_frame)
    try:
        ctx.dynamic_target_jitter_scale = float(getattr(cfg, 'dynamic_target_jitter_scale', 0.0) or 0.0)
    except Exception:
        ctx.dynamic_target_jitter_scale = 0.0
    try:
        ctx.dynamic_target_seed = int(getattr(cfg, 'dynamic_target_seed', 0) or 0)
    except Exception:
        ctx.dynamic_target_seed = 0
    try:
        seed_strategy = str(getattr(ctx, 'seed_strategy', getattr(cfg, 'seed_strategy', 'random')) or 'random').strip().lower()
    except Exception:
        seed_strategy = 'random'
    if seed_strategy == 'random' and ctx.dynamic_target_seed == 0:
        # 随机模式下给动态 target 一个运行级随机基座，避免不同进程/分片采到完全相同的物块轨迹。
        ctx.dynamic_target_seed = int.from_bytes(os.urandom(4), byteorder='little', signed=False)
    try:
        ctx.dynamic_target_motion_profile = str(getattr(cfg, 'dynamic_target_motion_profile', '') or '').strip().lower()
    except Exception:
        ctx.dynamic_target_motion_profile = ''
    for _name, _default in (
        ('dynamic_target_region_a_x_range', [0.1, 0.45]),
        ('dynamic_target_region_a_y_range', [0.4, 0.5]),
        ('dynamic_target_region_b_x_range', [0.2, 0.45]),
        ('dynamic_target_region_b_y_range', [-0.1, 0.1]),
    ):
        try:
            raw_range = list(getattr(cfg, _name, _default) or _default)
            if len(raw_range) != 2:
                raw_range = list(_default)
            setattr(ctx, _name, [float(raw_range[0]), float(raw_range[1])])
        except Exception:
            setattr(ctx, _name, list(_default))
    try:
        ctx.dynamic_target_initial_hold_frames = max(0, int(getattr(cfg, 'dynamic_target_initial_hold_frames', 0) or 0))
    except Exception:
        ctx.dynamic_target_initial_hold_frames = 0
    try:
        ctx.dynamic_target_ab_mid_alpha = float(getattr(cfg, 'dynamic_target_ab_mid_alpha', 0.5) or 0.5)
    except Exception:
        ctx.dynamic_target_ab_mid_alpha = 0.5
    for _name in ('dynamic_target_first_ab_speed_multiplier_range', 'dynamic_target_ab_speed_multiplier_range', 'dynamic_target_ba_speed_multiplier_range'):
        try:
            raw_range = getattr(cfg, _name, None)
            if raw_range is None or raw_range == '':
                setattr(ctx, _name, None)
            else:
                raw_range = list(raw_range)
                if len(raw_range) != 2:
                    setattr(ctx, _name, None)
                else:
                    setattr(ctx, _name, [float(raw_range[0]), float(raw_range[1])])
        except Exception:
            setattr(ctx, _name, None)
    # BBHD realworld 全局 A/B 轨迹扰动：端点仍由区域采样决定，只把运行时需要的轻量参数挂到 ctx。
    try:
        ctx.dynamic_target_ab_path_jitter_xy_m = max(0.0, float(getattr(cfg, 'dynamic_target_ab_path_jitter_xy_m', 0.0) or 0.0))
    except Exception:
        ctx.dynamic_target_ab_path_jitter_xy_m = 0.0
    try:
        ctx.dynamic_target_ab_path_jitter_smooth_window_frames = max(1, int(getattr(cfg, 'dynamic_target_ab_path_jitter_smooth_window_frames', 1) or 1))
    except Exception:
        ctx.dynamic_target_ab_path_jitter_smooth_window_frames = 1
    for _name in ('dynamic_target_ab_speed_jitter_multiplier_range', 'dynamic_target_ab_turn_pause_frame_range'):
        try:
            raw_range = getattr(cfg, _name, None)
            if raw_range is None or raw_range == '':
                setattr(ctx, _name, None)
            else:
                raw_range = list(raw_range)
                if len(raw_range) != 2:
                    setattr(ctx, _name, None)
                else:
                    setattr(ctx, _name, [float(raw_range[0]), float(raw_range[1])])
        except Exception:
            setattr(ctx, _name, None)
    try:
        ctx.dynamic_target_ab_endpoint_sampling_mode = str(getattr(cfg, 'dynamic_target_ab_endpoint_sampling_mode', 'independent') or 'independent').strip().lower()
    except Exception:
        ctx.dynamic_target_ab_endpoint_sampling_mode = 'independent'
    for _name in ('dynamic_target_ab_delta_x_range', 'dynamic_target_ab_delta_x_left_bias_range', 'dynamic_target_ab_delta_y_range'):
        try:
            raw_range = getattr(cfg, _name, None)
            if raw_range is None or raw_range == '':
                setattr(ctx, _name, None)
            else:
                raw_range = list(raw_range)
                if len(raw_range) != 2:
                    setattr(ctx, _name, None)
                else:
                    setattr(ctx, _name, [float(raw_range[0]), float(raw_range[1])])
        except Exception:
            setattr(ctx, _name, None)
    try:
        ctx.dynamic_target_ab_delta_left_bias_probability = float(getattr(cfg, 'dynamic_target_ab_delta_left_bias_probability', 0.0) or 0.0)
    except Exception:
        ctx.dynamic_target_ab_delta_left_bias_probability = 0.0
    ctx.dynamic_target_ab_delta_left_bias_probability = min(max(float(ctx.dynamic_target_ab_delta_left_bias_probability), 0.0), 1.0)
    try:
        raw_range = getattr(cfg, 'dynamic_follow_reaction_delay_frame_range', None)
        if raw_range is None or raw_range == '':
            ctx.dynamic_follow_reaction_delay_frame_range = None
        else:
            raw_range = list(raw_range)
            if len(raw_range) != 2:
                ctx.dynamic_follow_reaction_delay_frame_range = None
            else:
                ctx.dynamic_follow_reaction_delay_frame_range = [float(raw_range[0]), float(raw_range[1])]
    except Exception:
        ctx.dynamic_follow_reaction_delay_frame_range = None

    try:
        raw_failure_enabled = getattr(cfg, 'dynamic_follow_failure_teaching_v1_enabled', False)
        ctx.dynamic_follow_failure_teaching_v1_enabled = str(raw_failure_enabled).strip().lower() in {'1', 'true', 'yes', 'on'}
    except Exception:
        ctx.dynamic_follow_failure_teaching_v1_enabled = False
    for _name, _default in (
        ('dynamic_follow_failure_post_interact_hold_frame_range', [3, 6]),
        ('dynamic_follow_failure_lag_frame_range', [6, 18]),
    ):
        try:
            raw_range = getattr(cfg, _name, _default)
            if raw_range is None or raw_range == '':
                raw_range = list(_default)
            else:
                raw_range = list(raw_range)
            if len(raw_range) != 2:
                raw_range = list(_default)
            setattr(ctx, _name, [float(raw_range[0]), float(raw_range[1])])
        except Exception:
            setattr(ctx, _name, [float(_default[0]), float(_default[1])])
    try:
        ctx.dynamic_follow_failure_lag_front_ratio = float(getattr(cfg, 'dynamic_follow_failure_lag_front_ratio', 0.5) or 0.5)
    except Exception:
        ctx.dynamic_follow_failure_lag_front_ratio = 0.5
    ctx.dynamic_follow_failure_lag_front_ratio = min(max(float(ctx.dynamic_follow_failure_lag_front_ratio), 0.0), 1.0)

    try:
        raw_guard_enabled = getattr(cfg, 'dynamic_follow_reach_guard_enabled', False)
        ctx.dynamic_follow_reach_guard_enabled = str(raw_guard_enabled).strip().lower() in {'1', 'true', 'yes', 'on'}
    except Exception:
        ctx.dynamic_follow_reach_guard_enabled = False
    for _name, _default in (
        ('dynamic_follow_reach_guard_soft_x_range', [0.051, 0.316]),
        ('dynamic_follow_reach_guard_soft_y_range', [-0.041, 0.409]),
        ('dynamic_follow_reach_guard_soft_z_range', [0.127, 0.362]),
        ('dynamic_follow_reach_guard_hard_x_range', [0.05, 0.35]),
        ('dynamic_follow_reach_guard_hard_y_range', [-0.06, 0.43]),
        ('dynamic_follow_reach_guard_hard_z_range', [0.12, 0.40]),
    ):
        try:
            raw_range = getattr(cfg, _name, _default)
            if raw_range is None or raw_range == '':
                raw_range = list(_default)
            else:
                raw_range = list(raw_range)
            if len(raw_range) != 2:
                raw_range = list(_default)
            setattr(ctx, _name, [float(raw_range[0]), float(raw_range[1])])
        except Exception:
            setattr(ctx, _name, [float(_default[0]), float(_default[1])])
    for _name, _default in (
        ('dynamic_follow_reach_guard_highx_threshold', 0.24),
        ('dynamic_follow_reach_guard_highx_y_cap', 0.355),
        ('dynamic_follow_near_limit_target_y_margin', 0.03),
        ('dynamic_follow_near_limit_endpose_y_margin', 0.015),
        ('dynamic_follow_near_limit_joint_delta_threshold', 0.09),
        ('dynamic_follow_near_limit_step_scale', 0.6),
    ):
        try:
            setattr(ctx, _name, float(getattr(cfg, _name, _default) or _default))
        except Exception:
            setattr(ctx, _name, float(_default))
    try:
        ctx.dynamic_follow_near_limit_persist_frames = max(1, int(getattr(cfg, 'dynamic_follow_near_limit_persist_frames', 2) or 2))
    except Exception:
        ctx.dynamic_follow_near_limit_persist_frames = 2

    try:
        ctx.dynamic_interact_strike_align_mode = str(getattr(cfg, 'dynamic_interact_strike_align_mode', '') or '').strip().lower()
    except Exception:
        ctx.dynamic_interact_strike_align_mode = ''
    try:
        ctx.dynamic_interact_hit_frame_mode = str(getattr(cfg, 'dynamic_interact_hit_frame_mode', 'min_ee_z') or 'min_ee_z').strip().lower()
    except Exception:
        ctx.dynamic_interact_hit_frame_mode = 'min_ee_z'
    try:
        raw_bias = getattr(cfg, 'dynamic_interact_strike_xy_bias', [0.0, 0.0])
        raw_bias = [0.0, 0.0] if raw_bias is None or raw_bias == '' else list(raw_bias)
        ctx.dynamic_interact_strike_xy_bias = [float(raw_bias[0]), float(raw_bias[1])] if len(raw_bias) >= 2 else [0.0, 0.0]
    except Exception:
        ctx.dynamic_interact_strike_xy_bias = [0.0, 0.0]
    try:
        raw_enabled = getattr(cfg, 'dynamic_interact_aplus_yaw_patch_enabled', False)
        ctx.dynamic_interact_aplus_yaw_patch_enabled = str(raw_enabled).strip().lower() in {'1', 'true', 'yes', 'on'}
    except Exception:
        ctx.dynamic_interact_aplus_yaw_patch_enabled = False
    try:
        ctx.dynamic_interact_aplus_yaw_patch_region = str(getattr(cfg, 'dynamic_interact_aplus_yaw_patch_region', 'a_plus') or 'a_plus').strip().lower()
    except Exception:
        ctx.dynamic_interact_aplus_yaw_patch_region = 'a_plus'
    try:
        ctx.dynamic_interact_aplus_yaw_patch_reference_frame = int(getattr(cfg, 'dynamic_interact_aplus_yaw_patch_reference_frame', 168) or 168)
    except Exception:
        ctx.dynamic_interact_aplus_yaw_patch_reference_frame = 168
    try:
        raw_apply_follow = getattr(cfg, 'dynamic_interact_aplus_yaw_patch_apply_follow', True)
        ctx.dynamic_interact_aplus_yaw_patch_apply_follow = str(raw_apply_follow).strip().lower() not in {'0', 'false', 'no', 'off'}
    except Exception:
        ctx.dynamic_interact_aplus_yaw_patch_apply_follow = True
    try:
        raw_apply_interact = getattr(cfg, 'dynamic_interact_aplus_yaw_patch_apply_interact', True)
        ctx.dynamic_interact_aplus_yaw_patch_apply_interact = str(raw_apply_interact).strip().lower() not in {'0', 'false', 'no', 'off'}
    except Exception:
        ctx.dynamic_interact_aplus_yaw_patch_apply_interact = True

    try:
        ctx.replay_conveyor_pick_enabled = bool(getattr(cfg, 'replay_conveyor_pick_enabled', False))
    except Exception:
        ctx.replay_conveyor_pick_enabled = False
    for _name, _default in (
        ('replay_conveyor_pick_recover1_frame', 55),
        ('replay_conveyor_pick_interact1_start', 83),
        ('replay_conveyor_pick_interact1_end', 126),
        ('replay_conveyor_pick_recover2_frame', 180),
        ('replay_conveyor_pick_interact2_start', 181),
        ('replay_conveyor_pick_interact2_end', 256),
        ('replay_conveyor_pick_attach_switch_chain1_index', 59),
        ('replay_conveyor_pick_release_switch_interact2_index', 2),
    ):
        try:
            setattr(ctx, _name, int(getattr(cfg, _name, _default) or _default))
        except Exception:
            setattr(ctx, _name, int(_default))
    for _name, _default in (
        ('replay_conveyor_pick_pregrasp_x_min', 0.1),
        ('replay_conveyor_pick_pregrasp_x_max', 0.15),
        ('replay_conveyor_pick_pregrasp_y_min', -5.0),
        ('replay_conveyor_pick_pregrasp_y_max', 0.0),
        ('replay_conveyor_pick_pregrasp_bottom_center_z', 0.073),
        ('replay_conveyor_pick_pregrasp_speed_min_cm_per_frame', 0.3),
        ('replay_conveyor_pick_pregrasp_speed_max_cm_per_frame', 0.32),
        ('replay_conveyor_pick_source_static_ref_y', 0.25),
        ('replay_conveyor_pick_postrelease_gravity', 9.8),
        ('replay_conveyor_pick_postrelease_table_z_cm', 2.5),
        ('replay_conveyor_pick_recover_bridge_frame_count', 3),
        ('replay_conveyor_pick_recover_bridge_frame_count_min', 3),
        ('replay_conveyor_pick_recover_bridge_frame_count_max', 3),
        ('replay_conveyor_pick_recover1_bridge_frame_count_min', 3),
        ('replay_conveyor_pick_recover1_bridge_frame_count_max', 3),
        ('replay_conveyor_pick_recover2_bridge_frame_count_min', 3),
        ('replay_conveyor_pick_recover2_bridge_frame_count_max', 3),
    ):
        try:
            setattr(ctx, _name, float(getattr(cfg, _name, _default) or _default))
        except Exception:
            setattr(ctx, _name, float(_default))
    try:
        ctx.replay_conveyor_pick_postrelease_strict_static = bool(getattr(cfg, 'replay_conveyor_pick_postrelease_strict_static', True))
    except Exception:
        ctx.replay_conveyor_pick_postrelease_strict_static = True

    ctx.use_manual_parsing_frames = cfg.use_manual_parsing_frames
    ctx.parsing_frames = cfg.parsing_frames
    try:
        ctx.source_stage_annotations = getattr(cfg, 'source_stage_annotations', None)
    except Exception:
        ctx.source_stage_annotations = None
    ctx.mask_names = {
        str(role): str(mask_name)
        for role, mask_name in dict(cfg.mask_names).items()
    }
    try:
        extra_static_scene_roles = getattr(cfg, 'extra_static_scene_roles', None)
    except Exception:
        extra_static_scene_roles = None
    if extra_static_scene_roles is None:
        ctx.extra_static_scene_roles = []
    else:
        ctx.extra_static_scene_roles = [
            str(role)
            for role in list(extra_static_scene_roles)
            if role is not None and str(role).strip() != ''
        ]

    if ctx.task_entrypoint in WAM_MESH_MAINLINE_ENTRYPOINTS:
        try:
            ctx.source_keyframes = getattr(cfg, 'source_keyframes', None)
        except Exception:
            ctx.source_keyframes = None
        try:
            ctx.modular_timing = getattr(cfg, 'modular_timing', None)
        except Exception:
            ctx.modular_timing = None


def init_masks_visibility_and_pcd(ctx, cfg):
    """mask、可见性裁剪与点云采样相关初始化。"""
    strict = bool(getattr(cfg, 'strict_config', False))
    # 可选：SAM mask 对应的相机（例如 'head_camera'）。
    # 未设置时依次回退到 visibility_camera / video_camera / 'head_camera'。
    try:
        ctx.mask_camera = getattr(cfg, 'mask_camera', None)
    except Exception:
        ctx.mask_camera = None
    if strict and (ctx.mask_camera is None or str(ctx.mask_camera).strip() == ""):
        raise ValueError("strict_config=True 时必须显式提供 mask_camera。")
    if ctx.mask_camera is None or str(ctx.mask_camera).strip() == "":
        ctx.mask_camera = 'head_camera'

    # 将 SAM mask 膨胀 N 像素（只在过滤时生效，不会修改 mask 文件）。
    # 简化：一个整数同时作用于当前 preset 已声明的全部 mask 角色。
    md = getattr(cfg, 'mask_dilate_px', 0)
    try:
        v = int(md) if md is not None else 0
    except Exception:
        v = 0
    mask_roles = list(dict(getattr(ctx, 'mask_names', {}) or {}).keys())
    if len(mask_roles) == 0:
        mask_roles = ['object', 'target']
    ctx.mask_dilate_px = {str(role): v for role in mask_roles}

    # 已加载的 SAM mask 缓存：key=(mask_demo_idx, 'object'/'target') -> bool mask
    ctx._sam_mask_cache = {}

    # 可选：将可见的左臂/夹爪点云分离并保持静止。
    # 适用于单臂数据集且另一只手臂在相机中可见的场景。
    # 默认关闭以保持历史行为。
    try:
        ctx.arm_split_enabled = bool(getattr(cfg, 'arm_split_enabled', False))
    except Exception:
        ctx.arm_split_enabled = False
    try:
        ctx.arm_split_axis = str(getattr(cfg, 'arm_split_axis', 'x')).lower()
    except Exception:
        ctx.arm_split_axis = 'x'
    try:
        ctx.arm_split_value = float(getattr(cfg, 'arm_split_value', -0.05))
    except Exception:
        ctx.arm_split_value = -0.05
    try:
        # 若为 True：left_mask = coord < split_value；否则 left_mask = coord > split_value
        ctx.arm_split_left_is_less = bool(getattr(cfg, 'arm_split_left_is_less', True))
    except Exception:
        ctx.arm_split_left_is_less = True

    # mask 索引映射（支持 per-demo 映射）
    try:
        ctx.mask_demo_idx_offset = int(getattr(cfg, 'mask_demo_idx_offset', 0) or 0)
    except Exception:
        ctx.mask_demo_idx_offset = 0
    try:
        _ids = getattr(cfg, 'mask_demo_ids', None)
    except Exception:
        _ids = None
    if _ids is None or (isinstance(_ids, (list, tuple)) and len(_ids) == 0):
        ctx.mask_demo_ids = None
    else:
        try:
            parsed_ids = []
            for x in list(_ids):
                try:
                    parsed_ids.append(int(x))
                except Exception:
                    parsed_ids.append(str(x))
            ctx.mask_demo_ids = parsed_ids
        except Exception:
            ctx.mask_demo_ids = None

    try:
        _mask_root = getattr(cfg, 'mask_root', None)
    except Exception:
        _mask_root = None
    ctx.mask_root = None if _mask_root is None or str(_mask_root).strip() == '' else str(_mask_root)

    # 可见性裁剪设置（允许通过 hydra/config 显式覆盖）
    try:
        _clip_enabled = getattr(cfg, 'enable_visibility_clipping', None)
    except Exception:
        _clip_enabled = None
    if strict and _clip_enabled is None:
        raise ValueError("strict_config=True 时必须显式提供 enable_visibility_clipping。")
    ctx.enable_visibility_clipping = True if _clip_enabled is None else bool(_clip_enabled)
    ctx.visibility_camera = getattr(cfg, 'visibility_camera', 'head_camera')

    # 点云采样策略（简化默认值）
    try:
        ctx.pcd_sampling = getattr(cfg, 'pcd_sampling', None)
    except Exception:
        ctx.pcd_sampling = None
    if strict and (ctx.pcd_sampling is None or str(ctx.pcd_sampling).strip() == ""):
        raise ValueError("strict_config=True 时必须显式提供 pcd_sampling。")
    if ctx.pcd_sampling is None or str(ctx.pcd_sampling).strip() == "":
        ctx.pcd_sampling = 'fps'

    try:
        ctx.pcd_fps_use_cuda = bool(getattr(cfg, 'pcd_fps_use_cuda', False))
    except Exception:
        ctx.pcd_fps_use_cuda = False
    try:
        ctx.pcd_fps_random_start = bool(getattr(cfg, 'pcd_fps_random_start', True))
    except Exception:
        ctx.pcd_fps_random_start = True
    if strict:
        if getattr(cfg, 'pcd_fps_use_cuda', None) is None:
            raise ValueError("strict_config=True 时必须显式提供 pcd_fps_use_cuda。")
        if getattr(cfg, 'pcd_fps_random_start', None) is None:
            raise ValueError("strict_config=True 时必须显式提供 pcd_fps_random_start。")

    try:
        ctx.require_cuda_fps = bool(getattr(cfg, 'require_cuda_fps', False))
    except Exception:
        ctx.require_cuda_fps = False
    if bool(ctx.require_cuda_fps):
        if str(ctx.pcd_sampling).strip().lower() != 'fps':
            raise ValueError("require_cuda_fps=true 但当前 pcd_sampling 不是 fps。")
        if not bool(ctx.pcd_fps_use_cuda):
            raise ValueError("require_cuda_fps=true 但当前 pcd_fps_use_cuda=false。")
        try:
            import torch
        except Exception as exc:
            raise RuntimeError("当前路径要求 CUDA FPS，但无法导入 torch。") from exc
        if not torch.cuda.is_available():
            raise RuntimeError("当前路径要求 CUDA FPS，但 torch.cuda.is_available() 为 false。")
        cprint("[INFO] pcd FPS backend locked to CUDA for this run.", 'cyan')

    # 最终训练输出的点云契约：
    # - canonical_observation: 对齐 source/rollout camera-visible observation contract
    # - debug_fuller_pointcloud: 保留当前 fuller/debug 可视化效果
    try:
        _output_contract = getattr(cfg, 'pointcloud_output_contract', None)
    except Exception:
        _output_contract = None
    if _output_contract is None or str(_output_contract).strip() == '':
        _output_contract = task_adapter.ROUTE1_POINTCLOUD_OUTPUT_CONTRACT
    ctx.pointcloud_output_contract = task_adapter.normalize_pointcloud_output_contract(_output_contract)
    if str(getattr(cfg, 'task_entrypoint', '') or '').strip() == 'beat_block_hammer_dynamic':
        # 主验收仍冻结 route2；viewer/debug 路线显式允许完整表面点云，避免进入相机观测 finalizer。
        allowed_dynamic_contracts = {
            task_adapter.ROUTE2_POINTCLOUD_OUTPUT_CONTRACT,
            task_adapter.DEBUG_POINTCLOUD_OUTPUT_CONTRACT,
        }
        if ctx.pointcloud_output_contract not in allowed_dynamic_contracts:
            raise ValueError(
                "beat_block_hammer_dynamic 当前主验收冻结为 pointcloud_output_contract='geometry_state_camera_observation'；"
                "viewer/debug 完整表面路线仅允许 'debug_fuller_pointcloud'；"
                f"不接受 {ctx.pointcloud_output_contract!r}。"
            )

    # canonical 最终观测采样模式：当前优先复用更严格的 visible-surface sampler。
    try:
        _canonical_sampling_mode = getattr(cfg, 'pointcloud_canonical_sampling_mode', None)
    except Exception:
        _canonical_sampling_mode = None
    if _canonical_sampling_mode is None or str(_canonical_sampling_mode).strip() == '':
        _canonical_sampling_mode = 'camera_position'
    ctx.pointcloud_canonical_sampling_mode = str(_canonical_sampling_mode).strip().lower()
    if ctx.pointcloud_output_contract in {
        task_adapter.ROUTE1_POINTCLOUD_OUTPUT_CONTRACT,
        task_adapter.ROUTE2_POINTCLOUD_OUTPUT_CONTRACT,
    } and ctx.pointcloud_canonical_sampling_mode != 'camera_position':
        raise ValueError(
            "pointcloud_canonical_sampling_mode 已冻结为 'camera_position'；"
            f"当前 contract={ctx.pointcloud_output_contract} 不接受 {ctx.pointcloud_canonical_sampling_mode!r}。"
        )
    try:
        _canonical_insufficient_policy = getattr(cfg, 'pointcloud_canonical_insufficient_policy', None)
    except Exception:
        _canonical_insufficient_policy = None
    if _canonical_insufficient_policy is None or str(_canonical_insufficient_policy).strip() == '':
        _canonical_insufficient_policy = 'report'
    ctx.pointcloud_canonical_insufficient_policy = str(_canonical_insufficient_policy).strip().lower()
    try:
        ctx.pcd_crop = bool(getattr(cfg, 'pcd_crop', False))
    except Exception:
        ctx.pcd_crop = False
    try:
        ctx.pcd_crop_bbox = np.array(getattr(
            cfg,
            'pcd_crop_bbox',
            [[-0.6, -0.35, 0.7401], [0.6, 0.35, 2.0]]
        ), dtype=np.float32)
    except Exception:
        ctx.pcd_crop_bbox = np.array([[-0.6, -0.35, 0.7401], [0.6, 0.35, 2.0]], dtype=np.float32)

    # 整帧融合后的后处理开关：默认保持历史行为（裁剪 + 定长重采样）。
    # 调试时可只关闭“再采样”，保留 frustum/crop，以便观察 merge 后的原始点分布。
    try:
        ctx.post_merge_resample_enabled = bool(getattr(cfg, 'post_merge_resample_enabled', True))
    except Exception:
        ctx.post_merge_resample_enabled = True

    # 当关闭整帧再采样后，每帧点数可能不一致；此开关允许把单条 episode
    # 落盘成规则张量，供现有可视化/训练链复用。
    # 对训练向 route1/route2 contract，默认对齐 CycleManip：写盘时用 repeat 补齐固定点数，
    # 避免把 NaN 传进不可改的 CycleManip 训练入口；debug contract 仍固定为 NaN padding。
    try:
        ctx.allow_variable_pointcloud_padding = bool(getattr(cfg, 'allow_variable_pointcloud_padding', False))
    except Exception:
        ctx.allow_variable_pointcloud_padding = False

    try:
        _padding_mode = getattr(cfg, 'variable_pointcloud_padding_mode', None)
    except Exception:
        _padding_mode = None
    if _padding_mode is None or str(_padding_mode).strip() == '':
        _padding_mode = 'nan'
    ctx.variable_pointcloud_padding_mode = str(_padding_mode).strip().lower()
    if ctx.variable_pointcloud_padding_mode not in {'nan', 'repeat'}:
        raise ValueError(
            "variable_pointcloud_padding_mode 仅支持 'nan' 或 'repeat'；"
            f"当前收到 {ctx.variable_pointcloud_padding_mode!r}。"
        )

    if ctx.pointcloud_output_contract == task_adapter.DEBUG_POINTCLOUD_OUTPUT_CONTRACT:
        ctx.allow_variable_pointcloud_padding = True
        ctx.variable_pointcloud_padding_mode = 'nan'
    elif (
        ctx.pointcloud_output_contract in {
            task_adapter.ROUTE1_POINTCLOUD_OUTPUT_CONTRACT,
            task_adapter.ROUTE2_POINTCLOUD_OUTPUT_CONTRACT,
        }
        and ctx.pointcloud_canonical_insufficient_policy == 'report'
    ):
        ctx.allow_variable_pointcloud_padding = True
        if _padding_mode == 'nan':
            ctx.variable_pointcloud_padding_mode = 'repeat'

    # 极端调试模式：完全跳过 source scene remove/merge，只输出增强后的 target 资产点云。
    try:
        ctx.target_only_debug_pointcloud = bool(getattr(cfg, 'target_only_debug_pointcloud', False))
    except Exception:
        ctx.target_only_debug_pointcloud = False

    # target-only 调试的扩展版：把 DynamicAug 原生排除法得到的 remainder 分支
    # 直接当作“机械臂/余项”分支并入 block 重建空间，不再额外做 clipping / visibility sampling。
    try:
        ctx.target_only_debug_include_remainder = bool(getattr(cfg, 'target_only_debug_include_remainder', False))
    except Exception:
        ctx.target_only_debug_include_remainder = False

    # 机械臂可视化专用调试模式：episode pointcloud 只输出增强后的 articulated robot，
    # 不再 merge source scene，也不可视化 target/object。
    try:
        ctx.robot_only_debug_pointcloud = bool(getattr(cfg, 'robot_only_debug_pointcloud', False))
    except Exception:
        ctx.robot_only_debug_pointcloud = False

    # 新建 3D 空间调试模式：只输出 canonical target + 双臂 articulated robot；
    # 当 hammer canonical asset 可用时，当前轮也允许把 hammer 作为第四个角色并入，
    # 整条链显式不 merge source scene 底板。
    try:
        ctx.target_robot_new_space_debug_pointcloud = bool(getattr(cfg, 'target_robot_new_space_debug_pointcloud', False))
    except Exception:
        ctx.target_robot_new_space_debug_pointcloud = False

    # ── depth_pinhole bypass: 对齐真机 get_pcd() ──
    try:
        ctx.pointcloud_generation_mode = str(
            getattr(cfg, 'pointcloud_generation_mode', 'sapien_position') or 'sapien_position'
        ).strip().lower()
    except Exception:
        ctx.pointcloud_generation_mode = 'sapien_position'
    try:
        ctx.depth_pinhole_max_depth_meters = float(
            getattr(cfg, 'depth_pinhole_max_depth_meters', 1.5) or 1.5
        )
    except Exception:
        ctx.depth_pinhole_max_depth_meters = 1.5
    try:
        ctx.depth_pinhole_pad_and_shuffle = bool(
            getattr(cfg, 'depth_pinhole_pad_and_shuffle', True)
        )
    except Exception:
        ctx.depth_pinhole_pad_and_shuffle = True
    try:
        ctx.depth_pinhole_fps_random_start = bool(
            getattr(cfg, 'depth_pinhole_fps_random_start', False)
        )
    except Exception:
        ctx.depth_pinhole_fps_random_start = False


def init_geometry_enhancement(ctx, cfg):
    """mesh 导入 / ICP 匹配 / 采样增强相关初始化。"""
    strict = bool(getattr(cfg, 'strict_config', False))
    task_entrypoint = str(getattr(ctx, 'task_entrypoint', '') or '').strip().lower()
    dynamic_task_requires_mesh = task_entrypoint in {
        'beat_block_hammer_dynamic',
        'beat-block-hammer-dynamic',
        'bbhl_dynamic',
    } and (not bool(getattr(ctx, 'dynamic_target_probe_skip_mesh', False)))
    wam_hammer_icp_required = task_entrypoint in WAM_MESH_MAINLINE_ENTRYPOINTS
    ctx.dynamic_mesh_enhancement_required = bool(dynamic_task_requires_mesh)
    try:
        ge_cfg = getattr(cfg, 'geometry_enhancement', None)
    except Exception:
        ge_cfg = None

    default_assets_root = os.path.abspath(os.path.join(str(ctx.data_root), os.pardir, 'assets', 'objects'))

    ctx.geometry_enhancement_enabled = False
    ctx.geometry_enhancement_backend = 'none'
    ctx.geometry_enhancement_strict = False
    ctx.geometry_enhancement_assets_root = default_assets_root
    ctx.geometry_enhancement_mesh_names = {}
    ctx.geometry_enhancement_rotation_constraints = {}
    ctx.geometry_enhancement_points_per_object = 1024
    ctx.geometry_enhancement_oversample_factor = 4
    ctx.geometry_enhancement_icp_voxel_size = 0.003
    ctx.geometry_enhancement_icp_max_correspondence_distance = 0.02
    ctx.geometry_enhancement_icp_max_iteration = 80
    ctx.geometry_enhancement_icp_random_points = 4096
    ctx.geometry_enhancement_sampling_mode = 'fps'
    ctx.geometry_enhancement_color_icp_weight = 0.0
    ctx.geometry_enhancement_temporal_static_target_only = False
    ctx.geometry_enhancement_temporal_modeled_object_only = False
    ctx.geometry_enhancement_object_modeled_motion1_only = False
    ctx.geometry_enhancement_object_modeled_stage_scope = ''
    ctx.geometry_enhancement_target_keyframe_sampling_mode = ''
    ctx.geometry_enhancement_object_keyframe_sampling_mode = ''
    ctx.geometry_enhancement_robot_articulated_active_arm_only = False
    ctx.geometry_enhancement_robot_articulated_points_per_link = 512
    ctx.geometry_enhancement_robot_articulated_include_gripper = True
    ctx.geometry_enhancement_robot_articulated_exclude_camera_branch = True
    ctx.geometry_enhancement_robot_source_cleanup_radius = 0.015
    ctx.geometry_enhancement_robot_articulated_sampling_mode = 'full_surface'
    ctx.geometry_enhancement_robot_articulated_fallback_rgb = None
    ctx.geometry_enhancement_source_color_authority = False
    ctx._geometry_enhancer = None

    if ge_cfg is None:
        if dynamic_task_requires_mesh:
            raise ValueError(
                'beat_block_hammer_dynamic 默认要求 geometry_enhancement 配置，'
                '因为 dynamic target/object 应先经过 mesh 增强再进入 dynamic runtime；'
                '若只想做降级 probe，请显式设置 dynamic_target_probe_skip_mesh=true。'
            )
        if wam_hammer_icp_required:
            raise ValueError(
                'WAM mesh mainline entrypoint 现在要求 geometry_enhancement 配置，'
                '因为 hammer 必须走与 BBHL 一致的显式 mesh/ICP keyframe 建模链路。'
            )
        return

    try:
        ctx.geometry_enhancement_enabled = bool(getattr(ge_cfg, 'enabled', False))
    except Exception:
        ctx.geometry_enhancement_enabled = False
    if dynamic_task_requires_mesh and not ctx.geometry_enhancement_enabled:
        cprint('[NOTE] beat_block_hammer_dynamic 默认强制启用 geometry enhancement：dynamic 对象先走 mesh 增强再进 runtime。', 'yellow')
        ctx.geometry_enhancement_enabled = True
    if wam_hammer_icp_required and not ctx.geometry_enhancement_enabled:
        raise ValueError('WAM mesh mainline entrypoint 要求 geometry_enhancement.enabled=true，当前 hammer 不允许回退到非 ICP 路径。')

    try:
        ctx.geometry_enhancement_backend = str(getattr(ge_cfg, 'backend', 'mesh') or 'mesh').strip().lower()
    except Exception:
        ctx.geometry_enhancement_backend = 'mesh'

    try:
        ctx.geometry_enhancement_strict = bool(getattr(ge_cfg, 'strict', False))
    except Exception:
        ctx.geometry_enhancement_strict = False

    try:
        assets_root = getattr(ge_cfg, 'assets_root', default_assets_root)
    except Exception:
        assets_root = default_assets_root
    if assets_root is None or str(assets_root).strip() == '':
        assets_root = default_assets_root
    ctx.geometry_enhancement_assets_root = os.path.abspath(os.path.expanduser(str(assets_root)))

    try:
        mesh_names = dict(getattr(ge_cfg, 'mesh_names', {}) or {})
    except Exception:
        mesh_names = {}
    ctx.geometry_enhancement_mesh_names = {
        str(role): str(mesh_name)
        for role, mesh_name in mesh_names.items()
        if mesh_name is not None and str(mesh_name).strip() != ''
    }
    try:
        rotation_constraints = dict(getattr(ge_cfg, 'rotation_constraints', {}) or {})
    except Exception:
        rotation_constraints = {}
    ctx.geometry_enhancement_rotation_constraints = {
        str(role): str(value).strip().lower()
        for role, value in rotation_constraints.items()
        if value is not None and str(value).strip() != ''
    }
    if dynamic_task_requires_mesh:
        missing_roles = [role for role in ('target', 'object') if role not in ctx.geometry_enhancement_mesh_names]
        if missing_roles:
            raise ValueError(
                'beat_block_hammer_dynamic 默认要求 dynamic 对象先经过 mesh 增强；'
                f'当前 geometry_enhancement.mesh_names 缺少角色: {missing_roles}'
            )
    if wam_hammer_icp_required and 'object' not in ctx.geometry_enhancement_mesh_names:
        raise ValueError(
            'WAM mesh mainline entrypoint 要求显式提供 geometry_enhancement.mesh_names.object，'
            '避免 hammer ICP 静默继承错误资产。'
        )

    try:
        alignment_cfg = getattr(ge_cfg, 'alignment', None)
    except Exception:
        alignment_cfg = None
    try:
        sampling_cfg = getattr(ge_cfg, 'sampling', None)
    except Exception:
        sampling_cfg = None
    if wam_hammer_icp_required and alignment_cfg is None:
        raise ValueError(
            'WAM mesh mainline entrypoint 要求显式提供 geometry_enhancement.alignment，'
            '避免 hammer ICP 静默继承通用默认参数。'
        )

    if alignment_cfg is not None:
        try:
            ctx.geometry_enhancement_icp_voxel_size = float(getattr(alignment_cfg, 'voxel_size', ctx.geometry_enhancement_icp_voxel_size))
        except Exception:
            pass
        try:
            ctx.geometry_enhancement_icp_max_correspondence_distance = float(
                getattr(alignment_cfg, 'max_correspondence_distance', ctx.geometry_enhancement_icp_max_correspondence_distance)
            )
        except Exception:
            pass
        try:
            ctx.geometry_enhancement_icp_max_iteration = int(getattr(alignment_cfg, 'max_iteration', ctx.geometry_enhancement_icp_max_iteration))
        except Exception:
            pass
        try:
            ctx.geometry_enhancement_icp_random_points = int(getattr(alignment_cfg, 'random_points', ctx.geometry_enhancement_icp_random_points))
        except Exception:
            pass
        try:
            ctx.geometry_enhancement_color_icp_weight = float(getattr(alignment_cfg, 'color_icp_weight', getattr(ge_cfg, 'color_icp_weight', 0.0)))
        except Exception:
            pass

    try:
        ctx.geometry_enhancement_temporal_static_target_only = bool(
            getattr(ge_cfg, 'temporal_static_target_only', ctx.geometry_enhancement_temporal_static_target_only)
        )
    except Exception:
        pass
    try:
        ctx.geometry_enhancement_source_color_authority = bool(
            getattr(ge_cfg, 'source_color_authority', ctx.geometry_enhancement_source_color_authority)
        )
    except Exception:
        pass
    try:
        ctx.geometry_enhancement_temporal_modeled_object_only = bool(
            getattr(ge_cfg, 'temporal_modeled_object_only', ctx.geometry_enhancement_temporal_modeled_object_only)
        )
    except Exception:
        pass
    try:
        ctx.geometry_enhancement_object_modeled_motion1_only = bool(
            getattr(ge_cfg, 'object_modeled_motion1_only', ctx.geometry_enhancement_object_modeled_motion1_only)
        )
    except Exception:
        pass
    try:
        ctx.geometry_enhancement_object_modeled_stage_scope = str(
            getattr(ge_cfg, 'object_modeled_stage_scope', ctx.geometry_enhancement_object_modeled_stage_scope) or ''
        ).strip().lower()
    except Exception:
        pass
    try:
        ctx.geometry_enhancement_target_keyframe_sampling_mode = str(
            getattr(ge_cfg, 'target_keyframe_sampling_mode', ctx.geometry_enhancement_target_keyframe_sampling_mode) or ''
        ).strip().lower()
    except Exception:
        pass
    try:
        ctx.geometry_enhancement_object_keyframe_sampling_mode = str(
            getattr(ge_cfg, 'object_keyframe_sampling_mode', ctx.geometry_enhancement_object_keyframe_sampling_mode) or ''
        ).strip().lower()
    except Exception:
        pass
    try:
        ctx.geometry_enhancement_robot_articulated_active_arm_only = bool(
            getattr(ge_cfg, 'robot_articulated_active_arm_only', ctx.geometry_enhancement_robot_articulated_active_arm_only)
        )
    except Exception:
        pass
    try:
        ctx.geometry_enhancement_robot_articulated_include_gripper = bool(
            getattr(ge_cfg, 'robot_articulated_include_gripper', ctx.geometry_enhancement_robot_articulated_include_gripper)
        )
    except Exception:
        pass
    try:
        ctx.geometry_enhancement_robot_articulated_exclude_camera_branch = bool(
            getattr(ge_cfg, 'robot_articulated_exclude_camera_branch', ctx.geometry_enhancement_robot_articulated_exclude_camera_branch)
        )
    except Exception:
        pass
    try:
        ctx.geometry_enhancement_robot_source_cleanup_radius = float(
            getattr(ge_cfg, 'robot_source_cleanup_radius', ctx.geometry_enhancement_robot_source_cleanup_radius)
        )
    except Exception:
        pass
    try:
        ctx.geometry_enhancement_robot_articulated_sampling_mode = str(
            getattr(ge_cfg, 'robot_articulated_sampling_mode', ctx.geometry_enhancement_robot_articulated_sampling_mode) or ctx.geometry_enhancement_robot_articulated_sampling_mode
        ).strip().lower()
    except Exception:
        pass
    try:
        fallback_rgb = getattr(ge_cfg, 'robot_articulated_fallback_rgb', ctx.geometry_enhancement_robot_articulated_fallback_rgb)
        ctx.geometry_enhancement_robot_articulated_fallback_rgb = None if fallback_rgb is None else [float(v) for v in list(fallback_rgb)[:3]]
    except Exception:
        pass

    if sampling_cfg is not None:
        try:
            ctx.geometry_enhancement_points_per_object = int(getattr(sampling_cfg, 'points_per_object', ctx.geometry_enhancement_points_per_object))
        except Exception:
            pass
        try:
            ctx.geometry_enhancement_robot_articulated_points_per_link = int(
                getattr(sampling_cfg, 'robot_points_per_link', ctx.geometry_enhancement_robot_articulated_points_per_link)
            )
        except Exception:
            pass
        try:
            ctx.geometry_enhancement_oversample_factor = int(getattr(sampling_cfg, 'oversample_factor', ctx.geometry_enhancement_oversample_factor))
        except Exception:
            pass
        try:
            ctx.geometry_enhancement_sampling_mode = str(getattr(sampling_cfg, 'mode', ctx.geometry_enhancement_sampling_mode) or ctx.geometry_enhancement_sampling_mode).strip().lower()
        except Exception:
            pass

    if not ctx.geometry_enhancement_enabled:
        return

    if ctx.geometry_enhancement_backend not in {'mesh'}:
        if strict and ctx.geometry_enhancement_strict:
            raise ValueError(f"不支持的 geometry_enhancement.backend: {ctx.geometry_enhancement_backend}")
        cprint(f"[WARN] geometry enhancement backend={ctx.geometry_enhancement_backend} 未实现，回退为关闭。", 'yellow')
        ctx.geometry_enhancement_enabled = False
        ctx.geometry_enhancement_backend = 'none'
        return

    if not ctx.geometry_enhancement_mesh_names:
        if ctx.geometry_enhancement_strict:
            raise ValueError("geometry_enhancement.enabled=true 时必须提供 mesh_names。")
        cprint("[WARN] geometry enhancement 已启用但未提供 mesh_names，回退为关闭。", 'yellow')
        ctx.geometry_enhancement_enabled = False
        ctx.geometry_enhancement_backend = 'none'
        return

    from utils.demo import geometry_enhancement

    ctx._geometry_enhancer = geometry_enhancement.GeometryEnhancer(ctx)
    try:
        ctx._geometry_enhancer.preload_configured_meshes()
    except Exception as exc:
        if ctx.geometry_enhancement_strict:
            raise
        cprint(f"[WARN] geometry enhancement 预加载失败，将按需回退原始点云：{exc}", 'yellow')


def init_generation_and_ik(ctx, cfg):
    """生成参数与 IK 相关初始化。"""
    strict = bool(getattr(cfg, 'strict_config', False))
    ctx.gen_name = cfg.generation.range_name
    ctx.object_trans_range = cfg.trans_range[ctx.gen_name]["object"]
    ctx.target_trans_range = cfg.trans_range[ctx.gen_name]["target"]

    try:
        _seed_strategy = getattr(cfg, 'seed_strategy', None)
    except Exception:
        _seed_strategy = None
    ctx.seed_strategy = 'random' if _seed_strategy is None else str(_seed_strategy).strip().lower()

    try:
        _base_seed = getattr(cfg, 'base_seed', None)
    except Exception:
        _base_seed = None
    if _base_seed is None or str(_base_seed).strip() == '':
        ctx.base_seed = None
    else:
        ctx.base_seed = int(_base_seed)

    try:
        _seed_salt = getattr(cfg, 'seed_salt', None)
    except Exception:
        _seed_salt = None
    ctx.seed_salt = '' if _seed_salt is None else str(_seed_salt)

    if strict and ctx.seed_strategy in ['fixed', 'deterministic', 'sequential', 'sequence'] and ctx.base_seed is None:
        raise ValueError("strict_config=True 且启用确定性 seed 时，必须显式提供 base_seed。")

    ctx.n_gen_per_source = cfg.generation.n_gen_per_source
    try:
        _output_name_override = getattr(cfg, 'output_name_override', None)
    except Exception:
        _output_name_override = None
    ctx.output_name_override = None if _output_name_override is None or str(_output_name_override).strip() == '' else str(_output_name_override).strip()
    ctx.render_video = cfg.generation.render_video
    if ctx.render_video:
        cprint("[NOTE] 已启用渲染视频。单条轨迹渲染约需 ~10 秒。", "yellow")
    ctx.gen_mode = cfg.generation.mode

    # 尽量严格匹配输出的 dtype/shape 与源 HDF5。
    # 开启后会将关键数据集强制转换为源 dtype。
    try:
        ctx.strict_output_match_source = bool(getattr(cfg, 'strict_output_match_source', True))
    except Exception:
        ctx.strict_output_match_source = True

    # action/state 固定策略：state 对应 endpose，action 直接等于 endpose（无配置、无推断）

    # 可选：用 IK 从合成后的 endpose 合成 RoboTwin 的 joint_action/vector。
    # DP3 的 process_data.py 会把 joint_action/vector 写入 HDF5 的 state/action 作为监督信号。
    # 若合成数据仅修改 endpose/pointcloud 而 vector 沿用源数据，训练会学成“固定轨迹”。
    try:
        ctx.synth_joint_action_from_endpose = bool(getattr(cfg, 'synth_joint_action_from_endpose', False))
    except Exception:
        ctx.synth_joint_action_from_endpose = False

    # joint_action 合成后端：none | ik | piper_pinocchio | piper_sdk_fk_ik | curobo_motiongen
    # - 为兼容旧配置：若 synth_joint_action_from_endpose=True 且未显式指定 backend，则默认 ik。
    try:
        _backend = getattr(cfg, 'joint_action_synth_backend', None)
        ctx.joint_action_synth_backend = None if _backend is None else str(_backend).strip().lower()
    except Exception:
        ctx.joint_action_synth_backend = None
    if not ctx.joint_action_synth_backend:
        ctx.joint_action_synth_backend = 'ik' if bool(ctx.synth_joint_action_from_endpose) else 'none'
    if ctx.joint_action_synth_backend not in ['none', 'ik', 'piper_pinocchio', 'piper_sdk_fk_ik', 'curobo_motiongen']:
        cprint(f"[WARN] 未知 joint_action_synth_backend='{ctx.joint_action_synth_backend}'，回退为 'none'。", 'yellow')
        ctx.joint_action_synth_backend = 'none'
    ctx.curobo_motiongen_synth_mode = str(getattr(cfg, 'curobo_motiongen_synth_mode', 'terminal_only') or 'terminal_only').strip().lower()
    if ctx.curobo_motiongen_synth_mode not in {'terminal_only', 'waypoint'}:
        ctx.curobo_motiongen_synth_mode = 'terminal_only'
    ctx.curobo_motiongen_waypoint_stride = max(int(getattr(cfg, 'curobo_motiongen_waypoint_stride', 12) or 12), 1)
    ctx.piper_pinocchio_position_weight = float(getattr(cfg, 'piper_pinocchio_position_weight', 1.0) or 1.0)
    ctx.piper_pinocchio_orientation_weight = float(getattr(cfg, 'piper_pinocchio_orientation_weight', 0.1) or 0.1)
    ctx.piper_pinocchio_max_iter = int(getattr(cfg, 'piper_pinocchio_max_iter', 80) or 80)
    ctx.piper_pinocchio_tol = float(getattr(cfg, 'piper_pinocchio_tol', 1e-4) or 1e-4)
    ctx.piper_pinocchio_damping = float(getattr(cfg, 'piper_pinocchio_damping', 1e-4) or 1e-4)
    ctx.piper_pinocchio_step_size = float(getattr(cfg, 'piper_pinocchio_step_size', 0.5) or 0.5)
    ctx.piper_pinocchio_max_joint_step = float(getattr(cfg, 'piper_pinocchio_max_joint_step', 0.5235987755982988) or 0.5235987755982988)
    ctx.piper_pinocchio_enable_collision_check = bool(getattr(cfg, 'piper_pinocchio_enable_collision_check', False))
    _piper_lock_joints = getattr(cfg, 'piper_pinocchio_lock_joints', ['joint7', 'joint8'])
    ctx.piper_pinocchio_lock_joints = [str(x) for x in list(_piper_lock_joints)]
    ctx.piper_pinocchio_ee_parent_joint = str(getattr(cfg, 'piper_pinocchio_ee_parent_joint', 'joint6') or 'joint6')
    ctx.piper_pinocchio_ee_frame_name = str(getattr(cfg, 'piper_pinocchio_ee_frame_name', 'demogen_ee') or 'demogen_ee')
    ctx.source_endpose_rotation_format = str(getattr(cfg, 'source_endpose_rotation_format', 'auto') or 'auto').strip().lower()
    if ctx.source_endpose_rotation_format not in {'auto', 'rpy', 'quat_wxyz'}:
        cprint(f"[WARN] 未知 source_endpose_rotation_format='{ctx.source_endpose_rotation_format}'，回退为 'auto'。", 'yellow')
        ctx.source_endpose_rotation_format = 'auto'
    ctx.source_single_arm_active_side = str(getattr(cfg, 'source_single_arm_active_side', '') or '').strip().lower()
    if ctx.source_single_arm_active_side not in {'', 'left', 'right'}:
        cprint(f"[WARN] 未知 source_single_arm_active_side='{ctx.source_single_arm_active_side}'，回退为空。", 'yellow')
        ctx.source_single_arm_active_side = ''
    ctx.source_single_arm_gripper_invert = bool(getattr(cfg, 'source_single_arm_gripper_invert', False))
    default_piper_fk_path = str(
        Path(__file__).resolve().parents[3]
        / "assets/embodiments/bbhd_realworld_piper/kinematics/piper_fk.py"
    )
    ctx.piper_sdk_fk_ik_fk_path = str(getattr(cfg, 'piper_sdk_fk_ik_fk_path', default_piper_fk_path) or default_piper_fk_path)
    ctx.piper_sdk_fk_ik_dh_is_offset = int(getattr(cfg, 'piper_sdk_fk_ik_dh_is_offset', 1) or 1)
    ctx.piper_sdk_fk_ik_position_weight = float(getattr(cfg, 'piper_sdk_fk_ik_position_weight', 1.0) or 1.0)
    ctx.piper_sdk_fk_ik_orientation_weight = float(getattr(cfg, 'piper_sdk_fk_ik_orientation_weight', 0.05) or 0.05)
    ctx.piper_sdk_fk_ik_max_iter = int(getattr(cfg, 'piper_sdk_fk_ik_max_iter', 80) or 80)
    ctx.piper_sdk_fk_ik_tol = float(getattr(cfg, 'piper_sdk_fk_ik_tol', 1e-4) or 1e-4)
    ctx.piper_sdk_fk_ik_damping = float(getattr(cfg, 'piper_sdk_fk_ik_damping', 1e-4) or 1e-4)
    ctx.piper_sdk_fk_ik_step_size = float(getattr(cfg, 'piper_sdk_fk_ik_step_size', 0.5) or 0.5)
    ctx.piper_sdk_fk_ik_fd_eps = float(getattr(cfg, 'piper_sdk_fk_ik_fd_eps', 1e-5) or 1e-5)
    ctx.piper_sdk_fk_ik_max_joint_step = float(getattr(cfg, 'piper_sdk_fk_ik_max_joint_step', 0.5235987755982988) or 0.5235987755982988)
    ctx.piper_sdk_fk_ik_joint_bias_rad = np.asarray(
        getattr(cfg, 'piper_sdk_fk_ik_joint_bias_rad', [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        dtype=np.float64,
    ).reshape(6)
    ctx.piper_sdk_fk_ik_target_pose_mode = str(getattr(cfg, 'piper_sdk_fk_ik_target_pose_mode', 'demogen_endpose') or 'demogen_endpose').strip().lower()
    if ctx.piper_sdk_fk_ik_target_pose_mode not in {'demogen_endpose', 'piper_sdk_base_link'}:
        cprint(f"[WARN] 未知 piper_sdk_fk_ik_target_pose_mode='{ctx.piper_sdk_fk_ik_target_pose_mode}'，回退为 'demogen_endpose'。", 'yellow')
        ctx.piper_sdk_fk_ik_target_pose_mode = 'demogen_endpose'
    try:
        _source_endpose_mode = getattr(cfg, 'source_endpose_coordinate_mode', None)
        ctx.source_endpose_coordinate_mode = 'raw_source_hdf5' if _source_endpose_mode is None or str(_source_endpose_mode).strip() == '' else str(_source_endpose_mode).strip().lower()
    except Exception:
        ctx.source_endpose_coordinate_mode = 'raw_source_hdf5'
    if ctx.source_endpose_coordinate_mode not in ['raw_source_hdf5', 'rebuild_from_joint_action_pose_yaml']:
        cprint(f"[WARN] 未知 source_endpose_coordinate_mode='{ctx.source_endpose_coordinate_mode}'，回退为 'raw_source_hdf5'。", 'yellow')
        ctx.source_endpose_coordinate_mode = 'raw_source_hdf5'
    _motion_plan_curobo_yml = getattr(cfg, 'dynamic_motion_plan_curobo_yml_path', None)
    ctx.dynamic_motion_plan_curobo_yml_path = None if _motion_plan_curobo_yml is None or str(_motion_plan_curobo_yml).strip() == '' else str(_motion_plan_curobo_yml).strip()
    ctx.dynamic_resolve_robot_from_embodiment = bool(getattr(cfg, 'dynamic_resolve_robot_from_embodiment', False))
    _embodiment_registry = getattr(cfg, 'embodiment_config_registry_path', None)
    ctx.embodiment_config_registry_path = None if _embodiment_registry is None or str(_embodiment_registry).strip() == '' else str(_embodiment_registry).strip()
    ctx.embodiment = list(getattr(cfg, 'embodiment', []) or [])
    _resolved_ik_overrides = {}
    if ctx.dynamic_resolve_robot_from_embodiment and ctx.embodiment:
        _active_arm_cfg = str(getattr(cfg, 'active_arm', 'right') or 'right').strip().lower()
        _active_arm_for_robot = _active_arm_cfg if _active_arm_cfg in {'left', 'right'} else 'right'
        _embodiment_name = robot_loader_helper.select_embodiment_side_name(ctx.embodiment, _active_arm_for_robot)
        if _embodiment_name:
            _embodiment_dir, _embodiment_config_path, _embodiment_cfg = robot_loader_helper.load_embodiment_config_by_name(
                _embodiment_name,
                registry_path=ctx.embodiment_config_registry_path,
            )
            ctx.dynamic_resolved_embodiment_name = str(_embodiment_name)
            ctx.dynamic_resolved_embodiment_dir = str(_embodiment_dir)
            ctx.dynamic_resolved_embodiment_config_path = str(_embodiment_config_path)
            ctx.dynamic_resolved_embodiment_urdf_path = str(_embodiment_cfg.urdf_path)
            _resolved_ik_overrides['ik_urdf_path'] = str(_embodiment_cfg.urdf_path)
            _resolved_ik_overrides['ik_urdf_path_left'] = str(_embodiment_cfg.urdf_path)
            _resolved_ik_overrides['ik_urdf_path_right'] = str(_embodiment_cfg.urdf_path)
            _move_group = robot_loader_helper.select_tuple_value_for_side(tuple(_embodiment_cfg.move_group), _active_arm_for_robot)
            if _move_group:
                _resolved_ik_overrides['ik_end_link_name'] = str(_move_group)
            if _embodiment_cfg.arm_joint_names:
                _joint_idx = 0 if _active_arm_for_robot == 'left' else min(1, len(_embodiment_cfg.arm_joint_names) - 1)
                _resolved_ik_overrides['ik_revolute_joint_names'] = [str(x) for x in list(_embodiment_cfg.arm_joint_names[_joint_idx])]
            if _embodiment_cfg.global_trans_matrix is not None:
                _resolved_ik_overrides['ik_global_trans_matrix_left'] = [list(row) for row in _embodiment_cfg.global_trans_matrix]
                _resolved_ik_overrides['ik_global_trans_matrix_right'] = [list(row) for row in _embodiment_cfg.global_trans_matrix]
            if _embodiment_cfg.delta_matrix is not None:
                _resolved_ik_overrides['ik_delta_matrix_left'] = [list(row) for row in _embodiment_cfg.delta_matrix]
                _resolved_ik_overrides['ik_delta_matrix_right'] = [list(row) for row in _embodiment_cfg.delta_matrix]
            if _embodiment_cfg.gripper_bias is not None:
                _resolved_ik_overrides['ik_gripper_bias_left'] = float(_embodiment_cfg.gripper_bias)
                _resolved_ik_overrides['ik_gripper_bias_right'] = float(_embodiment_cfg.gripper_bias)
            _embodiment_distance = robot_loader_helper.select_embodiment_distance(ctx.embodiment)
            _left_pose = robot_loader_helper.select_robot_pose_for_side(_embodiment_cfg, 'left', _embodiment_distance)
            _right_pose = robot_loader_helper.select_robot_pose_for_side(_embodiment_cfg, 'right', _embodiment_distance)
            if _left_pose is not None:
                _resolved_ik_overrides['ik_robot_pose_left'] = [float(x) for x in _left_pose]
            if _right_pose is not None:
                _resolved_ik_overrides['ik_robot_pose_right'] = [float(x) for x in _right_pose]
            if ctx.dynamic_motion_plan_curobo_yml_path is None:
                _curobo_yml = robot_loader_helper.resolve_curobo_yml_for_embodiment(
                    _embodiment_name,
                    registry_path=ctx.embodiment_config_registry_path,
                )
                if _curobo_yml:
                    ctx.dynamic_motion_plan_curobo_yml_path = str(_curobo_yml)
    ctx.dynamic_follow_branch_mode = str(getattr(cfg, 'dynamic_follow_branch_mode', 'legacy') or 'legacy').strip().lower()
    if ctx.dynamic_follow_branch_mode == '':
        ctx.dynamic_follow_branch_mode = 'legacy'
    ctx.dynamic_recover_mode = str(getattr(cfg, 'dynamic_recover_mode', ctx.dynamic_follow_branch_mode) or ctx.dynamic_follow_branch_mode).strip().lower()
    if ctx.dynamic_recover_mode == '':
        ctx.dynamic_recover_mode = ctx.dynamic_follow_branch_mode
    ctx.dynamic_motion_plan_waypoint_stride = int(getattr(cfg, 'dynamic_motion_plan_waypoint_stride', 6) or 6)
    ctx.dynamic_motion_plan_waypoint_min_dist = float(getattr(cfg, 'dynamic_motion_plan_waypoint_min_dist', 0.01) or 0.01)
    ctx.dynamic_motion_plan_target_z_offset = float(getattr(cfg, 'dynamic_motion_plan_target_z_offset', 0.0) or 0.0)
    ctx.dynamic_follow_target_anchor_z_offset = float(
        getattr(cfg, 'dynamic_follow_target_anchor_z_offset', getattr(cfg, 'dynamic_follow_target_z_offset', 0.0)) or 0.0
    )
    ctx.dynamic_motion_plan_follow_max_xyz_delta_per_frame = float(getattr(cfg, 'dynamic_motion_plan_follow_max_xyz_delta_per_frame', 0.02) or 0.02)
    _follow_output_limit = getattr(cfg, 'dynamic_follow_output_max_xyz_delta_per_frame', None)
    ctx.dynamic_follow_output_max_xyz_delta_per_frame = None if _follow_output_limit is None else float(_follow_output_limit or 0.0)
    ctx.dynamic_motion_plan_follow_update_mode = str(getattr(cfg, 'dynamic_motion_plan_follow_update_mode', 'terminal_only') or 'terminal_only').strip().lower()
    if ctx.dynamic_motion_plan_follow_update_mode == '':
        ctx.dynamic_motion_plan_follow_update_mode = 'terminal_only'
    if ctx.dynamic_motion_plan_follow_update_mode not in {'terminal_only', 'multi_update'}:
        cprint(
            f"[WARN] 未知 dynamic_motion_plan_follow_update_mode='{ctx.dynamic_motion_plan_follow_update_mode}'，回退为 'terminal_only'。",
            'yellow',
        )
        ctx.dynamic_motion_plan_follow_update_mode = 'terminal_only'
    ctx.dynamic_motion_plan_follow_reaction_lag_frames = max(int(getattr(cfg, 'dynamic_motion_plan_follow_reaction_lag_frames', 0) or 0), 0)
    ctx.motion_plan_failure_screening_enabled = bool(getattr(cfg, 'motion_plan_failure_screening_enabled', False))
    _motion_plan_retry_reasons = getattr(cfg, 'motion_plan_failure_retry_reasons', ['curobo plan_single failed', 'planner 返回空 joint path'])
    if _motion_plan_retry_reasons is None:
        ctx.motion_plan_failure_retry_reasons = []
    else:
        ctx.motion_plan_failure_retry_reasons = [str(x) for x in list(_motion_plan_retry_reasons)]
    _motion_plan_fatal_reasons = getattr(cfg, 'motion_plan_failure_fatal_reasons', [])
    if _motion_plan_fatal_reasons is None:
        ctx.motion_plan_failure_fatal_reasons = []
    else:
        ctx.motion_plan_failure_fatal_reasons = [str(x) for x in list(_motion_plan_fatal_reasons)]
    ctx.motion_plan_failure_reject_all_fallback = bool(getattr(cfg, 'motion_plan_failure_reject_all_fallback', True))
    ctx.ik_urdf_path = str(_resolved_ik_overrides.get('ik_urdf_path', cfg.ik_urdf_path))
    if ctx.ik_urdf_path is None or str(ctx.ik_urdf_path).strip() == "":
        raise ValueError("ik_urdf_path 不能为空，请在配置中显式指定。")
    _ik_urdf_path_left = _resolved_ik_overrides.get('ik_urdf_path_left', getattr(cfg, 'ik_urdf_path_left', None))
    _ik_urdf_path_right = _resolved_ik_overrides.get('ik_urdf_path_right', getattr(cfg, 'ik_urdf_path_right', None))
    ctx.ik_urdf_path_left = ctx.ik_urdf_path if _ik_urdf_path_left is None or str(_ik_urdf_path_left).strip() == "" else _ik_urdf_path_left
    ctx.ik_urdf_path_right = ctx.ik_urdf_path if _ik_urdf_path_right is None or str(_ik_urdf_path_right).strip() == "" else _ik_urdf_path_right

    # IK 链配置（可选，适用于非 UR5 的机构如 ARX-X5）
    # - ik_end_link_name：指定末端执行器链接（如 ARX-X5 的 'link6'），
    #   避免使用 URDF 最末端（可能是手指/相机，导致 IK 错位）。
    # - ik_base_elements：直接提供 ikpy 的 base_elements（base_element_type='link' 时为链接名列表）。
    # - ik_revolute_joint_names：按名称显式选择手臂关节（URDF/ikpy 链中的关节名）。
    # - ik_arm_dof：回退为链上前 N 个转动关节。
    ctx.ik_end_link_name = _resolved_ik_overrides.get('ik_end_link_name', cfg.ik_end_link_name)
    _be = getattr(cfg, 'ik_base_elements', None)
    ctx.ik_base_elements = None if _be is None else [str(x) for x in list(_be)]
    _jn = _resolved_ik_overrides.get('ik_revolute_joint_names', cfg.ik_revolute_joint_names)
    ctx.ik_revolute_joint_names = None if _jn is None else [str(x) for x in list(_jn)]
    ctx.ik_arm_dof = int(cfg.ik_arm_dof)
    ctx.ik_unwrap = bool(getattr(cfg, 'ik_unwrap', True))
    ctx.ik_clip_to_limits = bool(getattr(cfg, 'ik_clip_to_limits', True))
    ctx.ik_use_orientation = bool(getattr(cfg, 'ik_use_orientation', True))
    # 位置-only IK 可选把 endpose/tool 偏置纳入目标修正；默认关闭，当前仅由需要跨机型重放的 preset 显式启用。
    ctx.ik_position_only_tool_offset_correction = bool(getattr(cfg, 'ik_position_only_tool_offset_correction', False))
    ctx.ik_position_only_tool_offset_iters = int(getattr(cfg, 'ik_position_only_tool_offset_iters', 3) or 3)
    ctx.ik_position_only_tool_offset_tol = float(getattr(cfg, 'ik_position_only_tool_offset_tol', 1e-4) or 1e-4)
    # RoboTwin endpose 逆变换配置（用于将 endpose 恢复到 EE pose 再 IK）
    # endpose = R_ee * G * D, p_end = p_ee + R_end * [dis, 0, 0]
    # 其中 dis = gripper_bias（is_endpose=True）或 gripper_bias-0.12（is_endpose=False）
    ctx.ik_is_endpose = bool(cfg.ik_is_endpose)
    ctx.ik_gripper_offset = float(cfg.ik_gripper_offset)
    # 左/右臂的 global_trans_matrix 与 delta_matrix（必须显式配置，如未配置则默认为 Identity）
    ctx.ik_global_trans_matrix_left = np.asarray(_resolved_ik_overrides.get('ik_global_trans_matrix_left', getattr(cfg, 'ik_global_trans_matrix_left', np.eye(3))), dtype=np.float64)
    ctx.ik_global_trans_matrix_right = np.asarray(_resolved_ik_overrides.get('ik_global_trans_matrix_right', getattr(cfg, 'ik_global_trans_matrix_right', np.eye(3))), dtype=np.float64)
    ctx.ik_delta_matrix_left = np.asarray(_resolved_ik_overrides.get('ik_delta_matrix_left', getattr(cfg, 'ik_delta_matrix_left', np.eye(3))), dtype=np.float64)
    ctx.ik_delta_matrix_right = np.asarray(_resolved_ik_overrides.get('ik_delta_matrix_right', getattr(cfg, 'ik_delta_matrix_right', np.eye(3))), dtype=np.float64)
    # 左/右臂 gripper_bias（必须显式配置）
    ctx.ik_gripper_bias_left = float(_resolved_ik_overrides.get('ik_gripper_bias_left', cfg.ik_gripper_bias_left))
    ctx.ik_gripper_bias_right = float(_resolved_ik_overrides.get('ik_gripper_bias_right', cfg.ik_gripper_bias_right))

    # IK 质量控制：L2 误差阈值（> 阈值则重新生成）
    ctx.ik_l2_threshold = float(getattr(cfg, 'ik_l2_threshold', 1.0))

    # 机器人基座 Pose（RoboTwin 风格）
    ctx.ik_robot_pose_left = _resolved_ik_overrides.get('ik_robot_pose_left', getattr(cfg, 'ik_robot_pose_left', None))
    ctx.ik_robot_pose_right = _resolved_ik_overrides.get('ik_robot_pose_right', getattr(cfg, 'ik_robot_pose_right', None))

    ctx._ik_chain = None
    ctx._ik_rev_idxs = None
    ctx._ik_rev_bounds = None
    ctx._ik_chain_cache = {}

    # 决定 `state/endpose` 中哪一侧末端 xyz 作为可控 EE。
    # RoboTwin endpose 通常为 14D：left(7) + right(7)。单臂任务可能一侧静止。
    # 选项：'auto'（默认）、'left'、'right'。
    try:
        ctx.active_arm = str(getattr(cfg, 'active_arm', 'auto')).lower()
    except Exception:
        ctx.active_arm = 'auto'
    if ctx.active_arm not in ['auto', 'left', 'right']:
        ctx.active_arm = 'auto'
    # 将在加载数据后推断。
    ctx._ee_xyz_start = 0
