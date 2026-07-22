"""Structured source demo parsing helpers for augmentation pipelines."""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional

import h5py
import imageio.v2 as imageio
import numpy as np
from termcolor import cprint

from utils.augment.common_stages import stage_plan
from . import demo_helpers


def _is_cbpp_realworld_conveyor_pick_name(source_name: str) -> bool:
    return str(source_name or '').strip().lower() == 'cbpp_realworld_conveyor_pick'


def _is_bbhdr_realworld_name(source_name: str) -> bool:
    return str(source_name or '').strip().lower() == 'bbhd_realworld'


def _uses_realworld_rgbd_mask_icp_name(source_name: str) -> bool:
    # 真机任务统一用 RGB-D + mask 重建 frame0 角色点云，避免沿用压缩后的旧 pointcloud 选择语义。
    return _is_cbpp_realworld_conveyor_pick_name(source_name) or _is_bbhdr_realworld_name(source_name)


def uses_realworld_rgbd_mask_icp(ctx_or_source_name) -> bool:
    source_name = ctx_or_source_name if isinstance(ctx_or_source_name, str) else getattr(ctx_or_source_name, 'source_name', '')
    return _uses_realworld_rgbd_mask_icp_name(str(source_name or ''))


def _resize_nearest_to_shape(array: np.ndarray, shape_hw: tuple[int, int]) -> np.ndarray:
    src = np.asarray(array)
    target_h, target_w = int(shape_hw[0]), int(shape_hw[1])
    if src.shape[:2] == (target_h, target_w):
        return src
    if src.ndim < 2:
        raise ValueError(f'无法 resize 非图像数组：shape={src.shape}')
    src_h, src_w = int(src.shape[0]), int(src.shape[1])
    if src_h <= 0 or src_w <= 0 or target_h <= 0 or target_w <= 0:
        raise ValueError(f'非法 resize shape：src={src.shape}, target={shape_hw}')
    # 真机源里 RGB/mask 可能是预览分辨率，而 depth 保持 L515 原始分辨率；
    # 用最近邻只做像素网格对齐，避免 mask 语义被插值模糊。
    row_idx = np.floor((np.arange(target_h, dtype=np.float32) + 0.5) * src_h / target_h).astype(np.int64)
    col_idx = np.floor((np.arange(target_w, dtype=np.float32) + 0.5) * src_w / target_w).astype(np.int64)
    row_idx = np.clip(row_idx, 0, src_h - 1)
    col_idx = np.clip(col_idx, 0, src_w - 1)
    return src[row_idx[:, None], col_idx[None, :], ...]


def _load_rgbd_frame(ctx, *, camera_name: str, frame_idx: int) -> tuple[np.ndarray, np.ndarray]:
    h5_path = getattr(ctx, '_source_h5_path', None) or getattr(ctx, 'source_path', None)
    if h5_path is None or str(h5_path).strip() == '':
        raise RuntimeError('RGB-D mask ICP 需要 source HDF5 路径。')
    with h5py.File(str(h5_path), 'r') as f:
        rgb_path = f'observation/{camera_name}/rgb'
        depth_path = f'observation/{camera_name}/depth'
        if rgb_path not in f or depth_path not in f:
            raise KeyError(f'RGB-D mask ICP 缺少 {rgb_path} 或 {depth_path}')
        rgb_raw = np.asarray(f[rgb_path][int(frame_idx)])
        depth = np.asarray(f[depth_path][int(frame_idx)], dtype=np.float32)
    if rgb_raw.dtype.kind in {'S', 'O'}:
        encoded = rgb_raw.item() if getattr(rgb_raw, 'ndim', 0) == 0 else bytes(np.asarray(rgb_raw).tolist())
        rgb = imageio.imread(io.BytesIO(encoded))
    else:
        rgb = np.asarray(rgb_raw, dtype=np.uint8)
    return np.asarray(rgb, dtype=np.uint8), depth


def _depth_mask_to_world_pcd(
    ctx,
    *,
    role: str | None,
    mask: np.ndarray | None,
    frame_idx: int = 0,
    target_n: int | None = None,
    apply_pcd_crop: bool = True,
) -> np.ndarray:
    from utils.pcd import pcd_pipeline

    camera_name = str(getattr(ctx, 'mask_camera', None) or getattr(ctx, 'visibility_camera', None) or getattr(ctx, 'video_camera', None) or 'head_camera')
    if camera_name.lower() in {'all', 'any'}:
        camera_name = 'head_camera'
    params = ctx._get_camera_params(camera_name, int(frame_idx))
    if params is None:
        raise RuntimeError(f'RGB-D mask ICP 缺少相机参数：{camera_name} frame={frame_idx}')
    K, E, width, height = params
    rgb, depth = _load_rgbd_frame(ctx, camera_name=camera_name, frame_idx=int(frame_idx))
    mask_bool = np.ones(depth.shape[:2], dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    if mask_bool.shape != depth.shape[:2]:
        mask_bool = _resize_nearest_to_shape(mask_bool, depth.shape[:2]).astype(bool)
    if rgb.shape[:2] != depth.shape[:2]:
        rgb = _resize_nearest_to_shape(rgb, depth.shape[:2]).astype(np.uint8)

    z = np.asarray(depth, dtype=np.float32) * float(getattr(ctx, 'depth_scale', 0.0002500000118743628) or 0.0002500000118743628)
    max_depth = float(getattr(ctx, 'depth_pinhole_max_depth_meters', 1.5) or 1.5)
    valid = mask_bool & (z > 1e-6) & (z <= max_depth)
    if not np.any(valid):
        return np.zeros((0, 6), dtype=np.float32)

    v_grid, u_grid = np.meshgrid(np.arange(depth.shape[0]), np.arange(depth.shape[1]), indexing='ij')
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    z_valid = z[valid].astype(np.float32)
    u_valid = u_grid[valid].astype(np.float32)
    v_valid = v_grid[valid].astype(np.float32)
    x_cam = (u_valid - cx) * z_valid / fx
    y_cam = (v_valid - cy) * z_valid / fy
    points_cam = np.stack([x_cam, y_cam, z_valid], axis=-1).astype(np.float32)

    E_cv = np.asarray(E, dtype=np.float64)
    R_cv = E_cv[:3, :3]
    t_cv = E_cv[:3, 3]
    cam_to_world = np.eye(4, dtype=np.float64)
    cam_to_world[:3, :3] = R_cv.T
    cam_to_world[:3, 3] = -R_cv.T @ t_cv
    points_cam_h = np.concatenate([points_cam, np.ones((points_cam.shape[0], 1), dtype=np.float32)], axis=1)
    points_world = (cam_to_world.astype(np.float32) @ points_cam_h.T).T[:, :3]
    colors = np.asarray(rgb, dtype=np.uint8)[valid].astype(np.float32)

    crop_bbox = np.asarray(getattr(ctx, 'pcd_crop_bbox', None), dtype=np.float32) if apply_pcd_crop and getattr(ctx, 'pcd_crop_bbox', None) is not None else None
    if crop_bbox is not None and crop_bbox.shape == (2, 3):
        inside = np.all((points_world >= crop_bbox[0]) & (points_world <= crop_bbox[1]), axis=1)
        points_world = points_world[inside]
        colors = colors[inside]

    pcd = np.hstack([points_world.astype(np.float32), colors.astype(np.float32)]) if points_world.shape[0] > 0 else np.zeros((0, 6), dtype=np.float32)
    if target_n is not None and int(target_n) > 0 and pcd.shape[0] > int(target_n):
        pcd = pcd_pipeline.resample_pcd(
            pcd,
            int(target_n),
            mode='fps',
            fps_use_cuda=bool(getattr(ctx, 'pcd_fps_use_cuda', False)),
            fps_random_start=False,
        )
    return np.asarray(pcd, dtype=np.float32)


def get_realworld_rgbd_mask_role_pcd(ctx, demo_idx: int, role: str, *, frame_idx: int = 0, target_n: int = 512) -> np.ndarray:
    _mask_path, mask, _mask_demo_idx, _ = demo_helpers._resolve_sam_mask_path_and_mask(ctx, int(demo_idx), role)
    # mask ICP 的角色点云要完整保留 mask 内深度点，不能被全局 pcd_crop_bbox 的 z>=0.01 工作区阈值提前截断。
    return _depth_mask_to_world_pcd(ctx, role=role, mask=mask, frame_idx=int(frame_idx), target_n=int(target_n), apply_pcd_crop=False)


def get_realworld_rgbd_full_scene_pcd(ctx, *, frame_idx: int = 0) -> np.ndarray:
    return _depth_mask_to_world_pcd(ctx, role=None, mask=None, frame_idx=int(frame_idx), target_n=None)


@dataclass(frozen=True)
class OneStageFrames:
    skill_1: int


@dataclass(frozen=True)
class MultiStageFrames:
    skill_1: int
    motion_2: int
    skill_2: int
    motion_3: Optional[int] = None


TwoStageFrames = MultiStageFrames


@dataclass(frozen=True)
class RoleKeyframeObservation:
    role: str
    frame_idx: int
    point_cloud: np.ndarray
    bbox: np.ndarray
    source_demo_idx: int
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RoleModelingInput:
    role: str
    keyframe: RoleKeyframeObservation
    selection_scene_pcd: np.ndarray
    source_demo_idx: int
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ParsedSourceDemo:
    source_demo_idx: int
    source_demo: dict
    point_clouds: np.ndarray
    end_pose: np.ndarray
    ee_poses: np.ndarray
    source_ee_xyz_schedule: np.ndarray
    resolved_active_arm: str
    frames: OneStageFrames | MultiStageFrames
    stages: stage_plan.StagePlan
    object_pcd: np.ndarray
    object_bbox: np.ndarray
    source_ee_rotation_schedule: Optional[np.ndarray] = None
    source_endpose_rotation_format: str = 'auto'
    source_gripper_schedule: Optional[np.ndarray] = None
    source_joint_state: Optional[np.ndarray] = None
    object_keyframe: Optional[RoleKeyframeObservation] = None
    object_modeling_input: Optional[RoleModelingInput] = None
    target_pcd: Optional[np.ndarray] = None
    target_bbox: Optional[np.ndarray] = None
    target_keyframe: Optional[RoleKeyframeObservation] = None
    target_modeling_input: Optional[RoleModelingInput] = None
    seed_qpos: Optional[np.ndarray] = None
    arm_resolution_meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SourceParsingConfig:
    """Explicit config surface for source parsing.

    Current stable mainline is manual-frame driven; auto frame inference is kept
    as an optional backend and should not be confused with the default path.
    """

    ee_xyz_slice: slice
    use_manual_frames: bool = False
    manual_parsing_frames: Mapping[str, int] = field(default_factory=dict)
    source_stage_annotations: Any = None
    active_arm: str = 'auto'
    source_name: str = ''
    robot_only_debug_pointcloud: bool = False
    source_single_arm_active_side: str = ''
    source_single_arm_gripper_invert: bool = False
    source_endpose_rotation_format: str = 'auto'


@dataclass(frozen=True)
class SourceParsingOps:
    """Explicit operations/data that source parsing is allowed to use."""

    get_episode: Callable[[int], dict]
    infer_one_stage_frames: Callable[[np.ndarray, int, np.ndarray], int]
    infer_multi_stage_frames: Callable[[np.ndarray, int, np.ndarray], tuple[int, int, int]]
    get_masked_pcd: Callable[[np.ndarray, int, str], np.ndarray]
    pcd_bbox: Callable[..., np.ndarray]
    get_rgbd_mask_pcd: Optional[Callable[[int, str, int], np.ndarray]] = None
    get_rgbd_full_scene_pcd: Optional[Callable[[int], np.ndarray]] = None
    source_joint_action: Optional[np.ndarray] = None
    source_joint_state: Optional[np.ndarray] = None
    episode_ends: Optional[Any] = None


def build_source_parsing_config(ctx) -> SourceParsingConfig:
    return SourceParsingConfig(
        ee_xyz_slice=ctx._ee_xyz_slice(),
        use_manual_frames=bool(getattr(ctx, 'use_manual_parsing_frames', False)),
        manual_parsing_frames=dict(getattr(ctx, 'parsing_frames', {}) or {}),
        source_stage_annotations=getattr(ctx, 'source_stage_annotations', None),
        active_arm=str(getattr(ctx, 'active_arm', 'auto')),
        source_name=str(getattr(ctx, 'source_name', '') or ''),
        robot_only_debug_pointcloud=bool(getattr(ctx, 'robot_only_debug_pointcloud', False)),
        source_single_arm_active_side=str(getattr(ctx, 'source_single_arm_active_side', '') or ''),
        source_single_arm_gripper_invert=bool(getattr(ctx, 'source_single_arm_gripper_invert', False)),
        source_endpose_rotation_format=str(getattr(ctx, 'source_endpose_rotation_format', 'auto') or 'auto'),
    )


def build_source_parsing_ops(ctx) -> SourceParsingOps:
    episode_ends = None
    if hasattr(ctx, 'replay_buffer') and hasattr(ctx.replay_buffer, 'meta'):
        episode_ends = ctx.replay_buffer.meta.get('episode_ends', None)

    return SourceParsingOps(
        get_episode=ctx.replay_buffer.get_episode,
        infer_one_stage_frames=lambda pcds, demo_idx, ee_poses: demo_helpers.parse_frames_one_stage(
            ctx,
            pcds,
            demo_idx,
            ee_poses,
        ),
        infer_multi_stage_frames=lambda pcds, demo_idx, ee_poses: demo_helpers.parse_frames_multi_stage(
            ctx,
            pcds,
            demo_idx,
            ee_poses,
        ),
        get_masked_pcd=lambda pcd, demo_idx, role: ctx.get_objects_pcd_from_sam_mask(pcd, demo_idx, role),
        pcd_bbox=ctx.pcd_bbox,
        get_rgbd_mask_pcd=(lambda demo_idx, role, frame_idx=0: get_realworld_rgbd_mask_role_pcd(ctx, demo_idx, role, frame_idx=frame_idx, target_n=512)),
        get_rgbd_full_scene_pcd=(lambda frame_idx=0: get_realworld_rgbd_full_scene_pcd(ctx, frame_idx=frame_idx)),
        source_joint_action=getattr(ctx, '_source_joint_action', None),
        source_joint_state=getattr(ctx, '_source_joint_state', None),
        episode_ends=episode_ends,
    )


def _extract_seed_qpos(
    source_demo: dict,
    demo_idx: int,
    *,
    resolved_active_arm: str,
    ops: SourceParsingOps,
) -> Optional[np.ndarray]:
    return None


def _arm_joint_motion_score(joint_seq: np.ndarray) -> float:
    arr = np.asarray(joint_seq, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] <= 1 or arr.shape[1] <= 0:
        return 0.0
    diffs = np.diff(arr, axis=0)
    diff_score = float(np.mean(np.linalg.norm(diffs, axis=1))) if diffs.size != 0 else 0.0
    spread_score = float(np.mean(np.std(arr, axis=0)))
    range_score = float(np.mean(np.ptp(arr, axis=0)))
    return max(diff_score, spread_score, range_score)


def _arm_endpose_motion_score(end_pose: np.ndarray, side: str) -> float:
    arr = np.asarray(end_pose, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] <= 1:
        return 0.0
    if side == 'right':
        if arr.shape[1] < 10:
            return 0.0
        xyz = arr[:, 7:10]
    else:
        if arr.shape[1] < 3:
            return 0.0
        xyz = arr[:, 0:3]
    diffs = np.diff(xyz, axis=0)
    diff_score = float(np.mean(np.linalg.norm(diffs, axis=1))) if diffs.size != 0 else 0.0
    spread_score = float(np.mean(np.std(xyz, axis=0)))
    range_score = float(np.mean(np.ptp(xyz, axis=0)))
    return max(diff_score, spread_score, range_score)


def _resolve_source_joint_state(source_demo: dict, demo_idx: int, ops: SourceParsingOps):
    src_j = None
    if ops.source_joint_state is not None:
        src_j = ops.source_joint_state
        if demo_idx > 0 and ops.episode_ends is not None:
            ends = ops.episode_ends
            start = 0 if demo_idx == 0 else ends[demo_idx - 1]
            end = ends[demo_idx]
            src_j = src_j[start:end]
    if src_j is None:
        if 'joint_state' in source_demo:
            src_j = source_demo['joint_state']
            if isinstance(src_j, dict) and 'vector' in src_j:
                src_j = src_j['vector']
        elif 'observation' in source_demo and 'joint_state' in source_demo['observation']:
            src_j = source_demo['observation']['joint_state']
    return None if src_j is None else np.asarray(src_j, dtype=np.float32)


def _resolve_source_joint_action(source_demo: dict, demo_idx: int, ops: SourceParsingOps):
    src_j = None
    if ops.source_joint_action is not None:
        src_j = ops.source_joint_action
        if demo_idx > 0 and ops.episode_ends is not None:
            ends = ops.episode_ends
            start = 0 if demo_idx == 0 else ends[demo_idx - 1]
            end = ends[demo_idx]
            src_j = src_j[start:end]
    if src_j is None:
        if 'joint_action' in source_demo:
            src_j = source_demo['joint_action']
            if isinstance(src_j, dict) and 'vector' in src_j:
                src_j = src_j['vector']
        elif 'qpos' in source_demo:
            src_j = source_demo['qpos']
        elif 'observation' in source_demo and 'qpos' in source_demo['observation']:
            src_j = source_demo['observation']['qpos']
    return None if src_j is None else np.asarray(src_j, dtype=np.float32)


def _resolve_active_arm_for_source_demo(
    source_demo: dict,
    demo_idx: int,
    *,
    config: SourceParsingConfig,
    ops: SourceParsingOps,
) -> tuple[str, dict[str, Any]]:
    requested = str(config.active_arm or 'auto').lower()
    if requested in {'left', 'right'}:
        return requested, {
            'requested_active_arm': requested,
            'resolved_active_arm': requested,
            'resolution_source': 'config_explicit',
        }

    end_pose = np.asarray(source_demo.get('end_pose', None), dtype=np.float32)
    joint_action = _resolve_source_joint_action(source_demo, demo_idx, ops)
    single_arm_side = str(getattr(config, 'source_single_arm_active_side', '') or '').strip().lower()
    if single_arm_side in {'left', 'right'} and end_pose.ndim == 2 and end_pose.shape[1] == 7:
        return single_arm_side, {
            'requested_active_arm': requested,
            'resolved_active_arm': single_arm_side,
            'resolution_source': 'source_single_arm_active_side',
            'single_arm_endpose_dim': int(end_pose.shape[1]),
            'single_arm_joint_action_dim': None if joint_action is None or getattr(joint_action, 'ndim', 0) != 2 else int(joint_action.shape[1]),
        }

    left_joint_score = 0.0
    right_joint_score = 0.0
    if joint_action is not None and joint_action.ndim == 2 and joint_action.shape[1] >= 14:
        left_joint_score = _arm_joint_motion_score(joint_action[:, 0:6])
        right_joint_score = _arm_joint_motion_score(joint_action[:, 7:13])

    if left_joint_score > right_joint_score * 1.2:
        resolved = 'left'
        resolution_source = 'joint_action_motion'
    elif right_joint_score > left_joint_score * 1.2:
        resolved = 'right'
        resolution_source = 'joint_action_motion'
    else:
        end_pose = np.asarray(source_demo.get('end_pose', None), dtype=np.float32)
        left_endpose_score = _arm_endpose_motion_score(end_pose, 'left')
        right_endpose_score = _arm_endpose_motion_score(end_pose, 'right')
        if left_endpose_score > right_endpose_score * 1.2:
            resolved = 'left'
            resolution_source = 'endpose_motion_fallback'
        elif right_endpose_score > left_endpose_score * 1.2:
            resolved = 'right'
            resolution_source = 'endpose_motion_fallback'
        else:
            resolved = 'right'
            resolution_source = 'tie_default_right'
        return resolved, {
            'requested_active_arm': requested,
            'resolved_active_arm': resolved,
            'resolution_source': resolution_source,
            'left_joint_motion_score': float(left_joint_score),
            'right_joint_motion_score': float(right_joint_score),
            'left_endpose_motion_score': float(left_endpose_score),
            'right_endpose_motion_score': float(right_endpose_score),
        }

    return resolved, {
        'requested_active_arm': requested,
        'resolved_active_arm': resolved,
        'resolution_source': resolution_source,
        'left_joint_motion_score': float(left_joint_score),
        'right_joint_motion_score': float(right_joint_score),
    }


def _resolve_ee_xyz_slice(end_pose: np.ndarray, *, resolved_active_arm: str, fallback_slice: slice) -> slice:
    arr = np.asarray(end_pose)
    if arr.ndim == 2 and arr.shape[1] == 7:
        return slice(0, 3)
    if resolved_active_arm == 'left':
        return slice(0, 3)
    if arr.ndim == 2 and arr.shape[1] >= 10:
        return slice(7, 10)
    return fallback_slice


def _extract_active_ee_xyz_schedule(end_pose: np.ndarray, *, resolved_active_arm: str, fallback_slice: slice) -> np.ndarray:
    xyz_slice = _resolve_ee_xyz_slice(end_pose, resolved_active_arm=resolved_active_arm, fallback_slice=fallback_slice)
    return np.asarray(end_pose[:, xyz_slice], dtype=np.float32)


def _extract_active_ee_rotation_schedule(end_pose: np.ndarray, *, resolved_active_arm: str, rotation_format: str = 'auto') -> Optional[np.ndarray]:
    arr = np.asarray(end_pose, dtype=np.float32)
    if arr.ndim != 2:
        return None
    fmt = str(rotation_format or 'auto').strip().lower()
    quat_mode = fmt in {'quat_wxyz', 'quat_xyzw'}
    if arr.shape[1] == 7:
        if quat_mode:
            return np.asarray(arr[:, 3:7], dtype=np.float32)
        return np.asarray(arr[:, 3:6], dtype=np.float32)
    if resolved_active_arm == 'left':
        if quat_mode:
            if arr.shape[1] < 7:
                return None
            return np.asarray(arr[:, 3:7], dtype=np.float32)
        if arr.shape[1] < 6:
            return None
        return np.asarray(arr[:, 3:6], dtype=np.float32)
    if quat_mode:
        if arr.shape[1] < 14:
            return None
        return np.asarray(arr[:, 10:14], dtype=np.float32)
    if arr.shape[1] < 13:
        return None
    return np.asarray(arr[:, 10:13], dtype=np.float32)


def _extract_active_gripper_schedule(source_demo: dict, end_pose: np.ndarray, *, resolved_active_arm: str, config: SourceParsingConfig, ops: SourceParsingOps, demo_idx: int) -> Optional[np.ndarray]:
    joint_action = _resolve_source_joint_action(source_demo, demo_idx, ops)
    arr_end = np.asarray(end_pose, dtype=np.float32)
    gripper = None
    if joint_action is not None:
        arr_joint = np.asarray(joint_action, dtype=np.float32)
        if arr_joint.ndim == 2:
            if arr_joint.shape[1] == 7:
                gripper = np.asarray(arr_joint[:, 6], dtype=np.float32)
            elif resolved_active_arm == 'left' and arr_joint.shape[1] >= 7:
                gripper = np.asarray(arr_joint[:, 6], dtype=np.float32)
            elif resolved_active_arm == 'right' and arr_joint.shape[1] >= 14:
                gripper = np.asarray(arr_joint[:, 13], dtype=np.float32)
    if gripper is None:
        joint_state = _resolve_source_joint_state(source_demo, demo_idx, ops)
        if joint_state is not None:
            arr_state = np.asarray(joint_state, dtype=np.float32)
            if arr_state.ndim == 2:
                if arr_state.shape[1] == 7:
                    gripper = np.asarray(arr_state[:, 6], dtype=np.float32)
                elif resolved_active_arm == 'left' and arr_state.shape[1] >= 7:
                    gripper = np.asarray(arr_state[:, 6], dtype=np.float32)
                elif resolved_active_arm == 'right' and arr_state.shape[1] >= 14:
                    gripper = np.asarray(arr_state[:, 13], dtype=np.float32)
    if gripper is None and arr_end.ndim == 2:
        if arr_end.shape[1] == 7:
            rotation_format = str(getattr(config, 'source_endpose_rotation_format', '') or '').strip().lower()
            if rotation_format not in {'quat_wxyz', 'quat_xyzw'}:
                gripper = np.asarray(arr_end[:, 6], dtype=np.float32)
        elif resolved_active_arm == 'left' and arr_end.shape[1] >= 7:
            gripper = np.asarray(arr_end[:, 6], dtype=np.float32)
        elif resolved_active_arm == 'right' and arr_end.shape[1] >= 14:
            gripper = np.asarray(arr_end[:, 13], dtype=np.float32)
    if gripper is None:
        return None
    gripper = np.asarray(gripper, dtype=np.float32).reshape(-1)
    if bool(getattr(config, 'source_single_arm_gripper_invert', False)) and arr_end.ndim == 2 and arr_end.shape[1] == 7:
        gripper = 1.0 - gripper
    return gripper


def _build_role_keyframe_observation(
    role: str,
    *,
    source_demo_idx: int,
    frame_idx: int,
    point_cloud: np.ndarray,
    bbox: np.ndarray,
    semantic: str,
) -> RoleKeyframeObservation:
    return RoleKeyframeObservation(
        role=str(role),
        frame_idx=int(frame_idx),
        point_cloud=np.asarray(point_cloud, dtype=np.float32),
        bbox=np.asarray(bbox, dtype=np.float32),
        source_demo_idx=int(source_demo_idx),
        meta={
            'semantic': str(semantic),
        },
    )


def _build_role_modeling_input(
    role: str,
    *,
    source_demo_idx: int,
    keyframe: RoleKeyframeObservation,
    selection_scene_pcd: np.ndarray,
    semantic: str,
) -> RoleModelingInput:
    return RoleModelingInput(
        role=str(role),
        keyframe=keyframe,
        selection_scene_pcd=np.asarray(selection_scene_pcd, dtype=np.float32),
        source_demo_idx=int(source_demo_idx),
        meta={
            'semantic': str(semantic),
        },
    )


def resolve_one_stage_frames(
    pcds: np.ndarray,
    demo_idx: int,
    ee_poses: np.ndarray,
    *,
    config: SourceParsingConfig,
    ops: SourceParsingOps,
) -> OneStageFrames:
    """Resolve one-stage frames from either manual mainline spec or auto backend."""
    if config.use_manual_frames:
        return OneStageFrames(skill_1=int(config.manual_parsing_frames['skill-1']))
    return OneStageFrames(skill_1=int(ops.infer_one_stage_frames(pcds, demo_idx, ee_poses)))


def resolve_multi_stage_frames(
    pcds: np.ndarray,
    demo_idx: int,
    ee_poses: np.ndarray,
    *,
    config: SourceParsingConfig,
    ops: SourceParsingOps,
) -> MultiStageFrames:
    """Resolve multi-stage frames from either manual mainline spec or auto backend."""
    if config.use_manual_frames:
        return MultiStageFrames(
            skill_1=int(config.manual_parsing_frames['skill-1']),
            motion_2=int(config.manual_parsing_frames['motion-2']),
            skill_2=int(config.manual_parsing_frames['skill-2']),
            motion_3=None if config.manual_parsing_frames.get('motion-3', None) is None else int(config.manual_parsing_frames['motion-3']),
        )

    skill_1_frame, motion_2_frame, skill_2_frame = ops.infer_multi_stage_frames(pcds, demo_idx, ee_poses)
    return MultiStageFrames(
        skill_1=int(skill_1_frame),
        motion_2=int(motion_2_frame),
        skill_2=int(skill_2_frame),
        motion_3=None,
    )


def _mapping_from_config_node(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    try:
        from omegaconf import OmegaConf
        if OmegaConf.is_config(value):
            return dict(OmegaConf.to_container(value, resolve=True) or {})
    except Exception:
        pass
    try:
        return dict(value)
    except Exception:
        return {}


def _resolve_annotated_stage_plan(config: SourceParsingConfig, total_frames: int) -> tuple[MultiStageFrames | None, stage_plan.StagePlan | None]:
    annotations = _mapping_from_config_node(getattr(config, 'source_stage_annotations', None))
    if str(config.source_name or '').strip().lower() != 'bbhd_realworld' or not annotations:
        return None, None
    grasp = _mapping_from_config_node(annotations.get('grasp'))
    interact = _mapping_from_config_node(annotations.get('interact'))
    recover = _mapping_from_config_node(annotations.get('recover'))
    grasp_range = list(grasp.get('source_range') or [])
    interact_range = list(interact.get('source_range') or [])
    if len(grasp_range) != 2 or len(interact_range) != 2:
        return None, None
    attach_start = int(grasp.get('attach_start'))
    recover_target_frame = int(recover.get('target_frame'))
    plan = stage_plan.build_annotated_four_stage_plan(
        grasp_start=int(grasp_range[0]),
        grasp_end_inclusive=int(grasp_range[1]),
        attach_start=attach_start,
        interact_start=int(interact_range[0]),
        interact_end_inclusive=int(interact_range[1]),
        recover_target_frame=recover_target_frame,
        total_frames=int(total_frames),
    )
    frames = MultiStageFrames(
        skill_1=int(plan.skill_1.start),
        motion_2=int(plan.motion_2.start),
        skill_2=int(plan.skill_2.start),
        motion_3=None if plan.motion_3 is None else int(plan.motion_3.start),
    )
    return frames, plan


resolve_two_stage_frames = resolve_multi_stage_frames


def parse_one_stage_source_demo(
    demo_idx: int,
    *,
    config: SourceParsingConfig,
    ops: SourceParsingOps,
) -> ParsedSourceDemo:
    """Parse a one-stage source episode into a structured object."""
    source_demo = ops.get_episode(demo_idx)
    pcds = source_demo['point_cloud']
    end_pose = source_demo['end_pose']
    resolved_active_arm, arm_resolution_meta = _resolve_active_arm_for_source_demo(
        source_demo,
        demo_idx,
        config=config,
        ops=ops,
    )
    ee_poses = _extract_active_ee_xyz_schedule(end_pose, resolved_active_arm=resolved_active_arm, fallback_slice=config.ee_xyz_slice)
    source_ee_rotation_schedule = _extract_active_ee_rotation_schedule(
        end_pose,
        resolved_active_arm=resolved_active_arm,
        rotation_format=config.source_endpose_rotation_format,
    )
    source_gripper_schedule = _extract_active_gripper_schedule(source_demo, end_pose, resolved_active_arm=resolved_active_arm, config=config, ops=ops, demo_idx=demo_idx)

    frames = resolve_one_stage_frames(pcds, demo_idx, ee_poses, config=config, ops=ops)

    object_pcd = ops.get_masked_pcd(pcds[0], demo_idx, 'object')
    # Keep the legacy relaxed bbox semantics for mask-derived geometry.
    # Later stages recover object points via bbox splitting rather than by
    # rerunning SAM every frame, so losing this margin can create seams along
    # block edges and hurts downstream mesh-oriented enhancement quality.
    object_bbox = ops.pcd_bbox(object_pcd)
    object_keyframe = _build_role_keyframe_observation(
        'object',
        source_demo_idx=demo_idx,
        frame_idx=0,
        point_cloud=object_pcd,
        bbox=object_bbox,
        semantic='object-keyframe-frame0',
    )
    object_modeling_input = _build_role_modeling_input(
        'object',
        source_demo_idx=demo_idx,
        keyframe=object_keyframe,
        selection_scene_pcd=pcds[0],
        semantic='object-modeling-input-frame0',
    )

    return ParsedSourceDemo(
        source_demo_idx=demo_idx,
        source_demo=source_demo,
        point_clouds=pcds,
        end_pose=end_pose,
        ee_poses=ee_poses,
        source_ee_xyz_schedule=ee_poses,
        source_ee_rotation_schedule=source_ee_rotation_schedule,
        source_endpose_rotation_format=str(config.source_endpose_rotation_format),
        source_gripper_schedule=source_gripper_schedule,
        source_joint_state=_resolve_source_joint_state(source_demo, demo_idx, ops),
        resolved_active_arm=str(resolved_active_arm),
        frames=frames,
        stages=stage_plan.build_one_stage_plan(frames.skill_1, len(end_pose)),
        object_pcd=object_pcd,
        object_bbox=object_bbox,
        object_keyframe=object_keyframe,
        object_modeling_input=object_modeling_input,
        seed_qpos=_extract_seed_qpos(source_demo, demo_idx, resolved_active_arm=resolved_active_arm, ops=ops),
        arm_resolution_meta=arm_resolution_meta,
    )


def _empty_role_keyframe(role: str, *, source_demo_idx: int, point_cloud: np.ndarray, semantic: str) -> RoleKeyframeObservation:
    empty = np.zeros((0, int(point_cloud.shape[1]) if getattr(point_cloud, 'ndim', 0) == 2 else 6), dtype=np.float32)
    bbox = np.zeros((2, 3), dtype=np.float32)
    return _build_role_keyframe_observation(
        role,
        source_demo_idx=source_demo_idx,
        frame_idx=0,
        point_cloud=empty,
        bbox=bbox,
        semantic=semantic,
    )


def _is_robot_only_cbpp_realworld_conveyor_pick(config: SourceParsingConfig) -> bool:
    return (
        bool(config.robot_only_debug_pointcloud)
        and _is_cbpp_realworld_conveyor_pick_name(config.source_name)
    )


def parse_multi_stage_source_demo(
    demo_idx: int,
    *,
    config: SourceParsingConfig,
    ops: SourceParsingOps,
) -> Optional[ParsedSourceDemo]:
    """Parse a multi-stage source episode into a structured object."""
    source_demo = ops.get_episode(demo_idx)
    pcds = source_demo['point_cloud']
    end_pose = source_demo['end_pose']
    resolved_active_arm, arm_resolution_meta = _resolve_active_arm_for_source_demo(
        source_demo,
        demo_idx,
        config=config,
        ops=ops,
    )
    ee_poses = _extract_active_ee_xyz_schedule(end_pose, resolved_active_arm=resolved_active_arm, fallback_slice=config.ee_xyz_slice)
    source_ee_rotation_schedule = _extract_active_ee_rotation_schedule(
        end_pose,
        resolved_active_arm=resolved_active_arm,
        rotation_format=config.source_endpose_rotation_format,
    )
    source_gripper_schedule = _extract_active_gripper_schedule(source_demo, end_pose, resolved_active_arm=resolved_active_arm, config=config, ops=ops, demo_idx=demo_idx)

    annotated_frames, annotated_plan = _resolve_annotated_stage_plan(config, len(end_pose))
    frames = annotated_frames or resolve_multi_stage_frames(pcds, demo_idx, ee_poses, config=config, ops=ops)

    object_pcd = ops.get_masked_pcd(pcds[0], demo_idx, 'object')
    target_pcd = ops.get_masked_pcd(pcds[0], demo_idx, 'target')
    selection_scene_pcd = pcds[0]
    if _uses_realworld_rgbd_mask_icp_name(config.source_name):
        if ops.get_rgbd_mask_pcd is None or ops.get_rgbd_full_scene_pcd is None:
            raise RuntimeError('真机 RGB-D mask ICP 需要 RGB-D mask provider。')
        object_pcd = ops.get_rgbd_mask_pcd(demo_idx, 'object', 0)
        target_pcd = ops.get_rgbd_mask_pcd(demo_idx, 'target', 0)
        selection_scene_pcd = ops.get_rgbd_full_scene_pcd(0)
    robot_only_cbpp_realworld_conveyor_pick = _is_robot_only_cbpp_realworld_conveyor_pick(config)
    if object_pcd is None or object_pcd.shape[0] == 0 or target_pcd is None or target_pcd.shape[0] == 0:
        if not robot_only_cbpp_realworld_conveyor_pick:
            cprint(f"[WARN] 跳过源示例 {demo_idx}：SAM mask 过滤后物体/目标点云为空。", 'yellow')
            return None
        cprint(
            f"[INFO] CBPP conveyor-pick robot-only 模式忽略空 object/target mask：demo={demo_idx}",
            'cyan',
        )
        object_keyframe = _empty_role_keyframe(
            'object',
            source_demo_idx=demo_idx,
            point_cloud=pcds[0],
            semantic='robot-only-cbpp-realworld-conveyor-pick-empty-object',
        )
        target_keyframe = _empty_role_keyframe(
            'target',
            source_demo_idx=demo_idx,
            point_cloud=pcds[0],
            semantic='robot-only-cbpp-realworld-conveyor-pick-empty-target',
        )
        return ParsedSourceDemo(
            source_demo_idx=demo_idx,
            source_demo=source_demo,
            point_clouds=pcds,
            end_pose=end_pose,
            ee_poses=ee_poses,
            source_ee_xyz_schedule=ee_poses,
            source_ee_rotation_schedule=source_ee_rotation_schedule,
            source_gripper_schedule=source_gripper_schedule,
            source_joint_state=_resolve_source_joint_state(source_demo, demo_idx, ops),
            resolved_active_arm=str(resolved_active_arm),
            frames=frames,
            stages=annotated_plan or stage_plan.build_multi_stage_plan(
                frames.skill_1,
                frames.motion_2,
                frames.skill_2,
                len(end_pose),
                motion_3_frame=frames.motion_3,
            ),
            object_pcd=object_keyframe.point_cloud,
            object_bbox=object_keyframe.bbox,
            object_keyframe=object_keyframe,
            object_modeling_input=None,
            target_pcd=target_keyframe.point_cloud,
            target_bbox=target_keyframe.bbox,
            target_keyframe=target_keyframe,
            target_modeling_input=None,
            seed_qpos=_extract_seed_qpos(source_demo, demo_idx, resolved_active_arm=resolved_active_arm, ops=ops),
            arm_resolution_meta={
                **dict(arm_resolution_meta),
                'robot_only_cbpp_realworld_conveyor_pick_mask_gate_bypassed': True,
            },
        )

    object_bbox = ops.pcd_bbox(object_pcd, relax=False) if _uses_realworld_rgbd_mask_icp_name(config.source_name) else ops.pcd_bbox(object_pcd)
    target_bbox = ops.pcd_bbox(target_pcd, relax=False) if _uses_realworld_rgbd_mask_icp_name(config.source_name) else ops.pcd_bbox(target_pcd)

    object_keyframe = _build_role_keyframe_observation(
        'object',
        source_demo_idx=demo_idx,
        frame_idx=0,
        point_cloud=object_pcd,
        bbox=object_bbox,
        semantic='object-keyframe-frame0',
    )
    object_modeling_input = _build_role_modeling_input(
        'object',
        source_demo_idx=demo_idx,
        keyframe=object_keyframe,
        selection_scene_pcd=selection_scene_pcd,
        semantic='object-modeling-input-frame0',
    )
    target_keyframe = _build_role_keyframe_observation(
        'target',
        source_demo_idx=demo_idx,
        frame_idx=0,
        point_cloud=target_pcd,
        bbox=target_bbox,
        semantic='bbhl-target-keyframe-frame0',
    )
    target_modeling_input = _build_role_modeling_input(
        'target',
        source_demo_idx=demo_idx,
        keyframe=target_keyframe,
        selection_scene_pcd=selection_scene_pcd,
        semantic='bbhl-target-modeling-input-frame0',
    )

    return ParsedSourceDemo(
        source_demo_idx=demo_idx,
        source_demo=source_demo,
        point_clouds=pcds,
        end_pose=end_pose,
        ee_poses=ee_poses,
        source_ee_xyz_schedule=ee_poses,
        source_ee_rotation_schedule=source_ee_rotation_schedule,
        source_endpose_rotation_format=str(config.source_endpose_rotation_format),
        source_gripper_schedule=source_gripper_schedule,
        source_joint_state=_resolve_source_joint_state(source_demo, demo_idx, ops),
        resolved_active_arm=str(resolved_active_arm),
        frames=frames,
        stages=annotated_plan or stage_plan.build_multi_stage_plan(
            frames.skill_1,
            frames.motion_2,
            frames.skill_2,
            len(end_pose),
            motion_3_frame=frames.motion_3,
        ),
        object_pcd=object_pcd,
        object_bbox=object_bbox,
        object_keyframe=object_keyframe,
        object_modeling_input=object_modeling_input,
        target_pcd=target_pcd,
        target_bbox=target_bbox,
        target_keyframe=target_keyframe,
        target_modeling_input=target_modeling_input,
        seed_qpos=_extract_seed_qpos(source_demo, demo_idx, resolved_active_arm=resolved_active_arm, ops=ops),
        arm_resolution_meta=arm_resolution_meta,
    )


parse_two_stage_source_demo = parse_multi_stage_source_demo
