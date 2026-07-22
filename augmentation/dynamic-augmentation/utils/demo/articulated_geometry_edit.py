"""Articulated role-geometry helpers for robot-style multi-link assets.

This module extends the single-rigid-role middle layer with a conservative,
opt-in articulated variant. The first landing target is mechanical-arm point
cloud synthesis where one role is composed of multiple links whose world-space
poses vary over time.

Current scope intentionally stays narrow:

1. build canonical per-link point-cloud assets
2. materialize world-space link/frame states from either explicit link schedules
   or a provided FK callback
3. expose merged articulated frame states that can be consumed by scene_edit

It does *not* yet decide task semantics, scene-removal policy, or observation
visibility deployment.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np
import trimesh

from ..ik import ik_utils
from . import geometry_enhancement, role_geometry_edit


@dataclass(frozen=True)
class RenderableArticulatedLinkMesh:
    """Renderable link mesh kept alongside the sampled link cloud."""

    mesh_path: str
    mesh_local: Any
    fallback_rgb: Optional[np.ndarray] = None
    color_override_rgb: Optional[np.ndarray] = None
    require_embedded_color: bool = False
    source_visual_path: Optional[str] = None
    source_visual_local_from_mesh: Optional[np.ndarray] = None
    source_visual_scale: Optional[np.ndarray] = None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ArticulatedRoleLinkAsset:
    """Canonical local point cloud for one articulated link."""

    link_name: str
    point_cloud_local: np.ndarray
    joint_name: Optional[str] = None
    local_from_link: Optional[np.ndarray] = None
    renderable_mesh: RenderableArticulatedLinkMesh | None = None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ArticulatedRoleAsset:
    """Multi-link role asset shared across an episode."""

    role: str
    links: tuple[ArticulatedRoleLinkAsset, ...]
    joint_names: tuple[str, ...] = ()
    anchor_frame_idx: int = 0
    active_arm: Optional[str] = None
    base_from_anchor: Optional[np.ndarray] = None
    meta: dict[str, Any] = field(default_factory=dict)

    def link_names(self) -> tuple[str, ...]:
        return tuple(link.link_name for link in self.links)


@dataclass(frozen=True)
class ArticulatedRoleEditSpec:
    """Edit-time spec for articulated role materialization."""

    role: str
    frame_count: int
    edit_mode: str = 'explicit_world_link_transform_schedule'
    link_transform_schedule: Optional[dict[str, np.ndarray]] = None
    joint_state_schedule: Optional[np.ndarray] = None
    base_pose_schedule: Optional[np.ndarray] = None
    attachment: Optional[str] = None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ArticulatedRoleEditRequest:
    asset: ArticulatedRoleAsset
    spec: ArticulatedRoleEditSpec


@dataclass(frozen=True)
class ArticulatedRoleLinkFrameState:
    role: str
    link_name: str
    frame_idx: int
    point_cloud_world: np.ndarray
    world_from_link: np.ndarray
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ArticulatedRoleFrameState:
    role: str
    frame_idx: int
    merged_point_cloud_world: np.ndarray
    link_states: tuple[ArticulatedRoleLinkFrameState, ...]
    base_world_pose: Optional[np.ndarray] = None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class ArticulatedRoleEditReport:
    success: bool
    stage: str = 'not_run'
    reason: str = ''
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            'success': bool(self.success),
            'stage': str(self.stage),
            'reason': str(self.reason),
            'metrics': dict(self.metrics),
        }


@dataclass
class ArticulatedRoleEditResult:
    role: str
    frame_states: list[ArticulatedRoleFrameState]
    report: ArticulatedRoleEditReport

    def world_point_clouds(self) -> list[np.ndarray]:
        return [state.merged_point_cloud_world for state in self.frame_states]


def _identity_transform() -> np.ndarray:
    return np.eye(4, dtype=np.float32)


def _as_numpy_pcd(pcd: np.ndarray) -> np.ndarray:
    arr = np.asarray(pcd)
    if arr.ndim != 2:
        raise ValueError(f'point cloud 维度非法：{arr.shape}')
    if arr.shape[1] < 3:
        raise ValueError(f'point cloud 至少需要 xyz 三列：{arr.shape}')
    if arr.shape[1] < 6:
        out = np.zeros((arr.shape[0], 6), dtype=np.float32)
        out[:, :arr.shape[1]] = arr.astype(np.float32)
        return out
    return arr[:, :6].astype(np.float32)


def _normalize_single_transform(transform: Optional[np.ndarray | Sequence[float]]) -> np.ndarray:
    if transform is None:
        return _identity_transform()
    arr = np.asarray(transform, dtype=np.float32)
    if arr.shape == (7,):
        return ik_utils.pose7_to_matrix(arr).astype(np.float32)
    if arr.shape != (4, 4):
        raise ValueError(f'transform shape 非法：{arr.shape}，期望 (4,4)')
    return arr.astype(np.float32)


def _normalize_transform_schedule(
    transform_schedule: Optional[np.ndarray | Sequence[np.ndarray]],
    *,
    frame_count: int,
) -> np.ndarray:
    if frame_count < 0:
        raise ValueError(f'frame_count 非法：{frame_count}')
    if transform_schedule is None:
        return np.repeat(_identity_transform()[None, ...], int(frame_count), axis=0)

    schedule = np.asarray(transform_schedule, dtype=np.float32)
    if schedule.shape == (4, 4):
        return np.repeat(schedule[None, ...], int(frame_count), axis=0)
    if schedule.shape == (7,):
        single = _normalize_single_transform(schedule)
        return np.repeat(single[None, ...], int(frame_count), axis=0)
    if schedule.ndim == 2 and schedule.shape == (int(frame_count), 7):
        return np.stack([_normalize_single_transform(row) for row in schedule], axis=0).astype(np.float32)
    if schedule.shape != (int(frame_count), 4, 4):
        raise ValueError(
            f'transform_schedule shape 非法：{schedule.shape}，期望 (4,4) 或 ({frame_count},4,4)'
        )
    return schedule.astype(np.float32)


def _resolve_active_arm(asset: ArticulatedRoleAsset, ctx) -> str:
    side = asset.active_arm
    if side is None and ctx is not None:
        side = getattr(ctx, 'active_arm', None)
    side = str(side or 'right').lower()
    if side not in {'left', 'right'}:
        side = 'right'
    return side


def _resolve_arm_joint_names(asset: ArticulatedRoleAsset, ctx) -> tuple[str, ...]:
    if asset.joint_names:
        return tuple(str(name) for name in asset.joint_names)
    names = getattr(ctx, 'ik_revolute_joint_names', None) if ctx is not None else None
    if names is None:
        raise ValueError('articulated FK 缺少 joint_names，且 ctx 中无 ik_revolute_joint_names。')
    return tuple(str(name) for name in names)


def _extract_arm_joint_state(joint_state: np.ndarray, *, active_arm: str, arm_dof: int) -> tuple[np.ndarray, float | None, str]:
    arr = np.asarray(joint_state, dtype=np.float32).reshape(-1)
    if arr.shape[0] == arm_dof:
        return arr.astype(np.float32), None, 'arm_only'
    if arr.shape[0] == arm_dof + 1:
        return arr[:arm_dof].astype(np.float32), float(arr[arm_dof]), 'arm_plus_gripper'

    dual_size = arm_dof * 2 + 2
    if arr.shape[0] >= dual_size:
        if active_arm == 'left':
            return arr[:arm_dof].astype(np.float32), float(arr[arm_dof]), 'robottwin_dual_arm'
        right_offset = arm_dof + 1
        return (
            arr[right_offset:right_offset + arm_dof].astype(np.float32),
            float(arr[dual_size - 1]),
            'robottwin_dual_arm',
        )

    if arr.shape[0] > arm_dof:
        return arr[:arm_dof].astype(np.float32), float(arr[arm_dof]), 'prefix_arm_plus_gripper'
    raise ValueError(f'joint_state 维度不足以提取 {active_arm} 臂关节：{arr.shape}')


def _resolve_urdf_path(asset: ArticulatedRoleAsset, ctx) -> str:
    path = asset.meta.get('urdf_path', None)
    if path is None and ctx is not None:
        path = ik_utils.resolve_ctx_urdf_path(ctx, getattr(asset, 'active_arm', None))
    if path is None:
        raise ValueError('articulated FK 缺少 urdf_path。')
    return str(path)


def _maybe_load_robottwin_embodiment_config(asset: ArticulatedRoleAsset, ctx, urdf_path: str):
    config_path = asset.meta.get('embodiment_config_path', None)
    if config_path is None and ctx is not None:
        config_path = getattr(ctx, 'embodiment_config_path', None)
    if config_path is None:
        candidate = os.path.join(os.path.dirname(str(urdf_path)), 'config.yml')
        if os.path.exists(candidate):
            config_path = candidate
    if config_path is None:
        return None
    try:
        return ik_utils.load_robottwin_embodiment_config(str(config_path))
    except Exception:
        return None


def _resolve_gripper_joint_targets(
    *,
    asset: ArticulatedRoleAsset,
    ctx,
    active_arm: str,
    urdf_path: str,
    gripper_value: float | None,
) -> tuple[dict[str, float], dict[str, Any]]:
    if gripper_value is None:
        return {}, {'gripper_joint_source': 'none'}

    explicit = dict(asset.meta.get('gripper_joint_targets', {}) or {})
    if explicit:
        return (
            {str(name): float(value) for name, value in explicit.items()},
            {'gripper_joint_source': 'asset_meta_explicit'},
        )

    embodiment_cfg = _maybe_load_robottwin_embodiment_config(asset, ctx, urdf_path)
    if embodiment_cfg is None or embodiment_cfg.gripper_scale is None:
        return {}, {'gripper_joint_source': 'missing_embodiment_config'}

    side_index = 0 if active_arm == 'left' else 1
    if side_index >= len(embodiment_cfg.gripper_joint_sets):
        return {}, {'gripper_joint_source': 'missing_gripper_joint_set'}

    joint_specs = embodiment_cfg.gripper_joint_sets[side_index]
    if not joint_specs:
        return {}, {'gripper_joint_source': 'empty_gripper_joint_set'}

    scale_min, scale_max = embodiment_cfg.gripper_scale
    real_gripper_val = float(scale_min) + float(gripper_value) * float(scale_max - scale_min)
    targets = {
        spec.joint_name: real_gripper_val * float(spec.multiplier) + float(spec.offset)
        for spec in joint_specs
    }
    return (
        targets,
        {
            'gripper_joint_source': 'robottwin_embodiment_config',
            'gripper_joint_names': list(targets.keys()),
            'gripper_value_normalized': float(gripper_value),
            'gripper_value_real': float(real_gripper_val),
            'gripper_scale': [float(scale_min), float(scale_max)],
        },
    )


def _resolve_world_from_base(
    asset: ArticulatedRoleAsset,
    *,
    active_arm: str,
    ctx,
    base_world_pose: np.ndarray | None,
) -> np.ndarray:
    if base_world_pose is not None:
        world_from_anchor = _normalize_single_transform(base_world_pose).astype(np.float64)
        return world_from_anchor @ _normalize_single_transform(asset.base_from_anchor).astype(np.float64)

    pose7 = None
    if ctx is not None:
        pose7 = getattr(ctx, f'ik_robot_pose_{active_arm}', None)
    if pose7 is None:
        return _normalize_single_transform(asset.base_from_anchor).astype(np.float64)
    return ik_utils.pose7_to_matrix(pose7) @ _normalize_single_transform(asset.base_from_anchor).astype(np.float64)


def _resolve_side_ik_params(ctx, active_arm: str) -> tuple[np.ndarray, np.ndarray, float, float, bool]:
    if ctx is None:
        raise ValueError('需要 ctx 以解析 DynamicAug IK 参数。')
    if active_arm == 'left':
        global_trans = np.asarray(getattr(ctx, 'ik_global_trans_matrix_left', np.eye(3)), dtype=np.float64).reshape(3, 3)
        delta = np.asarray(getattr(ctx, 'ik_delta_matrix_left', np.eye(3)), dtype=np.float64).reshape(3, 3)
        bias = float(getattr(ctx, 'ik_gripper_bias_left', 0.0))
    else:
        global_trans = np.asarray(getattr(ctx, 'ik_global_trans_matrix_right', np.eye(3)), dtype=np.float64).reshape(3, 3)
        delta = np.asarray(getattr(ctx, 'ik_delta_matrix_right', np.eye(3)), dtype=np.float64).reshape(3, 3)
        bias = float(getattr(ctx, 'ik_gripper_bias_right', 0.0))
    offset = float(getattr(ctx, 'ik_gripper_offset', 0.12))
    is_endpose = bool(getattr(ctx, 'ik_is_endpose', True))
    return global_trans, delta, bias, offset, is_endpose


def _extract_expected_endpose_row(spec: ArticulatedRoleEditSpec, frame_idx: int) -> np.ndarray | None:
    for key in ('endpose_schedule', 'expected_endpose_schedule'):
        value = spec.meta.get(key, None)
        if value is None:
            continue
        arr = np.asarray(value, dtype=np.float64)
        if arr.ndim != 2 or frame_idx < 0 or frame_idx >= arr.shape[0]:
            continue
        return arr[frame_idx]
    return None


def _slice_endpose_row(endpose_row: np.ndarray, *, active_arm: str, ctx=None) -> tuple[np.ndarray, np.ndarray, float | None]:
    row = np.asarray(endpose_row, dtype=np.float64).reshape(-1)
    rotation_format = str(getattr(ctx, 'source_endpose_rotation_format', 'auto') or 'auto').strip().lower() if ctx is not None else 'auto'
    if rotation_format == 'quat_wxyz':
        if row.shape[0] == 7:
            quat = row[3:7]
            quat_norm = float(np.linalg.norm(quat))
            if quat_norm <= 1e-12:
                rot = np.eye(3, dtype=np.float64)
            else:
                rot = ik_utils.quat2mat(quat / quat_norm)
            return row[0:3], ik_utils.rot_to_euler_xyz(rot), None
        if active_arm == 'left':
            if row.shape[0] < 7:
                raise ValueError(f'endpose 行维度不足：{row.shape}')
            quat = row[3:7]
            quat_norm = float(np.linalg.norm(quat))
            if quat_norm <= 1e-12:
                rot = np.eye(3, dtype=np.float64)
            else:
                rot = ik_utils.quat2mat(quat / quat_norm)
            return row[0:3], ik_utils.rot_to_euler_xyz(rot), None
        if row.shape[0] < 14:
            raise ValueError(f'endpose 行维度不足：{row.shape}')
        quat = row[10:14]
        quat_norm = float(np.linalg.norm(quat))
        if quat_norm <= 1e-12:
            rot = np.eye(3, dtype=np.float64)
        else:
            rot = ik_utils.quat2mat(quat / quat_norm)
        return row[7:10], ik_utils.rot_to_euler_xyz(rot), None
    if active_arm == 'left':
        if row.shape[0] < 6:
            raise ValueError(f'endpose 行维度不足：{row.shape}')
        grip = float(row[6]) if row.shape[0] >= 7 else None
        return row[0:3], row[3:6], grip
    if row.shape[0] < 13:
        raise ValueError(f'endpose 行维度不足：{row.shape}')
    grip = float(row[13]) if row.shape[0] >= 14 else None
    return row[7:10], row[10:13], grip


def build_demogen_articulated_fk_provider(ctx=None) -> Callable[..., Mapping[str, Any]]:
    """Build a FK provider aligned with DynamicAug IK / RoboTwin endpose semantics."""

    def _provider(*, asset: ArticulatedRoleAsset, frame_idx: int, joint_state: np.ndarray, base_world_pose: np.ndarray | None = None, spec: ArticulatedRoleEditSpec | None = None, ctx=None):
        provider_ctx = ctx
        active_arm = _resolve_active_arm(asset, provider_ctx)
        arm_joint_names = _resolve_arm_joint_names(asset, provider_ctx)
        arm_joint_state, gripper_value, joint_state_layout = _extract_arm_joint_state(
            joint_state,
            active_arm=active_arm,
            arm_dof=len(arm_joint_names),
        )

        urdf_path = _resolve_urdf_path(asset, provider_ctx)
        urdf_tree = ik_utils.parse_urdf_kinematic_tree(urdf_path)
        joint_positions_by_name = {
            joint_name: float(joint_value)
            for joint_name, joint_value in zip(arm_joint_names, arm_joint_state.tolist())
        }
        gripper_joint_targets, gripper_meta = _resolve_gripper_joint_targets(
            asset=asset,
            ctx=provider_ctx,
            active_arm=active_arm,
            urdf_path=urdf_path,
            gripper_value=gripper_value,
        )
        joint_positions_by_name.update(gripper_joint_targets)
        base_from_link = ik_utils.compute_link_transforms_from_joint_positions(
            urdf_tree,
            joint_positions_by_name,
            root_link=urdf_tree.root_link,
        )
        world_from_base = _resolve_world_from_base(
            asset,
            active_arm=active_arm,
            ctx=provider_ctx,
            base_world_pose=base_world_pose,
        )

        aliases = {
            str(key): str(value)
            for key, value in dict(asset.meta.get('link_name_aliases', {}) or {}).items()
        }
        link_transforms: dict[str, np.ndarray] = {}
        missing_links: list[str] = []
        for link in asset.links:
            lookup_name = aliases.get(str(link.link_name), str(link.link_name))
            base_tf = base_from_link.get(lookup_name, None)
            if base_tf is None:
                missing_links.append(str(link.link_name))
                continue
            link_transforms[str(link.link_name)] = (world_from_base @ np.asarray(base_tf, dtype=np.float64)).astype(np.float32)

        fk_meta: dict[str, Any] = {
            'active_arm': active_arm,
            'arm_joint_names': list(arm_joint_names),
            'joint_state_layout': joint_state_layout,
            'gripper_value': gripper_value,
            'world_from_base': world_from_base.astype(np.float32),
            **gripper_meta,
        }
        if missing_links:
            fk_meta['missing_link_names'] = missing_links

        expected_endpose = _extract_expected_endpose_row(spec, frame_idx) if spec is not None else None
        ee_link_name = str(asset.meta.get('ee_link_name', None) or getattr(provider_ctx, 'ik_end_link_name', ''))
        ee_lookup_name = aliases.get(ee_link_name, ee_link_name)
        if expected_endpose is not None and ee_lookup_name in base_from_link and provider_ctx is not None:
            global_trans, delta, bias, offset, is_endpose = _resolve_side_ik_params(provider_ctx, active_arm)
            world_from_ee = world_from_base @ np.asarray(base_from_link[ee_lookup_name], dtype=np.float64)
            world_from_endpose = ik_utils.compose_world_endpose_transform(
                world_from_ee=world_from_ee,
                global_trans_matrix=global_trans,
                delta_matrix=delta,
                gripper_bias=bias,
                gripper_offset=offset,
                is_endpose=is_endpose,
            )
            exp_pos, exp_rpy, exp_gripper = _slice_endpose_row(expected_endpose, active_arm=active_arm, ctx=provider_ctx)
            exp_rot = ik_utils.euler_xyz_to_rot(float(exp_rpy[0]), float(exp_rpy[1]), float(exp_rpy[2]))
            actual_endpose_xyz = np.asarray(world_from_endpose[:3, 3], dtype=np.float64)
            actual_endpose_rpy = np.asarray(ik_utils.rot_to_euler_xyz(world_from_endpose[:3, :3]), dtype=np.float64)
            fk_meta['endpose_consistency'] = {
                'position_l2': float(np.linalg.norm(actual_endpose_xyz - exp_pos)),
                'rotation_geodesic_rad': ik_utils.rotation_geodesic_distance(world_from_endpose[:3, :3], exp_rot),
                'expected_gripper': exp_gripper,
                'joint_action_gripper': gripper_value,
                'ee_link_name': ee_link_name,
                'actual_endpose_xyz': [float(x) for x in actual_endpose_xyz.tolist()],
                'actual_endpose_rpy': [float(x) for x in actual_endpose_rpy.tolist()],
            }

        return {
            'link_transforms': link_transforms,
            **fk_meta,
        }

    return _provider


def _normalize_joint_state_schedule(joint_state_schedule: np.ndarray | Sequence[np.ndarray], *, frame_count: int) -> np.ndarray:
    arr = np.asarray(joint_state_schedule, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        raise ValueError(f'joint_state_schedule 维度非法：{arr.shape}')
    if int(arr.shape[0]) != int(frame_count):
        raise ValueError(
            f'joint_state_schedule 帧数非法：{arr.shape[0]}，期望 {frame_count}'
        )
    return arr.astype(np.float32)


def _apply_transform_xyz(xyz: np.ndarray, transform: np.ndarray) -> np.ndarray:
    xyz = np.asarray(xyz, dtype=np.float64)
    tf = np.asarray(transform, dtype=np.float64).reshape(4, 4)
    return xyz @ tf[:3, :3].T + tf[:3, 3]


def _transform_pcd(pcd: np.ndarray, transform: np.ndarray) -> np.ndarray:
    arr = _as_numpy_pcd(pcd)
    out = arr.copy()
    out[:, :3] = _apply_transform_xyz(arr[:, :3], transform).astype(np.float32)
    return out


def build_articulated_link_asset(
    link_name: str,
    point_cloud_local: np.ndarray,
    *,
    joint_name: str | None = None,
    local_from_link: np.ndarray | None = None,
    renderable_mesh: RenderableArticulatedLinkMesh | None = None,
    meta: Optional[dict[str, Any]] = None,
) -> ArticulatedRoleLinkAsset:
    return ArticulatedRoleLinkAsset(
        link_name=str(link_name),
        point_cloud_local=_as_numpy_pcd(point_cloud_local),
        joint_name=None if joint_name is None else str(joint_name),
        local_from_link=_normalize_single_transform(local_from_link),
        renderable_mesh=renderable_mesh,
        meta=dict(meta or {}),
    )


def build_articulated_role_asset(
    role: str,
    links: Sequence[ArticulatedRoleLinkAsset],
    *,
    joint_names: Optional[Sequence[str]] = None,
    anchor_frame_idx: int = 0,
    active_arm: str | None = None,
    base_from_anchor: np.ndarray | None = None,
    meta: Optional[dict[str, Any]] = None,
) -> ArticulatedRoleAsset:
    if not links:
        raise ValueError('articulated role asset 至少需要一个 link。')
    return ArticulatedRoleAsset(
        role=str(role),
        links=tuple(links),
        joint_names=tuple(str(name) for name in (joint_names or [])),
        anchor_frame_idx=int(anchor_frame_idx),
        active_arm=None if active_arm is None else str(active_arm),
        base_from_anchor=_normalize_single_transform(base_from_anchor),
        meta=dict(meta or {}),
    )


def _resolve_articulated_link_color(spec: Mapping[str, Any], *, urdf_material_rgb: np.ndarray | None = None) -> np.ndarray:
    if urdf_material_rgb is not None:
        return geometry_enhancement._as_rgb255(np.asarray(urdf_material_rgb, dtype=np.float32).reshape(3)).astype(np.float32)
    explicit_override = spec.get('color_override_rgb', None)
    if explicit_override is not None:
        # 机械臂 route2 的颜色 contract 以 URDF material 解析结果为准；
        # 这里的 override 是上游 build_articulated_role_asset_from_urdf_visuals
        # 已经解析好的 link 颜色，必须优先于 STL/mesh 自带的默认灰色。
        return geometry_enhancement._as_rgb255(np.asarray(explicit_override, dtype=np.float32).reshape(3)).astype(np.float32)
    mesh_path = spec.get('mesh_path', None)
    if mesh_path is not None:
        try:
            mesh_rgb = geometry_enhancement._extract_mesh_authoritative_rgb(
                geometry_enhancement._load_trimesh_mesh(str(mesh_path)),
                source_visual_path=str(mesh_path),
            )
        except Exception:
            mesh_rgb = None
        if mesh_rgb is not None:
            return geometry_enhancement._as_rgb255(np.asarray(mesh_rgb, dtype=np.float32).reshape(3)).astype(np.float32)
    explicit_fallback = spec.get('fallback_rgb', None)
    if explicit_fallback is not None:
        return geometry_enhancement._as_rgb255(np.asarray(explicit_fallback, dtype=np.float32).reshape(3)).astype(np.float32)
    raise RuntimeError('articulated link 缺少显式颜色来源；请提供 URDF material、mesh 内嵌颜色或 color_override_rgb。')


def sample_link_point_cloud_from_mesh(
    mesh_path: str,
    *,
    sample_count: int,
    fallback_rgb: Sequence[float] = (200.0, 200.0, 200.0),
    color_override_rgb: Sequence[float] | None = None,
    local_transform: np.ndarray | None = None,
    sampling_mode: str = 'full_surface',
    oversample_factor: int = 4,
    ctx=None,
) -> np.ndarray:
    mesh = geometry_enhancement._load_trimesh_mesh(str(mesh_path))
    requested_count = max(int(sample_count), 1)
    oversampled_count = max(requested_count * max(int(oversample_factor), 1), requested_count)
    forced_rgb = geometry_enhancement._as_rgb255(np.asarray(color_override_rgb if color_override_rgb is not None else fallback_rgb, dtype=np.float32).reshape(3)).astype(np.float32)
    pcd = geometry_enhancement._sample_mesh_surface(
        mesh,
        int(oversampled_count),
        forced_rgb,
        force_rgb=forced_rgb,
    )
    sample_mode = str(sampling_mode or 'full_surface').strip().lower()
    if sample_mode != 'full_surface':
        raise RuntimeError(f"articulated sampling_mode={sample_mode!r} 已冻结；请改用 'full_surface'。")
    pcd, _metrics = geometry_enhancement._camera_aware_post_clip_and_resample(
        ctx,
        pcd,
        frame_idx=0,
        target_n=requested_count,
        sampling_mode=sample_mode,
        mesh=mesh,
        world_transform=np.eye(4, dtype=np.float32),
        fallback_rgb=forced_rgb,
    )
    pcd = np.asarray(pcd, dtype=np.float32).copy()
    if pcd.shape[0] > 0:
        pcd[:, 3:6] = forced_rgb.reshape(1, 3).astype(np.float32)
    if local_transform is not None:
        pcd = _transform_pcd(pcd, _normalize_single_transform(local_transform))
    return pcd


def _bake_articulated_mesh_color(mesh_local, rgb: Sequence[float]):
    try:
        import trimesh
        from trimesh.visual.material import PBRMaterial

        mesh = mesh_local.copy() if hasattr(mesh_local, 'copy') else mesh_local
        vertices = np.asarray(getattr(mesh, 'vertices', np.zeros((0, 3))), dtype=np.float32)
        if vertices.ndim != 2 or vertices.shape[0] <= 0:
            return mesh_local
        faces = np.asarray(getattr(mesh, 'faces', np.zeros((0, 3))), dtype=np.int32)
        rgb255 = geometry_enhancement._as_rgb255(np.asarray(rgb, dtype=np.float32).reshape(3)).astype(np.uint8)
        rgba = np.asarray([rgb255[0], rgb255[1], rgb255[2], 255], dtype=np.uint8).reshape(1, 4)
        mesh.visual = trimesh.visual.ColorVisuals(
            mesh=mesh,
            vertex_colors=np.broadcast_to(rgba, (vertices.shape[0], 4)).copy(),
        )
        if faces.ndim == 2 and faces.shape[0] > 0:
            mesh.visual.face_colors = np.broadcast_to(rgba, (faces.shape[0], 4)).copy()
        try:
            mesh.visual.material = PBRMaterial(baseColorFactor=rgba.reshape(4))
        except Exception:
            pass
        return mesh
    except Exception:
        return mesh_local


def build_articulated_role_asset_from_mesh_specs(
    role: str,
    link_mesh_specs: Mapping[str, Mapping[str, Any]],
    *,
    joint_names: Optional[Sequence[str]] = None,
    anchor_frame_idx: int = 0,
    active_arm: str | None = None,
    base_from_anchor: np.ndarray | None = None,
    default_sample_count: int = 2048,
    sampling_mode: str = 'full_surface',
    oversample_factor: int = 4,
    ctx=None,
    meta: Optional[dict[str, Any]] = None,
) -> ArticulatedRoleAsset:
    links: list[ArticulatedRoleLinkAsset] = []
    for link_name, spec in dict(link_mesh_specs).items():
        mesh_path = spec.get('mesh_path', None)
        if mesh_path is None:
            raise ValueError(f'link {link_name!r} 缺少 mesh_path。')
        resolved_link_rgb = _resolve_articulated_link_color(spec)
        pcd = sample_link_point_cloud_from_mesh(
            str(mesh_path),
            sample_count=int(spec.get('sample_count', default_sample_count)),
            fallback_rgb=resolved_link_rgb,
            color_override_rgb=resolved_link_rgb,
            local_transform=spec.get('local_transform', None),
            sampling_mode=str(spec.get('sampling_mode', sampling_mode) or sampling_mode),
            oversample_factor=int(spec.get('oversample_factor', oversample_factor)),
            ctx=ctx,
        )
        mesh_local = geometry_enhancement._load_trimesh_mesh(str(mesh_path))
        mesh_local = _bake_articulated_mesh_color(mesh_local, resolved_link_rgb)
        local_transform = spec.get('local_transform', None)
        source_visual_scale = spec.get('source_visual_scale', None)
        if source_visual_scale is not None:
            source_visual_scale = np.asarray(source_visual_scale, dtype=np.float32).reshape(3)
        # 这里保持 mesh_local 为“源 visual 文件自身坐标系”下的原始 mesh，
        # 不再把 URDF visual origin 预烘进顶点；否则后面的 renderer 若再次应用
        # source_visual_local_from_mesh，就会把同一层 local transform 乘两次。
        renderable_mesh = RenderableArticulatedLinkMesh(
            mesh_path=str(mesh_path),
            mesh_local=mesh_local,
            fallback_rgb=np.asarray(resolved_link_rgb, dtype=np.float32).reshape(3),
            # 机械臂很多 visual 是“无颜色 mesh + URDF material”组合；这里若不把
            # 解析出的 link 颜色显式带进 renderable，后续一旦没走到嵌入材质路径，
            # scene/renderer 就会静默退成无色模型。
            color_override_rgb=np.asarray(resolved_link_rgb, dtype=np.float32).reshape(3),
            require_embedded_color=False,
            source_visual_path=str(mesh_path),
            source_visual_local_from_mesh=(
                np.asarray(local_transform, dtype=np.float32)
                if local_transform is not None
                else np.eye(4, dtype=np.float32)
            ),
            source_visual_scale=source_visual_scale,
            meta={
                **dict(spec.get('meta', {}) or {}),
                'sampling_mode': str(spec.get('sampling_mode', sampling_mode) or sampling_mode),
                'oversample_factor': int(spec.get('oversample_factor', oversample_factor)),
                'resolved_link_rgb': np.asarray(resolved_link_rgb, dtype=np.float32).reshape(3).tolist(),
            },
        )
        links.append(
            build_articulated_link_asset(
                str(link_name),
                pcd,
                joint_name=spec.get('joint_name', None),
                local_from_link=spec.get('local_from_link', None),
                renderable_mesh=renderable_mesh,
                meta={
                    **dict(spec.get('meta', {}) or {}),
                    'mesh_path': str(mesh_path),
                    'sample_count': int(spec.get('sample_count', default_sample_count)),
                    'color_override_rgb': np.asarray(resolved_link_rgb, dtype=np.float32).reshape(3).tolist(),
                    'resolved_link_rgb': np.asarray(resolved_link_rgb, dtype=np.float32).reshape(3).tolist(),
                    'sampling_mode': str(spec.get('sampling_mode', sampling_mode) or sampling_mode),
                    'oversample_factor': int(spec.get('oversample_factor', oversample_factor)),
                },
            )
        )
    return build_articulated_role_asset(
        role,
        links,
        joint_names=joint_names,
        anchor_frame_idx=anchor_frame_idx,
        active_arm=active_arm,
        base_from_anchor=base_from_anchor,
        meta={
            'sampling_mode': str(sampling_mode),
            'oversample_factor': int(oversample_factor),
            **dict(meta or {}),
        },
    )


def build_articulated_role_asset_from_urdf_visuals(
    role: str,
    urdf_path: str,
    *,
    include_link_names: Optional[Sequence[str]] = None,
    exclude_link_names: Optional[Sequence[str]] = None,
    joint_names: Optional[Sequence[str]] = None,
    anchor_frame_idx: int = 0,
    active_arm: str | None = None,
    base_from_anchor: np.ndarray | None = None,
    default_sample_count: int = 512,
    sampling_mode: str = 'full_surface',
    oversample_factor: int = 4,
    ctx=None,
    meta: Optional[dict[str, Any]] = None,
    link_visual_specs: Optional[Mapping[str, ik_utils.URDFLinkVisualMeshSpec]] = None,
    robot_import_spec: Any = None,
) -> ArticulatedRoleAsset:
    visual_specs = (
        dict(link_visual_specs)
        if link_visual_specs is not None
        else dict(getattr(robot_import_spec, 'visual_specs_by_link', None) or ik_utils.parse_urdf_link_visual_mesh_specs(str(urdf_path)))
    )
    include_set = None if include_link_names is None else {str(name) for name in include_link_names}
    exclude_set = {str(name) for name in (exclude_link_names or [])}

    link_mesh_specs: dict[str, dict[str, Any]] = {}
    for link_name, spec in visual_specs.items():
        if include_set is not None and str(link_name) not in include_set:
            continue
        if str(link_name) in exclude_set:
            continue

        local_tf = ik_utils.make_transform(spec.origin_xyz, rpy=spec.origin_rpy).astype(np.float32)
        material_rgb = None
        if spec.material_rgba is not None and len(spec.material_rgba) >= 3:
            material_rgb = (np.asarray(spec.material_rgba[:3], dtype=np.float32) * 255.0).astype(np.float32)
        fallback_rgb = getattr(ctx, 'geometry_enhancement_robot_articulated_fallback_rgb', None)
        # URDF visual 入口还没有 resolved override；先让 DAE/mesh 自带颜色参与解析，
        # 只有 URDF material 和 mesh 都没有颜色时才退到 preset fallback。
        color_source_spec = {'mesh_path': str(spec.mesh_path)}
        if fallback_rgb is not None:
            color_source_spec['fallback_rgb'] = fallback_rgb
        resolved_link_rgb = _resolve_articulated_link_color(
            color_source_spec,
            urdf_material_rgb=material_rgb,
        )
        link_mesh_specs[str(link_name)] = {
            'mesh_path': str(spec.mesh_path),
            'sample_count': int(default_sample_count),
            'fallback_rgb': resolved_link_rgb,
            'color_override_rgb': resolved_link_rgb,
            'sampling_mode': str(sampling_mode),
            'oversample_factor': int(oversample_factor),
            'local_transform': local_tf,
            'source_visual_scale': (None if spec.scale_xyz is None else np.asarray(spec.scale_xyz, dtype=np.float32).reshape(3)),
            'meta': {
                'urdf_visual_origin_xyz': list(spec.origin_xyz),
                'urdf_visual_origin_rpy': list(spec.origin_rpy),
                'urdf_visual_scale_xyz': None if spec.scale_xyz is None else list(spec.scale_xyz),
                'urdf_visual_material_name': spec.material_name,
                'urdf_visual_material_rgba': None if spec.material_rgba is None else list(spec.material_rgba),
                'resolved_link_rgb': resolved_link_rgb.tolist(),
                'robot_import_visual_source': 'robot_import_spec' if robot_import_spec is not None or link_visual_specs is not None else 'urdf_parse_fallback',
            },
        }

    if not link_mesh_specs:
        raise ValueError(f'URDF {urdf_path} 中未解析到可用的 visual mesh link。')

    robot_import_meta = None
    if robot_import_spec is not None:
        to_meta = getattr(robot_import_spec, 'to_meta_dict', None)
        robot_import_meta = to_meta() if callable(to_meta) else dict(getattr(robot_import_spec, '__dict__', {}) or {})

    return build_articulated_role_asset_from_mesh_specs(
        role,
        link_mesh_specs,
        joint_names=joint_names,
        anchor_frame_idx=anchor_frame_idx,
        active_arm=active_arm,
        base_from_anchor=base_from_anchor,
        default_sample_count=default_sample_count,
        sampling_mode=sampling_mode,
        oversample_factor=oversample_factor,
        ctx=ctx,
        meta={
            'urdf_path': str(urdf_path),
            'include_link_names': None if include_link_names is None else [str(v) for v in include_link_names],
            'exclude_link_names': [str(v) for v in (exclude_link_names or [])],
            **({} if robot_import_meta is None else {'robot_import_spec': robot_import_meta}),
            **dict(meta or {}),
        },
    )


def build_articulated_role_edit_request(
    asset: ArticulatedRoleAsset,
    *,
    frame_count: int,
    edit_mode: str = 'explicit_world_link_transform_schedule',
    link_transform_schedule: Optional[Mapping[str, np.ndarray | Sequence[np.ndarray]]] = None,
    joint_state_schedule: Optional[np.ndarray | Sequence[np.ndarray]] = None,
    base_pose_schedule: Optional[np.ndarray | Sequence[np.ndarray]] = None,
    attachment: str | None = None,
    meta: Optional[dict[str, Any]] = None,
) -> ArticulatedRoleEditRequest:
    if edit_mode not in ('explicit_world_link_transform_schedule', 'joint_state_schedule'):
        raise ValueError(f'不支持的 articulated edit_mode: {edit_mode}')
    spec = ArticulatedRoleEditSpec(
        role=str(asset.role),
        frame_count=int(frame_count),
        edit_mode=str(edit_mode),
        link_transform_schedule=(
            {str(k): np.asarray(v, dtype=np.float32) for k, v in dict(link_transform_schedule or {}).items()}
            if link_transform_schedule is not None
            else None
        ),
        joint_state_schedule=(
            _normalize_joint_state_schedule(joint_state_schedule, frame_count=int(frame_count))
            if joint_state_schedule is not None
            else None
        ),
        base_pose_schedule=(
            _normalize_transform_schedule(base_pose_schedule, frame_count=int(frame_count))
            if base_pose_schedule is not None
            else None
        ),
        attachment=None if attachment is None else str(attachment),
        meta=dict(meta or {}),
    )
    return ArticulatedRoleEditRequest(asset=asset, spec=spec)


class ArticulatedRoleEditor:
    """Materialize articulated role frame states from schedules or FK callbacks."""

    def __init__(self, ctx=None, *, fk_provider: Optional[Callable[..., Mapping[str, Any] | Mapping[str, np.ndarray]]] = None):
        self.ctx = ctx
        self.fk_provider = fk_provider

    def materialize_frame_state(
        self,
        asset: ArticulatedRoleAsset,
        *,
        frame_idx: int,
        link_world_from_local: Mapping[str, np.ndarray],
        base_world_pose: np.ndarray | None = None,
        meta: Optional[dict[str, Any]] = None,
    ) -> ArticulatedRoleFrameState:
        link_states: list[ArticulatedRoleLinkFrameState] = []
        merged_parts: list[np.ndarray] = []
        for link in asset.links:
            world_from_link = _normalize_single_transform(link_world_from_local.get(link.link_name, None))
            effective_transform = world_from_link @ _normalize_single_transform(link.local_from_link)
            pcd_world = _transform_pcd(link.point_cloud_local, effective_transform)
            link_states.append(
                ArticulatedRoleLinkFrameState(
                    role=str(asset.role),
                    link_name=str(link.link_name),
                    frame_idx=int(frame_idx),
                    point_cloud_world=pcd_world,
                    world_from_link=effective_transform,
                    meta={
                        'joint_name': link.joint_name,
                        **dict(link.meta),
                    },
                )
            )
            merged_parts.append(pcd_world)

        merged = role_geometry_edit.merge_role_frame_parts(merged_parts)
        return ArticulatedRoleFrameState(
            role=str(asset.role),
            frame_idx=int(frame_idx),
            merged_point_cloud_world=merged,
            link_states=tuple(link_states),
            base_world_pose=None if base_world_pose is None else np.asarray(base_world_pose, dtype=np.float32),
            meta=dict(meta or {}),
        )

    def _resolve_explicit_link_schedule(
        self,
        asset: ArticulatedRoleAsset,
        spec: ArticulatedRoleEditSpec,
    ) -> dict[str, np.ndarray]:
        provided = dict(spec.link_transform_schedule or {})
        schedules: dict[str, np.ndarray] = {}
        for link in asset.links:
            schedules[str(link.link_name)] = _normalize_transform_schedule(
                provided.get(str(link.link_name), None),
                frame_count=int(spec.frame_count),
            )
        return schedules

    def _resolve_fk_link_transforms(
        self,
        asset: ArticulatedRoleAsset,
        spec: ArticulatedRoleEditSpec,
        *,
        frame_idx: int,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        if self.fk_provider is None:
            raise ValueError('joint_state_schedule 模式需要提供 fk_provider。')
        if spec.joint_state_schedule is None:
            raise ValueError('joint_state_schedule 模式缺少 joint_state_schedule。')

        joint_state = np.asarray(spec.joint_state_schedule[frame_idx], dtype=np.float32)
        base_world_pose = None if spec.base_pose_schedule is None else np.asarray(spec.base_pose_schedule[frame_idx], dtype=np.float32)
        fk_result = self.fk_provider(
            asset=asset,
            frame_idx=int(frame_idx),
            joint_state=joint_state,
            base_world_pose=base_world_pose,
            spec=spec,
            ctx=self.ctx,
        )
        if fk_result is None:
            raise ValueError('fk_provider 返回为空。')

        fk_meta: dict[str, Any] = {}
        link_transforms_raw = fk_result
        if isinstance(fk_result, Mapping) and 'link_transforms' in fk_result:
            link_transforms_raw = fk_result.get('link_transforms', {})
            fk_meta = {
                str(k): v
                for k, v in dict(fk_result).items()
                if str(k) != 'link_transforms'
            }

        link_transforms: dict[str, np.ndarray] = {}
        for link in asset.links:
            link_transforms[str(link.link_name)] = _normalize_single_transform(
                dict(link_transforms_raw).get(str(link.link_name), None)
            )
        if base_world_pose is not None:
            fk_meta['base_world_pose'] = np.asarray(base_world_pose, dtype=np.float32)
        fk_meta['joint_state_dim'] = int(joint_state.shape[0])
        return link_transforms, fk_meta

    def edit(self, request: ArticulatedRoleEditRequest) -> ArticulatedRoleEditResult:
        asset = request.asset
        spec = request.spec
        frame_states: list[ArticulatedRoleFrameState] = []
        metrics: dict[str, Any] = {
            'role': str(asset.role),
            'frame_count': int(spec.frame_count),
            'edit_mode': str(spec.edit_mode),
            'link_names': list(asset.link_names()),
            'joint_names': list(asset.joint_names),
            'active_arm': asset.active_arm,
            'has_base_pose_schedule': bool(spec.base_pose_schedule is not None),
        }

        if str(spec.edit_mode) == 'explicit_world_link_transform_schedule':
            schedules = self._resolve_explicit_link_schedule(asset, spec)
            metrics['schedule_source'] = 'explicit_world_link_transform_schedule'
            metrics['used_fk_provider'] = False
            for frame_idx in range(int(spec.frame_count)):
                link_transforms = {
                    link_name: schedule[frame_idx]
                    for link_name, schedule in schedules.items()
                }
                base_world_pose = None if spec.base_pose_schedule is None else np.asarray(spec.base_pose_schedule[frame_idx], dtype=np.float32)
                frame_states.append(
                    self.materialize_frame_state(
                        asset,
                        frame_idx=frame_idx,
                        link_world_from_local=link_transforms,
                        base_world_pose=base_world_pose,
                        meta={
                            'edit_mode': str(spec.edit_mode),
                            'attachment': spec.attachment,
                        },
                    )
                )
        elif str(spec.edit_mode) == 'joint_state_schedule':
            metrics['schedule_source'] = 'joint_state_schedule'
            metrics['used_fk_provider'] = True
            for frame_idx in range(int(spec.frame_count)):
                link_transforms, fk_meta = self._resolve_fk_link_transforms(asset, spec, frame_idx=frame_idx)
                base_world_pose = None if spec.base_pose_schedule is None else np.asarray(spec.base_pose_schedule[frame_idx], dtype=np.float32)
                frame_states.append(
                    self.materialize_frame_state(
                        asset,
                        frame_idx=frame_idx,
                        link_world_from_local=link_transforms,
                        base_world_pose=base_world_pose,
                        meta={
                            'edit_mode': str(spec.edit_mode),
                            'attachment': spec.attachment,
                            **fk_meta,
                        },
                    )
                )
            if spec.joint_state_schedule is not None:
                metrics['joint_state_dim'] = int(np.asarray(spec.joint_state_schedule).shape[1])
        else:
            raise ValueError(f'不支持的 articulated edit_mode: {spec.edit_mode}')

        report = ArticulatedRoleEditReport(
            success=True,
            stage='temporal_edit',
            reason='',
            metrics=metrics,
        )
        return ArticulatedRoleEditResult(role=str(asset.role), frame_states=frame_states, report=report)


def edit_articulated_role_over_episode(
    ctx,
    request: ArticulatedRoleEditRequest,
    *,
    fk_provider: Optional[Callable[..., Mapping[str, Any] | Mapping[str, np.ndarray]]] = None,
) -> ArticulatedRoleEditResult:
    editor = ArticulatedRoleEditor(ctx, fk_provider=fk_provider)
    return editor.edit(request)


__all__ = [
    'RenderableArticulatedLinkMesh',
    'ArticulatedRoleLinkAsset',
    'ArticulatedRoleAsset',
    'ArticulatedRoleEditSpec',
    'ArticulatedRoleEditRequest',
    'ArticulatedRoleLinkFrameState',
    'ArticulatedRoleFrameState',
    'ArticulatedRoleEditReport',
    'ArticulatedRoleEditResult',
    'ArticulatedRoleEditor',
    'build_articulated_link_asset',
    'build_articulated_role_asset',
    'build_articulated_role_asset_from_mesh_specs',
    'build_articulated_role_asset_from_urdf_visuals',
    'build_articulated_role_edit_request',
    'build_demogen_articulated_fk_provider',
    'sample_link_point_cloud_from_mesh',
    'edit_articulated_role_over_episode',
]
