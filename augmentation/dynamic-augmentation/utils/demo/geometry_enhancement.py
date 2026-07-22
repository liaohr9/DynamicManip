"""Mesh enhancement helpers for object/target geometry replacement.

当前版本支持：
1. 按任务配置预加载 visual mesh；
2. 对 bbox 粗分离出的可见点云做 mesh 匹配（粗初始化 + Open3D ICP 微调）；
3. 在对齐后的 mesh 上做后处理采样：
     - `fps`：mesh 表面均匀采样后再做可见性裁剪 / bbox crop / FPS；
     - `camera_position`：按相机内外参对 mesh 三角面做逐像素 z-buffer 栅格化，
         直接生成“每个有效像素一个 3D 点”的可见表面点云，最接近 CycleManip/SAPIEN Position 纹理语义；
     - `full_surface`：对已经配准到 world pose 的完整 mesh 表面做视角无关采样，
         保留前后表面，作为后续旋转/透视/位移复用的 canonical 完整物体点云。
"""

from __future__ import annotations

from dataclasses import dataclass, field
import itertools
import json
import os
from typing import Any, Callable, Optional
import xml.etree.ElementTree as ET

import numpy as np
from termcolor import cprint

from utils.pcd import pcd_pipeline
from . import role_geometry_edit


@dataclass(frozen=True)
class GeometryEnhancementRequest:
    role: str
    observed_pcd: np.ndarray
    mesh_name: str
    reference_bbox: Optional[np.ndarray] = None
    selection_scene_pcd: Optional[np.ndarray] = None
    frame_idx: int = 0
    points_per_object: int = 1024
    oversample_factor: int = 4
    voxel_size: float = 0.003
    max_correspondence_distance: float = 0.02
    max_iteration: int = 80
    random_points: int = 4096
    sampling_mode: str = 'fps'
    strict: bool = False
    color_icp_weight: float = 0.0  # 0.0=不使用颜色，1.0=完全颜色优先（彩色ICP）
    source_name: str = ''
    rotation_constraint: str = ''


@dataclass
class GeometryEnhancementReport:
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
class GeometryEnhancementResult:
    role: str
    mesh_name: str
    enhanced_pcd: np.ndarray
    report: GeometryEnhancementReport
    coarse_transform: Optional[np.ndarray] = None
    icp_transform: Optional[np.ndarray] = None
    world_transform: Optional[np.ndarray] = None
    selection_reference_bbox: Optional[np.ndarray] = None
    reference_bbox_delta: Optional[np.ndarray] = None
    transformed_reference_bbox_corners: Optional[np.ndarray] = None


@dataclass
class KeyframeRoleModelResult:
    role: str
    frame_idx: int
    modeled_pcd: np.ndarray
    asset: role_geometry_edit.RoleGeometryAsset
    enhancement_report: GeometryEnhancementReport
    enhancement_result: Optional[GeometryEnhancementResult] = None
    anchor_transform: Optional[np.ndarray] = None
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            'role': str(self.role),
            'frame_idx': int(self.frame_idx),
            'modeled_count': int(self.modeled_pcd.shape[0]),
            'anchor_transform': None if self.anchor_transform is None else np.asarray(self.anchor_transform, dtype=np.float32).tolist(),
            'enhancement_report': self.enhancement_report.to_dict(),
            'metrics': dict(self.metrics),
        }


def _keyframe_model_cache_key(
    ctx,
    modeling_input,
    *,
    sampling_mode_override: str | None = None,
) -> tuple[Any, ...]:
    keyframe = getattr(modeling_input, 'keyframe', None)
    role = str(getattr(modeling_input, 'role', 'unknown'))
    source_demo_idx = int(getattr(modeling_input, 'source_demo_idx', -1))
    frame_idx = int(getattr(keyframe, 'frame_idx', 0)) if keyframe is not None else 0
    keyframe_semantic = None if keyframe is None else getattr(keyframe, 'meta', {}).get('semantic')
    modeling_semantic = getattr(modeling_input, 'meta', {}).get('semantic')
    effective_sampling_mode = str(
        sampling_mode_override
        or getattr(ctx, 'geometry_enhancement_object_keyframe_sampling_mode', '')
        or getattr(ctx, 'geometry_enhancement_sampling_mode', 'fps')
        or 'fps'
    ).strip().lower()
    return (
        role,
        source_demo_idx,
        frame_idx,
        str(keyframe_semantic),
        str(modeling_semantic),
        str(effective_sampling_mode),
        str(dict(getattr(ctx, 'geometry_enhancement_mesh_names', {}) or {}).get(role, '')),
        str(dict(getattr(ctx, 'geometry_enhancement_rotation_constraints', {}) or {}).get(role, '')),
        int(getattr(ctx, 'geometry_enhancement_points_per_object', 1024) or 1024),
        int(getattr(ctx, 'geometry_enhancement_oversample_factor', 4) or 4),
        float(getattr(ctx, 'geometry_enhancement_icp_voxel_size', 0.003) or 0.003),
        float(getattr(ctx, 'geometry_enhancement_icp_max_correspondence_distance', 0.02) or 0.02),
        int(getattr(ctx, 'geometry_enhancement_icp_max_iteration', 80) or 80),
        int(getattr(ctx, 'geometry_enhancement_icp_random_points', 4096) or 4096),
        float(getattr(ctx, 'geometry_enhancement_color_icp_weight', 0.0) or 0.0),
    )


def keyframe_model_cache_key(
    ctx,
    modeling_input,
    *,
    sampling_mode_override: str | None = None,
) -> tuple[Any, ...]:
    """Expose the canonical keyframe-model identity for preset-local offline caches."""
    return _keyframe_model_cache_key(
        ctx,
        modeling_input,
        sampling_mode_override=sampling_mode_override,
    )


def get_cached_keyframe_role_model(
    ctx,
    modeling_input,
    *,
    sampling_mode_override: str | None = None,
    debug_hook: Optional[Callable[[dict], None]] = None,
) -> tuple[KeyframeRoleModelResult, bool]:
    cache = getattr(ctx, '_keyframe_role_model_cache', None)
    if cache is None or not isinstance(cache, dict):
        cache = {}
        setattr(ctx, '_keyframe_role_model_cache', cache)

    cache_key = _keyframe_model_cache_key(
        ctx,
        modeling_input,
        sampling_mode_override=sampling_mode_override,
    )
    cached = cache.get(cache_key, None)
    if cached is not None:
        _emit_debug(debug_hook, {
            'event': 'keyframe_role_model_cache',
            'role': str(getattr(modeling_input, 'role', 'unknown')),
            'source_demo_idx': int(getattr(modeling_input, 'source_demo_idx', -1)),
            'cache_hit': True,
        })
        return cached, True

    result = model_role_geometry_from_keyframe(
        ctx,
        modeling_input,
        anchor_transform=None,
        sampling_mode_override=sampling_mode_override,
        debug_hook=debug_hook,
    )
    cache[cache_key] = result
    _emit_debug(debug_hook, {
        'event': 'keyframe_role_model_cache',
        'role': str(getattr(modeling_input, 'role', 'unknown')),
        'source_demo_idx': int(getattr(modeling_input, 'source_demo_idx', -1)),
        'cache_hit': False,
    })
    return result, False


@dataclass
class MeshAsset:
    mesh_name: str
    visual_path: str
    metadata_path: str
    metadata: dict[str, Any]
    mesh_local: Any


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


def _make_homogeneous_transform(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = np.asarray(rotation, dtype=np.float64)
    transform[:3, 3] = np.asarray(translation, dtype=np.float64).reshape(3)
    return transform


def _make_translation_transform(translation: np.ndarray | list[float] | tuple[float, float, float]) -> np.ndarray:
    return _make_homogeneous_transform(np.eye(3, dtype=np.float64), np.asarray(translation, dtype=np.float64).reshape(3))


def _apply_transform_xyz(xyz: np.ndarray, transform: np.ndarray) -> np.ndarray:
    xyz = np.asarray(xyz, dtype=np.float64)
    transform_arr = np.asarray(transform, dtype=np.float64)
    rotation = transform_arr[:3, :3]
    translation = transform_arr[:3, 3]
    return xyz @ rotation.T + translation.reshape(1, 3)


def _transform_pcd(pcd: np.ndarray, transform: np.ndarray) -> np.ndarray:
    if pcd is None:
        return pcd
    arr = _as_numpy_pcd(pcd)
    out = arr.copy()
    out[:, :3] = _apply_transform_xyz(arr[:, :3], transform).astype(np.float32)
    return out


def _bbox_corners_from_bounds(bounds: np.ndarray) -> np.ndarray:
    bounds = np.asarray(bounds, dtype=np.float32)
    if bounds.shape != (2, 3):
        raise ValueError(f'bbox bounds shape 非法：{bounds.shape}')
    lo, hi = bounds
    return np.asarray([
        [lo[0], lo[1], lo[2]],
        [hi[0], lo[1], lo[2]],
        [hi[0], hi[1], lo[2]],
        [lo[0], hi[1], lo[2]],
        [lo[0], lo[1], hi[2]],
        [hi[0], lo[1], hi[2]],
        [hi[0], hi[1], hi[2]],
        [lo[0], hi[1], hi[2]],
    ], dtype=np.float32)


def _estimate_translation_only_transform(mesh_pcd_local: np.ndarray, anchor_pcd: np.ndarray) -> np.ndarray:
    mesh_xyz = np.asarray(mesh_pcd_local[:, :3], dtype=np.float64)
    anchor_xyz = np.asarray(anchor_pcd[:, :3], dtype=np.float64)
    if mesh_xyz.shape[0] == 0 or anchor_xyz.shape[0] == 0:
        return np.eye(4, dtype=np.float64)
    mesh_centroid = np.mean(mesh_xyz, axis=0)
    anchor_centroid = np.mean(anchor_xyz, axis=0)
    translation = anchor_centroid - mesh_centroid
    return _make_homogeneous_transform(np.eye(3, dtype=np.float64), translation)


def _rigid_delta_from_poses(source_pose: np.ndarray, target_pose: np.ndarray) -> np.ndarray:
    source_pose = np.asarray(source_pose, dtype=np.float64)
    target_pose = np.asarray(target_pose, dtype=np.float64)
    return target_pose @ np.linalg.inv(source_pose)


def _transform_bbox_corners(reference_bbox: np.ndarray, delta: np.ndarray) -> np.ndarray:
    ref = np.asarray(reference_bbox, dtype=np.float32)
    if ref.shape != (2, 3):
        raise ValueError(f'reference bbox shape 非法：{ref.shape}')
    corners = _bbox_corners_from_bounds(ref)
    return _apply_transform_xyz(corners, delta).astype(np.float32)


def _select_points_in_bbox(pcd: np.ndarray, bbox: np.ndarray, *, eps: float = 1e-4) -> np.ndarray:
    arr = _as_numpy_pcd(pcd)
    bb = np.asarray(bbox, dtype=np.float32)
    if arr.shape[0] == 0 or bb.shape != (2, 3):
        return np.zeros((0, arr.shape[1] if arr.ndim == 2 else 6), dtype=np.float32)
    xyz = np.asarray(arr[:, :3], dtype=np.float32)
    lower = np.asarray(bb[0], dtype=np.float32) - float(eps)
    upper = np.asarray(bb[1], dtype=np.float32) + float(eps)
    keep = np.all((xyz >= lower) & (xyz <= upper), axis=1)
    return arr[keep]


def _points_in_obb(pcd_xyz: np.ndarray, obb_corners: np.ndarray, *, eps: float = 1e-4) -> np.ndarray:
    corners = np.asarray(obb_corners, dtype=np.float32)
    if corners.shape != (8, 3):
        return np.zeros((pcd_xyz.shape[0],), dtype=bool)

    # 以角点0为原点，边向量 1、3、4（对应 x,y,z 轴）
    base = corners[0]
    ex = corners[1] - base
    ey = corners[3] - base
    ez = corners[4] - base

    len_x = np.linalg.norm(ex)
    len_y = np.linalg.norm(ey)
    len_z = np.linalg.norm(ez)
    if len_x < 1e-6 or len_y < 1e-6 or len_z < 1e-6:
        return np.zeros((pcd_xyz.shape[0],), dtype=bool)

    ux = ex / len_x
    uy = ey / len_y
    uz = ez / len_z

    rel = pcd_xyz - base
    proj_x = np.dot(rel, ux)
    proj_y = np.dot(rel, uy)
    proj_z = np.dot(rel, uz)

    keep = (
        (proj_x >= -float(eps))
        & (proj_x <= len_x + float(eps))
        & (proj_y >= -float(eps))
        & (proj_y <= len_y + float(eps))
        & (proj_z >= -float(eps))
        & (proj_z <= len_z + float(eps))
    )
    return keep


def _select_points_in_transformed_bbox(
    pcd: np.ndarray,
    reference_bbox: np.ndarray,
    delta: np.ndarray,
    *,
    eps: float = 1e-4,
    use_obb: bool = True,
) -> np.ndarray:
    arr = _as_numpy_pcd(pcd)
    ref = np.asarray(reference_bbox, dtype=np.float32)
    if arr.shape[0] == 0 or ref.shape != (2, 3):
        return np.zeros((0, arr.shape[1] if arr.ndim == 2 else 6), dtype=np.float32)

    if use_obb:
        transformed_bbox_corners = _transform_bbox_corners(ref, delta)
        keep = _points_in_obb(arr[:, :3], transformed_bbox_corners, eps=eps)
        return arr[keep]

    inv_delta = np.linalg.inv(np.asarray(delta, dtype=np.float64))
    xyz_ref = _apply_transform_xyz(arr[:, :3], inv_delta).astype(np.float32)
    lower = np.asarray(ref[0], dtype=np.float32) - float(eps)
    upper = np.asarray(ref[1], dtype=np.float32) + float(eps)
    keep = np.all((xyz_ref >= lower) & (xyz_ref <= upper), axis=1)
    return arr[keep]


def _uses_realworld_no_margin_bbox(request: GeometryEnhancementRequest | None) -> bool:
    source_name = str(getattr(request, 'source_name', '') or '').strip().lower()
    return source_name in {'cbpp_realworld_conveyor_pick', 'bbhd_realworld'}


def _uses_realworld_upright_constraint(request: GeometryEnhancementRequest | None) -> bool:
    if not _uses_realworld_no_margin_bbox(request):
        return False
    role = str(getattr(request, 'role', '') or '').strip().lower()
    mesh_name = str(getattr(request, 'mesh_name', '') or '').strip().lower()
    if role in {'object', 'target'} and mesh_name == '001_red_block':
        return True
    if role == 'target' and mesh_name == 'black_block':
        return True
    return role == 'conveyer_belt' and mesh_name == 'conveyer_belt'


def _resolve_rotation_constraint(request: GeometryEnhancementRequest | None) -> str:
    explicit = str(getattr(request, 'rotation_constraint', '') or '').strip().lower()
    if explicit:
        return explicit
    if _uses_realworld_upright_constraint(request):
        return 'realworld_yaw_only'
    return ''


def _project_transform_to_yaw_only(transform: np.ndarray) -> np.ndarray:
    out = np.asarray(transform, dtype=np.float64).copy()
    rotation = np.asarray(out[:3, :3], dtype=np.float64)
    yaw = float(np.arctan2(rotation[1, 0], rotation[0, 0]))
    c, s = np.cos(yaw), np.sin(yaw)
    out[:3, :3] = np.asarray([
        [c, -s, 0.0],
        [s, c, 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    return out


def _project_transform_to_upright_front_yaw_only(transform: np.ndarray) -> np.ndarray:
    out = np.asarray(transform, dtype=np.float64).copy()
    rotation = np.asarray(out[:3, :3], dtype=np.float64)
    world_up = np.asarray([0.0, 0.0, 1.0], dtype=np.float64)

    # upright-front 用于 Y-up 真机资产：local +Y 固定为世界 +Z，local +Z 作为 front 只保留水平朝向。
    front = np.asarray(rotation[:, 2], dtype=np.float64).copy()
    front[2] = 0.0
    norm = float(np.linalg.norm(front))
    if norm < 1e-8:
        front = np.asarray(rotation[:, 0], dtype=np.float64).copy()
        front[2] = 0.0
        norm = float(np.linalg.norm(front))
    if norm < 1e-8:
        front = np.asarray([1.0, 0.0, 0.0], dtype=np.float64)
        norm = 1.0
    front = front / norm

    local_x = np.cross(world_up, front)
    local_x = local_x / max(float(np.linalg.norm(local_x)), 1e-8)
    front = np.cross(local_x, world_up)
    front = front / max(float(np.linalg.norm(front)), 1e-8)
    out[:3, :3] = np.column_stack([local_x, world_up, front])
    return out


def _align_constrained_basket_bottom_z(
    request: GeometryEnhancementRequest,
    constrained_transform: np.ndarray,
    mesh_sample_local: np.ndarray,
    metrics: dict[str, Any],
) -> np.ndarray:
    role = str(getattr(request, 'role', '') or '').strip().lower()
    mesh_name = str(getattr(request, 'mesh_name', '') or '').strip().lower()
    source_name = str(getattr(request, 'source_name', '') or '').strip().lower()
    if source_name != 'cbpp_realworld_conveyor_pick' or role != 'basket' or mesh_name != 'basket':
        return constrained_transform
    reference_bbox = getattr(request, 'reference_bbox', None)
    if reference_bbox is None:
        return constrained_transform
    ref = np.asarray(reference_bbox, dtype=np.float64)
    if ref.shape != (2, 3):
        return constrained_transform
    local = _as_numpy_pcd(mesh_sample_local)
    if local.shape[0] == 0:
        return constrained_transform
    out = np.asarray(constrained_transform, dtype=np.float64).copy()
    before = _apply_transform_xyz(local[:, :3], out)
    target_bottom_z = float(ref[0, 2])
    before_bottom_z = float(np.min(before[:, 2]))
    delta_z = float(target_bottom_z - before_bottom_z)
    out[2, 3] += delta_z
    after = _apply_transform_xyz(local[:, :3], out)
    metrics['basket_bottom_z_alignment_enabled'] = True
    metrics['basket_bottom_z_alignment_target_z'] = target_bottom_z
    metrics['basket_bottom_z_alignment_before_min_z'] = before_bottom_z
    metrics['basket_bottom_z_alignment_after_min_z'] = float(np.min(after[:, 2]))
    metrics['basket_bottom_z_alignment_delta_z'] = delta_z
    return out


def _apply_realworld_upright_constraint(
    request: GeometryEnhancementRequest,
    world_transform: np.ndarray,
    metrics: dict[str, Any],
    *,
    mesh_sample_local: np.ndarray | None = None,
) -> np.ndarray:
    constraint = _resolve_rotation_constraint(request)
    if constraint not in {'realworld_yaw_only', 'yaw_only', 'upright_front_yaw_only'}:
        return world_transform
    if constraint == 'upright_front_yaw_only':
        constrained = _project_transform_to_upright_front_yaw_only(world_transform)
        constraint_semantic = 'upright_front_yaw_only'
    else:
        constrained = _project_transform_to_yaw_only(world_transform)
        constraint_semantic = 'yaw_only'
    role = str(getattr(request, 'role', '') or '').strip().lower()
    mesh_name = str(getattr(request, 'mesh_name', '') or '').strip().lower()
    metrics['realworld_upright_constraint'] = constraint_semantic
    metrics['realworld_upright_constraint_role'] = role
    metrics['realworld_upright_original_rotation'] = np.asarray(world_transform[:3, :3], dtype=np.float32).tolist()
    metrics['realworld_upright_rotation'] = np.asarray(constrained[:3, :3], dtype=np.float32).tolist()
    metrics['rotation_constraint'] = str(constraint)
    metrics['rotation_constraint_role'] = role
    metrics['rotation_constraint_mesh_name'] = mesh_name
    metrics['rotation_constraint_original_rotation'] = np.asarray(world_transform[:3, :3], dtype=np.float32).tolist()
    metrics['rotation_constraint_rotation'] = np.asarray(constrained[:3, :3], dtype=np.float32).tolist()
    if mesh_sample_local is not None:
        constrained = _align_constrained_basket_bottom_z(request, constrained, mesh_sample_local, metrics)
    return constrained


def _build_transformable_selection_bbox(reference_bbox: np.ndarray, observed_pcd: np.ndarray, *, request: GeometryEnhancementRequest | None = None) -> np.ndarray:
    ref = np.asarray(reference_bbox, dtype=np.float32).copy()
    if ref.shape != (2, 3):
        raise ValueError(f'reference bbox shape 非法：{ref.shape}')
    observed = _as_numpy_pcd(observed_pcd)
    if observed.shape[0] == 0:
        return ref

    if _uses_realworld_no_margin_bbox(request):
        return ref.astype(np.float32)

    obs_lo = np.min(observed[:, :3], axis=0).astype(np.float32)
    obs_hi = np.max(observed[:, :3], axis=0).astype(np.float32)

    out = ref.copy()
    # 保留 DynamicAug relaxed bbox 的 xy membership 语义，但不要把 z=0 的支撑面延长
    # 误当成物体本体随刚体一起旋转/平移。
    out[0, 2] = min(float(obs_lo[2] - 0.01), float(out[1, 2] - 1e-4))
    out[1, 2] = max(float(obs_hi[2] + 0.01), float(out[0, 2] + 1e-4))
    return out.astype(np.float32)


def _as_rgb255(rgb: np.ndarray) -> np.ndarray:
    arr = np.asarray(rgb, dtype=np.float32)
    if arr.size == 0:
        return arr.astype(np.float32)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return np.zeros_like(arr, dtype=np.float32)
    if float(np.max(finite)) <= 1.5:
        arr = arr * 255.0
    return np.clip(arr, 0.0, 255.0).astype(np.float32)


def _material_attr_present(value) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    try:
        arr = np.asarray(value)
        return bool(arr.size > 0)
    except Exception:
        return True


def _material_has_embedded_color(material) -> bool:
    if material is None:
        return False
    for attr in ('main_color', 'baseColorFactor', 'baseColorTexture', 'image', 'baseColorTextureURI'):
        if _material_attr_present(getattr(material, attr, None)):
            return True
    return False


def _visual_has_embedded_color(visual) -> bool:
    if visual is None:
        return False
    if _material_has_embedded_color(getattr(visual, 'material', None)):
        return True
    try:
        vertex_colors = np.asarray(getattr(visual, 'vertex_colors', None))
        if vertex_colors.ndim == 2 and vertex_colors.shape[0] > 0 and vertex_colors.shape[1] >= 3:
            return True
    except Exception:
        pass
    try:
        face_colors = np.asarray(getattr(visual, 'face_colors', None))
        if face_colors.ndim == 2 and face_colors.shape[0] > 0 and face_colors.shape[1] >= 3:
            return True
    except Exception:
        pass
    return False


def _source_visual_meshes(path: str) -> list:
    import trimesh

    asset = trimesh.load(path, force='scene')
    if isinstance(asset, trimesh.Scene):
        return [geom for geom in asset.geometry.values() if geom is not None]
    return [asset]


def _mesh_has_embedded_color(mesh, *, source_visual_path: str | None = None) -> bool:
    raw_visual = getattr(mesh, 'visual', None)
    if _visual_has_embedded_color(raw_visual):
        return True
    visual = _get_mesh_color_visual(mesh)
    if visual is not raw_visual and _visual_has_embedded_color(visual):
        return True
    return _source_visual_has_embedded_color(source_visual_path)


def _source_visual_xml_has_embedded_color(path: str) -> bool:
    try:
        root = ET.parse(path).getroot()
    except Exception:
        return False
    for elem in root.iter():
        tag = str(elem.tag).rsplit('}', 1)[-1].lower()
        if tag == 'color':
            raw = str(elem.text or '').split()
            if len(raw) >= 3:
                try:
                    arr = np.asarray([float(raw[0]), float(raw[1]), float(raw[2])], dtype=np.float32)
                    if np.all(np.isfinite(arr)):
                        return True
                except Exception:
                    continue
        if tag == 'texture':
            texture_ref = str(elem.get('texture') or elem.text or '').strip()
            if texture_ref:
                return True
    return False


def _source_visual_has_embedded_color(source_visual_path: str | None) -> bool:
    if source_visual_path is None:
        return False
    path = str(source_visual_path).strip()
    if not path or not os.path.isfile(path):
        return False
    suffix = os.path.splitext(path)[1].lower()
    if suffix in {'.dae', '.xml'} and _source_visual_xml_has_embedded_color(path):
        return True
    if suffix == '.xml' or suffix not in {'.dae', '.glb', '.gltf'}:
        return False
    try:
        for mesh in _source_visual_meshes(path):
            raw_visual = getattr(mesh, 'visual', None)
            if _visual_has_embedded_color(raw_visual):
                return True
            visual = _get_mesh_color_visual(mesh)
            if visual is not raw_visual and _visual_has_embedded_color(visual):
                return True
    except Exception:
        return False
    return False


def _extract_visual_material_rgb(visual) -> np.ndarray | None:
    material = getattr(visual, 'material', None)
    if material is None:
        return None
    for attr in ('main_color', 'baseColorFactor'):
        value = getattr(material, attr, None)
        if value is None:
            continue
        try:
            arr = np.asarray(value, dtype=np.float32).reshape(-1)
        except Exception:
            continue
        if arr.shape[0] >= 3 and np.all(np.isfinite(arr[:3])):
            return _as_rgb255(arr[:3]).reshape(3)
    return None


def _extract_source_visual_xml_rgb(path: str) -> np.ndarray | None:
    try:
        root = ET.parse(path).getroot()
    except Exception:
        return None
    candidates: list[np.ndarray] = []
    for elem in root.iter():
        tag = str(elem.tag).rsplit('}', 1)[-1].lower()
        if tag != 'color':
            continue
        raw = str(elem.text or '').split()
        if len(raw) < 3:
            continue
        try:
            arr = np.asarray([float(raw[0]), float(raw[1]), float(raw[2])], dtype=np.float32)
        except Exception:
            continue
        if np.all(np.isfinite(arr)):
            candidates.append(_as_rgb255(arr[:3]).reshape(3))
    if not candidates:
        return None
    non_white = [rgb for rgb in candidates if not np.allclose(rgb, np.array([255.0, 255.0, 255.0], dtype=np.float32), atol=1.0)]
    non_black = [rgb for rgb in non_white if not np.allclose(rgb, np.zeros((3,), dtype=np.float32), atol=1.0)]
    if non_black:
        return np.asarray(non_black[0], dtype=np.float32).reshape(3)
    if non_white:
        return np.asarray(non_white[0], dtype=np.float32).reshape(3)
    return np.asarray(candidates[0], dtype=np.float32).reshape(3)


def _extract_source_visual_authoritative_rgb(source_visual_path: str | None) -> np.ndarray | None:
    if source_visual_path is None:
        return None
    path = str(source_visual_path).strip()
    if not path or not os.path.isfile(path):
        return None
    suffix = os.path.splitext(path)[1].lower()
    mesh_rgb = None
    if suffix in {'.dae', '.glb', '.gltf'}:
        try:
            for mesh in _source_visual_meshes(path):
                rgb = _extract_visual_material_rgb(getattr(mesh, 'visual', None))
                if rgb is not None:
                    mesh_rgb = rgb
                    break
        except Exception:
            mesh_rgb = None
    xml_rgb = None
    if suffix in {'.dae', '.xml'}:
        xml_rgb = _extract_source_visual_xml_rgb(path)
    if mesh_rgb is not None and not np.allclose(mesh_rgb, np.array([255.0, 255.0, 255.0], dtype=np.float32), atol=1.0):
        return mesh_rgb
    if xml_rgb is not None:
        return xml_rgb
    if mesh_rgb is not None:
        return mesh_rgb
    return None



def _extract_mesh_authoritative_rgb(mesh, *, source_visual_path: str | None = None) -> np.ndarray | None:
    raw_visual = getattr(mesh, 'visual', None)
    rgb = _extract_visual_material_rgb(raw_visual)
    if rgb is not None and not np.allclose(rgb, np.array([255.0, 255.0, 255.0], dtype=np.float32), atol=1.0):
        return rgb

    visual = _get_mesh_color_visual(mesh)
    if visual is None:
        source_rgb = _extract_source_visual_authoritative_rgb(source_visual_path)
        return source_rgb if source_rgb is not None else rgb

    if visual is not raw_visual:
        visual_rgb = _extract_visual_material_rgb(visual)
        if visual_rgb is not None:
            if not np.allclose(visual_rgb, np.array([255.0, 255.0, 255.0], dtype=np.float32), atol=1.0):
                return visual_rgb
            if rgb is None:
                rgb = visual_rgb

    source_rgb = _extract_source_visual_authoritative_rgb(source_visual_path)
    if source_rgb is not None and not np.allclose(source_rgb, np.array([255.0, 255.0, 255.0], dtype=np.float32), atol=1.0):
        return source_rgb

    face_colors = np.asarray(getattr(visual, 'face_colors', None))
    if face_colors.ndim == 2 and face_colors.shape[0] > 0 and face_colors.shape[1] >= 3:
        face_rgb = _as_rgb255(np.median(face_colors[:, :3], axis=0).astype(np.float32)).reshape(3)
        if not np.allclose(face_rgb, np.array([255.0, 255.0, 255.0], dtype=np.float32), atol=1.0):
            return face_rgb
        if rgb is None:
            rgb = face_rgb

    vertex_colors = np.asarray(getattr(visual, 'vertex_colors', None))
    if vertex_colors.ndim == 2 and vertex_colors.shape[0] > 0 and vertex_colors.shape[1] >= 3:
        vertex_rgb = _as_rgb255(np.median(vertex_colors[:, :3], axis=0).astype(np.float32)).reshape(3)
        if not np.allclose(vertex_rgb, np.array([255.0, 255.0, 255.0], dtype=np.float32), atol=1.0):
            return vertex_rgb
        if rgb is None:
            rgb = vertex_rgb

    if source_rgb is not None:
        return source_rgb
    return rgb


def _get_mesh_color_visual(mesh):
    visual = getattr(mesh, 'visual', None)
    if visual is None:
        return None
    to_color = getattr(visual, 'to_color', None)
    if callable(to_color):
        try:
            return to_color()
        except Exception:
            pass
    return visual


def _resolve_visual_mesh_path(mesh_dir: str) -> str:
    visual_dir = os.path.join(mesh_dir, 'visual')
    candidates = [
        os.path.join(visual_dir, 'base0.glb'),
        os.path.join(visual_dir, 'textured0.glb'),
        os.path.join(visual_dir, 'textured0.obj'),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    if os.path.isdir(visual_dir):
        for name in sorted(os.listdir(visual_dir)):
            path = os.path.join(visual_dir, name)
            if os.path.isfile(path) and name.lower().endswith(('.glb', '.gltf', '.obj', '.ply', '.stl')):
                return path
    raise FileNotFoundError(f'未在 {visual_dir} 找到可用 visual mesh 文件。')


def _resolve_metadata_path(mesh_dir: str) -> str:
    candidates = [
        os.path.join(mesh_dir, 'model_data0.json'),
        os.path.join(mesh_dir, 'meta_data0.json'),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f'未在 {mesh_dir} 找到 model_data0.json/meta_data0.json。')


def _load_trimesh_asset(path: str):
    import trimesh

    asset = trimesh.load(path, force='scene')
    if isinstance(asset, trimesh.Scene):
        if len(asset.geometry) == 0:
            raise ValueError(f'{path} 中没有可用 geometry。')
        return asset.copy()
    if not isinstance(asset, trimesh.Trimesh):
        raise TypeError(f'无法解析 mesh 类型：{type(asset)!r}')
    if asset.vertices is None or len(asset.vertices) == 0:
        raise ValueError(f'{path} mesh 顶点为空。')
    return asset.copy()


def _coerce_trimesh_mesh(asset, *, path: str = ''):
    import trimesh

    if isinstance(asset, trimesh.Scene):
        if len(asset.geometry) == 0:
            raise ValueError(f'{path or "asset"} 中没有可用 geometry。')
        scene_meshes: list[trimesh.Trimesh] = []
        try:
            dumped = asset.dump(concatenate=False)
        except TypeError:
            dumped = asset.dump()
        if isinstance(dumped, trimesh.Trimesh):
            dumped = [dumped]
        elif not isinstance(dumped, (list, tuple)):
            dumped = [] if dumped is None else [dumped]

        for item in list(dumped):
            if isinstance(item, trimesh.Trimesh) and item.vertices is not None and len(item.vertices) > 0:
                scene_meshes.append(item.copy())

        if not scene_meshes:
            scene_meshes = [
                g.copy() for g in asset.geometry.values()
                if isinstance(g, trimesh.Trimesh) and g.vertices is not None and len(g.vertices) > 0
            ]
        if not scene_meshes:
            raise ValueError(f'{path or "asset"} 中没有可用 mesh geometry。')
        if len(scene_meshes) == 1:
            mesh = scene_meshes[0].copy()
        else:
            mesh = trimesh.util.concatenate(tuple(g.copy() for g in scene_meshes))
    elif isinstance(asset, trimesh.Trimesh):
        mesh = asset.copy()
    else:
        raise TypeError(f'无法解析 mesh 类型：{type(asset)!r}')
    if mesh.vertices is None or len(mesh.vertices) == 0:
        raise ValueError(f'{path or "asset"} mesh 顶点为空。')
    return mesh


def _load_trimesh_mesh(path: str):
    return _coerce_trimesh_mesh(_load_trimesh_asset(path), path=path)


def _apply_metadata_transform(mesh, metadata: dict[str, Any]):
    mesh = mesh.copy()
    scale = np.asarray(metadata.get('scale', [1.0, 1.0, 1.0]), dtype=np.float64).reshape(3)
    transform_matrix = np.asarray(metadata.get('transform_matrix', np.eye(4)), dtype=np.float64)
    scale_matrix = np.eye(4, dtype=np.float64)
    scale_matrix[0, 0] = float(scale[0])
    scale_matrix[1, 1] = float(scale[1])
    scale_matrix[2, 2] = float(scale[2])
    mesh.apply_transform(scale_matrix)
    if transform_matrix.shape == (4, 4):
        mesh.apply_transform(transform_matrix)
    return mesh


def _metadata_transform_matrix(metadata: dict[str, Any]) -> np.ndarray:
    scale = np.asarray(metadata.get('scale', [1.0, 1.0, 1.0]), dtype=np.float64).reshape(3)
    transform_matrix = np.asarray(metadata.get('transform_matrix', np.eye(4)), dtype=np.float64)
    scale_matrix = np.eye(4, dtype=np.float64)
    scale_matrix[0, 0] = float(scale[0])
    scale_matrix[1, 1] = float(scale[1])
    scale_matrix[2, 2] = float(scale[2])
    if transform_matrix.shape != (4, 4):
        transform_matrix = np.eye(4, dtype=np.float64)
    return np.asarray(transform_matrix, dtype=np.float64) @ scale_matrix


def _metadata_rigid_transform_matrix(metadata: dict[str, Any]) -> np.ndarray:
    transform_matrix = np.asarray(metadata.get('transform_matrix', np.eye(4)), dtype=np.float64)
    if transform_matrix.shape != (4, 4):
        transform_matrix = np.eye(4, dtype=np.float64)
    out = np.asarray(transform_matrix, dtype=np.float64).copy()
    rotation = np.asarray(out[:3, :3], dtype=np.float64)
    col_norms = np.linalg.norm(rotation, axis=0)
    safe = np.where(col_norms > 1e-8, col_norms, 1.0)
    out[:3, :3] = rotation / safe.reshape(1, 3)
    return out


def _sample_mesh_surface(
    mesh,
    sample_count: int,
    fallback_rgb: np.ndarray,
    *,
    force_rgb: np.ndarray | None = None,
) -> np.ndarray:
    import trimesh

    sample_count = max(int(sample_count), 1)
    points, face_indices = trimesh.sample.sample_surface(mesh, sample_count)

    rgb = np.broadcast_to(_as_rgb255(fallback_rgb).astype(np.uint8).reshape(1, 3), (sample_count, 3)).copy()
    if force_rgb is not None:
        rgb = np.broadcast_to(_as_rgb255(force_rgb).astype(np.uint8).reshape(1, 3), (sample_count, 3)).copy()
    else:
        try:
            color_visual = _get_mesh_color_visual(mesh)
            face_colors = np.asarray(getattr(color_visual, 'face_colors', None))
            vertex_colors = np.asarray(getattr(color_visual, 'vertex_colors', None))
            faces = np.asarray(getattr(mesh, 'faces', None))
            if face_colors is not None and face_colors.ndim == 2 and face_colors.shape[0] > 0:
                rgb = _as_rgb255(face_colors[np.asarray(face_indices, dtype=np.int64) % face_colors.shape[0], :3]).astype(np.uint8)
            elif (
                vertex_colors is not None
                and vertex_colors.ndim == 2
                and vertex_colors.shape[0] > 0
                and faces is not None
                and np.asarray(faces).ndim == 2
                and np.asarray(faces).shape[0] > 0
            ):
                sampled_faces = np.asarray(faces, dtype=np.int64)[np.asarray(face_indices, dtype=np.int64) % np.asarray(faces).shape[0]]
                sampled_vertex_rgb = _as_rgb255(np.asarray(vertex_colors, dtype=np.float32)[sampled_faces, :3]).astype(np.float32)
                rgb = np.clip(np.mean(sampled_vertex_rgb, axis=1), 0.0, 255.0).astype(np.uint8)
        except Exception:
            pass

    out = np.zeros((sample_count, 6), dtype=np.float32)
    out[:, :3] = np.asarray(points, dtype=np.float32)
    out[:, 3:6] = rgb.astype(np.float32)
    return out


def _downsample_for_alignment(pcd: np.ndarray, max_points: int) -> np.ndarray:
    arr = _as_numpy_pcd(pcd)
    max_points = max(int(max_points), 1)
    if arr.shape[0] <= max_points:
        return arr
    idx = np.random.choice(arr.shape[0], size=max_points, replace=False)
    return arr[idx]


def _get_primary_visibility_camera_params(ctx, frame_idx: int):
    cache = getattr(ctx, '_primary_visibility_camera_params_cache', None)
    if cache is None or not isinstance(cache, dict):
        cache = {}
        setattr(ctx, '_primary_visibility_camera_params_cache', cache)

    cache_key = int(frame_idx)
    cached = cache.get(cache_key, None)
    if cached is not None:
        return cached

    cam_names = []
    try:
        cam_names = list(ctx._get_visibility_cameras())
    except Exception:
        cam_names = []
    if not cam_names:
        cam = getattr(ctx, 'visibility_camera', None)
        if cam is not None and str(cam).strip() != '':
            cam_names = [str(cam)]

    result = (None, None)
    for cam_name in cam_names:
        try:
            params = ctx._get_camera_params(str(cam_name), int(frame_idx))
        except Exception:
            params = None
        if params is not None:
            result = (str(cam_name), params)
            break
    cache[cache_key] = result
    return result


def _take_evenly_spaced_indices(n: int, target_n: int) -> np.ndarray:
    if target_n <= 0:
        return np.zeros((0,), dtype=np.int64)
    if n <= 0:
        return np.zeros((0,), dtype=np.int64)
    if n == 1:
        return np.zeros((target_n,), dtype=np.int64)
    pos = np.linspace(0, n - 1, num=target_n, endpoint=True)
    return np.clip(np.rint(pos).astype(np.int64), 0, n - 1)


def _extract_mesh_render_colors(
    mesh,
    fallback_rgb: np.ndarray,
    *,
    force_rgb: np.ndarray | None = None,
) -> tuple[np.ndarray | None, np.ndarray]:
    vertices = np.asarray(getattr(mesh, 'vertices', np.zeros((0, 3))), dtype=np.float64)
    faces = np.asarray(getattr(mesh, 'faces', np.zeros((0, 3), dtype=np.int64)), dtype=np.int64)
    fallback = _as_rgb255(fallback_rgb).reshape(1, 3)
    if force_rgb is not None:
        face_rgb = np.broadcast_to(_as_rgb255(force_rgb).reshape(1, 3), (max(int(faces.shape[0]), 1), 3)).astype(np.float32).copy()
        return None, face_rgb
    face_rgb = np.broadcast_to(fallback, (max(int(faces.shape[0]), 1), 3)).astype(np.float32).copy()
    vertex_rgb = None
    try:
        color_visual = _get_mesh_color_visual(mesh)
        vc = np.asarray(getattr(color_visual, 'vertex_colors', None))
        fc = np.asarray(getattr(color_visual, 'face_colors', None))
        if vc.ndim == 2 and vc.shape[0] == vertices.shape[0] and vc.shape[1] >= 3:
            vertex_rgb = _as_rgb255(vc[:, :3]).astype(np.float32)
        if fc.ndim == 2 and fc.shape[0] == faces.shape[0] and fc.shape[1] >= 3:
            face_rgb = _as_rgb255(fc[:, :3]).astype(np.float32)
        elif vertex_rgb is not None and faces.shape[0] > 0:
            face_rgb = np.mean(vertex_rgb[faces], axis=1).astype(np.float32)
    except Exception:
        pass
    return vertex_rgb, face_rgb


def _edge_function(ax, ay, bx, by, px, py):
    return (px - ax) * (by - ay) - (py - ay) * (bx - ax)


def _scene_point_frontmost_resample(
    ctx,
    pcd: np.ndarray,
    frame_idx: int,
    target_n: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    arr = _as_numpy_pcd(pcd)
    metrics: dict[str, Any] = {
        'sampling_mode': 'camera_position',
        'strict_visible_surface_impl': 'scene_point_frontmost',
        'scene_point_count': int(arr.shape[0]),
    }

    cam_name, params = _get_primary_visibility_camera_params(ctx, int(frame_idx))
    metrics['position_camera'] = cam_name
    if params is None:
        metrics['position_fallback'] = 'missing_camera_params'
        metrics['post_visibility_count'] = 0
        metrics['post_crop_count'] = 0
        metrics['post_resample_count'] = 0
        return np.zeros((0, 6), dtype=np.float32), metrics

    K, E, width, height = params
    width = int(width)
    height = int(height)

    xyz = np.asarray(arr[:, :3], dtype=np.float64)
    xyz_cam = _apply_transform_xyz(xyz, np.asarray(E, dtype=np.float64))
    z = xyz_cam[:, 2]
    in_front = z > 1e-6
    metrics['scene_points_in_front'] = int(np.sum(in_front))

    if not np.any(in_front):
        metrics['position_visible_pixels'] = 0
        metrics['strict_front_surface_count_before_crop'] = 0
        metrics['strict_front_surface_count_after_crop'] = 0
        metrics['scene_point_frontmost_per_pixel'] = True
        metrics['scene_point_hidden_refill_applied'] = False
        metrics['post_visibility_count'] = 0
        metrics['post_crop_count'] = 0
        metrics['post_resample_count'] = 0
        return np.zeros((0, 6), dtype=np.float32), metrics

    x = xyz_cam[in_front, 0] / z[in_front]
    y = xyz_cam[in_front, 1] / z[in_front]
    u = np.floor(K[0, 0] * x + K[0, 2]).astype(np.int64)
    v = np.floor(K[1, 1] * y + K[1, 2]).astype(np.int64)
    inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)

    visible_idx = np.where(in_front)[0][inside]
    metrics['scene_points_inside_image'] = int(visible_idx.shape[0])
    if visible_idx.size == 0:
        metrics['position_visible_pixels'] = 0
        metrics['strict_front_surface_count_before_crop'] = 0
        metrics['strict_front_surface_count_after_crop'] = 0
        metrics['scene_point_frontmost_per_pixel'] = True
        metrics['scene_point_hidden_refill_applied'] = False
        metrics['post_visibility_count'] = 0
        metrics['post_crop_count'] = 0
        metrics['post_resample_count'] = 0
        return np.zeros((0, 6), dtype=np.float32), metrics

    u = u[inside]
    v = v[inside]
    z_visible = z[visible_idx]
    pix = v * width + u

    order_by_pix_depth = np.lexsort((z_visible, pix))
    pix_sorted = pix[order_by_pix_depth]
    idx_sorted = visible_idx[order_by_pix_depth]
    u_sorted = u[order_by_pix_depth]
    v_sorted = v[order_by_pix_depth]

    _, first = np.unique(pix_sorted, return_index=True)
    front_idx = idx_sorted[first]
    front_u = u_sorted[first]
    front_v = v_sorted[first]
    row_major = np.argsort(front_v * width + front_u, kind='mergesort')
    frontmost = arr[front_idx[row_major]]

    metrics['position_visible_pixels'] = int(frontmost.shape[0])
    metrics['strict_front_surface_count_before_crop'] = int(frontmost.shape[0])
    metrics['scene_point_frontmost_per_pixel'] = True
    metrics['scene_point_hidden_refill_applied'] = False
    metrics['post_visibility_count'] = int(frontmost.shape[0])

    cropped = frontmost
    if bool(getattr(ctx, 'pcd_crop', False)) and frontmost.size != 0:
        try:
            bb = np.asarray(getattr(ctx, 'pcd_crop_bbox', None), dtype=np.float32)
            if bb.shape == (2, 3):
                front_xyz = np.asarray(frontmost[:, :3], dtype=np.float32)
                inside_crop = np.all((front_xyz >= bb[0]) & (front_xyz <= bb[1]), axis=1)
                cropped = frontmost[inside_crop]
        except Exception as exc:
            metrics['bbox_crop_warning'] = repr(exc)
            cropped = frontmost
    metrics['strict_front_surface_count_after_crop'] = int(cropped.shape[0])
    metrics['post_crop_count'] = int(cropped.shape[0])

    sampled = cropped
    if int(target_n) > 0 and cropped.shape[0] > int(target_n):
        downsample_mode = str(getattr(ctx, 'pcd_sampling', 'fps') or 'fps').strip().lower()
        if downsample_mode not in {'fps', 'random'}:
            downsample_mode = 'fps'
        sampled = pcd_pipeline.resample_pcd(
            cropped,
            int(target_n),
            mode=downsample_mode,
            fps_use_cuda=bool(getattr(ctx, 'pcd_fps_use_cuda', False)),
            fps_random_start=bool(getattr(ctx, 'pcd_fps_random_start', True)),
        )
        metrics['strict_downsample_mode'] = downsample_mode
        metrics['position_cap_applied'] = True
    else:
        metrics['strict_downsample_mode'] = None
        metrics['position_cap_applied'] = False

    sampled = np.asarray(sampled, dtype=np.float32)
    metrics['position_strict_visible_surface'] = True
    metrics['position_underfilled'] = bool(int(target_n) > 0 and sampled.shape[0] < int(target_n))
    metrics['post_resample_count'] = int(sampled.shape[0])
    return sampled, metrics


def _camera_position_resample(
    ctx,
    mesh,
    world_transform: np.ndarray,
    frame_idx: int,
    target_n: int,
    fallback_rgb: np.ndarray,
    *,
    force_rgb: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    metrics: dict[str, Any] = {
        'sampling_mode': 'camera_position',
        'position_color_source': ('forced_override' if force_rgb is not None else 'mesh_visual_or_fallback'),
    }
    cam_name, params = _get_primary_visibility_camera_params(ctx, int(frame_idx))
    metrics['position_camera'] = cam_name
    if params is None:
        metrics['position_fallback'] = 'missing_camera_params'
        return np.zeros((0, 6), dtype=np.float32), metrics

    K, E, width, height = params
    width = int(width)
    height = int(height)

    vertices_local = np.asarray(getattr(mesh, 'vertices', np.zeros((0, 3))), dtype=np.float64)
    faces = np.asarray(getattr(mesh, 'faces', np.zeros((0, 3), dtype=np.int64)), dtype=np.int64)
    if vertices_local.size == 0 or faces.size == 0:
        metrics['position_fallback'] = 'empty_mesh'
        return np.zeros((0, 6), dtype=np.float32), metrics

    vertex_rgb, face_rgb = _extract_mesh_render_colors(mesh, fallback_rgb, force_rgb=force_rgb)
    vertices_world = _apply_transform_xyz(vertices_local, world_transform)
    vertices_cam = _apply_transform_xyz(vertices_world, np.asarray(E, dtype=np.float64))

    z = vertices_cam[:, 2]
    valid_vertex = z > 1e-6
    metrics['position_vertex_count'] = int(vertices_world.shape[0])
    metrics['position_face_count'] = int(faces.shape[0])

    fx = float(K[0, 0])
    fy = float(K[1, 1])
    cx = float(K[0, 2])
    cy = float(K[1, 2])
    u = fx * (vertices_cam[:, 0] / np.maximum(z, 1e-12)) + cx
    v = fy * (vertices_cam[:, 1] / np.maximum(z, 1e-12)) + cy

    z_buffer = np.full((height, width), np.inf, dtype=np.float64)
    world_buffer = np.zeros((height, width, 3), dtype=np.float32)
    color_buffer = np.zeros((height, width, 3), dtype=np.float32)
    valid_buffer = np.zeros((height, width), dtype=bool)

    rasterized_faces = 0
    skipped_faces = 0

    for face_idx, tri in enumerate(faces):
        tri = np.asarray(tri, dtype=np.int64)
        if tri.shape[0] != 3 or np.any(tri < 0) or np.any(tri >= vertices_world.shape[0]):
            skipped_faces += 1
            continue
        if not np.all(valid_vertex[tri]):
            skipped_faces += 1
            continue

        tri_u = u[tri]
        tri_v = v[tri]
        tri_cam = vertices_cam[tri]
        tri_world = vertices_world[tri]

        min_x = max(int(np.floor(np.min(tri_u))), 0)
        max_x = min(int(np.ceil(np.max(tri_u))), width - 1)
        min_y = max(int(np.floor(np.min(tri_v))), 0)
        max_y = min(int(np.ceil(np.max(tri_v))), height - 1)
        if min_x > max_x or min_y > max_y:
            skipped_faces += 1
            continue

        area = _edge_function(tri_u[0], tri_v[0], tri_u[1], tri_v[1], tri_u[2], tri_v[2])
        if abs(area) < 1e-9:
            skipped_faces += 1
            continue

        xs = np.arange(min_x, max_x + 1, dtype=np.float64) + 0.5
        ys = np.arange(min_y, max_y + 1, dtype=np.float64) + 0.5
        px, py = np.meshgrid(xs, ys)

        w0 = _edge_function(tri_u[1], tri_v[1], tri_u[2], tri_v[2], px, py)
        w1 = _edge_function(tri_u[2], tri_v[2], tri_u[0], tri_v[0], px, py)
        w2 = _edge_function(tri_u[0], tri_v[0], tri_u[1], tri_v[1], px, py)
        if area > 0:
            inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        else:
            inside = (w0 <= 0) & (w1 <= 0) & (w2 <= 0)
        if not np.any(inside):
            continue

        bary = np.stack([w0 / area, w1 / area, w2 / area], axis=-1)
        inv_z = bary[..., 0] / tri_cam[0, 2] + bary[..., 1] / tri_cam[1, 2] + bary[..., 2] / tri_cam[2, 2]
        valid_inside = inside & (inv_z > 1e-9)
        if not np.any(valid_inside):
            continue

        persp = np.zeros_like(bary)
        persp[..., 0] = bary[..., 0] / tri_cam[0, 2]
        persp[..., 1] = bary[..., 1] / tri_cam[1, 2]
        persp[..., 2] = bary[..., 2] / tri_cam[2, 2]
        persp = persp / inv_z[..., None]

        depth = (
            persp[..., 0] * tri_cam[0, 2]
            + persp[..., 1] * tri_cam[1, 2]
            + persp[..., 2] * tri_cam[2, 2]
        )
        world_pos = (
            persp[..., 0, None] * tri_world[0]
            + persp[..., 1, None] * tri_world[1]
            + persp[..., 2, None] * tri_world[2]
        )

        if vertex_rgb is not None:
            tri_rgb = vertex_rgb[tri]
            rgb = (
                persp[..., 0, None] * tri_rgb[0]
                + persp[..., 1, None] * tri_rgb[1]
                + persp[..., 2, None] * tri_rgb[2]
            )
        else:
            rgb = np.broadcast_to(face_rgb[face_idx].reshape(1, 1, 3), world_pos.shape).copy()

        sub_z = z_buffer[min_y:max_y + 1, min_x:max_x + 1]
        update = valid_inside & (depth < sub_z)
        if not np.any(update):
            continue

        sub_world = world_buffer[min_y:max_y + 1, min_x:max_x + 1]
        sub_color = color_buffer[min_y:max_y + 1, min_x:max_x + 1]
        sub_valid = valid_buffer[min_y:max_y + 1, min_x:max_x + 1]

        sub_z[update] = depth[update]
        sub_world[update] = world_pos[update].astype(np.float32)
        sub_color[update] = rgb[update].astype(np.float32)
        sub_valid[update] = True
        rasterized_faces += 1

    metrics['position_rasterized_faces'] = int(rasterized_faces)
    metrics['position_skipped_faces'] = int(skipped_faces)

    if not np.any(valid_buffer):
        metrics['position_fallback'] = 'no_visible_pixels'
        return np.zeros((0, 6), dtype=np.float32), metrics

    world_rows = world_buffer[valid_buffer]
    color_rows = color_buffer[valid_buffer]
    rendered = np.concatenate([world_rows, color_rows], axis=1).astype(np.float32)
    metrics['position_visible_pixels'] = int(rendered.shape[0])

    if rendered.shape[0] > int(target_n) > 0:
        take = _take_evenly_spaced_indices(rendered.shape[0], int(target_n))
        rendered = rendered[take]
        metrics['position_cap_applied'] = True
    else:
        metrics['position_cap_applied'] = False

    metrics['position_strict_visible_surface'] = True
    metrics['position_underfilled'] = bool(int(target_n) > 0 and rendered.shape[0] < int(target_n))
    metrics['post_resample_count'] = int(rendered.shape[0])
    return rendered, metrics


def _scene_renderable_camera_observation_resample(
    ctx,
    renderables: Sequence[dict[str, Any]],
    frame_idx: int,
    target_n: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    metrics: dict[str, Any] = {
        'sampling_mode': 'camera_position',
        'strict_visible_surface_impl': 'renderable_scene_head_camera_one_pass',
        'scene_renderable_one_pass': True,
        'scene_renderable_count': int(len(renderables or ())),
        'scene_point_hidden_refill_applied': False,
        'position_color_source': 'scene_renderable_buffer',
    }
    cam_name, params = _get_primary_visibility_camera_params(ctx, int(frame_idx))
    metrics['position_camera'] = cam_name
    if params is None:
        metrics['position_fallback'] = 'missing_camera_params'
        metrics['post_visibility_count'] = 0
        metrics['post_crop_count'] = 0
        metrics['post_resample_count'] = 0
        return np.zeros((0, 6), dtype=np.float32), metrics

    K, E, width, height = params
    width = int(width)
    height = int(height)

    z_buffer = np.full((height, width), np.inf, dtype=np.float64)
    position_buffer = np.zeros((height, width, 4), dtype=np.float32)
    position_buffer[..., 3] = 1.0
    color_buffer = np.zeros((height, width, 4), dtype=np.float32)

    total_vertex_count = 0
    total_face_count = 0
    rasterized_faces = 0
    skipped_faces = 0
    nonempty_renderables = 0

    for item in list(renderables or ()):  # true scene-level one-pass observation
        mesh = item.get('mesh_local', None)
        if mesh is None:
            continue

        vertices_local = np.asarray(getattr(mesh, 'vertices', np.zeros((0, 3))), dtype=np.float64)
        faces = np.asarray(getattr(mesh, 'faces', np.zeros((0, 3), dtype=np.int64)), dtype=np.int64)
        if vertices_local.size == 0 or faces.size == 0:
            continue

        nonempty_renderables += 1
        total_vertex_count += int(vertices_local.shape[0])
        total_face_count += int(faces.shape[0])

        fallback_rgb = item.get('fallback_rgb', None)
        if fallback_rgb is None:
            fallback_rgb = np.array([255.0, 255.0, 255.0], dtype=np.float32)
        force_rgb = item.get('force_rgb', None)
        world_transform = np.asarray(item.get('world_from_mesh', np.eye(4, dtype=np.float32)), dtype=np.float64)

        vertex_rgb, face_rgb = _extract_mesh_render_colors(
            mesh,
            np.asarray(fallback_rgb, dtype=np.float32),
            force_rgb=(None if force_rgb is None else np.asarray(force_rgb, dtype=np.float32).reshape(3)),
        )
        vertices_world = _apply_transform_xyz(vertices_local, world_transform)
        vertices_cam = _apply_transform_xyz(vertices_world, np.asarray(E, dtype=np.float64))

        z = vertices_cam[:, 2]
        valid_vertex = z > 1e-6
        fx = float(K[0, 0])
        fy = float(K[1, 1])
        cx = float(K[0, 2])
        cy = float(K[1, 2])
        u = fx * (vertices_cam[:, 0] / np.maximum(z, 1e-12)) + cx
        v = fy * (vertices_cam[:, 1] / np.maximum(z, 1e-12)) + cy

        for face_idx, tri in enumerate(faces):
            tri = np.asarray(tri, dtype=np.int64)
            if tri.shape[0] != 3 or np.any(tri < 0) or np.any(tri >= vertices_world.shape[0]):
                skipped_faces += 1
                continue
            if not np.all(valid_vertex[tri]):
                skipped_faces += 1
                continue

            tri_u = u[tri]
            tri_v = v[tri]
            tri_cam = vertices_cam[tri]

            min_x = max(int(np.floor(np.min(tri_u))), 0)
            max_x = min(int(np.ceil(np.max(tri_u))), width - 1)
            min_y = max(int(np.floor(np.min(tri_v))), 0)
            max_y = min(int(np.ceil(np.max(tri_v))), height - 1)
            if min_x > max_x or min_y > max_y:
                skipped_faces += 1
                continue

            area = _edge_function(tri_u[0], tri_v[0], tri_u[1], tri_v[1], tri_u[2], tri_v[2])
            if abs(area) < 1e-9:
                skipped_faces += 1
                continue

            xs = np.arange(min_x, max_x + 1, dtype=np.float64) + 0.5
            ys = np.arange(min_y, max_y + 1, dtype=np.float64) + 0.5
            px, py = np.meshgrid(xs, ys)

            w0 = _edge_function(tri_u[1], tri_v[1], tri_u[2], tri_v[2], px, py)
            w1 = _edge_function(tri_u[2], tri_v[2], tri_u[0], tri_v[0], px, py)
            w2 = _edge_function(tri_u[0], tri_v[0], tri_u[1], tri_v[1], px, py)
            if area > 0:
                inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
            else:
                inside = (w0 <= 0) & (w1 <= 0) & (w2 <= 0)
            if not np.any(inside):
                continue

            bary = np.stack([w0 / area, w1 / area, w2 / area], axis=-1)
            inv_z = bary[..., 0] / tri_cam[0, 2] + bary[..., 1] / tri_cam[1, 2] + bary[..., 2] / tri_cam[2, 2]
            valid_inside = inside & (inv_z > 1e-9)
            if not np.any(valid_inside):
                continue

            persp = np.zeros_like(bary)
            persp[..., 0] = bary[..., 0] / tri_cam[0, 2]
            persp[..., 1] = bary[..., 1] / tri_cam[1, 2]
            persp[..., 2] = bary[..., 2] / tri_cam[2, 2]
            persp = persp / inv_z[..., None]

            depth = (
                persp[..., 0] * tri_cam[0, 2]
                + persp[..., 1] * tri_cam[1, 2]
                + persp[..., 2] * tri_cam[2, 2]
            )
            cam_pos = (
                persp[..., 0, None] * tri_cam[0]
                + persp[..., 1, None] * tri_cam[1]
                + persp[..., 2, None] * tri_cam[2]
            )

            if vertex_rgb is not None:
                tri_rgb = vertex_rgb[tri]
                rgb = (
                    persp[..., 0, None] * tri_rgb[0]
                    + persp[..., 1, None] * tri_rgb[1]
                    + persp[..., 2, None] * tri_rgb[2]
                )
            else:
                rgb = np.broadcast_to(face_rgb[face_idx].reshape(1, 1, 3), cam_pos.shape).copy()

            sub_z = z_buffer[min_y:max_y + 1, min_x:max_x + 1]
            update = valid_inside & (depth < sub_z)
            if not np.any(update):
                continue

            sub_position = position_buffer[min_y:max_y + 1, min_x:max_x + 1]
            sub_color = color_buffer[min_y:max_y + 1, min_x:max_x + 1]

            sub_z[update] = depth[update]
            sub_position[update, :3] = cam_pos[update].astype(np.float32)
            sub_position[update, 3] = 0.0
            sub_color[update, :3] = rgb[update].astype(np.float32)
            sub_color[update, 3] = 1.0
            rasterized_faces += 1

    metrics['scene_renderable_nonempty_count'] = int(nonempty_renderables)
    metrics['position_vertex_count'] = int(total_vertex_count)
    metrics['position_face_count'] = int(total_face_count)
    metrics['position_rasterized_faces'] = int(rasterized_faces)
    metrics['position_skipped_faces'] = int(skipped_faces)

    valid_mask = position_buffer[..., 3] < 1.0
    if not np.any(valid_mask):
        metrics['position_fallback'] = 'no_visible_pixels'
        metrics['post_visibility_count'] = 0
        metrics['post_crop_count'] = 0
        metrics['post_resample_count'] = 0
        return np.zeros((0, 6), dtype=np.float32), metrics

    metrics['position_buffer_valid_mask_impl'] = 'position_w_lt_1'
    points_opengl = position_buffer[..., :3][valid_mask]
    color_rows = color_buffer[..., :3][valid_mask]

    extrinsic_44 = np.eye(4, dtype=np.float64)
    extrinsic_44[:3, :4] = np.asarray(E, dtype=np.float64)
    model_matrix = np.linalg.inv(extrinsic_44)
    world_rows = _apply_transform_xyz(np.asarray(points_opengl, dtype=np.float64), model_matrix)
    rendered = np.concatenate([world_rows.astype(np.float32), color_rows.astype(np.float32)], axis=1).astype(np.float32)
    metrics['position_visible_pixels'] = int(rendered.shape[0])
    metrics['post_visibility_count'] = int(rendered.shape[0])

    cropped = rendered
    if bool(getattr(ctx, 'pcd_crop', False)) and rendered.size != 0:
        try:
            bb = np.asarray(getattr(ctx, 'pcd_crop_bbox', None), dtype=np.float32)
            if bb.shape == (2, 3):
                xyz = np.asarray(rendered[:, :3], dtype=np.float32)
                inside = np.all((xyz >= bb[0]) & (xyz <= bb[1]), axis=1)
                cropped = rendered[inside]
        except Exception as exc:
            metrics['bbox_crop_warning'] = repr(exc)
            cropped = rendered
    metrics['post_crop_count'] = int(cropped.shape[0])

    sampled = cropped
    downsample_mode = str(getattr(ctx, 'pcd_sampling', 'fps') or 'fps').strip().lower()
    if downsample_mode not in {'fps', 'random'}:
        downsample_mode = 'fps'
    metrics['position_cap_sampler'] = downsample_mode if int(target_n) > 0 else None
    metrics['position_fps_use_cuda'] = bool(getattr(ctx, 'pcd_fps_use_cuda', False))
    metrics['position_fps_random_start'] = bool(getattr(ctx, 'pcd_fps_random_start', True))
    if int(target_n) > 0 and cropped.shape[0] > int(target_n):
        sampled = pcd_pipeline.resample_pcd(
            cropped,
            int(target_n),
            mode=downsample_mode,
            fps_use_cuda=bool(getattr(ctx, 'pcd_fps_use_cuda', False)),
            fps_random_start=bool(getattr(ctx, 'pcd_fps_random_start', True)),
        )
        metrics['strict_downsample_mode'] = downsample_mode
        metrics['position_cap_applied'] = True
    else:
        metrics['strict_downsample_mode'] = None
        metrics['position_cap_applied'] = False

    sampled = np.asarray(sampled, dtype=np.float32)
    metrics['position_strict_visible_surface'] = True
    metrics['position_underfilled'] = bool(int(target_n) > 0 and sampled.shape[0] < int(target_n))
    metrics['post_resample_count'] = int(sampled.shape[0])
    return sampled, metrics


def _full_surface_resample(
    ctx,
    pcd: np.ndarray,
    target_n: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    arr = _as_numpy_pcd(pcd)
    metrics: dict[str, Any] = {
        'sampling_mode': 'full_surface',
        'full_surface_source_count': int(arr.shape[0]),
        'full_surface_visibility_bypass': True,
        'full_surface_bbox_crop_bypass': True,
    }

    if arr.shape[0] == 0:
        metrics['full_surface_fallback'] = 'empty_input'
        metrics['post_resample_count'] = 0
        return arr.astype(np.float32), metrics

    if int(target_n) > 0 and arr.shape[0] > int(target_n):
        sampled = pcd_pipeline.resample_pcd(
            arr,
            int(target_n),
            mode='fps',
            fps_use_cuda=bool(getattr(ctx, 'pcd_fps_use_cuda', False)),
            fps_random_start=bool(getattr(ctx, 'pcd_fps_random_start', True)),
        )
        metrics['full_surface_cap_applied'] = True
    else:
        sampled = arr
        metrics['full_surface_cap_applied'] = False

    metrics['post_resample_count'] = int(sampled.shape[0])
    return sampled.astype(np.float32), metrics


def _camera_aware_post_clip_and_resample(
    ctx,
    pcd: np.ndarray,
    frame_idx: int,
    target_n: int,
    sampling_mode: str,
    *,
    mesh=None,
    world_transform: np.ndarray | None = None,
    fallback_rgb: np.ndarray | None = None,
    force_rgb: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    arr = _as_numpy_pcd(pcd)
    metrics: dict[str, Any] = {
        'pre_clip_count': int(arr.shape[0]),
        'visibility_clip_enabled': bool(getattr(ctx, 'enable_visibility_clipping', False)),
        'bbox_crop_enabled': bool(getattr(ctx, 'pcd_crop', False)),
    }

    sample_mode = str(sampling_mode).lower()
    metrics['sampling_mode'] = sample_mode

    if sample_mode in {'canonical_surface', 'full_mesh', 'complete_surface'}:
        raise RuntimeError(f"sampling_mode={sample_mode!r} 已移除；请改用 'full_surface'。")
    if sample_mode == 'position':
        raise RuntimeError("sampling_mode='position' 已移除；请改用 'camera_position'。")
    if sample_mode == 'sapien_position':
        raise RuntimeError("sampling_mode='sapien_position' 已移除；请改用 'camera_position'。")
    if sample_mode in {'camera_raster', 'raster', 'pixel_raster', 'camera_grid'}:
        raise RuntimeError(f"sampling_mode={sample_mode!r} 已移除；请改用 'camera_position' 或 'fps'。")

    if sample_mode == 'full_surface':
        sampled, full_metrics = _full_surface_resample(ctx, arr, int(target_n))
        metrics.update(full_metrics)
        metrics['post_visibility_count'] = int(sampled.shape[0])
        metrics['post_crop_count'] = int(sampled.shape[0])
        return sampled, metrics

    if sample_mode == 'camera_position':
        if mesh is not None and world_transform is not None:
            rendered, render_metrics = _camera_position_resample(
                ctx,
                mesh,
                np.asarray(world_transform, dtype=np.float64),
                int(frame_idx),
                int(target_n),
                np.asarray(fallback_rgb if fallback_rgb is not None else np.array([255, 255, 255]), dtype=np.float32),
                force_rgb=(None if force_rgb is None else np.asarray(force_rgb, dtype=np.float32).reshape(3)),
            )
            metrics.update(render_metrics)
            clipped = _as_numpy_pcd(rendered) if rendered.size != 0 else rendered
            metrics['post_visibility_count'] = int(clipped.shape[0]) if clipped is not None else 0

            cropped = clipped
            if bool(getattr(ctx, 'pcd_crop', False)) and clipped is not None and clipped.size != 0:
                try:
                    bb = np.asarray(getattr(ctx, 'pcd_crop_bbox', None), dtype=np.float32)
                    if bb.shape == (2, 3):
                        xyz = clipped[:, :3].astype(np.float32)
                        inside = np.all((xyz >= bb[0]) & (xyz <= bb[1]), axis=1)
                        cropped = clipped[inside]
                except Exception as exc:
                    metrics['bbox_crop_warning'] = repr(exc)
                    cropped = clipped
            metrics['post_crop_count'] = int(cropped.shape[0]) if cropped is not None else 0
            if cropped is not None:
                metrics['post_resample_count'] = int(cropped.shape[0])
                return cropped, metrics

        sampled, strict_metrics = _scene_point_frontmost_resample(
            ctx,
            arr,
            int(frame_idx),
            int(target_n),
        )
        metrics.update(strict_metrics)
        return sampled, metrics

    clipped = arr
    if bool(getattr(ctx, 'enable_visibility_clipping', False)):
        try:
            clipped = ctx._clip_pcd_by_visibility(arr, int(frame_idx), mode='frustum')
            clipped = _as_numpy_pcd(clipped)
        except Exception as exc:
            metrics['visibility_clip_warning'] = repr(exc)
            clipped = arr
    metrics['post_visibility_count'] = int(clipped.shape[0])

    cropped = clipped
    if bool(getattr(ctx, 'pcd_crop', False)) and clipped.size != 0:
        try:
            bb = np.asarray(getattr(ctx, 'pcd_crop_bbox', None), dtype=np.float32)
            if bb.shape == (2, 3):
                xyz = clipped[:, :3].astype(np.float32)
                inside = np.all((xyz >= bb[0]) & (xyz <= bb[1]), axis=1)
                cropped = clipped[inside]
        except Exception as exc:
            metrics['bbox_crop_warning'] = repr(exc)
            cropped = clipped
    metrics['post_crop_count'] = int(cropped.shape[0])

    candidate = cropped if cropped.shape[0] > 0 else clipped
    if candidate.shape[0] == 0:
        candidate = arr
        metrics['clip_fallback'] = 'full_mesh'
    elif cropped.shape[0] == 0 and clipped.shape[0] > 0:
        metrics['clip_fallback'] = 'visibility_only'

    sampled = pcd_pipeline.resample_pcd(
        candidate,
        int(target_n),
        mode=sample_mode,
        fps_use_cuda=bool(getattr(ctx, 'pcd_fps_use_cuda', False)),
        fps_random_start=bool(getattr(ctx, 'pcd_fps_random_start', True)),
    )
    metrics['post_resample_count'] = int(sampled.shape[0])
    return sampled, metrics


def _nearest_neighbor_mean_distance(source_xyz: np.ndarray, target_xyz: np.ndarray) -> float:
    from scipy.spatial import cKDTree

    if source_xyz.size == 0 or target_xyz.size == 0:
        return float('inf')
    tree = cKDTree(np.asarray(target_xyz, dtype=np.float32))
    dist, _ = tree.query(np.asarray(source_xyz, dtype=np.float32), k=1)
    return float(np.mean(dist))


def _coarse_alignment_mode_for_request(request: GeometryEnhancementRequest | None) -> str:
    return 'all_obb_axis_permutations'


def _candidate_rotations_from_obb(
    mesh_xyz: np.ndarray,
    observed_xyz: np.ndarray,
    *,
    alignment_mode: str = 'all_obb_axis_permutations',
) -> tuple[list[np.ndarray], dict[str, Any]]:
    metrics: dict[str, Any] = {
        'coarse_alignment_mode': str(alignment_mode),
    }
    try:
        import open3d as o3d
    except Exception:
        metrics['coarse_alignment_fallback'] = 'open3d_unavailable'
        return [np.eye(3, dtype=np.float64)], metrics

    def _obb_axes_and_extents(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pc = o3d.geometry.PointCloud()
        pc.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=np.float64))
        obb = o3d.geometry.OrientedBoundingBox.create_from_points(pc.points)
        return np.asarray(obb.R, dtype=np.float64), np.asarray(obb.extent, dtype=np.float64)

    try:
        mesh_axes, mesh_extents = _obb_axes_and_extents(mesh_xyz)
        observed_axes, observed_extents = _obb_axes_and_extents(observed_xyz)
    except Exception:
        metrics['coarse_alignment_fallback'] = 'obb_failed'
        return [np.eye(3, dtype=np.float64)], metrics

    metrics['mesh_obb_extents'] = np.asarray(mesh_extents, dtype=np.float32).tolist()
    metrics['observed_obb_extents'] = np.asarray(observed_extents, dtype=np.float32).tolist()

    rotations = []
    eye = np.eye(3, dtype=np.float64)
    for perm in itertools.permutations(range(3)):
        perm_matrix = eye[:, perm]
        for signs in itertools.product([-1.0, 1.0], repeat=3):
            sign_matrix = np.diag(np.asarray(signs, dtype=np.float64))
            mapping = perm_matrix @ sign_matrix
            if np.linalg.det(mapping) < 0:
                continue
            rotation = observed_axes @ mapping @ mesh_axes.T
            rotations.append(rotation)

    rotations.append(np.eye(3, dtype=np.float64))
    unique = []
    for rotation in rotations:
        if not any(np.allclose(rotation, exist, atol=1e-5) for exist in unique):
            unique.append(rotation)
    metrics['coarse_candidate_count'] = int(len(unique))
    return unique, metrics


def _estimate_coarse_transform(
    mesh_pcd_local: np.ndarray,
    observed_pcd: np.ndarray,
    *,
    request: GeometryEnhancementRequest | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    mesh_xyz = np.asarray(mesh_pcd_local[:, :3], dtype=np.float64)
    observed_xyz = np.asarray(observed_pcd[:, :3], dtype=np.float64)
    if mesh_xyz.shape[0] == 0 or observed_xyz.shape[0] == 0:
        return np.eye(4, dtype=np.float64), {
            'coarse_alignment_mode': _coarse_alignment_mode_for_request(request),
            'coarse_empty_input': True,
        }

    mesh_centroid = np.mean(mesh_xyz, axis=0)
    observed_centroid = np.mean(observed_xyz, axis=0)

    best_transform = np.eye(4, dtype=np.float64)
    best_score = float('inf')
    best_idx = -1
    candidate_rotations, candidate_metrics = _candidate_rotations_from_obb(
        mesh_xyz,
        observed_xyz,
        alignment_mode=_coarse_alignment_mode_for_request(request),
    )

    for idx, rotation in enumerate(candidate_rotations):
        translation = observed_centroid - rotation @ mesh_centroid
        transform = _make_homogeneous_transform(rotation, translation)
        transformed_mesh = _apply_transform_xyz(mesh_xyz, transform)
        score = _nearest_neighbor_mean_distance(observed_xyz, transformed_mesh)
        if score < best_score:
            best_score = score
            best_transform = transform
            best_idx = int(idx)

    candidate_metrics['coarse_best_rotation_index'] = int(best_idx)
    candidate_metrics['coarse_best_mean_nn'] = float(best_score)
    return best_transform, candidate_metrics



def _run_observed_to_mesh_icp(
    observed_xyz: np.ndarray,
    target_mesh_xyz: np.ndarray,
    request: GeometryEnhancementRequest,
    observed_rgb: np.ndarray | None = None,
    target_rgb: np.ndarray | None = None,
):
    import open3d as o3d

    source = o3d.geometry.PointCloud()
    source.points = o3d.utility.Vector3dVector(np.asarray(observed_xyz, dtype=np.float64))
    target = o3d.geometry.PointCloud()
    target.points = o3d.utility.Vector3dVector(np.asarray(target_mesh_xyz, dtype=np.float64))

    color_weight = float(getattr(request, 'color_icp_weight', 0.0) or 0.0)
    color_enabled = (
        color_weight > 0.0
        and observed_rgb is not None
        and target_rgb is not None
        and observed_rgb.shape[1] >= 3
        and target_rgb.shape[1] >= 3
    )
    if color_enabled:
        source.colors = o3d.utility.Vector3dVector(np.clip(np.asarray(observed_rgb, dtype=np.float64) / 255.0, 0.0, 1.0))
        target.colors = o3d.utility.Vector3dVector(np.clip(np.asarray(target_rgb, dtype=np.float64) / 255.0, 0.0, 1.0))

    voxel_size = max(float(request.voxel_size), 1e-4)
    current_transform = np.eye(4, dtype=np.float64)
    thresholds = [
        max(float(request.max_correspondence_distance) * 2.0, voxel_size * 6.0),
        max(float(request.max_correspondence_distance), voxel_size * 3.0),
        max(float(request.max_correspondence_distance) * 0.5, voxel_size * 1.5),
    ]

    result = None
    for level, threshold in enumerate(thresholds):
        scale = max(1.0, float(2 ** (len(thresholds) - level - 1)))
        source_down = source.voxel_down_sample(voxel_size * scale)
        target_down = target.voxel_down_sample(voxel_size * scale)
        if len(source_down.points) == 0 or len(target_down.points) == 0:
            continue

        if color_enabled:
            try:
                source_down.estimate_normals(
                    o3d.geometry.KDTreeSearchParamHybrid(radius=float(threshold) * 2.0, max_nn=30)
                )
                target_down.estimate_normals(
                    o3d.geometry.KDTreeSearchParamHybrid(radius=float(threshold) * 2.0, max_nn=30)
                )
                result = o3d.pipelines.registration.registration_colored_icp(
                    source_down,
                    target_down,
                    float(threshold),
                    current_transform,
                    o3d.pipelines.registration.TransformationEstimationForColoredICP(),
                    o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=int(request.max_iteration)),
                )
            except Exception:
                color_enabled = False

        if not color_enabled:
            result = o3d.pipelines.registration.registration_icp(
                source_down,
                target_down,
                float(threshold),
                current_transform,
                o3d.pipelines.registration.TransformationEstimationPointToPoint(with_scaling=False),
                o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=int(request.max_iteration)),
            )
        current_transform = np.asarray(result.transformation, dtype=np.float64)

    if result is None:
        raise RuntimeError('ICP 未得到有效结果（降采样后点云为空）。')

    # 如果 color_icp_weight<1 也希望保留几何配准效果，按权重决定最终结果。
    if color_enabled and color_weight < 1.0:
        # 目前只做简单线性选择，color_icp_weight >= 0.5 时使用彩色结果，否则保持几何结果。
        if color_weight < 0.5:
            # 再跑一次几何 ICP，忽略颜色（作为备份）
            current_transform_geom = np.eye(4, dtype=np.float64)
            result_geom = None
            for level, threshold in enumerate(thresholds):
                scale = max(1.0, float(2 ** (len(thresholds) - level - 1)))
                source_down = source.voxel_down_sample(voxel_size * scale)
                target_down = target.voxel_down_sample(voxel_size * scale)
                if len(source_down.points) == 0 or len(target_down.points) == 0:
                    continue
                result_geom = o3d.pipelines.registration.registration_icp(
                    source_down,
                    target_down,
                    float(threshold),
                    current_transform_geom,
                    o3d.pipelines.registration.TransformationEstimationPointToPoint(with_scaling=False),
                    o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=int(request.max_iteration)),
                )
                current_transform_geom = np.asarray(result_geom.transformation, dtype=np.float64)
            if color_weight < 0.25:
                current_transform = current_transform_geom
            else:
                # 0.25<=w<0.5 采用颜色/几何混合策略，通过回退精度但不直接插值
                current_transform = current_transform
        # w>=0.5保留颜色ICP结果

    return current_transform, {
        'fitness': float(result.fitness),
        'inlier_rmse': float(result.inlier_rmse),
        'icp_color_enabled': bool(color_enabled),
        'icp_color_weight': float(color_weight),
    }


class GeometryEnhancer:
    """Runtime mesh enhancer with preloaded mesh assets."""

    def __init__(self, ctx):
        self.ctx = ctx
        self._asset_cache: dict[str, MeshAsset] = {}

    def preload_configured_meshes(self):
        for mesh_name in sorted(set(getattr(self.ctx, 'geometry_enhancement_mesh_names', {}).values())):
            self.get_mesh_asset(mesh_name)

    def get_mesh_asset(self, mesh_name: str) -> MeshAsset:
        mesh_name = str(mesh_name)
        if mesh_name in self._asset_cache:
            return self._asset_cache[mesh_name]

        assets_root = str(getattr(self.ctx, 'geometry_enhancement_assets_root', ''))
        mesh_dir = os.path.join(assets_root, mesh_name)
        visual_path = _resolve_visual_mesh_path(mesh_dir)
        metadata_path = _resolve_metadata_path(mesh_dir)
        with open(metadata_path, 'r', encoding='utf-8') as f:
            metadata = json.load(f)
        raw_asset = _load_trimesh_asset(visual_path)
        mesh = _coerce_trimesh_mesh(raw_asset, path=visual_path)
        mesh_local = _apply_metadata_transform(mesh, metadata)
        asset = MeshAsset(
            mesh_name=mesh_name,
            visual_path=visual_path,
            metadata_path=metadata_path,
            metadata=metadata,
            mesh_local=mesh_local,
        )
        self._asset_cache[mesh_name] = asset
        return asset

    def build_request(
        self,
        role: str,
        observed_pcd: np.ndarray,
        *,
        frame_idx: int = 0,
        reference_bbox: np.ndarray | None = None,
        selection_scene_pcd: np.ndarray | None = None,
        sampling_mode_override: str | None = None,
    ) -> Optional[GeometryEnhancementRequest]:
        mesh_names = getattr(self.ctx, 'geometry_enhancement_mesh_names', {}) or {}
        mesh_name = mesh_names.get(str(role), None)
        if mesh_name is None or str(mesh_name).strip() == '':
            return None
        sampling_mode = str(sampling_mode_override).lower() if sampling_mode_override is not None and str(sampling_mode_override).strip() != '' else str(getattr(self.ctx, 'geometry_enhancement_sampling_mode', 'fps')).lower()
        rotation_constraints = getattr(self.ctx, 'geometry_enhancement_rotation_constraints', {}) or {}
        rotation_constraint = str(rotation_constraints.get(str(role), '') or '').strip().lower()
        return GeometryEnhancementRequest(
            role=str(role),
            observed_pcd=_as_numpy_pcd(observed_pcd),
            mesh_name=str(mesh_name),
            reference_bbox=None if reference_bbox is None else np.asarray(reference_bbox, dtype=np.float32),
            selection_scene_pcd=None if selection_scene_pcd is None else _as_numpy_pcd(selection_scene_pcd),
            frame_idx=int(frame_idx),
            points_per_object=int(getattr(self.ctx, 'geometry_enhancement_points_per_object', 1024)),
            oversample_factor=int(getattr(self.ctx, 'geometry_enhancement_oversample_factor', 4)),
            voxel_size=float(getattr(self.ctx, 'geometry_enhancement_icp_voxel_size', 0.003)),
            max_correspondence_distance=float(getattr(self.ctx, 'geometry_enhancement_icp_max_correspondence_distance', 0.02)),
            max_iteration=int(getattr(self.ctx, 'geometry_enhancement_icp_max_iteration', 80)),
            random_points=int(getattr(self.ctx, 'geometry_enhancement_icp_random_points', 4096)),
            sampling_mode=sampling_mode,
            strict=bool(getattr(self.ctx, 'geometry_enhancement_strict', False)),
            color_icp_weight=float(getattr(self.ctx, 'geometry_enhancement_color_icp_weight', 0.0)),
            source_name=str(getattr(self.ctx, 'source_name', '') or ''),
            rotation_constraint=rotation_constraint,
        )

    def enhance(self, request: GeometryEnhancementRequest) -> GeometryEnhancementResult:
        observed_pcd = _as_numpy_pcd(request.observed_pcd)
        if observed_pcd.shape[0] == 0:
            return GeometryEnhancementResult(
                role=request.role,
                mesh_name=request.mesh_name,
                enhanced_pcd=observed_pcd,
                report=GeometryEnhancementReport(success=False, stage='input', reason='observed_pcd_empty'),
            )

        asset = self.get_mesh_asset(request.mesh_name)
        observed_small = _downsample_for_alignment(observed_pcd, request.random_points)
        observed_fallback_rgb = _as_rgb255(np.mean(observed_pcd[:, 3:6], axis=0)).astype(np.uint8)
        authoritative_rgb = None
        if bool(getattr(self.ctx, 'geometry_enhancement_source_color_authority', False)):
            mesh_rgb = _extract_mesh_authoritative_rgb(
                asset.mesh_local,
                source_visual_path=str(getattr(asset, 'visual_path', '') or ''),
            )
            observed_rgb = _as_rgb255(observed_fallback_rgb).reshape(3)
            # 论文可视化更信任源观测颜色；GLB 被 trimesh 读成纯黑时不覆盖源 mask 颜色。
            if mesh_rgb is None or (
                np.allclose(_as_rgb255(mesh_rgb).reshape(3), np.zeros((3,), dtype=np.float32), atol=1.0)
                and not np.allclose(observed_rgb, np.zeros((3,), dtype=np.float32), atol=1.0)
            ):
                authoritative_rgb = observed_rgb
            else:
                authoritative_rgb = mesh_rgb
        fallback_rgb = observed_fallback_rgb if authoritative_rgb is None else _as_rgb255(authoritative_rgb).astype(np.uint8)

        oversample_count = max(int(request.points_per_object) * max(int(request.oversample_factor), 1), int(request.points_per_object))
        mesh_sample_local = _sample_mesh_surface(asset.mesh_local, oversample_count, fallback_rgb=observed_fallback_rgb)
        coarse_transform, coarse_metrics = _estimate_coarse_transform(
            mesh_sample_local,
            observed_small,
            request=request,
        )
        coarse_mesh_pcd = _transform_pcd(mesh_sample_local, coarse_transform)
        world_transform = coarse_transform.copy()
        icp_transform = np.eye(4, dtype=np.float64)
        selection_reference_bbox = None
        reference_bbox_delta = None
        transformed_reference_bbox_corners = None
        metrics = {
            'observed_count': int(observed_pcd.shape[0]),
            **dict(coarse_metrics),
            'coarse_mean_nn': _nearest_neighbor_mean_distance(observed_small[:, :3], coarse_mesh_pcd[:, :3]),
            'target_full_scene_icp_requested': False,
            'target_full_scene_icp_enabled': False,
            'source_color_authority_enabled': bool(getattr(self.ctx, 'geometry_enhancement_source_color_authority', False)),
            'source_color_authority_rgb': None if authoritative_rgb is None else _as_rgb255(authoritative_rgb).reshape(3).astype(float).tolist(),
        }

        try:
            icp_transform, icp_metrics = _run_observed_to_mesh_icp(
                observed_small[:, :3],
                coarse_mesh_pcd[:, :3],
                request,
                observed_rgb=observed_small[:, 3:6] if observed_small.shape[1] >= 6 else None,
                target_rgb=coarse_mesh_pcd[:, 3:6] if coarse_mesh_pcd.shape[1] >= 6 else None,
            )
            world_transform = np.linalg.inv(icp_transform) @ coarse_transform
            world_transform = _apply_realworld_upright_constraint(request, world_transform, metrics, mesh_sample_local=mesh_sample_local)
            metrics.update(icp_metrics)
            metrics['stage'] = 'icp'
        except Exception as exc:
            if request.strict:
                raise
            metrics['icp_warning'] = repr(exc)
            metrics['stage'] = 'coarse_only'

        matching_observed_pcd = observed_pcd
        matching_small = observed_small
        metrics['matching_observed_count'] = int(matching_observed_pcd.shape[0])
        metrics['matching_strategy'] = 'raw_observed_bbox_points'

        if request.reference_bbox is not None and request.selection_scene_pcd is not None:
            metrics['reference_bbox_source'] = 'demogen_bbox'
            try:
                selection_reference_bbox = _build_transformable_selection_bbox(
                    np.asarray(request.reference_bbox, dtype=np.float32),
                    observed_pcd,
                    request=request,
                )
                reference_bbox_delta = _rigid_delta_from_poses(coarse_transform, world_transform)
                transformed_reference_bbox_corners = _transform_bbox_corners(selection_reference_bbox, reference_bbox_delta)
                metrics['selection_reference_bbox'] = np.asarray(selection_reference_bbox, dtype=np.float32).tolist()
                reselection = _select_points_in_transformed_bbox(
                    request.selection_scene_pcd,
                    selection_reference_bbox,
                    reference_bbox_delta,
                    use_obb=True,
                )
                metrics['reference_bbox_delta'] = np.asarray(reference_bbox_delta, dtype=np.float32).tolist()
                metrics['transformed_reference_bbox_corners'] = np.asarray(transformed_reference_bbox_corners, dtype=np.float32).tolist()
                metrics['transformed_reference_bbox_selected_count'] = int(reselection.shape[0])
                if reselection.shape[0] > 0:
                    matching_observed_pcd = reselection
                    matching_small = _downsample_for_alignment(reselection, request.random_points)
                    metrics['matching_observed_count'] = int(matching_observed_pcd.shape[0])
                    metrics['matching_strategy'] = 'transformed_demogen_bbox'
                    try:
                        icp_transform, icp_metrics = _run_observed_to_mesh_icp(
                            matching_small[:, :3],
                            coarse_mesh_pcd[:, :3],
                            request,
                            observed_rgb=matching_small[:, 3:6] if matching_small.shape[1] >= 6 else None,
                            target_rgb=coarse_mesh_pcd[:, 3:6] if coarse_mesh_pcd.shape[1] >= 6 else None,
                        )
                        world_transform = np.linalg.inv(icp_transform) @ coarse_transform
                        world_transform = _apply_realworld_upright_constraint(request, world_transform, metrics, mesh_sample_local=mesh_sample_local)
                        metrics.update({f'reselection_{k}': v for k, v in icp_metrics.items()})
                        metrics['stage'] = 'icp_reselected'
                    except Exception as exc:
                        if request.strict:
                            raise
                        metrics['reselection_icp_warning'] = repr(exc)
                else:
                    metrics['matching_strategy'] = 'raw_observed_bbox_points'
                    metrics['transformed_reference_bbox_empty_fallback'] = True
            except Exception as exc:
                if request.strict:
                    raise
                metrics['transformed_reference_bbox_warning'] = repr(exc)

        final_oversample = _sample_mesh_surface(
            asset.mesh_local,
            oversample_count,
            fallback_rgb=fallback_rgb,
            force_rgb=authoritative_rgb,
        )
        final_world_pcd = _transform_pcd(final_oversample, world_transform)
        enhanced_pcd, post_metrics = _camera_aware_post_clip_and_resample(
            self.ctx,
            final_world_pcd,
            int(request.frame_idx),
            int(request.points_per_object),
            str(request.sampling_mode).lower(),
            mesh=asset.mesh_local,
            world_transform=world_transform,
            fallback_rgb=fallback_rgb,
            force_rgb=authoritative_rgb,
        )
        metrics.update(post_metrics)
        metrics['enhanced_count'] = int(enhanced_pcd.shape[0])
        metrics['final_mean_nn'] = _nearest_neighbor_mean_distance(matching_small[:, :3], enhanced_pcd[:, :3])

        return GeometryEnhancementResult(
            role=request.role,
            mesh_name=request.mesh_name,
            enhanced_pcd=enhanced_pcd.astype(np.float32),
            report=GeometryEnhancementReport(
                success=True,
                stage=str(metrics.get('stage', 'done')),
                reason='',
                metrics=metrics,
            ),
            coarse_transform=coarse_transform.astype(np.float32),
            icp_transform=icp_transform.astype(np.float32),
            world_transform=world_transform.astype(np.float32),
            selection_reference_bbox=None if selection_reference_bbox is None else np.asarray(selection_reference_bbox, dtype=np.float32),
            reference_bbox_delta=None if reference_bbox_delta is None else np.asarray(reference_bbox_delta, dtype=np.float32),
            transformed_reference_bbox_corners=None if transformed_reference_bbox_corners is None else np.asarray(transformed_reference_bbox_corners, dtype=np.float32),
        )


def _emit_debug(debug_hook: Optional[Callable[[dict], None]], payload: dict[str, Any]):
    if debug_hook is None:
        return
    try:
        serializable = {}
        for key, value in payload.items():
            if isinstance(value, np.ndarray):
                serializable[str(key)] = value.tolist()
            elif isinstance(value, dict):
                serializable[str(key)] = value
            else:
                serializable[str(key)] = value
        debug_hook(serializable)
    except Exception:
        pass


def maybe_enhance_role_geometry(
    ctx,
    *,
    role: str,
    observed_pcd: np.ndarray,
    frame_idx: int = 0,
    reference_bbox: np.ndarray | None = None,
    selection_scene_pcd: np.ndarray | None = None,
    debug_hook: Optional[Callable[[dict], None]] = None,
) -> np.ndarray:
    """Enhance one role's geometry when mesh enhancement is enabled; otherwise pass through."""
    if not bool(getattr(ctx, 'geometry_enhancement_enabled', False)):
        return observed_pcd

    enhancer = getattr(ctx, '_geometry_enhancer', None)
    if enhancer is None:
        enhancer = GeometryEnhancer(ctx)
        ctx._geometry_enhancer = enhancer

    request = enhancer.build_request(
        role,
        observed_pcd,
        frame_idx=frame_idx,
        reference_bbox=reference_bbox,
        selection_scene_pcd=selection_scene_pcd,
    )
    if request is None:
        return observed_pcd

    try:
        result = enhancer.enhance(request)
        _emit_debug(debug_hook, {
            'event': 'mesh_enhancement',
            'role': str(role),
            'frame_idx': int(frame_idx),
            'mesh_name': str(result.mesh_name),
            'success': bool(result.report.success),
            'report': result.report.to_dict(),
        })
        if result.report.success:
            return result.enhanced_pcd
        return observed_pcd
    except Exception as exc:
        _emit_debug(debug_hook, {
            'event': 'mesh_enhancement',
            'role': str(role),
            'frame_idx': int(frame_idx),
            'mesh_name': str(request.mesh_name),
            'success': False,
            'error': repr(exc),
        })
        if bool(getattr(ctx, 'geometry_enhancement_strict', False)):
            raise
        cprint(f"[WARN] {role} mesh enhancement 失败，回退原始点云：{exc}", 'yellow')
        return observed_pcd


def model_role_geometry_from_keyframe(
    ctx,
    modeling_input,
    *,
    anchor_transform: np.ndarray | None = None,
    sampling_mode_override: str | None = None,
    debug_hook: Optional[Callable[[dict], None]] = None,
) -> KeyframeRoleModelResult:
    """Build a reusable role geometry asset from one keyframe modeling input.

    Current BBHL usage models the target block from frame-0 observation and then
    places the modeled asset at its new initial world pose. Future tasks can keep
    using the same entry but provide richer edit schedules later.
    """
    role = str(getattr(modeling_input, 'role', 'unknown'))
    keyframe = getattr(modeling_input, 'keyframe', None)
    if keyframe is None:
        raise ValueError('modeling_input.keyframe 缺失，无法进行关键帧角色建模。')

    observed_pcd = _as_numpy_pcd(getattr(keyframe, 'point_cloud'))
    selection_scene_pcd = getattr(modeling_input, 'selection_scene_pcd', None)
    if selection_scene_pcd is not None:
        selection_scene_pcd = _as_numpy_pcd(selection_scene_pcd)

    enhancement_result: Optional[GeometryEnhancementResult] = None
    request = build_geometry_enhancement_request(
        ctx,
        role,
        observed_pcd,
        frame_idx=int(getattr(keyframe, 'frame_idx', 0)),
        reference_bbox=getattr(keyframe, 'bbox', None),
        selection_scene_pcd=selection_scene_pcd,
        sampling_mode_override=sampling_mode_override,
    )

    modeled_pcd = observed_pcd
    enhancement_report = GeometryEnhancementReport(success=True, stage='passthrough', reason='mesh_enhancement_disabled_or_unconfigured')
    if request is not None and bool(getattr(ctx, 'geometry_enhancement_enabled', False)):
        try:
            enhancement_result = enhance_geometry(ctx, request)
            enhancement_report = enhancement_result.report
            if enhancement_result.report.success:
                modeled_pcd = enhancement_result.enhanced_pcd
            _emit_debug(debug_hook, {
                'event': 'keyframe_role_model',
                'role': role,
                'frame_idx': int(getattr(keyframe, 'frame_idx', 0)),
                'used_mesh_enhancement': True,
                'enhancement_report': enhancement_report.to_dict(),
            })
        except Exception as exc:
            _emit_debug(debug_hook, {
                'event': 'keyframe_role_model',
                'role': role,
                'frame_idx': int(getattr(keyframe, 'frame_idx', 0)),
                'used_mesh_enhancement': True,
                'success': False,
                'error': repr(exc),
            })
            if bool(getattr(ctx, 'geometry_enhancement_strict', False)):
                raise
            cprint(f"[WARN] {role} 关键帧角色建模失败，回退关键帧原始点云：{exc}", 'yellow')
            enhancement_result = None
            enhancement_report = GeometryEnhancementReport(success=False, stage='keyframe_model_fallback', reason=repr(exc))
            modeled_pcd = observed_pcd
    else:
        _emit_debug(debug_hook, {
            'event': 'keyframe_role_model',
            'role': role,
            'frame_idx': int(getattr(keyframe, 'frame_idx', 0)),
            'used_mesh_enhancement': False,
            'reason': 'mesh_enhancement_disabled_or_unconfigured',
        })

    renderable_mesh = None
    anchor_tf = np.eye(4, dtype=np.float32) if anchor_transform is None else np.asarray(anchor_transform, dtype=np.float32)
    if enhancement_result is not None and enhancement_result.world_transform is not None:
        try:
            enhancer = getattr(ctx, '_geometry_enhancer', None)
            if enhancer is None:
                enhancer = GeometryEnhancer(ctx)
                ctx._geometry_enhancer = enhancer
            mesh_asset = enhancer.get_mesh_asset(str(enhancement_result.mesh_name))
            metadata_local_from_source_visual = _metadata_rigid_transform_matrix(mesh_asset.metadata)
            modeled_local_from_source_visual = np.asarray(anchor_tf, dtype=np.float64) @ np.asarray(enhancement_result.world_transform, dtype=np.float64) @ metadata_local_from_source_visual
            mesh_local = mesh_asset.mesh_local.copy()
            mesh_local.apply_transform(np.asarray(enhancement_result.world_transform, dtype=np.float64))
            mesh_local.apply_transform(np.asarray(anchor_tf, dtype=np.float64))
            renderable_mesh = role_geometry_edit.RenderableRoleMeshAsset(
                mesh_name=str(enhancement_result.mesh_name),
                mesh_local=mesh_local,
                fallback_rgb=np.asarray(np.mean(modeled_pcd[:, 3:6], axis=0), dtype=np.float32).reshape(3),
                source_visual_path=str(mesh_asset.visual_path),
                source_visual_local_from_mesh=np.asarray(modeled_local_from_source_visual, dtype=np.float32),
                source_visual_scale=np.asarray(mesh_asset.metadata.get('scale', [1.0, 1.0, 1.0]), dtype=np.float32).reshape(3),
                meta={
                    'visual_path': str(mesh_asset.visual_path),
                    'metadata_path': str(mesh_asset.metadata_path),
                    'render_source': 'keyframe_mesh_enhancement',
                    'prefer_baked_mesh_world_pose': bool(str(role).strip().lower() == 'conveyer_belt'),
                    'mesh_has_embedded_color': bool(_mesh_has_embedded_color(mesh_local, source_visual_path=str(mesh_asset.visual_path))),
                    'source_visual_path': str(mesh_asset.visual_path),
                    'source_visual_local_from_mesh': np.asarray(modeled_local_from_source_visual, dtype=np.float32).tolist(),
                },
            )
        except Exception:
            renderable_mesh = None
    if renderable_mesh is None:
        try:
            import trimesh

            modeled_xyz = np.asarray(modeled_pcd[:, :3], dtype=np.float32)
            if modeled_xyz.shape[0] >= 4:
                fallback_mesh = trimesh.points.PointCloud(modeled_xyz).convex_hull
                fallback_vertices = np.asarray(getattr(fallback_mesh, 'vertices', np.zeros((0, 3))), dtype=np.float32)
                fallback_faces = np.asarray(getattr(fallback_mesh, 'faces', np.zeros((0, 3))), dtype=np.int32)
                if fallback_vertices.ndim == 2 and fallback_vertices.shape[0] > 0 and fallback_faces.ndim == 2 and fallback_faces.shape[0] > 0:
                    fallback_rgb = np.asarray(np.mean(modeled_pcd[:, 3:6], axis=0), dtype=np.float32).reshape(3)
                    renderable_mesh = role_geometry_edit.RenderableRoleMeshAsset(
                        mesh_name=f'{role}_modeled_pcd_convex_hull',
                        mesh_local=fallback_mesh,
                        fallback_rgb=fallback_rgb,
                        source_visual_path=None,
                        source_visual_local_from_mesh=None,
                        meta={
                            'render_source': 'modeled_pcd_convex_hull_fallback',
                            'mesh_has_embedded_color': False,
                            'source_visual_path': None,
                            'source_visual_local_from_mesh': None,
                        },
                    )
        except Exception:
            renderable_mesh = None

    anchored_pcd = _transform_pcd(modeled_pcd, anchor_tf)
    asset = role_geometry_edit.build_role_geometry_asset(
        role,
        anchored_pcd,
        anchor_frame_idx=int(getattr(keyframe, 'frame_idx', 0)),
        renderable_mesh=renderable_mesh,
        meta={
            'source_demo_idx': int(getattr(modeling_input, 'source_demo_idx', -1)),
            'source_bbox': None if getattr(keyframe, 'bbox', None) is None else np.asarray(getattr(keyframe, 'bbox'), dtype=np.float32),
            'keyframe_semantic': getattr(keyframe, 'meta', {}).get('semantic'),
            'modeling_semantic': getattr(modeling_input, 'meta', {}).get('semantic'),
            'anchor_transform': np.asarray(anchor_tf, dtype=np.float32),
            'modeling_kind': 'keyframe_role_geometry_asset',
        },
    )
    metrics = {
        'source_demo_idx': int(getattr(modeling_input, 'source_demo_idx', -1)),
        'selection_scene_count': 0 if selection_scene_pcd is None else int(selection_scene_pcd.shape[0]),
        'observed_keyframe_count': int(observed_pcd.shape[0]),
        'modeled_count': int(anchored_pcd.shape[0]),
        'keyframe_semantic': getattr(keyframe, 'meta', {}).get('semantic'),
        'modeling_semantic': getattr(modeling_input, 'meta', {}).get('semantic'),
    }
    return KeyframeRoleModelResult(
        role=role,
        frame_idx=int(getattr(keyframe, 'frame_idx', 0)),
        modeled_pcd=anchored_pcd,
        asset=asset,
        enhancement_report=enhancement_report,
        enhancement_result=enhancement_result,
        anchor_transform=anchor_tf,
        metrics=metrics,
    )


def build_geometry_enhancement_request(
    ctx,
    role: str,
    observed_pcd: np.ndarray,
    *,
    frame_idx: int = 0,
    reference_bbox: np.ndarray | None = None,
    selection_scene_pcd: np.ndarray | None = None,
    sampling_mode_override: str | None = None,
) -> Optional[GeometryEnhancementRequest]:
    enhancer = getattr(ctx, '_geometry_enhancer', None)
    if enhancer is None:
        enhancer = GeometryEnhancer(ctx)
        ctx._geometry_enhancer = enhancer
    return enhancer.build_request(
        role,
        observed_pcd,
        frame_idx=frame_idx,
        reference_bbox=reference_bbox,
        selection_scene_pcd=selection_scene_pcd,
        sampling_mode_override=sampling_mode_override,
    )


def enhance_geometry(ctx, request: GeometryEnhancementRequest) -> GeometryEnhancementResult:
    enhancer = getattr(ctx, '_geometry_enhancer', None)
    if enhancer is None:
        enhancer = GeometryEnhancer(ctx)
        ctx._geometry_enhancer = enhancer
    return enhancer.enhance(request)


__all__ = [
    'GeometryEnhancementRequest',
    'GeometryEnhancementReport',
    'GeometryEnhancementResult',
    'KeyframeRoleModelResult',
    'GeometryEnhancer',
    'build_geometry_enhancement_request',
    'enhance_geometry',
    'get_cached_keyframe_role_model',
    'keyframe_model_cache_key',
    'maybe_enhance_role_geometry',
    'model_role_geometry_from_keyframe',
]