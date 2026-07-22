"""Scene editing helpers shared by augmentation pipelines."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Iterable, Mapping, Optional, Sequence

import numpy as np
from scipy.spatial import cKDTree

from utils.pcd import pcd_pipeline, pcd_utils
from . import articulated_geometry_edit, geometry_enhancement, renderer_observation_adapter, role_geometry_edit, task_adapter


@dataclass(frozen=True)
class RigidGeometryStateObservationInput:
    asset: role_geometry_edit.RoleGeometryAsset
    world_from_local: np.ndarray
    meta: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class ArticulatedGeometryStateObservationInput:
    asset: articulated_geometry_edit.ArticulatedRoleAsset
    link_world_from_local: Mapping[str, np.ndarray]
    base_world_pose: np.ndarray | None = None
    meta: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class GeometryStateCameraFinalObservationRequest:
    rigid_geometry_states: tuple[RigidGeometryStateObservationInput, ...] = ()
    articulated_geometry_states: tuple[ArticulatedGeometryStateObservationInput, ...] = ()
    source_observation_scene: np.ndarray | None = None
    # w/o RPC 把“源观测机械臂点云”作为逐帧动态 patch 放进新 scene，
    # 只替代 RPC/FK articulated robot 输入，不能把整帧 source observation 当成最终场景。
    supplemental_pointcloud_parts: tuple[np.ndarray, ...] = ()
    source_frame_idx: int | None = None
    source_kind: str = 'geometry_asset_pose_camera_scene'
    camera_request: dict[str, object] | None = None
    meta: dict[str, object] = field(default_factory=dict)


def normalize_pcd_rgb255(pcd: np.ndarray) -> np.ndarray:
    arr = np.asarray(pcd)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 6:
        return arr.copy()
    out = arr.copy()
    rgb = np.asarray(out[:, 3:6], dtype=np.float32)
    finite = rgb[np.isfinite(rgb)]
    if finite.size == 0:
        return out
    if float(np.max(finite)) <= 1.5:
        out[:, 3:6] = np.clip(rgb * 255.0, 0.0, 255.0)
    return out


def prepare_source_pcd(ctx, source_pcd: np.ndarray, frame_idx: int, *, mode: str = 'behind') -> np.ndarray:
    """Apply common per-frame source point cloud pre-processing."""
    prepared = source_pcd.copy()
    if getattr(ctx, 'enable_visibility_clipping', False):
        prepared = ctx._clip_pcd_by_visibility(prepared, frame_idx, mode=mode)
    if bool(getattr(ctx, 'geometry_enhancement_enabled', False)):
        prepared = normalize_pcd_rgb255(prepared)
    return prepared


def _bake_rigid_renderable_mesh_color(
    mesh_local,
    fallback_rgb: np.ndarray | None,
    *,
    source_visual_path: str | None = None,
):
    if mesh_local is None or fallback_rgb is None:
        return mesh_local
    try:
        if renderer_observation_adapter._mesh_has_embedded_color(
            mesh_local,
            source_visual_path=source_visual_path,
        ):
            return mesh_local
    except Exception:
        pass
    try:
        import trimesh
        from trimesh.visual.material import PBRMaterial

        mesh = mesh_local.copy() if hasattr(mesh_local, 'copy') else mesh_local
        vertices = np.asarray(getattr(mesh, 'vertices', np.zeros((0, 3))), dtype=np.float32)
        if vertices.ndim != 2 or vertices.shape[0] <= 0:
            return mesh_local
        faces = np.asarray(getattr(mesh, 'faces', np.zeros((0, 3))), dtype=np.int32)
        rgb = geometry_enhancement._as_rgb255(np.asarray(fallback_rgb, dtype=np.float32).reshape(3)).astype(np.uint8)
        rgba = np.asarray([rgb[0], rgb[1], rgb[2], 255], dtype=np.uint8).reshape(1, 4)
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


def bbox_contains_mask(pcd: np.ndarray, bbox: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """Return a boolean mask for points inside the given bbox."""
    if bbox is None or pcd is None or pcd.size == 0:
        return None
    try:
        return pcd_utils.bbox_membership_mask(pcd, bbox)
    except Exception:
        return None


def bboxes_union_mask(pcd: np.ndarray, bboxes: Optional[Sequence[np.ndarray]]) -> Optional[np.ndarray]:
    """Return a boolean mask for points inside any provided bbox."""
    if pcd is None or pcd.size == 0 or not bboxes:
        return None

    union_mask = None
    for bbox in bboxes:
        mask = bbox_contains_mask(pcd, bbox)
        if mask is None:
            continue
        union_mask = mask if union_mask is None else (union_mask | mask)
    return union_mask


def proximity_union_mask(
    pcd: np.ndarray,
    reference_point_clouds: Optional[Sequence[np.ndarray]],
    *,
    radius: float,
) -> Optional[np.ndarray]:
    """Return a boolean mask for points close to any reference point cloud."""
    if pcd is None or pcd.size == 0 or not reference_point_clouds:
        return None
    try:
        query_xyz = np.asarray(pcd[:, :3], dtype=np.float32)
        merged_ref = concat_point_cloud_parts(list(reference_point_clouds), reference=pcd)
        if merged_ref is None or merged_ref.size == 0:
            return None
        ref_xyz = np.asarray(merged_ref[:, :3], dtype=np.float32)
        if ref_xyz.shape[0] == 0:
            return None
        tree = cKDTree(ref_xyz)
        nearest = tree.query(query_xyz, k=1)[0]
        return np.asarray(nearest <= float(radius), dtype=bool)
    except Exception:
        return None


def concat_point_cloud_parts(parts: Sequence[np.ndarray], *, reference: Optional[np.ndarray] = None) -> np.ndarray:
    """Concatenate non-empty point cloud parts while preserving feature dims."""
    valid_parts = [part for part in parts if part is not None and getattr(part, 'size', 0) > 0]
    if valid_parts:
        return np.concatenate(valid_parts, axis=0)

    if reference is not None and getattr(reference, 'ndim', 0) == 2:
        return np.zeros((0, reference.shape[1]), dtype=reference.dtype)
    return np.zeros((0, 6), dtype=np.float32)


def concat_role_frame_states(
    frame_states: Sequence[role_geometry_edit.RoleGeometryFrameState],
    *,
    reference: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Concatenate world-space role frame states into one scene part."""
    return role_geometry_edit.merge_role_frame_parts(
        [state.point_cloud_world for state in frame_states],
        reference=reference,
    )


def concat_articulated_role_frame_states(
    frame_states: Sequence[articulated_geometry_edit.ArticulatedRoleFrameState],
    *,
    reference: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Concatenate merged articulated frame states into one scene part."""
    return role_geometry_edit.merge_role_frame_parts(
        [state.merged_point_cloud_world for state in frame_states],
        reference=reference,
    )


def _geometry_state_request_reference(
    geometry_state_camera_request: GeometryStateCameraFinalObservationRequest,
) -> np.ndarray:
    source_scene = getattr(geometry_state_camera_request, 'source_observation_scene', None)
    if source_scene is not None:
        source_arr = np.asarray(source_scene)
        if source_arr.ndim == 2:
            return source_arr

    for part in tuple(getattr(geometry_state_camera_request, 'supplemental_pointcloud_parts', ()) or ()):
        part_arr = np.asarray(part)
        if part_arr.ndim == 2:
            return part_arr

    for item in list(geometry_state_camera_request.rigid_geometry_states or ()):
        asset_pcd = getattr(item.asset, 'point_cloud_local', None)
        if asset_pcd is None:
            continue
        asset_arr = np.asarray(asset_pcd)
        if asset_arr.ndim == 2:
            return asset_arr

    for item in list(geometry_state_camera_request.articulated_geometry_states or ()):
        for link in tuple(getattr(item.asset, 'links', ()) or ()):
            link_pcd = getattr(link, 'point_cloud_local', None)
            if link_pcd is None:
                continue
            link_arr = np.asarray(link_pcd)
            if link_arr.ndim == 2:
                return link_arr

    return np.zeros((0, 6), dtype=np.float32)


def concat_rigid_geometry_states(
    geometry_states: Sequence[RigidGeometryStateObservationInput],
    *,
    frame_idx: int,
    reference: Optional[np.ndarray] = None,
) -> np.ndarray:
    if not geometry_states:
        return role_geometry_edit.merge_role_frame_parts([], reference=reference)

    editor = role_geometry_edit.TemporalRoleEditor()
    parts = []
    for item in geometry_states:
        frame_state = editor.materialize_frame_state(
            item.asset,
            frame_idx=int(frame_idx),
            world_from_local=np.asarray(item.world_from_local, dtype=np.float32),
            meta=dict(item.meta),
        )
        parts.append(frame_state.point_cloud_world)
    return role_geometry_edit.merge_role_frame_parts(parts, reference=reference)


def concat_articulated_geometry_states(
    geometry_states: Sequence[ArticulatedGeometryStateObservationInput],
    *,
    frame_idx: int,
    reference: Optional[np.ndarray] = None,
) -> np.ndarray:
    if not geometry_states:
        return role_geometry_edit.merge_role_frame_parts([], reference=reference)

    editor = articulated_geometry_edit.ArticulatedRoleEditor()
    parts = []
    for item in geometry_states:
        frame_state = editor.materialize_frame_state(
            item.asset,
            frame_idx=int(frame_idx),
            link_world_from_local={
                str(name): np.asarray(transform, dtype=np.float32)
                for name, transform in dict(item.link_world_from_local).items()
            },
            base_world_pose=None if item.base_world_pose is None else np.asarray(item.base_world_pose, dtype=np.float32),
            meta=dict(item.meta),
        )
        parts.append(frame_state.merged_point_cloud_world)
    return role_geometry_edit.merge_role_frame_parts(parts, reference=reference)


def _render_single_mesh_visible_surface(
    ctx,
    *,
    mesh_local,
    world_from_mesh: np.ndarray,
    frame_idx: int,
    target_n: int,
    fallback_rgb: np.ndarray | None,
    color_override_rgb: np.ndarray | None = None,
    apply_final_cap: bool = True,
) -> tuple[np.ndarray, dict]:
    effective_fallback_rgb = color_override_rgb if color_override_rgb is not None else fallback_rgb
    render_target_n = int(target_n) if apply_final_cap else 0
    rendered, metrics = geometry_enhancement._camera_position_resample(
        ctx,
        mesh_local,
        np.asarray(world_from_mesh, dtype=np.float64),
        int(frame_idx),
        render_target_n,
        np.asarray(effective_fallback_rgb if effective_fallback_rgb is not None else np.array([255.0, 255.0, 255.0], dtype=np.float32), dtype=np.float32),
        force_rgb=(None if color_override_rgb is None else np.asarray(color_override_rgb, dtype=np.float32).reshape(3)),
    )
    rendered = np.asarray(rendered, dtype=np.float32)
    if bool(getattr(ctx, 'pcd_crop', False)) and rendered.size != 0:
        try:
            bb = np.asarray(getattr(ctx, 'pcd_crop_bbox', None), dtype=np.float32)
            if bb.shape == (2, 3):
                xyz = np.asarray(rendered[:, :3], dtype=np.float32)
                inside = np.all((xyz >= bb[0]) & (xyz <= bb[1]), axis=1)
                rendered = rendered[inside]
        except Exception as exc:
            metrics['bbox_crop_warning'] = repr(exc)
    metrics['post_visibility_count'] = int(rendered.shape[0])
    metrics['post_crop_count'] = int(rendered.shape[0])
    metrics['post_resample_count'] = int(rendered.shape[0])
    if not apply_final_cap:
        metrics['position_cap_applied'] = False
        metrics['position_cap_sampler'] = None
        metrics['route2_part_cap_bypassed'] = True
        metrics['position_underfilled'] = False
    return rendered, metrics


def _build_scene_renderable_observation_inputs(
    geometry_state_camera_request: GeometryStateCameraFinalObservationRequest,
) -> tuple[list[renderer_observation_adapter.RendererObservationRenderable], list[dict], list[dict], list[dict]]:
    renderables: list[renderer_observation_adapter.RendererObservationRenderable] = []
    rigid_fallbacks: list[dict] = []
    articulated_fallbacks: list[dict] = []
    articulated_color_metrics: list[dict] = []

    for item in list(geometry_state_camera_request.rigid_geometry_states or ()):
        renderable_mesh = getattr(item.asset, 'renderable_mesh', None)
        if renderable_mesh is None or getattr(renderable_mesh, 'mesh_local', None) is None:
            rigid_fallbacks.append({
                'role': str(getattr(item.asset, 'role', 'unknown')),
                'reason': 'missing_renderable_mesh',
            })
            continue
        baked_mesh_local = _bake_rigid_renderable_mesh_color(
            getattr(renderable_mesh, 'mesh_local', None),
            getattr(renderable_mesh, 'fallback_rgb', None),
            source_visual_path=getattr(renderable_mesh, 'source_visual_path', None),
        )
        prefer_baked_mesh_world_pose = bool(getattr(renderable_mesh, 'meta', {}).get('prefer_baked_mesh_world_pose', False))
        renderables.append(renderer_observation_adapter.RendererObservationRenderable(
            kind='rigid',
            role=str(getattr(item.asset, 'role', 'unknown')),
            mesh_local=baked_mesh_local,
            world_from_mesh=(np.eye(4, dtype=np.float32) if prefer_baked_mesh_world_pose else np.asarray(item.world_from_local, dtype=np.float32)),
            fallback_rgb=getattr(renderable_mesh, 'fallback_rgb', None),
            force_rgb=None,
            link_name=None,
            resolved_link_rgb=None,
            asset_identity=str(getattr(item.asset, 'role', 'unknown')),
            source_visual_path=getattr(renderable_mesh, 'source_visual_path', None),
            source_visual_local_from_mesh=getattr(renderable_mesh, 'source_visual_local_from_mesh', None),
            source_visual_scale=getattr(renderable_mesh, 'source_visual_scale', None),
        ))

    for item in list(geometry_state_camera_request.articulated_geometry_states or ()):
        for link in tuple(getattr(item.asset, 'links', ()) or ()):
            renderable_mesh = getattr(link, 'renderable_mesh', None)
            if renderable_mesh is None or getattr(renderable_mesh, 'mesh_local', None) is None:
                articulated_fallbacks.append({
                    'role': str(getattr(item.asset, 'role', 'unknown')),
                    'link_name': str(getattr(link, 'link_name', 'unknown')),
                    'reason': 'missing_renderable_mesh',
                })
                continue
            world_from_local = np.asarray(
                dict(item.link_world_from_local).get(str(link.link_name), np.eye(4, dtype=np.float32)),
                dtype=np.float32,
            )
            world_from_mesh = world_from_local @ np.asarray(link.local_from_link, dtype=np.float32)
            force_rgb = getattr(renderable_mesh, 'color_override_rgb', None)
            resolved_link_rgb = getattr(renderable_mesh, 'meta', {}).get('resolved_link_rgb', None)
            renderables.append(renderer_observation_adapter.RendererObservationRenderable(
                kind='articulated',
                role=str(getattr(item.asset, 'role', 'unknown')),
                link_name=str(getattr(link, 'link_name', 'unknown')),
                mesh_local=renderable_mesh.mesh_local,
                world_from_mesh=world_from_mesh,
                fallback_rgb=getattr(renderable_mesh, 'fallback_rgb', None),
                force_rgb=force_rgb,
                resolved_link_rgb=resolved_link_rgb,
                asset_identity=str(getattr(item.asset, 'active_arm', getattr(item.asset, 'role', 'unknown')) or getattr(item.asset, 'role', 'unknown')),
                source_visual_path=getattr(renderable_mesh, 'source_visual_path', None),
                source_visual_local_from_mesh=getattr(renderable_mesh, 'source_visual_local_from_mesh', None),
                source_visual_scale=getattr(renderable_mesh, 'source_visual_scale', None),
            ))
            articulated_color_metrics.append({
                'role': str(getattr(item.asset, 'role', 'unknown')),
                'link_name': str(getattr(link, 'link_name', 'unknown')),
                'resolved_link_rgb': resolved_link_rgb,
                'position_color_source': ('forced_override' if force_rgb is not None else 'mesh_visual_or_fallback'),
                'require_embedded_color': bool(getattr(renderable_mesh, 'require_embedded_color', False)),
            })

    return renderables, rigid_fallbacks, articulated_fallbacks, articulated_color_metrics


def _validate_frozen_renderable_color_contract(
    renderables: Sequence[renderer_observation_adapter.RendererObservationRenderable],
) -> dict[str, object]:
    articulated_roles_checked: list[str] = []
    object_rigid_locked = False
    target_rigid_locked = False
    rigid_role_color_sources: list[dict[str, object]] = []

    for item in list(renderables or ()):
        role = str(getattr(item, 'role', 'unknown'))
        kind = str(getattr(item, 'kind', 'unknown'))
        if kind == 'articulated':
            require_embedded = False
            try:
                source_visual_path = getattr(item, 'source_visual_path', None)
                require_embedded = bool(source_visual_path)
            except Exception:
                require_embedded = False
            resolved_link_rgb = getattr(item, 'resolved_link_rgb', None)
            if item.force_rgb is None:
                if not require_embedded:
                    raise RuntimeError(
                        f"冻结失败：articulated renderable 必须提供 force_rgb 或 source_visual_path，"
                        f"但 role={role!r} link={item.link_name!r} 两者都缺失。"
                    )
            elif resolved_link_rgb is not None:
                resolved_arr = np.asarray(resolved_link_rgb, dtype=np.float32).reshape(-1)
                force_arr = np.asarray(item.force_rgb, dtype=np.float32).reshape(-1)
                if resolved_arr.shape != force_arr.shape or not np.allclose(resolved_arr, force_arr, atol=1e-4):
                    raise RuntimeError(
                        f"冻结失败：articulated renderable 的 resolved_link_rgb 与 force_rgb 不一致，"
                        f"role={role!r} link={item.link_name!r}。"
                    )
            if role not in articulated_roles_checked:
                articulated_roles_checked.append(role)
            continue

        force_rgb = getattr(item, 'force_rgb', None)
        source = 'forced_override' if force_rgb is not None else 'mesh_visual_or_fallback'
        rigid_role_color_sources.append({
            'role': role,
            'color_source': source,
        })
        if role == 'object':
            if force_rgb is not None:
                raise RuntimeError(
                    '冻结失败：hammer/object rigid renderable 必须保持 mesh_visual_or_fallback 颜色来源，'
                    '不能被 force_rgb 覆盖。'
                )
            object_rigid_locked = True
        if role == 'target':
            if force_rgb is not None:
                raise RuntimeError(
                    '冻结失败：target rigid renderable 必须与 object 一样保持 mesh_visual_or_fallback 颜色来源，'
                    '不能再依赖 force_rgb。'
                )
            target_rigid_locked = True

    return {
        'frozen_articulated_roles': articulated_roles_checked,
        'frozen_object_rigid_color_source_locked': bool(object_rigid_locked),
        'frozen_target_rigid_color_source_locked': bool(target_rigid_locked),
        'rigid_role_color_sources': rigid_role_color_sources,
    }


def _render_route2_rigid_geometry_states(
    ctx,
    geometry_states: Sequence[RigidGeometryStateObservationInput],
    *,
    frame_idx: int,
    target_n: int,
) -> tuple[list[np.ndarray], list[dict], list[dict]]:
    rendered_parts: list[np.ndarray] = []
    render_metrics: list[dict] = []
    fallback_specs: list[dict] = []
    for item in list(geometry_states or ()):
        renderable_mesh = getattr(item.asset, 'renderable_mesh', None)
        if renderable_mesh is None or getattr(renderable_mesh, 'mesh_local', None) is None:
            fallback_specs.append({
                'role': str(getattr(item.asset, 'role', 'unknown')),
                'reason': 'missing_renderable_mesh',
            })
            continue
        rendered, metrics = _render_single_mesh_visible_surface(
            ctx,
            mesh_local=renderable_mesh.mesh_local,
            world_from_mesh=np.asarray(item.world_from_local, dtype=np.float32),
            frame_idx=int(frame_idx),
            target_n=int(target_n),
            fallback_rgb=getattr(renderable_mesh, 'fallback_rgb', None),
            color_override_rgb=None,
            apply_final_cap=False,
        )
        rendered_parts.append(rendered)
        render_metrics.append({
            'role': str(getattr(item.asset, 'role', 'unknown')),
            'mesh_name': str(getattr(renderable_mesh, 'mesh_name', 'unknown')),
            **dict(metrics),
        })
    return rendered_parts, render_metrics, fallback_specs


def _render_route2_articulated_geometry_states(
    ctx,
    geometry_states: Sequence[ArticulatedGeometryStateObservationInput],
    *,
    frame_idx: int,
    target_n: int,
) -> tuple[list[np.ndarray], list[dict], list[dict]]:
    rendered_parts: list[np.ndarray] = []
    render_metrics: list[dict] = []
    fallback_specs: list[dict] = []
    for item in list(geometry_states or ()):
        for link in tuple(getattr(item.asset, 'links', ()) or ()):
            renderable_mesh = getattr(link, 'renderable_mesh', None)
            if renderable_mesh is None or getattr(renderable_mesh, 'mesh_local', None) is None:
                fallback_specs.append({
                    'role': str(getattr(item.asset, 'role', 'unknown')),
                    'link_name': str(getattr(link, 'link_name', 'unknown')),
                    'reason': 'missing_renderable_mesh',
                })
                continue
            world_from_local = np.asarray(dict(item.link_world_from_local).get(str(link.link_name), np.eye(4, dtype=np.float32)), dtype=np.float32)
            world_from_mesh = world_from_local @ np.asarray(link.local_from_link, dtype=np.float32)
            rendered, metrics = _render_single_mesh_visible_surface(
                ctx,
                mesh_local=renderable_mesh.mesh_local,
                world_from_mesh=world_from_mesh,
                frame_idx=int(frame_idx),
                target_n=int(target_n),
                fallback_rgb=None,
                color_override_rgb=None,
                apply_final_cap=False,
            )
            rendered_parts.append(rendered)
            render_metrics.append({
                'role': str(getattr(item.asset, 'role', 'unknown')),
                'link_name': str(getattr(link, 'link_name', 'unknown')),
                'resolved_link_rgb': getattr(renderable_mesh, 'meta', {}).get('resolved_link_rgb', None),
                **dict(metrics),
            })
    return rendered_parts, render_metrics, fallback_specs


def _validate_strict_visible_surface_result(
    ctx,
    sampled: np.ndarray,
    metrics: dict,
    *,
    frame_idx: int,
    output_contract: str,
    target_n: int,
    canonical_mode: str,
) -> tuple[np.ndarray, dict]:
    camera_name = getattr(ctx, 'visibility_camera', None)
    sampled = np.asarray(sampled)
    if sampled.ndim != 2:
        raise RuntimeError(
            f'{output_contract} 输出结果 shape 非法: {sampled.shape}'
        )

    if any(key in metrics for key in ('raster_fallback', 'position_fallback')):
        raise RuntimeError(
            f'{output_contract} 输出发生了 camera-aware fallback: {metrics}'
        )
    clip_fallback = str(metrics.get('clip_fallback', '') or '').strip().lower()
    if clip_fallback in {'full_mesh', 'visibility_only', 'sampled_mesh'}:
        raise RuntimeError(
            f'{output_contract} 输出回退到了非 strict visible-surface 路径: {metrics}'
        )
    if bool(metrics.get('strict_visible_surface_violation', False)):
        raise RuntimeError(
            f'{output_contract} 输出违反 strict visible-surface 契约: {metrics}'
        )

    insufficient_policy = str(getattr(ctx, 'pointcloud_canonical_insufficient_policy', 'report') or 'report').strip().lower()
    if sampled.shape[0] != int(target_n):
        visible_count = int(metrics.get('post_resample_count', sampled.shape[0]))
        if insufficient_policy == 'error':
            raise RuntimeError(
                f'{output_contract} 严格可见表面点数不足，拒绝用 hidden/back-layer 点补齐：'
                f'frame={int(frame_idx)} camera={camera_name!r} visible_front_surface_count={visible_count} '
                f'target_n={int(target_n)} sampling_mode={canonical_mode} metrics={metrics}'
            )
        if insufficient_policy != 'report':
            raise RuntimeError(
                f'不支持的 pointcloud_canonical_insufficient_policy={insufficient_policy!r}: {metrics}'
            )
        metrics['strict_underfilled_reported'] = True

    metrics.setdefault('output_contract', output_contract)
    metrics.setdefault('finalizer_applied', True)
    metrics.setdefault('canonical_sampling_mode', canonical_mode)
    return sampled, metrics


def _resample_patch_scene_points(
    points: np.ndarray,
    target_n: int,
    *,
    ctx,
    profile_prefix: str,
) -> np.ndarray:
    arr = np.asarray(points, dtype=np.float32)
    if arr.ndim != 2:
        return np.zeros((0, 6), dtype=np.float32)
    if int(target_n) <= 0:
        return np.zeros((0, arr.shape[1]), dtype=np.float32)
    if arr.shape[0] == int(target_n):
        return arr
    return np.asarray(
        pcd_pipeline.resample_pcd(
            arr,
            int(target_n),
            mode=str(getattr(ctx, 'pcd_sampling', 'fps') or 'fps'),
            fps_use_cuda=bool(getattr(ctx, 'pcd_fps_use_cuda', True)),
            fps_random_start=bool(getattr(ctx, 'pcd_fps_random_start', True)),
            profiler=getattr(ctx, 'profiler', None),
            profile_prefix=profile_prefix,
        ),
        dtype=np.float32,
    )


def _finalize_dynamic_patch_scene_pointcloud(
    ctx,
    rendered_scene: np.ndarray,
    patch_parts: Sequence[np.ndarray],
    frame_idx: int,
    *,
    output_contract: str,
    target_n: int,
    canonical_sampling_mode: str,
) -> tuple[np.ndarray, dict]:
    # 动态 patch 先占用最终点数预算，renderer 只采样剩余点数；这样 w/o RPC 的源机械臂
    # 真正作为新 scene 的机械臂贡献进入输出，而不是在 Full 输出后被全局 FPS 稀释。
    valid_patches = [
        np.asarray(part, dtype=np.float32)
        for part in list(patch_parts or ())
        if part is not None and getattr(part, 'size', 0) > 0 and np.asarray(part).ndim == 2
    ]
    patch_raw = concat_point_cloud_parts(valid_patches, reference=rendered_scene) if valid_patches else np.zeros((0, 6), dtype=np.float32)
    patch_count = int(patch_raw.shape[0]) if patch_raw.ndim == 2 else 0
    final_target = int(target_n)
    patch_target = min(max(patch_count, 0), max(final_target, 0))
    scene_target = max(final_target - patch_target, 0)
    if scene_target <= 0:
        raise RuntimeError(
            f'w/o RPC source robot patch 点数 {patch_count} 不应挤占全部 pointcloud 预算 target_n={final_target}。'
        )

    rendered_sampled, rendered_metrics = _finalize_strict_visible_surface_pointcloud(
        ctx,
        rendered_scene,
        frame_idx,
        output_contract=output_contract,
        target_n=int(scene_target),
        canonical_sampling_mode=canonical_sampling_mode,
    )
    patch_sampled = _resample_patch_scene_points(
        patch_raw,
        patch_target,
        ctx=ctx,
        profile_prefix='route2.dynamic_patch.source_robot_resample',
    )
    sampled = concat_point_cloud_parts([rendered_sampled, patch_sampled], reference=rendered_scene)
    metrics = dict(rendered_metrics)
    metrics.update({
        'post_resample_count': int(sampled.shape[0]) if sampled.ndim == 2 else 0,
        'route2_dynamic_patch_scene_allocation_used': True,
        'route2_dynamic_patch_scene_target_count': int(scene_target),
        'route2_dynamic_patch_raw_point_count': int(patch_count),
        'route2_dynamic_patch_sampled_point_count': int(patch_sampled.shape[0]) if patch_sampled.ndim == 2 else 0,
        'route2_dynamic_patch_remaining_scene_target_count': int(scene_target),
        'route2_dynamic_patch_point_budget_rule': 'patch_kept_then_renderer_scene_target_is_target_minus_patch',
    })
    validated, validation_metrics = _validate_strict_visible_surface_result(
        ctx,
        sampled,
        metrics,
        frame_idx=int(frame_idx),
        output_contract=output_contract,
        target_n=final_target,
        canonical_mode=str(canonical_sampling_mode or 'camera_position').lower(),
    )
    return validated, validation_metrics


def _finalize_strict_visible_surface_pointcloud(
    ctx,
    pcd: np.ndarray,
    frame_idx: int,
    *,
    output_contract: str,
    target_n: int,
    canonical_sampling_mode: str,
) -> tuple[np.ndarray, dict]:
    camera_name = getattr(ctx, 'visibility_camera', None)
    try:
        camera_params = ctx._get_camera_params(str(camera_name), int(frame_idx))
    except Exception:
        camera_params = None
    if camera_params is None:
        raise RuntimeError(
            f'{output_contract} 输出要求可用相机参数，但 frame={int(frame_idx)} '
            f'camera={camera_name!r} 不可用。'
        )

    canonical_mode = str(canonical_sampling_mode or 'camera_position').lower()
    if canonical_mode != 'camera_position':
        raise RuntimeError(
            f"{output_contract} 当前已冻结为 canonical_sampling_mode='camera_position'，不接受 {canonical_mode!r}。"
        )

    sampled, metrics = geometry_enhancement._camera_aware_post_clip_and_resample(
        ctx,
        np.asarray(pcd),
        int(frame_idx),
        int(target_n),
        canonical_mode,
    )
    return _validate_strict_visible_surface_result(
        ctx,
        sampled,
        metrics,
        frame_idx=int(frame_idx),
        output_contract=output_contract,
        target_n=int(target_n),
        canonical_mode=canonical_mode,
    )


def _finalize_geometry_state_camera_observation(
    ctx,
    geometry_state_camera_request: GeometryStateCameraFinalObservationRequest,
    frame_idx: int,
    *,
    output_contract: str,
    target_n: int,
    canonical_sampling_mode: str,
) -> tuple[np.ndarray, dict]:
    if geometry_state_camera_request is None:
        raise RuntimeError(
            'geometry_state_camera_observation 缺少 geometry/state final observation request。'
        )

    reference = _geometry_state_request_reference(geometry_state_camera_request)
    canonical_mode = str(canonical_sampling_mode or 'camera_position').lower()
    metrics_detail_enabled = bool(getattr(ctx, 'profiling_enabled', False))
    if canonical_mode != 'camera_position':
        raise RuntimeError(
            f"{output_contract} 当前已冻结为 canonical_sampling_mode='camera_position'，不接受 {canonical_mode!r}。"
        )

    rigid_geometry_states = list(geometry_state_camera_request.rigid_geometry_states or ())
    articulated_geometry_states = list(geometry_state_camera_request.articulated_geometry_states or ())
    source_observation_scene = getattr(geometry_state_camera_request, 'source_observation_scene', None)
    source_observation_scene_arr = None if source_observation_scene is None else np.asarray(source_observation_scene)

    if source_observation_scene_arr is not None:
        sampled, metrics = _finalize_strict_visible_surface_pointcloud(
            ctx,
            source_observation_scene_arr,
            frame_idx,
            output_contract=output_contract,
            target_n=int(target_n),
            canonical_sampling_mode=canonical_mode,
        )
        route2_meta = dict(geometry_state_camera_request.meta or {})
        metrics.update({
            'pointcloud_finalization_route': 'route2_geometry_state_camera_one_pass',
            'final_input_source_kind': str(geometry_state_camera_request.source_kind or 'source_observation_without_rpc'),
            'route2_geometry_state_camera_applied': True,
            'route2_frozen_episode29_contract': True,
            'route2_rigid_geometry_state_count': int(len(rigid_geometry_states)),
            'route2_articulated_geometry_state_count': int(len(articulated_geometry_states)),
            'route2_rigid_role_count': int(len(rigid_geometry_states)),
            'route2_articulated_role_count': int(len(articulated_geometry_states)),
            'route2_renderable_scene_primitive_count': 0,
            'route2_renderable_scene_face_count': 0,
            'route2_renderable_fallbacks': [],
            'route2_render_first_contract_satisfied': False,
            'route2_one_pass_contract_satisfied': True,
            'route2_pointcloud_fallback_used': False,
            'route2_final_sampler_impl': 'source_observation_camera_position_cuda',
            'canonical_observation_contract_satisfied': True,
            'canonical_observation_route': 'source_observation_camera_position_cuda',
            'canonical_source_kind': 'source_observation_without_rpc',
            'canonical_sampling_order': 'source_position_valid_world_crop_fps',
            'canonical_valid_mask_impl': 'source_position_camera_crop',
            'canonical_pointcloud_fallback_used': False,
            'renderer_observation_adapter_used': False,
            'renderer_observation_adapter_backend': 'source_observation_pointcloud',
            'route2_source_frame_idx': None if geometry_state_camera_request.source_frame_idx is None else int(geometry_state_camera_request.source_frame_idx),
            'route2_meta': route2_meta,
            'route2_stage_name': str(route2_meta.get('stage_name', '') or ''),
            'route2_output_frame_idx': (None if route2_meta.get('output_frame_idx', None) is None else int(route2_meta.get('output_frame_idx'))),
            'route2_excludes_source_remainder': bool(route2_meta.get('route2_excludes_source_remainder', False)),
            'route2_source_observation_point_count': int(source_observation_scene_arr.shape[0]) if source_observation_scene_arr.ndim == 2 else 0,
            'route2_rpc_articulated_robot_removed': bool(route2_meta.get('rpc_enabled', True) in (False, 0)),
            'route2_articulated_position_color_sources': [],
            'route2_articulated_resolved_link_rgb_set': [],
            'route2_frozen_robot_color_contract': False,
            'route2_frozen_hammer_color_contract': True,
            'route2_frozen_target_color_contract': True,
            'route2_frozen_articulated_roles': [],
            'route2_rigid_role_color_sources': [],
        })
        return sampled, metrics

    rigid_scene = None
    articulated_scene = None
    geometry_state_scene = None
    if metrics_detail_enabled:
        rigid_scene = concat_rigid_geometry_states(
            rigid_geometry_states,
            frame_idx=int(frame_idx),
            reference=reference,
        )
        articulated_scene = concat_articulated_geometry_states(
            articulated_geometry_states,
            frame_idx=int(frame_idx),
            reference=reference,
        )
        geometry_state_scene = concat_point_cloud_parts(
            [rigid_scene, articulated_scene],
            reference=reference,
        )

    scene_renderables, rigid_fallbacks, articulated_fallbacks, articulated_color_metrics = _build_scene_renderable_observation_inputs(
        geometry_state_camera_request
    )
    frozen_color_contract_metrics = _validate_frozen_renderable_color_contract(scene_renderables)
    all_fallbacks: list[dict] = [*rigid_fallbacks, *articulated_fallbacks]
    if all_fallbacks:
        raise RuntimeError(
            f'{output_contract} route2 one-pass scene renderable path 不完整，拒绝回退到旧双阶段链: {all_fallbacks}'
        )

    route2_meta = dict(geometry_state_camera_request.meta or {})
    camera_request = geometry_state_camera_request.camera_request
    crop_enabled_override = None
    crop_bbox_override = None
    if bool(route2_meta.get('route2_excludes_source_remainder', False)) and str(geometry_state_camera_request.source_kind or '') in {
        'robot_only_scene_components',
        'robot_only_scene_components_without_rpc',
    }:
        crop_enabled_override = False

    adapter_result = renderer_observation_adapter.renderer_backed_observation_from_renderables(
        ctx,
        scene_renderables,
        frame_idx=int(frame_idx),
        target_n=int(target_n),
        camera_request=(None if camera_request is None else dict(camera_request)),
        crop_enabled_override=crop_enabled_override,
        crop_bbox_override=crop_bbox_override,
    )
    sampled = adapter_result.pointcloud_world_rgb
    metrics = dict(adapter_result.metrics)
    supplemental_parts = [
        np.asarray(part, dtype=np.float32)
        for part in tuple(getattr(geometry_state_camera_request, 'supplemental_pointcloud_parts', ()) or ())
        if part is not None and getattr(part, 'size', 0) > 0
    ]
    route2_meta = dict(geometry_state_camera_request.meta or {})
    supplemental_point_count = int(sum(int(part.shape[0]) for part in supplemental_parts if getattr(part, 'ndim', 0) == 2))
    if supplemental_parts:
        # w/o RPC 动态 patch：renderer 仍负责 Full 主链的 rigid ICP/mesh；源观测机械臂
        # patch 作为新 scene 中的机器人贡献保留自身点数，renderer 场景只占用剩余 FPS 预算。
        sampled, metrics = _finalize_dynamic_patch_scene_pointcloud(
            ctx,
            sampled,
            supplemental_parts,
            frame_idx,
            output_contract=output_contract,
            target_n=int(target_n),
            canonical_sampling_mode=canonical_mode,
        )
        metrics.update({
            'adapter_backend': str(adapter_result.metrics.get('adapter_backend', 'renderer_plus_source_robot_dynamic_patch')),
            'adapter_visible_pixels': int(adapter_result.metrics.get('adapter_visible_pixels', 0)),
            'adapter_visible_after_crop': int(adapter_result.metrics.get('adapter_visible_after_crop', adapter_result.metrics.get('post_crop_count', 0))),
            'renderer_observation_adapter_backend': str(adapter_result.metrics.get('adapter_backend', 'unknown')),
            'route2_hybrid_supplemental_pointcloud_used': True,
            'route2_hybrid_supplemental_point_count': int(supplemental_point_count),
        })
    else:
        metrics.setdefault('route2_hybrid_supplemental_pointcloud_used', False)
        metrics.setdefault('route2_hybrid_supplemental_point_count', 0)
    sampled, metrics = _validate_strict_visible_surface_result(
        ctx,
        sampled,
        metrics,
        frame_idx=int(frame_idx),
        output_contract=output_contract,
        target_n=int(target_n),
        canonical_mode=canonical_mode,
    )

    metrics.update({
        'pointcloud_finalization_route': 'route2_geometry_state_camera_one_pass',
        'final_input_source_kind': str(geometry_state_camera_request.source_kind or 'geometry_asset_pose_camera_scene'),
        'route2_geometry_state_camera_applied': True,
        'route2_frozen_episode29_contract': True,
        'route2_rigid_geometry_state_count': int(len(rigid_geometry_states)),
        'route2_articulated_geometry_state_count': int(len(articulated_geometry_states)),
        'route2_rigid_role_count': int(len(rigid_geometry_states)),
        'route2_articulated_role_count': int(len(articulated_geometry_states)),
        'route2_renderable_scene_primitive_count': int(len(scene_renderables)),
        'route2_renderable_scene_face_count': int(metrics.get('position_face_count', 0)),
        'route2_supplemental_pointcloud_part_count': int(len(supplemental_parts)),
        'route2_supplemental_pointcloud_point_count': int(supplemental_point_count),
        'route2_renderable_fallbacks': list(all_fallbacks),
        # 这是旧 route2 render-first contract 的墓碑位。
        # 当前主线已经切到 geometry-state camera one-pass 口径，因此验收要求它保持 False/None，
        # 用来证明我们没有静默回退或重新声称遵循旧 render-first 路径。
        'route2_render_first_contract_satisfied': False,
        'route2_one_pass_contract_satisfied': True,
        'route2_pointcloud_fallback_used': False,
        'route2_final_sampler_impl': 'renderer_backed_head_camera_cuda',
        'canonical_observation_contract_satisfied': True,
        'canonical_observation_route': 'renderer_backed_head_camera_cuda',
        'canonical_source_kind': 'final_renderable_scene_head_camera_observation',
        'canonical_sampling_order': 'color_position_valid_world_crop_fps',
        'canonical_valid_mask_impl': 'position_w_lt_1',
        'canonical_pointcloud_fallback_used': False,
        'renderer_observation_adapter_used': True,
        'renderer_observation_adapter_backend': str(metrics.get('renderer_observation_adapter_backend', metrics.get('adapter_backend', 'unknown'))),
        'route2_source_frame_idx': None if geometry_state_camera_request.source_frame_idx is None else int(geometry_state_camera_request.source_frame_idx),
        'route2_source_observation_point_count': int(supplemental_point_count) if supplemental_parts else 0,
        'route2_meta': route2_meta,
        'route2_stage_name': str(route2_meta.get('stage_name', '') or ''),
        'route2_output_frame_idx': (None if route2_meta.get('output_frame_idx', None) is None else int(route2_meta.get('output_frame_idx'))),
        'route2_excludes_source_remainder': bool(route2_meta.get('route2_excludes_source_remainder', False)),
        'route2_rpc_articulated_robot_removed': bool(route2_meta.get('rpc_enabled', True) in (False, 0)),
        'route2_visible_pixels_empty': bool(int(metrics.get('adapter_visible_pixels', 0)) == 0),
        'route2_visible_after_crop_empty': bool(int(metrics.get('adapter_visible_after_crop', metrics.get('post_crop_count', 0))) == 0),
        'route2_post_resample_empty': bool(int(metrics.get('post_resample_count', sampled.shape[0] if sampled is not None else 0)) == 0),
        'route2_zero_point_diagnostic': {
            'visible_pixels': int(metrics.get('adapter_visible_pixels', 0)),
            'visible_after_crop': int(metrics.get('adapter_visible_after_crop', metrics.get('post_crop_count', 0))),
            'post_crop_count': int(metrics.get('post_crop_count', 0)),
            'post_resample_count': int(metrics.get('post_resample_count', sampled.shape[0] if sampled is not None else 0)),
            'stage_name': str(route2_meta.get('stage_name', '') or ''),
            'source_kind': str(geometry_state_camera_request.source_kind or 'geometry_asset_pose_camera_scene'),
            'source_frame_idx': None if geometry_state_camera_request.source_frame_idx is None else int(geometry_state_camera_request.source_frame_idx),
            'output_frame_idx': (None if route2_meta.get('output_frame_idx', None) is None else int(route2_meta.get('output_frame_idx'))),
        },
        'route2_frozen_robot_color_contract': True,
        'route2_frozen_hammer_color_contract': bool(frozen_color_contract_metrics.get('frozen_object_rigid_color_source_locked', False)),
        'route2_frozen_target_color_contract': bool(frozen_color_contract_metrics.get('frozen_target_rigid_color_source_locked', False)),
        'route2_frozen_articulated_roles': list(frozen_color_contract_metrics.get('frozen_articulated_roles', [])),
        'route2_rigid_role_color_sources': list(frozen_color_contract_metrics.get('rigid_role_color_sources', [])),
    })
    if metrics_detail_enabled:
        rigid_roles = [str(item.asset.role) for item in rigid_geometry_states]
        articulated_roles = [str(item.asset.role) for item in articulated_geometry_states]
        rigid_asset_kinds = [
            str(getattr(item.asset, 'meta', {}).get('modeling_kind', 'unknown'))
            for item in rigid_geometry_states
        ]
        articulated_asset_kinds = [
            str(getattr(item.asset, 'meta', {}).get('urdf_path', 'articulated_asset'))
            for item in articulated_geometry_states
        ]
        metrics.update({
            'route2_geometry_state_scene_count': int(0 if geometry_state_scene is None else geometry_state_scene.shape[0]),
            'route2_rigid_roles': list(rigid_roles),
            'route2_articulated_roles': list(articulated_roles),
            'route2_rigid_asset_kinds': list(rigid_asset_kinds),
            'route2_articulated_asset_kinds': list(articulated_asset_kinds),
            'route2_rigid_geometry_point_count': int(0 if rigid_scene is None else rigid_scene.shape[0]),
            'route2_articulated_geometry_point_count': int(0 if articulated_scene is None else articulated_scene.shape[0]),
            'route2_scene_renderable_inputs': [
                {
                    'kind': str(item.get('kind', 'unknown')),
                    'role': str(item.get('role', 'unknown')),
                    'link_name': None if item.get('link_name', None) is None else str(item.get('link_name')),
                    'resolved_link_rgb': item.get('resolved_link_rgb', None),
                    'has_force_rgb': bool(item.get('force_rgb', None) is not None),
                }
                for item in scene_renderables
            ],
            'route2_renderable_articulated_metrics': list(articulated_color_metrics),
        })
    else:
        articulated_position_color_sources = []
        articulated_position_color_source_seen = set()
        articulated_resolved_link_rgb_set = set()
        for item in articulated_color_metrics:
            position_color_source = str(item.get('position_color_source', '') or '').strip()
            if position_color_source and position_color_source not in articulated_position_color_source_seen:
                articulated_position_color_source_seen.add(position_color_source)
                articulated_position_color_sources.append(position_color_source)
            resolved_link_rgb = item.get('resolved_link_rgb', None)
            if resolved_link_rgb is None:
                continue
            resolved_link_rgb_tuple = tuple(
                int(v) for v in np.asarray(resolved_link_rgb, dtype=np.int32).reshape(-1).tolist()
            )
            if resolved_link_rgb_tuple:
                articulated_resolved_link_rgb_set.add(resolved_link_rgb_tuple)
        metrics.update({
            'route2_articulated_position_color_sources': articulated_position_color_sources,
            'route2_articulated_resolved_link_rgb_set': [
                list(v) for v in sorted(articulated_resolved_link_rgb_set)
            ],
        })
    return sampled, metrics


def finalize_output_pointcloud(
    ctx,
    pcd: np.ndarray,
    frame_idx: int,
    *,
    output_contract: str,
    target_n: int,
    canonical_sampling_mode: str,
    geometry_state_camera_request: GeometryStateCameraFinalObservationRequest | None = None,
) -> tuple[np.ndarray, dict]:
    """Finalize one per-frame pointcloud for output according to the selected contract."""
    contract = task_adapter.normalize_pointcloud_output_contract(output_contract)
    if contract == task_adapter.DEBUG_POINTCLOUD_OUTPUT_CONTRACT:
        return np.asarray(pcd), {
            'output_contract': contract,
            'sampling_mode': 'legacy_builder_path',
            'finalizer_applied': False,
            'pointcloud_finalization_route': 'debug_legacy_builder',
            'final_input_source_kind': 'builder_scene_pointcloud',
        }
    if contract == task_adapter.ROUTE2_POINTCLOUD_OUTPUT_CONTRACT:
        start_s = time.perf_counter()
        sampled, metrics = _finalize_geometry_state_camera_observation(
            ctx,
            geometry_state_camera_request,
            frame_idx,
            output_contract=contract,
            target_n=target_n,
            canonical_sampling_mode=canonical_sampling_mode,
        )
        metrics.setdefault('route2_finalize_total_s', float(time.perf_counter() - start_s))
        return sampled, metrics
    if contract != task_adapter.ROUTE1_POINTCLOUD_OUTPUT_CONTRACT:
        raise ValueError(f'不支持的 pointcloud output contract: {contract}')

    sampled, metrics = _finalize_strict_visible_surface_pointcloud(
        ctx,
        np.asarray(pcd),
        frame_idx,
        output_contract=contract,
        target_n=target_n,
        canonical_sampling_mode=canonical_sampling_mode,
    )
    metrics.setdefault('pointcloud_finalization_route', 'route1_strict_merged_scene')
    metrics.setdefault('final_input_source_kind', 'merged_scene_pointcloud')
    return sampled, metrics


def maybe_post_clip_and_resample(ctx, pcd: np.ndarray, frame_idx: int) -> np.ndarray:
    """Apply shared post-processing used after scene editing."""
    if str(getattr(ctx, 'pointcloud_output_contract', task_adapter.ROUTE1_POINTCLOUD_OUTPUT_CONTRACT) or task_adapter.ROUTE1_POINTCLOUD_OUTPUT_CONTRACT).strip().lower() in {
        task_adapter.ROUTE1_POINTCLOUD_OUTPUT_CONTRACT,
        task_adapter.ROUTE2_POINTCLOUD_OUTPUT_CONTRACT,
    }:
        return pcd
    if getattr(ctx, 'enable_visibility_clipping', False):
        return ctx._post_clip_and_resample(pcd, frame_idx)
    return pcd


def merge_static_and_translated_movable(
    ctx,
    scene_pcd: np.ndarray,
    movable_translation: np.ndarray,
    frame_idx: int,
    *,
    extra_movable_bbox: Optional[np.ndarray] = None,
    extra_parts: Optional[Iterable[np.ndarray]] = None,
    debug_hook: Optional[Callable[[dict], None]] = None,
) -> np.ndarray:
    """Split scene into static/movable parts, translate movable points, and merge."""
    extra_movable_mask = bbox_contains_mask(scene_pcd, extra_movable_bbox)
    left_static, movable = ctx._split_left_static_points(scene_pcd, extra_movable_mask=extra_movable_mask, frame_idx=frame_idx)
    movable = ctx.pcd_translate(movable, movable_translation)

    if debug_hook is not None:
        try:
            debug_hook({
                'event': 'merge_split',
                'scene_count': int(scene_pcd.shape[0]) if scene_pcd is not None else 0,
                'extra_movable_count': int(np.sum(extra_movable_mask)) if extra_movable_mask is not None else 0,
                'left_static_count': int(left_static.shape[0]) if left_static is not None else 0,
                'movable_count': int(movable.shape[0]) if movable is not None else 0,
                'movable_translation': np.asarray(movable_translation, dtype=np.float32),
            })
        except Exception:
            pass

    merged = concat_point_cloud_parts(
        [left_static, movable, *(list(extra_parts or []))],
        reference=scene_pcd,
    )
    post_processed = maybe_post_clip_and_resample(ctx, merged, frame_idx)

    if debug_hook is not None:
        try:
            debug_hook({
                'event': 'merge_finalize',
                'merged_pre_post_count': int(merged.shape[0]) if merged is not None else 0,
                'merged_post_clip_count': int(post_processed.shape[0]) if post_processed is not None else 0,
                'extra_parts_count': [int(part.shape[0]) for part in list(extra_parts or []) if part is not None],
            })
        except Exception:
            pass

    return post_processed


def build_object_robot_scene(
    ctx,
    source_pcd: np.ndarray,
    object_bbox: np.ndarray,
    object_translation: np.ndarray,
    movable_translation: np.ndarray,
    frame_idx: int,
) -> np.ndarray:
    """Build a scene with translated object points and translated movable robot points."""
    prepared = prepare_source_pcd(ctx, source_pcd, frame_idx)
    pcd_obj, pcd_robot = ctx.pcd_divide(prepared, [object_bbox])
    pcd_obj = geometry_enhancement.maybe_enhance_role_geometry(
        ctx,
        role='object',
        observed_pcd=pcd_obj,
        frame_idx=frame_idx,
        reference_bbox=object_bbox,
        selection_scene_pcd=prepared,
    )
    pcd_obj = ctx.pcd_translate(pcd_obj, object_translation)
    return merge_static_and_translated_movable(
        ctx,
        pcd_robot,
        movable_translation,
        frame_idx,
        extra_parts=[pcd_obj],
    )


def build_object_target_robot_scene(
    ctx,
    source_pcd: np.ndarray,
    object_bbox: np.ndarray,
    target_bbox: np.ndarray,
    object_translation: np.ndarray,
    target_translation: np.ndarray,
    movable_translation: np.ndarray,
    frame_idx: int,
    *,
    debug_hook: Optional[Callable[[dict], None]] = None,
) -> np.ndarray:
    """Build a scene with translated object/target points and translated movable robot points."""
    prepared = prepare_source_pcd(ctx, source_pcd, frame_idx)
    pcd_obj, pcd_tar, pcd_robot = ctx.pcd_divide(prepared, [object_bbox, target_bbox])

    if debug_hook is not None:
        try:
            debug_hook({
                'event': 'prepared_divide',
                'prepared_count': int(prepared.shape[0]) if prepared is not None else 0,
                'object_count': int(pcd_obj.shape[0]) if pcd_obj is not None else 0,
                'target_count': int(pcd_tar.shape[0]) if pcd_tar is not None else 0,
                'robot_count': int(pcd_robot.shape[0]) if pcd_robot is not None else 0,
                'object_translation': np.asarray(object_translation, dtype=np.float32),
                'target_translation': np.asarray(target_translation, dtype=np.float32),
                'movable_translation': np.asarray(movable_translation, dtype=np.float32),
            })
        except Exception:
            pass

    pcd_obj = geometry_enhancement.maybe_enhance_role_geometry(
        ctx,
        role='object',
        observed_pcd=pcd_obj,
        frame_idx=frame_idx,
        reference_bbox=object_bbox,
        selection_scene_pcd=prepared,
        debug_hook=debug_hook,
    )
    pcd_tar = geometry_enhancement.maybe_enhance_role_geometry(
        ctx,
        role='target',
        observed_pcd=pcd_tar,
        frame_idx=frame_idx,
        reference_bbox=target_bbox,
        selection_scene_pcd=prepared,
        debug_hook=debug_hook,
    )

    if debug_hook is not None:
        try:
            debug_hook({
                'event': 'mesh_enhancement_finalize',
                'enhanced_object_count': int(pcd_obj.shape[0]) if pcd_obj is not None else 0,
                'enhanced_target_count': int(pcd_tar.shape[0]) if pcd_tar is not None else 0,
            })
        except Exception:
            pass

    pcd_obj = ctx.pcd_translate(pcd_obj, object_translation)
    pcd_tar = ctx.pcd_translate(pcd_tar, target_translation)
    return merge_static_and_translated_movable(
        ctx,
        pcd_robot,
        movable_translation,
        frame_idx,
        extra_parts=[pcd_obj, pcd_tar],
        debug_hook=debug_hook,
    )


def build_robot_scene_with_role_frame_states(
    ctx,
    source_pcd: np.ndarray,
    role_frame_states: Sequence[role_geometry_edit.RoleGeometryFrameState],
    movable_translation: np.ndarray,
    frame_idx: int,
    *,
    role_removal_bboxes: Optional[Sequence[np.ndarray]] = None,
    extra_movable_bbox: Optional[np.ndarray] = None,
    extra_parts: Optional[Iterable[np.ndarray]] = None,
    debug_hook: Optional[Callable[[dict], None]] = None,
) -> np.ndarray:
    """Merge robot/background points with already edited role geometry states.

    This is the first migration-friendly scene entry for the new mainline:
    role geometry can now be edited upstream and then fused here as world-space
    frame states, instead of forcing scene editing to regenerate role geometry
    from the current source frame.
    """
    prepared = prepare_source_pcd(ctx, source_pcd, frame_idx)
    role_states = list(role_frame_states or [])
    role_parts = concat_role_frame_states(role_states, reference=prepared)
    removal_mask = bboxes_union_mask(prepared, role_removal_bboxes)

    if debug_hook is not None:
        try:
            debug_hook({
                'event': 'role_frame_state_prepare',
                'prepared_count': int(prepared.shape[0]) if prepared is not None else 0,
                'role_state_count': int(len(role_states)),
                'role_points_count': int(role_parts.shape[0]) if role_parts is not None else 0,
                'role_removal_count': int(np.sum(removal_mask)) if removal_mask is not None else 0,
                'extra_parts_count': [int(part.shape[0]) for part in list(extra_parts or []) if part is not None],
                'movable_translation': np.asarray(movable_translation, dtype=np.float32),
            })
        except Exception:
            pass

    merged_extra_parts = [role_parts, *(list(extra_parts or []))]

    return merge_static_and_translated_movable(
        ctx,
        prepared,
        movable_translation,
        frame_idx,
        extra_movable_bbox=extra_movable_bbox,
        extra_parts=merged_extra_parts,
        debug_hook=debug_hook,
    ) if removal_mask is None else _merge_scene_with_explicit_removal_mask(
        ctx,
        prepared,
        movable_translation,
        frame_idx,
        removal_mask=removal_mask,
        role_parts=role_parts,
        extra_movable_bbox=extra_movable_bbox,
        extra_parts=list(extra_parts or []),
        debug_hook=debug_hook,
    )


def build_robot_scene_with_articulated_role_frame_states(
    ctx,
    source_pcd: np.ndarray,
    role_frame_states: Sequence[articulated_geometry_edit.ArticulatedRoleFrameState],
    movable_translation: np.ndarray,
    frame_idx: int,
    *,
    role_removal_bboxes: Optional[Sequence[np.ndarray]] = None,
    source_removal_reference_point_clouds: Optional[Sequence[np.ndarray]] = None,
    source_removal_radius: Optional[float] = None,
    extra_movable_bbox: Optional[np.ndarray] = None,
    extra_parts: Optional[Iterable[np.ndarray]] = None,
    debug_hook: Optional[Callable[[dict], None]] = None,
) -> np.ndarray:
    """Merge robot/background points with articulated role frame states."""
    prepared = prepare_source_pcd(ctx, source_pcd, frame_idx)
    role_states = list(role_frame_states or [])
    role_parts = concat_articulated_role_frame_states(role_states, reference=prepared)
    removal_mask = bboxes_union_mask(prepared, role_removal_bboxes)
    proximity_mask = None
    if source_removal_reference_point_clouds and source_removal_radius is not None and float(source_removal_radius) > 0:
        proximity_mask = proximity_union_mask(
            prepared,
            source_removal_reference_point_clouds,
            radius=float(source_removal_radius),
        )
        if proximity_mask is not None:
            removal_mask = proximity_mask if removal_mask is None else (np.asarray(removal_mask, dtype=bool) | np.asarray(proximity_mask, dtype=bool))

    if debug_hook is not None:
        try:
            debug_hook({
                'event': 'articulated_role_frame_state_prepare',
                'prepared_count': int(prepared.shape[0]) if prepared is not None else 0,
                'role_state_count': int(len(role_states)),
                'role_points_count': int(role_parts.shape[0]) if role_parts is not None else 0,
                'role_removal_count': int(np.sum(removal_mask)) if removal_mask is not None else 0,
                'source_proximity_removal_count': int(np.sum(proximity_mask)) if proximity_mask is not None else 0,
                'extra_parts_count': [int(part.shape[0]) for part in list(extra_parts or []) if part is not None],
                'movable_translation': np.asarray(movable_translation, dtype=np.float32),
            })
        except Exception:
            pass

    merged_extra_parts = [role_parts, *(list(extra_parts or []))]
    return merge_static_and_translated_movable(
        ctx,
        prepared,
        movable_translation,
        frame_idx,
        extra_movable_bbox=extra_movable_bbox,
        extra_parts=merged_extra_parts,
        debug_hook=debug_hook,
    ) if removal_mask is None else _merge_scene_with_explicit_removal_mask(
        ctx,
        prepared,
        movable_translation,
        frame_idx,
        removal_mask=removal_mask,
        role_parts=role_parts,
        extra_movable_bbox=extra_movable_bbox,
        extra_parts=list(extra_parts or []),
        debug_hook=debug_hook,
    )


def _merge_scene_with_explicit_removal_mask(
    ctx,
    scene_pcd: np.ndarray,
    movable_translation: np.ndarray,
    frame_idx: int,
    *,
    removal_mask: np.ndarray,
    role_parts: np.ndarray,
    extra_movable_bbox: Optional[np.ndarray] = None,
    extra_parts: Optional[Sequence[np.ndarray]] = None,
    debug_hook: Optional[Callable[[dict], None]] = None,
) -> np.ndarray:
    """Internal helper for migration stage where source role points still exist."""
    extra_movable_mask = np.asarray(removal_mask, dtype=bool).copy()
    bbox_extra_mask = bbox_contains_mask(scene_pcd, extra_movable_bbox)
    if bbox_extra_mask is not None and bbox_extra_mask.shape[0] == extra_movable_mask.shape[0]:
        extra_movable_mask |= np.asarray(bbox_extra_mask, dtype=bool)

    left_static, movable = ctx._split_left_static_points(scene_pcd, extra_movable_mask=extra_movable_mask, frame_idx=frame_idx)
    movable = ctx.pcd_translate(movable, movable_translation)
    merged = concat_point_cloud_parts([left_static, movable, role_parts, *(list(extra_parts or []))], reference=scene_pcd)
    post_processed = maybe_post_clip_and_resample(ctx, merged, frame_idx)

    if debug_hook is not None:
        try:
            debug_hook({
                'event': 'role_frame_state_merge_finalize',
                'removal_count': int(np.sum(removal_mask)),
                'extra_movable_count': int(np.sum(extra_movable_mask)),
                'left_static_count': int(left_static.shape[0]) if left_static is not None else 0,
                'movable_count': int(movable.shape[0]) if movable is not None else 0,
                'role_parts_count': int(role_parts.shape[0]) if role_parts is not None else 0,
                'extra_parts_count': [int(part.shape[0]) for part in list(extra_parts or []) if part is not None],
                'merged_pre_post_count': int(merged.shape[0]) if merged is not None else 0,
                'merged_post_clip_count': int(post_processed.shape[0]) if post_processed is not None else 0,
            })
        except Exception:
            pass

    return post_processed