"""GPU-only renderer-backed observation adapter.

This module is intentionally narrow:
- consumes already-derived geometry/state bridge inputs
- builds a temporary render-only SAPIEN scene
- binds a single camera from existing camera params
- extracts renderer-backed Color/Position buffers
- does NOT own dynamic state, controllers, events, or physics semantics

The adapter is fail-fast by design:
- no CPU fallback
- no Python software raster fallback
- no slow safety net
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import os
import time
import numpy as np


_ENGINE = None
_RENDERER = None
_RENDER_SCENE = None
_CAMERA_CACHE: dict[tuple[str, int, int], Any] = {}
_RENDERABLE_CACHE: dict[tuple[str, ...], dict[str, Any]] = {}
_ACTIVE_RENDERABLE_KEYS: set[tuple[str, ...]] = set()
_REALWORLD_CONVEYOR_PICK_LIGHTS: list[Any] = []
_REALWORLD_CONVEYOR_PICK_TABLE_Z_CROP_M = 0.022


@dataclass(frozen=True)
class RendererObservationRenderable:
    kind: str
    role: str
    mesh_local: Any
    world_from_mesh: np.ndarray
    fallback_rgb: np.ndarray | None = None
    force_rgb: np.ndarray | None = None
    link_name: str | None = None
    resolved_link_rgb: Any = None
    asset_identity: str | None = None
    source_visual_path: str | None = None
    source_visual_local_from_mesh: np.ndarray | None = None
    source_visual_scale: np.ndarray | None = None


@dataclass(frozen=True)
class RendererObservationCameraSpec:
    name: str
    intrinsic_cv: np.ndarray
    extrinsic_cv: np.ndarray
    width: int
    height: int


@dataclass
class RendererObservationResult:
    pointcloud_world_rgb: np.ndarray
    metrics: dict[str, Any]


def _require_gpu_renderer() -> None:
    try:
        import torch
    except Exception as exc:  # pragma: no cover - fail fast by design
        raise RuntimeError('renderer-backed observation adapter requires torch for GPU execution; no fallback is allowed') from exc
    if not torch.cuda.is_available():  # pragma: no cover - fail fast by design
        raise RuntimeError('renderer-backed observation adapter requires CUDA; CPU fallback is forbidden')

    try:
        import sapien  # noqa: F401
        import sapien.core as sapien_core  # noqa: F401
        import sapien.render as sapien_render  # noqa: F401
    except Exception as exc:  # pragma: no cover - fail fast by design
        raise RuntimeError('renderer-backed observation adapter requires SAPIEN render support; no fallback is allowed') from exc


def _camera_spec_from_request(camera_request: dict[str, Any], *, frame_idx: int) -> RendererObservationCameraSpec:
    request = dict(camera_request or {})
    camera_id = str(request.get('camera_id', '') or '').strip()
    if camera_id == '':
        raise RuntimeError('renderer-backed observation 缺少 camera_request.camera_id。')
    intrinsics = dict(request.get('intrinsics', {}) or {})
    extrinsics = request.get('extrinsics', None)
    if extrinsics is None:
        raise RuntimeError(f'renderer-backed observation 缺少 camera_request.extrinsics: {camera_id!r}')
    extrinsic_cv = np.asarray(dict(extrinsics or {}).get('extrinsic_cv', None), dtype=np.float64)
    if extrinsic_cv.shape != (3, 4):
        raise RuntimeError(
            f'renderer-backed observation camera_request.extrinsic_cv 非法: '
            f'camera={camera_id!r} shape={extrinsic_cv.shape}'
        )
    intrinsic_cv = np.asarray(intrinsics.get('intrinsic_cv', None), dtype=np.float64)
    if intrinsic_cv.shape != (3, 3):
        raise RuntimeError(
            f'renderer-backed observation camera_request.intrinsic_cv 非法: '
            f'camera={camera_id!r} shape={intrinsic_cv.shape}'
        )
    width = intrinsics.get('width', None)
    height = intrinsics.get('height', None)
    if width is None or height is None:
        view_info = dict(request.get('view_info', {}) or {})
        width = view_info.get('width', width)
        height = view_info.get('height', height)
    if width is None or height is None:
        raise RuntimeError(f'renderer-backed observation 缺少 camera_request width/height: {camera_id!r}')
    return RendererObservationCameraSpec(
        name=camera_id,
        intrinsic_cv=intrinsic_cv,
        extrinsic_cv=extrinsic_cv,
        width=int(width),
        height=int(height),
    )


def _camera_spec_from_ctx(ctx, frame_idx: int) -> RendererObservationCameraSpec:
    cam_name = str(getattr(ctx, 'visibility_camera', 'head_camera') or 'head_camera')
    try:
        params = ctx._get_camera_params(cam_name, int(frame_idx))
    except Exception as exc:  # pragma: no cover - fail fast by design
        raise RuntimeError(f'failed to query camera params for renderer-backed observation: {cam_name!r}') from exc
    if params is None:
        raise RuntimeError(f'missing camera params for renderer-backed observation: {cam_name!r}')
    K, E, width, height = params
    return RendererObservationCameraSpec(
        name=cam_name,
        intrinsic_cv=np.asarray(K, dtype=np.float64),
        extrinsic_cv=np.asarray(E, dtype=np.float64),
        width=int(width),
        height=int(height),
    )


def _cv_extrinsic_to_sapien_pose(extrinsic_cv: np.ndarray):
    import sapien.core as sapien

    extrinsic = np.asarray(extrinsic_cv, dtype=np.float64)
    if extrinsic.shape != (3, 4):
        raise ValueError(f'extrinsic_cv shape must be (3,4), got {extrinsic.shape}')

    rotation_cv = extrinsic[:, :3]
    translation_cv = extrinsic[:, 3]
    camera_world_position = -rotation_cv.T @ translation_cv

    forward = rotation_cv[2]
    left = -rotation_cv[0]
    up = -rotation_cv[1]
    world_from_sapien = np.eye(4, dtype=np.float64)
    world_from_sapien[:3, 0] = forward
    world_from_sapien[:3, 1] = left
    world_from_sapien[:3, 2] = up
    world_from_sapien[:3, 3] = camera_world_position
    return sapien.Pose(world_from_sapien)


def _build_render_scene():
    global _ENGINE, _RENDERER, _RENDER_SCENE, _REALWORLD_CONVEYOR_PICK_LIGHTS
    if _RENDER_SCENE is not None:
        return _ENGINE, _RENDERER, _RENDER_SCENE

    import sapien.core as sapien
    from sapien.render import set_global_config

    set_global_config(max_num_materials=50000, max_num_textures=50000)
    _ENGINE = sapien.Engine()
    _RENDERER = sapien.SapienRenderer()
    _ENGINE.set_renderer(_RENDERER)
    _RENDER_SCENE = _ENGINE.create_scene(sapien.SceneConfig())
    _RENDER_SCENE.set_ambient_light([0.5, 0.5, 0.5])
    _RENDER_SCENE.add_directional_light([0.0, 0.5, -1.0], [0.5, 0.5, 0.5], shadow=False)
    _RENDER_SCENE.add_point_light([1.0, 0.0, 1.8], [1.0, 1.0, 1.0], shadow=False)
    _RENDER_SCENE.add_point_light([-1.0, 0.0, 1.8], [1.0, 1.0, 1.0], shadow=False)
    _REALWORLD_CONVEYOR_PICK_LIGHTS = [
        _RENDER_SCENE.add_point_light([0.0, 0.0, 2.0], [1.5, 1.5, 1.5], shadow=False),
        _RENDER_SCENE.add_point_light([-2.0, 0.0, 2.0], [1.5, 1.5, 1.5], shadow=False),
        _RENDER_SCENE.add_point_light([2.0, 0.0, 2.0], [1.5, 1.5, 1.5], shadow=False),
        _RENDER_SCENE.add_point_light([0.0, -2.0, 2.0], [1.5, 1.5, 1.5], shadow=False),
    ]
    try:
        for light in list(_REALWORLD_CONVEYOR_PICK_LIGHTS):
            light.set_visibility(False)
    except Exception:
        _REALWORLD_CONVEYOR_PICK_LIGHTS = []
    return _ENGINE, _RENDERER, _RENDER_SCENE


def _is_realworld_conveyor_pick_task(ctx) -> bool:
    source_name = str(getattr(ctx, 'source_name', '') or '').strip().lower()
    return (
        source_name == 'cbpp_realworld_conveyor_pick'
        and bool(getattr(ctx, 'replay_conveyor_pick_enabled', False))
    )


def _is_realworld_conveyor_pick_render_lighting_enabled(ctx) -> bool:
    return _is_realworld_conveyor_pick_task(ctx)


def _apply_realworld_conveyor_pick_table_z_crop(
    ctx,
    points_xyz: np.ndarray,
    colors: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, bool]:
    # 对齐 gello2robotwin_dynamic.py 里的 TABLE_Z_CROP_MM=22.0。
    # 当前这条真机传送带抓链的坐标与桌面零位由上游控制，这里只补 z>=22mm
    # 的高度裁切，不额外改动其它 bbox / 采样 / 坐标系逻辑。
    if points_xyz.shape[0] == 0 or not _is_realworld_conveyor_pick_task(ctx):
        return points_xyz, colors, False
    keep_mask = np.asarray(points_xyz[:, 2] >= float(_REALWORLD_CONVEYOR_PICK_TABLE_Z_CROP_M), dtype=bool)
    return points_xyz[keep_mask], colors[keep_mask], True


def _set_task_specific_render_lighting(ctx) -> None:
    enabled = _is_realworld_conveyor_pick_render_lighting_enabled(ctx)
    for light in list(_REALWORLD_CONVEYOR_PICK_LIGHTS):
        try:
            light.set_visibility(bool(enabled))
        except Exception:
            pass


def _make_render_material(base_rgb255: np.ndarray | None):
    import sapien.render as sapien_render

    material = sapien_render.RenderMaterial()
    rgb = np.asarray(base_rgb255 if base_rgb255 is not None else np.array([255.0, 255.0, 255.0], dtype=np.float32), dtype=np.float32).reshape(3)
    material.set_base_color([float(rgb[0] / 255.0), float(rgb[1] / 255.0), float(rgb[2] / 255.0), 1.0])
    material.set_metallic(0.0)
    material.set_roughness(1.0)
    return material


def _validated_trimesh_mesh(mesh_local):
    import trimesh

    original_mesh = mesh_local
    mesh = mesh_local.copy() if hasattr(mesh_local, 'copy') else mesh_local
    original_visual = getattr(original_mesh, 'visual', None)
    original_material = getattr(original_visual, 'material', None)
    copied_visual = getattr(mesh, 'visual', None)
    if mesh is not original_mesh and copied_visual is not None and original_material is not None:
        if getattr(copied_visual, 'material', None) is None:
            try:
                copied_visual.material = original_material.copy() if hasattr(original_material, 'copy') else original_material
            except Exception:
                try:
                    copied_visual.material = original_material
                except Exception:
                    pass
    if not isinstance(mesh, trimesh.Trimesh):
        raise RuntimeError(f'renderer-backed observation adapter expects trimesh.Trimesh, got {type(mesh)!r}')

    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or vertices.shape[0] == 0:
        raise RuntimeError(f'renderer-backed observation adapter received mesh with invalid vertices shape {vertices.shape!r}')
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.shape[0] == 0:
        raise RuntimeError(f'renderer-backed observation adapter received mesh with invalid faces shape {faces.shape!r}')
    if not np.all(np.isfinite(vertices)):
        nonfinite = int(np.size(vertices) - np.count_nonzero(np.isfinite(vertices)))
        raise RuntimeError(f'renderer-backed observation adapter received mesh with non-finite vertices: count={nonfinite}')
    return mesh, vertices, faces


def _mesh_visual_fingerprint(mesh_local) -> bytes:
    color_visual = getattr(mesh_local, 'visual', None)
    vertex_colors = np.asarray(getattr(color_visual, 'vertex_colors', np.zeros((0, 4))), dtype=np.uint8)
    face_colors = np.asarray(getattr(color_visual, 'face_colors', np.zeros((0, 4))), dtype=np.uint8)
    material = getattr(color_visual, 'material', None)
    material_parts: list[bytes] = []
    if material is not None:
        material_parts.append(type(material).__name__.encode('utf-8'))
        for attr in ('main_color', 'baseColorFactor', 'baseColorTextureURI'):
            value = getattr(material, attr, None)
            if value is None:
                continue
            try:
                arr = np.asarray(value)
                material_parts.append(attr.encode('utf-8'))
                material_parts.append(arr.tobytes())
                material_parts.append(str(arr.shape).encode('utf-8'))
                material_parts.append(str(arr.dtype).encode('utf-8'))
            except Exception:
                material_parts.append(attr.encode('utf-8'))
                material_parts.append(repr(value).encode('utf-8'))
    return b'|'.join([
        vertex_colors.tobytes(),
        face_colors.tobytes(),
        *material_parts,
    ])


def _mesh_visual_has_material_color(mesh_local) -> bool:
    from . import geometry_enhancement

    visual = geometry_enhancement._get_mesh_color_visual(mesh_local)
    if visual is None:
        return False
    material = getattr(visual, 'material', None)
    if material is None:
        return False
    for attr in ('main_color', 'baseColorFactor', 'baseColorTexture', 'image', 'baseColorTextureURI'):
        value = getattr(material, attr, None)
        if value is None:
            continue
        try:
            arr = np.asarray(value)
            if arr.size > 0:
                return True
        except Exception:
            return True
    return False


def _mesh_to_temp_visual_files(mesh_local) -> tuple[str, list[str]]:
    import hashlib
    import os
    import tempfile

    mesh, vertices, faces = _validated_trimesh_mesh(mesh_local)
    color_visual = getattr(mesh, 'visual', None)
    mesh_key = hashlib.sha1(vertices.tobytes() + faces.tobytes() + _mesh_visual_fingerprint(mesh)).hexdigest()
    paths: list[str] = []
    export_errors: list[str] = []
    export_order = [('.glb', 'glb'), ('.ply', 'ply'), ('.obj', 'obj')]
    for suffix, file_type in export_order:
        try:
            fd, path = tempfile.mkstemp(suffix=suffix, prefix=f'demogen_renderable_{mesh_key[:12]}_')
            os.close(fd)
            mesh.export(path, file_type=file_type)
            paths.append(path)
        except Exception as exc:
            export_errors.append(f'{file_type}: {exc!r}')
    if not paths:
        raise RuntimeError(
            'renderer-backed observation adapter failed to export renderable mesh to any temporary visual format: '
            + '; '.join(export_errors)
        )
    return mesh_key, paths


def _mesh_identity(mesh_local) -> str:
    vertices = np.asarray(getattr(mesh_local, 'vertices', np.zeros((0, 3))), dtype=np.float32)
    faces = np.asarray(getattr(mesh_local, 'faces', np.zeros((0, 3))), dtype=np.int32)
    import hashlib
    return hashlib.sha1(vertices.tobytes() + faces.tobytes() + _mesh_visual_fingerprint(mesh_local)).hexdigest()


def _transform_fingerprint(matrix: np.ndarray | None) -> tuple[float, ...] | None:
    if matrix is None:
        return None
    try:
        arr = np.asarray(matrix, dtype=np.float32)
    except Exception:
        return None
    if arr.shape != (4, 4):
        return tuple(arr.reshape(-1).round(8).tolist())
    return tuple(arr.reshape(-1).round(8).tolist())


def _renderable_cache_key(renderable: RendererObservationRenderable) -> tuple[str, ...]:
    force_rgb = None if renderable.force_rgb is None else tuple(np.asarray(renderable.force_rgb, dtype=np.int32).reshape(-1).tolist())
    fallback_rgb = None if renderable.fallback_rgb is None else tuple(np.asarray(renderable.fallback_rgb, dtype=np.int32).reshape(-1).tolist())
    source_visual_scale = (
        None
        if renderable.source_visual_scale is None
        else tuple(np.asarray(renderable.source_visual_scale, dtype=np.float32).reshape(-1).round(8).tolist())
    )
    # source_visual_local_from_mesh 是 actor pose 链的一部分。多 episode 复用 renderer 时，
    # 若 cache key 不包含它，SAPIEN 会复用旧 source visual actor，表现成瓶子贴图方向没有跟随本次 ICP 后局部翻转。
    source_visual_pose = _transform_fingerprint(getattr(renderable, 'source_visual_local_from_mesh', None))
    return (
        str(renderable.kind),
        str(renderable.role),
        str(renderable.link_name),
        str(renderable.asset_identity),
        _mesh_identity(renderable.mesh_local),
        str((force_rgb, fallback_rgb, renderable.source_visual_path, source_visual_scale, source_visual_pose)),
    )


def _same_mesh_path(path_a: str | None, path_b: str | None) -> bool:
    if not path_a or not path_b:
        return False
    try:
        return os.path.samefile(str(path_a), str(path_b))
    except Exception:
        return os.path.realpath(str(path_a)) == os.path.realpath(str(path_b))


def _effective_actor_pose_matrix(
    renderable: RendererObservationRenderable,
    *,
    selected_mesh_path: str | None = None,
) -> np.ndarray:
    world_from_mesh = np.asarray(renderable.world_from_mesh, dtype=np.float64)
    source_visual_local_from_mesh = getattr(renderable, 'source_visual_local_from_mesh', None)
    if source_visual_local_from_mesh is None:
        return world_from_mesh
    source_visual_path = getattr(renderable, 'source_visual_path', None)
    # articulated 的 mesh_local 和 source visual 都保持在 URDF visual 自身坐标系；
    # 无论 SAPIEN 最后导入原始 dae 还是临时导出 mesh，都必须应用同一个 visual origin。
    if str(getattr(renderable, 'kind', '')) == 'articulated':
        return world_from_mesh @ np.asarray(source_visual_local_from_mesh, dtype=np.float64)
    if selected_mesh_path is not None and not _same_mesh_path(selected_mesh_path, source_visual_path):
        return world_from_mesh
    return world_from_mesh @ np.asarray(source_visual_local_from_mesh, dtype=np.float64)


def _effective_pose_debug(renderable: RendererObservationRenderable, *, selected_mesh_path: str | None = None) -> dict[str, Any]:
    source_visual_local_from_mesh = getattr(renderable, 'source_visual_local_from_mesh', None)
    source_visual_path = getattr(renderable, 'source_visual_path', None)
    source_visual_selected = _same_mesh_path(selected_mesh_path, source_visual_path)
    source_visual_applied = bool(
        source_visual_local_from_mesh is not None
        and (
            str(getattr(renderable, 'kind', '')) == 'articulated'
            or selected_mesh_path is None
            or source_visual_selected
        )
    )
    effective_pose = _effective_actor_pose_matrix(renderable, selected_mesh_path=selected_mesh_path)
    return {
        'selected_mesh_path': selected_mesh_path,
        'source_visual_selected': bool(source_visual_selected),
        'source_visual_transform_shape': (
            []
            if source_visual_local_from_mesh is None
            else list(np.asarray(source_visual_local_from_mesh, dtype=np.float32).shape)
        ),
        'source_visual_transform_fingerprint': _transform_fingerprint(source_visual_local_from_mesh),
        'effective_pose_source_visual_applied': bool(source_visual_applied),
        'effective_pose_matrix': np.asarray(effective_pose, dtype=np.float32).tolist(),
    }


def _mesh_has_embedded_color(mesh_local) -> bool:
    from . import geometry_enhancement

    visual = geometry_enhancement._get_mesh_color_visual(mesh_local)
    if visual is None:
        return False
    material = getattr(visual, 'material', None)
    if material is not None:
        for attr in ('main_color', 'baseColorFactor', 'baseColorTexture', 'image', 'baseColorTextureURI'):
            value = getattr(material, attr, None)
            if value is None:
                continue
            try:
                arr = np.asarray(value)
                if arr.size > 0:
                    return True
            except Exception:
                return True
    vertex_colors = np.asarray(getattr(visual, 'vertex_colors', None))
    face_colors = np.asarray(getattr(visual, 'face_colors', None))
    if vertex_colors.ndim == 2 and vertex_colors.shape[0] > 0 and vertex_colors.shape[1] >= 3:
        return True
    if face_colors.ndim == 2 and face_colors.shape[0] > 0 and face_colors.shape[1] >= 3:
        return True
    return False


def _mesh_visual_debug_info(mesh_local) -> dict[str, Any]:
    from . import geometry_enhancement

    visual = geometry_enhancement._get_mesh_color_visual(mesh_local)
    info: dict[str, Any] = {
        'mesh_has_embedded_color': bool(_mesh_has_embedded_color(mesh_local)),
        'visual_type': (None if visual is None else type(visual).__name__),
        'vertex_color_count': 0,
        'face_color_count': 0,
        'material_type': None,
        'material_attrs_present': [],
    }
    if visual is None:
        return info
    try:
        vertex_colors = np.asarray(getattr(visual, 'vertex_colors', None))
        if vertex_colors.ndim == 2:
            info['vertex_color_count'] = int(vertex_colors.shape[0])
    except Exception:
        pass
    try:
        face_colors = np.asarray(getattr(visual, 'face_colors', None))
        if face_colors.ndim == 2:
            info['face_color_count'] = int(face_colors.shape[0])
    except Exception:
        pass
    material = getattr(visual, 'material', None)
    if material is not None:
        info['material_type'] = type(material).__name__
        present: list[str] = []
        for attr in ('main_color', 'baseColorFactor', 'baseColorTexture', 'image', 'baseColorTextureURI'):
            value = getattr(material, attr, None)
            if value is None:
                continue
            try:
                arr = np.asarray(value)
                if arr.size > 0:
                    present.append(attr)
            except Exception:
                present.append(attr)
        info['material_attrs_present'] = present
    return info


def _set_actor_visibility(actor, visible: bool) -> None:
    try:
        actor.set_visibility(bool(visible))
        return
    except Exception:
        pass
    try:
        actor.set_visible(bool(visible))
        return
    except Exception:
        pass
    try:
        actor.hide_visual() if not bool(visible) else actor.unhide_visual()
        return
    except Exception:
        pass


def _prune_inactive_renderables(scene, active_keys: set[tuple[str, ...]]) -> int:
    pruned = 0
    stale_keys = [key for key in list(_RENDERABLE_CACHE.keys()) if key not in active_keys]
    for key in stale_keys:
        cached = _RENDERABLE_CACHE.get(key, None)
        if cached is None:
            continue
        actor = cached.get('actor', None)
        if actor is None:
            continue
        removed = False
        try:
            scene.remove_actor(actor)
            removed = True
        except Exception:
            try:
                scene.remove_entity(actor)
                removed = True
            except Exception:
                _set_actor_visibility(actor, False)
        if removed:
            _RENDERABLE_CACHE.pop(key, None)
        pruned += 1
    return pruned


def _actor_has_render_shapes(actor) -> bool:
    components = getattr(actor, 'components', None)
    if components is not None:
        try:
            for component in list(components):
                if component is None:
                    continue
                cls_name = type(component).__name__.lower()
                if 'renderbodycomponent' in cls_name:
                    shape_accessors = (
                        'render_shapes',
                        'shapes',
                        'get_render_shapes',
                        'get_shapes',
                    )
                    for name in shape_accessors:
                        value = getattr(component, name, None)
                        if value is None:
                            continue
                        try:
                            shapes = value() if callable(value) else value
                        except Exception:
                            continue
                        if shapes is None:
                            continue
                        try:
                            if len(shapes) > 0:
                                return True
                        except Exception:
                            try:
                                for _ in shapes:
                                    return True
                            except Exception:
                                pass
                    return True
                if 'render' in cls_name and 'component' in cls_name:
                    return True
        except Exception:
            pass

    getters = (
        'get_visual_bodies',
        'get_render_bodies',
        'get_visuals',
    )
    for name in getters:
        getter = getattr(actor, name, None)
        if getter is None:
            continue
        try:
            bodies = getter()
        except Exception:
            continue
        if bodies is None:
            continue
        try:
            if len(bodies) > 0:
                return True
        except Exception:
            try:
                for _ in bodies:
                    return True
            except Exception:
                pass
    return False


def _validate_cached_actor(actor, renderable: RendererObservationRenderable) -> None:
    if actor is None:
        raise RuntimeError(f'renderer-backed observation adapter failed to create actor for {renderable.role!r}')
    if not _actor_has_render_shapes(actor):
        raise RuntimeError(
            f'renderer-backed observation adapter created actor without render shapes: '
            f'role={renderable.role!r} link={renderable.link_name!r} asset={renderable.asset_identity!r}'
        )


def _remove_actor_if_possible(scene, actor) -> None:
    if actor is None:
        return
    try:
        scene.remove_actor(actor)
        return
    except Exception:
        pass
    try:
        scene.remove_entity(actor)
        return
    except Exception:
        pass
    _set_actor_visibility(actor, False)


def _build_actor_from_mesh_paths(
    scene,
    *,
    mesh_paths: Sequence[str],
    material,
    actor_name: str,
    preserve_embedded_material_for_first_path: bool = False,
    forbid_fallback_after_first_failure: bool = False,
    first_path_scale: np.ndarray | None = None,
):
    last_error: Exception | None = None
    attempted_formats: list[str] = []
    for idx, mesh_path in enumerate(list(mesh_paths or ())):
        attempted_formats.append(str(mesh_path))
        actor = None
        try:
            builder = scene.create_actor_builder()
            visual_scale = [1.0, 1.0, 1.0]
            if idx == 0 and first_path_scale is not None:
                try:
                    scale_arr = np.asarray(first_path_scale, dtype=np.float32).reshape(3)
                    visual_scale = [float(scale_arr[0]), float(scale_arr[1]), float(scale_arr[2])]
                except Exception:
                    visual_scale = [1.0, 1.0, 1.0]
            if preserve_embedded_material_for_first_path and idx == 0 and material is None:
                builder.add_visual_from_file(filename=mesh_path, scale=visual_scale, name=actor_name)
            else:
                builder.add_visual_from_file(filename=mesh_path, scale=visual_scale, material=material, name=actor_name)
            actor = builder.build_kinematic(name=actor_name)
            if actor is None or not _actor_has_render_shapes(actor):
                _remove_actor_if_possible(scene, actor)
                if forbid_fallback_after_first_failure and idx == 0:
                    raise RuntimeError(
                        f'failed to preserve embedded material from source visual path: {mesh_path!r}'
                    )
                continue
            return actor, str(mesh_path), {
                'selected_mesh_path': str(mesh_path),
                'selected_mesh_format': (str(mesh_path).rsplit('.', 1)[-1].lower() if '.' in str(mesh_path) else str(mesh_path)),
                'preserved_embedded_material': bool(preserve_embedded_material_for_first_path and idx == 0 and material is None),
            }
        except Exception as exc:
            _remove_actor_if_possible(scene, actor)
            last_error = exc
            if forbid_fallback_after_first_failure and idx == 0:
                break
            continue

    attempted_suffixes = [str(path).rsplit('.', 1)[-1].lower() if '.' in str(path) else str(path) for path in attempted_formats]
    if last_error is not None:
        raise RuntimeError(
            'renderer-backed observation adapter failed to build actor from temporary mesh exports '
            f'formats={attempted_suffixes}: {last_error!r}'
        ) from last_error
    raise RuntimeError(
        'renderer-backed observation adapter created actor without render shapes for all temporary mesh exports '
        f'formats={attempted_suffixes}'
    )


def _get_or_create_actor(scene, renderable: RendererObservationRenderable) -> dict[str, Any]:
    import sapien.core as sapien

    cache_key = _renderable_cache_key(renderable)
    cached = _RENDERABLE_CACHE.get(cache_key, None)
    if cached is not None:
        actor = cached['actor']
        _set_actor_visibility(actor, True)
        actor.set_pose(sapien.Pose(_effective_actor_pose_matrix(renderable, selected_mesh_path=cached.get('mesh_path', None))))
        _validate_cached_actor(actor, renderable)
        return cached

    force_rgb = None if renderable.force_rgb is None else np.asarray(renderable.force_rgb, dtype=np.float32).reshape(3)
    fallback_rgb = None if renderable.fallback_rgb is None else np.asarray(renderable.fallback_rgb, dtype=np.float32).reshape(3)
    if str(renderable.kind) == 'rigid':
        if force_rgb is None:
            if not _mesh_has_embedded_color(renderable.mesh_local):
                raise RuntimeError(
                    f'rigid renderable {renderable.role!r} lacks explicit mesh color and canonical renderer-backed path forbids fallback'
                )
            material = None
        else:
            material = _make_render_material(force_rgb)
    else:
        if force_rgb is None and getattr(renderable, 'source_visual_path', None):
            material = None
        else:
            material = _make_render_material(force_rgb if force_rgb is not None else fallback_rgb)
    mesh_hash, mesh_paths = _mesh_to_temp_visual_files(renderable.mesh_local)
    source_visual_path = getattr(renderable, 'source_visual_path', None)
    if str(renderable.kind) == 'articulated' and source_visual_path:
        mesh_paths = [str(source_visual_path), *list(mesh_paths)]
    elif str(renderable.kind) == 'rigid' and source_visual_path and material is None:
        mesh_paths = [str(source_visual_path), *list(mesh_paths)]
    source_visual_scale = getattr(renderable, 'source_visual_scale', None)
    apply_source_visual_scale = False
    if source_visual_path and source_visual_scale is not None:
        if mesh_paths and _same_mesh_path(str(mesh_paths[0]), source_visual_path):
            apply_source_visual_scale = True
    actor_name = str(
        renderable.role
        if renderable.link_name is None
        else f"{renderable.role}:{renderable.link_name}:{renderable.asset_identity or 'asset'}"
    )
    actor, mesh_path, import_debug = _build_actor_from_mesh_paths(
        scene,
        mesh_paths=mesh_paths,
        material=material,
        actor_name=actor_name,
        preserve_embedded_material_for_first_path=bool(source_visual_path and material is None),
        # 一旦 renderable 显式依赖 source visual scale，就不能再静默退回未缩放的
        # 临时 mesh 导出；否则会把尺寸错误伪装成“正常渲染成功”。
        forbid_fallback_after_first_failure=bool(source_visual_path and source_visual_scale is not None and material is None),
        first_path_scale=(
            source_visual_scale
            if apply_source_visual_scale
            else None
        ),
    )
    actor.set_pose(sapien.Pose(_effective_actor_pose_matrix(renderable, selected_mesh_path=mesh_path)))
    _set_actor_visibility(actor, True)
    _validate_cached_actor(actor, renderable)
    cached = {
        'actor': actor,
        'mesh_path': mesh_path,
        'mesh_paths': list(mesh_paths),
        'mesh_hash': mesh_hash,
        'import_debug': {
            **dict(import_debug),
            **_effective_pose_debug(renderable, selected_mesh_path=mesh_path),
            'role': str(renderable.role),
            'kind': str(renderable.kind),
            'link_name': (None if renderable.link_name is None else str(renderable.link_name)),
            'asset_identity': (None if renderable.asset_identity is None else str(renderable.asset_identity)),
            'source_visual_path': getattr(renderable, 'source_visual_path', None),
            'visual_debug': _mesh_visual_debug_info(renderable.mesh_local),
        },
    }
    _RENDERABLE_CACHE[cache_key] = cached
    return cached


def _get_or_create_camera(scene, camera_spec: RendererObservationCameraSpec):
    import sapien.core as sapien

    cache_key = (str(camera_spec.name), int(camera_spec.width), int(camera_spec.height))
    camera = _CAMERA_CACHE.get(cache_key, None)
    if camera is None:
        camera = scene.add_camera(
            name=str(camera_spec.name),
            width=int(camera_spec.width),
            height=int(camera_spec.height),
            fovy=1.0,
            near=0.1,
            far=100.0,
        )
        _CAMERA_CACHE[cache_key] = camera

    camera.set_perspective_parameters(
        0.1,
        100.0,
        float(camera_spec.intrinsic_cv[0, 0]),
        float(camera_spec.intrinsic_cv[1, 1]),
        float(camera_spec.intrinsic_cv[0, 2]),
        float(camera_spec.intrinsic_cv[1, 2]),
        float(camera_spec.intrinsic_cv[0, 1]),
    )
    camera.set_pose(_cv_extrinsic_to_sapien_pose(camera_spec.extrinsic_cv))
    return camera


def _cleanup_temp_paths() -> None:
    import os
    import tempfile

    temp_root = os.path.realpath(tempfile.gettempdir())

    for item in _RENDERABLE_CACHE.values():
        mesh_paths = item.get('mesh_paths', None)
        if mesh_paths is None:
            mesh_paths = [item.get('mesh_path', None)]
        for mesh_path in list(mesh_paths or ()):
            if not mesh_path:
                continue
            resolved = os.path.realpath(str(mesh_path))
            if os.path.commonpath((temp_root, resolved)) != temp_root:
                continue
            try:
                os.remove(resolved)
            except FileNotFoundError:
                continue


def _extract_world_pcd_from_depth_pinhole(
    camera,
    camera_spec: RendererObservationCameraSpec,
    *,
    target_n: int,
    ctx,
    crop_enabled_override: bool | None = None,
    crop_bbox_override: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Pinhole depth-reprojection bypass aligned with real-robot get_pcd().

    From SAPIEN-rendered Position/Color buffers, follows the same
    depth -> pinhole reprojection -> extrinsic transform -> crop -> FPS -> pad+shuffle
    pipeline as the real-robot data collection, eliminating pipeline domain gap.
    """
    import torch
    from utils.pcd import pcd_pipeline

    camera.take_picture()
    rgba = camera.get_picture_cuda('Color').torch()        # (H, W, 4) float [0,1]
    position = camera.get_picture_cuda('Position').torch()  # (H, W, 4) OpenGL

    H, W = position.shape[:2]

    # -- Step 1: depth image from Position buffer --
    sapien_valid = (position[..., 3] < 1)
    depth_opengl_z = position[..., 2]
    depth_meters = (-depth_opengl_z * sapien_valid.float()).cpu().numpy().astype(np.float32)

    # -- Step 2: valid mask --
    max_depth = float(getattr(ctx, 'depth_pinhole_max_depth_meters', 1.5) or 1.5)
    valid = (depth_meters > 1e-6) & (depth_meters <= max_depth)

    if not np.any(valid):
        return np.zeros((0, 6), dtype=np.float32), {
            'adapter_backend': 'depth_pinhole',
            'adapter_valid_mask_impl': 'depth_range',
            'adapter_visible_pixels': 0,
            'adapter_color_source': 'renderer_color_buffer',
            'adapter_gpu_only': False,
        }

    # -- Step 3: pinhole reprojection --
    K = np.asarray(camera_spec.intrinsic_cv, dtype=np.float64)
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])

    v_grid, u_grid = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
    z_valid = depth_meters[valid].astype(np.float32)
    u_valid = u_grid[valid].astype(np.float32)
    v_valid = v_grid[valid].astype(np.float32)

    x_cam = (u_valid - cx) * z_valid / fx
    y_cam = (v_valid - cy) * z_valid / fy
    points_cam = np.stack([x_cam, y_cam, z_valid], axis=-1).astype(np.float32)

    # -- Step 4: camera -> world extrinsic transform --
    E_cv = np.asarray(camera_spec.extrinsic_cv, dtype=np.float64)
    R_cv = E_cv[:3, :3]
    t_cv = E_cv[:3, 3]
    cam_to_world = np.eye(4, dtype=np.float64)
    cam_to_world[:3, :3] = R_cv.T
    cam_to_world[:3, 3] = -R_cv.T @ t_cv

    points_cam_h = np.concatenate(
        [points_cam, np.ones((points_cam.shape[0], 1), dtype=np.float32)],
        axis=1,
    )
    points_world = (cam_to_world.astype(np.float32) @ points_cam_h.T).T[:, :3]
    points_world = np.ascontiguousarray(points_world, dtype=np.float32)

    # -- Step 5: color from same pixel indices --
    color_buffer = rgba[..., :3].cpu().numpy()
    colors = (color_buffer[valid] * 255.0).astype(np.float32)

    visible_count = int(points_world.shape[0])

    # -- Step 6: bbox crop --
    crop_enabled = bool(getattr(ctx, 'pcd_crop', False)) if crop_enabled_override is None else bool(crop_enabled_override)
    crop_bbox = crop_bbox_override
    if crop_bbox is None:
        crop_bbox = getattr(ctx, 'pcd_crop_bbox', None)
    crop_bbox = np.asarray(crop_bbox, dtype=np.float32) if crop_bbox is not None else None

    if crop_enabled and crop_bbox is not None and crop_bbox.shape == (2, 3):
        inside = np.all((points_world >= crop_bbox[0]) & (points_world <= crop_bbox[1]), axis=1)
        points_world = points_world[inside]
        colors = colors[inside]

    points_world, colors, table_z_crop_applied = _apply_realworld_conveyor_pick_table_z_crop(
        ctx,
        np.asarray(points_world, dtype=np.float32),
        np.asarray(colors, dtype=np.float32),
    )
    post_crop_count = int(points_world.shape[0])

    # -- Step 7: FPS downsample + pad + shuffle --
    pad_and_shuffle = bool(getattr(ctx, 'depth_pinhole_pad_and_shuffle', True))
    fps_random_start = bool(getattr(ctx, 'depth_pinhole_fps_random_start', False))

    if int(target_n) > 0 and points_world.shape[0] > int(target_n):
        rendered = np.hstack([points_world, colors])
        downsample_mode = str(getattr(ctx, 'pcd_sampling', 'fps') or 'fps').strip().lower()
        rendered = pcd_pipeline.resample_pcd(
            rendered,
            int(target_n),
            mode=downsample_mode,
            fps_use_cuda=True,
            fps_random_start=fps_random_start,
        )
        cap_applied = True
    elif int(target_n) > 0 and points_world.shape[0] < int(target_n) and pad_and_shuffle:
        num_pad = int(target_n) - points_world.shape[0]
        points_world = np.vstack([points_world, np.zeros((num_pad, 3), dtype=np.float32)])
        colors = np.vstack([colors, np.zeros((num_pad, 3), dtype=np.float32)])
        rendered = np.hstack([points_world, colors])
        cap_applied = False
    else:
        rendered = np.hstack([points_world, colors]) if points_world.shape[0] > 0 else np.zeros((0, 6), dtype=np.float32)
        cap_applied = False

    if pad_and_shuffle and rendered.shape[0] > 0:
        idx = np.arange(rendered.shape[0])
        np.random.shuffle(idx)
        rendered = rendered[idx]

    metrics = {
        'adapter_backend': 'depth_pinhole',
        'adapter_valid_mask_impl': 'depth_range',
        'adapter_visible_pixels': visible_count,
        'adapter_visible_after_crop': post_crop_count,
        'adapter_realworld_conveyor_pick_table_z_crop_applied': bool(table_z_crop_applied),
        'adapter_realworld_conveyor_pick_table_z_crop_m': float(_REALWORLD_CONVEYOR_PICK_TABLE_Z_CROP_M),
        'adapter_color_source': 'renderer_color_buffer',
        'adapter_gpu_only': False,
        'adapter_camera': str(camera_spec.name),
        'adapter_cap_applied': bool(cap_applied),
        'adapter_downsample_mode': str(getattr(ctx, 'pcd_sampling', 'fps') or 'fps').strip().lower(),
        'adapter_position_fps_use_cuda': True,
        'adapter_depth_pinhole_max_depth': max_depth,
        'adapter_depth_pinhole_pad_and_shuffle': pad_and_shuffle,
        'adapter_depth_pinhole_fps_random_start': fps_random_start,
        'adapter_realworld_conveyor_pick_table_z_crop_applied': bool(table_z_crop_applied),
        'adapter_realworld_conveyor_pick_table_z_crop_m': float(_REALWORLD_CONVEYOR_PICK_TABLE_Z_CROP_M),
        'post_visibility_count': visible_count,
        'post_crop_count': post_crop_count,
        'post_resample_count': int(rendered.shape[0]),
        'position_underfilled': bool(int(target_n) > 0 and rendered.shape[0] < int(target_n)),
        'rigid_color_fallback_used': False,
    }
    return np.asarray(rendered, dtype=np.float32), metrics


def _extract_world_pcd_from_camera(
    camera,
    camera_spec: RendererObservationCameraSpec,
    *,
    target_n: int,
    ctx,
    crop_enabled_override: bool | None = None,
    crop_bbox_override: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    import torch
    from utils.pcd import pcd_pipeline

    sapien = None  # silence linters; camera object comes from caller

    camera.take_picture()
    rgba = camera.get_picture_cuda('Color').torch()
    position = camera.get_picture_cuda('Position').torch()

    valid_mask = position[..., 3] < 1
    points_opengl = position[..., :3][valid_mask]
    points_color = torch.clamp(rgba[valid_mask][:, :3], 0, 1)

    if points_opengl.numel() == 0:
        return np.zeros((0, 6), dtype=np.float32), {
            'adapter_backend': 'sapien_renderer_cuda_cpu_post',
            'adapter_valid_mask_impl': 'position_w_lt_1',
            'adapter_visible_pixels': 0,
            'adapter_color_source': 'renderer_color_buffer',
            'adapter_realworld_conveyor_pick_table_z_crop_applied': False,
            'adapter_realworld_conveyor_pick_table_z_crop_m': float(_REALWORLD_CONVEYOR_PICK_TABLE_Z_CROP_M),
            'adapter_gpu_only': False,
        }

    model_matrix = np.asarray(camera.get_model_matrix(), dtype=np.float32)
    points_opengl_np = points_opengl.detach().cpu().numpy().astype(np.float32)
    points_color_np = (points_color.detach().cpu().numpy().astype(np.float32) * 255.0)
    points_world_np = points_opengl_np @ model_matrix[:3, :3].T + model_matrix[:3, 3]

    crop_enabled = bool(getattr(ctx, 'pcd_crop', False)) if crop_enabled_override is None else bool(crop_enabled_override)
    crop_bbox = crop_bbox_override
    if crop_bbox is None:
        crop_bbox = getattr(ctx, 'pcd_crop_bbox', None)
    crop_bbox = np.asarray(crop_bbox, dtype=np.float32) if crop_bbox is not None else None

    if crop_enabled:
        bb = crop_bbox
        if bb is not None and bb.shape == (2, 3):
            inside = np.all((points_world_np >= bb[0]) & (points_world_np <= bb[1]), axis=1)
            points_world_np = points_world_np[inside]
            points_color_np = points_color_np[inside]

    points_world_np, points_color_np, table_z_crop_applied = _apply_realworld_conveyor_pick_table_z_crop(
        ctx,
        np.asarray(points_world_np, dtype=np.float32),
        np.asarray(points_color_np, dtype=np.float32),
    )

    rendered = np.hstack((points_world_np, points_color_np.astype(np.float32))) if points_world_np.shape[0] > 0 else np.zeros((0, 6), dtype=np.float32)

    if int(target_n) > 0 and rendered.shape[0] > int(target_n):
        downsample_mode = str(getattr(ctx, 'pcd_sampling', 'fps') or 'fps').strip().lower()
        if downsample_mode not in {'fps', 'random'}:
            raise RuntimeError(f'GPU-only adapter refuses unsupported downsample mode {downsample_mode!r}')
        rendered = pcd_pipeline.resample_pcd(
            rendered,
            int(target_n),
            mode=downsample_mode,
            fps_use_cuda=False,
            fps_random_start=bool(getattr(ctx, 'pcd_fps_random_start', True)),
        )
        cap_applied = True
    else:
        downsample_mode = None
        cap_applied = False

    metrics = {
        'adapter_backend': 'sapien_renderer_cuda_cpu_post',
        'adapter_valid_mask_impl': 'position_w_lt_1',
        'adapter_visible_pixels': int(points_opengl.shape[0]),
        'adapter_visible_after_crop': int(points_world_np.shape[0]),
        'adapter_color_source': 'renderer_color_buffer',
        'adapter_gpu_only': False,
        'adapter_camera': str(camera_spec.name),
        'adapter_cap_applied': bool(cap_applied),
        'adapter_downsample_mode': downsample_mode,
        'adapter_position_fps_use_cuda': True,
        'post_visibility_count': int(points_opengl.shape[0]),
        'post_crop_count': int(points_world_np.shape[0]),
        'post_resample_count': int(rendered.shape[0]),
        'position_underfilled': bool(int(target_n) > 0 and rendered.shape[0] < int(target_n)),
        'rigid_color_fallback_used': False,
    }
    return np.asarray(rendered, dtype=np.float32), metrics


def renderer_backed_observation_from_renderables(
    ctx,
    renderables: Sequence[RendererObservationRenderable],
    *,
    frame_idx: int,
    target_n: int,
    camera_request: dict[str, Any] | None = None,
    crop_enabled_override: bool | None = None,
    crop_bbox_override: np.ndarray | None = None,
) -> RendererObservationResult:
    global _ACTIVE_RENDERABLE_KEYS

    _require_gpu_renderer()

    timing_start = time.perf_counter()
    _, _, scene = _build_render_scene()
    render_scene_ready_s = time.perf_counter() - timing_start
    lighting_start = time.perf_counter()
    _set_task_specific_render_lighting(ctx)
    lighting_s = time.perf_counter() - lighting_start
    camera_spec_start = time.perf_counter()
    camera_spec = (
        _camera_spec_from_ctx(ctx, int(frame_idx))
        if camera_request is None
        else _camera_spec_from_request(camera_request, frame_idx=int(frame_idx))
    )
    camera_spec_s = time.perf_counter() - camera_spec_start
    cache_hits = 0
    cache_misses = 0
    active_keys: set[tuple[str, ...]] = set()
    actor_update_start = time.perf_counter()
    for item in list(renderables or ()):
        key = _renderable_cache_key(item)
        active_keys.add(key)
        if key in _RENDERABLE_CACHE:
            cache_hits += 1
        else:
            cache_misses += 1
        _get_or_create_actor(scene, item)

    actor_update_s = time.perf_counter() - actor_update_start
    prune_start = time.perf_counter()
    pruned_count = _prune_inactive_renderables(scene, active_keys)
    _ACTIVE_RENDERABLE_KEYS = set(active_keys)
    prune_s = time.perf_counter() - prune_start

    camera_start = time.perf_counter()
    camera = _get_or_create_camera(scene, camera_spec)
    camera_get_or_create_s = time.perf_counter() - camera_start
    update_render_start = time.perf_counter()
    scene.update_render()
    update_render_s = time.perf_counter() - update_render_start
    _pcd_gen_mode = str(getattr(ctx, 'pointcloud_generation_mode', 'sapien_position') or 'sapien_position').strip().lower()
    extract_start = time.perf_counter()
    if _pcd_gen_mode == 'depth_pinhole':
        pcd, metrics = _extract_world_pcd_from_depth_pinhole(
            camera,
            camera_spec,
            target_n=int(target_n),
            ctx=ctx,
            crop_enabled_override=crop_enabled_override,
            crop_bbox_override=crop_bbox_override,
        )
    else:
        pcd, metrics = _extract_world_pcd_from_camera(
            camera,
            camera_spec,
            target_n=int(target_n),
            ctx=ctx,
            crop_enabled_override=crop_enabled_override,
            crop_bbox_override=crop_bbox_override,
        )
    extract_s = time.perf_counter() - extract_start
    import_debug_start = time.perf_counter()
    target_import_debug = None
    object_import_debug = None
    extra_role_import_debug: dict[str, dict[str, Any]] = {}
    for key, cached in _RENDERABLE_CACHE.items():
        if key not in active_keys:
            continue
        debug = cached.get('import_debug', None)
        if not isinstance(debug, dict):
            continue
        role_name = str(debug.get('role', ''))
        if role_name == 'target' and target_import_debug is None:
            target_import_debug = dict(debug)
            continue
        if role_name == 'object' and object_import_debug is None:
            object_import_debug = dict(debug)
            continue
        if role_name not in {'', 'object', 'target'}:
            extra_role_import_debug[role_name] = dict(debug)
    import_debug_s = time.perf_counter() - import_debug_start
    metrics.update({
        'adapter_scene_renderable_count': int(len(renderables or ())),
        'adapter_scene_built': True,
        'adapter_authority': 'derived_only_render_scene',
        'adapter_scene_cache_hits': int(cache_hits),
        'adapter_scene_cache_misses': int(cache_misses),
        'adapter_scene_pruned_count': int(pruned_count),
        'adapter_scene_cache_resident_count': int(len(_RENDERABLE_CACHE)),
        'adapter_camera_cache_resident_count': int(len(_CAMERA_CACHE)),
        'adapter_render_scene_ready_s': float(render_scene_ready_s),
        'adapter_lighting_s': float(lighting_s),
        'adapter_camera_spec_s': float(camera_spec_s),
        'adapter_actor_update_s': float(actor_update_s),
        'adapter_prune_s': float(prune_s),
        'adapter_camera_get_or_create_s': float(camera_get_or_create_s),
        'adapter_scene_update_render_s': float(update_render_s),
        'adapter_extract_world_pcd_s': float(extract_s),
        'adapter_import_debug_s': float(import_debug_s),
        'target_import_debug': target_import_debug,
        'object_import_debug': object_import_debug,
        'extra_role_import_debug': extra_role_import_debug,
    })
    return RendererObservationResult(pointcloud_world_rgb=pcd, metrics=metrics)
