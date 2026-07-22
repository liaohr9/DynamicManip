"""Temporal role-geometry editing helpers.

This module is the first explicit landing place for the new middle layer:

1. keyframe role modeling
2. complete role-geometry temporal editing
3. per-frame visibility deployment

Current implementation intentionally keeps the behavior conservative: it provides
structured data models plus a minimal rigid transform scheduler so that later
integration can happen without inventing a second ad-hoc intermediate format.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Optional, Sequence

import numpy as np

# 任务可以声明自己的几何资产（例如程序化 primitive 或直接加载的 mesh），但必须
# 先包装成 RoleGeometryAsset，再进入 scene/route2；裸 mesh 路径不能直接成为 scene truth。
TASK_DECLARED_GEOMETRY_ASSET_KIND = 'task_declared_geometry_asset'
TASK_DECLARED_GEOMETRY_ASSET_SCOPE = 'task_declared_fixture'
TASK_DECLARED_GEOMETRY_ASSET_CONTRACT = 'task_declared_role_geometry_asset_v1'


def _jsonable_geometry_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): _jsonable_geometry_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable_geometry_value(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def _array_or_none(value: Any, *, dtype=np.float32, shape: tuple[int, ...] | None = None) -> np.ndarray | None:
    if value is None:
        return None
    arr = np.asarray(value, dtype=dtype)
    if shape is not None:
        arr = arr.reshape(shape)
    return arr


def _serialize_mesh_local(mesh_local: Any) -> dict[str, Any]:
    vertices = np.asarray(getattr(mesh_local, 'vertices', np.zeros((0, 3))), dtype=np.float32)
    faces = np.asarray(getattr(mesh_local, 'faces', np.zeros((0, 3))), dtype=np.int64)
    if vertices.ndim != 2 or vertices.shape[0] <= 0 or faces.ndim != 2 or faces.shape[0] <= 0:
        raise ValueError('离线 ICP 资产序列化只支持带 vertices/faces 的 trimesh mesh。')
    out: dict[str, Any] = {
        'kind': 'trimesh_mesh_vertices_faces_v1',
        'vertices': vertices.tolist(),
        'faces': faces.tolist(),
    }
    try:
        vertex_colors = np.asarray(getattr(getattr(mesh_local, 'visual', None), 'vertex_colors', None))
        if vertex_colors.ndim == 2 and vertex_colors.shape[0] > 0:
            out['vertex_colors'] = vertex_colors.tolist()
    except Exception:
        pass
    try:
        face_colors = np.asarray(getattr(getattr(mesh_local, 'visual', None), 'face_colors', None))
        if face_colors.ndim == 2 and face_colors.shape[0] > 0:
            out['face_colors'] = face_colors.tolist()
    except Exception:
        pass
    return out


def _deserialize_mesh_local(payload: Mapping[str, Any] | None):
    if not payload:
        return None
    if str(payload.get('kind', '')) != 'trimesh_mesh_vertices_faces_v1':
        raise ValueError(f"不支持的离线 ICP mesh_local payload: {payload.get('kind')!r}")
    import trimesh

    vertices = np.asarray(payload.get('vertices', []), dtype=np.float32)
    faces = np.asarray(payload.get('faces', []), dtype=np.int64)
    if vertices.ndim != 2 or vertices.shape[0] <= 0 or faces.ndim != 2 or faces.shape[0] <= 0:
        raise ValueError('离线 ICP mesh_local payload vertices/faces 为空。')
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    vertex_colors = payload.get('vertex_colors', None)
    face_colors = payload.get('face_colors', None)
    if vertex_colors is not None:
        try:
            mesh.visual.vertex_colors = np.asarray(vertex_colors, dtype=np.uint8)
        except Exception:
            pass
    if face_colors is not None:
        try:
            mesh.visual.face_colors = np.asarray(face_colors, dtype=np.uint8)
        except Exception:
            pass
    return mesh


def _load_renderable_mesh_from_path(path: str):
    import trimesh

    loaded = trimesh.load(str(path), force='mesh', process=False)
    if hasattr(loaded, 'geometry'):
        meshes = [geom for geom in loaded.geometry.values() if getattr(geom, 'vertices', None) is not None]
        if meshes:
            loaded = trimesh.util.concatenate(meshes)
    vertices = np.asarray(getattr(loaded, 'vertices', np.zeros((0, 3))), dtype=np.float32)
    if vertices.ndim != 2 or vertices.shape[0] <= 0:
        raise ValueError(f'无法从 source_visual_path 恢复 renderable mesh: {path}')
    return loaded


@dataclass(frozen=True)
class RenderableRoleMeshAsset:
    """Renderable mesh asset kept alongside the sampled rigid point cloud."""

    mesh_name: str
    mesh_local: Any
    fallback_rgb: Optional[np.ndarray] = None
    source_visual_path: Optional[str] = None
    source_visual_local_from_mesh: Optional[np.ndarray] = None
    source_visual_scale: Optional[np.ndarray] = None
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self, *, include_mesh: bool = False) -> dict[str, Any]:
        # 离线 ICP 只承诺恢复 movingboal 当前 mesh asset 边界，不承载任务业务逻辑。
        return {
            'mesh_name': str(self.mesh_name),
            'mesh_local': _serialize_mesh_local(self.mesh_local) if include_mesh else None,
            'fallback_rgb': None if self.fallback_rgb is None else np.asarray(self.fallback_rgb, dtype=np.float32).reshape(3).tolist(),
            'source_visual_path': self.source_visual_path,
            'source_visual_local_from_mesh': None if self.source_visual_local_from_mesh is None else np.asarray(self.source_visual_local_from_mesh, dtype=np.float32).tolist(),
            'source_visual_scale': None if self.source_visual_scale is None else np.asarray(self.source_visual_scale, dtype=np.float32).reshape(3).tolist(),
            'meta': _jsonable_geometry_value(dict(self.meta or {})),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> 'RenderableRoleMeshAsset':
        source_visual_path = payload.get('source_visual_path', None)
        mesh_local = _deserialize_mesh_local(payload.get('mesh_local', None))
        if mesh_local is None and source_visual_path:
            mesh_local = _load_renderable_mesh_from_path(str(source_visual_path))
        if mesh_local is None:
            raise ValueError('离线 ICP renderable asset 缺少 mesh_local，且没有可读取的 source_visual_path。')
        return cls(
            mesh_name=str(payload.get('mesh_name', '')),
            mesh_local=mesh_local,
            fallback_rgb=_array_or_none(payload.get('fallback_rgb', None), shape=(3,)),
            source_visual_path=None if source_visual_path is None else str(source_visual_path),
            source_visual_local_from_mesh=_array_or_none(payload.get('source_visual_local_from_mesh', None), shape=(4, 4)),
            source_visual_scale=_array_or_none(payload.get('source_visual_scale', None), shape=(3,)),
            meta=dict(payload.get('meta', {}) or {}),
        )


@dataclass(frozen=True)
class RoleGeometryAsset:
    """Complete role geometry asset shared across an episode."""

    role: str
    point_cloud_local: np.ndarray
    anchor_frame_idx: int = 0
    local_from_anchor: Optional[np.ndarray] = None
    renderable_mesh: RenderableRoleMeshAsset | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self, *, include_point_cloud: bool = True, include_mesh: bool = False) -> dict[str, Any]:
        return {
            'role': str(self.role),
            'point_cloud_local': np.asarray(self.point_cloud_local, dtype=np.float32).tolist() if include_point_cloud else None,
            'anchor_frame_idx': int(self.anchor_frame_idx),
            'local_from_anchor': None if self.local_from_anchor is None else np.asarray(self.local_from_anchor, dtype=np.float32).tolist(),
            'renderable_mesh': None if self.renderable_mesh is None else self.renderable_mesh.to_dict(include_mesh=include_mesh),
            'meta': _jsonable_geometry_value(dict(self.meta or {})),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any], *, point_cloud_local: np.ndarray | None = None) -> 'RoleGeometryAsset':
        pcd = point_cloud_local if point_cloud_local is not None else payload.get('point_cloud_local', None)
        if pcd is None:
            raise ValueError('离线 ICP role asset 缺少 point_cloud_local。')
        renderable_payload = payload.get('renderable_mesh', None)
        return cls(
            role=str(payload.get('role', '')),
            point_cloud_local=_as_numpy_pcd(np.asarray(pcd, dtype=np.float32)),
            anchor_frame_idx=int(payload.get('anchor_frame_idx', 0) or 0),
            local_from_anchor=_array_or_none(payload.get('local_from_anchor', None), shape=(4, 4)),
            renderable_mesh=None if renderable_payload is None else RenderableRoleMeshAsset.from_dict(renderable_payload),
            meta=dict(payload.get('meta', {}) or {}),
        )


@dataclass(frozen=True)
class RoleGeometryEditSpec:
    """Edit-time spec describing how a role asset should evolve over time."""

    role: str
    frame_count: int
    stage_plan: Any = None
    edit_mode: str = 'static_world_pose'
    static_world_pose: Optional[np.ndarray] = None
    transform_schedule: Optional[np.ndarray] = None
    stage_scoped_transform_schedule: Optional[dict[str, np.ndarray]] = None
    allow_source_frame_geometry: bool = False
    attachment: Optional[str] = None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RoleGeometryEditRequest:
    """Full request for editing one role asset over an episode."""

    asset: RoleGeometryAsset
    spec: RoleGeometryEditSpec


@dataclass
class RoleGeometryEditReport:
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


@dataclass(frozen=True)
class RoleGeometryFrameState:
    """World-space geometry state for one role at one frame."""

    role: str
    frame_idx: int
    point_cloud_world: np.ndarray
    world_from_local: np.ndarray
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class RoleGeometryEditResult:
    role: str
    frame_states: list[RoleGeometryFrameState]
    report: RoleGeometryEditReport

    def world_point_clouds(self) -> list[np.ndarray]:
        return [state.point_cloud_world for state in self.frame_states]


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


def _identity_transform() -> np.ndarray:
    return np.eye(4, dtype=np.float32)


def _apply_transform_xyz(xyz: np.ndarray, transform: np.ndarray) -> np.ndarray:
    xyz = np.asarray(xyz, dtype=np.float64)
    ones = np.ones((xyz.shape[0], 1), dtype=np.float64)
    xyz_h = np.concatenate([xyz, ones], axis=1)
    return (xyz_h @ np.asarray(transform, dtype=np.float64).T)[:, :3]


def _transform_pcd(pcd: np.ndarray, transform: np.ndarray) -> np.ndarray:
    arr = _as_numpy_pcd(pcd)
    out = arr.copy()
    out[:, :3] = _apply_transform_xyz(arr[:, :3], transform).astype(np.float32)
    return out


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
    if schedule.shape != (int(frame_count), 4, 4):
        raise ValueError(
            f'transform_schedule shape 非法：{schedule.shape}，期望 (4,4) 或 ({frame_count},4,4)'
        )
    return schedule.astype(np.float32)


def _normalize_single_transform(transform: Optional[np.ndarray | Sequence[float]]) -> np.ndarray:
    if transform is None:
        return _identity_transform()
    arr = np.asarray(transform, dtype=np.float32)
    if arr.shape != (4, 4):
        raise ValueError(f'transform shape 非法：{arr.shape}，期望 (4,4)')
    return arr.astype(np.float32)


def _iter_stage_windows(stage_plan: Any) -> list[tuple[str, int, int]]:
    if stage_plan is None:
        return []
    windows: list[tuple[str, int, int]] = []
    for name in dir(stage_plan):
        if name.startswith('_'):
            continue
        value = getattr(stage_plan, name, None)
        if value is None:
            continue
        start = getattr(value, 'start', None)
        end = getattr(value, 'end', None)
        if start is None or end is None:
            continue
        try:
            start_i = int(start)
            end_i = int(end)
        except Exception:
            continue
        if end_i <= start_i:
            continue
        windows.append((str(name), start_i, end_i))
    windows.sort(key=lambda item: (item[1], item[2], item[0]))
    return windows


def _normalize_stage_scoped_transform_schedule(
    stage_scoped_transform_schedule: Optional[Mapping[str, np.ndarray | Sequence[np.ndarray]]],
    *,
    stage_plan: Any,
    frame_count: int,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    normalized_by_stage: dict[str, np.ndarray] = {}
    if stage_scoped_transform_schedule is None:
        schedule = np.repeat(_identity_transform()[None, ...], int(frame_count), axis=0)
        return normalized_by_stage, schedule

    windows = _iter_stage_windows(stage_plan)
    if not windows:
        raise ValueError('stage_scoped_transform_schedule 需要合法的 stage_plan。')

    schedule = np.repeat(_identity_transform()[None, ...], int(frame_count), axis=0)
    provided = {str(k): v for k, v in dict(stage_scoped_transform_schedule).items()}
    for stage_name, start, end in windows:
        stage_value = provided.get(stage_name, None)
        stage_len = int(end - start)
        if stage_value is None:
            stage_schedule = np.repeat(_identity_transform()[None, ...], stage_len, axis=0)
        else:
            stage_arr = np.asarray(stage_value, dtype=np.float32)
            if stage_arr.shape == (4, 4):
                stage_schedule = np.repeat(stage_arr[None, ...], stage_len, axis=0)
            elif stage_arr.shape == (stage_len, 4, 4):
                stage_schedule = stage_arr.astype(np.float32)
            else:
                raise ValueError(
                    f'stage_scoped_transform_schedule[{stage_name!r}] shape 非法：{stage_arr.shape}，'
                    f'期望 (4,4) 或 ({stage_len},4,4)'
                )
        normalized_by_stage[stage_name] = stage_schedule
        schedule[start:end] = stage_schedule
    return normalized_by_stage, schedule


def _resolve_edit_mode(
    *,
    edit_mode: str | None,
    static_world_pose: Optional[np.ndarray],
    transform_schedule: Optional[np.ndarray | Sequence[np.ndarray]],
    stage_scoped_transform_schedule: Optional[Mapping[str, np.ndarray | Sequence[np.ndarray]]],
) -> str:
    if edit_mode is not None:
        return str(edit_mode)
    if stage_scoped_transform_schedule is not None:
        return 'stage_scoped_transform_schedule'
    if transform_schedule is not None:
        return 'per_frame_transform_schedule'
    if static_world_pose is not None:
        return 'static_world_pose'
    return 'static_world_pose'


def _resolve_world_transform_schedule(spec: RoleGeometryEditSpec) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, Any]]:
    mode = str(spec.edit_mode)
    metrics: dict[str, Any] = {
        'edit_mode': mode,
    }
    if mode == 'static_world_pose':
        static_pose = _normalize_single_transform(spec.static_world_pose)
        schedule = np.repeat(static_pose[None, ...], int(spec.frame_count), axis=0)
        metrics['schedule_source'] = 'static_world_pose'
        metrics['used_identity_schedule'] = bool(np.allclose(static_pose, _identity_transform()))
        return schedule, {}, metrics

    if mode == 'per_frame_transform_schedule':
        schedule = _normalize_transform_schedule(spec.transform_schedule, frame_count=int(spec.frame_count))
        metrics['schedule_source'] = 'per_frame_transform_schedule'
        metrics['used_identity_schedule'] = bool(np.allclose(schedule, _identity_transform()[None, ...]))
        return schedule, {}, metrics

    if mode == 'stage_scoped_transform_schedule':
        stage_map, schedule = _normalize_stage_scoped_transform_schedule(
            spec.stage_scoped_transform_schedule,
            stage_plan=spec.stage_plan,
            frame_count=int(spec.frame_count),
        )
        metrics['schedule_source'] = 'stage_scoped_transform_schedule'
        metrics['stage_schedule_keys'] = sorted(stage_map.keys())
        metrics['used_identity_schedule'] = bool(np.allclose(schedule, _identity_transform()[None, ...]))
        return schedule, stage_map, metrics

    raise ValueError(f'不支持的 role geometry edit_mode: {mode}')


def build_role_geometry_asset(
    role: str,
    point_cloud_local: np.ndarray,
    *,
    anchor_frame_idx: int = 0,
    local_from_anchor: np.ndarray | None = None,
    renderable_mesh: RenderableRoleMeshAsset | None = None,
    meta: Optional[dict[str, Any]] = None,
) -> RoleGeometryAsset:
    return RoleGeometryAsset(
        role=str(role),
        point_cloud_local=_as_numpy_pcd(point_cloud_local),
        anchor_frame_idx=int(anchor_frame_idx),
        local_from_anchor=_identity_transform() if local_from_anchor is None else np.asarray(local_from_anchor, dtype=np.float32),
        renderable_mesh=renderable_mesh,
        meta=dict(meta or {}),
    )


def build_role_geometry_edit_request(
    asset: RoleGeometryAsset,
    *,
    frame_count: int,
    stage_plan: Any = None,
    edit_mode: str | None = None,
    static_world_pose: np.ndarray | Sequence[float] | None = None,
    transform_schedule: Optional[np.ndarray | Sequence[np.ndarray]] = None,
    stage_scoped_transform_schedule: Optional[Mapping[str, np.ndarray | Sequence[np.ndarray]]] = None,
    allow_source_frame_geometry: bool = False,
    attachment: str | None = None,
    meta: Optional[dict[str, Any]] = None,
) -> RoleGeometryEditRequest:
    resolved_edit_mode = _resolve_edit_mode(
        edit_mode=edit_mode,
        static_world_pose=static_world_pose,
        transform_schedule=transform_schedule,
        stage_scoped_transform_schedule=stage_scoped_transform_schedule,
    )
    spec = RoleGeometryEditSpec(
        role=str(asset.role),
        frame_count=int(frame_count),
        stage_plan=stage_plan,
        edit_mode=str(resolved_edit_mode),
        static_world_pose=_normalize_single_transform(static_world_pose) if static_world_pose is not None or resolved_edit_mode == 'static_world_pose' else None,
        transform_schedule=(
            _normalize_transform_schedule(transform_schedule, frame_count=int(frame_count))
            if transform_schedule is not None or resolved_edit_mode == 'per_frame_transform_schedule'
            else None
        ),
        stage_scoped_transform_schedule=(
            {
                str(k): np.asarray(v, dtype=np.float32)
                for k, v in dict(stage_scoped_transform_schedule or {}).items()
            }
            if stage_scoped_transform_schedule is not None or resolved_edit_mode == 'stage_scoped_transform_schedule'
            else None
        ),
        allow_source_frame_geometry=bool(allow_source_frame_geometry),
        attachment=None if attachment is None else str(attachment),
        meta=dict(meta or {}),
    )
    return RoleGeometryEditRequest(asset=asset, spec=spec)


class TemporalRoleEditor:
    """Minimal editor that materializes one world-space role state per frame."""

    def __init__(self, ctx=None):
        self.ctx = ctx

    def materialize_frame_state(
        self,
        asset: RoleGeometryAsset,
        *,
        frame_idx: int,
        world_from_local: np.ndarray,
        meta: Optional[dict[str, Any]] = None,
    ) -> RoleGeometryFrameState:
        return RoleGeometryFrameState(
            role=str(asset.role),
            frame_idx=int(frame_idx),
            point_cloud_world=_transform_pcd(asset.point_cloud_local, world_from_local),
            world_from_local=np.asarray(world_from_local, dtype=np.float32),
            meta=dict(meta or {}),
        )

    def edit(self, request: RoleGeometryEditRequest) -> RoleGeometryEditResult:
        asset = request.asset
        spec = request.spec
        schedule, stage_schedule_map, schedule_metrics = _resolve_world_transform_schedule(spec)

        frame_states = [
            self.materialize_frame_state(
                asset,
                frame_idx=frame_idx,
                world_from_local=schedule[frame_idx],
                meta={
                    'edit_mode': str(spec.edit_mode),
                    'attachment': spec.attachment,
                    'allow_source_frame_geometry': bool(spec.allow_source_frame_geometry),
                },
            )
            for frame_idx in range(int(spec.frame_count))
        ]

        report = RoleGeometryEditReport(
            success=True,
            stage='temporal_edit',
            reason='',
            metrics={
                'role': str(asset.role),
                'frame_count': int(spec.frame_count),
                'anchor_frame_idx': int(asset.anchor_frame_idx),
                'edit_mode': str(spec.edit_mode),
                'static_world_pose': None if spec.static_world_pose is None else np.asarray(spec.static_world_pose, dtype=np.float32).tolist(),
                'stage_schedule_keys': sorted(stage_schedule_map.keys()),
                'allow_source_frame_geometry': bool(spec.allow_source_frame_geometry),
                **schedule_metrics,
            },
        )
        return RoleGeometryEditResult(role=str(asset.role), frame_states=frame_states, report=report)


def edit_role_geometry_over_episode(ctx, request: RoleGeometryEditRequest) -> RoleGeometryEditResult:
    editor = TemporalRoleEditor(ctx)
    return editor.edit(request)


def merge_role_frame_parts(parts: Iterable[np.ndarray], *, reference: np.ndarray | None = None) -> np.ndarray:
    valid_parts = [part for part in parts if part is not None and getattr(part, 'size', 0) > 0]
    if valid_parts:
        return np.concatenate(valid_parts, axis=0)
    if reference is not None and getattr(reference, 'ndim', 0) == 2:
        return np.zeros((0, reference.shape[1]), dtype=reference.dtype)
    return np.zeros((0, 6), dtype=np.float32)


__all__ = [
    'TASK_DECLARED_GEOMETRY_ASSET_KIND',
    'TASK_DECLARED_GEOMETRY_ASSET_SCOPE',
    'TASK_DECLARED_GEOMETRY_ASSET_CONTRACT',
    'RenderableRoleMeshAsset',
    'RoleGeometryAsset',
    'RoleGeometryEditSpec',
    'RoleGeometryEditRequest',
    'RoleGeometryEditReport',
    'RoleGeometryFrameState',
    'RoleGeometryEditResult',
    'TemporalRoleEditor',
    'build_role_geometry_asset',
    'build_role_geometry_edit_request',
    'edit_role_geometry_over_episode',
    'merge_role_frame_parts',
]
