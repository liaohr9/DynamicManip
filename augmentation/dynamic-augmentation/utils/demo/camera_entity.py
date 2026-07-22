"""相机对象壳。

相机对象先不接管 renderer / replay / 真机驱动实现，只把相机身份、内外参、
观测入口和 scene request 收成稳定边界，避免 observation 逻辑继续穿透到 task
或 scene 主链里。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np


@dataclass(frozen=True)
class CameraAssetRef:
    camera_id: str
    name: str | None = None
    width: int | None = None
    height: int | None = None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CameraObservation:
    frame_idx: int | None = None
    color: np.ndarray | None = None
    depth: np.ndarray | None = None
    pointcloud_world: np.ndarray | None = None
    meta: dict[str, Any] = field(default_factory=dict)


class CameraDriver(Protocol):
    def intrinsics(self) -> dict[str, Any]:
        ...

    def extrinsics(self, *, frame_idx: int | None = None) -> dict[str, Any] | None:
        ...

    def observe(self, *, frame_idx: int | None = None) -> CameraObservation:
        ...

    def camera_view_info(self) -> dict[str, Any]:
        ...


class BaseCameraEntity(ABC):
    asset: CameraAssetRef

    @abstractmethod
    def camera_id(self) -> str:
        ...

    @abstractmethod
    def intrinsics(self) -> dict[str, Any]:
        ...

    @abstractmethod
    def extrinsics(self, *, frame_idx: int | None = None) -> dict[str, Any] | None:
        ...

    @abstractmethod
    def observe(self, *, frame_idx: int | None = None) -> CameraObservation:
        ...

    @abstractmethod
    def camera_view_info(self) -> dict[str, Any]:
        ...

    @abstractmethod
    def camera_scene_request(self, *, frame_idx: int | None = None) -> dict[str, Any]:
        ...


@dataclass
class ContextCameraDriver:
    """把 ctx 里的 source camera 参数包装成相机 driver。"""

    ctx: Any
    camera_name: str

    def camera_params(self, *, frame_idx: int | None = None):
        getter = getattr(self.ctx, '_get_camera_params', None)
        if not callable(getter):
            return None
        resolved_frame = 0 if frame_idx is None else int(frame_idx)
        params = getter(str(self.camera_name), int(resolved_frame))
        if params is None:
            return None
        intrinsic_cv, extrinsic_cv, width, height = params
        return (
            np.asarray(intrinsic_cv, dtype=np.float64),
            np.asarray(extrinsic_cv, dtype=np.float64),
            int(width),
            int(height),
        )

    def intrinsics(self) -> dict[str, Any]:
        params = self.camera_params(frame_idx=0)
        if params is None:
            return {}
        intrinsic_cv, _extrinsic_cv, width, height = params
        return {
            'intrinsic_cv': intrinsic_cv,
            'width': int(width),
            'height': int(height),
        }

    def extrinsics(self, *, frame_idx: int | None = None) -> dict[str, Any] | None:
        params = self.camera_params(frame_idx=frame_idx)
        if params is None:
            return None
        _intrinsic_cv, extrinsic_cv, _width, _height = params
        return {
            'extrinsic_cv': extrinsic_cv,
            'frame_idx': None if frame_idx is None else int(frame_idx),
        }

    def observe(self, *, frame_idx: int | None = None) -> CameraObservation:
        return CameraObservation(
            frame_idx=None if frame_idx is None else int(frame_idx),
            meta={
                'camera_id': str(self.camera_name),
                'source': 'context_camera_driver.empty_observation',
            },
        )

    def camera_view_info(self) -> dict[str, Any]:
        params = self.camera_params(frame_idx=0)
        source_entry = dict(getattr(self.ctx, '_source_camera', {}).get(str(self.camera_name), {}) or {})
        if params is None:
            return {
                'camera_id': str(self.camera_name),
                'name': str(self.camera_name),
                'width': source_entry.get('width', None),
                'height': source_entry.get('height', None),
                'intrinsics': {},
                'extrinsics': None,
                'meta': {
                    'source': 'context_camera_driver.missing_camera_params',
                },
            }
        intrinsic_cv, extrinsic_cv, width, height = params
        return {
            'camera_id': str(self.camera_name),
            'name': str(self.camera_name),
            'width': int(width),
            'height': int(height),
            'intrinsics': {
                'intrinsic_cv': intrinsic_cv,
            },
            'extrinsics': {
                'extrinsic_cv': extrinsic_cv,
            },
            'meta': {
                'source': 'context_camera_driver',
            },
        }


def build_context_camera_entities(ctx) -> list['CameraDriverBackedEntity']:
    cameras: list[CameraDriverBackedEntity] = []
    source_camera = dict(getattr(ctx, '_source_camera', {}) or {})
    for camera_name, entry in source_camera.items():
        camera_id = str(camera_name or '').strip()
        if camera_id == '':
            continue
        camera_entry = dict(entry or {})
        cameras.append(
            CameraDriverBackedEntity(
                asset=CameraAssetRef(
                    camera_id=camera_id,
                    name=camera_id,
                    width=None if camera_entry.get('width', None) is None else int(camera_entry.get('width')),
                    height=None if camera_entry.get('height', None) is None else int(camera_entry.get('height')),
                    meta={
                        'source': 'camera_entity.context_camera_registry',
                    },
                ),
                driver=ContextCameraDriver(
                    ctx=ctx,
                    camera_name=camera_id,
                ),
            )
        )
    return cameras


def active_context_camera_request(ctx, *, frame_idx: int) -> dict[str, Any] | None:
    camera_requests = [
        camera.camera_scene_request(frame_idx=int(frame_idx))
        for camera in build_context_camera_entities(ctx)
    ]
    if not camera_requests:
        return None
    visibility_camera = str(getattr(ctx, 'visibility_camera', '') or '')
    if visibility_camera:
        for request in camera_requests:
            if str(request.get('camera_id', '') or '') == visibility_camera:
                return dict(request)
        return None
    return dict(camera_requests[0])


def build_context_camera_request_summary(ctx, *, frame_idx: int) -> dict[str, Any]:
    cameras = build_context_camera_entities(ctx)
    camera_requests = [
        camera.camera_scene_request(frame_idx=int(frame_idx))
        for camera in cameras
    ]
    visibility_camera = str(getattr(ctx, 'visibility_camera', '') or '')
    active_camera_request = active_context_camera_request(ctx, frame_idx=int(frame_idx))
    requested_camera_ids = [
        str(request.get('camera_id'))
        for request in camera_requests
        if request.get('camera_id', None) is not None
    ]
    registered_camera_ids = [str(camera.camera_id()) for camera in cameras]
    return {
        'count': int(len(camera_requests)),
        'frame_idx': int(frame_idx),
        'registered_camera_count': int(len(cameras)),
        'registered_camera_ids': registered_camera_ids,
        'camera_ids': requested_camera_ids,
        'visibility_camera': visibility_camera,
        'visibility_camera_registered': bool(visibility_camera and visibility_camera in set(registered_camera_ids)),
        'active_camera_id': '' if active_camera_request is None else str(active_camera_request.get('camera_id', '') or ''),
        'active_camera_request_found': bool(active_camera_request is not None),
    }


@dataclass
class CameraDriverBackedEntity(BaseCameraEntity):
    """由现有相机 driver / ctx 包出的最小相机实体。"""

    asset: CameraAssetRef
    driver: CameraDriver | None = None
    intrinsic_data: dict[str, Any] = field(default_factory=dict)
    extrinsic_data: dict[str, Any] | None = None

    def camera_id(self) -> str:
        return str(self.asset.camera_id)

    def intrinsics(self) -> dict[str, Any]:
        if self.driver is not None:
            return dict(self.driver.intrinsics())
        return dict(self.intrinsic_data)

    def extrinsics(self, *, frame_idx: int | None = None) -> dict[str, Any] | None:
        if self.driver is not None:
            return self.driver.extrinsics(frame_idx=frame_idx)
        return None if self.extrinsic_data is None else dict(self.extrinsic_data)

    def observe(self, *, frame_idx: int | None = None) -> CameraObservation:
        if self.driver is not None:
            return self.driver.observe(frame_idx=frame_idx)
        return CameraObservation(
            frame_idx=None if frame_idx is None else int(frame_idx),
            meta={
                'camera_id': self.camera_id(),
                'source': 'camera_driver_backed_entity.empty_observation',
            },
        )

    def camera_view_info(self) -> dict[str, Any]:
        if self.driver is not None:
            return dict(self.driver.camera_view_info())
        return {
            'camera_id': self.camera_id(),
            'name': self.asset.name,
            'width': self.asset.width,
            'height': self.asset.height,
            'intrinsics': self.intrinsics(),
            'extrinsics': self.extrinsics(frame_idx=None),
            'meta': dict(self.asset.meta),
        }

    def camera_scene_request(self, *, frame_idx: int | None = None) -> dict[str, Any]:
        resolved_frame = None if frame_idx is None else int(frame_idx)
        return {
            'camera_id': self.camera_id(),
            'asset': self.asset,
            'frame_idx': resolved_frame,
            'intrinsics': self.intrinsics(),
            'extrinsics': self.extrinsics(frame_idx=resolved_frame),
            'view_info': self.camera_view_info(),
        }


__all__ = [
    'BaseCameraEntity',
    'CameraAssetRef',
    'CameraDriver',
    'CameraDriverBackedEntity',
    'CameraObservation',
    'ContextCameraDriver',
]
