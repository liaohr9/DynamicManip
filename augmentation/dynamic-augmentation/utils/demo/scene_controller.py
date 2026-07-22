"""场景控制器最小壳实现。

当前先做一层非常薄的 request 聚合器：
- 不取代 scene_edit.py
- 不直接重写 stage_scene_runtime.py
- 先把 add_object/add_robot/add_camera/build/render_observation 这些显式入口立起来

这样后续可以逐步把 scene 门卫职责从大函数里迁进来。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional, Protocol, Sequence

import numpy as np

from . import scene_edit, stage_scene_runtime
from .camera_entity import BaseCameraEntity
from .object_entity import BaseObjectEntity
from .role_scene_runtime import StageRoleBundle


class BaseSceneController(ABC):
    @abstractmethod
    def add_object(self, obj: BaseObjectEntity) -> None:
        ...

    @abstractmethod
    def add_robot(self, robot: Any) -> None:
        ...

    @abstractmethod
    def add_camera(self, camera: BaseCameraEntity) -> None:
        ...

    @abstractmethod
    def object_requests(self, *, frame_idx: int) -> list[dict[str, Any]]:
        ...

    @abstractmethod
    def robot_requests(self, *, frame_idx: int) -> list[dict[str, Any]]:
        ...

    @abstractmethod
    def camera_requests(self, *, frame_idx: int) -> list[dict[str, Any]]:
        ...

    @abstractmethod
    def build(self) -> None:
        ...

    @abstractmethod
    def render_observation(self) -> dict[str, Any]:
        ...


class SceneAssetValidator(Protocol):
    def validate_object_request(self, request: dict[str, Any]) -> None:
        ...

    def validate_robot_request(self, request: dict[str, Any]) -> None:
        ...

    def validate_camera_registration(self, camera: BaseCameraEntity) -> None:
        ...

    def validate_camera_request(self, request: dict[str, Any]) -> None:
        ...


@dataclass
class DefaultSceneAssetValidator:
    """当前最小场景门卫校验器。

    第一阶段只拦最关键的 request 结构错误，避免 task 主链继续把非法对象/机械臂
    请求悄悄传进 scene compose。后续再逐步补 mesh / color / visual path 等更强约束。
    """

    def validate_object_request(self, request: dict[str, Any]) -> None:
        object_id = str(request.get('object_id', '') or '').strip()
        if not object_id:
            raise ValueError('scene object request 缺少 object_id。')
        if request.get('asset', None) is None:
            raise ValueError(f'scene object request 缺少 asset: object_id={object_id}')
        role_state = request.get('role_state', None)
        if role_state is None or not str(getattr(role_state, 'role', '') or '').strip():
            raise ValueError(f'scene object request 缺少 role_state.role: object_id={object_id}')
        pose_state = request.get('pose_state', None)
        if pose_state is None:
            raise ValueError(f'scene object request 缺少 pose_state: object_id={object_id}')
        world_pose = np.asarray(getattr(pose_state, 'world_pose', None), dtype=np.float32)
        if world_pose.shape != (4, 4):
            raise ValueError(f'scene object request 的 pose_state.world_pose 非 4x4: object_id={object_id} shape={world_pose.shape}')
        center_world_xyz = np.asarray(getattr(pose_state, 'center_world_xyz', None), dtype=np.float32).reshape(-1)
        if center_world_xyz.shape != (3,):
            raise ValueError(f'scene object request 的 pose_state.center_world_xyz 非 3 维: object_id={object_id} shape={center_world_xyz.shape}')

    def validate_robot_request(self, request: dict[str, Any]) -> None:
        if not isinstance(request, dict):
            raise ValueError('scene robot request 必须是 dict。')
        if request.get('asset', None) is None:
            raise ValueError('scene robot request 缺少 asset。')
        state = request.get('state', None)
        if state is None:
            raise ValueError('scene robot request 缺少 state。')
        frame_idx = request.get('frame_idx', None)
        if frame_idx is None:
            raise ValueError('scene robot request 缺少 frame_idx。')
        try:
            int(frame_idx)
        except Exception as exc:
            raise ValueError(f'scene robot request 的 frame_idx 非法: {frame_idx!r}') from exc
        articulated_asset = request.get('articulated_asset', None)
        if articulated_asset is None:
            raise ValueError('scene robot request 缺少 articulated_asset。')
        runtime_meta = request.get('runtime_meta', None)
        if runtime_meta is not None and not isinstance(runtime_meta, dict):
            raise ValueError('scene robot request 的 runtime_meta 必须是 dict 或 None。')

    def validate_camera_registration(self, camera: BaseCameraEntity) -> None:
        if camera is None:
            raise ValueError('scene camera registration 不能为空。')
        camera_id_getter = getattr(camera, 'camera_id', None)
        if not callable(camera_id_getter):
            raise ValueError('scene camera registration 需要 BaseCameraEntity.camera_id。')
        camera_id = str(camera_id_getter() or '').strip()
        if not camera_id:
            raise ValueError('scene camera registration 缺少 camera_id。')

    def validate_camera_request(self, request: dict[str, Any]) -> None:
        if not isinstance(request, dict):
            raise ValueError('scene camera request 必须是 dict。')
        camera_id = str(request.get('camera_id', '') or '').strip()
        if not camera_id:
            raise ValueError('scene camera request 缺少 camera_id。')
        if request.get('asset', None) is None:
            raise ValueError(f'scene camera request 缺少 asset: camera_id={camera_id}')
        if not isinstance(request.get('intrinsics', None), dict):
            raise ValueError(f'scene camera request 缺少 intrinsics: camera_id={camera_id}')


@dataclass
class SceneComposeContext:
    ctx: Any
    route2_output_contract_enabled: bool = False
    route2_geometry_state_camera_requests: dict[int, scene_edit.GeometryStateCameraFinalObservationRequest] = field(default_factory=dict)
    route2_source_frame_idx_getter: Callable[[int], int] | None = None
    rigid_geometry_assets_by_state_id: dict[int, Any] = field(default_factory=dict)
    rigid_geometry_assets_by_role: dict[str, Any] = field(default_factory=dict)
    articulated_asset: Any = None
    async_scene_spec: stage_scene_runtime.AsynchronousSceneEditSpec | None = None
    robot_cleanup_radius: float = 0.0
    identity_local_from_link: np.ndarray = field(default_factory=lambda: np.eye(4, dtype=np.float32))
    articulated_link_local_inverse_cache: dict[int, tuple[dict[str, np.ndarray], bool]] = field(default_factory=dict)


@dataclass
class SceneEditController(BaseSceneController):
    """当前最小场景控制器。

    这里先只承担“注册对象 request + 暴露统一入口”的职责，
    后续再逐步把合法性校验和装配顺序正式收进来。
    """

    objects: list[BaseObjectEntity] = field(default_factory=list)
    robots: list[Any] = field(default_factory=list)
    cameras: list[BaseCameraEntity] = field(default_factory=list)
    built: bool = False
    compose_ctx: SceneComposeContext | None = None
    validator: SceneAssetValidator = field(default_factory=DefaultSceneAssetValidator)
    build_order: list[str] = field(default_factory=list)

    def add_object(self, obj: BaseObjectEntity) -> None:
        if self.built:
            raise RuntimeError('SceneEditController build 后不允许继续 add_object。')
        self.objects.append(obj)
        self.build_order.append(f"object:{getattr(obj, 'object_id', getattr(getattr(obj, 'asset', None), 'name', 'unknown'))}")

    def add_robot(self, robot: Any) -> None:
        if self.built:
            raise RuntimeError('SceneEditController build 后不允许继续 add_robot。')
        self.robots.append(robot)
        self.build_order.append(f"robot:{type(robot).__name__}")

    def add_camera(self, camera: BaseCameraEntity) -> None:
        if self.built:
            raise RuntimeError('SceneEditController build 后不允许继续 add_camera。')
        self.validator.validate_camera_registration(camera)
        self.cameras.append(camera)
        self.build_order.append(f"camera:{camera.camera_id()}")

    def build(self) -> None:
        if self.built:
            raise RuntimeError('SceneEditController 不允许重复 build。')
        if any(item == 'build' for item in self.build_order):
            raise RuntimeError('SceneEditController 的 build_order 已含 build 标记，装配顺序异常。')
        self.object_requests(frame_idx=0)
        self.validate_robot_requests()
        self.camera_requests(frame_idx=0)
        self.built = True
        self.build_order.append('build')

    def bind_compose_context(self, compose_ctx: SceneComposeContext) -> None:
        self.compose_ctx = compose_ctx

    def object_requests(self, *, frame_idx: int) -> list[dict[str, Any]]:
        requests = [obj.scene_request(frame_idx=frame_idx) for obj in self.objects]
        for request in requests:
            self.validator.validate_object_request(request)
        return requests

    def robot_requests(self, *, frame_idx: int) -> list[dict[str, Any]]:
        requests = []
        for robot in self.robots:
            request_builder = getattr(robot, 'articulated_scene_request', None)
            if callable(request_builder):
                request = request_builder(frame_idx=frame_idx)
                runtime_meta = dict(request.get('runtime_meta', {}) or {}) if isinstance(request, dict) else {}
                if (
                    isinstance(request, dict)
                    and request.get('articulated_asset', None) is None
                    and not bool(runtime_meta.get('enabled', False))
                    and not bool(runtime_meta.get('frozen', False))
                ):
                    # Pure Edit 等源观测点云路径会注册机械臂实体用于元数据/IK，
                    # 但不创建 articulated scene asset；这种占位请求不应进入场景装配。
                    continue
                self.validator.validate_robot_request(request)
                requests.append(request)
        return requests

    def camera_requests(self, *, frame_idx: int) -> list[dict[str, Any]]:
        requests = []
        for camera in self.cameras:
            request_builder = getattr(camera, 'camera_scene_request', None)
            if callable(request_builder):
                request = request_builder(frame_idx=frame_idx)
                self.validator.validate_camera_request(request)
                requests.append(request)
        return requests

    def build_camera_request_summary(self, *, frame_idx: int) -> dict[str, Any]:
        camera_requests = self.camera_requests(frame_idx=frame_idx)
        visibility_camera = ''
        if self.compose_ctx is not None:
            visibility_camera = str(getattr(self.compose_ctx.ctx, 'visibility_camera', '') or '')
        registered_camera_ids = [str(camera.camera_id()) for camera in self.cameras]
        requested_camera_ids = [
            str(request.get('camera_id'))
            for request in camera_requests
            if request.get('camera_id', None) is not None
        ]
        active_camera_request = None
        if visibility_camera:
            for request in camera_requests:
                if str(request.get('camera_id', '') or '') == visibility_camera:
                    active_camera_request = request
                    break
        elif camera_requests:
            active_camera_request = camera_requests[0]
        active_camera_id = '' if active_camera_request is None else str(active_camera_request.get('camera_id', '') or '')
        return {
            'count': int(len(camera_requests)),
            'frame_idx': int(frame_idx),
            'registered_camera_count': int(len(self.cameras)),
            'registered_camera_ids': registered_camera_ids,
            'camera_ids': requested_camera_ids,
            'visibility_camera': visibility_camera,
            'visibility_camera_registered': bool(visibility_camera and visibility_camera in set(registered_camera_ids)),
            'active_camera_id': active_camera_id,
            'active_camera_request_found': bool(active_camera_request is not None),
        }

    def active_camera_request(self, *, frame_idx: int) -> dict[str, Any] | None:
        camera_requests = self.camera_requests(frame_idx=frame_idx)
        if not camera_requests:
            return None
        visibility_camera = ''
        if self.compose_ctx is not None:
            visibility_camera = str(getattr(self.compose_ctx.ctx, 'visibility_camera', '') or '')
        if visibility_camera:
            for request in camera_requests:
                if str(request.get('camera_id', '') or '') == visibility_camera:
                    return dict(request)
            return None
        return dict(camera_requests[0])

    def build_robot_request_summary(self, *, frame_idx: int) -> dict[str, Any]:
        robot_requests = self.robot_requests(frame_idx=frame_idx)
        arm_slots = []
        registered_robot_ids = []
        for request in robot_requests:
            runtime_meta = dict(request.get('runtime_meta', {}) or {})
            articulated_frame_state = request.get('articulated_frame_state', None)
            robot_id = str(request.get('robot_id', '') or '')
            registered_robot_ids.append(robot_id)
            arm_slots.append({
                'robot_id': robot_id,
                'arm': str(runtime_meta.get('arm_side', robot_id) or ''),
                'arm_label': str(runtime_meta.get('arm_label', '') or ''),
                'enabled': bool(runtime_meta.get('enabled', False)),
                'frozen': bool(runtime_meta.get('frozen', False)),
                'entity_initialized': bool(request.get('asset', None) is not None),
                'request_visible': True,
                'articulated_frame_state_available': bool(articulated_frame_state is not None),
            })
        return {
            'frame_idx': int(frame_idx),
            'registered_robot_count': int(len(self.robots)),
            'request_visible_count': int(len(robot_requests)),
            'registered_robot_ids': [str(item) for item in registered_robot_ids],
            'runtime_enabled_count': int(sum(1 for slot in arm_slots if bool(slot.get('enabled', False)))),
            'frozen_count': int(sum(1 for slot in arm_slots if bool(slot.get('frozen', False)))),
            'request_visible': bool(len(robot_requests) > 0),
            'arm_slots': arm_slots,
        }

    def resolved_robot_scene_inputs(
        self,
        *,
        frame_idx: int,
        frozen_only: bool = False,
    ) -> tuple[list[Any], list[scene_edit.ArticulatedGeometryStateObservationInput], list[dict[str, Any]]]:
        frame_states = []
        articulated_inputs = []
        arm_slots = []
        for request in self.robot_requests(frame_idx=frame_idx):
            state = request.get('state', None)
            if state is None:
                continue
            request_runtime_meta = dict(request.get('runtime_meta', {}) or {})
            if frozen_only and (not bool(request_runtime_meta.get('frozen', False))):
                continue
            arm_side = str(request_runtime_meta.get('arm_side', request.get('robot_id', '')) or '')
            articulated_frame_state = request.get('articulated_frame_state', None)
            if articulated_frame_state is None:
                continue
            request_frame_states = [articulated_frame_state]
            frame_states.extend(request_frame_states)
            request_inputs = list(self.build_articulated_geometry_state_inputs(
                request_frame_states,
                asset=request.get('articulated_asset', None),
            ))
            articulated_inputs.extend(request_inputs)
            arm_slots.append({
                'arm': arm_side,
                'arm_label': str(request_runtime_meta.get('arm_label', '') or ''),
                'frame_state_count': int(len(request_inputs)),
                'robot_id': str(request.get('robot_id', '') or ''),
                'runtime_enabled': bool(request_runtime_meta.get('enabled', False)),
                'frozen': bool(request_runtime_meta.get('frozen', False)),
            })
        return frame_states, articulated_inputs, arm_slots

    def _get_articulated_link_local_inverse_by_name(self, asset):
        if self.compose_ctx is None or asset is None:
            return {}, False
        asset_key = int(id(asset))
        cached = self.compose_ctx.articulated_link_local_inverse_cache.get(asset_key, None)
        if cached is not None:
            return cached
        asset_links = tuple(getattr(asset, 'links', ()) or ())
        link_local_inverse_by_name = {}
        for link in asset_links:
            link_name = str(link.link_name)
            local_from_link = np.asarray(link.local_from_link, dtype=np.float32)
            try:
                link_local_inverse_by_name[link_name] = np.asarray(np.linalg.inv(local_from_link), dtype=np.float32)
            except Exception:
                continue
        cached = (link_local_inverse_by_name, bool(asset_links))
        self.compose_ctx.articulated_link_local_inverse_cache[asset_key] = cached
        return cached

    def build_rigid_geometry_state_inputs(self, frame_states) -> tuple[scene_edit.RigidGeometryStateObservationInput, ...]:
        if self.compose_ctx is None:
            raise ValueError('SceneEditController 尚未绑定 compose context。')
        inputs = []
        for state in tuple(frame_states or ()):
            asset = self.compose_ctx.rigid_geometry_assets_by_state_id.get(id(state), None)
            role_name = str(getattr(state, 'role', '') or '')
            if asset is None:
                asset = self.compose_ctx.rigid_geometry_assets_by_role.get(role_name, None)
            if asset is None:
                known_roles = sorted(str(k) for k in self.compose_ctx.rigid_geometry_assets_by_role.keys())
                raise RuntimeError(
                    'route2 rigid geometry/state input 缺少 asset 映射: '
                    f"role={getattr(state, 'role', None)!r} frame_idx={getattr(state, 'frame_idx', None)!r} "
                    f"state_id={id(state)} known_roles={known_roles}"
                )
            inputs.append(
                scene_edit.RigidGeometryStateObservationInput(
                    asset=asset,
                    world_from_local=np.asarray(state.world_from_local, dtype=np.float32),
                    meta=dict(getattr(state, 'meta', {}) or {}),
                )
            )
        return tuple(inputs)

    def build_articulated_geometry_state_inputs(
        self,
        frame_states,
        *,
        asset: Any | None = None,
    ) -> tuple[scene_edit.ArticulatedGeometryStateObservationInput, ...]:
        if self.compose_ctx is None:
            raise ValueError('SceneEditController 尚未绑定 compose context。')
        resolved_asset = self.compose_ctx.articulated_asset if asset is None else asset
        if resolved_asset is None and tuple(frame_states or ()):
            raise RuntimeError('route2 articulated geometry/state input 缺少 asset。')
        inputs = []
        link_local_inverse_by_name, asset_has_links = self._get_articulated_link_local_inverse_by_name(resolved_asset)
        for state in tuple(frame_states or ()):
            link_world_from_local = {}
            for link_state in tuple(getattr(state, 'link_states', ()) or ()):
                link_name = str(link_state.link_name)
                effective_transform = np.asarray(link_state.world_from_link, dtype=np.float32)
                local_from_link_inverse = link_local_inverse_by_name.get(link_name, self.compose_ctx.identity_local_from_link)
                try:
                    link_world_from_local[link_name] = np.asarray(
                        effective_transform @ local_from_link_inverse,
                        dtype=np.float32,
                    )
                except Exception:
                    link_world_from_local[link_name] = effective_transform
            if not link_world_from_local and asset_has_links:
                raise RuntimeError(
                    'route2 articulated geometry/state input 缺少 link transforms: '
                    f"role={getattr(state, 'role', None)!r} frame_idx={getattr(state, 'frame_idx', None)!r}"
                )
            inputs.append(
                scene_edit.ArticulatedGeometryStateObservationInput(
                    asset=resolved_asset,
                    link_world_from_local=link_world_from_local,
                    base_world_pose=None if getattr(state, 'base_world_pose', None) is None else np.asarray(state.base_world_pose, dtype=np.float32),
                    meta=dict(getattr(state, 'meta', {}) or {}),
                )
            )
        return tuple(inputs)

    def store_route2_geometry_state_camera_request(
        self,
        frame_idx: int,
        *,
        stage_name: str,
        source_kind: str,
        rigid_geometry_states=(),
        articulated_geometry_states=(),
        source_observation_scene: np.ndarray | None = None,
        supplemental_pointcloud_parts: Sequence[np.ndarray] | None = None,
        meta: dict[str, Any] | None = None,
    ) -> None:
        if self.compose_ctx is None or (not bool(self.compose_ctx.route2_output_contract_enabled)):
            return
        if self.compose_ctx.route2_source_frame_idx_getter is None:
            raise ValueError('SceneEditController 缺少 route2 source_frame_idx getter。')
        supplemental_parts = tuple(
            np.asarray(part, dtype=np.float32)
            for part in list(supplemental_pointcloud_parts or ())
            if part is not None and getattr(part, 'size', 0) > 0
        )
        self.compose_ctx.route2_geometry_state_camera_requests[int(frame_idx)] = scene_edit.GeometryStateCameraFinalObservationRequest(
            rigid_geometry_states=tuple(rigid_geometry_states or ()),
            articulated_geometry_states=tuple(articulated_geometry_states or ()),
            source_observation_scene=(None if source_observation_scene is None else np.asarray(source_observation_scene, dtype=np.float32)),
            supplemental_pointcloud_parts=supplemental_parts,
            source_frame_idx=int(self.compose_ctx.route2_source_frame_idx_getter(int(frame_idx))),
            source_kind=str(source_kind),
            camera_request=self.active_camera_request(frame_idx=int(frame_idx)),
            meta={
                'stage_name': str(stage_name),
                'output_frame_idx': int(frame_idx),
                'camera_request_summary': dict(self.build_camera_request_summary(frame_idx=int(frame_idx))),
                **dict(meta or {}),
            },
        )

    def store_geometry_state_request(
        self,
        frame_idx: int,
        *,
        stage_name: str,
        source_kind: str,
        rigid_frame_states: Sequence[Any] | None = None,
        articulated_frame_states: Sequence[Any] | None = None,
        articulated_asset: Any | None = None,
        rigid_geometry_states: Sequence[scene_edit.RigidGeometryStateObservationInput] | None = None,
        articulated_geometry_states: Sequence[scene_edit.ArticulatedGeometryStateObservationInput] | None = None,
        source_observation_scene: np.ndarray | None = None,
        supplemental_pointcloud_parts: Sequence[np.ndarray] | None = None,
        meta: dict[str, Any] | None = None,
    ) -> None:
        resolved_rigid_inputs = (
            tuple(rigid_geometry_states or ())
            if rigid_geometry_states is not None
            else self.build_rigid_geometry_state_inputs(rigid_frame_states)
        )
        resolved_articulated_inputs = (
            tuple(articulated_geometry_states or ())
            if articulated_geometry_states is not None
            else self.build_articulated_geometry_state_inputs(articulated_frame_states, asset=articulated_asset)
        )
        self.store_route2_geometry_state_camera_request(
            frame_idx,
            stage_name=stage_name,
            source_kind=source_kind,
            rigid_geometry_states=resolved_rigid_inputs,
            articulated_geometry_states=resolved_articulated_inputs,
            source_observation_scene=source_observation_scene,
            supplemental_pointcloud_parts=supplemental_pointcloud_parts,
            meta=meta,
        )

    def compose_stage_scene_with_runtime(
        self,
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
        route2_supplemental_pointcloud_parts: Sequence[np.ndarray] | None = None,
        route2_articulated_geometry_states=None,
        route2_source_kind: str | None = None,
    ):
        if self.compose_ctx is None:
            raise ValueError('SceneEditController 尚未绑定 compose context。')
        compose_fn = stage_scene_runtime.compose_async_stage_scene if use_async_runtime else stage_scene_runtime.compose_stage_scene
        compose_kwargs = dict(
            articulated_role_states=robot_states,
            rigid_role_states=stage_bundle.rigid_role_states,
            frame_idx=frame_idx,
            role_removal_bboxes=stage_bundle.role_removal_bboxes,
            extra_movable_bbox=stage_bundle.extra_movable_bbox,
            extra_parts=extra_parts,
            source_removal_reference_point_clouds=[state.merged_point_cloud_world for state in robot_states],
            source_removal_radius=float(self.compose_ctx.robot_cleanup_radius),
            debug_hook=debug_hook,
            base_scene_builder=base_scene_builder,
        )
        if bool(self.compose_ctx.route2_output_contract_enabled):
            scene = None
        elif use_async_runtime:
            if self.compose_ctx.async_scene_spec is None:
                raise ValueError('SceneEditController 缺少 async_scene_spec，但请求了异步 scene compose。')
            scene = compose_fn(
                self.compose_ctx.ctx,
                source_pcd,
                async_spec=self.compose_ctx.async_scene_spec,
                default_movable_translation=stage_translation,
                **compose_kwargs,
            )
        else:
            scene = compose_fn(
                self.compose_ctx.ctx,
                source_pcd,
                movable_translation=stage_translation,
                **compose_kwargs,
            )
        if bool(self.compose_ctx.route2_output_contract_enabled):
            articulated_geometry_inputs = (
                tuple(route2_articulated_geometry_states or ())
                if route2_articulated_geometry_states is not None
                else self.build_articulated_geometry_state_inputs(robot_states)
            )
            self.store_route2_geometry_state_camera_request(
                frame_idx,
                stage_name=str(stage_name),
                source_kind=str(route2_source_kind or 'stage_geometry_state_camera_components'),
                rigid_geometry_states=self.build_rigid_geometry_state_inputs(stage_bundle.rigid_role_states),
                articulated_geometry_states=articulated_geometry_inputs,
                source_observation_scene=route2_source_observation_scene,
                supplemental_pointcloud_parts=route2_supplemental_pointcloud_parts,
                meta={
                    'stage_bundle_role_count': int(len(stage_bundle.rigid_role_states)),
                    'robot_frame_state_count': int(len(robot_states)),
                    'role_removal_bbox_count': int(len(stage_bundle.role_removal_bboxes)),
                    'extra_movable_bbox_active': bool(stage_bundle.extra_movable_bbox is not None),
                    'route2_excludes_source_remainder': True,
                    **dict(route2_meta or {}),
                },
            )
        return scene

    def route2_output_scene(self, scene: np.ndarray | None, *, reference: np.ndarray | None = None) -> np.ndarray:
        if self.compose_ctx is None or (not bool(self.compose_ctx.route2_output_contract_enabled)):
            return scene_edit.concat_point_cloud_parts([scene], reference=reference)
        return scene_edit.concat_point_cloud_parts([], reference=reference if reference is not None else scene)

    def consume_route2_geometry_state_camera_request(
        self,
        frame_idx: int,
    ) -> scene_edit.GeometryStateCameraFinalObservationRequest | None:
        if self.compose_ctx is None:
            raise ValueError('SceneEditController 尚未绑定 compose context。')
        return self.compose_ctx.route2_geometry_state_camera_requests.pop(int(frame_idx), None)

    def finalize_output_pointcloud(
        self,
        frame_idx: int,
        scene: np.ndarray,
        *,
        output_contract: str,
        target_n: int,
        canonical_sampling_mode: str,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if self.compose_ctx is None:
            raise ValueError('SceneEditController 尚未绑定 compose context。')
        geometry_state_camera_request = None
        if bool(self.compose_ctx.route2_output_contract_enabled):
            geometry_state_camera_request = self.consume_route2_geometry_state_camera_request(frame_idx)
            if geometry_state_camera_request is None:
                raise RuntimeError(f'route2 geometry/state camera request 缺失: frame_idx={int(frame_idx)} contract={output_contract}')
        finalized, metrics = scene_edit.finalize_output_pointcloud(
            self.compose_ctx.ctx,
            np.asarray(scene),
            int(frame_idx),
            output_contract=str(output_contract),
            target_n=int(target_n),
            canonical_sampling_mode=str(canonical_sampling_mode),
            geometry_state_camera_request=geometry_state_camera_request,
        )
        metrics.setdefault('camera_request_summary', self.build_camera_request_summary(frame_idx=int(frame_idx)))
        return finalized, metrics

    def finalize_component_scene(
        self,
        frame_idx: int,
        *,
        stage_name: str,
        source_kind: str,
        scene: np.ndarray | None,
        reference: np.ndarray | None = None,
        rigid_frame_states: Sequence[Any] | None = None,
        articulated_frame_states: Sequence[Any] | None = None,
        articulated_asset: Any | None = None,
        rigid_geometry_states: Sequence[scene_edit.RigidGeometryStateObservationInput] | None = None,
        articulated_geometry_states: Sequence[scene_edit.ArticulatedGeometryStateObservationInput] | None = None,
        source_observation_scene: np.ndarray | None = None,
        supplemental_pointcloud_parts: Sequence[np.ndarray] | None = None,
        meta: dict[str, Any] | None = None,
    ) -> np.ndarray:
        if self.compose_ctx is not None and bool(self.compose_ctx.route2_output_contract_enabled):
            self.store_geometry_state_request(
                frame_idx,
                stage_name=stage_name,
                source_kind=source_kind,
                rigid_frame_states=rigid_frame_states,
                articulated_frame_states=articulated_frame_states,
                articulated_asset=articulated_asset,
                rigid_geometry_states=rigid_geometry_states,
                articulated_geometry_states=articulated_geometry_states,
                source_observation_scene=source_observation_scene,
                supplemental_pointcloud_parts=supplemental_pointcloud_parts,
                meta=meta,
            )
        return self.route2_output_scene(scene, reference=reference)

    def stage_bundle_from_requests(
        self,
        *,
        frame_idx: int,
        extra_movable_bbox: Any = None,
        attachment_state: str | None = None,
        dynamic_stage_kind: str = '',
        extra_rigid_role_states: Sequence[Any] | None = None,
        extra_role_removal_bboxes: Sequence[Any] | None = None,
    ) -> StageRoleBundle:
        """把对象 request 聚合成当前 scene runtime 可直接消费的 bundle。

        这里的 controller bundle 现在开始承担主 scene 输入职责，所以除了 controller
        已注册的 object request 外，也允许显式并入过渡期仍未对象化注册的补充角色状态。
        这样主链可以先把 scene 真相统一到 controller，再逐步消掉 legacy 旁路。
        """
        rigid_role_states = []
        role_removal_bboxes = []
        resolved_extra_movable_bbox = extra_movable_bbox
        object_modeled_active = False
        robot_request_summary = self.build_robot_request_summary(frame_idx=frame_idx)

        for request in self.object_requests(frame_idx=frame_idx):
            pose_state = request.get('pose_state', None)
            role_state = request.get('role_state', None)
            role_bbox = request.get('role_bbox', None)
            if pose_state is not None:
                frame_state = request.get('frame_state', None)
                if frame_state is not None:
                    rigid_role_states.append(frame_state)
            if role_bbox is not None:
                role_removal_bboxes.append(role_bbox)
            role_name = None if role_state is None else str(getattr(role_state, 'role', '') or '')
            if role_name == 'object':
                object_modeled_active = True
                resolved_extra_movable_bbox = None

        if extra_rigid_role_states is not None:
            rigid_role_states.extend(list(extra_rigid_role_states))
        if extra_role_removal_bboxes is not None:
            role_removal_bboxes.extend(list(extra_role_removal_bboxes))

        return StageRoleBundle(
            rigid_role_states=rigid_role_states,
            role_removal_bboxes=role_removal_bboxes,
            extra_movable_bbox=resolved_extra_movable_bbox,
            object_modeled_active=bool(object_modeled_active),
            attachment_state=attachment_state,
            dynamic_stage_kind=str(dynamic_stage_kind),
            robot_request_summary=robot_request_summary,
        )

    def validate_robot_requests(self) -> None:
        self.robot_requests(frame_idx=0)

    def render_observation(self) -> dict[str, Any]:
        order = list(self.build_order)
        camera_request_summary = self.build_camera_request_summary(frame_idx=0)
        robot_request_summary = self.build_robot_request_summary(frame_idx=0)
        return {
            "built": bool(self.built),
            "object_count": int(len(self.objects)),
            "robot_count": int(len(self.robots)),
            "camera_count": int(len(self.cameras)),
            "build_order": order,
            "build_order_summary": {
                "object_registrations": int(sum(1 for item in order if str(item).startswith('object:'))),
                "robot_registrations": int(sum(1 for item in order if str(item).startswith('robot:'))),
                "camera_registrations": int(sum(1 for item in order if str(item).startswith('camera:'))),
                "build_called": bool('build' in order),
            },
            "camera_request_summary": camera_request_summary,
            "robot_request_summary": robot_request_summary,
            "observation_contract": {
                "route2_output_contract_enabled": bool(self.compose_ctx is not None and self.compose_ctx.route2_output_contract_enabled),
                "visibility_camera": str(camera_request_summary.get('visibility_camera', '') or ''),
            },
        }


__all__ = [
    "BaseSceneController",
    "DefaultSceneAssetValidator",
    "SceneAssetValidator",
    "SceneComposeContext",
    "SceneEditController",
]
