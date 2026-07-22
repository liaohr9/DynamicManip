"""把旧增强主链中的机械臂运行时拼装收口到独立模块。

这个模块与 object_scene_runtime 对称，目标是：
- 不让 augment_two_stage.py 继续持有机械臂对象壳初始化细节
- 把 runtime state -> robot entity -> metadata request 的拼装集中起来
- 为后续 scene/controller 消费 robot request 做稳定过渡层
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Callable

import numpy as np

from . import joint_action_layout, robot_articulation_runtime, robot_entity


def _inactive_arm_joint_state_from_source_endpose_row(
    ctx,
    source_endpose_row: np.ndarray,
    *,
    inactive_arm: str,
    joint_state_seed_row: np.ndarray | None = None,
    arm_dof: int,
) -> np.ndarray | None:
    """优先按 source endpose 反解 inactive arm 的静态关节状态。

    BBHL 这类双臂源数据里，inactive arm 的空间姿态语义主要在 endpose，left/right_arm
    的 joint_action 关节值不一定是 scene 可视化应直接信任的权威来源。
    因此 scene 中的 frozen inactive arm 先尝试从 source endpose + gripper 反解，
    只有失败时才回退到 source joint_action row。
    """
    try:
        endpose_row = np.asarray(source_endpose_row, dtype=np.float32).reshape(1, -1)
        init_qpos = None if joint_state_seed_row is None else np.asarray(joint_state_seed_row, dtype=np.float32).reshape(-1)
        joint_action_vec, joint_parts = ctx._synth_joint_action_vector_from_endpose(
            endpose_row,
            init_qpos=init_qpos,
            active_arm=str(inactive_arm),
        )
        parts = dict(joint_parts or {})
        arm_key = f"{str(inactive_arm)}_arm"
        gripper_key = f"{str(inactive_arm)}_gripper"
        if arm_key in parts and gripper_key in parts:
            arm_row = np.asarray(parts[arm_key], dtype=np.float32).reshape(-1)
            gripper_value = np.asarray(parts[gripper_key], dtype=np.float32).reshape(-1)
            if arm_row.size == int(arm_dof) and gripper_value.size > 0:
                return np.concatenate([arm_row, gripper_value[:1]], axis=0).astype(np.float32)
        joint_row = np.asarray(joint_action_vec[0], dtype=np.float32).reshape(-1)
        return _inactive_arm_joint_state_from_source_row(
            joint_row,
            inactive_arm=str(inactive_arm),
            arm_dof=int(arm_dof),
        )
    except Exception:
        return None


def _inactive_arm_joint_state_from_source_row(
    joint_state_row: np.ndarray,
    *,
    inactive_arm: str,
    arm_dof: int,
) -> np.ndarray | None:
    row = np.asarray(joint_state_row, dtype=np.float32).reshape(-1)
    if row.size == int(arm_dof) + 1:
        return row.astype(np.float32)
    if row.size < int(arm_dof) * 2 + 2:
        return None
    parts = joint_action_layout.split_joint_action_vector(row, arm_dof=int(arm_dof))
    arm_key = f"{str(inactive_arm)}_arm"
    gripper_key = f"{str(inactive_arm)}_gripper"
    if arm_key not in parts or gripper_key not in parts:
        return None
    arm_row = np.asarray(parts[arm_key], dtype=np.float32).reshape(-1)
    gripper_value = np.asarray(parts[gripper_key], dtype=np.float32).reshape(-1)
    if arm_row.size != int(arm_dof) or gripper_value.size == 0:
        return None
    return np.concatenate([arm_row, gripper_value[:1]], axis=0).astype(np.float32)


def _default_inactive_arm_joint_state(ctx, *, active_arm: str) -> np.ndarray:
    """构造一个不依赖源 joint_action 的静态对侧机械臂初态。

    这只是无源场景下的兜底能力；正常有源任务仍应优先读取 source 中对应机械臂的首帧姿态。
    """
    del active_arm
    joint_names = [str(name) for name in list(getattr(ctx, 'ik_revolute_joint_names', None) or [])]
    joint_count = int(len(joint_names)) if joint_names else int(getattr(ctx, 'ik_arm_dof', 6) or 6)
    if joint_count <= 0:
        joint_count = 6
    q = np.zeros((joint_count,), dtype=np.float32)
    if joint_count >= 3:
        q[2] = np.float32(-0.35)
    return q


@dataclass
class RobotSceneRuntimeBundle:
    active_robot_entity: robot_entity.RobotArticulationRuntimeEntity
    runtime: robot_articulation_runtime.RobotArticulationRuntimeState
    inactive_robot_entity: robot_entity.FrozenRobotArticulationEntity | None = None
    inactive_robot_arm: str | None = None

    def robot_entities(self) -> list[robot_entity.BaseRobotArmEntity]:
        # 这里只暴露 bundle 当前已经创建出来的 robot entities。
        # 它不是 scene 注册表本身；controller 若更早拿过一次快照，后续 lazy 创建的
        # inactive entity 仍然需要主链显式补注册。
        entities: list[robot_entity.BaseRobotArmEntity] = [self.active_robot_entity]
        if self.inactive_robot_entity is not None:
            entities.append(self.inactive_robot_entity)
        return entities

    def bind_control_schedule(
        self,
        *,
        ee_rotation_schedule: Any = None,
        gripper_schedule: Any = None,
        ee_rotation_source: str = '',
        gripper_source: str = '',
        meta: dict[str, Any] | None = None,
    ) -> None:
        self.active_robot_entity.bind_control_schedule(
            ee_rotation_schedule=ee_rotation_schedule,
            gripper_schedule=gripper_schedule,
            ee_rotation_source=ee_rotation_source,
            gripper_source=gripper_source,
            meta=meta,
        )

    def bind_attachment_coordination(
        self,
        *,
        attach_start_frame: int | None,
        attached_object_id: str | None = None,
        source: str = '',
        meta: dict[str, Any] | None = None,
    ) -> None:
        self.active_robot_entity.bind_attachment_coordination(
            attach_start_frame=attach_start_frame,
            attached_object_id=attached_object_id,
            source=source,
            meta=meta,
        )

    def synthesize_frame_states(
        self,
        ctx,
        *,
        frame_idx: int,
        source_endpose_row: np.ndarray,
        ee_slice: slice,
        new_end_pose_xyz: np.ndarray,
        source_seed_qpos: np.ndarray | None = None,
        joint_action_row_override: np.ndarray | None = None,
        joint_action_source: str | None = None,
        gripper_value_override: float | None = None,
        fail_hard: bool = False,
        strict: bool = False,
    ):
        if gripper_value_override is None:
            gripper_value_override = self.active_robot_entity.gripper_state_at_source_frame(frame_idx)
        states = robot_articulation_runtime.synthesize_robot_frame_states(
            ctx,
            self.runtime,
            frame_idx=int(frame_idx),
            source_endpose_row=np.asarray(source_endpose_row, dtype=np.float32),
            ee_slice=ee_slice,
            new_end_pose_xyz=np.asarray(new_end_pose_xyz, dtype=np.float32),
            source_seed_qpos=None if source_seed_qpos is None else np.asarray(source_seed_qpos, dtype=np.float32),
            joint_action_row_override=None if joint_action_row_override is None else np.asarray(joint_action_row_override, dtype=np.float32),
            joint_action_source=joint_action_source,
            gripper_value_override=gripper_value_override,
            fail_hard=fail_hard,
            strict=strict,
        )
        resolved_states = list(states)
        # active arm 当前帧的 articulated frame state 也回写到 entity，
        # 这样 controller 以后可以和 frozen arm 一样，只从 request 里读取 scene-ready state。
        self.active_robot_entity.bind_articulated_frame_state(
            frame_idx=int(frame_idx),
            frame_state=(None if len(resolved_states) == 0 else resolved_states[0]),
        )
        return resolved_states

    def sync_scene_registration(self, scene_controller_runtime) -> None:
        # SceneEditController 里的 robots 列表才是 scene 侧真正可见的注册集合。
        # 这里统一收口 active/inactive entity 的注册同步，避免 mainline 到处手写补注册逻辑。
        for robot_scene_entity in self.robot_entities():
            if robot_scene_entity not in scene_controller_runtime.robots:
                scene_controller_runtime.add_robot(robot_scene_entity)

    def prepare_inactive_arm_static_state(
        self,
        ctx,
        *,
        source_end_pose,
        resolved_active_arm: str,
        extract_source_joint_state_row: Callable[[int], np.ndarray | None],
        source_demo_idx: int | None = None,
        task_entrypoint: str = '',
        inactive_joint_state_override: np.ndarray | None = None,
        inactive_joint_state_source: str = 'explicit_inactive_arm_joint_state',
    ) -> None:
        inactive_arm = 'left' if str(resolved_active_arm) == 'right' else 'right'
        arm_dof = int(len(list(getattr(ctx, 'ik_revolute_joint_names', None) or [])) or int(getattr(ctx, 'ik_arm_dof', 6) or 6))
        override_joint_state = None if inactive_joint_state_override is None else np.asarray(inactive_joint_state_override, dtype=np.float32).reshape(-1)
        if override_joint_state is not None:
            if override_joint_state.size == int(arm_dof):
                override_joint_state = np.concatenate([override_joint_state, np.zeros((1,), dtype=np.float32)], axis=0)
            if override_joint_state.size != int(arm_dof) + 1:
                raise ValueError(
                    f'inactive arm 显式初态长度应为 {int(arm_dof)} 或 {int(arm_dof) + 1}，当前为 {override_joint_state.size}。'
                )
            initial_joint_state = override_joint_state.astype(np.float32)
            source_endpose_available = False
            source_joint_available = False
            inactive_state_source = str(inactive_joint_state_source or 'explicit_inactive_arm_joint_state')
        else:
            source_joint_state_row = extract_source_joint_state_row(0)
            source_endpose_row = None
            try:
                source_endpose_arr = None if source_end_pose is None else np.asarray(source_end_pose, dtype=np.float32)
                if source_endpose_arr is not None and source_endpose_arr.ndim == 2 and int(source_endpose_arr.shape[0]) > 0:
                    source_endpose_row = np.asarray(source_endpose_arr[0], dtype=np.float32).reshape(-1)
            except Exception:
                source_endpose_row = None
            initial_joint_state = None if source_endpose_row is None else _inactive_arm_joint_state_from_source_endpose_row(
                ctx,
                source_endpose_row,
                inactive_arm=str(inactive_arm),
                joint_state_seed_row=source_joint_state_row,
                arm_dof=int(arm_dof),
            )
            source_endpose_available = initial_joint_state is not None
            if initial_joint_state is None:
                initial_joint_state = None if source_joint_state_row is None else _inactive_arm_joint_state_from_source_row(
                    source_joint_state_row,
                    inactive_arm=str(inactive_arm),
                    arm_dof=int(arm_dof),
                )
            source_joint_available = initial_joint_state is not None
            if initial_joint_state is None:
                initial_joint_state = _default_inactive_arm_joint_state(
                    ctx,
                    active_arm=str(inactive_arm),
                )
            inactive_state_source = (
                'source_endpose_ik'
                if source_endpose_available else
                ('source_joint_action_row' if source_joint_available else 'default_inactive_arm_joint_state')
            )
        self.inactive_robot_arm = str(inactive_arm)
        # inactive arm 的 frame state / asset 只是 frozen entity 的构造原料。
        # 构造完成后，scene 对外事实源必须落在 inactive_robot_entity 的 request 上，
        # 不再把 static_state / asset 作为 bundle 对外可读的双事实源保存。
        inactive_robot_static_state = materialize_static_robot_frame_state(
            ctx,
            active_arm=str(inactive_arm),
            joint_state_row=np.asarray(initial_joint_state, dtype=np.float32),
            frame_idx=0,
        )
        if inactive_robot_static_state is not None:
            inactive_meta = dict(getattr(inactive_robot_static_state, 'meta', {}) or {})
            inactive_meta.update({
                'source': str(inactive_state_source),
                'inactive_arm_source_endpose_available': bool(source_endpose_available),
                'inactive_arm_source_joint_available': bool(source_joint_available),
                'inactive_arm': str(inactive_arm),
                'resolved_active_arm': str(resolved_active_arm),
            })
            inactive_robot_static_state = replace(
                inactive_robot_static_state,
                meta=inactive_meta,
            )
        inactive_robot_asset = (
            None
            if inactive_robot_static_state is None
            else robot_articulation_runtime.get_cached_robot_articulation_resource(
                ctx,
                resolved_active_arm=str(inactive_arm),
            ).asset
        )
        if inactive_robot_static_state is None:
            raise ValueError('inactive arm 初态 materialize 结果为空。')
        inactive_robot_asset_meta = dict(getattr(inactive_robot_asset, 'meta', {}) or {})
        if inactive_robot_asset is not None:
            self.inactive_robot_entity = robot_entity.FrozenRobotArticulationEntity(
                asset=robot_entity.RobotAssetRef(
                    name=f'{str(inactive_arm)}_frozen_robot_arm',
                    urdf_path=str(inactive_robot_asset_meta.get('urdf_path', '') or ''),
                    srdf_path=None,
                    base_pose_world=None,
                    link_mesh_map={},
                    meta={
                        'resolved_active_arm': str(inactive_arm),
                        'scene_mode': 'frozen_robot_arm',
                        'source_demo_idx': (None if source_demo_idx is None else int(source_demo_idx)),
                        'task_entrypoint': str(task_entrypoint),
                        'robot_import_spec': dict(inactive_robot_asset_meta.get('robot_import_spec', {}) or {}),
                    },
                ),
                state=robot_entity.RobotKinematicState(
                    joint_state=np.asarray(initial_joint_state, dtype=np.float32),
                    endpose_row=None,
                    ee_world_pose=(
                        None
                        if getattr(inactive_robot_static_state, 'base_world_pose', None) is None
                        else np.asarray(inactive_robot_static_state.base_world_pose, dtype=np.float32)
                    ),
                    gripper_state=(
                        None
                        if np.asarray(initial_joint_state, dtype=np.float32).reshape(-1).size <= int(arm_dof)
                        else float(np.asarray(initial_joint_state, dtype=np.float32).reshape(-1)[int(arm_dof)])
                    ),
                    meta=dict(getattr(inactive_robot_static_state, 'meta', {}) or {}),
                ),
                articulated_asset=inactive_robot_asset,
                articulated_frame_state=inactive_robot_static_state,
                runtime_meta={
                    'arm_side': str(inactive_arm),
                    'arm_label': str(inactive_arm),
                    'source_endpose_available': bool(source_endpose_available),
                    'source_joint_available': bool(source_joint_available),
                    'source': str(inactive_state_source),
                },
            )

    def active_runtime_enabled(self) -> bool:
        return bool(self.runtime.enabled)

    def active_articulated_asset(self):
        return self.runtime.asset

    def robot_cleanup_radius(self) -> float:
        return float(self.runtime.cleanup_radius)

    def active_sampling_mode(self) -> str:
        return str(self.runtime.sampling_mode)

    def active_sampled_link_names(self) -> list[str]:
        return [str(name) for name in self.runtime.sampled_link_names]

    def active_arm_side(self, *, fallback: str = '') -> str | None:
        asset_side = getattr(self.runtime.asset, 'active_arm', None)
        resolved = str(asset_side or fallback or self.active_robot_entity.asset.meta.get('resolved_active_arm', '')).strip().lower()
        return None if resolved == '' else resolved

    def inactive_arm_side(self) -> str | None:
        asset_side = None if self.inactive_robot_entity is None else getattr(self.inactive_robot_entity.articulated_asset, 'active_arm', None)
        resolved = str(asset_side or self.inactive_robot_arm or '').strip().lower()
        return None if resolved == '' else resolved

    def runtime_meta(self, *, frame_idx: int = 0) -> dict[str, Any]:
        request = self.active_robot_entity.articulated_scene_request(frame_idx=frame_idx)
        inactive_request = None if self.inactive_robot_entity is None else self.inactive_robot_entity.articulated_scene_request(frame_idx=frame_idx)
        inactive_request_summary = None if inactive_request is None else {
            'robot_id': str(inactive_request.get('robot_id', '') or ''),
            'frame_idx': int(inactive_request.get('frame_idx', 0) or 0),
            'attached_object_ids': [str(item) for item in list(inactive_request.get('attached_object_ids', []) or [])],
            'runtime_meta': dict(inactive_request.get('runtime_meta', {}) or {}),
            'planner_backend': inactive_request.get('planner_backend', None),
            'ik_backend': inactive_request.get('ik_backend', None),
            'control_schedule': inactive_request.get('control_schedule', None),
            'attachment_coordination': inactive_request.get('attachment_coordination', None),
            'asset': {
                'name': str(getattr(self.inactive_robot_entity.asset, 'name', '') or ''),
                'urdf_path': None if getattr(self.inactive_robot_entity.asset, 'urdf_path', None) in (None, '') else str(self.inactive_robot_entity.asset.urdf_path),
                'srdf_path': None if getattr(self.inactive_robot_entity.asset, 'srdf_path', None) in (None, '') else str(self.inactive_robot_entity.asset.srdf_path),
                'meta': dict(getattr(self.inactive_robot_entity.asset, 'meta', {}) or {}),
            },
            'state': {
                'joint_state': None if self.inactive_robot_entity.state.joint_state is None else np.asarray(self.inactive_robot_entity.state.joint_state, dtype=np.float32).reshape(-1).tolist(),
                'ee_world_pose': None if self.inactive_robot_entity.state.ee_world_pose is None else np.asarray(self.inactive_robot_entity.state.ee_world_pose, dtype=np.float32).tolist(),
                'gripper_state': None if self.inactive_robot_entity.state.gripper_state is None else float(np.asarray(self.inactive_robot_entity.state.gripper_state, dtype=np.float32).reshape(-1)[0]),
                'meta': dict(self.inactive_robot_entity.state.meta),
            },
        }
        return {
            'robot_articulated_runtime': dict(request.get('runtime_meta', {})),
            'robot_articulation_entity': {
                'asset': {
                    'name': str(self.active_robot_entity.asset.name),
                    'urdf_path': None if self.active_robot_entity.asset.urdf_path in (None, '') else str(self.active_robot_entity.asset.urdf_path),
                    'srdf_path': None if self.active_robot_entity.asset.srdf_path in (None, '') else str(self.active_robot_entity.asset.srdf_path),
                    'meta': dict(self.active_robot_entity.asset.meta),
                },
                'attached_object_ids': list(self.active_robot_entity.attached_object_ids),
                'request_frame0': {
                    'frame_idx': int(frame_idx),
                    'planner_backend': request.get('planner_backend', None),
                    'ik_backend': request.get('ik_backend', None),
                },
                'control_schedule': request.get('control_schedule', None),
                'attachment_coordination': request.get('attachment_coordination', None),
                'inactive_arm': None if self.inactive_robot_arm is None else str(self.inactive_robot_arm),
                # 这里故意按 entity 是否存在来汇总，而不是按 static_state 是否非空。
                # 原因是 scene 可见性取决于 entity/request 是否建立，而不是原料 state 是否已经算出来。
                'inactive_arm_initialized': bool(self.inactive_robot_entity is not None),
                'inactive_robot_request_frame0': inactive_request_summary,
            },
        }


def build_robot_scene_runtime_bundle(
    ctx,
    *,
    enabled: bool,
    resolved_active_arm: str,
    seed_qpos,
    robot_only_debug_pointcloud: bool,
    geometry_enhancement_strict: bool,
) -> RobotSceneRuntimeBundle:
    runtime = robot_articulation_runtime.init_robot_articulation_runtime(
        ctx,
        enabled=enabled,
        resolved_active_arm=resolved_active_arm,
        seed_qpos=seed_qpos,
        fail_hard=robot_only_debug_pointcloud,
        strict=geometry_enhancement_strict,
    )
    if not bool(runtime.enabled) or runtime.asset is None:
        runtime_meta = {}
    else:
        runtime_meta = {
            'robot_import_spec': dict(getattr(runtime.asset, 'meta', {}).get('robot_import_spec', {}) or {}),
        }
    asset = robot_entity.RobotAssetRef(
        name='active_robot_arm',
        urdf_path=None if runtime.asset is None else str(runtime.asset.meta.get('urdf_path', '')),
        srdf_path=None,
        base_pose_world=None,
        link_mesh_map={},
        meta={
            'resolved_active_arm': str(resolved_active_arm),
            'runtime_model': 'robot_articulation_runtime_entity',
            **runtime_meta,
        },
    )
    active_robot_entity = robot_entity.RobotArticulationRuntimeEntity(
        asset=asset,
        runtime=runtime,
    )
    return RobotSceneRuntimeBundle(
        active_robot_entity=active_robot_entity,
        runtime=runtime,
    )


def materialize_static_robot_frame_state(
    ctx,
    *,
    active_arm: str,
    joint_state_row: np.ndarray,
    frame_idx: int = 0,
    base_world_pose: np.ndarray | None = None,
):
    return robot_articulation_runtime.materialize_robot_frame_state_from_joint_state(
        ctx,
        active_arm=str(active_arm),
        joint_state_row=np.asarray(joint_state_row, dtype=np.float32),
        frame_idx=int(frame_idx),
        base_world_pose=base_world_pose,
    )


__all__ = [
    'RobotSceneRuntimeBundle',
    'build_robot_scene_runtime_bundle',
    'materialize_static_robot_frame_state',
]
