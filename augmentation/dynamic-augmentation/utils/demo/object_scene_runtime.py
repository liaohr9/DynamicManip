"""把旧增强主链中的对象/场景运行时拼装收口到独立模块。

这个模块的存在目的很明确：
- 不让 augment_two_stage.py 继续因为过渡期兼容逻辑膨胀
- 把“物体对象壳 -> scene controller -> role runtime instance”的拼装集中管理
- 支持 replay conveyor-pick 的单实例角色切换，同时保留常规 BBHL/WAM 的 target/object 双实例语义
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

from . import camera_entity, object_entity, object_motion_policy, role_scene_runtime, robot_entity, scene_controller
from utils.augment import object_attachment_mainline
from utils.replay import replay_conveyor_pick_runtime


@dataclass(frozen=True)
class BBHLHammerAttachmentPlannerContext:
    ctx: Any
    robot_entity: robot_entity.RobotArticulationRuntimeEntity
    stage_plan: Any
    generated_ee_xyz_schedule: np.ndarray
    source_frame_idx_for_output_frame: Callable[[int], int] | None = None


@dataclass(frozen=True)
class BBHLHammerAttachmentPlanner:
    """BBHL hammer 的 object-owned attachment planner adapter。

    这里不直接把 object_attachment_mainline 的实现搬进 object entity，
    而是先把旧 helper 包成对象侧 planner：
    - 主链以后只需要让 hammer entity 调 `plan_attachment(...)`
    - planner 内部继续复用现有 attachment helper
    - EE/gripper 时序只从 RobotArmEntity 读取，不再回退到 task 主链裸变量
    """

    planning_ctx: BBHLHammerAttachmentPlannerContext
    compute_object_attach_start_frame: Callable[..., int]
    resolve_modeled_object_contact_point_local: Callable[..., np.ndarray | None]
    build_object_attachment_schedule: Callable[..., Any]

    def __call__(
        self,
        *,
        entity: object_entity.RoleGeometryObjectEntity,
        attached_to: str,
        modeled_object=None,
        object_center_local=None,
        contact_point_local=None,
        role: str = 'object',
    ) -> object_entity.ObjectAttachmentPlanningResult:
        planning_ctx = self.planning_ctx
        control_schedule = planning_ctx.robot_entity.control_schedule
        if control_schedule is None:
            raise RuntimeError('BBHL hammer attachment planner 需要 robot entity 已绑定 control_schedule。')
        if control_schedule.gripper_schedule is None:
            raise RuntimeError('BBHL hammer attachment planner 缺少 gripper_schedule。')
        if control_schedule.ee_rotation_schedule is None:
            raise RuntimeError('BBHL hammer attachment planner 缺少 ee_rotation_schedule。')
        gripper_schedule = np.asarray(control_schedule.gripper_schedule, dtype=np.float32).reshape(-1)
        gripper_schedule_source = str(control_schedule.gripper_source)
        attach_start_frame = self.compute_object_attach_start_frame(
            stage_plan=planning_ctx.stage_plan,
            gripper_schedule=gripper_schedule,
        )
        active_ee_rotation_schedule = np.asarray(control_schedule.ee_rotation_schedule, dtype=np.float32)
        active_ee_rotation_schedule_source = str(control_schedule.ee_rotation_source)
        attachment_rotation_schedule = (
            object_attachment_mainline.OutputFrameRotationSchedule(active_ee_rotation_schedule)
            if active_ee_rotation_schedule_source == 'dynamic_aplus_yaw_patch_output_frame_schedule'
            else active_ee_rotation_schedule
        )
        resolved_contact_point_local = None if contact_point_local is None else np.asarray(contact_point_local, dtype=np.float32).reshape(3)
        if resolved_contact_point_local is None and modeled_object is not None:
            resolved_contact_point_local = self.resolve_modeled_object_contact_point_local(
                planning_ctx.ctx,
                modeled_object=modeled_object,
                asset=getattr(modeled_object, 'asset', None),
                role=str(role),
            )
        if resolved_contact_point_local is None and object_center_local is not None:
            resolved_contact_point_local = np.asarray(object_center_local, dtype=np.float32).reshape(3)
        if resolved_contact_point_local is None:
            resolved_contact_point_local = np.zeros((3,), dtype=np.float32)
        resolved_center_local = (
            np.asarray(resolved_contact_point_local, dtype=np.float32).reshape(3)
            if object_center_local is None
            else np.asarray(object_center_local, dtype=np.float32).reshape(3)
        )
        schedule_result = self.build_object_attachment_schedule(
            generated_ee_xyz_schedule=np.asarray(planning_ctx.generated_ee_xyz_schedule, dtype=np.float32),
            object_contact_point_local=np.asarray(resolved_contact_point_local, dtype=np.float32),
            object_center_local=np.asarray(resolved_center_local, dtype=np.float32),
            object_attach_start_frame=int(attach_start_frame),
            active_ee_rotation_schedule=attachment_rotation_schedule,
            stage_plan=planning_ctx.stage_plan,
            source_frame_idx_for_output_frame=planning_ctx.source_frame_idx_for_output_frame,
        )
        frame_count = int(np.asarray(planning_ctx.generated_ee_xyz_schedule, dtype=np.float32).shape[0])
        planning_range = None if frame_count <= 0 else (int(attach_start_frame), int(max(frame_count - 1, attach_start_frame)))
        return build_attachment_planning_result(
            entity=entity,
            attached_to=str(attached_to),
            attach_start_frame=int(attach_start_frame),
            contact_point_local=np.asarray(resolved_contact_point_local, dtype=np.float32),
            transform_schedule=getattr(schedule_result, 'transform_schedule', None),
            object_center_world_schedule=getattr(schedule_result, 'object_center_world_schedule', None),
            object_world_rotation_schedule=getattr(schedule_result, 'object_world_rotation_schedule', None),
            contact_world_xyz_schedule=getattr(schedule_result, 'contact_world_xyz_schedule', None),
            frame_range=planning_range,
            source='bbhl_hammer_attachment_planner',
            meta={
                'object_id': str(entity.object_id),
                'role': str(role),
                'attached_to': str(attached_to),
                'gripper_schedule_source': str(gripper_schedule_source),
                'active_ee_rotation_schedule_source': str(active_ee_rotation_schedule_source),
                'semantic_mode': str(entity.semantic_mode),
            },
        )


def build_attachment_planning_result(
    *,
    entity: object_entity.RoleGeometryObjectEntity,
    attached_to: str,
    attach_start_frame: int,
    contact_point_local,
    transform_schedule=None,
    object_center_world_schedule=None,
    object_world_rotation_schedule=None,
    contact_world_xyz_schedule=None,
    frame_range: tuple[int, int] | None = None,
    source: str = 'object_scene_runtime.attachment_planner',
    meta: dict[str, Any] | None = None,
) -> object_entity.ObjectAttachmentPlanningResult:
    contact_point_arr = None if contact_point_local is None else np.asarray(contact_point_local, dtype=np.float32).reshape(3)
    return object_entity.ObjectAttachmentPlanningResult(
        plan=object_entity.ObjectAttachmentPlan(
            attach_start_frame=int(attach_start_frame),
            attached_to=str(attached_to),
            contact_point_local=contact_point_arr,
            source=str(source),
            frame_range=frame_range,
            meta=dict(meta or {}),
        ),
        transform_schedule=None if transform_schedule is None else np.asarray(transform_schedule, dtype=np.float32),
        object_center_world_schedule=None if object_center_world_schedule is None else np.asarray(object_center_world_schedule, dtype=np.float32),
        object_world_rotation_schedule=None if object_world_rotation_schedule is None else np.asarray(object_world_rotation_schedule, dtype=np.float32),
        contact_world_xyz_schedule=None if contact_world_xyz_schedule is None else np.asarray(contact_world_xyz_schedule, dtype=np.float32),
        meta=dict(meta or {}),
    )


@dataclass(frozen=True)
class ObjectRoleBinding:
    binding_name: str
    object_ids: tuple[str, ...]
    mode: str
    stage_roles: dict[str, str] = field(default_factory=dict)
    frame_roles: dict[int, str] = field(default_factory=dict)
    active_stage_names: tuple[str, ...] | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        return {
            'binding_name': str(self.binding_name),
            'object_ids': [str(v) for v in self.object_ids],
            'mode': str(self.mode),
            'stage_roles': {str(k): str(v) for k, v in self.stage_roles.items()},
            'frame_role_count': int(len(self.frame_roles)),
            'active_stage_names': None if self.active_stage_names is None else [str(v) for v in self.active_stage_names],
            'meta': dict(self.meta),
        }


@dataclass(frozen=True)
class ObjectRegistry:
    """物理对象实例与语义 role binding 的正式注册表。

    registry 是物体层的唯一查找边界；bundle / scene 不再直接拼读裸 dict。
    """

    entities_by_object_id: dict[str, object_entity.RoleGeometryObjectEntity]
    role_bindings: dict[str, ObjectRoleBinding]
    semantic_mode: str = 'separate_instances'

    def entity(self, object_id: str) -> object_entity.RoleGeometryObjectEntity | None:
        return self.entities_by_object_id.get(str(object_id), None)

    def entities(self) -> list[object_entity.RoleGeometryObjectEntity]:
        return [
            entity
            for _, entity in sorted(self.entities_by_object_id.items(), key=lambda item: str(item[0]))
        ]

    def binding(self, name: str) -> ObjectRoleBinding | None:
        return self.role_bindings.get(str(name), None)

    def entities_for_binding(self, binding: str) -> list[object_entity.RoleGeometryObjectEntity]:
        role_binding = self.binding(str(binding))
        if role_binding is None:
            return []
        return [
            entity
            for object_id in tuple(role_binding.object_ids or ())
            for entity in [self.entity(str(object_id))]
            if entity is not None
        ]

    def summary(self) -> dict[str, Any]:
        return {
            'semantic_mode': str(self.semantic_mode),
            'object_ids': sorted(str(object_id) for object_id in self.entities_by_object_id.keys()),
            'role_bindings': {
                str(key): binding.summary()
                for key, binding in sorted(self.role_bindings.items(), key=lambda item: str(item[0]))
            },
            'objects': [entity.registry_entry() for entity in self.entities()],
        }


@dataclass(frozen=True)
class StageRoleBundleContext:
    resolved_stage_name: str
    attachment_state: str | None
    dynamic_stage_kind: str
    extra_rigid_role_states: tuple[Any, ...]
    extra_role_removal_bboxes: tuple[Any, ...]


@dataclass(frozen=True)
class ObjectSceneRuntimeBundle:
    """对象壳与场景控制器的过渡期汇总结果。

    这里不再只暴露 shared/target/object 三个零散字段，而是显式持有
    ObjectRegistry。后续继续推进物体类对象化时，主链围绕 registry 演进，
    而不是不断给 shared_primary_entity / primary_target_entity /
    primary_object_entity 打补丁。
    """

    scene_controller: scene_controller.SceneEditController
    object_instances: list[role_scene_runtime.ObjectInstanceRuntime]
    registry: ObjectRegistry

    @property
    def entities_by_object_id(self) -> dict[str, object_entity.RoleGeometryObjectEntity]:
        return self.registry.entities_by_object_id

    @property
    def role_bindings(self) -> dict[str, ObjectRoleBinding]:
        return self.registry.role_bindings

    @property
    def semantic_mode(self) -> str:
        return self.registry.semantic_mode

    def entity(self, object_id: str) -> object_entity.RoleGeometryObjectEntity | None:
        return self.registry.entity(str(object_id))

    def binding(self, name: str) -> ObjectRoleBinding | None:
        return self.registry.binding(str(name))

    def entities(self) -> list[object_entity.RoleGeometryObjectEntity]:
        return self.registry.entities()

    def entities_for_binding(self, binding: str) -> list[object_entity.RoleGeometryObjectEntity]:
        return self.registry.entities_for_binding(str(binding))

    @property
    def shared_primary_entity(self) -> object_entity.RoleGeometryObjectEntity | None:
        entities = self.entities_for_binding('shared')
        return None if not entities else entities[0]

    @property
    def primary_target_entity(self) -> object_entity.RoleGeometryObjectEntity | None:
        entities = self.entities_for_binding('target')
        return None if not entities else entities[0]

    @property
    def primary_object_entity(self) -> object_entity.RoleGeometryObjectEntity | None:
        entities = self.entities_for_binding('object')
        return None if not entities else entities[0]

    def registry_summary(self) -> dict[str, Any]:
        return self.registry.summary()

    def plan_entity_attachment(
        self,
        object_id: str,
        *,
        planner: Callable[..., object_entity.ObjectAttachmentPlanningResult],
        attached_to: str,
        **planner_kwargs,
    ) -> object_entity.ObjectAttachmentPlanningResult:
        entity = self.registry.entity(str(object_id))
        if entity is None:
            raise KeyError(f'ObjectRegistry 中不存在 object_id={object_id!r} 的实体。')
        return entity.plan_attachment(
            planner=planner,
            attached_to=str(attached_to),
            **planner_kwargs,
        )

    def sync_roles(
        self,
        frame_idx: int,
        *,
        stage_name: str,
        role_runtime: role_scene_runtime.RoleSceneRuntimeState,
        force_target_only: bool = False,
        force_object_only: bool = False,
    ) -> None:
        """让 controller 中注册的对象实体与当前阶段语义保持一致。

        replay conveyor-pick 里同一个物体会在 target/object 间切换；常规任务里
        target/object 是不同物理实例。这个差异不应该继续写在神类主链里。

        这里统一围绕 object registry 做同步：
        - shared 绑定代表“一个物理实例在不同语义角色间切换”
        - target/object 绑定代表“固定语义实例”
        """
        shared_entities = self.entities_for_binding('shared')
        if shared_entities:
            assignments = role_runtime.object_assignments_for_frame(
                frame_idx,
                stage_name=stage_name,
                include_object=True,
                include_target=True,
                force_target_only=force_target_only,
                force_object_only=force_object_only,
            )
            assigned_role_by_object_id = {
                str(assignment.object_id): str(assignment.role)
                for assignment in assignments
            }
            for entity in shared_entities:
                assigned_role = assigned_role_by_object_id.get(
                    str(entity.object_id),
                    str(entity.default_role_state.role),
                )
                entity.set_role(
                    object_entity.ObjectRoleState(
                        role=assigned_role,
                        meta={
                            'stage_name': str(stage_name),
                            'frame_idx': int(frame_idx),
                            'source': 'object_scene_runtime.sync_roles',
                            'binding': 'shared',
                        },
                    )
                )

        for entity in self.entities_for_binding('target'):
            entity.set_role(
                object_entity.ObjectRoleState(
                    role='target',
                    meta={
                        'stage_name': str(stage_name),
                        'frame_idx': int(frame_idx),
                        'source': 'fixed_target_entity',
                        'binding': 'target',
                    },
                )
            )

        for entity in self.entities_for_binding('object'):
            entity.set_role(
                object_entity.ObjectRoleState(
                    role='object',
                    meta={
                        'stage_name': str(stage_name),
                        'frame_idx': int(frame_idx),
                        'source': 'fixed_object_entity',
                        'binding': 'object',
                    },
                )
            )

    def build_stage_bundle_context(
        self,
        frame_idx: int,
        *,
        stage_name: str,
        role_runtime: role_scene_runtime.RoleSceneRuntimeState,
        force_target_only: bool = False,
        force_object_only: bool = False,
        extra_static_scene_roles: Sequence[str] | None = None,
        extra_static_scene_edit_results: dict[str, Any] | None = None,
        extra_static_scene_bboxes: dict[str, Any] | None = None,
        replay_conveyor_pick_stage_frames: dict[str, tuple[int, int]] | None = None,
        replay_conveyor_pick_global_indices: dict[str, int] | None = None,
        total_frames: int | None = None,
    ) -> StageRoleBundleContext:
        """集中收口 stage bundle 前的语义阶段解析与 controller role 同步。

        augment_two_stage 仍负责顶层阶段编排，但这里开始接管：
        - replay conveyor-pick 粗阶段 -> 语义子阶段解析
        - controller 中对象实体的 role 同步
        - extra static scene role states / removal bboxes 的逐帧收集

        这样 scene compose 正路径后续只需要消费一个稳定的 stage bundle context，
        避免主链继续散落这些过渡期胶水。
        """
        resolved_stage_name = str(stage_name)
        if (
            self.semantic_mode == 'single_instance_role_switch'
            and replay_conveyor_pick_stage_frames is not None
            and replay_conveyor_pick_global_indices is not None
            and total_frames is not None
        ):
            semantic_windows = replay_conveyor_pick_runtime.build_replay_conveyor_pick_semantic_windows(
                total_frames=int(total_frames),
                stage_frames={str(k): tuple(v) for k, v in dict(replay_conveyor_pick_stage_frames).items()},
                global_indices={str(k): int(v) for k, v in dict(replay_conveyor_pick_global_indices).items()},
            )
            for window in semantic_windows:
                if int(window.start) <= int(frame_idx) < int(window.end):
                    resolved_stage_name = str(window.name)
                    break
        self.sync_roles(
            frame_idx,
            stage_name=resolved_stage_name,
            role_runtime=role_runtime,
            force_target_only=force_target_only,
            force_object_only=force_object_only,
        )
        resolved_extra_states = []
        resolved_extra_bboxes = []
        for role in tuple(extra_static_scene_roles or ()):
            role_key = str(role)
            result = None if extra_static_scene_edit_results is None else extra_static_scene_edit_results.get(role_key, None)
            if result is not None:
                frame_states = list(getattr(result, 'frame_states', []) or ())
                if frame_states:
                    state_idx = min(max(int(frame_idx), 0), len(frame_states) - 1)
                    resolved_extra_states.append(frame_states[state_idx])
            role_bbox = None if extra_static_scene_bboxes is None else extra_static_scene_bboxes.get(role_key, None)
            if role_bbox is not None:
                resolved_extra_bboxes.append(np.asarray(role_bbox, dtype=np.float32))
        return StageRoleBundleContext(
            resolved_stage_name=str(resolved_stage_name),
            attachment_state=role_runtime.attachment_state_for_frame(frame_idx),
            dynamic_stage_kind=role_runtime.dynamic_stage_for_frame(frame_idx),
            extra_rigid_role_states=tuple(resolved_extra_states),
            extra_role_removal_bboxes=tuple(resolved_extra_bboxes),
        )


def make_role_geometry_entity(
    *,
    object_id: str,
    role: str,
    role_result,
    role_bbox,
    source_demo_idx: int,
    task_entrypoint: str,
    semantic_mode: str,
    attachment_plan: object_entity.ObjectAttachmentPlan | None = None,
    attachment_state: object_entity.ObjectAttachmentState | None = None,
) -> object_entity.RoleGeometryObjectEntity:
    """构造单角色对象壳。

    常规 BBHL/WAM 仍可能是 target/object 两个物理实例，但构造方式已经统一成
    object entity，而不是在主链或 runtime 里继续散落 target/object 槽位分支。
    """
    entity = object_entity.RoleGeometryObjectEntity(
        asset=object_entity.ObjectAssetRef(
            name=str(object_id),
            default_role=str(role),
            mask_name=None,
            mask_prompt=None,
            mesh_name=None,
            asset_path=None,
            meta={
                'source_demo_idx': int(source_demo_idx),
                'task_entrypoint': str(task_entrypoint),
                'runtime_model': 'role_geometry_object_entity',
                'semantic_mode': str(semantic_mode),
            },
        ),
        object_id=str(object_id),
        default_role_state=object_entity.ObjectRoleState(role=str(role), meta={'source': 'object_scene_runtime'}),
        role_edit_results={str(role): role_result},
        role_bboxes={str(role): role_bbox},
        semantic_mode=str(semantic_mode),
        attachment_plan=attachment_plan,
        attachment_state=attachment_state,
    )
    return entity


def _build_stage_roles_for_replay(
    replay_conveyor_pick_stage_frames: dict | None,
    *,
    total_frames: int,
    global_indices: dict[str, int] | None = None,
) -> dict[str, str]:
    stage_roles: dict[str, str] = {}
    if replay_conveyor_pick_stage_frames is None or global_indices is None:
        return stage_roles
    semantic_windows = replay_conveyor_pick_runtime.build_replay_conveyor_pick_semantic_windows(
        total_frames=int(total_frames),
        stage_frames={str(k): tuple(v) for k, v in dict(replay_conveyor_pick_stage_frames).items()},
        global_indices={str(k): int(v) for k, v in dict(global_indices).items()},
    )
    for window in semantic_windows:
        name = str(window.name)
        if name in {'recover1', 'follow1', 'interact1_pre_attach', 'interact2_post_release'}:
            stage_roles[name] = 'target'
        elif name in {'interact1_attached', 'recover2', 'interact2_attached'}:
            stage_roles[name] = 'object'
    return stage_roles


def _build_source_camera_entities(ctx) -> list[camera_entity.CameraDriverBackedEntity]:
    return list(camera_entity.build_context_camera_entities(ctx))


def build_object_scene_runtime_bundle(
    *,
    ctx,
    source_demo_idx: int,
    task_entrypoint: str,
    replay_single_instance_role_switch: bool,
    replay_conveyor_pick_stage_frames: dict | None,
    replay_conveyor_pick_global_indices: dict | None,
    target_dynamic_edit_result,
    target_static_edit_result,
    object_modeled_edit_result,
    target_role_bbox,
    object_bbox,
    existing_entities_by_object_id: dict[str, object_entity.RoleGeometryObjectEntity] | None = None,
) -> ObjectSceneRuntimeBundle:
    """从旧 role edit 结果构造对象壳、scene controller 与 runtime instances。

    这是从 augment_two_stage.py 外移出来的过渡层。后续随着对象类成熟，
    这里可以继续收掉更多 asset/request/scene 门卫逻辑。
    """
    controller = scene_controller.SceneEditController()
    for camera in _build_source_camera_entities(ctx):
        controller.add_camera(camera)
    object_instances: list[role_scene_runtime.ObjectInstanceRuntime] = []
    entities_by_object_id: dict[str, object_entity.RoleGeometryObjectEntity] = dict(existing_entities_by_object_id or {})
    role_bindings: dict[str, ObjectRoleBinding] = {}
    semantic_mode = 'single_instance_role_switch' if replay_single_instance_role_switch else 'separate_instances'

    if replay_single_instance_role_switch:
        role_edit_results_by_role = {}
        role_bboxes_by_role = {}
        if target_dynamic_edit_result is not None:
            role_edit_results_by_role['target'] = target_dynamic_edit_result
            role_bboxes_by_role['target'] = target_role_bbox
        elif target_static_edit_result is not None:
            role_edit_results_by_role['target'] = target_static_edit_result
            role_bboxes_by_role['target'] = target_role_bbox
        if object_modeled_edit_result is not None:
            role_edit_results_by_role['object'] = object_modeled_edit_result
            role_bboxes_by_role['object'] = object_bbox

        if role_edit_results_by_role:
            default_role = 'target' if 'target' in role_edit_results_by_role else 'object'
            total_frames = max(
                int(len(target_dynamic_edit_result.frame_states)) if target_dynamic_edit_result is not None else 0,
                int(len(target_static_edit_result.frame_states)) if target_static_edit_result is not None else 0,
                int(len(object_modeled_edit_result.frame_states)) if object_modeled_edit_result is not None else 0,
            )
            stage_roles = _build_stage_roles_for_replay(
                replay_conveyor_pick_stage_frames,
                total_frames=total_frames,
                global_indices=(None if replay_conveyor_pick_global_indices is None else dict(replay_conveyor_pick_global_indices)),
            )
            semantic_windows = ()
            if replay_conveyor_pick_stage_frames is not None and replay_conveyor_pick_global_indices is not None and total_frames > 0:
                semantic_windows = replay_conveyor_pick_runtime.build_replay_conveyor_pick_semantic_windows(
                    total_frames=int(total_frames),
                    stage_frames={str(k): tuple(v) for k, v in dict(replay_conveyor_pick_stage_frames).items()},
                    global_indices={str(k): int(v) for k, v in dict(replay_conveyor_pick_global_indices).items()},
                )
            shared_entity = object_entity.RoleGeometryObjectEntity(
                asset=object_entity.ObjectAssetRef(
                    name='primary_object',
                    default_role=default_role,
                    mask_name=None,
                    mask_prompt=None,
                    mesh_name=None,
                    asset_path=None,
                    meta={
                        'source_demo_idx': int(source_demo_idx),
                        'task_entrypoint': str(task_entrypoint),
                        'runtime_model': 'role_geometry_object_entity',
                        'semantic_mode': 'single_instance_role_switch',
                    },
                ),
                object_id='primary_object',
                default_role_state=object_entity.ObjectRoleState(role=default_role, meta={'source': 'object_scene_runtime'}),
                role_edit_results=dict(role_edit_results_by_role),
                role_bboxes=dict(role_bboxes_by_role),
                stage_roles=stage_roles,
                semantic_mode='single_instance_role_switch',
            )
            if semantic_windows:
                shared_entity.set_motion_policy(
                    object_motion_policy.ReplayDrivenMotionPolicy(
                        role_edit_results=dict(role_edit_results_by_role),
                        semantic_windows=tuple(semantic_windows),
                        stage_roles={str(k): str(v) for k, v in stage_roles.items()},
                        default_role=str(default_role),
                        source='replay_conveyor_pick_object_motion_policy',
                        meta={
                            'source_demo_idx': int(source_demo_idx),
                            'task_entrypoint': str(task_entrypoint),
                            'semantic_mode': 'single_instance_role_switch',
                        },
                    )
                )
            entities_by_object_id[str(shared_entity.object_id)] = shared_entity
            role_bindings['shared'] = ObjectRoleBinding(
                binding_name='shared',
                object_ids=(str(shared_entity.object_id),),
                mode='shared',
                stage_roles={str(k): str(v) for k, v in shared_entity.stage_roles.items()},
                frame_roles={int(k): str(v) for k, v in shared_entity.frame_roles.items()},
                active_stage_names=shared_entity.active_stage_names,
                meta={'semantic_mode': 'single_instance_role_switch'},
            )
            role_bindings['target'] = ObjectRoleBinding(
                binding_name='target',
                object_ids=(str(shared_entity.object_id),),
                mode='shared',
                stage_roles={str(k): str(v) for k, v in shared_entity.stage_roles.items()},
                frame_roles={int(k): str(v) for k, v in shared_entity.frame_roles.items()},
                active_stage_names=shared_entity.active_stage_names,
                meta={'semantic_mode': 'single_instance_role_switch', 'alias_of': 'shared'},
            )
            role_bindings['object'] = ObjectRoleBinding(
                binding_name='object',
                object_ids=(str(shared_entity.object_id),),
                mode='shared',
                stage_roles={str(k): str(v) for k, v in shared_entity.stage_roles.items()},
                frame_roles={int(k): str(v) for k, v in shared_entity.frame_roles.items()},
                active_stage_names=shared_entity.active_stage_names,
                meta={'semantic_mode': 'single_instance_role_switch', 'alias_of': 'shared'},
            )
            controller.add_object(shared_entity)
            object_instances.append(shared_entity.to_runtime_instance())
    else:
        if target_dynamic_edit_result is not None or target_static_edit_result is not None:
            target_role_result = target_dynamic_edit_result if target_dynamic_edit_result is not None else target_static_edit_result
            target_entity = make_role_geometry_entity(
                object_id='primary_target',
                role='target',
                role_result=target_role_result,
                role_bbox=target_role_bbox,
                source_demo_idx=int(source_demo_idx),
                task_entrypoint=str(task_entrypoint),
                semantic_mode='separate_target_instance',
            )
            entities_by_object_id[str(target_entity.object_id)] = target_entity
            role_bindings['target'] = ObjectRoleBinding(
                binding_name='target',
                object_ids=(str(target_entity.object_id),),
                mode='separate',
                meta={'semantic_mode': 'separate_target_instance'},
            )
            controller.add_object(target_entity)
            object_instances.append(target_entity.to_runtime_instance())

        if object_modeled_edit_result is not None:
            object_entity_instance = entities_by_object_id.get('primary_object', None)
            if object_entity_instance is None:
                object_entity_instance = make_role_geometry_entity(
                    object_id='primary_object',
                    role='object',
                    role_result=object_modeled_edit_result,
                    role_bbox=object_bbox,
                    source_demo_idx=int(source_demo_idx),
                    task_entrypoint=str(task_entrypoint),
                    semantic_mode='separate_object_instance',
                    attachment_state=object_entity.ObjectAttachmentState(
                        attached=False,
                        attached_to='active_robot_arm',
                        source='object_scene_runtime.default_attachment_state',
                        frame_range=None,
                        meta={
                            'semantic_mode': 'separate_object_instance',
                            'task_entrypoint': str(task_entrypoint),
                        },
                    ),
                )
            else:
                object_entity_instance.role_edit_results[str('object')] = object_modeled_edit_result
                object_entity_instance.role_bboxes[str('object')] = object_bbox
                object_entity_instance.semantic_mode = 'separate_object_instance'
                if object_entity_instance.attachment_state is None:
                    object_entity_instance.set_attachment_state(
                        object_entity.ObjectAttachmentState(
                            attached=False,
                            attached_to='active_robot_arm',
                            source='object_scene_runtime.default_attachment_state',
                            frame_range=None,
                            meta={
                                'semantic_mode': 'separate_object_instance',
                                'task_entrypoint': str(task_entrypoint),
                            },
                        )
                    )
            entities_by_object_id[str(object_entity_instance.object_id)] = object_entity_instance
            role_bindings['object'] = ObjectRoleBinding(
                binding_name='object',
                object_ids=(str(object_entity_instance.object_id),),
                mode='separate',
                meta={'semantic_mode': 'separate_object_instance'},
            )
            controller.add_object(object_entity_instance)
            object_instances.append(object_entity_instance.to_runtime_instance())

    return ObjectSceneRuntimeBundle(
        scene_controller=controller,
        object_instances=object_instances,
        registry=ObjectRegistry(
            entities_by_object_id=entities_by_object_id,
            role_bindings=role_bindings,
            semantic_mode=semantic_mode,
        ),
    )


__all__ = [
    'BBHLHammerAttachmentPlanner',
    'BBHLHammerAttachmentPlannerContext',
    'ObjectRegistry',
    'ObjectRoleBinding',
    'ObjectSceneRuntimeBundle',
    'StageRoleBundleContext',
    'build_attachment_planning_result',
    'build_object_scene_runtime_bundle',
    'make_role_geometry_entity',
]
