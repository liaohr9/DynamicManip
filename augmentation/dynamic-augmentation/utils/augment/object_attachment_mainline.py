from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping

import numpy as np

from utils.demo import geometry_enhancement
from utils.ik import ik_utils


SourceFrameResolver = Callable[[int], int]


@dataclass(frozen=True)
class OutputFrameRotationSchedule:
    """标记传入的旋转表已经是输出帧索引，而不是源帧索引。"""
    schedule: np.ndarray

    def __array__(self, dtype=None):
        return np.asarray(self.schedule, dtype=dtype)


def extract_active_gripper_schedule(
    *,
    ctx,
    parsed_source,
    source_demo: Mapping[str, Any] | None,
    resolved_active_arm: str,
) -> tuple[np.ndarray | None, str]:
    parsed_schedule = getattr(parsed_source, 'source_gripper_schedule', None)
    if parsed_schedule is not None:
        arr = np.asarray(parsed_schedule, dtype=np.float32).reshape(-1)
        if arr.size > 0:
            return arr, 'parsed_source.source_gripper_schedule'

    if source_demo is not None:
        end_pose = source_demo.get('end_pose', None)
        if end_pose is not None:
            arr = np.asarray(end_pose, dtype=np.float32)
            if arr.ndim == 2:
                if resolved_active_arm == 'left' and arr.shape[1] >= 7:
                    return np.asarray(arr[:, 6], dtype=np.float32), 'source_demo.end_pose'
                if resolved_active_arm == 'right' and arr.shape[1] >= 14:
                    return np.asarray(arr[:, 13], dtype=np.float32), 'source_demo.end_pose'

        joint_action = source_demo.get('joint_action', None)
        joint_action_source = 'source_demo.joint_action'
        if isinstance(joint_action, dict):
            joint_action = joint_action.get('vector', None)
            joint_action_source = 'source_demo.joint_action.vector'
        if joint_action is not None:
            arr = np.asarray(joint_action, dtype=np.float32)
            if arr.ndim == 2:
                arm_dof = int(len(getattr(ctx, 'ik_revolute_joint_names', []) or []))
                if arm_dof <= 0:
                    arm_dof = 7
                dual_size = arm_dof * 2 + 2
                if arr.shape[1] == arm_dof + 1:
                    return np.asarray(arr[:, arm_dof], dtype=np.float32), joint_action_source
                if arr.shape[1] >= dual_size:
                    if resolved_active_arm == 'left':
                        return np.asarray(arr[:, arm_dof], dtype=np.float32), joint_action_source
                    return np.asarray(arr[:, dual_size - 1], dtype=np.float32), joint_action_source
                if arr.shape[1] > arm_dof:
                    return np.asarray(arr[:, arm_dof], dtype=np.float32), joint_action_source

        joint_state = source_demo.get('joint_state', None)
        joint_state_source = 'source_demo.joint_state'
        if isinstance(joint_state, dict):
            joint_state = joint_state.get('vector', None)
            joint_state_source = 'source_demo.joint_state.vector'
        if joint_state is not None:
            arr = np.asarray(joint_state, dtype=np.float32)
            if arr.ndim == 2:
                if arr.shape[1] == 7:
                    return np.asarray(arr[:, 6], dtype=np.float32), joint_state_source
                if resolved_active_arm == 'left' and arr.shape[1] >= 7:
                    return np.asarray(arr[:, 6], dtype=np.float32), joint_state_source
                if resolved_active_arm == 'right' and arr.shape[1] >= 14:
                    return np.asarray(arr[:, 13], dtype=np.float32), joint_state_source

    ctx_joint_state = getattr(ctx, '_source_joint_state', None)
    if ctx_joint_state is not None:
        arr = np.asarray(ctx_joint_state, dtype=np.float32)
        if arr.ndim == 2:
            frame_count = 0
            if source_demo is not None and source_demo.get('end_pose', None) is not None:
                frame_count = int(np.asarray(source_demo.get('end_pose')).shape[0])
            if frame_count > 0 and arr.shape[0] != frame_count:
                demo_idx = int(getattr(parsed_source, 'source_demo_idx', 0) or 0)
                episode_ends = getattr(getattr(ctx, 'replay_buffer', None), 'meta', {}).get('episode_ends', None)
                if episode_ends is not None:
                    ends = np.asarray(episode_ends, dtype=np.int64).reshape(-1)
                    if 0 <= demo_idx < ends.shape[0]:
                        start = 0 if demo_idx == 0 else int(ends[demo_idx - 1])
                        end = int(ends[demo_idx])
                        arr = arr[start:end]
            # 真机单臂源常只有 7 维 joint_state；这里作为 attachment 的最后兜底，
            # 只取夹爪列，不改变上游是否优先使用 joint_action 的策略。
            if arr.shape[1] == 7:
                return np.asarray(arr[:, 6], dtype=np.float32), 'ctx._source_joint_state'
            if resolved_active_arm == 'left' and arr.shape[1] >= 7:
                return np.asarray(arr[:, 6], dtype=np.float32), 'ctx._source_joint_state'
            if resolved_active_arm == 'right' and arr.shape[1] >= 14:
                return np.asarray(arr[:, 13], dtype=np.float32), 'ctx._source_joint_state'

    return None, 'missing'


def compute_object_attach_start_frame(*, stage_plan, gripper_schedule: np.ndarray | None) -> int:
    explicit_attach = getattr(stage_plan, 'grasp_attach_start', None)
    if explicit_attach is not None:
        return int(explicit_attach)
    default_attach = int(stage_plan.skill_1.start) if getattr(stage_plan, 'skill_1', None) is not None else int(stage_plan.motion_1.end)
    if getattr(stage_plan, 'skill_1', None) is None or gripper_schedule is None:
        return default_attach

    start = int(stage_plan.skill_1.start)
    end = int(stage_plan.skill_1.end)
    skill_values = np.asarray(gripper_schedule[start:end], dtype=np.float32)
    if skill_values.ndim != 1 or skill_values.size == 0:
        return default_attach
    finite_mask = np.isfinite(skill_values)
    if not np.any(finite_mask):
        return default_attach

    finite_idx = np.where(finite_mask)[0]
    finite_values = skill_values[finite_mask]
    start_val = float(finite_values[0])
    end_val = float(finite_values[-1])
    value_range = float(np.max(finite_values) - np.min(finite_values))
    tol = max(1e-3, value_range * 0.05)

    if end_val <= start_val:
        target = float(np.min(finite_values))
        candidate_local = next((int(idx) for idx, value in zip(finite_idx.tolist(), finite_values.tolist()) if float(value) <= target + tol), None)
    else:
        target = float(np.max(finite_values))
        candidate_local = next((int(idx) for idx, value in zip(finite_idx.tolist(), finite_values.tolist()) if float(value) >= target - tol), None)

    if candidate_local is None:
        return default_attach
    return int(start + candidate_local)


def _quat_wxyz_to_rot(q: np.ndarray) -> np.ndarray | None:
    quat = np.asarray(q, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(quat))
    if norm <= 1e-12 or not np.all(np.isfinite(quat)):
        return None
    return ik_utils.quat2mat(quat / norm).astype(np.float32)


def _fill_rotation_schedule_from_values(
    schedule: np.ndarray,
    values: np.ndarray | None,
    *,
    source: str,
    rotation_format: str = 'auto',
) -> tuple[np.ndarray, str] | None:
    if values is None:
        return None
    arr = np.asarray(values, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] <= 0:
        return None
    usable = min(int(schedule.shape[0]), int(arr.shape[0]))
    if usable <= 0:
        return schedule.astype(np.float32), source
    if arr.shape[1] == 4:
        quat_format = str(rotation_format or 'quat_wxyz').strip().lower()
        for frame_idx in range(usable):
            quat = np.asarray(arr[int(frame_idx), :4], dtype=np.float32)
            if quat_format == 'quat_xyzw':
                quat = np.asarray([quat[3], quat[0], quat[1], quat[2]], dtype=np.float32)
            rot = _quat_wxyz_to_rot(quat)
            if rot is None:
                continue
            schedule[int(frame_idx)] = rot
        return schedule.astype(np.float32), f'{source}.{quat_format if quat_format in {"quat_wxyz", "quat_xyzw"} else "quat_wxyz"}'
    if arr.shape[1] >= 3:
        for frame_idx in range(usable):
            rpy = np.asarray(arr[int(frame_idx), :3], dtype=np.float64).reshape(3)
            if not np.all(np.isfinite(rpy)):
                continue
            schedule[int(frame_idx)] = ik_utils.euler_xyz_to_rot(float(rpy[0]), float(rpy[1]), float(rpy[2])).astype(np.float32)
        return schedule.astype(np.float32), f'{source}.rpy'
    return None


def extract_active_ee_rotation_schedule(
    *,
    parsed_source,
    source_demo: Mapping[str, Any] | None,
    resolved_active_arm: str,
) -> tuple[np.ndarray, str]:
    frame_count = 0
    if source_demo is not None:
        point_cloud = source_demo.get('point_cloud', None)
        if point_cloud is not None:
            frame_count = int(len(point_cloud))
    schedule = np.repeat(np.eye(3, dtype=np.float32)[None, ...], max(frame_count, 0), axis=0)

    parsed_rotation_schedule = getattr(parsed_source, 'source_ee_rotation_schedule', None)
    rotation_format = str(getattr(parsed_source, 'source_endpose_rotation_format', '') or '').strip().lower()
    filled = _fill_rotation_schedule_from_values(
        schedule,
        parsed_rotation_schedule,
        source='parsed_source.source_ee_rotation_schedule',
        rotation_format=rotation_format,
    )
    if filled is not None:
        return filled

    if source_demo is None:
        return schedule.astype(np.float32), 'identity'

    end_pose = source_demo.get('end_pose', None)
    if end_pose is None:
        return schedule.astype(np.float32), 'identity'

    arr = np.asarray(end_pose, dtype=np.float32)
    if arr.ndim != 2:
        return schedule.astype(np.float32), 'identity'

    quat_mode = rotation_format in {'quat_wxyz', 'quat_xyzw'}
    if arr.shape[1] == 7:
        values = np.asarray(arr[:, 3:7] if quat_mode else arr[:, 3:6], dtype=np.float32)
    elif resolved_active_arm == 'left':
        if quat_mode:
            if arr.shape[1] < 7:
                return schedule.astype(np.float32), 'identity'
            values = np.asarray(arr[:, 3:7], dtype=np.float32)
        else:
            if arr.shape[1] < 6:
                return schedule.astype(np.float32), 'identity'
            values = np.asarray(arr[:, 3:6], dtype=np.float32)
    else:
        if quat_mode:
            if arr.shape[1] < 14:
                return schedule.astype(np.float32), 'identity'
            values = np.asarray(arr[:, 10:14], dtype=np.float32)
        else:
            if arr.shape[1] < 13:
                return schedule.astype(np.float32), 'identity'
            values = np.asarray(arr[:, 10:13], dtype=np.float32)

    filled = _fill_rotation_schedule_from_values(schedule, values, source='source_demo.end_pose', rotation_format=rotation_format)
    if filled is not None:
        return filled
    return schedule.astype(np.float32), 'identity'


def resolve_modeled_object_contact_point_local(
    ctx,
    *,
    modeled_object=None,
    asset=None,
    role: str = 'object',
) -> np.ndarray | None:
    enhancement_result = getattr(modeled_object, 'enhancement_result', None)
    mesh_name = ''
    world_transform = None
    if enhancement_result is not None:
        mesh_name = str(getattr(enhancement_result, 'mesh_name', '') or '')
        world_transform = getattr(enhancement_result, 'world_transform', None)
    if not mesh_name and asset is not None:
        mesh_name = str((getattr(asset, 'meta', {}) or {}).get('mesh_name', '') or '')
    if not mesh_name:
        mesh_name = str((getattr(ctx, 'geometry_enhancement_mesh_names', {}) or {}).get(str(role), '') or '')
    if not mesh_name:
        return None

    enhancer = getattr(ctx, '_geometry_enhancer', None)
    if enhancer is None:
        enhancer = geometry_enhancement.GeometryEnhancer(ctx)
        setattr(ctx, '_geometry_enhancer', enhancer)

    try:
        mesh_asset = enhancer.get_mesh_asset(mesh_name)
    except Exception:
        return None

    metadata = dict(getattr(mesh_asset, 'metadata', {}) or {})
    contact_poses = list(metadata.get('contact_points_pose', []) or [])
    if not contact_poses:
        return None

    try:
        contact_pose = np.asarray(contact_poses[0], dtype=np.float64)
        if contact_pose.shape != (4, 4):
            return None
        contact_xyz_raw = np.asarray(contact_pose[:3, 3], dtype=np.float64).reshape(3)
        scale = np.asarray(metadata.get('scale', [1.0, 1.0, 1.0]), dtype=np.float64).reshape(3)
        contact_xyz_scaled = contact_xyz_raw * scale
        transform_matrix = np.asarray(metadata.get('transform_matrix', np.eye(4)), dtype=np.float64)
        if transform_matrix.shape != (4, 4):
            transform_matrix = np.eye(4, dtype=np.float64)
        contact_xyz_mesh_local = ik_utils.make_transform(translation=contact_xyz_scaled)[:3, 3]
        contact_xyz_mesh_local = (transform_matrix @ np.concatenate([contact_xyz_mesh_local, np.ones((1,), dtype=np.float64)], axis=0))[:3]
        if world_transform is None:
            contact_xyz_local = contact_xyz_mesh_local
        else:
            world_transform = np.asarray(world_transform, dtype=np.float64)
            if world_transform.shape != (4, 4):
                return None
            contact_xyz_local = (world_transform @ np.concatenate([contact_xyz_mesh_local, np.ones((1,), dtype=np.float64)], axis=0))[:3]
        if not np.all(np.isfinite(contact_xyz_local)):
            return None
        return np.asarray(contact_xyz_local, dtype=np.float32)
    except Exception:
        return None


@dataclass(frozen=True)
class ObjectAttachmentScheduleResult:
    transform_schedule: np.ndarray
    object_center_world_schedule: np.ndarray
    object_world_rotation_schedule: np.ndarray
    contact_world_xyz_schedule: np.ndarray


def build_object_attachment_schedule(
    *,
    generated_ee_xyz_schedule: np.ndarray,
    object_contact_point_local: np.ndarray,
    object_center_local: np.ndarray,
    object_attach_start_frame: int,
    active_ee_rotation_schedule: np.ndarray,
    stage_plan,
    source_frame_idx_for_output_frame: SourceFrameResolver | None = None,
) -> ObjectAttachmentScheduleResult:
    generated_ee_xyz_schedule = np.asarray(generated_ee_xyz_schedule, dtype=np.float32)
    frame_count = int(generated_ee_xyz_schedule.shape[0])
    transform_schedule = np.repeat(np.eye(4, dtype=np.float32)[None, ...], int(frame_count), axis=0)
    object_center_world_schedule = np.zeros((int(frame_count), 3), dtype=np.float32)
    object_world_rotation_schedule = np.repeat(np.eye(3, dtype=np.float32)[None, ...], int(frame_count), axis=0)
    contact_world_xyz_schedule = np.zeros((int(frame_count), 3), dtype=np.float32)
    if frame_count <= 0:
        return ObjectAttachmentScheduleResult(
            transform_schedule=transform_schedule.astype(np.float32),
            object_center_world_schedule=object_center_world_schedule.astype(np.float32),
            object_world_rotation_schedule=object_world_rotation_schedule.astype(np.float32),
            contact_world_xyz_schedule=contact_world_xyz_schedule.astype(np.float32),
        )

    contact_point_local = np.asarray(object_contact_point_local, dtype=np.float32).reshape(3)
    center_local = np.asarray(object_center_local, dtype=np.float32).reshape(3)
    grasp_initial_translation = np.zeros((3,), dtype=np.float32)
    rotation_schedule_is_output_frame = isinstance(active_ee_rotation_schedule, OutputFrameRotationSchedule)
    active_ee_rotation_schedule = np.asarray(active_ee_rotation_schedule, dtype=np.float32)
    if active_ee_rotation_schedule.ndim != 3 or active_ee_rotation_schedule.shape[1:] != (3, 3) or active_ee_rotation_schedule.shape[0] <= 0:
        active_ee_rotation_schedule = np.repeat(np.eye(3, dtype=np.float32)[None, ...], int(frame_count), axis=0)

    def _make_world_transform(translation: np.ndarray, rotation: np.ndarray | None = None) -> np.ndarray:
        transform = ik_utils.make_transform(
            translation=np.asarray(translation, dtype=np.float32).reshape(3),
            rotation=None if rotation is None else np.asarray(rotation, dtype=np.float32).reshape(3, 3),
        )
        return np.asarray(transform, dtype=np.float32)

    def _ee_rotation_for_output_frame(frame_idx: int) -> np.ndarray:
        if rotation_schedule_is_output_frame or source_frame_idx_for_output_frame is None:
            idx = int(np.clip(int(frame_idx), 0, active_ee_rotation_schedule.shape[0] - 1))
        else:
            src_idx = int(source_frame_idx_for_output_frame(int(frame_idx)))
            idx = int(np.clip(int(src_idx), 0, active_ee_rotation_schedule.shape[0] - 1))
        return np.asarray(active_ee_rotation_schedule[idx], dtype=np.float32).reshape(3, 3)

    def _fill_frame(frame_idx: int, translation: np.ndarray, rotation: np.ndarray | None = None, *, contact_world_xyz: np.ndarray | None = None):
        idx = int(frame_idx)
        if not (0 <= idx < frame_count):
            return
        rot = np.eye(3, dtype=np.float32) if rotation is None else np.asarray(rotation, dtype=np.float32).reshape(3, 3)
        trans = np.asarray(translation, dtype=np.float32).reshape(3)
        transform_schedule[idx] = _make_world_transform(trans, rot)
        object_world_rotation_schedule[idx] = rot
        object_center_world_schedule[idx] = np.asarray(trans + rot @ center_local, dtype=np.float32)
        if contact_world_xyz is None:
            contact_world_xyz_schedule[idx] = np.asarray(trans + rot @ contact_point_local, dtype=np.float32)
        else:
            contact_world_xyz_schedule[idx] = np.asarray(contact_world_xyz, dtype=np.float32).reshape(3)

    if getattr(stage_plan, 'motion_1', None) is not None:
        for source_frame_idx in range(int(stage_plan.motion_1.start), int(stage_plan.motion_1.end)):
            _fill_frame(int(source_frame_idx), grasp_initial_translation)

    attach_frame = int(np.clip(int(object_attach_start_frame), 0, max(int(frame_count) - 1, 0)))
    object_contact_world_before_attach = contact_point_local + grasp_initial_translation
    if getattr(stage_plan, 'skill_1', None) is not None:
        pre_attach_end = min(max(attach_frame, int(stage_plan.skill_1.start)), int(stage_plan.skill_1.end))
        for source_frame_idx in range(int(stage_plan.skill_1.start), int(pre_attach_end)):
            _fill_frame(int(source_frame_idx), grasp_initial_translation)

    ee_anchor_xyz = np.asarray(generated_ee_xyz_schedule[int(attach_frame)], dtype=np.float32).reshape(3)
    skill1_attach_contact_offset = np.asarray(object_contact_world_before_attach - ee_anchor_xyz, dtype=np.float32)
    ee_anchor_rot = _ee_rotation_for_output_frame(int(attach_frame))
    object_world_rot_before_attach = np.eye(3, dtype=np.float32)
    skill1_attach_rot_offset = np.asarray(object_world_rot_before_attach @ ee_anchor_rot.T, dtype=np.float32)

    for frame_idx in range(int(attach_frame), int(frame_count)):
        generated_xyz = np.asarray(generated_ee_xyz_schedule[int(frame_idx)], dtype=np.float32)
        if generated_xyz.shape[0] != 3 or not np.all(np.isfinite(generated_xyz)):
            continue
        ee_rot = _ee_rotation_for_output_frame(int(frame_idx))
        object_world_rot = np.asarray(ee_rot @ skill1_attach_rot_offset, dtype=np.float32)
        contact_world_xyz = np.asarray(generated_xyz + skill1_attach_contact_offset, dtype=np.float32)
        object_translation = np.asarray(contact_world_xyz - object_world_rot @ contact_point_local, dtype=np.float32)
        _fill_frame(int(frame_idx), object_translation, object_world_rot, contact_world_xyz=contact_world_xyz)

    return ObjectAttachmentScheduleResult(
        transform_schedule=transform_schedule.astype(np.float32),
        object_center_world_schedule=object_center_world_schedule.astype(np.float32),
        object_world_rotation_schedule=object_world_rotation_schedule.astype(np.float32),
        contact_world_xyz_schedule=contact_world_xyz_schedule.astype(np.float32),
    )


def build_object_transform_schedule(
    *,
    generated_ee_xyz_schedule: np.ndarray,
    object_contact_point_local: np.ndarray,
    object_attach_start_frame: int,
    active_ee_rotation_schedule: np.ndarray,
    stage_plan,
    source_frame_idx_for_output_frame: SourceFrameResolver | None = None,
) -> np.ndarray:
    attachment_result = build_object_attachment_schedule(
        generated_ee_xyz_schedule=generated_ee_xyz_schedule,
        object_contact_point_local=object_contact_point_local,
        object_center_local=np.asarray(object_contact_point_local, dtype=np.float32),
        object_attach_start_frame=object_attach_start_frame,
        active_ee_rotation_schedule=active_ee_rotation_schedule,
        stage_plan=stage_plan,
        source_frame_idx_for_output_frame=source_frame_idx_for_output_frame,
    )
    return np.asarray(attachment_result.transform_schedule, dtype=np.float32)
