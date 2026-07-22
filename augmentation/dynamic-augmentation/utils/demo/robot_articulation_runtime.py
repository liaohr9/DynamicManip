"""Shared articulated-robot runtime bridge for task adapters.

This module hosts the runtime glue between generated endpose rows, joint-action
 synthesis, articulated FK materialization, and scene-level robot metadata.
It intentionally avoids task semantics so task adapters can stay focused on
stage intent and request construction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import os

import numpy as np
from termcolor import cprint

from . import articulated_geometry_edit, robot_loader_helper
from ..ik import ik_utils


@dataclass
class RobotArticulationRuntimeState:
    enabled: bool
    resolved_active_arm: str
    cleanup_radius: float
    prev_seed_qpos: np.ndarray | None = None
    asset: articulated_geometry_edit.ArticulatedRoleAsset | None = None
    fk_provider: Any = None
    editor: articulated_geometry_edit.ArticulatedRoleEditor | None = None
    frame_state_count: int = 0
    disabled_reason: str | None = None
    sampled_link_names: list[str] = field(default_factory=list)
    per_frame_endpose_consistency: list[dict[str, Any]] = field(default_factory=list)
    sampling_mode: str = 'full_surface'

    def to_meta_dict(self) -> dict[str, Any]:
        return {
            'enabled': bool(self.enabled),
            'disabled_reason': self.disabled_reason,
            'frame_state_count': int(self.frame_state_count),
            'cleanup_radius': float(self.cleanup_radius),
            'sampling_mode': str(self.sampling_mode),
            'resolved_active_arm': str(self.resolved_active_arm),
            'sampled_link_names': list(self.sampled_link_names),
            'active_arm_visual_filter': {} if self.asset is None else dict(getattr(self.asset, 'meta', {}).get('active_arm_visual_filter', {}) or {}),
            'endpose_consistency_samples': list(self.per_frame_endpose_consistency),
            'robot_import_spec': None if self.asset is None else dict(getattr(self.asset, 'meta', {}).get('robot_import_spec', {}) or {}),
        }


@dataclass(frozen=True)
class RobotArticulationResource:
    active_arm: str
    asset: articulated_geometry_edit.ArticulatedRoleAsset
    fk_provider: Any
    sampled_link_names: tuple[str, ...]
    sampling_mode: str
    robot_import_spec: robot_loader_helper.RobotImportSpec | None = None
    embodiment_config_path: str | None = None
    ee_joint_name: str | None = None
    arm_joint_names: tuple[str, ...] = ()
    gripper_joint_specs: tuple[ik_utils.RoboTwinGripperJointSpec, ...] = ()


def _robot_articulation_cache_key(
    ctx,
    *,
    resolved_active_arm: str,
) -> tuple[Any, ...]:
    import_spec = robot_loader_helper.build_robot_import_spec(ctx, active_arm=str(resolved_active_arm))
    urdf_path = os.path.realpath(str(import_spec.urdf_path))
    active_arm_only = bool(getattr(ctx, 'geometry_enhancement_robot_articulated_active_arm_only', False))
    return (
        str(urdf_path),
        str(resolved_active_arm),
        import_spec.embodiment_config_path,
        import_spec.ee_joint_name,
        tuple(import_spec.arm_joint_names),
        tuple((spec.joint_name, float(spec.multiplier), float(spec.offset)) for spec in import_spec.gripper_joint_specs),
        bool(getattr(ctx, 'geometry_enhancement_robot_articulated_include_gripper', True)),
        bool(getattr(ctx, 'geometry_enhancement_robot_articulated_exclude_camera_branch', True)),
        active_arm_only,
        str(getattr(ctx, 'active_arm', '') if active_arm_only else ''),
        int(getattr(ctx, 'geometry_enhancement_robot_articulated_points_per_link', 512) or 512),
        str(getattr(ctx, 'geometry_enhancement_robot_articulated_sampling_mode', 'full_surface') or 'full_surface'),
        int(getattr(ctx, 'geometry_enhancement_oversample_factor', 4) or 4),
    )


def _link_subtree_names(urdf_tree: ik_utils.URDFKinematicTree, root_link: str) -> set[str]:
    out: set[str] = set()
    stack = [str(root_link)]
    while stack:
        link_name = stack.pop()
        if link_name in out:
            continue
        out.add(link_name)
        for joint_name in urdf_tree.child_joint_names_by_link.get(link_name, ()):
            joint = urdf_tree.joints_by_name.get(joint_name)
            if joint is not None:
                stack.append(str(joint.child_link))
    return out


def _infer_active_arm_visual_include_links(
    ctx,
    import_spec: robot_loader_helper.RobotImportSpec,
    *,
    urdf_path: str,
    resolved_active_arm: str,
) -> tuple[list[str] | None, dict[str, Any]]:
    if not bool(getattr(ctx, 'geometry_enhancement_robot_articulated_active_arm_only', False)):
        return None, {'active_arm_only_filter_enabled': False}

    visual_link_names = {str(name) for name in dict(import_spec.visual_specs_by_link).keys()}
    try:
        urdf_tree = ik_utils.parse_urdf_kinematic_tree(str(urdf_path))
    except Exception as exc:
        return None, {
            'active_arm_only_filter_enabled': True,
            'active_arm_only_filter_status': 'urdf_parse_failed',
            'active_arm_only_filter_error': repr(exc),
        }

    arm_root_link = None
    for joint_name in tuple(import_spec.arm_joint_names):
        joint = urdf_tree.joints_by_name.get(str(joint_name))
        if joint is not None:
            arm_root_link = str(joint.parent_link)
            break
    if arm_root_link is None:
        return None, {
            'active_arm_only_filter_enabled': True,
            'active_arm_only_filter_status': 'missing_arm_root',
        }

    active_arm_subtree = _link_subtree_names(urdf_tree, arm_root_link)
    include_links = active_arm_subtree & visual_link_names

    # ALOHA-agilex 的 URDF 是“移动底盘 + fl/fr/lr/rr 四个手臂”的整机模型。
    # active asset 只保留当前活动手臂和共享底盘；inactive asset 若被任务显式追加，
    # 只保留另一只手臂，避免第二次带入整机底盘/后排手臂造成两组机器人。
    quad_arm_prefixes = ('fl_', 'fr_', 'lr_', 'rr_')
    quad_arm_roots = tuple(
        name
        for name in sorted(visual_link_names)
        if any(name == f'{prefix}base_link' for prefix in quad_arm_prefixes)
    )
    quad_arm_subtree: set[str] = set()
    for root_link in quad_arm_roots:
        quad_arm_subtree.update(_link_subtree_names(urdf_tree, root_link))
    has_quad_arm_prefixes = bool(quad_arm_roots)
    ctx_active_arm = str(getattr(ctx, 'active_arm', resolved_active_arm) or resolved_active_arm).strip().lower()
    include_shared_body = str(resolved_active_arm).strip().lower() == ctx_active_arm
    if has_quad_arm_prefixes and include_shared_body:
        chassis_exclude_keywords = ('castor', 'wheel')
        include_links.update(
            name
            for name in (visual_link_names - quad_arm_subtree)
            if not any(keyword in name.lower() for keyword in chassis_exclude_keywords)
        )
    include_links.difference_update({'camera_base_link', 'camera_link1', 'camera_link2'})

    return sorted(include_links), {
        'active_arm_only_filter_enabled': True,
        'active_arm_only_filter_status': 'ok',
        'active_arm_root_link': str(arm_root_link),
        'active_arm_only_quad_arm_roots': list(quad_arm_roots),
        'active_arm_only_include_shared_body': bool(has_quad_arm_prefixes and include_shared_body),
        'active_arm_only_include_count': int(len(include_links)),
    }


def _build_robot_articulation_resource(
    ctx,
    *,
    resolved_active_arm: str,
) -> RobotArticulationResource:
    import_spec = robot_loader_helper.build_robot_import_spec(ctx, active_arm=str(resolved_active_arm))
    urdf_path = str(import_spec.urdf_path)
    include_gripper = bool(getattr(ctx, 'geometry_enhancement_robot_articulated_include_gripper', True))
    exclude_camera = bool(getattr(ctx, 'geometry_enhancement_robot_articulated_exclude_camera_branch', True))
    exclude_link_names = []
    # ALOHA URDF 里 camera_base_link/camera_link1/camera_link2 是固定在机身上的
    # head-camera 外壳，不是 active wrist camera；始终排除，避免虚拟 head_camera 拍到它。
    exclude_link_names.extend(['camera_base_link', 'camera_link1', 'camera_link2'])
    if exclude_camera:
        exclude_link_names.extend(['camera_base', 'camera', 'camera_mount', 'left_camera', 'right_camera'])
    if not include_gripper:
        exclude_link_names.extend(['link7', 'link8', 'piper_description_v100_link7', 'piper_description_v100_link8'])

    sampling_mode = str(getattr(ctx, 'geometry_enhancement_robot_articulated_sampling_mode', 'full_surface') or 'full_surface')
    include_link_names, active_arm_filter_meta = _infer_active_arm_visual_include_links(
        ctx,
        import_spec,
        urdf_path=urdf_path,
        resolved_active_arm=str(resolved_active_arm),
    )
    import_meta = import_spec.to_meta_dict()
    ee_link_name = import_spec.move_group or str(getattr(ctx, 'ik_end_link_name', '') or '')
    asset = articulated_geometry_edit.build_articulated_role_asset_from_urdf_visuals(
        'robot_active_arm',
        urdf_path,
        include_link_names=include_link_names,
        exclude_link_names=exclude_link_names,
        joint_names=import_spec.arm_joint_names,
        active_arm=str(resolved_active_arm),
        default_sample_count=int(getattr(ctx, 'geometry_enhancement_robot_articulated_points_per_link', 512) or 512),
        sampling_mode=sampling_mode,
        oversample_factor=int(getattr(ctx, 'geometry_enhancement_oversample_factor', 4) or 4),
        ctx=ctx,
        link_visual_specs=import_spec.visual_specs_by_link,
        robot_import_spec=import_spec,
        meta={
            'ee_link_name': str(ee_link_name),
            'ee_joint_name': import_spec.ee_joint_name,
            'urdf_path': str(urdf_path),
            'embodiment_config_path': import_spec.embodiment_config_path,
            'arm_joint_names': list(import_spec.arm_joint_names),
            'gripper_joint_specs': import_meta.get('gripper_joint_specs', []),
            'gripper_scale': import_meta.get('gripper_scale', None),
            'link_name_aliases': dict(import_spec.link_name_aliases),
            'robot_import_spec': import_meta,
            'active_arm_visual_filter': dict(active_arm_filter_meta),
        },
    )
    return RobotArticulationResource(
        active_arm=str(resolved_active_arm),
        asset=asset,
        fk_provider=articulated_geometry_edit.build_demogen_articulated_fk_provider(ctx=ctx),
        sampled_link_names=tuple(asset.link_names()),
        sampling_mode=sampling_mode,
        robot_import_spec=import_spec,
        embodiment_config_path=import_spec.embodiment_config_path,
        ee_joint_name=import_spec.ee_joint_name,
        arm_joint_names=tuple(import_spec.arm_joint_names),
        gripper_joint_specs=tuple(import_spec.gripper_joint_specs),
    )


def get_cached_robot_articulation_resource(
    ctx,
    *,
    resolved_active_arm: str,
) -> RobotArticulationResource:
    cache = getattr(ctx, '_robot_articulation_resource_cache', None)
    if cache is None or not isinstance(cache, dict):
        cache = {}
        setattr(ctx, '_robot_articulation_resource_cache', cache)

    key = _robot_articulation_cache_key(ctx, resolved_active_arm=str(resolved_active_arm))
    resource = cache.get(key, None)
    if resource is None:
        resource = _build_robot_articulation_resource(
            ctx,
            resolved_active_arm=str(resolved_active_arm),
        )
        cache[key] = resource
    return resource


def init_robot_articulation_runtime(
    ctx,
    *,
    enabled: bool,
    resolved_active_arm: str,
    seed_qpos: np.ndarray | None,
    fail_hard: bool = False,
    strict: bool = False,
) -> RobotArticulationRuntimeState:
    runtime = RobotArticulationRuntimeState(
        enabled=False,
        resolved_active_arm=str(resolved_active_arm),
        cleanup_radius=float(getattr(ctx, 'geometry_enhancement_robot_source_cleanup_radius', 0.015) or 0.015),
        prev_seed_qpos=None if seed_qpos is None else np.asarray(seed_qpos, dtype=np.float32).copy(),
        sampling_mode=str(getattr(ctx, 'geometry_enhancement_robot_articulated_sampling_mode', 'full_surface') or 'full_surface'),
    )
    if not bool(enabled):
        runtime.disabled_reason = 'disabled_by_config'
        return runtime

    try:
        resource = get_cached_robot_articulation_resource(
            ctx,
            resolved_active_arm=str(resolved_active_arm),
        )
        runtime.enabled = True
        runtime.asset = resource.asset
        runtime.fk_provider = resource.fk_provider
        runtime.editor = articulated_geometry_edit.ArticulatedRoleEditor(ctx, fk_provider=resource.fk_provider)
        runtime.sampled_link_names = list(resource.sampled_link_names)
        runtime.sampling_mode = str(resource.sampling_mode)
        return runtime
    except Exception as exc:
        if fail_hard or strict:
            raise
        runtime.disabled_reason = f'init_failed:{exc!r}'
        cprint(f"[WARN] robot articulated enhancement 初始化失败，回退旧 scene merge：{exc}", 'yellow')
        return runtime


def compose_generated_endpose_row(
    source_endpose_row: np.ndarray,
    ee_slice: slice,
    new_end_pose_xyz: np.ndarray,
) -> np.ndarray:
    row = np.asarray(source_endpose_row, dtype=np.float32).copy()
    row[ee_slice] = np.asarray(new_end_pose_xyz, dtype=np.float32).reshape(-1)
    return row


def _materialize_single_articulated_frame_state(
    runtime: RobotArticulationRuntimeState,
    *,
    frame_idx: int,
    joint_row: np.ndarray,
    attachment: str,
    endpose_row: np.ndarray | None = None,
    base_world_pose: np.ndarray | None = None,
    meta: dict[str, Any] | None = None,
):
    if runtime.asset is None or runtime.editor is None:
        return None

    joint_state_schedule = np.asarray(joint_row, dtype=np.float32).reshape(1, -1)
    spec_meta = dict(meta or {})
    if endpose_row is not None:
        spec_meta['expected_endpose_schedule'] = np.asarray(endpose_row, dtype=np.float32).reshape(1, -1)
    spec = articulated_geometry_edit.ArticulatedRoleEditSpec(
        role=str(runtime.asset.role),
        frame_count=1,
        edit_mode='joint_state_schedule',
        joint_state_schedule=joint_state_schedule,
        base_pose_schedule=(None if base_world_pose is None else np.asarray(base_world_pose, dtype=np.float32).reshape(1, 4, 4)),
        attachment=str(attachment),
        meta=spec_meta,
    )
    link_transforms, fk_meta = runtime.editor._resolve_fk_link_transforms(runtime.asset, spec, frame_idx=0)
    frame_meta = {str(k): v for k, v in spec_meta.items() if str(k) != 'expected_endpose_schedule'}
    state = runtime.editor.materialize_frame_state(
        runtime.asset,
        frame_idx=int(frame_idx),
        link_world_from_local=link_transforms,
        base_world_pose=base_world_pose,
        meta={
            'edit_mode': 'joint_state_schedule',
            'attachment': str(attachment),
            **frame_meta,
            **fk_meta,
        },
    )
    return state


def synthesize_robot_frame_states(
    ctx,
    runtime: RobotArticulationRuntimeState,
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
    if not bool(runtime.enabled):
        return []
    if runtime.asset is None or runtime.fk_provider is None or runtime.editor is None:
        return []

    endpose_row = compose_generated_endpose_row(
        source_endpose_row,
        ee_slice,
        new_end_pose_xyz,
    )
    try:
        if joint_action_row_override is not None:
            joint_row = np.asarray(joint_action_row_override, dtype=np.float32).reshape(-1)
        else:
            use_generated_seed = runtime.prev_seed_qpos is not None
            seed_qpos = runtime.prev_seed_qpos if use_generated_seed else source_seed_qpos
            try:
                joint_action_vec, _joint_parts = ctx._synth_joint_action_vector_from_endpose(
                    np.asarray(endpose_row, dtype=np.float32)[None, :],
                    init_qpos=seed_qpos,
                    active_arm=runtime.resolved_active_arm,
                )
            except Exception:
                if use_generated_seed and source_seed_qpos is not None:
                    joint_action_vec, _joint_parts = ctx._synth_joint_action_vector_from_endpose(
                        np.asarray(endpose_row, dtype=np.float32)[None, :],
                        init_qpos=source_seed_qpos,
                        active_arm=runtime.resolved_active_arm,
                    )
                else:
                    raise
            joint_row = np.asarray(joint_action_vec[0], dtype=np.float32)
        if gripper_value_override is not None and joint_row.shape[0] >= 7:
            joint_row = np.asarray(joint_row, dtype=np.float32).reshape(-1).copy()
            joint_row[6] = float(gripper_value_override)
        materialize_meta = {
            'joint_action_row': np.asarray(joint_row, dtype=np.float32).reshape(-1).tolist(),
            **({} if joint_action_source is None else {'joint_action_source': str(joint_action_source)}),
            **({} if gripper_value_override is None else {'gripper_value_override': float(gripper_value_override)}),
        }
        frame_state = _materialize_single_articulated_frame_state(
            runtime,
            frame_idx=int(frame_idx),
            joint_row=joint_row,
            attachment='bbhl-generated-endpose-joint-action',
            endpose_row=endpose_row,
            meta=materialize_meta,
        )
        if frame_state is None:
            return []
        runtime.prev_seed_qpos = joint_row.copy()
        runtime.frame_state_count += 1
        endpose_consistency = frame_state.meta.get('endpose_consistency', None)
        if endpose_consistency is not None:
            runtime.per_frame_endpose_consistency.append({
                'frame_idx': int(frame_idx),
                **dict(endpose_consistency),
            })
        return [frame_state]
    except Exception as exc:
        if fail_hard or strict:
            rpy_slice = slice(10, 13) if str(runtime.resolved_active_arm) == 'right' else slice(3, 6)
            xyz_slice = slice(7, 10) if str(runtime.resolved_active_arm) == 'right' else slice(0, 3)
            raise RuntimeError(
                'ROBOT_ARTICULATION_RUNTIME_SYNTH_FAIL: '
                f'frame_idx={int(frame_idx)}, active_arm={runtime.resolved_active_arm}, '
                f'backend={getattr(ctx, "joint_action_synth_backend", None)}, '
                f'endpose_xyz={np.asarray(endpose_row[xyz_slice], dtype=np.float32).tolist()}, '
                f'endpose_rpy={np.asarray(endpose_row[rpy_slice], dtype=np.float32).tolist()}, '
                f'prev_seed_exists={runtime.prev_seed_qpos is not None}'
            ) from exc
        runtime.enabled = False
        runtime.disabled_reason = f'frame_{int(frame_idx)}_failed:{exc!r}'
        cprint(f"[WARN] robot articulated enhancement 在 frame={frame_idx} 失败，后续回退旧 scene merge：{exc}", 'yellow')
        return []


def materialize_robot_frame_state_from_joint_state(
    ctx,
    *,
    active_arm: str,
    joint_state_row: np.ndarray,
    frame_idx: int = 0,
    base_world_pose: np.ndarray | None = None,
):
    resource = get_cached_robot_articulation_resource(
        ctx,
        resolved_active_arm=str(active_arm),
    )
    runtime = RobotArticulationRuntimeState(
        enabled=True,
        resolved_active_arm=str(active_arm),
        cleanup_radius=float(getattr(ctx, 'geometry_enhancement_robot_source_cleanup_radius', 0.015) or 0.015),
        asset=resource.asset,
        fk_provider=resource.fk_provider,
        editor=articulated_geometry_edit.ArticulatedRoleEditor(ctx, fk_provider=resource.fk_provider),
        sampled_link_names=list(resource.sampled_link_names),
        sampling_mode=str(resource.sampling_mode),
    )
    return _materialize_single_articulated_frame_state(
        runtime,
        frame_idx=int(frame_idx),
        joint_row=np.asarray(joint_state_row, dtype=np.float32),
        attachment='source-joint-action-static-arm',
        base_world_pose=base_world_pose,
        meta={
            'source': 'source_joint_action_row',
            'frame_idx': int(frame_idx),
        },
    )


__all__ = [
    'RobotArticulationResource',
    'RobotArticulationRuntimeState',
    'compose_generated_endpose_row',
    'get_cached_robot_articulation_resource',
    'init_robot_articulation_runtime',
    'materialize_robot_frame_state_from_joint_state',
    'synthesize_robot_frame_states',
]