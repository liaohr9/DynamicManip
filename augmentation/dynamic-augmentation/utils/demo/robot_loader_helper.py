"""RoboTwin-style robot import helpers for DynamicAug articulated robots.

这个模块只负责把“当前 active arm 应该怎样解释 URDF”收口成一个窄的
RobotImportSpec。task/runtime/render 后续都消费这份 spec，避免左右臂、
assembly v100 命名、gripper mimic、visual origin 各处各猜一遍。
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
import xml.etree.ElementTree as ET
from typing import Any, Mapping

import yaml

from ..ik import ik_utils


@dataclass(frozen=True)
class RobotImportSpec:
    active_arm: str
    urdf_path: str
    embodiment_config_path: str | None
    move_group: str | None
    ee_joint_name: str | None
    arm_joint_names: tuple[str, ...]
    gripper_joint_specs: tuple[ik_utils.RoboTwinGripperJointSpec, ...]
    gripper_scale: tuple[float, float] | None
    visual_specs_by_link: Mapping[str, ik_utils.URDFLinkVisualMeshSpec]
    collision_specs_by_link: Mapping[str, tuple[dict[str, Any], ...]] = field(default_factory=dict)
    link_name_aliases: Mapping[str, str] = field(default_factory=dict)
    meta: Mapping[str, Any] = field(default_factory=dict)

    def to_meta_dict(self) -> dict[str, Any]:
        visual_summary = {
            str(link_name): _visual_spec_to_dict(spec)
            for link_name, spec in dict(self.visual_specs_by_link).items()
        }
        collision_summary = {
            str(link_name): [dict(item) for item in tuple(items)]
            for link_name, items in dict(self.collision_specs_by_link).items()
        }
        return {
            'active_arm': str(self.active_arm),
            'urdf_path': str(self.urdf_path),
            'embodiment_config_path': self.embodiment_config_path,
            'move_group': self.move_group,
            'ee_joint_name': self.ee_joint_name,
            'arm_joint_names': list(self.arm_joint_names),
            'gripper_joint_specs': [
                {
                    'joint_name': str(spec.joint_name),
                    'multiplier': float(spec.multiplier),
                    'offset': float(spec.offset),
                }
                for spec in self.gripper_joint_specs
            ],
            'gripper_scale': None if self.gripper_scale is None else [float(self.gripper_scale[0]), float(self.gripper_scale[1])],
            'visual_specs_by_link': visual_summary,
            'collision_specs_by_link': collision_summary,
            'link_name_aliases': dict(self.link_name_aliases),
            'meta': dict(self.meta),
        }


def _resolve_abs_path(path: str, *, base_dir: str | None = None) -> str:
    expanded = os.path.expanduser(str(path))
    if not os.path.isabs(expanded) and base_dir is not None:
        expanded = os.path.join(str(base_dir), expanded)
    return os.path.realpath(expanded)


def _side_index(active_arm: str) -> int:
    return 0 if str(active_arm).strip().lower() == 'left' else 1


def _candidate_config_paths(urdf_path: str) -> tuple[str, ...]:
    urdf_dir = os.path.dirname(str(urdf_path))
    parent_dir = os.path.dirname(urdf_dir)
    candidates = [
        os.path.join(urdf_dir, 'config.yml'),
        os.path.join(urdf_dir, 'config.yaml'),
    ]
    # ALOHA 这类 RoboTwin embodiment 把 URDF 放在 urdf/ 子目录，config.yml 留在 embodiment 根目录。
    if parent_dir and parent_dir != urdf_dir:
        candidates.extend([
            os.path.join(parent_dir, 'config.yml'),
            os.path.join(parent_dir, 'config.yaml'),
        ])
    return tuple(dict.fromkeys(candidates))


def resolve_embodiment_config_path(urdf_path: str) -> str | None:
    for candidate in _candidate_config_paths(str(urdf_path)):
        if os.path.exists(candidate):
            return os.path.realpath(candidate)
    return None


def _default_dynamicaug_root() -> str:
    return os.path.realpath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))


def _resolve_repo_relative_path(path: str, *, repo_root: str) -> str:
    expanded = os.path.expanduser(str(path))
    if os.path.isabs(expanded):
        return os.path.realpath(expanded)
    return os.path.realpath(os.path.join(str(repo_root), expanded))


def load_embodiment_registry(registry_path: str | None = None, *, repo_root: str | None = None) -> dict[str, str]:
    root = _default_dynamicaug_root() if repo_root is None else os.path.realpath(str(repo_root))
    path = registry_path or os.path.join(root, 'task_config', '_embodiment_config.yml')
    mapping: dict[str, str] = {}
    if os.path.exists(path):
        with open(path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f) or {}
        for name, item in dict(data).items():
            if not isinstance(item, Mapping):
                continue
            file_path = item.get('file_path', None)
            if file_path is None or str(file_path).strip() == '':
                continue
            mapping[str(name)] = _resolve_repo_relative_path(str(file_path), repo_root=root)
    assets_root = os.path.join(root, 'assets', 'embodiments')
    if os.path.isdir(assets_root):
        for name in os.listdir(assets_root):
            candidate = os.path.join(assets_root, name)
            if os.path.isdir(candidate) and os.path.exists(os.path.join(candidate, 'config.yml')):
                mapping.setdefault(str(name), os.path.realpath(candidate))
    return mapping


def resolve_embodiment_dir(name: str, *, registry_path: str | None = None, repo_root: str | None = None) -> str:
    mapping = load_embodiment_registry(registry_path, repo_root=repo_root)
    key = str(name)
    if key not in mapping:
        raise ValueError(f"未知 embodiment '{key}'，可选项: {sorted(mapping.keys())}")
    path = os.path.realpath(mapping[key])
    if not os.path.isdir(path):
        raise FileNotFoundError(f"embodiment 目录不存在: {path}")
    return path


def load_embodiment_config_by_name(name: str, *, registry_path: str | None = None, repo_root: str | None = None):
    embodiment_dir = resolve_embodiment_dir(name, registry_path=registry_path, repo_root=repo_root)
    config_path = os.path.join(embodiment_dir, 'config.yml')
    if not os.path.exists(config_path):
        config_path = os.path.join(embodiment_dir, 'config.yaml')
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"缺少 embodiment config.yml: {embodiment_dir}")
    return embodiment_dir, config_path, ik_utils.load_robottwin_embodiment_config(os.path.realpath(config_path))


def resolve_curobo_yml_for_embodiment(name: str, *, registry_path: str | None = None, repo_root: str | None = None) -> str | None:
    embodiment_dir = resolve_embodiment_dir(name, registry_path=registry_path, repo_root=repo_root)
    candidate = os.path.join(embodiment_dir, 'curobo.yml')
    if os.path.exists(candidate):
        return os.path.realpath(candidate)
    return None


def select_embodiment_side_name(embodiment, active_arm: str) -> str | None:
    if embodiment is None:
        return None
    values = list(embodiment)
    if len(values) == 1:
        return str(values[0])
    if len(values) == 3:
        return str(values[0 if _side_index(active_arm) == 0 else 1])
    return None


def select_embodiment_distance(embodiment) -> float | None:
    if embodiment is None:
        return None
    values = list(embodiment)
    if len(values) == 3:
        return float(values[2])
    return None


def select_robot_pose_for_side(embodiment_cfg, active_arm: str, embodiment_distance: float | None = None) -> tuple[float, ...] | None:
    poses = tuple(getattr(embodiment_cfg, 'robot_pose', ()) or ())
    if not poses:
        return None
    idx = 0 if len(poses) == 1 else min(_side_index(active_arm), len(poses) - 1)
    pose = [float(v) for v in tuple(poses[idx])]
    if len(poses) == 1 and embodiment_distance is not None and len(pose) >= 3:
        pose[0] += (-float(embodiment_distance) / 2.0) if _side_index(active_arm) == 0 else (float(embodiment_distance) / 2.0)
    return tuple(pose)


def select_tuple_value_for_side(values: tuple[str, ...], active_arm: str) -> str | None:
    if not values:
        return None
    idx = min(_side_index(active_arm), len(values) - 1)
    return str(values[idx])


def _select_tuple_value(values: tuple[str, ...], active_arm: str) -> str | None:
    return select_tuple_value_for_side(values, active_arm)


def _select_arm_joint_names(ctx, embodiment_cfg, active_arm: str) -> tuple[str, ...]:
    if embodiment_cfg is not None and embodiment_cfg.arm_joint_names:
        idx = min(_side_index(active_arm), len(embodiment_cfg.arm_joint_names) - 1)
        selected = tuple(str(name) for name in embodiment_cfg.arm_joint_names[idx])
        if selected:
            return selected
    names = tuple(str(name) for name in (getattr(ctx, 'ik_revolute_joint_names', None) or ()))
    if names:
        return names
    return tuple(f'joint{i}' for i in range(1, int(getattr(ctx, 'ik_arm_dof', 6) or 6) + 1))


def _select_gripper_joint_specs(embodiment_cfg, active_arm: str) -> tuple[ik_utils.RoboTwinGripperJointSpec, ...]:
    if embodiment_cfg is None or not embodiment_cfg.gripper_joint_sets:
        return ()
    idx = min(_side_index(active_arm), len(embodiment_cfg.gripper_joint_sets) - 1)
    return tuple(embodiment_cfg.gripper_joint_sets[idx])


def _visual_spec_to_dict(spec: ik_utils.URDFLinkVisualMeshSpec) -> dict[str, Any]:
    return {
        'link_name': str(spec.link_name),
        'mesh_path': str(spec.mesh_path),
        'origin_xyz': [float(v) for v in tuple(spec.origin_xyz)],
        'origin_rpy': [float(v) for v in tuple(spec.origin_rpy)],
        'scale_xyz': None if spec.scale_xyz is None else [float(v) for v in tuple(spec.scale_xyz)],
        'material_name': spec.material_name,
        'material_rgba': None if spec.material_rgba is None else [float(v) for v in tuple(spec.material_rgba)],
    }


def _mesh_path_from_elem(mesh_elem, *, urdf_dir: str) -> str | None:
    if mesh_elem is None:
        return None
    filename = str(mesh_elem.get('filename') or '').strip()
    if not filename:
        return None
    return filename if filename.startswith('/') else os.path.normpath(os.path.join(str(urdf_dir), filename))


def parse_urdf_link_collision_mesh_specs(urdf_path: str) -> dict[str, tuple[dict[str, Any], ...]]:
    path = str(urdf_path)
    tree = ET.parse(path)
    root = tree.getroot()
    urdf_dir = os.path.dirname(path)
    out: dict[str, tuple[dict[str, Any], ...]] = {}
    for link_elem in root.findall('link'):
        link_name = str(link_elem.get('name') or '')
        if not link_name:
            continue
        items: list[dict[str, Any]] = []
        for collision_elem in list(link_elem.findall('collision')):
            geom_elem = collision_elem.find('geometry')
            mesh_elem = None if geom_elem is None else geom_elem.find('mesh')
            mesh_path = _mesh_path_from_elem(mesh_elem, urdf_dir=urdf_dir)
            if mesh_path is None:
                continue
            origin_elem = collision_elem.find('origin')
            xyz_raw = str(origin_elem.get('xyz') or '0 0 0').split() if origin_elem is not None else ['0', '0', '0']
            rpy_raw = str(origin_elem.get('rpy') or '0 0 0').split() if origin_elem is not None else ['0', '0', '0']
            scale_raw = None if mesh_elem is None else mesh_elem.get('scale', None)
            scale_xyz = None
            if scale_raw is not None:
                scale_vals = str(scale_raw).split()
                if len(scale_vals) >= 3:
                    scale_xyz = [float(v) for v in scale_vals[:3]]
            items.append({
                'mesh_path': str(mesh_path),
                'origin_xyz': [float(v) for v in xyz_raw[:3]],
                'origin_rpy': [float(v) for v in rpy_raw[:3]],
                'scale_xyz': scale_xyz,
            })
        if items:
            out[str(link_name)] = tuple(items)
    return out


def _build_link_name_aliases(
    *,
    visual_specs_by_link: Mapping[str, ik_utils.URDFLinkVisualMeshSpec],
    arm_joint_names: tuple[str, ...],
    ee_joint_name: str | None,
    move_group: str | None,
) -> dict[str, str]:
    aliases: dict[str, str] = {}
    link_names = {str(name) for name in dict(visual_specs_by_link).keys()}
    for link_name in sorted(link_names):
        aliases[str(link_name)] = str(link_name)
        if '_link' in str(link_name):
            short = 'link' + str(link_name).rsplit('_link', 1)[-1]
            aliases.setdefault(short, str(link_name))
    for joint_name in arm_joint_names:
        joint = str(joint_name)
        if '_joint' in joint:
            short_joint = 'joint' + joint.rsplit('_joint', 1)[-1]
            aliases.setdefault(short_joint, joint)
            link_candidate = joint.replace('_joint', '_link')
            if link_candidate in link_names:
                aliases.setdefault(short_joint.replace('joint', 'link', 1), link_candidate)
        elif joint.startswith('joint'):
            suffix = joint[len('joint'):]
            for link_name in link_names:
                if str(link_name).endswith(f'link{suffix}'):
                    aliases.setdefault(f'link{suffix}', str(link_name))
    if ee_joint_name:
        ee_joint = str(ee_joint_name)
        if ee_joint.replace('_joint', '_link') in link_names:
            aliases.setdefault(ee_joint, ee_joint.replace('_joint', '_link'))
        elif ee_joint.startswith('joint'):
            suffix = ee_joint[len('joint'):]
            for link_name in link_names:
                if str(link_name).endswith(f'link{suffix}'):
                    aliases.setdefault(ee_joint, str(link_name))
                    break
    if move_group and str(move_group) in link_names:
        aliases.setdefault(str(move_group), str(move_group))
    return aliases


def build_robot_import_spec(ctx, *, active_arm: str) -> RobotImportSpec:
    resolved_arm = str(active_arm or 'right').strip().lower()
    if resolved_arm not in {'left', 'right'}:
        resolved_arm = 'right'
    urdf_path = _resolve_abs_path(ik_utils.resolve_ctx_urdf_path(ctx, resolved_arm))
    config_path = resolve_embodiment_config_path(urdf_path)
    embodiment_cfg = None
    if config_path is not None:
        embodiment_cfg = ik_utils.load_robottwin_embodiment_config(config_path)
        # RoboTwin config 里的 urdf_path 是权威说明；若和 ctx 解析结果不一致，保留 ctx
        # 的实际运行路径，同时把差异写进 meta，避免静默切换机器人资产。
        config_urdf = _resolve_abs_path(embodiment_cfg.urdf_path, base_dir=os.path.dirname(config_path))
    else:
        config_urdf = None

    arm_joint_names = _select_arm_joint_names(ctx, embodiment_cfg, resolved_arm)
    move_group = _select_tuple_value(() if embodiment_cfg is None else embodiment_cfg.move_group, resolved_arm)
    ee_joint_name = _select_tuple_value(() if embodiment_cfg is None else embodiment_cfg.ee_joints, resolved_arm)
    if ee_joint_name is None:
        ee_joint_name = str(getattr(ctx, 'ik_end_link_name', '') or '') or None
    gripper_specs = _select_gripper_joint_specs(embodiment_cfg, resolved_arm)
    visual_specs = ik_utils.parse_urdf_link_visual_mesh_specs(str(urdf_path))
    collision_specs = parse_urdf_link_collision_mesh_specs(str(urdf_path))
    aliases = _build_link_name_aliases(
        visual_specs_by_link=visual_specs,
        arm_joint_names=arm_joint_names,
        ee_joint_name=ee_joint_name,
        move_group=move_group,
    )
    return RobotImportSpec(
        active_arm=resolved_arm,
        urdf_path=str(urdf_path),
        embodiment_config_path=config_path,
        move_group=move_group,
        ee_joint_name=ee_joint_name,
        arm_joint_names=tuple(arm_joint_names),
        gripper_joint_specs=tuple(gripper_specs),
        gripper_scale=(None if embodiment_cfg is None else embodiment_cfg.gripper_scale),
        visual_specs_by_link=visual_specs,
        collision_specs_by_link=collision_specs,
        link_name_aliases=aliases,
        meta={
            'source': 'robot_loader_helper.build_robot_import_spec',
            'ctx_urdf_path': str(urdf_path),
            'config_urdf_path': config_urdf,
            'config_urdf_matches_ctx': bool(config_urdf is None or os.path.realpath(config_urdf) == os.path.realpath(urdf_path)),
        },
    )


__all__ = [
    'RobotImportSpec',
    'build_robot_import_spec',
    'parse_urdf_link_collision_mesh_specs',
    'load_embodiment_registry',
    'load_embodiment_config_by_name',
    'resolve_curobo_yml_for_embodiment',
    'resolve_embodiment_dir',
    'resolve_embodiment_config_path',
    'select_tuple_value_for_side',
    'select_embodiment_distance',
    'select_embodiment_side_name',
    'select_robot_pose_for_side',
]
