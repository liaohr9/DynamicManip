"""IK / FK helper utilities extracted from demogen.py for readability."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
import os
import xml.etree.ElementTree as ET

import numpy as np


@dataclass(frozen=True)
class URDFJointSpec:
    name: str
    joint_type: str
    parent_link: str
    child_link: str
    origin_xyz: tuple[float, float, float]
    origin_rpy: tuple[float, float, float]
    axis_xyz: tuple[float, float, float]


@dataclass(frozen=True)
class URDFKinematicTree:
    urdf_path: str
    root_link: str
    joints_by_name: dict[str, URDFJointSpec]
    child_joint_names_by_link: dict[str, tuple[str, ...]]
    parent_joint_name_by_link: dict[str, str]


@dataclass(frozen=True)
class RoboTwinGripperJointSpec:
    joint_name: str
    multiplier: float = 1.0
    offset: float = 0.0


@dataclass(frozen=True)
class RoboTwinEmbodimentConfig:
    urdf_path: str
    move_group: tuple[str, ...]
    ee_joints: tuple[str, ...]
    arm_joint_names: tuple[tuple[str, ...], ...]
    gripper_joint_sets: tuple[tuple[RoboTwinGripperJointSpec, ...], ...]
    gripper_bias: float | None
    gripper_scale: tuple[float, float] | None
    delta_matrix: tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]] | None
    global_trans_matrix: tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]] | None
    robot_pose: tuple[tuple[float, ...], ...]
    planner: str | None


@dataclass(frozen=True)
class URDFLinkVisualMeshSpec:
    link_name: str
    mesh_path: str
    origin_xyz: tuple[float, float, float]
    origin_rpy: tuple[float, float, float]
    scale_xyz: tuple[float, float, float] | None = None
    material_name: str | None = None
    material_rgba: tuple[float, float, float, float] | None = None


def resolve_ctx_urdf_path(ctx, active_arm: str | None = None) -> str:
    side = None if active_arm is None else str(active_arm).strip().lower()
    candidate = None
    if side == 'left':
        candidate = getattr(ctx, 'ik_urdf_path_left', None)
    elif side == 'right':
        candidate = getattr(ctx, 'ik_urdf_path_right', None)
    if candidate is None or str(candidate).strip() == '':
        candidate = getattr(ctx, 'ik_urdf_path', None)
    if candidate is None or str(candidate).strip() == '':
        raise ValueError('ik_urdf_path 不能为空。')
    return str(candidate)


def euler_xyz_to_rot(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Compute rotation matrix from XYZ Euler angles.

    R = Rz(yaw) * Ry(pitch) * Rx(roll)
    """
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float64)
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float64)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float64)
    return (Rz @ Ry @ Rx)


def rot_to_euler_xyz(rot: np.ndarray) -> np.ndarray:
    """Inverse of :func:`euler_xyz_to_rot` for XYZ Euler convention."""
    R = np.asarray(rot, dtype=np.float64).reshape(3, 3)
    pitch = math.asin(float(np.clip(-R[2, 0], -1.0, 1.0)))
    cp = math.cos(pitch)
    if abs(cp) > 1e-8:
        roll = math.atan2(float(R[2, 1]), float(R[2, 2]))
        yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
    else:
        roll = math.atan2(float(-R[1, 2]), float(R[1, 1]))
        yaw = 0.0
    return np.asarray([roll, pitch, yaw], dtype=np.float64)


def quat2mat(q: np.ndarray | list | tuple) -> np.ndarray:
    """Convert quaternion [w, x, y, z] to 3x3 rotation matrix."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    x2, y2, z2 = x * x, y * y, z * z
    wx, wy, wz = w * x, w * y, w * z
    xy, xz, yz = x * y, x * z, y * z

    return np.array([
        [1.0 - 2.0 * (y2 + z2), 2.0 * (xy - wz),        2.0 * (xz + wy)],
        [2.0 * (xy + wz),        1.0 - 2.0 * (x2 + z2), 2.0 * (yz - wx)],
        [2.0 * (xz - wy),        2.0 * (yz + wx),        1.0 - 2.0 * (x2 + y2)]
    ], dtype=np.float64)


def pose7_to_matrix(pose: np.ndarray | list | tuple) -> np.ndarray:
    """Convert [x, y, z, qw, qx, qy, qz] to a 4x4 matrix."""
    arr = np.asarray(pose, dtype=np.float64).reshape(-1)
    if arr.shape[0] != 7:
        raise ValueError(f"pose7 维度非法：{arr.shape}")
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = quat2mat(arr[3:7])
    mat[:3, 3] = arr[:3]
    return mat


def make_transform(
    translation: np.ndarray | list | tuple | None = None,
    rotation: np.ndarray | None = None,
    *,
    rpy: np.ndarray | list | tuple | None = None,
) -> np.ndarray:
    """Build a 4x4 transform from translation + rotation or translation + rpy."""
    out = np.eye(4, dtype=np.float64)
    if rotation is not None and rpy is not None:
        raise ValueError('rotation 与 rpy 只能二选一。')
    if rotation is not None:
        out[:3, :3] = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    elif rpy is not None:
        rr = np.asarray(rpy, dtype=np.float64).reshape(3)
        out[:3, :3] = euler_xyz_to_rot(float(rr[0]), float(rr[1]), float(rr[2]))
    if translation is not None:
        out[:3, 3] = np.asarray(translation, dtype=np.float64).reshape(3)
    return out


def axis_angle_to_rot(axis: np.ndarray | list | tuple, angle: float) -> np.ndarray:
    """Rodrigues rotation formula."""
    axis_arr = np.asarray(axis, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(axis_arr))
    if norm <= 1e-12:
        return np.eye(3, dtype=np.float64)
    x, y, z = axis_arr / norm
    c = math.cos(float(angle))
    s = math.sin(float(angle))
    C = 1.0 - c
    return np.array([
        [x * x * C + c, x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, y * y * C + c, y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, z * z * C + c],
    ], dtype=np.float64)


def rotation_geodesic_distance(rot_a: np.ndarray, rot_b: np.ndarray) -> float:
    """Return geodesic angle distance between two SO(3) rotations."""
    Ra = np.asarray(rot_a, dtype=np.float64).reshape(3, 3)
    Rb = np.asarray(rot_b, dtype=np.float64).reshape(3, 3)
    rel = Ra.T @ Rb
    cos_theta = float(np.clip((np.trace(rel) - 1.0) * 0.5, -1.0, 1.0))
    return float(math.acos(cos_theta))


def joint_motion_transform(joint_type: str, axis_xyz: np.ndarray, joint_value: float) -> np.ndarray:
    """Build URDF joint motion transform in joint-local frame."""
    jt = str(joint_type or 'fixed').lower()
    out = np.eye(4, dtype=np.float64)
    if jt in {'fixed'}:
        return out
    if jt in {'revolute', 'continuous'}:
        out[:3, :3] = axis_angle_to_rot(axis_xyz, joint_value)
        return out
    if jt == 'prismatic':
        out[:3, 3] = np.asarray(axis_xyz, dtype=np.float64).reshape(3) * float(joint_value)
        return out
    raise NotImplementedError(f'暂不支持的 joint_type: {joint_type}')


@lru_cache(maxsize=16)
def parse_urdf_kinematic_tree(urdf_path: str) -> URDFKinematicTree:
    """Parse URDF joints/links into a lightweight kinematic tree."""
    path = str(urdf_path)
    tree = ET.parse(path)
    root = tree.getroot()

    link_names: set[str] = set()
    for link_elem in root.findall('link'):
        name = link_elem.get('name')
        if name:
            link_names.add(str(name))

    joints_by_name: dict[str, URDFJointSpec] = {}
    child_joint_names_by_link: dict[str, list[str]] = {}
    parent_joint_name_by_link: dict[str, str] = {}
    child_links: set[str] = set()

    for joint_elem in root.findall('joint'):
        name = str(joint_elem.get('name') or '')
        if not name:
            continue
        parent_elem = joint_elem.find('parent')
        child_elem = joint_elem.find('child')
        if parent_elem is None or child_elem is None:
            continue
        parent_link = str(parent_elem.get('link') or '')
        child_link = str(child_elem.get('link') or '')
        if not parent_link or not child_link:
            continue

        origin_elem = joint_elem.find('origin')
        if origin_elem is not None:
            xyz_str = str(origin_elem.get('xyz') or '0 0 0').split()
            rpy_str = str(origin_elem.get('rpy') or '0 0 0').split()
        else:
            xyz_str = ['0', '0', '0']
            rpy_str = ['0', '0', '0']

        axis_elem = joint_elem.find('axis')
        axis_str = str(axis_elem.get('xyz') or '1 0 0').split() if axis_elem is not None else ['1', '0', '0']

        spec = URDFJointSpec(
            name=name,
            joint_type=str(joint_elem.get('type') or 'fixed'),
            parent_link=parent_link,
            child_link=child_link,
            origin_xyz=tuple(float(v) for v in xyz_str[:3]),
            origin_rpy=tuple(float(v) for v in rpy_str[:3]),
            axis_xyz=tuple(float(v) for v in axis_str[:3]),
        )
        joints_by_name[name] = spec
        child_joint_names_by_link.setdefault(parent_link, []).append(name)
        parent_joint_name_by_link[child_link] = name
        child_links.add(child_link)

    root_candidates = sorted(link_names - child_links)
    if not root_candidates:
        raise RuntimeError(f'无法从 URDF 推断 root link: {path}')

    return URDFKinematicTree(
        urdf_path=path,
        root_link=root_candidates[0],
        joints_by_name=joints_by_name,
        child_joint_names_by_link={
            key: tuple(value)
            for key, value in child_joint_names_by_link.items()
        },
        parent_joint_name_by_link=parent_joint_name_by_link,
    )


@lru_cache(maxsize=16)
def parse_urdf_link_visual_mesh_specs(urdf_path: str) -> dict[str, URDFLinkVisualMeshSpec]:
    """Parse the first mesh visual for each URDF link.

    The current articulated robot synthesis path only needs one stable visual
    mesh per link. We conservatively take the first `<visual><geometry><mesh>`
    entry and keep its local origin transform for point-cloud sampling.
    """
    path = str(urdf_path)
    tree = ET.parse(path)
    root = tree.getroot()
    urdf_dir = __import__('os').path.dirname(path)

    specs: dict[str, URDFLinkVisualMeshSpec] = {}
    for link_elem in root.findall('link'):
        link_name = str(link_elem.get('name') or '')
        if not link_name:
            continue

        visual_elems = list(link_elem.findall('visual'))
        visual_spec = None
        for visual_elem in visual_elems:
            geom_elem = visual_elem.find('geometry')
            mesh_elem = None if geom_elem is None else geom_elem.find('mesh')
            if mesh_elem is None:
                continue
            filename = str(mesh_elem.get('filename') or '').strip()
            if not filename:
                continue

            origin_elem = visual_elem.find('origin')
            if origin_elem is not None:
                xyz_str = str(origin_elem.get('xyz') or '0 0 0').split()
                rpy_str = str(origin_elem.get('rpy') or '0 0 0').split()
            else:
                xyz_str = ['0', '0', '0']
                rpy_str = ['0', '0', '0']

            scale_raw = mesh_elem.get('scale', None)
            scale_xyz = None
            if scale_raw is not None:
                scale_vals = str(scale_raw).split()
                if len(scale_vals) >= 3:
                    scale_xyz = tuple(float(v) for v in scale_vals[:3])

            material_name = None
            material_rgba = None
            material_elem = visual_elem.find('material')
            if material_elem is not None:
                raw_material_name = str(material_elem.get('name') or '').strip()
                if raw_material_name:
                    material_name = raw_material_name
                color_elem = material_elem.find('color')
                if color_elem is not None:
                    rgba_raw = str(color_elem.get('rgba') or '').split()
                    if len(rgba_raw) >= 4:
                        material_rgba = tuple(float(v) for v in rgba_raw[:4])

            mesh_path = filename if filename.startswith('/') else __import__('os').path.normpath(__import__('os').path.join(urdf_dir, filename))
            visual_spec = URDFLinkVisualMeshSpec(
                link_name=link_name,
                mesh_path=mesh_path,
                origin_xyz=tuple(float(v) for v in xyz_str[:3]),
                origin_rpy=tuple(float(v) for v in rpy_str[:3]),
                scale_xyz=scale_xyz,
                material_name=material_name,
                material_rgba=material_rgba,
            )
            break

        if visual_spec is not None:
            specs[link_name] = visual_spec

    return specs


@lru_cache(maxsize=16)
def load_robottwin_embodiment_config(config_path: str) -> RoboTwinEmbodimentConfig:
    """Load RoboTwin embodiment config.yml with just the fields needed for FK alignment."""
    import yaml

    path = str(config_path)
    with open(path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f) or {}

    def _tuple_strs(value) -> tuple[str, ...]:
        if value is None:
            return ()
        return tuple(str(v) for v in list(value))

    arm_joint_names = tuple(
        tuple(str(v) for v in list(group))
        for group in list(cfg.get('arm_joints_name', []) or [])
    )

    gripper_joint_sets: list[tuple[RoboTwinGripperJointSpec, ...]] = []
    for item in list(cfg.get('gripper_name', []) or []):
        if not isinstance(item, dict):
            gripper_joint_sets.append(())
            continue
        joints: list[RoboTwinGripperJointSpec] = []
        base_name = item.get('base', None)
        if base_name is not None:
            joints.append(RoboTwinGripperJointSpec(str(base_name), 1.0, 0.0))
        for mimic in list(item.get('mimic', []) or []):
            if not mimic:
                continue
            joints.append(
                RoboTwinGripperJointSpec(
                    joint_name=str(mimic[0]),
                    multiplier=float(mimic[1]) if len(mimic) > 1 else 1.0,
                    offset=float(mimic[2]) if len(mimic) > 2 else 0.0,
                )
            )
        gripper_joint_sets.append(tuple(joints))

    scale_raw = cfg.get('gripper_scale', None)
    scale = None if scale_raw is None else (float(scale_raw[0]), float(scale_raw[1]))

    def _matrix3(value):
        if value is None:
            return None
        arr = np.asarray(value, dtype=np.float64).reshape(3, 3)
        return tuple(tuple(float(v) for v in row) for row in arr.tolist())

    def _pose_rows(value) -> tuple[tuple[float, ...], ...]:
        if value is None:
            return ()
        rows = []
        for row in list(value):
            rows.append(tuple(float(v) for v in list(row)))
        return tuple(rows)

    urdf_rel = str(cfg.get('urdf_path', ''))
    urdf_abs = urdf_rel if urdf_rel.startswith('/') else str((__import__('os').path.join(__import__('os').path.dirname(path), urdf_rel)))

    return RoboTwinEmbodimentConfig(
        urdf_path=urdf_abs,
        move_group=_tuple_strs(cfg.get('move_group', [])),
        ee_joints=_tuple_strs(cfg.get('ee_joints', [])),
        arm_joint_names=arm_joint_names,
        gripper_joint_sets=tuple(gripper_joint_sets),
        gripper_bias=(None if cfg.get('gripper_bias', None) is None else float(cfg.get('gripper_bias'))),
        gripper_scale=scale,
        delta_matrix=_matrix3(cfg.get('delta_matrix', None)),
        global_trans_matrix=_matrix3(cfg.get('global_trans_matrix', None)),
        robot_pose=_pose_rows(cfg.get('robot_pose', None)),
        planner=(None if cfg.get('planner', None) is None else str(cfg.get('planner'))),
    )


def compute_link_transforms_from_joint_positions(
    urdf_tree: URDFKinematicTree,
    joint_positions_by_name: dict[str, float],
    *,
    root_link: str | None = None,
) -> dict[str, np.ndarray]:
    """Forward kinematics over a parsed URDF tree, in base frame."""
    base_link = str(root_link or urdf_tree.root_link)
    transforms: dict[str, np.ndarray] = {
        base_link: np.eye(4, dtype=np.float64),
    }

    def _dfs(parent_link: str):
        parent_tf = transforms[parent_link]
        for joint_name in urdf_tree.child_joint_names_by_link.get(parent_link, ()):
            spec = urdf_tree.joints_by_name[joint_name]
            origin_tf = make_transform(spec.origin_xyz, rpy=spec.origin_rpy)
            motion_tf = joint_motion_transform(
                spec.joint_type,
                np.asarray(spec.axis_xyz, dtype=np.float64),
                float(joint_positions_by_name.get(spec.name, 0.0)),
            )
            transforms[spec.child_link] = parent_tf @ origin_tf @ motion_tf
            _dfs(spec.child_link)

    _dfs(base_link)
    return transforms


def compose_world_endpose_transform(
    *,
    world_from_ee: np.ndarray,
    global_trans_matrix: np.ndarray,
    delta_matrix: np.ndarray,
    gripper_bias: float,
    gripper_offset: float,
    is_endpose: bool,
) -> np.ndarray:
    """Rebuild RoboTwin/DynamicAug-style endpose from EE(link6) world transform."""
    tf = np.asarray(world_from_ee, dtype=np.float64).reshape(4, 4)
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = tf[:3, :3] @ np.asarray(global_trans_matrix, dtype=np.float64).reshape(3, 3) @ np.asarray(
        delta_matrix,
        dtype=np.float64,
    ).reshape(3, 3)
    dis = float(gripper_bias)
    if not bool(is_endpose):
        dis -= float(gripper_offset)
    out[:3, 3] = tf[:3, 3] + out[:3, :3] @ np.asarray([dis, 0.0, 0.0], dtype=np.float64)
    return out


def infer_urdf_base_elements_for_end_link(urdf_path: str, end_link_name: str) -> list:
    """Infer ikpy `base_elements` for a given end link name.

    ikpy expects `base_elements` to alternate when `base_element_type='link'`:
      [link0, joint0, link1, joint1, link2, ...]

    This parses the URDF tree and returns that alternating sequence from root
    to `end_link_name`.
    """
    tree = ET.parse(urdf_path)
    root = tree.getroot()

    link_names = set()
    for ln in root.findall('link'):
        name = ln.get('name')
        if name:
            link_names.add(name)

    if end_link_name not in link_names:
        raise ValueError(f"end_link_name '{end_link_name}' not found in URDF links")

    children = set()
    parent_of = {}
    joint_between = {}
    for jn in root.findall('joint'):
        parent = jn.find('parent')
        child = jn.find('child')
        if parent is None or child is None:
            continue
        p = parent.get('link')
        c = child.get('link')
        if not p or not c:
            continue
        parent_of[c] = p
        children.add(c)
        jname = jn.get('name')
        if jname:
            joint_between[(p, c)] = jname

    roots = sorted(list(link_names - children))
    if not roots:
        raise RuntimeError('Cannot infer URDF root link (cycle?)')
    root_link = roots[0]

    link_path = [end_link_name]
    cur = end_link_name
    guard = 0
    while cur != root_link:
        guard += 1
        if guard > 256:
            raise RuntimeError('URDF link chain too long; possible cycle')
        if cur not in parent_of:
            raise RuntimeError(f"Cannot find parent for link '{cur}'. Not connected to root '{root_link}'.")
        cur = parent_of[cur]
        link_path.append(cur)

    link_path = list(reversed(link_path))

    base_elements = [link_path[0]]
    for i in range(len(link_path) - 1):
        p = link_path[i]
        c = link_path[i + 1]
        j = joint_between.get((p, c), None)
        if j is None:
            raise RuntimeError(f"Cannot find joint between links '{p}' -> '{c}'")
        base_elements.append(j)
        base_elements.append(c)

    return base_elements
