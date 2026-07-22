"""HDF5 IO helpers extracted from demogen.py."""
from __future__ import annotations

import glob
import json
import os
import shutil
from typing import Any, Dict, Optional

import numpy as np
from termcolor import cprint


META_GROUP_NAME = '_dynamicaug_meta'
LEGACY_META_GROUP_NAME = '_demogen_meta'
META_GROUP_CANDIDATES = (META_GROUP_NAME, LEGACY_META_GROUP_NAME)


def _resolve_episode_meta_group(h5_obj):
    for name in META_GROUP_CANDIDATES:
        if name in h5_obj:
            return h5_obj[name]
    return None



def _json_ready(value):
    if isinstance(value, dict):
        return {str(k): _json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_ready(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    return value


def _camera_pose_yaml_path_from_env(env_name: str) -> str | None:
    raw = str(os.getenv(env_name, '') or '').strip()
    if not raw:
        return None
    return os.path.expanduser(raw)


def _as_homogeneous_transform(matrix: np.ndarray, *, name: str) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.shape == (4, 4):
        return arr
    if arr.shape == (3, 4):
        out = np.eye(4, dtype=np.float64)
        out[:3, :4] = arr
        return out
    raise ValueError(f'{name} 形状非法: {arr.shape}')


def _rotation_matrix_to_quat_wxyz(rotation: np.ndarray) -> np.ndarray:
    rot = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    trace = float(np.trace(rot))
    if trace > 0.0:
        s = np.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * s
        qx = (rot[2, 1] - rot[1, 2]) / s
        qy = (rot[0, 2] - rot[2, 0]) / s
        qz = (rot[1, 0] - rot[0, 1]) / s
    elif rot[0, 0] > rot[1, 1] and rot[0, 0] > rot[2, 2]:
        s = np.sqrt(1.0 + rot[0, 0] - rot[1, 1] - rot[2, 2]) * 2.0
        qw = (rot[2, 1] - rot[1, 2]) / s
        qx = 0.25 * s
        qy = (rot[0, 1] + rot[1, 0]) / s
        qz = (rot[0, 2] + rot[2, 0]) / s
    elif rot[1, 1] > rot[2, 2]:
        s = np.sqrt(1.0 + rot[1, 1] - rot[0, 0] - rot[2, 2]) * 2.0
        qw = (rot[0, 2] - rot[2, 0]) / s
        qx = (rot[0, 1] + rot[1, 0]) / s
        qy = 0.25 * s
        qz = (rot[1, 2] + rot[2, 1]) / s
    else:
        s = np.sqrt(1.0 + rot[2, 2] - rot[0, 0] - rot[1, 1]) * 2.0
        qw = (rot[1, 0] - rot[0, 1]) / s
        qx = (rot[0, 2] + rot[2, 0]) / s
        qy = (rot[1, 2] + rot[2, 1]) / s
        qz = 0.25 * s
    quat = np.asarray([qw, qx, qy, qz], dtype=np.float64)
    norm = float(np.linalg.norm(quat))
    if norm <= 1e-12:
        return np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    quat /= norm
    if quat[0] < 0.0:
        quat *= -1.0
    return quat


def _pose7_from_homogeneous_transform(transform: np.ndarray) -> list[float]:
    tf = np.asarray(transform, dtype=np.float64).reshape(4, 4)
    quat = _rotation_matrix_to_quat_wxyz(tf[:3, :3])
    xyz = tf[:3, 3]
    return [float(xyz[0]), float(xyz[1]), float(xyz[2]), float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])]


def _pose7_with_translation(base_pose: Any, translation: np.ndarray) -> list[float]:
    translation_arr = np.asarray(translation, dtype=np.float64).reshape(3)
    if base_pose is None:
        quat = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    else:
        base_arr = np.asarray(base_pose, dtype=np.float64).reshape(-1)
        quat = base_arr[3:7] if base_arr.shape[0] >= 7 else np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return [float(translation_arr[0]), float(translation_arr[1]), float(translation_arr[2]), float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])]


def _build_endpose_row_from_joint_row(ctx, joint_row: np.ndarray) -> np.ndarray:
    from utils.ik import ik_utils

    joint_vec = np.asarray(joint_row, dtype=np.float32).reshape(-1)
    row = np.zeros((14,), dtype=np.float32)
    raw_endpose = getattr(ctx, '_source_endpose_raw', None)
    if isinstance(raw_endpose, np.ndarray) and raw_endpose.ndim == 2 and raw_endpose.shape[1] >= 14:
        row = np.asarray(raw_endpose[0], dtype=np.float32).copy()
        row[0:14] = np.asarray(raw_endpose[0, :14], dtype=np.float32)
    if joint_vec.shape[0] >= 7:
        row[6] = float(joint_vec[6])
    if joint_vec.shape[0] >= 14:
        row[13] = float(joint_vec[13])

    urdf_tree_cache = getattr(ctx, '_source_endpose_rebuild_urdf_tree_by_arm', None)
    if urdf_tree_cache is None or not isinstance(urdf_tree_cache, dict):
        urdf_tree_cache = {}
        setattr(ctx, '_source_endpose_rebuild_urdf_tree_by_arm', urdf_tree_cache)

    joint_names = list(getattr(ctx, 'ik_revolute_joint_names', None) or [])
    if not joint_names:
        raise RuntimeError('缺少 ik_revolute_joint_names，无法从 joint_action 重建 source endpose')

    ee_link_name = str(getattr(ctx, 'ik_end_link_name', 'link6') or 'link6')

    for active_arm, arm_slice, xyz_slice, rpy_slice in [
        ('left', slice(0, 6), slice(0, 3), slice(3, 6)),
        ('right', slice(7, 13), slice(7, 10), slice(10, 13)),
    ]:
        if joint_vec.shape[0] < int(arm_slice.stop):
            continue
        arm_joint_values = np.asarray(joint_vec[arm_slice], dtype=np.float64)
        joint_positions_by_name = {
            str(name): float(value)
            for name, value in zip(joint_names, arm_joint_values.tolist())
        }
        urdf_tree = urdf_tree_cache.get(active_arm, None)
        if urdf_tree is None:
            urdf_tree = ik_utils.parse_urdf_kinematic_tree(ik_utils.resolve_ctx_urdf_path(ctx, active_arm))
            urdf_tree_cache[active_arm] = urdf_tree
        base_from_link = ik_utils.compute_link_transforms_from_joint_positions(
            urdf_tree,
            joint_positions_by_name,
            root_link=urdf_tree.root_link,
        )
        if ee_link_name not in base_from_link:
            raise RuntimeError(f'URDF FK 缺少末端链路: {ee_link_name}')
        world_from_base = np.eye(4, dtype=np.float64)
        robot_pose = getattr(ctx, f'ik_robot_pose_{active_arm}', None)
        if robot_pose is not None:
            world_from_base = ik_utils.pose7_to_matrix(robot_pose)
        world_from_ee = np.asarray(world_from_base @ np.asarray(base_from_link[ee_link_name], dtype=np.float64), dtype=np.float64)
        if active_arm == 'left':
            global_trans = np.asarray(getattr(ctx, 'ik_global_trans_matrix_left', np.eye(3)), dtype=np.float64).reshape(3, 3)
            delta = np.asarray(getattr(ctx, 'ik_delta_matrix_left', np.eye(3)), dtype=np.float64).reshape(3, 3)
            bias = float(getattr(ctx, 'ik_gripper_bias_left', 0.0))
        else:
            global_trans = np.asarray(getattr(ctx, 'ik_global_trans_matrix_right', np.eye(3)), dtype=np.float64).reshape(3, 3)
            delta = np.asarray(getattr(ctx, 'ik_delta_matrix_right', np.eye(3)), dtype=np.float64).reshape(3, 3)
            bias = float(getattr(ctx, 'ik_gripper_bias_right', 0.0))
        world_from_endpose = ik_utils.compose_world_endpose_transform(
            world_from_ee=world_from_ee,
            global_trans_matrix=global_trans,
            delta_matrix=delta,
            gripper_bias=bias,
            gripper_offset=float(getattr(ctx, 'ik_gripper_offset', 0.12)),
            is_endpose=bool(getattr(ctx, 'ik_is_endpose', True)),
        )
        row[xyz_slice] = np.asarray(world_from_endpose[:3, 3], dtype=np.float32)
        row[rpy_slice] = np.asarray(ik_utils.rot_to_euler_xyz(world_from_endpose[:3, :3]), dtype=np.float32)
    return row


def _maybe_rebuild_source_endpose_from_joint_action(ctx, raw_end_pose: np.ndarray, joint_action: np.ndarray | None) -> np.ndarray:
    mode = str(getattr(ctx, 'source_endpose_coordinate_mode', 'raw_source_hdf5') or 'raw_source_hdf5').strip().lower()
    try:
        raw = np.asarray(raw_end_pose, dtype=np.float32)
        raw_numeric_ok = True
    except Exception:
        raw = np.asarray(raw_end_pose, dtype=object)
        raw_numeric_ok = False
    ctx._source_endpose_coordinate_override = {
        'mode': mode,
        'source': 'raw_source_hdf5',
        'frame_count': int(raw.shape[0]) if raw.ndim >= 1 else 0,
        'raw_numeric_ok': bool(raw_numeric_ok),
    }
    if mode != 'rebuild_from_joint_action_pose_yaml':
        if raw_numeric_ok:
            return raw
        if joint_action is None:
            raise RuntimeError('source_endpose_coordinate_mode=raw_source_hdf5，但源 HDF5 的 endpose 不是数值数组，且缺少 joint_action/vector 可用于回退重建。')
        mode = 'rebuild_from_joint_action_pose_yaml'
        ctx._source_endpose_coordinate_override.update({
            'mode': mode,
            'source': 'raw_source_hdf5_fallback_to_rebuild',
        })
    if joint_action is None:
        raise RuntimeError('source_endpose_coordinate_mode 要求 joint_action/vector，但源 HDF5 未提供。')
    joint_arr = np.asarray(joint_action, dtype=np.float32)
    if joint_arr.ndim != 2 or joint_arr.shape[0] < raw.shape[0]:
        raise RuntimeError(f'joint_action/vector 形状非法，无法重建 source endpose: {joint_arr.shape}')
    if raw_numeric_ok:
        ctx._source_endpose_raw = np.asarray(raw[:, :14], dtype=np.float32).copy() if raw.ndim == 2 and raw.shape[1] >= 14 else np.asarray(raw, dtype=np.float32).copy()
    else:
        ctx._source_endpose_raw = None
    rebuilt = np.asarray([
        _build_endpose_row_from_joint_row(ctx, joint_arr[idx])
        for idx in range(int(raw.shape[0]))
    ], dtype=np.float32)
    debug = {
        'mode': mode,
        'source': 'rebuilt_from_joint_action_pose_yaml',
        'frame_count': int(rebuilt.shape[0]),
        'raw_numeric_ok': bool(raw_numeric_ok),
    }
    if raw_numeric_ok and raw.ndim == 2 and raw.shape[1] >= 14 and rebuilt.shape == raw[:, :14].shape:
        pos_delta = rebuilt[:, [0, 1, 2, 7, 8, 9]] - np.asarray(raw[:, [0, 1, 2, 7, 8, 9]], dtype=np.float32)
        rpy_delta = rebuilt[:, [3, 4, 5, 10, 11, 12]] - np.asarray(raw[:, [3, 4, 5, 10, 11, 12]], dtype=np.float32)
        debug.update({
            'raw_shape': list(raw.shape),
            'rebuilt_shape': list(rebuilt.shape),
            'position_delta_l2_mean': float(np.linalg.norm(pos_delta, axis=1).mean()) if pos_delta.shape[0] > 0 else 0.0,
            'position_delta_l2_max': float(np.linalg.norm(pos_delta, axis=1).max()) if pos_delta.shape[0] > 0 else 0.0,
            'rpy_delta_l2_mean': float(np.linalg.norm(rpy_delta, axis=1).mean()) if rpy_delta.shape[0] > 0 else 0.0,
            'rpy_delta_l2_max': float(np.linalg.norm(rpy_delta, axis=1).max()) if rpy_delta.shape[0] > 0 else 0.0,
        })
    ctx._source_endpose_coordinate_override = debug
    return rebuilt


def _maybe_override_source_camera_from_pose_yaml(ctx) -> None:
    pose_yaml_path = _camera_pose_yaml_path_from_env('DYNAMICAUG_CAMERA_POSE_YAML')
    if pose_yaml_path is None:
        return
    if not os.path.isfile(pose_yaml_path):
        raise FileNotFoundError(f'DYNAMICAUG_CAMERA_POSE_YAML 不存在: {pose_yaml_path}')

    camera_name = 'head_camera'
    cam_entry = getattr(ctx, '_source_camera', {}).get(camera_name)
    if not isinstance(cam_entry, dict):
        raise KeyError(f'DYNAMICAUG_CAMERA_POSE_YAML 已设置，但 source observation 缺少 {camera_name}')

    from visualization.camera_trajectory import load_camera_params_from_pose_yaml

    extrinsic_template = np.asarray(
        cam_entry.get('extrinsic_cv', np.zeros((3, 4), dtype=np.float64)),
        dtype=np.float64,
    )
    if extrinsic_template.ndim == 3:
        extrinsic_template = extrinsic_template[0]

    params = load_camera_params_from_pose_yaml(
        pose_yaml_path,
        num_frames=1,
        width=int(cam_entry.get('width', 320)),
        height=int(cam_entry.get('height', 240)),
        extrinsic_template=extrinsic_template,
    )
    if not params:
        raise ValueError(f'无法从 pose.yaml 生成相机参数: {pose_yaml_path}')

    intrinsic, extrinsic, width, height = params[0]
    cam_entry['intrinsic_cv'] = np.asarray(intrinsic, dtype=np.float64)
    cam_entry['extrinsic_cv'] = np.asarray(extrinsic, dtype=np.float64)
    cam_entry['width'] = int(width)
    cam_entry['height'] = int(height)
    ctx._source_camera[camera_name] = cam_entry
    ctx._source_camera_pose_yaml_override = {
        'camera_name': camera_name,
        'pose_yaml_path': pose_yaml_path,
        'width': int(width),
        'height': int(height),
    }
    cprint(f"[INFO] 使用 DYNAMICAUG_CAMERA_POSE_YAML 覆盖 {camera_name} 相机参数: {pose_yaml_path}", 'cyan')


def _maybe_override_robot_pose_from_pose_yaml(ctx) -> None:
    pose_yaml_path = _camera_pose_yaml_path_from_env('DYNAMICAUG_ROBOT_BASE_POSE_YAML')
    if pose_yaml_path is None:
        return
    if not os.path.isfile(pose_yaml_path):
        raise FileNotFoundError(f'DYNAMICAUG_ROBOT_BASE_POSE_YAML 不存在: {pose_yaml_path}')

    try:
        import yaml
    except Exception as exc:
        raise RuntimeError('解析 DYNAMICAUG_ROBOT_BASE_POSE_YAML 需要 PyYAML。') from exc

    with open(pose_yaml_path, 'r', encoding='utf-8') as f:
        pose_data = yaml.safe_load(f) or {}

    right_matrix = _as_homogeneous_transform(pose_data.get('cam_to_base_matrix'), name='cam_to_base_matrix')
    left_matrix = _as_homogeneous_transform(pose_data.get('left_arm_cam_to_base_matrix'), name='left_arm_cam_to_base_matrix')
    camera_entry = getattr(ctx, '_source_camera', {}).get('head_camera')
    if not isinstance(camera_entry, dict):
        raise KeyError('DYNAMICAUG_ROBOT_BASE_POSE_YAML 已设置，但 source observation 缺少 head_camera')
    source_extrinsic = camera_entry.get('extrinsic_cv', None)
    if source_extrinsic is None:
        raise KeyError('DYNAMICAUG_ROBOT_BASE_POSE_YAML 已设置，但 source observation 缺少 head_camera/extrinsic_cv')
    world_from_camera = np.linalg.inv(_as_homogeneous_transform(source_extrinsic, name='head_camera.extrinsic_cv'))
    world_from_right_base = world_from_camera @ np.linalg.inv(right_matrix)
    world_from_left_base = world_from_camera @ np.linalg.inv(left_matrix)
    default_left_pose = None if getattr(ctx, 'ik_robot_pose_left', None) is None else np.asarray(ctx.ik_robot_pose_left, dtype=np.float64).reshape(-1).tolist()
    default_right_pose = None if getattr(ctx, 'ik_robot_pose_right', None) is None else np.asarray(ctx.ik_robot_pose_right, dtype=np.float64).reshape(-1).tolist()
    ctx._default_ik_robot_pose_left = default_left_pose
    ctx._default_ik_robot_pose_right = default_right_pose
    ctx.ik_robot_pose_left = _pose7_from_homogeneous_transform(world_from_left_base)
    ctx.ik_robot_pose_right = _pose7_from_homogeneous_transform(world_from_right_base)
    relative_left_in_right = left_matrix @ np.linalg.inv(right_matrix)
    ctx._robot_base_pose_yaml_override = {
        'pose_yaml_path': pose_yaml_path,
        'camera_name': 'head_camera',
        'camera_pose_source': 'source_observation_extrinsic_cv',
        'default_ik_robot_pose_left': default_left_pose,
        'default_ik_robot_pose_right': default_right_pose,
        'ik_robot_pose_left': list(ctx.ik_robot_pose_left),
        'ik_robot_pose_right': list(ctx.ik_robot_pose_right),
        'derived_world_from_right_base': world_from_right_base.tolist(),
        'derived_world_from_left_base': world_from_left_base.tolist(),
        'right_base_from_camera': right_matrix.tolist(),
        'left_base_from_camera': left_matrix.tolist(),
        'world_from_camera': world_from_camera.tolist(),
        'relative_left_base_from_right_base': relative_left_in_right.tolist(),
    }
    cprint(f"[INFO] 使用 DYNAMICAUG_ROBOT_BASE_POSE_YAML 覆盖左右臂基座位姿: {pose_yaml_path}", 'cyan')


def write_episode_meta(h5_obj, meta: Optional[Dict[str, Any]]) -> None:
    """Persist DynamicAug metadata into the HDF5 file for downstream inspection."""
    if not meta:
        return
    for name in META_GROUP_CANDIDATES:
        if name in h5_obj:
            del h5_obj[name]
    grp = h5_obj.create_group(META_GROUP_NAME)
    grp.attrs['json'] = json.dumps(_json_ready(meta), ensure_ascii=False, sort_keys=True)


def update_episode_meta(episode_path: str, meta: Optional[Dict[str, Any]]) -> bool:
    """Update metadata for a previously written single-episode HDF5."""
    if not meta:
        return False
    import h5py

    with h5py.File(episode_path, 'a') as f:
        write_episode_meta(f, meta)
    return True


def validate_episode_l2(episode_path: str, source_h5_path: str, l2_threshold: float, active_arm: str = 'right') -> tuple:
    """
    验证单个 episode 的 IK L2 误差

    Args:
        episode_path: 生成的 episode HDF5 文件路径
        source_h5_path: 源数据 HDF5 文件路径
        l2_threshold: L2 阈值（超过则认为不合格）
        active_arm: 'left' 或 'right'

    Returns:
        (is_valid, avg_l2, max_l2): 是否合格，平均 L2，最大 L2
    """
    import h5py
    import numpy as np

    def _load_source_frame_schedule(gen_f, *, generated_len: int, source_len: int):
        meta_group = _resolve_episode_meta_group(gen_f)
        if meta_group is None:
            return None
        try:
            meta_json = meta_group.attrs.get('json', '')
            if not meta_json:
                return None
            meta = json.loads(meta_json)
            dynamic_debug = meta.get('dynamic_debug', None)
            if not isinstance(dynamic_debug, dict):
                return None
            schedule = dynamic_debug.get('source_frame_schedule', None)
            if schedule is None:
                return None
            arr = np.asarray(schedule, dtype=np.int32).reshape(-1)
            if arr.size == 0:
                return None
            if arr.size != int(generated_len):
                if arr.size < int(generated_len):
                    arr = np.pad(arr, (0, int(generated_len) - arr.size), constant_values=int(arr[-1]))
                else:
                    arr = arr[:int(generated_len)]
            return np.clip(arr, 0, int(source_len) - 1).astype(np.int32)
        except Exception:
            return None

    try:
        with h5py.File(source_h5_path, 'r') as src_f:
            src_joint = src_f['joint_action/vector'][()]

        with h5py.File(episode_path, 'r') as gen_f:
            gen_joint = gen_f['joint_action/vector'][()]
            source_frame_schedule = _load_source_frame_schedule(
                gen_f,
                generated_len=int(gen_joint.shape[0]),
                source_len=int(src_joint.shape[0]),
            )

        if source_frame_schedule is not None:
            src_joint = np.asarray(src_joint[source_frame_schedule], dtype=np.float32)
            gen_joint = np.asarray(gen_joint, dtype=np.float32)
        else:
            common_len = min(int(src_joint.shape[0]), int(gen_joint.shape[0]))
            if common_len <= 0:
                raise ValueError(f'joint_action 长度非法：src={src_joint.shape} gen={gen_joint.shape}')
            src_joint = np.asarray(src_joint[:common_len], dtype=np.float32)
            gen_joint = np.asarray(gen_joint[:common_len], dtype=np.float32)

        # 提取目标手臂的关节角 (左臂 0:6, 右臂 7:13)
        if active_arm.lower() == 'right':
            src_arm = src_joint[:, 7:13]
            gen_arm = gen_joint[:, 7:13]
        else:
            src_arm = src_joint[:, 0:6]
            gen_arm = gen_joint[:, 0:6]

        # 计算 L2 误差
        l2_per_frame = np.linalg.norm(src_arm - gen_arm, axis=1)
        avg_l2 = float(np.mean(l2_per_frame))
        max_l2 = float(np.max(l2_per_frame))

        is_valid = (avg_l2 <= l2_threshold)

        return is_valid, avg_l2, max_l2

    except Exception as e:
        cprint(f"[ERROR] L2 验证失败: {e}", 'red')
        return False, float('inf'), float('inf')


def load_from_hdf5(ctx, hdf5_path: str) -> None:
    cprint(f"正在加载数据: {hdf5_path}", "blue")
    if not (str(hdf5_path).endswith('.hdf5') or str(hdf5_path).endswith('.h5')):
        raise RuntimeError(f"仅支持 HDF5，当前为: {hdf5_path}")

    try:
        import h5py
    except Exception:
        raise RuntimeError('加载 .hdf5 需要 h5py，请在环境中安装 h5py。')

    ctx._source_h5_path = os.path.expanduser(str(hdf5_path))
    ctx._source_endpose = None
    ctx._source_point_cloud_dtype = None
    ctx._source_camera = {}
    ctx._source_camera_pose_yaml_override = None
    ctx._robot_base_pose_yaml_override = None
    ctx._source_endpose_coordinate_override = None
    ctx._source_endpose_raw = None
    ctx._source_endpose_rebuild_urdf_tree = None
    ctx._default_ik_robot_pose_left = None
    ctx._default_ik_robot_pose_right = None

    with h5py.File(os.path.expanduser(hdf5_path), 'r') as f:
        try:
            if 'observation' in f and isinstance(f['observation'], h5py.Group):
                obs = f['observation']
                for cam_name in obs.keys():
                    camg = obs[cam_name]
                    if not isinstance(camg, h5py.Group):
                        continue
                    entry = {}
                    for kk in ['intrinsic_cv', 'extrinsic_cv', 'cam2world_gl']:
                        if kk in camg:
                            entry[kk] = camg[kk][()]
                    if 'depth' in camg:
                        d = camg['depth']
                        if len(d.shape) >= 3:
                            entry['height'] = int(d.shape[1])
                            entry['width'] = int(d.shape[2])
                    if 'width' not in entry or 'height' not in entry:
                        entry['width'] = 320
                        entry['height'] = 240
                    ctx._source_camera[cam_name] = entry
        except Exception:
            ctx._source_camera = {}

        _maybe_override_source_camera_from_pose_yaml(ctx)
        _maybe_override_robot_pose_from_pose_yaml(ctx)

        if 'endpose' not in f:
            raise KeyError('HDF5 缺少 "endpose" 数据集')
        raw_end_pose = f['endpose'][:]

        # PROBLEM FIX: action was aliased to endpose.
        # We try to load 'joint_action/vector' or 'action' if available to preserve joint info for IK seeding.
        joint_action = None
        prefer_joint_action = str(os.getenv('DYNAMICAUG_PREFER_JOINT_ACTION', '1')).strip().lower() not in {'0', 'false', 'no', 'off'}
        if prefer_joint_action and 'joint_action' in f:
            jg = f['joint_action']
            if isinstance(jg, h5py.Group) and 'vector' in jg:
                joint_action = jg['vector'][:]
        elif prefer_joint_action and 'action' in f:
            joint_action = f['action'][:]

        joint_state = None
        if 'joint_state' in f:
            jsg = f['joint_state']
            if isinstance(jsg, h5py.Group) and 'vector' in jsg:
                joint_state = jsg['vector'][:]
            elif hasattr(jsg, 'shape'):
                joint_state = jsg[:]

        end_pose = _maybe_rebuild_source_endpose_from_joint_action(ctx, raw_end_pose, joint_action)
        ctx._source_endpose = np.asarray(end_pose, dtype=np.float32)

        # We store joint_action separately if possible

        if 'pointcloud' not in f:
            raise KeyError('HDF5 缺少 "pointcloud" 数据集')
        point_cloud = f['pointcloud'][:]
        try:
            ctx._source_point_cloud_dtype = np.asarray(point_cloud).dtype
        except Exception:
            ctx._source_point_cloud_dtype = None

        try:
            if hasattr(point_cloud, 'shape') and len(point_cloud.shape) >= 2:
                ctx._pcd_num = int(point_cloud.shape[1])
            else:
                ctx._pcd_num = 2048
        except Exception:
            ctx._pcd_num = 2048

        if 'episode_ends' in f:
            episode_ends = f['episode_ends'][:]
        else:
            episode_ends = np.array([end_pose.shape[0]], dtype=np.int64)

        data_dict = {'end_pose': end_pose, 'point_cloud': point_cloud}
        if joint_action is not None:
             data_dict['joint_action'] = joint_action
             # PROBLEM FIX: ReplayBuffer might drop extra keys. Store in ctx explicitly for retrieval.
             ctx._source_joint_action = joint_action
        else:
             ctx._source_joint_action = None
        if joint_state is not None:
             data_dict['joint_state'] = joint_state
             ctx._source_joint_state = joint_state
        else:
             ctx._source_joint_state = None

        root = {
            'meta': {'episode_ends': episode_ends},
            'data': data_dict,
        }
        ctx.replay_buffer = ctx._replay_buffer_ctor(root)

    ctx.n_source_episodes = ctx.replay_buffer.n_episodes
    ctx.demo_name = os.path.basename(hdf5_path).split(".")[0]

    ee0 = ctx._infer_ee_xyz_start()
    try:
        side = 'right' if int(ee0) == 7 else 'left'
        source_endpose = getattr(ctx, '_source_endpose', None)
        source_single_arm_side = str(getattr(ctx, 'source_single_arm_active_side', '') or '').strip().lower()
        if isinstance(source_endpose, np.ndarray) and source_endpose.ndim == 2 and source_endpose.shape[1] == 7 and source_single_arm_side in {'left', 'right'}:
            side = source_single_arm_side
        cprint(f"[INFO] active_arm={getattr(ctx, 'active_arm', 'auto')} -> 使用 {side} endpose xyz 切片 [{ee0}:{ee0+3}]", 'yellow')
    except Exception:
        pass


def save_episodes(ctx, generated_episodes, save_dir: str) -> None:
    import h5py

    def _normalize_episode_point_cloud(raw_point_cloud, *, ref_dtype, allow_variable_padding: bool, padding_mode: str):
        if isinstance(raw_point_cloud, np.ndarray) and raw_point_cloud.ndim == 3:
            arr = raw_point_cloud
            if ref_dtype is not None:
                try:
                    arr = np.asarray(arr, dtype=ref_dtype)
                except Exception:
                    arr = np.asarray(arr)
            else:
                arr = np.asarray(arr)
            counts = [int(arr.shape[1])] * int(arr.shape[0])
            return arr, counts, False

        frames = [np.asarray(frame) for frame in list(raw_point_cloud)]
        if not frames:
            return np.zeros((0, 0, 6), dtype=np.float32), [], False

        feat_dim = 6
        for frame in frames:
            if getattr(frame, 'ndim', 0) == 2 and frame.shape[1] > 0:
                feat_dim = int(frame.shape[1])
                break

        lengths = [int(frame.shape[0]) if getattr(frame, 'ndim', 0) == 2 else 0 for frame in frames]
        ragged = len(set(lengths)) > 1

        if not ragged:
            try:
                stacked = np.stack(frames, axis=0)
            except Exception:
                stacked = np.asarray(frames)
            if ref_dtype is not None:
                try:
                    stacked = np.asarray(stacked, dtype=ref_dtype)
                except Exception:
                    stacked = np.asarray(stacked)
            else:
                stacked = np.asarray(stacked)
            return stacked, lengths, False

        if not allow_variable_padding:
            raise ValueError(
                "episode pointcloud has variable frame sizes after scene editing; "
                "set allow_variable_pointcloud_padding=true for debug visualization."
            )

        pad_dtype = np.float32
        if ref_dtype is not None:
            try:
                if np.issubdtype(np.dtype(ref_dtype), np.floating):
                    pad_dtype = np.dtype(ref_dtype)
            except Exception:
                pass

        max_n = max(lengths) if lengths else 0
        padding_mode = str(padding_mode or 'nan').strip().lower()
        if padding_mode not in {'nan', 'repeat'}:
            raise ValueError(f'Unsupported variable pointcloud padding mode: {padding_mode}')

        padded = np.full((len(frames), max_n, feat_dim), np.nan, dtype=pad_dtype)
        for idx, frame in enumerate(frames):
            if getattr(frame, 'ndim', 0) != 2 or frame.shape[0] == 0:
                continue
            frame_arr = np.asarray(frame, dtype=pad_dtype)
            copy_n = min(int(frame_arr.shape[0]), int(max_n))
            padded[idx, :copy_n, :frame_arr.shape[1]] = frame_arr[:copy_n]
            if padding_mode == 'repeat' and copy_n > 0 and copy_n < int(max_n):
                deficit = int(max_n) - copy_n
                repeat_idx = np.arange(deficit, dtype=np.int64) % copy_n
                padded[idx, copy_n:int(max_n), :frame_arr.shape[1]] = frame_arr[repeat_idx]
        return padded, lengths, True

    base_dir = save_dir.replace('.hdf5', '_episodes')
    overwrite = bool(getattr(ctx, 'overwrite_episodes', False))
    if overwrite and os.path.isdir(base_dir):
        cprint(f"[WARN] 覆盖已有输出目录: {base_dir}", "yellow")
        shutil.rmtree(base_dir, ignore_errors=True)
    os.makedirs(base_dir, exist_ok=True)
    cprint(f"Saving each episode to {base_dir}", "green")

    source_h5_path = getattr(ctx, '_source_h5_path', None)
    source_cache = None
    if source_h5_path and os.path.exists(source_h5_path):
        try:
            with h5py.File(source_h5_path, 'r') as sf:
                source_cache = {
                    'loop_counter': sf['loop_counter'][()] if 'loop_counter' in sf else None,
                    'object_pos': {},
                    'observation': {},
                }
                if 'object_pos' in sf:
                    for k in sf['object_pos'].keys():
                        source_cache['object_pos'][k] = sf['object_pos'][k][()]
                if 'observation' in sf:
                    for cam in sf['observation'].keys():
                        cg = sf['observation'][cam]
                        source_cache['observation'][cam] = {}
                        for kk in cg.keys():
                            source_cache['observation'][cam][kk] = cg[kk][()]
        except Exception:
            source_cache = None

    def _match_length(arr, T, axis0=True):
        if arr is None:
            return None
        a = np.asarray(arr)
        if not axis0:
            return a
        if a.shape == ():
            return a
        if a.shape[0] == T:
            return a
        if a.shape[0] > T:
            return a[:T]
        pad_len = T - a.shape[0]
        if a.shape[0] == 0:
            pad_val = np.zeros(a.shape[1:], dtype=a.dtype)
        else:
            pad_val = a[-1]
        pad = np.repeat(np.expand_dims(pad_val, 0), pad_len, axis=0)
        return np.concatenate([a, pad], axis=0)

    start_idx = 0
    if not overwrite:
        existing = glob.glob(os.path.join(base_dir, 'episode*.hdf5'))
        if existing:
            try:
                import re
                nums = []
                for p in existing:
                    m = re.search(r'episode(?:_)?(\d+)\.hdf5$', os.path.basename(p))
                    if m:
                        nums.append(int(m.group(1)))
                if nums:
                    start_idx = max(nums) + 1
                else:
                    start_idx = len(existing)
            except Exception:
                start_idx = len(existing)

    strict = bool(getattr(ctx, 'strict_output_match_source', False))

    def _cast_like(arr, ref):
        if not strict or ref is None:
            return np.asarray(arr)
        try:
            return np.asarray(arr, dtype=np.asarray(ref).dtype)
        except Exception:
            return np.asarray(arr)

    def _normalize_endpose(arr, ref):
        a = _cast_like(arr, ref)
        if isinstance(a, np.ndarray) and a.dtype == object:
            try:
                a = np.stack([np.asarray(x) for x in arr], axis=0)
            except Exception:
                a = np.asarray([np.asarray(x) for x in arr])
        if not isinstance(a, np.ndarray):
            a = np.asarray(a)
        if a.ndim == 0:
            a = a.reshape(1, 1)
        if a.ndim == 1 and ref is not None:
            ref_arr = np.asarray(ref)
            if ref_arr.ndim == 2 and ref_arr.shape[1] > 0:
                d = int(ref_arr.shape[1])
                if a.size % d == 0:
                    try:
                        a = a.reshape(-1, d)
                    except Exception:
                        pass
        return a

    ref_endpose = getattr(ctx, '_source_endpose', None)
    ref_pcd_dtype = getattr(ctx, '_source_point_cloud_dtype', None)
    allow_variable_padding = bool(getattr(ctx, 'allow_variable_pointcloud_padding', False))
    variable_pointcloud_padding_mode = str(getattr(ctx, 'variable_pointcloud_padding_mode', 'nan') or 'nan').strip().lower()

    for rel_idx, ep in enumerate(generated_episodes):
        idx = start_idx + rel_idx
        ep_agent_pos = _normalize_endpose(ep["end_pose"], ref_endpose)
        ep_point_cloud, pointcloud_counts, pointcloud_padded = _normalize_episode_point_cloud(
            ep["point_cloud"],
            ref_dtype=ref_pcd_dtype if strict else None,
            allow_variable_padding=allow_variable_padding,
            padding_mode=variable_pointcloud_padding_mode,
        )
        ep_action = np.array(ep["end_pose"])
        T = ep_agent_pos.shape[0]
        ep_path = os.path.join(base_dir, f'episode{idx}.hdf5')

        with h5py.File(ep_path, 'w') as f:
            f.create_dataset('endpose', data=ep_agent_pos, compression='gzip')

            ja_grp = f.create_group('joint_action')
            try:
                legacy_synth = bool(getattr(ctx, 'synth_joint_action_from_endpose', False))
                backend = getattr(ctx, 'joint_action_synth_backend', None)
                backend = None if backend is None else str(backend).strip().lower()
                if not backend:
                    backend = 'ik' if legacy_synth else 'none'
                if backend not in ['none', 'ik', 'piper_pinocchio', 'piper_sdk_fk_ik', 'curobo_motiongen']:
                    backend = 'none'

                if 'joint_action' in ep:
                    existing_joint = ep['joint_action']
                    if isinstance(existing_joint, dict) and 'vector' in existing_joint:
                        ja_vec = np.asarray(existing_joint['vector'])
                        ja_parts = {
                            str(k): np.asarray(v)
                            for k, v in existing_joint.items()
                            if str(k) != 'vector'
                        }
                    else:
                        ja_vec = np.asarray(existing_joint)
                        ja_parts = None
                elif backend in ['ik', 'piper_pinocchio', 'piper_sdk_fk_ik', 'curobo_motiongen']:
                    init_qpos = None
                    if True: # Removed try-except for DEBUG
                        if 'seed_qpos' in ep:
                           init_qpos = ep['seed_qpos']
                           # print(f"DEBUG: Using Seed Qpos passed from augment: {init_qpos}")
                    # except Exception:
                    #    pass

                    if init_qpos is None and backend == 'piper_sdk_fk_ik':
                        try:
                            source_joint_state = getattr(ctx, '_source_joint_state', None)
                            if source_joint_state is not None and np.asarray(source_joint_state).ndim == 2:
                                init_qpos = np.asarray(source_joint_state)[:T]
                        except Exception:
                            pass
                    ja_vec, ja_parts = ctx._synth_joint_action_vector_from_endpose(ep_agent_pos, init_qpos=init_qpos)
                else:
                    ja_vec = np.asarray(ep_action)
                    ja_parts = None

                layout = {
                    'order': ['left_arm', 'left_gripper', 'right_arm', 'right_gripper'],
                    'dims': {'left_arm': 6, 'left_gripper': 1, 'right_arm': 6, 'right_gripper': 1},
                }

                ja_grp.create_dataset('vector', data=ja_vec, compression='gzip')

                if ja_parts is not None:
                    for name, data in ja_parts.items():
                        try:
                            ja_grp.create_dataset(name, data=_match_length(data, T), compression='gzip')
                        except Exception:
                            pass
                if layout is not None and ja_vec.ndim == 2:
                    offset = 0
                    for name in layout['order']:
                        dim = int(layout['dims'][name])
                        if dim <= 0:
                            continue
                        if offset + dim <= ja_vec.shape[1]:
                            data = ja_vec[:, offset] if dim == 1 else ja_vec[:, offset:offset + dim]
                            try:
                                if name not in ja_grp:
                                    ja_grp.create_dataset(name, data=data, compression='gzip')
                            except Exception:
                                pass
                        offset += dim

                if layout is not None:
                    try:
                        f.attrs['demogen_joint_action_synth_backend'] = backend
                    except Exception:
                        pass
                    for name in layout['order']:
                        if name in ja_grp:
                            continue
                        dim = int(layout['dims'][name])
                        if dim <= 0:
                            continue
                        shape = (T,) if dim == 1 else (T, dim)
                        try:
                            ja_grp.create_dataset(name, data=np.zeros(shape, dtype=ja_vec.dtype), compression='gzip')
                        except Exception:
                            pass
            except Exception as e_ja:
                raise RuntimeError(
                    f"joint_action write failed for episode {idx}: {type(e_ja).__name__}: {str(e_ja)}"
                ) from e_ja

            if source_cache is not None and source_cache.get('loop_counter') is not None:
                lc = _match_length(source_cache['loop_counter'], T)
                f.create_dataset('loop_counter', data=lc, compression='gzip')
            else:
                f.create_dataset('loop_counter', data=np.zeros((T,), dtype=np.int64), compression='gzip')

            obj_grp = f.create_group('object_pos')
            episode_object_pos = ep.get('object_pos', None)
            if episode_object_pos is not None:
                if isinstance(episode_object_pos, dict):
                    for name, val in episode_object_pos.items():
                        obj_grp.create_dataset(str(name), data=_match_length(val, T), compression='gzip')
                else:
                    obj_name = None
                    try:
                        obj_name = ctx.mask_names.get('object', None)
                    except Exception:
                        obj_name = None
                    if not obj_name:
                        obj_name = 'hammer'
                    obj_grp.create_dataset(str(obj_name), data=_match_length(episode_object_pos, T), compression='gzip')
            elif source_cache is not None and source_cache.get('object_pos'):
                for name, val in source_cache['object_pos'].items():
                    v = _match_length(val, T)
                    obj_grp.create_dataset(name, data=v, compression='gzip')
            else:
                obj_name = None
                try:
                    obj_name = ctx.mask_names.get('object', None)
                except Exception:
                    obj_name = None
                if not obj_name:
                    obj_name = 'hammer'
                obj_grp.create_dataset(obj_name, data=np.zeros((T, 7), dtype=np.float32), compression='gzip')

            obs_grp = f.create_group('observation')
            for cam in ['head_camera', 'left_camera', 'right_camera']:
                cg = obs_grp.create_group(cam)
                if source_cache is not None and cam in source_cache.get('observation', {}):
                    src_cam = source_cache['observation'][cam]
                    for kk in ['cam2world_gl', 'depth', 'extrinsic_cv', 'intrinsic_cv', 'rgb']:
                        if kk not in src_cam:
                            continue
                        v = src_cam[kk]
                        if np.asarray(v).shape != () and np.asarray(v).ndim >= 1 and kk != 'rgb':
                            v = _match_length(v, T)
                        else:
                            v = _match_length(v, T)
                        try:
                            cg.create_dataset(kk, data=v, compression='gzip')
                        except Exception:
                            cg.create_dataset(kk, data=v)
                else:
                    cg.create_dataset('cam2world_gl', data=np.zeros((T, 4, 4), dtype=np.float32), compression='gzip')
                    try:
                        cg.create_dataset('depth', data=np.zeros((T, 240, 320), dtype=np.float64), compression='gzip')
                    except Exception:
                        cg.create_dataset('depth', data=np.zeros((T, 4, 4), dtype=np.float64), compression='gzip')
                    cg.create_dataset('extrinsic_cv', data=np.zeros((T, 3, 4), dtype=np.float32), compression='gzip')
                    cg.create_dataset('intrinsic_cv', data=np.zeros((T, 3, 3), dtype=np.float32), compression='gzip')
                    cg.create_dataset('rgb', data=np.zeros((T,), dtype='S1'))

            f.create_dataset('pointcloud', data=ep_point_cloud.astype(np.float32), compression='gzip')

            if pointcloud_padded:
                meta = ep.get('_dynamicaug_meta') or ep.get('_demogen_meta') or {}
                debug_meta = dict(meta)
                debug_meta['variable_pointcloud_counts'] = [int(v) for v in pointcloud_counts]
                debug_meta['variable_pointcloud_padding'] = variable_pointcloud_padding_mode
                debug_meta.setdefault('pointcloud_fixed_size', variable_pointcloud_padding_mode == 'repeat')
                debug_meta.setdefault('pointcloud_frame_count', int(len(pointcloud_counts)))
                write_episode_meta(f, debug_meta)
            else:
                meta = ep.get('_dynamicaug_meta') or ep.get('_demogen_meta') or {}
                debug_meta = dict(meta)
                debug_meta.setdefault('pointcloud_fixed_size', True)
                debug_meta.setdefault('pointcloud_frame_count', int(len(pointcloud_counts)))
                write_episode_meta(f, debug_meta)

        cprint(f'Saved: {ep_path}', 'cyan')
