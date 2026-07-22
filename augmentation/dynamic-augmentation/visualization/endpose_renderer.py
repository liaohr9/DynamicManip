from __future__ import annotations

from functools import lru_cache
import json
import os
from typing import List, Optional, Sequence, Tuple

import h5py
import numpy as np

from .camera_trajectory import maybe_camera_params_from_auto_vis_pose_yaml
from .contracts import EndPoseOverlaySpec
from utils.demo import robot_loader_helper
from utils.ik import ik_utils


def _read_dynamicaug_meta_json(h5_path: str) -> dict:
    try:
        with h5py.File(h5_path, "r") as f:
            meta_group = f.get("_dynamicaug_meta")
            if meta_group is None:
                meta_group = f.get("_demogen_meta")
            if meta_group is None:
                return {}
            meta_json = meta_group.attrs.get("json", "")
            if isinstance(meta_json, (bytes, np.bytes_)):
                meta_json = meta_json.decode("utf-8", errors="ignore")
            return dict(json.loads(str(meta_json))) if meta_json else {}
    except Exception:
        return {}


def _load_numeric_endpose(h5_path: str) -> np.ndarray | None:
    with h5py.File(h5_path, "r") as f:
        if "endpose" not in f:
            return None
        raw = np.asarray(f["endpose"][...], dtype=object)
    try:
        arr = np.asarray(raw, dtype=np.float32)
    except Exception:
        return None
    if arr.ndim == 2 and arr.shape[1] >= 3 and np.all(np.isfinite(arr[:, :3])):
        return arr
    return None


def _extract_xyz_from_endpose(endpose: np.ndarray, active_arm: str, h5_path: str) -> np.ndarray:
    if endpose.ndim != 2 or endpose.shape[1] < 3:
        raise ValueError(f"{h5_path} endpose 维度不足以提取 xyz: {endpose.shape}")
    if endpose.shape[1] == 7:
        # 真机单臂 source / replay 合成数据通常是 7 维 endpose；即使语义 active_arm=right，
        # 这里的 xyz 仍然存放在 [0:3]，不能按双臂布局去取 [7:10]。
        return endpose[:, 0:3]
    side = str(active_arm or "right").lower()
    if side == "left":
        return endpose[:, 0:3]
    if endpose.shape[1] < 10:
        raise ValueError(f"{h5_path} endpose 维度不足以提取 right xyz: {endpose.shape}")
    return endpose[:, 7:10]


def _source_rebuild_meta_from_hint(hint_h5_path: Optional[str]) -> dict:
    if not hint_h5_path:
        return {}
    meta = _read_dynamicaug_meta_json(str(hint_h5_path))
    rebuild = meta.get("source_endpose_rebuild", {})
    return dict(rebuild) if isinstance(rebuild, dict) else {}


def _load_joint_action_vector(h5_path: str) -> np.ndarray | None:
    with h5py.File(h5_path, "r") as f:
        if "joint_action" in f and isinstance(f["joint_action"], h5py.Group) and "vector" in f["joint_action"]:
            return np.asarray(f["joint_action"]["vector"][...], dtype=np.float64)
        if "joint_action/vector" in f:
            return np.asarray(f["joint_action/vector"][...], dtype=np.float64)
    return None


def _default_cfob_piper_rebuild_meta(h5_path: str) -> dict:
    normalized = str(h5_path or "")
    if "catch_falling_object" not in normalized:
        return {}
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
    return {
        "source_embodiment_name": "piper",
        "source_urdf_path": os.path.join(repo_root, "assets/embodiments/piper/piper.urdf"),
        "source_curobo_yml_path": os.path.join(repo_root, "assets/embodiments/piper/curobo_dynamicaug.yml"),
        "joint_names": ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"],
        "ee_link_name": "link6",
        "robot_pose": [0.3, -0.45, 0.75, 0.707, 0.0, 0.0, 0.707],
        "global_trans": [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]],
        "delta": [[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
        "gripper_bias": 0.12,
        "gripper_offset": 0.12,
        "is_endpose": True,
        "fk_backend": "piper_curobo",
    }


@lru_cache(maxsize=4)
def _load_curobo_robot_model(yml_path: str):
    from curobo.cuda_robot_model.cuda_robot_model import CudaRobotModel, CudaRobotModelConfig
    from curobo.types.base import TensorDeviceType

    cfg = CudaRobotModelConfig.from_robot_yaml_file(str(yml_path), tensor_args=TensorDeviceType())
    return CudaRobotModel(cfg)


def _fk_link_pose_with_curobo(q_seq: np.ndarray, yml_path: str, ee_link_name: str) -> tuple[np.ndarray, np.ndarray]:
    import torch

    model = _load_curobo_robot_model(str(yml_path))
    q = np.asarray(q_seq, dtype=np.float32)
    device = model.tensor_args.device
    tensor_q = torch.as_tensor(q, device=device, dtype=model.tensor_args.dtype)
    with torch.no_grad():
        state = model.get_state(tensor_q, link_name=str(ee_link_name or "link6"))
    pos = state.ee_position.detach().cpu().numpy().astype(np.float64)
    quat = state.ee_quaternion.detach().cpu().numpy().astype(np.float64)
    return pos, quat


def _quat_wxyz_to_rot_batch(quat: np.ndarray) -> np.ndarray:
    quat = np.asarray(quat, dtype=np.float64).reshape(-1, 4)
    mats = []
    for row in quat:
        mats.append(ik_utils.quat2mat(row))
    return np.asarray(mats, dtype=np.float64)


def _rebuild_source_xyz_from_joint_action(h5_path: str, active_arm: str, rebuild_meta: dict) -> np.ndarray | None:
    joint_action = _load_joint_action_vector(h5_path)
    if joint_action is None or joint_action.ndim != 2 or joint_action.shape[1] < 14:
        return None
    if not rebuild_meta:
        rebuild_meta = _default_cfob_piper_rebuild_meta(h5_path)
    urdf_path = str(rebuild_meta.get("source_urdf_path", "") or "")
    curobo_yml_path = str(rebuild_meta.get("source_curobo_yml_path", "") or "")
    joint_names = [str(x) for x in list(rebuild_meta.get("joint_names", []) or [])]
    ee_link_name = str(rebuild_meta.get("ee_link_name", "link6") or "link6")
    robot_pose = rebuild_meta.get("robot_pose", None)
    embodiment_name = str(rebuild_meta.get("source_embodiment_name", "") or "")
    if (not urdf_path and not curobo_yml_path) or not joint_names or robot_pose is None:
        return None
    world_from_base = ik_utils.pose7_to_matrix(robot_pose)
    source_cfg = None
    if embodiment_name:
        try:
            _, _, source_cfg = robot_loader_helper.load_embodiment_config_by_name(embodiment_name)
        except Exception:
            source_cfg = None
    global_trans = np.asarray(rebuild_meta.get("global_trans", np.eye(3)), dtype=np.float64).reshape(3, 3)
    delta = np.asarray(rebuild_meta.get("delta", np.eye(3)), dtype=np.float64).reshape(3, 3)
    gripper_bias = float(rebuild_meta.get("gripper_bias", 0.0) or 0.0)
    if source_cfg is not None:
        if "global_trans" not in rebuild_meta and source_cfg.global_trans_matrix is not None:
            global_trans = np.asarray(source_cfg.global_trans_matrix, dtype=np.float64).reshape(3, 3)
        if "delta" not in rebuild_meta and source_cfg.delta_matrix is not None:
            delta = np.asarray(source_cfg.delta_matrix, dtype=np.float64).reshape(3, 3)
        if "gripper_bias" not in rebuild_meta and source_cfg.gripper_bias is not None:
            gripper_bias = float(source_cfg.gripper_bias)
    side = str(active_arm or rebuild_meta.get("active_arm", "right") or "right").lower()
    arm_slice = slice(7, 13) if side == "right" else slice(0, 6)
    q_seq = np.asarray(joint_action[:, arm_slice], dtype=np.float64)
    if curobo_yml_path:
        ee_pos_base, ee_quat_base = _fk_link_pose_with_curobo(q_seq, curobo_yml_path, ee_link_name)
        ee_rot_base = _quat_wxyz_to_rot_batch(ee_quat_base)
        world_from_ee_seq = []
        for pos_base, rot_base in zip(ee_pos_base, ee_rot_base):
            base_from_ee = np.eye(4, dtype=np.float64)
            base_from_ee[:3, :3] = rot_base
            base_from_ee[:3, 3] = pos_base
            world_from_ee_seq.append(world_from_base @ base_from_ee)
    else:
        urdf_tree = ik_utils.parse_urdf_kinematic_tree(urdf_path)
        world_from_ee_seq = []
        for q in q_seq:
            tf_by_link = ik_utils.compute_link_transforms_from_joint_positions(
                urdf_tree,
                {name: float(value) for name, value in zip(joint_names, q.tolist())},
                root_link=urdf_tree.root_link,
            )
            if ee_link_name not in tf_by_link:
                raise ValueError(f"source endpose fallback FK 缺少末端链路: {ee_link_name}")
            world_from_ee_seq.append(world_from_base @ np.asarray(tf_by_link[ee_link_name], dtype=np.float64))
    out = []
    for world_from_ee in world_from_ee_seq:
        world_from_endpose = ik_utils.compose_world_endpose_transform(
            world_from_ee=world_from_ee,
            global_trans_matrix=global_trans,
            delta_matrix=delta,
            gripper_bias=gripper_bias,
            gripper_offset=float(rebuild_meta.get("gripper_offset", 0.12) or 0.12),
            is_endpose=bool(rebuild_meta.get("is_endpose", True)),
        )
        out.append(world_from_endpose[:3, 3].astype(np.float32))
    return np.asarray(out, dtype=np.float32).reshape(-1, 3)


def load_endpose_xyz(h5_path: str, active_arm: str, fallback_hint_h5_path: Optional[str] = None) -> np.ndarray:
    endpose = _load_numeric_endpose(h5_path)
    if endpose is not None:
        return _extract_xyz_from_endpose(endpose, active_arm, h5_path)
    rebuild_meta = _source_rebuild_meta_from_hint(fallback_hint_h5_path)
    rebuilt = _rebuild_source_xyz_from_joint_action(h5_path, active_arm, rebuild_meta)
    if rebuilt is not None:
        return rebuilt
    with h5py.File(h5_path, "r") as f:
        if "endpose" not in f:
            raise KeyError(f"{h5_path} missing endpose")
        shape = tuple(f["endpose"].shape)
    raise ValueError(f"{h5_path} endpose 维度不足以提取 xyz，且无法从 joint_action fallback 重建: {shape}")


def load_camera_params(h5_path: str, camera_name: str, num_frames: Optional[int] = None):
    total = int(num_frames) if num_frames is not None else None
    if total is not None:
        pose_yaml_params = maybe_camera_params_from_auto_vis_pose_yaml(h5_path, camera_name, total)
        if pose_yaml_params is not None:
            return pose_yaml_params
    with h5py.File(h5_path, "r") as f:
        if "observation" not in f:
            return None
        obs = f["observation"]
        if camera_name not in obs:
            return None
        cam = obs[camera_name]
        if "intrinsic_cv" not in cam or "extrinsic_cv" not in cam:
            return None
        intrinsic_all = np.asarray(cam["intrinsic_cv"][...])
        extrinsic_all = np.asarray(cam["extrinsic_cv"][...])
        if "depth" in cam and cam["depth"].ndim >= 3:
            _, height, width = cam["depth"].shape[:3]
            height = int(height)
            width = int(width)
        else:
            width, height = 320, 240

    total = int(num_frames) if num_frames is not None else int(intrinsic_all.shape[0] if intrinsic_all.ndim == 3 else extrinsic_all.shape[0] if extrinsic_all.ndim == 3 else 1)
    params = []
    for t in range(max(total, 1)):
        intrinsic = intrinsic_all[min(t, intrinsic_all.shape[0] - 1)] if intrinsic_all.ndim == 3 else intrinsic_all
        extrinsic = extrinsic_all[min(t, extrinsic_all.shape[0] - 1)] if extrinsic_all.ndim == 3 else extrinsic_all
        params.append((np.asarray(intrinsic, dtype=np.float64), np.asarray(extrinsic, dtype=np.float64), width, height))
    return params


def build_overlay_frames(source_xyz: np.ndarray, synth_xyz: np.ndarray, overlap_l2_thresh: float) -> List[np.ndarray]:
    # 合成数据可能因为 replay/阶段重排与 source 帧数不同；可视化按两者最长帧数展开，
    # 某一侧已经没有帧时只绘制另一侧已有轨迹，避免为了对齐强行截断尾段。
    num_frames = max(int(len(source_xyz)), int(len(synth_xyz)))
    frames: List[np.ndarray] = []
    source_total = int(len(source_xyz))
    synth_total = int(len(synth_xyz))
    for frame_idx in range(num_frames):
        source_visible_count = min(int(frame_idx) + 1, source_total)
        synth_visible_count = min(int(frame_idx) + 1, synth_total)
        source_visible = np.asarray(source_xyz[:source_visible_count], dtype=np.float32).reshape(-1, 3)
        synth_visible = np.asarray(synth_xyz[:synth_visible_count], dtype=np.float32).reshape(-1, 3)
        common_len = min(source_visible_count, synth_visible_count)

        if common_len > 0:
            source_points_common = source_visible[:common_len]
            synth_points_common = synth_visible[:common_len]
            common_time = np.arange(common_len)
            dists = np.linalg.norm(source_points_common - synth_points_common, axis=1)
            overlap_mask = dists < float(overlap_l2_thresh)

            overlap_points = source_points_common[overlap_mask]
            overlap_time = common_time[overlap_mask]
            overlap_colors = np.tile([90, 0, 140], (len(overlap_points), 1))

            source_points = source_points_common[~overlap_mask]
            source_time = common_time[~overlap_mask]
            source_colors = np.tile([70, 120, 230], (len(source_points), 1))

            synth_points_common_unique = synth_points_common[~overlap_mask]
            synth_time_common_unique = common_time[~overlap_mask]
        else:
            overlap_points = np.zeros((0, 3), dtype=np.float32)
            overlap_time = np.zeros((0,), dtype=np.float32)
            overlap_colors = np.zeros((0, 3), dtype=np.float32)
            source_points = np.zeros((0, 3), dtype=np.float32)
            source_time = np.zeros((0,), dtype=np.float32)
            source_colors = np.zeros((0, 3), dtype=np.float32)
            synth_points_common_unique = np.zeros((0, 3), dtype=np.float32)
            synth_time_common_unique = np.zeros((0,), dtype=np.float32)

        source_tail_points = source_visible[common_len:]
        source_tail_time = np.arange(common_len, source_visible_count)
        if source_tail_points.size:
            source_points = np.vstack([source_points, source_tail_points])
            source_time = np.concatenate([source_time, source_tail_time], axis=0).astype(np.float32)
            source_colors = np.tile([70, 120, 230], (len(source_points), 1))

        synth_tail_points = synth_visible[common_len:]
        synth_tail_time = np.arange(common_len, synth_visible_count)
        synth_points_only = np.vstack([synth_points_common_unique, synth_tail_points])
        synth_time_only = np.concatenate([synth_time_common_unique, synth_tail_time], axis=0).astype(np.float32)
        synth_colors = np.tile([255, 0, 0], (len(synth_points_only), 1))

        points = np.vstack([source_points, synth_points_only, overlap_points])
        colors = np.vstack([source_colors, synth_colors, overlap_colors]).astype(np.float32)
        times = np.concatenate([source_time, synth_time_only, overlap_time], axis=0).astype(np.float32)
        frames.append(np.hstack([points, colors, times.reshape(-1, 1)]))
    return frames


def render_overlay_video(
    frames: Sequence[np.ndarray],
    cam_list: Sequence[Tuple[np.ndarray, np.ndarray, int, int]],
    output_path: str,
    *,
    fps: int,
    point_size: int,
    fade_window: int,
    min_alpha: float,
) -> Tuple[Optional[str], Optional[str]]:
    try:
        import cv2
        import imageio
    except Exception as exc:
        print(f"[警告] 缺少可视化依赖（cv2/imageio），跳过 endpose: {exc}")
        return None, None

    if not frames:
        return None, None

    _, _, width, height = cam_list[0]
    width, height = int(width), int(height)
    gif_path = output_path if output_path.endswith('.gif') else output_path.replace('.mp4', '.gif').replace('.avi', '.gif')
    os.makedirs(os.path.dirname(gif_path) or '.', exist_ok=True)

    gif_frames = []
    for frame_id, (pcd, (intrinsic, extrinsic, _, _)) in enumerate(zip(frames, cam_list)):
        img = np.full((height, width, 3), 255, dtype=np.uint8)
        xyz = pcd[:, :3]
        rgb = pcd[:, 3:6]
        time_idx = pcd[:, 6] if pcd.shape[1] >= 7 else None
        world_xyz = np.hstack([xyz, np.ones((xyz.shape[0], 1), dtype=np.float64)])
        cam_xyz = (np.asarray(extrinsic, dtype=np.float64) @ world_xyz.T).T
        z = cam_xyz[:, 2]
        valid = z > 1e-6
        if np.any(valid):
            cam_xyz = cam_xyz[valid]
            rgb_valid = rgb[valid]
            z_valid = z[valid]
            u = (intrinsic[0, 0] * cam_xyz[:, 0] / z_valid) + intrinsic[0, 2]
            v = (intrinsic[1, 1] * cam_xyz[:, 1] / z_valid) + intrinsic[1, 2]
            u = u.astype(int)
            v = v.astype(int)

            if time_idx is not None:
                time_valid = time_idx[valid]
                order = np.lexsort((-z_valid, time_valid))
            else:
                time_valid = None
                order = np.argsort(z_valid)[::-1]

            for draw_idx, (pt_u, pt_v, color) in enumerate(zip(u[order], v[order], rgb_valid[order])):
                draw_color = np.asarray(color, dtype=np.float64)
                if time_valid is not None:
                    age = int(frame_id) - int(time_valid[order][draw_idx])
                    if age <= int(fade_window):
                        alpha = max(float(min_alpha), 1.0 - (age / max(float(fade_window), 1.0)))
                    else:
                        alpha = float(min_alpha)
                    draw_color = alpha * draw_color + (1.0 - alpha) * 255.0
                color_bgr = (int(draw_color[2]), int(draw_color[1]), int(draw_color[0]))
                cv2.circle(img, (pt_u, pt_v), int(point_size), color_bgr, -1)

        cv2.putText(
            img,
            f"Frame: {frame_id}",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.6, width / 600.0),
            (0, 0, 0),
            max(1, int(width / 400.0)),
            cv2.LINE_AA,
        )
        cv2.putText(img, "Source (Blue)", (15, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 120, 70), 1, cv2.LINE_AA)
        cv2.putText(img, "Synth (Red)", (15, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
        cv2.putText(img, "Overlap (Purple)", (15, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (140, 0, 90), 1, cv2.LINE_AA)
        gif_frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    try:
        imageio.mimsave(gif_path, gif_frames, fps=int(fps), loop=0)
    except Exception:
        gif_path = None
    return None, gif_path


def render_endpose_pair(
    source_h5: str,
    synth_h5: str,
    output_path: str,
    spec: EndPoseOverlaySpec,
) -> Tuple[Optional[str], Optional[str]]:
    source_xyz = load_endpose_xyz(source_h5, active_arm=spec.active_arm, fallback_hint_h5_path=synth_h5)
    synth_xyz = load_endpose_xyz(synth_h5, active_arm=spec.active_arm)
    frames = build_overlay_frames(source_xyz, synth_xyz, overlap_l2_thresh=spec.overlap_l2_thresh)
    num_frames = max(int(len(source_xyz)), int(len(synth_xyz)))
    cam_params = load_camera_params(source_h5, spec.camera_name, num_frames=num_frames)
    if not cam_params:
        intrinsic = np.array([[300.0, 0, 160.0], [0, 300.0, 120.0], [0, 0, 1.0]], dtype=np.float64)
        extrinsic = np.eye(4, dtype=np.float64)
        cam_params = [(intrinsic, extrinsic, 320, 240)] * num_frames
    return render_overlay_video(
        frames,
        cam_params,
        output_path,
        fps=spec.fps,
        point_size=spec.point_size,
        fade_window=spec.fade_window,
        min_alpha=spec.min_alpha,
    )