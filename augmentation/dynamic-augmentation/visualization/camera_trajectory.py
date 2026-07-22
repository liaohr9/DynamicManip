from __future__ import annotations

import os
from typing import Optional, Sequence, Tuple

import h5py
import numpy as np
import yaml


def _camera_intrinsic_calibration_size(pose_data: dict, intrinsic: np.ndarray) -> tuple[int | None, int | None]:
    intrinsics_cfg = dict(pose_data.get("camera_intrinsics") or {})
    width = intrinsics_cfg.get("width", None)
    height = intrinsics_cfg.get("height", None)
    try:
        width_i = int(width) if width is not None else None
    except Exception:
        width_i = None
    try:
        height_i = int(height) if height is not None else None
    except Exception:
        height_i = None
    if width_i is not None and width_i > 0 and height_i is not None and height_i > 0:
        return width_i, height_i
    return 640, 480


def _scale_intrinsic_to_image_size(intrinsic: np.ndarray, *, width: int, height: int, calib_width: int | None, calib_height: int | None) -> np.ndarray:
    out = np.asarray(intrinsic, dtype=np.float64).copy()
    if calib_width is None or calib_height is None or calib_width <= 0 or calib_height <= 0:
        return out
    if int(width) <= 0 or int(height) <= 0:
        return out
    if int(width) == int(calib_width) and int(height) == int(calib_height):
        return out

    target_aspect = float(width) / float(height)
    calib_aspect = float(calib_width) / float(calib_height)

    if abs(target_aspect - calib_aspect) <= 1e-9:
        s = float(width) / float(calib_width)
        out[0, 0] *= s
        out[1, 1] *= s
        out[0, 1] *= s
        out[0, 2] *= s
        out[1, 2] *= s
        return out

    crop_x = 0.0
    crop_y = 0.0
    crop_w = float(calib_width)
    crop_h = float(calib_height)
    if calib_aspect > target_aspect:
        crop_w = float(calib_height) * target_aspect
        crop_x = 0.5 * (float(calib_width) - crop_w)
    else:
        crop_h = float(calib_width) / target_aspect
        crop_y = 0.5 * (float(calib_height) - crop_h)

    s = float(width) / float(crop_w)
    out[0, 0] *= s
    out[1, 1] *= s
    out[0, 1] *= s
    out[0, 2] = (float(out[0, 2]) - crop_x) * s
    out[1, 2] = (float(out[1, 2]) - crop_y) * s
    return out


def maybe_camera_params(f: h5py.File, camera_name: str, num_frames: int):
    if "observation" not in f:
        return None
    obs_grp = f["observation"]
    if camera_name not in obs_grp:
        return None
    cam_grp = obs_grp[camera_name]
    if "intrinsic_cv" not in cam_grp or "extrinsic_cv" not in cam_grp:
        return None
    intrinsic_all = cam_grp["intrinsic_cv"][()]
    extrinsic_all = cam_grp["extrinsic_cv"][()]
    width = 320
    height = 240
    if "depth" in cam_grp and cam_grp["depth"].ndim >= 3:
        _, height, width = cam_grp["depth"].shape[:3]
        height = int(height)
        width = int(width)
    params = []
    for t in range(int(num_frames)):
        intrinsic = intrinsic_all[min(t, intrinsic_all.shape[0] - 1)] if getattr(intrinsic_all, "ndim", 0) == 3 else intrinsic_all
        extrinsic = extrinsic_all[min(t, extrinsic_all.shape[0] - 1)] if getattr(extrinsic_all, "ndim", 0) == 3 else extrinsic_all
        params.append((intrinsic, extrinsic, width, height))
    return params


def repeat_frame0_camera_params(params, num_frames: int):
    if not params:
        return None
    return [params[0]] * int(num_frames)


def _auto_vis_pose_yaml_path() -> Optional[str]:
    raw = str(os.getenv("AUTO_VIS_CAMERA_POSE_YAML", "") or "").strip()
    if not raw:
        return None
    return os.path.expanduser(raw)


def _camera_shape_from_h5(h5_path: str, camera_name: str) -> tuple[int, int, np.ndarray | None]:
    width = 320
    height = 240
    extrinsic_template = None
    if not h5_path or not os.path.exists(h5_path):
        return width, height, extrinsic_template
    with h5py.File(h5_path, "r") as f:
        obs = f.get("observation")
        if obs is None or camera_name not in obs:
            return width, height, extrinsic_template
        cam = obs[camera_name]
        if "depth" in cam and cam["depth"].ndim >= 3:
            _, height, width = cam["depth"].shape[:3]
            height = int(height)
            width = int(width)
        if "extrinsic_cv" in cam:
            extrinsic_all = np.asarray(cam["extrinsic_cv"][...])
            extrinsic_template = extrinsic_all[0] if extrinsic_all.ndim == 3 else extrinsic_all
    return width, height, extrinsic_template


def load_camera_params_from_pose_yaml(
    pose_yaml_path: str,
    *,
    num_frames: int,
    width: int,
    height: int,
    extrinsic_template: np.ndarray | None = None,
):
    with open(pose_yaml_path, "r", encoding="utf-8") as f:
        pose_data = yaml.safe_load(f) or {}

    intrinsic = np.asarray(((pose_data.get("camera_intrinsics") or {}).get("camera_matrix")), dtype=np.float64)
    if intrinsic.shape != (3, 3):
        intrinsics_cfg = dict(pose_data.get("camera_intrinsics") or {})
        fx = float(intrinsics_cfg.get("fx"))
        fy = float(intrinsics_cfg.get("fy"))
        ppx = float(intrinsics_cfg.get("ppx"))
        ppy = float(intrinsics_cfg.get("ppy"))
        intrinsic = np.array(
            [[fx, 0.0, ppx], [0.0, fy, ppy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
    calib_width, calib_height = _camera_intrinsic_calibration_size(pose_data, intrinsic)
    intrinsic = _scale_intrinsic_to_image_size(
        intrinsic,
        width=int(width),
        height=int(height),
        calib_width=calib_width,
        calib_height=calib_height,
    )

    cam_to_base = np.asarray(pose_data.get("cam_to_base_matrix"), dtype=np.float64)
    if cam_to_base.shape != (4, 4):
        raise ValueError(f"{pose_yaml_path} 缺少合法 cam_to_base_matrix: {cam_to_base.shape}")
    extrinsic_h = np.linalg.inv(cam_to_base)
    extrinsic = restore_extrinsic_shape(
        extrinsic_h,
        np.asarray(extrinsic_template if extrinsic_template is not None else np.zeros((3, 4), dtype=np.float64)),
    )

    return [
        (
            np.asarray(intrinsic, dtype=np.float64),
            np.asarray(extrinsic, dtype=np.float64),
            int(width),
            int(height),
        )
        for _ in range(max(int(num_frames), 0))
    ]


def maybe_camera_params_from_auto_vis_pose_yaml(h5_path: str, camera_name: str, num_frames: int):
    pose_yaml_path = _auto_vis_pose_yaml_path()
    if pose_yaml_path is None or str(camera_name).strip() != "head_camera":
        return None
    if not os.path.isfile(pose_yaml_path):
        raise FileNotFoundError(f"AUTO_VIS_CAMERA_POSE_YAML 不存在: {pose_yaml_path}")
    width, height, extrinsic_template = _camera_shape_from_h5(h5_path, camera_name)
    return load_camera_params_from_pose_yaml(
        pose_yaml_path,
        num_frames=int(num_frames),
        width=width,
        height=height,
        extrinsic_template=extrinsic_template,
    )


def as_homogeneous_extrinsic(extrinsic: np.ndarray) -> np.ndarray:
    arr = np.asarray(extrinsic, dtype=np.float64)
    if arr.shape == (4, 4):
        return arr.copy()
    if arr.shape == (3, 4):
        out = np.eye(4, dtype=np.float64)
        out[:3, :4] = arr
        return out
    raise ValueError(f"不支持的外参 shape: {arr.shape}")


def restore_extrinsic_shape(extrinsic4: np.ndarray, template: np.ndarray) -> np.ndarray:
    ref = np.asarray(template)
    if ref.shape == (3, 4):
        return np.asarray(extrinsic4[:3, :4], dtype=np.float64)
    return np.asarray(extrinsic4, dtype=np.float64)


def rotation_about_world_z(angle_rad: float, center_x: float, center_y: float) -> np.ndarray:
    c = float(np.cos(angle_rad))
    s = float(np.sin(angle_rad))
    t_neg = np.eye(4, dtype=np.float64)
    t_neg[0, 3] = -float(center_x)
    t_neg[1, 3] = -float(center_y)
    rot_z = np.eye(4, dtype=np.float64)
    rot_z[:3, :3] = np.array(
        [
            [c, -s, 0.0],
            [s, c, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    t_pos = np.eye(4, dtype=np.float64)
    t_pos[0, 3] = float(center_x)
    t_pos[1, 3] = float(center_y)
    return t_pos @ rot_z @ t_neg


def scale_camera_radius_about_world_z_axis(cam_pose_world: np.ndarray, center_x: float, center_y: float, radius_scale: float) -> np.ndarray:
    pose = np.asarray(cam_pose_world, dtype=np.float64).copy()
    pose[0, 3] = float(center_x) + (float(pose[0, 3]) - float(center_x)) * float(radius_scale)
    pose[1, 3] = float(center_y) + (float(pose[1, 3]) - float(center_y)) * float(radius_scale)
    return pose


def orbit_camera_params_from_frame0(
    params: Sequence[Tuple[np.ndarray, np.ndarray, int, int]] | None,
    num_frames: int,
    *,
    total_deg: float,
    direction: str,
    center_x: float,
    center_y: float,
    radius_scale: float,
):
    if not params:
        return None
    intrinsic0, extrinsic0, width, height = params[0]
    extrinsic0_h = as_homogeneous_extrinsic(extrinsic0)
    cam_pose_world0 = np.linalg.inv(extrinsic0_h)

    total_deg = float(total_deg)
    if int(num_frames) <= 1:
        angles_deg = np.array([0.0], dtype=np.float64)
    else:
        angles_deg = np.linspace(0.0, total_deg, num=int(num_frames), endpoint=False, dtype=np.float64)
    if str(direction).lower() in {"cw", "clockwise"}:
        angles_deg = -angles_deg

    out = []
    for angle_deg in angles_deg.tolist():
        orbit_tf = rotation_about_world_z(np.deg2rad(float(angle_deg)), center_x=float(center_x), center_y=float(center_y))
        cam_pose_world = orbit_tf @ cam_pose_world0
        cam_pose_world = scale_camera_radius_about_world_z_axis(
            cam_pose_world,
            center_x=float(center_x),
            center_y=float(center_y),
            radius_scale=float(radius_scale),
        )
        extrinsic_new = np.linalg.inv(cam_pose_world)
        out.append((
            np.asarray(intrinsic0, dtype=np.float64),
            restore_extrinsic_shape(extrinsic_new, np.asarray(extrinsic0)),
            int(width),
            int(height),
        ))
    return out


def load_camera_extrinsic(h5_path: str, camera_name: str) -> np.ndarray:
    with h5py.File(h5_path, "r") as f:
        obs = f.get("observation")
        if obs is None or camera_name not in obs:
            raise KeyError(f"{h5_path} missing observation/{camera_name}")
        cam = obs[camera_name]
        if "extrinsic_cv" not in cam:
            raise KeyError(f"{h5_path} missing observation/{camera_name}/extrinsic_cv")
        extrinsic = np.asarray(cam["extrinsic_cv"][...])
    if extrinsic.ndim == 3:
        extrinsic = extrinsic[0]
    return as_homogeneous_extrinsic(extrinsic)


def camera_view_from_extrinsic(extrinsic: np.ndarray) -> Tuple[float, float, float]:
    rot = np.asarray(extrinsic[:3, :3], dtype=np.float64)
    forward_world = rot.T @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
    up_world = rot.T @ np.array([0.0, -1.0, 0.0], dtype=np.float64)

    eye_dir = -forward_world
    eye_dir = eye_dir / (np.linalg.norm(eye_dir) + 1e-12)
    azim = np.degrees(np.arctan2(eye_dir[1], eye_dir[0]))
    elev = np.degrees(np.arctan2(eye_dir[2], np.linalg.norm(eye_dir[:2]) + 1e-12))

    ref_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    view_axis = -eye_dir
    plane_up = ref_up - np.dot(ref_up, view_axis) * view_axis
    cam_up = up_world - np.dot(up_world, view_axis) * view_axis
    plane_up_n = np.linalg.norm(plane_up)
    cam_up_n = np.linalg.norm(cam_up)
    roll = 0.0
    if plane_up_n > 1e-9 and cam_up_n > 1e-9:
        plane_up = plane_up / plane_up_n
        cam_up = cam_up / cam_up_n
        cross = np.dot(np.cross(plane_up, cam_up), view_axis)
        dot = np.clip(np.dot(plane_up, cam_up), -1.0, 1.0)
        roll = np.degrees(np.arctan2(cross, dot))
    return float(elev), float(azim), float(roll)


def interp_angle_deg(a0: float, a1: float, t: float) -> float:
    delta = ((a1 - a0 + 180.0) % 360.0) - 180.0
    return float(a0 + delta * t)