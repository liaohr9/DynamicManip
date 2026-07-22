from __future__ import annotations

import os
from typing import Optional, Sequence, Tuple

import h5py
import imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import numpy as np

from utils.pcd import pcd_utils

from .camera_trajectory import (
    camera_view_from_extrinsic,
    interp_angle_deg,
    load_camera_extrinsic,
    maybe_camera_params,
    maybe_camera_params_from_auto_vis_pose_yaml,
    orbit_camera_params_from_frame0,
    repeat_frame0_camera_params,
)
from .contracts import PointCloudViewSpec, WorldTransitionSpec


_WORLD_X_LIMITS = (-0.5, 0.5)
_WORLD_Y_LIMITS = (-0.5, 0.5)
_WORLD_Z_MAX = 0.9


def load_pointclouds_from_h5(h5_path: str) -> np.ndarray:
    with h5py.File(h5_path, "r") as f:
        if "pointcloud" in f:
            return np.asarray(f["pointcloud"][...])
        if "point_cloud" in f:
            return np.asarray(f["point_cloud"][...])
        raise KeyError(f"{h5_path} missing pointcloud/point_cloud")


def _pointcloud_extra_kwargs(view_spec: PointCloudViewSpec) -> dict:
    extra_kwargs = {}
    if view_spec.mode in {"world_static", "world_orbit"}:
        extra_kwargs.update({
            "world_view_mode": "world_orbit" if view_spec.mode == "world_orbit" else "static",
            "world_elev": view_spec.world_elev,
            "world_start_azim": view_spec.world_start_azim,
            "world_roll": view_spec.world_roll,
            "world_orbit_total_deg": view_spec.orbit_total_deg,
            "world_orbit_direction": view_spec.orbit_direction,
            "world_center_x": view_spec.orbit_center_x,
            "world_center_y": view_spec.orbit_center_y,
            "world_center_z": view_spec.world_center_z,
            "world_zoom_scale": view_spec.orbit_radius_scale,
            "world_zoom_scale_xy": view_spec.world_xy_zoom_scale,
            "world_zoom_scale_z": view_spec.world_z_zoom_scale,
            "world_z_min_to_pointcloud": view_spec.world_z_min_to_pointcloud,
            "world_show_axes": view_spec.world_show_axes,
            "world_show_axes_triad": view_spec.world_show_axes_triad,
            "world_axes_origin_x": view_spec.world_axes_origin_x,
            "world_axes_origin_y": view_spec.world_axes_origin_y,
            "world_axes_origin_z": view_spec.world_axes_origin_z,
            "world_axes_length_scale": view_spec.world_axes_length_scale,
            "world_axes_linewidth": view_spec.world_axes_linewidth,
            "world_axes_label_scale": view_spec.world_axes_label_scale,
        })
    return extra_kwargs


def resolve_camera_params_for_h5(h5_path: str, view_spec: PointCloudViewSpec, source_h5: Optional[str] = None):
    with h5py.File(h5_path, "r") as f:
        pointclouds = load_pointclouds_from_h5(h5_path)
        total = pointclouds.shape[0]
        pose_yaml_params = None
        if source_h5 and os.path.exists(source_h5):
            pose_yaml_params = maybe_camera_params_from_auto_vis_pose_yaml(source_h5, view_spec.camera_name, total)
        if pose_yaml_params is None:
            pose_yaml_params = maybe_camera_params_from_auto_vis_pose_yaml(h5_path, view_spec.camera_name, total)
        if view_spec.mode in {"none", "world_static", "world_orbit"}:
            return pointclouds, None
        if view_spec.mode in {"orbit_frame0", "orbit"}:
            base_params = pose_yaml_params
            if base_params is None and source_h5 and os.path.exists(source_h5):
                with h5py.File(source_h5, "r") as sf:
                    base_params = maybe_camera_params(sf, view_spec.camera_name, total)
            if base_params is None:
                base_params = maybe_camera_params(f, view_spec.camera_name, total)
            cam_params = orbit_camera_params_from_frame0(
                base_params,
                total,
                total_deg=view_spec.orbit_total_deg,
                direction=view_spec.orbit_direction,
                center_x=view_spec.orbit_center_x,
                center_y=view_spec.orbit_center_y,
                radius_scale=view_spec.orbit_radius_scale,
            )
            return pointclouds, cam_params
        if view_spec.mode == "frame0":
            cam_params = None
            if pose_yaml_params is not None:
                cam_params = repeat_frame0_camera_params(pose_yaml_params, total)
            if cam_params is None and source_h5 and os.path.exists(source_h5):
                with h5py.File(source_h5, "r") as sf:
                    cam_params = repeat_frame0_camera_params(maybe_camera_params(sf, view_spec.camera_name, total), total)
            if cam_params is None:
                cam_params = repeat_frame0_camera_params(maybe_camera_params(f, view_spec.camera_name, total), total)
            return pointclouds, cam_params
        return pointclouds, pose_yaml_params if pose_yaml_params is not None else maybe_camera_params(f, view_spec.camera_name, total)


def render_pointcloud_sequence(
    pointclouds: Sequence[np.ndarray],
    out_path: str,
    view_spec: PointCloudViewSpec,
    *,
    camera_params=None,
) -> str:
    pcd_utils.point_cloud_to_video(
        list(pointclouds),
        out_path,
        fps=int(view_spec.fps),
        camera_params=camera_params,
        point_size=view_spec.point_size,
        background_color=view_spec.background_color,
        **_pointcloud_extra_kwargs(view_spec),
    )
    return out_path


def render_pointcloud_h5(h5_path: str, out_dir: str, view_spec: PointCloudViewSpec, source_h5: Optional[str] = None) -> str:
    pointclouds, camera_params = resolve_camera_params_for_h5(h5_path, view_spec, source_h5=source_h5)
    out_path = os.path.join(out_dir, os.path.basename(h5_path).replace(".hdf5", ".mp4"))
    return render_pointcloud_sequence(pointclouds, out_path, view_spec, camera_params=camera_params)


def _setup_axes(ax, xyz_all: np.ndarray) -> None:
    xyz = np.asarray(xyz_all, dtype=np.float32)
    finite_xyz = xyz[np.isfinite(xyz).all(axis=1)] if xyz.ndim == 2 and xyz.shape[1] >= 3 else np.zeros((0, 3), dtype=np.float32)
    z_lower = float(np.min(finite_xyz[:, 2])) if finite_xyz.size != 0 else 0.0
    z_upper = float(max(_WORLD_Z_MAX, z_lower + 1e-6))
    ax.set_xlim(*_WORLD_X_LIMITS)
    ax.set_ylim(*_WORLD_Y_LIMITS)
    ax.set_zlim(z_lower, z_upper)
    ax.set_box_aspect([
        float(_WORLD_X_LIMITS[1] - _WORLD_X_LIMITS[0]),
        float(_WORLD_Y_LIMITS[1] - _WORLD_Y_LIMITS[0]),
        max(float(z_upper - z_lower), 1e-6),
    ])
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    z_formatter = FormatStrFormatter('%.2f')
    z_ticks = ax.get_zticks()
    if len(z_ticks) > 2:
        ax.set_zticks(z_ticks)
        ax.set_zticklabels([z_formatter(tick, None) if idx % 2 == 0 else '' for idx, tick in enumerate(z_ticks)])
    ax.grid(True, alpha=0.25)


def _scatter_frame(ax, frame_points: np.ndarray, *, point_size: float, title: str) -> None:
    rgb = np.asarray(frame_points[:, 3:6], dtype=np.float32)
    if rgb.size != 0 and np.nanmax(rgb) > 1.5:
        rgb = rgb / 255.0
    rgb = np.clip(rgb, 0.0, 1.0)
    ax.scatter(
        frame_points[:, 0],
        frame_points[:, 1],
        frame_points[:, 2],
        c=rgb,
        marker="o",
        s=float(point_size),
        linewidths=0,
        depthshade=False,
    )
    ax.set_title(title)


def render_world_transition_video(
    first_frame: np.ndarray,
    out_path: str,
    end_view: Tuple[float, float, float],
    spec: WorldTransitionSpec,
) -> str:
    fig = plt.figure(figsize=spec.figsize, dpi=int(spec.dpi))
    ax = fig.add_subplot(111, projection="3d")
    xyz_all = np.asarray(first_frame[:, :3], dtype=np.float32)
    writer = imageio.get_writer(out_path, fps=int(spec.fps), format="ffmpeg")
    end_elev, end_azim, end_roll = end_view
    try:
        for i in range(int(spec.n_frames)):
            t = 0.0 if int(spec.n_frames) <= 1 else float(i) / float(int(spec.n_frames) - 1)
            elev = (1.0 - t) * float(spec.start_elev) + t * float(end_elev)
            azim = interp_angle_deg(float(spec.start_azim), float(end_azim), t)
            roll = interp_angle_deg(float(spec.start_roll), float(end_roll), t)
            ax.clear()
            _setup_axes(ax, xyz_all)
            _scatter_frame(ax, first_frame, point_size=float(spec.point_size), title=f"Frame 0 transition | t={t:.2f}")
            ax.view_init(elev=elev, azim=azim, roll=roll)
            fig.canvas.draw()
            img = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
            img = img.reshape(fig.canvas.get_width_height()[::-1] + (4,))
            writer.append_data(img[..., :3])
    finally:
        writer.close()
        plt.close(fig)
    return out_path


def load_end_view_from_h5(h5_path: str, camera_name: str) -> Tuple[float, float, float]:
    extrinsic = load_camera_extrinsic(h5_path, camera_name)
    return camera_view_from_extrinsic(extrinsic)