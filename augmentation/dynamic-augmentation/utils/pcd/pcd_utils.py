"""底层点云几何与可视化工具。

本模块提供通用点云原子操作，例如 bbox 成员判断、点云平移/分割、
相机投影过滤、可见性 mask、距离度量和点云视频渲染。它不关心任务阶段
或 DynamicAug 编排语义，只作为上层 pipeline、scene edit 与可视化模块的基础工具层。
"""
from __future__ import annotations

import logging
import math
import os
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
import imageio
from scipy.spatial import cKDTree
from scipy.ndimage import binary_dilation
from matplotlib.ticker import FixedLocator, FormatStrFormatter
import matplotlib
import matplotlib.pyplot as plt

# Force non-interactive backend to avoid TkAgg errors in headless envs.
matplotlib.use("Agg")


_BBOX_EPS = 1e-4
_WORLD_X_LIMITS = (-0.5, 0.5)
_WORLD_Y_LIMITS = (-0.5, 0.5)
_WORLD_Z_MAX = 0.9


def bbox_membership_mask(pcd: np.ndarray, bbox: np.ndarray, *, eps: float = _BBOX_EPS) -> np.ndarray:
    """Return an epsilon-inclusive bbox membership mask for point-cloud rows."""
    xyz = np.asarray(pcd[:, :3], dtype=np.float32)
    lower = np.asarray(bbox[0], dtype=np.float32) - float(eps)
    upper = np.asarray(bbox[1], dtype=np.float32) + float(eps)
    return np.all(xyz >= lower, axis=1) & np.all(xyz <= upper, axis=1)


def point_cloud_to_video(point_clouds: Sequence[np.ndarray], output_file: str, fps: int = 15, *args, **kwargs) -> None:
    """
    Render a sequence of point clouds into a video.

    If `camera_params` is provided (per-frame intrinsics/extrinsics), render by
    projecting into the camera frame (simple z-buffer). Otherwise fall back to
    a matplotlib 3D view.

    Args:
        point_clouds: list of (N, 6) point clouds.
        output_file: output video path.
        fps: frames per second.

    Kwargs:
        camera_params: list/tuple of per-frame (K, E, width, height)
            - K: (3,3) intrinsic
            - E: (3,4) extrinsic (world->cam, CV convention)
            - width/height: image size
        background_color: RGB tuple for background color, default (255,255,255) white
        point_size: int, radius of points in pixels for camera view, or size scale for 3D plot. Default 1.
        camera_supersample: int, supersampling factor for camera rendering. Default 2 when point_size<=1 else 1.
    """
    camera_params = kwargs.get("camera_params", None)
    background_color = tuple(int(v) for v in kwargs.get("background_color", (255, 255, 255)))
    background_color01 = tuple(float(v) / 255.0 for v in background_color)
    point_size = kwargs.get("point_size", 1)
    world_view_mode = str(kwargs.get("world_view_mode", "static") or "static").strip().lower()
    world_elev = float(kwargs.get("world_elev", 30.0))
    world_start_azim = float(kwargs.get("world_start_azim", -60.0))
    world_roll = float(kwargs.get("world_roll", 0.0))
    world_orbit_total_deg = float(kwargs.get("world_orbit_total_deg", 360.0))
    world_orbit_direction = str(kwargs.get("world_orbit_direction", "ccw") or "ccw").strip().lower()
    world_center_x = kwargs.get("world_center_x", None)
    world_center_y = kwargs.get("world_center_y", None)
    world_center_z = kwargs.get("world_center_z", None)
    world_zoom_scale = max(0.05, float(kwargs.get("world_zoom_scale", 1.0)))
    world_zoom_scale_xy = max(0.05, float(kwargs.get("world_zoom_scale_xy", world_zoom_scale)))
    world_zoom_scale_z = max(0.05, float(kwargs.get("world_zoom_scale_z", world_zoom_scale)))
    world_z_min_to_pointcloud = bool(kwargs.get("world_z_min_to_pointcloud", False))
    world_show_axes = bool(kwargs.get("world_show_axes", True))
    world_show_axes_triad = bool(kwargs.get("world_show_axes_triad", False))
    world_axes_origin_x = float(kwargs.get("world_axes_origin_x", 0.0))
    world_axes_origin_y = float(kwargs.get("world_axes_origin_y", 0.0))
    world_axes_origin_z = float(kwargs.get("world_axes_origin_z", 0.0))
    world_axes_length_scale = max(0.01, float(kwargs.get("world_axes_length_scale", 0.25)))
    world_axes_linewidth = max(0.5, float(kwargs.get("world_axes_linewidth", 3.0)))
    world_axes_label_scale = max(6.0, float(kwargs.get("world_axes_label_scale", 16.0)))
    try:
        default_supersample = 2 if float(point_size) <= 1.0 else 1
    except Exception:
        default_supersample = 1
    camera_supersample = max(1, int(kwargs.get("camera_supersample", default_supersample)))

    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    # Force ffmpeg for mp4 when available; avoid TIFF fallback that doesn't accept fps
    fmt = None
    try:
        if str(output_file).lower().endswith(('.mp4', '.mkv', '.mov', '.avi')):
            fmt = 'ffmpeg'
    except Exception:
        fmt = None
    if fmt:
        writer = imageio.get_writer(output_file, fps=fps, format=fmt)
    else:
        writer = imageio.get_writer(output_file, fps=fps)
    logging.getLogger("imageio_ffmpeg").setLevel(logging.ERROR)

    def _as_uint8_rgb(c: np.ndarray) -> np.ndarray:
        cc = np.asarray(c)
        if cc.size == 0:
            return cc.astype(np.uint8)
        cc = cc.astype(np.float32)
        finite_cc = cc[np.isfinite(cc)]
        if finite_cc.size == 0:
            return np.zeros(cc.shape, dtype=np.uint8)
        if np.max(finite_cc) <= 1.5:
            cc = cc * 255.0
        cc = np.nan_to_num(cc, nan=0.0, posinf=255.0, neginf=0.0)
        cc = np.clip(cc, 0.0, 255.0)
        return cc.astype(np.uint8)

    def _downsample_rgb(img: np.ndarray, width: int, height: int) -> np.ndarray:
        if img.shape[0] == int(height) and img.shape[1] == int(width):
            return img
        try:
            import cv2

            return cv2.resize(img, (int(width), int(height)), interpolation=cv2.INTER_AREA)
        except Exception:
            y_scale = max(1, int(round(img.shape[0] / max(int(height), 1))))
            x_scale = max(1, int(round(img.shape[1] / max(int(width), 1))))
            trim_h = int(height) * y_scale
            trim_w = int(width) * x_scale
            arr = img[:trim_h, :trim_w].astype(np.float32)
            arr = arr.reshape(int(height), y_scale, int(width), x_scale, 3).mean(axis=(1, 3))
            return np.clip(arr, 0.0, 255.0).astype(np.uint8)

    def _render_camera(points: np.ndarray, K: np.ndarray, E: np.ndarray, width: int, height: int, frame_id: int,
                      background_color: Tuple[int, int, int] = (0, 0, 0), point_size: int = 1,
                      supersample: int = 1) -> np.ndarray:
        background_color = np.array(background_color, dtype=np.uint8)
        if points is None or points.size == 0:
            return np.full((height, width, 3), background_color, dtype=np.uint8)

        xyz = np.asarray(points[:, :3], dtype=np.float64)
        ones = np.ones((xyz.shape[0], 1), dtype=np.float64)
        Xh = np.hstack([xyz, ones])
        Xc = (E @ Xh.T).T
        z = Xc[:, 2]
        valid = z > 1e-6
        if not np.any(valid):
            return np.full((height, width, 3), background_color, dtype=np.uint8)

        Xc = Xc[valid]
        z = z[valid]
        col = _as_uint8_rgb(points[valid, 3:6])

        x = Xc[:, 0] / z
        y = Xc[:, 1] / z
        u = K[0, 0] * x + K[0, 2]
        v = K[1, 1] * y + K[1, 2]

        ss = max(1, int(supersample))
        render_w = int(width) * ss
        render_h = int(height) * ss
        if ss > 1:
            u = u * float(ss)
            v = v * float(ss)

        ui = np.rint(u).astype(np.int32)
        vi = np.rint(v).astype(np.int32)
        inside = (ui >= 0) & (ui < int(render_w)) & (vi >= 0) & (vi < int(render_h))
        if not np.any(inside):
            return np.full((height, width, 3), background_color, dtype=np.uint8)

        ui = ui[inside]
        vi = vi[inside]
        z_in = z[inside]
        col = col[inside]

        # Prefer splat rendering with optional supersampling to avoid pixel-level
        # aliasing gaps that can look like fake straight cracks in camera view.
        try:
            import cv2

            img = np.full((render_h, render_w, 3), background_color, dtype=np.uint8)
            order = np.argsort(z_in)[::-1]
            ui_s = ui[order]
            vi_s = vi[order]
            col_s = col[order]
            radius = max(1, int(round(float(point_size) * float(ss))))

            for u_p, v_p, c_p in zip(ui_s, vi_s, col_s):
                cv2.circle(img, (int(u_p), int(v_p)), radius, (int(c_p[0]), int(c_p[1]), int(c_p[2])), -1)

            img = _downsample_rgb(img, width, height)

            bg_mean = np.mean(background_color)
            text_color = (0, 0, 0) if bg_mean > 128 else (255, 255, 255)
            cv2.putText(img, f"Frame: {frame_id}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, text_color, 2)
            return img
        except ImportError:
            pass

        # Optimized 1-pixel rendering
        pix = vi.astype(np.int64) * int(render_w) + ui.astype(np.int64)
        order = np.argsort(z_in, kind="mergesort")
        pix_s = pix[order]
        col_s = col[order]
        _, first = np.unique(pix_s, return_index=True)
        keep = first
        pix_k = pix_s[keep]
        col_k = col_s[keep]

        img = np.full((int(render_h) * int(render_w), 3), background_color, dtype=np.uint8)
        img[pix_k] = col_k
        img = img.reshape((int(render_h), int(render_w), 3))
        img = _downsample_rgb(img, width, height)

        try:
            import cv2  # type: ignore

            # Determine text color based on background brightness
            bg_mean = np.mean(background_color)
            text_color = (0, 0, 0) if bg_mean > 128 else (255, 255, 255)

            cv2.putText(img, f"Frame: {frame_id}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, text_color, 2)
        except Exception:
            pass
        return img

    use_camera = False
    if camera_params is not None and len(camera_params) == len(point_clouds):
        try:
            use_camera = all((cp is not None and len(cp) == 4) for cp in camera_params)
        except Exception:
            use_camera = False

    if use_camera:
        for frame, (points, cp) in enumerate(zip(point_clouds, camera_params)):
            K, E, width, height = cp
            img = _render_camera(points, np.asarray(K, dtype=np.float64), np.asarray(E, dtype=np.float64),
                               int(width), int(height), frame, background_color, point_size, camera_supersample)
            writer.append_data(img)
        writer.close()
        return

    fig = plt.figure(figsize=(8, 6), dpi=300)
    ax = fig.add_subplot(111, projection="3d")
    fig.patch.set_facecolor(background_color01)
    ax.set_facecolor(background_color01)

    all_points = np.concatenate(point_clouds, axis=0)
    all_xyz = np.asarray(all_points[:, :3], dtype=np.float64)
    finite_xyz = all_xyz[np.isfinite(all_xyz).all(axis=1)]
    if finite_xyz.size == 0:
        finite_xyz = np.zeros((1, 3), dtype=np.float64)

    mins = np.min(finite_xyz, axis=0)
    maxs = np.max(finite_xyz, axis=0)
    auto_center = 0.5 * (mins + maxs)
    axis_spans = np.maximum(maxs - mins, 1e-6)
    base_xy_span = max(float(axis_spans[0]), float(axis_spans[1]))
    base_z_span = float(axis_spans[2])
    half_xy = max(base_xy_span * 0.55 * float(world_zoom_scale_xy), 1e-3)
    half_z = max(base_z_span * 0.55 * float(world_zoom_scale_z), 1e-3)
    view_center = np.asarray([
        auto_center[0] if world_center_x is None else float(world_center_x),
        auto_center[1] if world_center_y is None else float(world_center_y),
        auto_center[2] if world_center_z is None else float(world_center_z),
    ], dtype=np.float64)
    axes_origin = np.asarray([
        float(world_axes_origin_x),
        float(world_axes_origin_y),
        float(world_axes_origin_z),
    ], dtype=np.float64)
    if world_view_mode in {'static', 'world_orbit', 'orbit', 'orbit_z'}:
        x_lower, x_upper = _WORLD_X_LIMITS
        y_lower, y_upper = _WORLD_Y_LIMITS
        z_lower = float(mins[2])
        z_upper = float(max(_WORLD_Z_MAX, z_lower + 1e-6))
        half_xy = 0.5 * float(x_upper - x_lower)
        half_z = 0.5 * max(float(z_upper - z_lower), 1e-6)
        view_center = np.asarray([
            0.5 * float(x_lower + x_upper),
            0.5 * float(y_lower + y_upper),
            0.5 * float(z_lower + z_upper),
        ], dtype=np.float64)
    else:
        x_lower = float(view_center[0] - half_xy)
        x_upper = float(view_center[0] + half_xy)
        y_lower = float(view_center[1] - half_xy)
        y_upper = float(view_center[1] + half_xy)
        z_lower = float(mins[2]) if bool(world_z_min_to_pointcloud) else float(view_center[2] - half_z)
        z_upper = float(z_lower + 2.0 * half_z) if bool(world_z_min_to_pointcloud) else float(view_center[2] + half_z)
    axes_length = max(float(max(half_xy, half_z)) * float(world_axes_length_scale), 1e-3)

    def _draw_world_axes_triad(ax_obj) -> None:
        if not bool(world_show_axes) or not bool(world_show_axes_triad):
            return
        ox, oy, oz = axes_origin.tolist()
        colors = {
            'x': '#d62728',
            'y': '#2ca02c',
            'z': '#1f77b4',
        }
        directions = {
            'x': np.array([axes_length, 0.0, 0.0], dtype=np.float64),
            'y': np.array([0.0, axes_length, 0.0], dtype=np.float64),
            'z': np.array([0.0, 0.0, axes_length], dtype=np.float64),
        }
        for axis_name, direction in directions.items():
            ax_obj.quiver(
                ox,
                oy,
                oz,
                float(direction[0]),
                float(direction[1]),
                float(direction[2]),
                color=colors[axis_name],
                linewidth=float(world_axes_linewidth),
                arrow_length_ratio=0.18,
            )
            tip = axes_origin + direction * 1.08
            ax_obj.text(
                float(tip[0]),
                float(tip[1]),
                float(tip[2]),
                axis_name.upper(),
                color=colors[axis_name],
                fontsize=float(world_axes_label_scale),
                weight='bold',
            )

    for frame, points in enumerate(point_clouds):
        ax.clear()
        ax.set_facecolor(background_color01)
        color = _as_uint8_rgb(points[:, 3:]).astype(np.float32) / 255.0
        # Scale for matplotlib: 1 -> 10, 5 -> 50? Or use s directly.
        # Matplotlib default s=20.
        s_val = 20 if point_size <= 1 else point_size * 5
        ax.scatter(points[:, 0], points[:, 1], points[:, 2], c=color, marker='o', s=s_val)

        ax.set_xlim(x_lower, x_upper)
        ax.set_ylim(y_lower, y_upper)
        ax.set_zlim(z_lower, z_upper)
        ax.set_box_aspect([
            max(float(x_upper - x_lower), 1e-6),
            max(float(y_upper - y_lower), 1e-6),
            max(float(z_upper - z_lower), 1e-6),
        ])
        if bool(world_show_axes):
            ax.set_xlabel('X', fontsize=10)
            ax.set_ylabel('Y', fontsize=10)
            ax.set_zlabel('Z', fontsize=10)
            ax.grid(True, alpha=0.35)
        else:
            # world_view 关闭坐标轴时保留相同视域，只隐藏坐标轴、网格、刻度数字和轴面边框。
            ax.set_axis_off()
        _draw_world_axes_triad(ax)

        azim = float(world_start_azim)
        if world_view_mode in {'orbit', 'world_orbit', 'orbit_z'} and len(point_clouds) > 0:
            if int(len(point_clouds)) <= 1:
                orbit_deg = 0.0
            else:
                orbit_deg = float(world_orbit_total_deg) * (float(frame) / float(len(point_clouds)))
            if world_orbit_direction in {'cw', 'clockwise'}:
                orbit_deg = -orbit_deg
            azim = float(world_start_azim) + orbit_deg
        try:
            ax.view_init(elev=float(world_elev), azim=float(azim), roll=float(world_roll))
        except TypeError:
            ax.view_init(elev=float(world_elev), azim=float(azim))

        if bool(world_show_axes):
            try:
                ax.xaxis.pane.set_facecolor((*background_color01, 1.0))
                ax.yaxis.pane.set_facecolor((*background_color01, 1.0))
                ax.zaxis.pane.set_facecolor((*background_color01, 1.0))
                ax.xaxis.pane.set_edgecolor((0.8, 0.8, 0.8, 1.0))
                ax.yaxis.pane.set_edgecolor((0.8, 0.8, 0.8, 1.0))
                ax.zaxis.pane.set_edgecolor((0.8, 0.8, 0.8, 1.0))
            except Exception:
                pass

            ax.tick_params(axis='both', which='major', labelsize=8)
            formatter = FormatStrFormatter('%.2f')
            ax.xaxis.set_major_formatter(formatter)
            ax.yaxis.set_major_formatter(formatter)
            ax.zaxis.set_major_formatter(formatter)
            z_ticks = ax.get_zticks()
            if len(z_ticks) > 2:
                ax.set_zticks(z_ticks)
                ax.set_zticklabels([formatter(tick, None) if idx % 2 == 0 else '' for idx, tick in enumerate(z_ticks)])

        ax.text2D(
            0.05,
            0.95,
            f'Frame: {frame}',
            transform=ax.transAxes,
            fontsize=14,
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.7),
        )

        fig.canvas.draw()
        img = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
        img = img.reshape(fig.canvas.get_width_height()[::-1] + (4,))
        img = img[..., :3]
        writer.append_data(img)

    writer.close()
    plt.close(fig)


def pcd_divide(pcd: np.ndarray, bbox_list: Sequence[np.ndarray]) -> List[np.ndarray]:
    masks = []
    selected_pcds = []
    for bbox in bbox_list:
        assert np.array(bbox).shape == (2, 3)
        masks.append(bbox_membership_mask(pcd, bbox))
    masks.append(np.logical_not(np.any(masks, axis=0)))
    for mask in masks:
        selected_pcds.append(pcd[mask])
    total_selected = np.sum([len(p) for p in selected_pcds])
    if total_selected != pcd.shape[0]:
        masks = []
        assigned = np.zeros(pcd.shape[0], dtype=bool)
        for bbox in bbox_list:
            mask = bbox_membership_mask(pcd, bbox)
            mask = mask & (~assigned)
            masks.append(mask)
            assigned |= mask
        remainder = ~assigned
        masks.append(remainder)
        selected_pcds = [pcd[mask] for mask in masks]
    return selected_pcds


def pcd_translate(pcd: np.ndarray, trans_vec: np.ndarray) -> np.ndarray:
    pcd_ = pcd.copy()
    pcd_[:, :3] += trans_vec
    return pcd_


def split_axis_static_and_movable_points(
    pcd: np.ndarray,
    *,
    enabled: bool = False,
    axis: str = 'x',
    split_value: float = -0.05,
    static_is_less: bool = True,
    extra_movable_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Split a point cloud into (static_points, movable_points) by an axis threshold.

    This is a generic geometry helper used by task pipelines that need to keep one
    side of the scene fixed while translating the remaining points together with an
    active arm / manipulated object.
    """
    if pcd is None:
        return np.zeros((0, 6), dtype=np.float32), pcd
    if pcd.size == 0 or pcd.shape[0] == 0:
        feat_dim = pcd.shape[1] if getattr(pcd, 'ndim', 0) == 2 else 6
        return np.zeros((0, feat_dim), dtype=pcd.dtype), pcd

    if not bool(enabled):
        return np.zeros((0, pcd.shape[1]), dtype=pcd.dtype), pcd

    axis_to_i = {'x': 0, 'y': 1, 'z': 2}
    ai = axis_to_i.get(str(axis).lower(), 0)
    coord = pcd[:, ai]
    static_mask = coord < float(split_value) if bool(static_is_less) else coord > float(split_value)

    if extra_movable_mask is not None:
        em = np.asarray(extra_movable_mask).astype(bool)
        if em.shape[0] == static_mask.shape[0]:
            static_mask = static_mask & (~em)

    static_points = pcd[static_mask]
    movable_points = pcd[~static_mask]
    return static_points, movable_points


def translate_all_frames(
    source_demo: dict,
    trans_vec: np.ndarray,
    start_frame: int = 0,
    *,
    state_xyz_start: int = 0,
    arm_split_enabled: bool = False,
    arm_split_axis: str = 'x',
    arm_split_value: float = -0.05,
    arm_split_left_is_less: bool = True,
) -> dict:
    source_states = source_demo["end_pose"]
    source_pcds = source_demo["point_cloud"]
    states = source_states[start_frame:].copy()
    s0 = int(state_xyz_start or 0)
    if states.ndim >= 2 and states.shape[1] >= s0 + 3:
        states[:, s0:s0+3] += trans_vec
    else:
        states[:, :3] += trans_vec
    pcds = source_pcds[start_frame:].copy()
    if not arm_split_enabled:
        pcds[:, :, :3] += trans_vec
    else:
        axis = str(arm_split_axis).lower()
        axis_to_i = {'x': 0, 'y': 1, 'z': 2}
        ai = axis_to_i.get(axis, 0)
        split_v = float(arm_split_value)
        left_is_less = bool(arm_split_left_is_less)
        out = []
        for fi in range(pcds.shape[0]):
            frame = pcds[fi]
            if frame.size == 0 or frame.shape[0] == 0:
                out.append(frame)
                continue
            coord = frame[:, ai]
            left_mask = coord < split_v if left_is_less else coord > split_v
            left_static = frame[left_mask]
            movable = frame[~left_mask]
            if movable.size != 0:
                movable = movable.copy()
                movable[:, :3] += trans_vec
            out.append(np.concatenate([left_static, movable], axis=0))
        pcds = np.stack(out, axis=0)
    assert states.shape[0] == pcds.shape[0] == source_states.shape[0] - start_frame
    return {
        "end_pose": states,
        "point_cloud": pcds,
    }


def chamfer_distance(pcd1: np.ndarray, pcd2: np.ndarray) -> float:
    tree1 = cKDTree(pcd1[:, :3])
    tree2 = cKDTree(pcd2[:, :3])
    distances1 = [tree2.query(point[:3], k=1)[0] for point in pcd1]
    distances2 = [tree1.query(point[:3], k=1)[0] for point in pcd2]
    return (np.mean(distances1) + np.mean(distances2)) / 2


def average_distance_to_point_cloud(target_point: np.ndarray, point_cloud: np.ndarray) -> float:
    target_point = np.array(target_point)
    point_cloud = np.array(point_cloud)
    if point_cloud.shape[1] != target_point.shape[0]:
        point_cloud_coords = point_cloud[:, :3]
    else:
        point_cloud_coords = point_cloud
    distances = np.linalg.norm(point_cloud_coords - target_point, axis=1)
    return float(np.mean(distances))


def pcd_bbox(pcd: np.ndarray, relax: bool = True) -> np.ndarray:
    min_vals = np.min(pcd[:, :3], axis=0)
    max_vals = np.max(pcd[:, :3], axis=0)
    if relax:
        # Keep a small margin around mask-derived object/target clouds.
        # This matches the legacy DynamicAug behavior and prevents bbox-based
        # later-frame splitting from peeling off edge points along block faces.
        # The relaxed envelope is also useful for later mesh enhancement
        # stages (for example Prism-style reasoning that benefits from a
        # geometrically continuous object hull rather than a seam-split one).
        min_vals -= 0.01
        max_vals += 0.01
        min_vals[2] = 0.0
    return np.array([min_vals, max_vals])


def filter_world_pcd_by_2d_mask(
    pcd: np.ndarray,
    mask: np.ndarray,
    K: np.ndarray,
    E: np.ndarray,
    width: int,
    height: int,
    z_min: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray]:
    if pcd is None:
        return pcd, None
    if pcd.size == 0:
        return pcd, np.zeros((0,), dtype=bool)

    m = mask
    if m is None:
        return pcd, np.ones((pcd.shape[0],), dtype=bool)
    m = np.asarray(m)
    if m.ndim == 3:
        m = m[..., 0]
    if m.dtype != np.bool_:
        m = m > 0
    mh, mw = int(m.shape[0]), int(m.shape[1])
    if mh <= 0 or mw <= 0:
        return np.zeros((0, pcd.shape[1]), dtype=pcd.dtype), np.zeros((pcd.shape[0],), dtype=bool)

    ones = np.ones((pcd.shape[0], 1), dtype=np.float64)
    Xh = np.hstack([pcd[:, :3].astype(np.float64), ones])
    Xc = (E @ Xh.T).T
    z = Xc[:, 2]
    in_front = z > z_min
    keep = np.zeros((pcd.shape[0],), dtype=bool)
    if not np.any(in_front):
        return np.zeros((0, pcd.shape[1]), dtype=pcd.dtype), keep

    idx = np.where(in_front)[0]
    Xc_v = Xc[in_front]
    zv = z[in_front]
    x = Xc_v[:, 0] / zv
    y = Xc_v[:, 1] / zv
    u = K[0, 0] * x + K[0, 2]
    v = K[1, 1] * y + K[1, 2]

    sx = float(mw) / float(max(int(width), 1))
    sy = float(mh) / float(max(int(height), 1))
    um = u * sx
    vm = v * sy

    ui = np.floor(um).astype(np.int64)
    vi = np.floor(vm).astype(np.int64)
    inside = (ui >= 0) & (ui < mw) & (vi >= 0) & (vi < mh)
    if np.any(inside):
        idx_in = idx[inside]
        keep[idx_in] = m[vi[inside], ui[inside]]

    return pcd[keep], keep


def dilate_bool_mask(mask: Optional[np.ndarray], dilate_px: int) -> Optional[np.ndarray]:
    if mask is None:
        return None
    try:
        k = int(dilate_px)
    except Exception:
        k = 0
    if k <= 0:
        return mask
    m = np.asarray(mask).astype(bool)
    try:
        return binary_dilation(m, iterations=k)
    except Exception:
        out = m
        for _ in range(k):
            p = np.pad(out, ((1, 1), (1, 1)), mode='constant', constant_values=False)
            out = (
                p[0:-2, 0:-2] | p[0:-2, 1:-1] | p[0:-2, 2:] |
                p[1:-1, 0:-2] | p[1:-1, 1:-1] | p[1:-1, 2:] |
                p[2:, 0:-2] | p[2:, 1:-1] | p[2:, 2:]
            )
        return out


def visibility_mask_world_pcd(
    pcd_xyz: np.ndarray,
    K: np.ndarray,
    E: np.ndarray,
    width: int,
    height: int,
    *,
    mode: str = 'frustum',
    z_min: float = 1e-6,
) -> np.ndarray:
    if pcd_xyz.size == 0:
        return np.zeros((0,), dtype=bool)
    ones = np.ones((pcd_xyz.shape[0], 1), dtype=np.float64)
    Xh = np.hstack([pcd_xyz.astype(np.float64), ones])
    Xc = (E @ Xh.T).T
    z = Xc[:, 2]
    in_front = z > z_min
    if mode == 'behind':
        return in_front
    valid = in_front
    if not np.any(valid):
        return valid
    x = Xc[valid, 0] / z[valid]
    y = Xc[valid, 1] / z[valid]
    u = K[0, 0] * x + K[0, 2]
    v = K[1, 1] * y + K[1, 2]
    inside = (u >= 0) & (u < float(width)) & (v >= 0) & (v < float(height))
    out = np.zeros_like(valid)
    out[valid] = inside
    return out
