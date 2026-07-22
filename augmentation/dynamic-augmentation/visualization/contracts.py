from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence


@dataclass(frozen=True)
class PointCloudViewSpec:
    camera_name: str = "head_camera"
    mode: str = "follow"
    fps: int = 6
    point_size: int = 5
    background_color: tuple[int, int, int] = (255, 255, 255)
    orbit_total_deg: float = 360.0
    orbit_direction: str = "ccw"
    orbit_center_x: float = 0.0
    orbit_center_y: float = 0.0
    orbit_radius_scale: float = 1.0
    world_xy_zoom_scale: float = 1.0
    world_z_zoom_scale: float = 1.0
    world_elev: float = 30.0
    world_start_azim: float = -60.0
    world_roll: float = 0.0
    world_center_z: Optional[float] = None
    world_z_min_to_pointcloud: bool = False
    world_show_axes: bool = True
    world_show_axes_triad: bool = False
    world_axes_origin_x: float = 0.0
    world_axes_origin_y: float = 0.0
    world_axes_origin_z: float = 0.0
    world_axes_length_scale: float = 0.32
    world_axes_linewidth: float = 3.0
    world_axes_label_scale: float = 16.0


@dataclass(frozen=True)
class PointCloudVizSpec:
    input_contract: str = "canonical_observation"
    camera_view: PointCloudViewSpec = PointCloudViewSpec(mode="frame0")
    world_view: PointCloudViewSpec = PointCloudViewSpec(mode="world_orbit")


@dataclass(frozen=True)
class DatasetVizOutputDirs:
    root_dir: str
    pointcloud_root: str
    pointcloud_camera_dir: str
    pointcloud_world_dir: str
    endpose_dir: str


@dataclass(frozen=True)
class EndPoseOverlaySpec:
    active_arm: str = "right"
    camera_name: str = "head_camera"
    fps: int = 6
    point_size: int = 5
    overlap_l2_thresh: float = 0.001
    fade_window: int = 25
    min_alpha: float = 0.35


@dataclass(frozen=True)
class DatasetVizRequest:
    dataset_dir: str
    config_path: Optional[str] = None
    source_h5: Optional[str] = None
    source_root: Optional[str] = None
    ids_file: Optional[str] = None
    n_gen: int = 4
    syn_start: Optional[int] = None
    max_samples: int = 10
    episode_tokens: Sequence[str] = ()
    seed: Optional[int] = None
    clear_mode: str = "targeted"
    active_arm_override: str = "auto"


@dataclass(frozen=True)
class EpisodeVizJob:
    episode_path: str
    episode_name: str
    source_h5: str
    source_note: str
    active_arm: str


@dataclass(frozen=True)
class WorldTransitionSpec:
    fps: int = 12
    n_frames: int = 90
    point_size: float = 0.35
    start_elev: float = 24.0
    start_azim: float = -62.0
    start_roll: float = 0.0
    figsize: tuple[float, float] = (8.0, 6.0)
    dpi: int = 220


@dataclass(frozen=True)
class AutoVisualizeConfig:
    dataset_request: DatasetVizRequest
    pointcloud_spec: PointCloudVizSpec
    profile_name: str = "default"
    camera_name: str = "head_camera"
    fps: int = 6
    point_size: int = 5
    dims: str = "auto"
    segments: Sequence[str] = ("skill1",)
    thr: float = 0.15
    overlap_l2_thresh: float = 0.001
    fade_window: int = 25
    min_alpha: float = 0.35


@dataclass(frozen=True)
class WorldTransitionConfig:
    dataset_dir: str
    profile_name: str = "default"
    ep_start: int = 20
    ep_end: int = 39
    camera_name: str = "head_camera"
    world_spec: PointCloudViewSpec = PointCloudViewSpec(mode="world_static")
    transition_spec: WorldTransitionSpec = WorldTransitionSpec()