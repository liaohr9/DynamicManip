from __future__ import annotations

import os
from typing import Optional

from utils.paths import generated_root
from .contracts import (
    AutoVisualizeConfig,
    DatasetVizRequest,
    PointCloudViewSpec,
    PointCloudVizSpec,
    WorldTransitionConfig,
    WorldTransitionSpec,
)


_TRUE_SET = {"1", "true", "yes", "on"}

_AUTO_VIS_PROFILE_DEFAULTS = {
    "default": {},
    "source_camera_follow": {
        "AUTO_VIS_POINTCLOUD_CAMERA_MODE": "follow",
    },
    # Deprecated compatibility alias.
    # 注意：pure_demogen 在项目语义里更应表示“生成阶段完全不含 mesh 增强”，
    # 这里只保留向后兼容，不建议再把它当作官方可视化 profile 名称使用。
    "pure_demogen": {
        "AUTO_VIS_POINTCLOUD_CAMERA_MODE": "follow",
    },
    "mesh_enhanced": {
        "AUTO_VIS_POINTCLOUD_CAMERA_MODE": "world_orbit",
        "AUTO_VIS_POINTCLOUD_ORBIT_TOTAL_DEG": 360.0,
        "AUTO_VIS_POINTCLOUD_ORBIT_DIRECTION": "ccw",
        "AUTO_VIS_POINTCLOUD_WORLD_ELEV": 24.0,
        "AUTO_VIS_POINTCLOUD_WORLD_START_AZIM": -62.0,
        "AUTO_VIS_POINTCLOUD_WORLD_ROLL": 0.0,
        "AUTO_VIS_POINTCLOUD_ORBIT_RADIUS_SCALE": 1.0,
        "AUTO_VIS_POINTCLOUD_WORLD_XY_ZOOM_SCALE": 1.0,
        "AUTO_VIS_POINTCLOUD_WORLD_Z_ZOOM_SCALE": 1.0,
    },
    "follow": {
        "AUTO_VIS_POINTCLOUD_CAMERA_MODE": "follow",
    },
    "frame0": {
        "AUTO_VIS_POINTCLOUD_CAMERA_MODE": "frame0",
    },
    "orbit360": {
        "AUTO_VIS_POINTCLOUD_CAMERA_MODE": "orbit_frame0",
        "AUTO_VIS_POINTCLOUD_ORBIT_TOTAL_DEG": 360.0,
        "AUTO_VIS_POINTCLOUD_ORBIT_DIRECTION": "ccw",
    },
    "world_static": {
        "AUTO_VIS_POINTCLOUD_CAMERA_MODE": "world_static",
        "AUTO_VIS_POINTCLOUD_WORLD_ELEV": 30.0,
        "AUTO_VIS_POINTCLOUD_WORLD_START_AZIM": -60.0,
        "AUTO_VIS_POINTCLOUD_WORLD_ROLL": 0.0,
    },
    "world_orbit": {
        "AUTO_VIS_POINTCLOUD_CAMERA_MODE": "world_orbit",
        "AUTO_VIS_POINTCLOUD_ORBIT_TOTAL_DEG": 360.0,
        "AUTO_VIS_POINTCLOUD_ORBIT_DIRECTION": "ccw",
        "AUTO_VIS_POINTCLOUD_WORLD_ELEV": 30.0,
        "AUTO_VIS_POINTCLOUD_WORLD_START_AZIM": -60.0,
        "AUTO_VIS_POINTCLOUD_WORLD_ROLL": 0.0,
    },
    "mesh_mainline_world_static": {
        "AUTO_VIS_POINTCLOUD_CAMERA_MODE": "world_static",
        "AUTO_VIS_POINTCLOUD_WORLD_ELEV": 24.0,
        "AUTO_VIS_POINTCLOUD_WORLD_START_AZIM": -62.0,
        "AUTO_VIS_POINTCLOUD_WORLD_ROLL": 0.0,
        "AUTO_VIS_POINTCLOUD_ORBIT_RADIUS_SCALE": 1.0,
        "AUTO_VIS_POINTCLOUD_WORLD_XY_ZOOM_SCALE": 1.0,
        "AUTO_VIS_POINTCLOUD_WORLD_Z_ZOOM_SCALE": 1.0,
    },
    "mesh_mainline_world_orbit": {
        "AUTO_VIS_POINTCLOUD_CAMERA_MODE": "world_orbit",
        "AUTO_VIS_POINTCLOUD_ORBIT_TOTAL_DEG": 360.0,
        "AUTO_VIS_POINTCLOUD_ORBIT_DIRECTION": "ccw",
        "AUTO_VIS_POINTCLOUD_WORLD_ELEV": 24.0,
        "AUTO_VIS_POINTCLOUD_WORLD_START_AZIM": -62.0,
        "AUTO_VIS_POINTCLOUD_WORLD_ROLL": 0.0,
        "AUTO_VIS_POINTCLOUD_ORBIT_RADIUS_SCALE": 1.0,
        "AUTO_VIS_POINTCLOUD_WORLD_XY_ZOOM_SCALE": 1.0,
        "AUTO_VIS_POINTCLOUD_WORLD_Z_ZOOM_SCALE": 1.0,
    },
}

_WORLD_TRANSITION_PROFILE_DEFAULTS = {
    "default": {},
    "mesh_enhanced": {
        "WORLD_TRANSITION_START_ELEV": 24.0,
        "WORLD_TRANSITION_START_AZIM": -62.0,
        "WORLD_TRANSITION_START_ROLL": 0.0,
        "WORLD_TRANSITION_WORLD_FPS": 6,
        "WORLD_TRANSITION_TRANSITION_FPS": 12,
        "WORLD_TRANSITION_TRANSITION_FRAMES": 90,
        "WORLD_TRANSITION_WORLD_POINT_SIZE": 0.35,
        "WORLD_TRANSITION_TRANSITION_POINT_SIZE": 0.35,
    },
    "mainline": {
        "WORLD_TRANSITION_START_ELEV": 24.0,
        "WORLD_TRANSITION_START_AZIM": -62.0,
        "WORLD_TRANSITION_START_ROLL": 0.0,
        "WORLD_TRANSITION_WORLD_FPS": 6,
        "WORLD_TRANSITION_TRANSITION_FPS": 12,
        "WORLD_TRANSITION_TRANSITION_FRAMES": 90,
        "WORLD_TRANSITION_WORLD_POINT_SIZE": 0.35,
        "WORLD_TRANSITION_TRANSITION_POINT_SIZE": 0.35,
    },
    "mesh_mainline": {
        "WORLD_TRANSITION_START_ELEV": 24.0,
        "WORLD_TRANSITION_START_AZIM": -62.0,
        "WORLD_TRANSITION_START_ROLL": 0.0,
        "WORLD_TRANSITION_WORLD_FPS": 6,
        "WORLD_TRANSITION_TRANSITION_FPS": 12,
        "WORLD_TRANSITION_TRANSITION_FRAMES": 90,
        "WORLD_TRANSITION_WORLD_POINT_SIZE": 0.35,
        "WORLD_TRANSITION_TRANSITION_POINT_SIZE": 0.35,
    },
    "slow_orbit": {
        "WORLD_TRANSITION_TRANSITION_FPS": 16,
        "WORLD_TRANSITION_TRANSITION_FRAMES": 120,
    },
}


_DEFAULT_AUTO_VIS_DATASET = str(generated_root() / "beat_block_hammer_loop_1_train_1_episodes")
_DEFAULT_WORLD_TRANSITION_DATASET = str(generated_root() / "beat_block_hammer_loop_1_train_1_episodes")


def _env_str(name: str, default: str = "") -> str:
    return str(os.getenv(name, default))


def _preset_value(name: str, profile_defaults: dict[str, object], fallback: object) -> object:
    if name in os.environ:
        return os.environ[name]
    return profile_defaults.get(name, fallback)


def _env_optional_str(name: str) -> Optional[str]:
    value = _env_str(name, "").strip()
    return value or None


def _env_int(name: str, default: int) -> int:
    return int(_env_str(name, str(default)))


def _env_float(name: str, default: float) -> float:
    return float(_env_str(name, str(default)))


def _env_optional_int(name: str) -> Optional[int]:
    value = _env_optional_str(name)
    return int(value) if value is not None else None


def _env_optional_float(name: str) -> Optional[float]:
    value = _env_optional_str(name)
    return float(value) if value is not None else None


def _env_bool(name: str, default: bool = False) -> bool:
    raw = _env_str(name, "1" if default else "0").strip().lower()
    return raw in _TRUE_SET


def _normalized_choice(value: str, allowed: set[str], default: str) -> str:
    normalized = str(value).strip().lower()
    return normalized if normalized in allowed else default


def _resolve_profile_name(env_name: str, defaults: dict[str, dict[str, object]]) -> str:
    requested = _env_str(env_name, "default").strip().lower() or "default"
    return requested if requested in defaults else "default"


def _resolve_pointcloud_view_modes(profile_defaults: dict[str, object]) -> tuple[str, str]:
    requested_camera_mode = _normalized_choice(
        _preset_str("AUTO_VIS_POINTCLOUD_CAMERA_MODE", profile_defaults, "frame0"),
        {"follow", "frame0", "none", "orbit_frame0", "orbit", "world_orbit", "world_static"},
        "frame0",
    )
    world_view_mode = _normalized_choice(
        _preset_str("AUTO_VIS_POINTCLOUD_WORLD_MODE", profile_defaults, "world_orbit"),
        {"world_orbit", "world_static", "follow", "frame0", "head_camera", "camera_follow"},
        "world_orbit",
    )
    # world_view 也可复用相机投影视角；head_camera 是 preset 暴露给用户的语义别名。
    if world_view_mode in {"head_camera", "camera_follow"}:
        world_view_mode = "follow"
    if requested_camera_mode == "orbit":
        requested_camera_mode = "orbit_frame0"
    if requested_camera_mode in {"world_orbit", "world_static"}:
        if "AUTO_VIS_POINTCLOUD_WORLD_MODE" not in os.environ:
            world_view_mode = requested_camera_mode
        return "follow", world_view_mode
    return requested_camera_mode, world_view_mode


def _preset_str(name: str, profile_defaults: dict[str, object], default: str = "") -> str:
    return str(_preset_value(name, profile_defaults, default))


def _preset_optional_str(name: str, profile_defaults: dict[str, object]) -> Optional[str]:
    value = _preset_str(name, profile_defaults, "").strip()
    return value or None


def _preset_int(name: str, profile_defaults: dict[str, object], default: int) -> int:
    return int(_preset_value(name, profile_defaults, default))


def _preset_float(name: str, profile_defaults: dict[str, object], default: float) -> float:
    return float(_preset_value(name, profile_defaults, default))


def _preset_rgb_triplet(name: str, profile_defaults: dict[str, object], default: tuple[int, int, int]) -> tuple[int, int, int]:
    raw = _preset_value(name, profile_defaults, default)
    if isinstance(raw, str):
        tokens = [token for token in raw.replace(",", " ").split() if token]
        if len(tokens) != 3:
            raise ValueError(f"{name} 必须是形如 226,240,217 的 RGB 三元组")
        values = tuple(int(token) for token in tokens)
    else:
        values = tuple(int(value) for value in raw)
    if len(values) != 3:
        raise ValueError(f"{name} 必须包含 3 个通道值")
    return values


def _preset_optional_int(name: str, profile_defaults: dict[str, object]) -> Optional[int]:
    value = _preset_optional_str(name, profile_defaults)
    return int(value) if value is not None else None


def _preset_optional_float(name: str, profile_defaults: dict[str, object]) -> Optional[float]:
    value = _preset_optional_str(name, profile_defaults)
    return float(value) if value is not None else None


def _preset_bool(name: str, profile_defaults: dict[str, object], default: bool = False) -> bool:
    raw = str(_preset_value(name, profile_defaults, "1" if default else "0")).strip().lower()
    return raw in _TRUE_SET


def load_auto_visualize_config() -> AutoVisualizeConfig:
    profile_name = _resolve_profile_name("AUTO_VIS_PROFILE", _AUTO_VIS_PROFILE_DEFAULTS)
    profile_defaults = _AUTO_VIS_PROFILE_DEFAULTS[profile_name]
    dataset_dir = _preset_str(
        "AUTO_VIS_DATASET",
        profile_defaults,
        _DEFAULT_AUTO_VIS_DATASET,
    )
    n_gen = _preset_int("AUTO_VIS_N_GEN", profile_defaults, 4)
    syn_start = _preset_optional_int("AUTO_VIS_SYN_START", profile_defaults)
    num_samples = max(1, min(_preset_int("AUTO_VIS_MAX_SAMPLES", profile_defaults, 10), 20))
    episode_list_raw = _preset_str("AUTO_VIS_EPISODES", profile_defaults, "").strip()
    clear_mode = _normalized_choice(_preset_str("AUTO_VIS_CLEAR_MODE", profile_defaults, "targeted"), {"all", "targeted", "none", "target", "partial", ""}, "targeted")
    active_arm_override = _normalized_choice(_preset_str("AUTO_VIS_ACTIVE_ARM", profile_defaults, "auto"), {"auto", "left", "right"}, "auto")
    dims = _preset_str("AUTO_VIS_DIMS", profile_defaults, "").strip().lower() or "auto"
    camera_name = _preset_str("AUTO_VIS_CAMERA", profile_defaults, "head_camera").strip() or "head_camera"
    fps = _preset_int("AUTO_VIS_FPS", profile_defaults, 6)
    point_size = _preset_int("AUTO_VIS_POINT_SIZE", profile_defaults, 5)
    camera_point_size = _preset_int("AUTO_VIS_POINTCLOUD_CAMERA_POINT_SIZE", profile_defaults, 1)
    world_point_size = _preset_int("AUTO_VIS_POINTCLOUD_WORLD_POINT_SIZE", profile_defaults, point_size)
    default_background_color = _preset_rgb_triplet("AUTO_VIS_POINTCLOUD_BACKGROUND_RGB", profile_defaults, (255, 255, 255))
    camera_background_color = _preset_rgb_triplet("AUTO_VIS_POINTCLOUD_CAMERA_BACKGROUND_RGB", profile_defaults, default_background_color)
    world_background_color = _preset_rgb_triplet("AUTO_VIS_POINTCLOUD_WORLD_BACKGROUND_RGB", profile_defaults, default_background_color)
    camera_pointcloud_mode, world_pointcloud_mode = _resolve_pointcloud_view_modes(profile_defaults)
    orbit_direction = _normalized_choice(
        _preset_str("AUTO_VIS_POINTCLOUD_ORBIT_DIRECTION", profile_defaults, "ccw"),
        {"ccw", "counterclockwise", "cw", "clockwise"},
        "ccw",
    )
    orbit_radius_scale = max(0.05, _preset_float("AUTO_VIS_POINTCLOUD_ORBIT_RADIUS_SCALE", profile_defaults, 1.0))
    world_xy_zoom_scale = max(0.05, _preset_float("AUTO_VIS_POINTCLOUD_WORLD_XY_ZOOM_SCALE", profile_defaults, orbit_radius_scale))
    world_z_zoom_scale = max(0.05, _preset_float("AUTO_VIS_POINTCLOUD_WORLD_Z_ZOOM_SCALE", profile_defaults, orbit_radius_scale))

    dataset_request = DatasetVizRequest(
        dataset_dir=dataset_dir,
        config_path=_preset_optional_str("AUTO_VIS_CONFIG", profile_defaults),
        source_h5=_preset_optional_str("AUTO_VIS_SOURCE_H5", profile_defaults),
        source_root=_preset_optional_str("AUTO_VIS_SOURCE_ROOT", profile_defaults),
        ids_file=_preset_optional_str("AUTO_VIS_IDS_FILE", profile_defaults),
        n_gen=n_gen,
        syn_start=syn_start,
        max_samples=num_samples,
        episode_tokens=[t.strip() for t in episode_list_raw.replace(";", ",").split(",") if t.strip()],
        seed=_preset_optional_int("AUTO_VIS_SEED", profile_defaults),
        clear_mode=clear_mode,
        active_arm_override=active_arm_override,
    )
    camera_pointcloud_spec = PointCloudViewSpec(
        camera_name=camera_name,
        mode=camera_pointcloud_mode,
        fps=fps,
        point_size=camera_point_size,
        background_color=camera_background_color,
        orbit_total_deg=_preset_float("AUTO_VIS_POINTCLOUD_ORBIT_TOTAL_DEG", profile_defaults, 360.0),
        orbit_direction=orbit_direction,
        orbit_center_x=_preset_float("AUTO_VIS_POINTCLOUD_ORBIT_CENTER_X", profile_defaults, 0.0),
        orbit_center_y=_preset_float("AUTO_VIS_POINTCLOUD_ORBIT_CENTER_Y", profile_defaults, 0.0),
        orbit_radius_scale=orbit_radius_scale,
        world_xy_zoom_scale=world_xy_zoom_scale,
        world_z_zoom_scale=world_z_zoom_scale,
        world_elev=_preset_float("AUTO_VIS_POINTCLOUD_WORLD_ELEV", profile_defaults, 30.0),
        world_start_azim=_preset_float("AUTO_VIS_POINTCLOUD_WORLD_START_AZIM", profile_defaults, -60.0),
        world_roll=_preset_float("AUTO_VIS_POINTCLOUD_WORLD_ROLL", profile_defaults, 0.0),
        world_center_z=_preset_optional_float("AUTO_VIS_POINTCLOUD_WORLD_CENTER_Z", profile_defaults),
        world_z_min_to_pointcloud=_preset_bool("AUTO_VIS_POINTCLOUD_WORLD_Z_MIN_TO_POINTCLOUD", profile_defaults, False),
        world_show_axes=True,
        world_show_axes_triad=_preset_bool("AUTO_VIS_POINTCLOUD_WORLD_SHOW_AXES_TRIAD", profile_defaults, False),
        world_axes_origin_x=_preset_float("AUTO_VIS_POINTCLOUD_WORLD_AXES_ORIGIN_X", profile_defaults, 0.0),
        world_axes_origin_y=_preset_float("AUTO_VIS_POINTCLOUD_WORLD_AXES_ORIGIN_Y", profile_defaults, 0.0),
        world_axes_origin_z=_preset_float("AUTO_VIS_POINTCLOUD_WORLD_AXES_ORIGIN_Z", profile_defaults, 0.0),
        world_axes_length_scale=_preset_float("AUTO_VIS_POINTCLOUD_WORLD_AXES_LENGTH_SCALE", profile_defaults, 0.32),
        world_axes_linewidth=_preset_float("AUTO_VIS_POINTCLOUD_WORLD_AXES_LINEWIDTH", profile_defaults, 3.0),
        world_axes_label_scale=_preset_float("AUTO_VIS_POINTCLOUD_WORLD_AXES_LABEL_SCALE", profile_defaults, 16.0),
    )
    world_pointcloud_spec = PointCloudViewSpec(
        camera_name=camera_name,
        mode=world_pointcloud_mode,
        fps=fps,
        point_size=world_point_size,
        background_color=world_background_color,
        orbit_total_deg=_preset_float("AUTO_VIS_POINTCLOUD_ORBIT_TOTAL_DEG", profile_defaults, 360.0),
        orbit_direction=orbit_direction,
        orbit_center_x=0.0,
        orbit_center_y=0.0,
        orbit_radius_scale=max(0.05, _preset_float("AUTO_VIS_POINTCLOUD_WORLD_ORBIT_RADIUS_SCALE", profile_defaults, 1.0)),
        world_xy_zoom_scale=max(0.05, _preset_float("AUTO_VIS_POINTCLOUD_WORLD_XY_ZOOM_SCALE", profile_defaults, 1.0)),
        world_z_zoom_scale=max(0.05, _preset_float("AUTO_VIS_POINTCLOUD_WORLD_Z_ZOOM_SCALE", profile_defaults, 1.0)),
        world_elev=_preset_float("AUTO_VIS_POINTCLOUD_WORLD_ELEV", profile_defaults, 24.0),
        world_start_azim=_preset_float("AUTO_VIS_POINTCLOUD_WORLD_START_AZIM", profile_defaults, -62.0),
        world_roll=_preset_float("AUTO_VIS_POINTCLOUD_WORLD_ROLL", profile_defaults, 0.0),
        world_center_z=_preset_optional_float("AUTO_VIS_POINTCLOUD_WORLD_CENTER_Z", profile_defaults),
        world_z_min_to_pointcloud=_preset_bool("AUTO_VIS_POINTCLOUD_WORLD_Z_MIN_TO_POINTCLOUD", profile_defaults, False),
        world_show_axes=_preset_bool("AUTO_VIS_POINTCLOUD_WORLD_SHOW_AXES", profile_defaults, True),
        world_show_axes_triad=_preset_bool("AUTO_VIS_POINTCLOUD_WORLD_SHOW_AXES_TRIAD", profile_defaults, False),
        world_axes_origin_x=0.0,
        world_axes_origin_y=0.0,
        world_axes_origin_z=_preset_float("AUTO_VIS_POINTCLOUD_WORLD_AXES_ORIGIN_Z", profile_defaults, 0.0),
        world_axes_length_scale=_preset_float("AUTO_VIS_POINTCLOUD_WORLD_AXES_LENGTH_SCALE", profile_defaults, 0.32),
        world_axes_linewidth=_preset_float("AUTO_VIS_POINTCLOUD_WORLD_AXES_LINEWIDTH", profile_defaults, 3.0),
        world_axes_label_scale=_preset_float("AUTO_VIS_POINTCLOUD_WORLD_AXES_LABEL_SCALE", profile_defaults, 16.0),
    )
    return AutoVisualizeConfig(
        profile_name=profile_name,
        dataset_request=dataset_request,
        pointcloud_spec=PointCloudVizSpec(
            input_contract="canonical_observation",
            camera_view=camera_pointcloud_spec,
            world_view=world_pointcloud_spec,
        ),
        camera_name=camera_name,
        fps=fps,
        point_size=point_size,
        dims=dims,
        segments=("skill1",),
        thr=0.15,
        overlap_l2_thresh=0.001,
        fade_window=25,
        min_alpha=0.35,
    )


def load_world_transition_config() -> WorldTransitionConfig:
    profile_name = _resolve_profile_name("WORLD_TRANSITION_PROFILE", _WORLD_TRANSITION_PROFILE_DEFAULTS)
    profile_defaults = _WORLD_TRANSITION_PROFILE_DEFAULTS[profile_name]
    dataset_dir = _preset_str(
        "WORLD_TRANSITION_DATASET",
        profile_defaults,
        _DEFAULT_WORLD_TRANSITION_DATASET,
    )
    ep_start = _preset_int("WORLD_TRANSITION_EP_START", profile_defaults, 20)
    ep_end = _preset_int("WORLD_TRANSITION_EP_END", profile_defaults, 39)
    camera_name = _preset_str("WORLD_TRANSITION_CAMERA", profile_defaults, "head_camera").strip() or "head_camera"
    start_elev = _preset_float("WORLD_TRANSITION_START_ELEV", profile_defaults, 24.0)
    start_azim = _preset_float("WORLD_TRANSITION_START_AZIM", profile_defaults, -62.0)
    start_roll = _preset_float("WORLD_TRANSITION_START_ROLL", profile_defaults, 0.0)
    world_point_size = _preset_float("WORLD_TRANSITION_WORLD_POINT_SIZE", profile_defaults, 0.35)

    world_spec = PointCloudViewSpec(
        camera_name=camera_name,
        mode="world_static",
        fps=_preset_int("WORLD_TRANSITION_WORLD_FPS", profile_defaults, 6),
        point_size=max(1, int(round(world_point_size * 20.0))),
        orbit_center_x=0.0,
        orbit_center_y=0.0,
        world_elev=start_elev,
        world_start_azim=start_azim,
        world_roll=start_roll,
    )
    transition_spec = WorldTransitionSpec(
        fps=_preset_int("WORLD_TRANSITION_TRANSITION_FPS", profile_defaults, 12),
        n_frames=_preset_int("WORLD_TRANSITION_TRANSITION_FRAMES", profile_defaults, 90),
        point_size=_preset_float("WORLD_TRANSITION_TRANSITION_POINT_SIZE", profile_defaults, 0.35),
        start_elev=start_elev,
        start_azim=start_azim,
        start_roll=start_roll,
        dpi=_preset_int("WORLD_TRANSITION_DPI", profile_defaults, 220),
    )
    return WorldTransitionConfig(
        profile_name=profile_name,
        dataset_dir=dataset_dir,
        ep_start=ep_start,
        ep_end=ep_end,
        camera_name=camera_name,
        world_spec=world_spec,
        transition_spec=transition_spec,
    )