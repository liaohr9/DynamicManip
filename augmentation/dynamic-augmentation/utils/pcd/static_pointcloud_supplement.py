"""Static pointcloud supplement utilities for task-specific final HDF5 output."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import pcd_pipeline


@dataclass(frozen=True)
class StaticPointcloudSupplement:
    """Validated static Nx6 pointcloud and its final merge contract."""

    points: np.ndarray
    asset_path: str
    expected_count: int
    final_target_count: int
    dynamic_target_count: int
    raw_count: int
    filter_meta: dict[str, object] | None = None

    @property
    def static_count(self) -> int:
        return int(self.points.shape[0])

    def to_meta(self) -> dict[str, object]:
        meta = {
            "enabled": True,
            "asset_path": self.asset_path,
            "expected_count": int(self.expected_count),
            "raw_count": int(self.raw_count),
            "static_count": int(self.static_count),
            "dynamic_target_count": int(self.dynamic_target_count),
            "final_target_count": int(self.final_target_count),
            "append_order": "dynamic_then_static",
            "format_contract": "xyzrgb_float32_shape_Nx6_world_coordinates",
        }
        if self.filter_meta is not None:
            meta["filter"] = dict(self.filter_meta)
        return meta


def _as_bool(value: object) -> bool:
    if isinstance(value, bool):
        return bool(value)
    text = str(value).strip().lower()
    return text in {"1", "true", "yes", "y", "on"}


def _rgb_red_object_mask(points: np.ndarray) -> np.ndarray:
    """用保守 RGB 规则剔除静态补丁里残留的源红瓶点。"""

    rgb = np.asarray(points[:, 3:6], dtype=np.float32)
    red = rgb[:, 0]
    green = rgb[:, 1]
    blue = rgb[:, 2]
    return np.asarray(
        (red > 50.0)
        & (red > (np.maximum(green, blue) + 10.0)),
        dtype=bool,
    )


def _maybe_filter_points(config: object, points: np.ndarray) -> tuple[np.ndarray, dict[str, object] | None]:
    filter_red = _as_bool(_cfg_get(config, "filter_red_object", False))
    if not filter_red:
        return points, None

    red_mask = _rgb_red_object_mask(points)
    filtered = np.asarray(points[~red_mask], dtype=np.float32)
    if int(filtered.shape[0]) <= 0:
        raise ValueError("静态点云补丁剔除红瓶残留后为空，请检查 asset 或关闭 filter_red_object。")
    return filtered, {
        "filter_red_object": True,
        "method": "rgb_red_gt_50_and_red_gt_max_gb_plus_10",
        "raw_count": int(points.shape[0]),
        "removed_count": int(np.count_nonzero(red_mask)),
        "kept_count": int(filtered.shape[0]),
    }


def is_enabled(config: object | None) -> bool:
    if config is None:
        return False
    try:
        value = getattr(config, "enabled")
    except Exception:
        if isinstance(config, dict):
            value = config.get("enabled", False)
        else:
            value = False
    return _as_bool(value)


def _cfg_get(config: object, name: str, default: object = None) -> object:
    try:
        value = getattr(config, name)
    except Exception:
        value = config.get(name, default) if isinstance(config, dict) else default
    return default if value is None else value


def load_supplement(config: object, *, final_target_count: int) -> StaticPointcloudSupplement:
    """Load the static world-coordinate pointcloud and compute the dynamic target."""

    asset_path = str(_cfg_get(config, "asset_path", "") or "").strip()
    if not asset_path:
        raise ValueError("静态点云补丁已启用，但 asset_path 为空。")
    path = Path(asset_path)
    if not path.is_absolute():
        raise ValueError(f"静态点云补丁 asset_path 必须是绝对路径: {asset_path}")
    if not path.exists():
        raise FileNotFoundError(f"静态点云补丁 asset_path 不存在: {asset_path}")

    expected_count = int(_cfg_get(config, "expected_count", 0) or 0)
    if expected_count <= 0:
        raise ValueError(f"静态点云补丁 expected_count 必须大于 0，当前为 {expected_count}")
    final_target = int(final_target_count)
    if final_target <= 0:
        raise ValueError(f"final_target_count 必须大于 0，当前为 {final_target}")

    raw_points = np.asarray(np.load(path), dtype=np.float32)
    if raw_points.ndim != 2 or int(raw_points.shape[1]) != 6:
        raise ValueError(f"静态点云补丁必须是 Nx6 XYZRGB，当前 shape={raw_points.shape}")
    if int(raw_points.shape[0]) != expected_count:
        raise ValueError(
            f"静态点云补丁点数不符合预期: expected={expected_count}, actual={int(raw_points.shape[0])}"
        )
    if not bool(np.isfinite(raw_points).all()):
        raise ValueError("静态点云补丁包含 NaN/Inf，不能写入最终 HDF5。")

    points, filter_meta = _maybe_filter_points(config, raw_points)

    dynamic_target = final_target - int(points.shape[0])
    if dynamic_target <= 0:
        raise ValueError(
            f"静态点云补丁点数 {int(points.shape[0])} 必须小于最终目标点数 {final_target}。"
        )

    return StaticPointcloudSupplement(
        points=points.astype(np.float32, copy=False),
        asset_path=str(path),
        expected_count=int(expected_count),
        final_target_count=int(final_target),
        dynamic_target_count=int(dynamic_target),
        raw_count=int(raw_points.shape[0]),
        filter_meta=filter_meta,
    )


def merge_dynamic_with_static(
    dynamic_points: np.ndarray,
    supplement: StaticPointcloudSupplement,
    *,
    sampling_mode: str = "fps",
    fps_use_cuda: bool = True,
    fps_random_start: bool = True,
) -> np.ndarray:
    """Resample dynamic Nx6 points to the reduced target, then append static points."""

    dynamic = np.asarray(dynamic_points, dtype=np.float32)
    if dynamic.ndim != 2 or int(dynamic.shape[1]) != 6:
        raise ValueError(f"动态点云必须是 Nx6 XYZRGB，当前 shape={dynamic.shape}")
    if int(dynamic.shape[0]) <= 0:
        raise ValueError("动态点云为空，不能拼接静态点云补丁。")
    if not bool(np.isfinite(dynamic).all()):
        raise ValueError("动态点云包含 NaN/Inf，不能拼接静态点云补丁。")

    target = int(supplement.dynamic_target_count)
    if int(dynamic.shape[0]) != target:
        # route2 正常会按 target 输出；这里保留兜底，避免未来路径变化时写出错误长度。
        dynamic = np.asarray(
            pcd_pipeline.resample_pcd(
                dynamic,
                target,
                mode=str(sampling_mode or "fps"),
                fps_use_cuda=bool(fps_use_cuda),
                fps_random_start=bool(fps_random_start),
            ),
            dtype=np.float32,
        )
    if dynamic.ndim != 2 or int(dynamic.shape[1]) != 6:
        raise ValueError(f"动态点云重采样后必须是 Nx6，当前 shape={dynamic.shape}")
    if int(dynamic.shape[0]) != target:
        raise ValueError(
            f"动态点云重采样后点数错误: expected={target}, actual={int(dynamic.shape[0])}"
        )

    merged = np.concatenate([dynamic.astype(np.float32, copy=False), supplement.points], axis=0)
    expected_shape = (int(supplement.final_target_count), 6)
    if tuple(merged.shape) != expected_shape:
        raise ValueError(f"补丁拼接后点云 shape 错误: expected={expected_shape}, actual={tuple(merged.shape)}")
    return merged.astype(np.float32, copy=False)
