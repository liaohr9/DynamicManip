"""BBHD realworld A+ interact yaw 补丁几何求解。

这个模块只承载 A+ yaw patch 的纯几何计算，不直接改写 runtime schedule。
调用方负责把求出的 yaw delta 应用到 follow/interact 的 endpose yaw，并让
attached hammer 通过既有 attach 链路跟随 endpose rotation。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np


@dataclass(frozen=True)
class APlusYawPatchReference:
    reference_frame: int
    theta_ref_rad: float
    proxy_local_xy_m: np.ndarray
    source_base_xy_m: np.ndarray
    source_ee_xy_m: np.ndarray
    source_target_xy_m: np.ndarray
    source_yaw_rad: float


@dataclass(frozen=True)
class APlusYawPatchResult:
    applied: bool
    yaw_delta_rad: float
    yaw_cur_rad: float
    theta_after_rad: float | None
    theta_error_rad: float | None
    ee_xy_m: np.ndarray | None
    proxy_world_xy_m: np.ndarray | None
    meta: dict[str, Any]


def wrap_angle_rad(angle: float) -> float:
    """把角度规约到 [-pi, pi)。"""
    return float((float(angle) + np.pi) % (2.0 * np.pi) - np.pi)


def signed_angle_rad(a_xy: np.ndarray, b_xy: np.ndarray) -> float:
    """返回从向量 a 到向量 b 的 XY 平面有符号角。"""
    a = np.asarray(a_xy, dtype=np.float64).reshape(2)
    b = np.asarray(b_xy, dtype=np.float64).reshape(2)
    if float(np.linalg.norm(a)) <= 1e-9 or float(np.linalg.norm(b)) <= 1e-9:
        return 0.0
    cross_z = float(a[0] * b[1] - a[1] * b[0])
    dot = float(a[0] * b[0] + a[1] * b[1])
    return float(np.arctan2(cross_z, dot))


def rotate_xy(vec_xy: np.ndarray, yaw_rad: float) -> np.ndarray:
    vec = np.asarray(vec_xy, dtype=np.float64).reshape(2)
    c = float(np.cos(float(yaw_rad)))
    s = float(np.sin(float(yaw_rad)))
    return np.asarray([c * vec[0] - s * vec[1], s * vec[0] + c * vec[1]], dtype=np.float32)


def normalize_patch_region(region: str | None) -> str:
    key = str(region or 'a_plus').strip().lower().replace('-', '_')
    if key in {'a', 'a_plus', 'aplus'}:
        return 'a_plus'
    if key in {'b', 'b_plus', 'bplus'}:
        return 'b_plus'
    return key


def disabled_meta(ctx, *, reason: str) -> dict[str, Any]:
    return {
        'aplus_yaw_patch_enabled': bool(getattr(ctx, 'dynamic_interact_aplus_yaw_patch_enabled', False)),
        'aplus_yaw_patch_applied': False,
        'aplus_yaw_patch_region': str(getattr(ctx, 'dynamic_interact_aplus_yaw_patch_region', 'a_plus') or 'a_plus'),
        'aplus_yaw_patch_reference_frame': int(getattr(ctx, 'dynamic_interact_aplus_yaw_patch_reference_frame', 168) or 168),
        'aplus_yaw_patch_disabled_reason': str(reason),
    }


def build_reference(
    *,
    ctx,
    active_ee_rpy_schedule: np.ndarray,
    source_ee_xyz_schedule: np.ndarray,
    source_target_anchor_world: np.ndarray,
    source_base_xy: np.ndarray,
) -> APlusYawPatchReference | None:
    """从源第 reference_frame 帧构造 ∠BET 与 hammer proxy 局部 XY 偏移。"""
    rpy = np.asarray(active_ee_rpy_schedule, dtype=np.float32)
    if rpy.ndim != 2 or rpy.shape[0] == 0 or rpy.shape[1] < 3:
        return None
    source_anchor = np.asarray(source_target_anchor_world, dtype=np.float32).reshape(3)
    ref_frame = int(getattr(ctx, 'dynamic_interact_aplus_yaw_patch_reference_frame', 168) or 168)
    ref_idx = int(np.clip(ref_frame, 0, int(rpy.shape[0]) - 1))
    ee_arr = np.asarray(source_ee_xyz_schedule, dtype=np.float32)
    if ee_arr.ndim != 2 or ee_arr.shape[0] == 0 or ee_arr.shape[1] < 2:
        return None
    ref_idx = int(np.clip(ref_idx, 0, int(ee_arr.shape[0]) - 1))
    source_yaw = float(rpy[ref_idx, 2])
    source_ee_xy = np.asarray(ee_arr[ref_idx, :2], dtype=np.float32)
    source_target_xy = np.asarray(source_anchor[:2], dtype=np.float32)
    source_base = np.asarray(source_base_xy, dtype=np.float32).reshape(2)
    proxy_world_xy = np.asarray(source_target_xy - source_ee_xy, dtype=np.float32)
    proxy_local_xy = rotate_xy(proxy_world_xy, -source_yaw)
    theta_ref = signed_angle_rad(source_base - source_ee_xy, source_target_xy - source_ee_xy)
    return APlusYawPatchReference(
        reference_frame=int(ref_frame),
        theta_ref_rad=float(theta_ref),
        proxy_local_xy_m=np.asarray(proxy_local_xy, dtype=np.float32),
        source_base_xy_m=np.asarray(source_base, dtype=np.float32),
        source_ee_xy_m=np.asarray(source_ee_xy, dtype=np.float32),
        source_target_xy_m=np.asarray(source_target_xy, dtype=np.float32),
        source_yaw_rad=float(source_yaw),
    )


def solve_yaw_for_target(
    *,
    reference: APlusYawPatchReference,
    target_xy: np.ndarray,
    base_xy: np.ndarray,
    base_yaw_rad: float,
    search_half_width_rad: float = np.pi,
    coarse_steps: int = 721,
) -> APlusYawPatchResult:
    """保持 attached proxy 命中 target，同时搜索最接近源 ∠BET 的 yaw。"""
    target = np.asarray(target_xy, dtype=np.float32).reshape(2)
    base = np.asarray(base_xy, dtype=np.float32).reshape(2)
    p_local = np.asarray(reference.proxy_local_xy_m, dtype=np.float32).reshape(2)
    if float(np.linalg.norm(p_local)) <= 1e-9:
        meta = _result_meta(reference, applied=False, reason='degenerate_proxy_local_xy')
        return APlusYawPatchResult(False, 0.0, float(base_yaw_rad), None, None, None, None, meta)

    center = float(base_yaw_rad)
    half_width = float(max(float(search_half_width_rad), 1e-6))
    steps = max(int(coarse_steps), 3)
    candidates = np.linspace(center - half_width, center + half_width, steps, dtype=np.float64)

    best: tuple[float, float, float, np.ndarray, np.ndarray] | None = None
    for yaw in candidates.tolist():
        p_world = rotate_xy(p_local, float(yaw))
        ee_xy = np.asarray(target - p_world, dtype=np.float32)
        theta = signed_angle_rad(base - ee_xy, target - ee_xy)
        theta_err = wrap_angle_rad(theta - float(reference.theta_ref_rad))
        yaw_delta = wrap_angle_rad(float(yaw) - center)
        # 先最小化夹角误差；多个近似解时优先离未打补丁 yaw 更近，避免翻腕。
        score = float(abs(theta_err) + 1e-3 * abs(yaw_delta))
        if best is None or score < best[0]:
            best = (score, float(yaw), float(theta), ee_xy, p_world)

    assert best is not None
    _, best_yaw, theta_after, ee_xy, p_world = best
    yaw_delta = wrap_angle_rad(best_yaw - center)
    theta_error = wrap_angle_rad(theta_after - float(reference.theta_ref_rad))
    meta = _result_meta(reference, applied=True, reason=None)
    meta.update({
        'aplus_yaw_patch_theta_after_rad': float(theta_after),
        'aplus_yaw_patch_theta_error_rad': float(theta_error),
        'aplus_yaw_patch_yaw_delta_rad': float(yaw_delta),
        'aplus_yaw_patch_yaw_cur_rad': float(best_yaw),
        'aplus_yaw_patch_target_xy_m': target.tolist(),
        'aplus_yaw_patch_base_xy_m': base.tolist(),
        'aplus_yaw_patch_ee_xy_m': np.asarray(ee_xy, dtype=np.float32).tolist(),
        'aplus_yaw_patch_proxy_world_xy_m': np.asarray(p_world, dtype=np.float32).tolist(),
    })
    return APlusYawPatchResult(
        applied=True,
        yaw_delta_rad=float(yaw_delta),
        yaw_cur_rad=float(best_yaw),
        theta_after_rad=float(theta_after),
        theta_error_rad=float(theta_error),
        ee_xy_m=np.asarray(ee_xy, dtype=np.float32),
        proxy_world_xy_m=np.asarray(p_world, dtype=np.float32),
        meta=meta,
    )


def should_apply_for_target(
    *,
    ctx,
    target_xy: np.ndarray,
    halfspace_checker: Callable[..., bool],
) -> tuple[bool, str | None]:
    """复用 runtime 的 A+/B+ halfspace 语义，避免 margin 正负号分叉。"""
    if not bool(getattr(ctx, 'dynamic_interact_aplus_yaw_patch_enabled', False)):
        return False, 'preset_switch_off'
    region = normalize_patch_region(getattr(ctx, 'dynamic_interact_aplus_yaw_patch_region', 'a_plus'))
    if region != 'a_plus':
        return False, f'unsupported_region:{region}'
    margin = float(getattr(ctx, 'dynamic_follow_ab_plus_y_margin', 0.0) or 0.0)
    if not bool(halfspace_checker(ctx, np.asarray(target_xy, dtype=np.float32).reshape(2), region_name='a', margin=margin)):
        return False, 'target_not_in_a_plus'
    return True, None


def _result_meta(reference: APlusYawPatchReference, *, applied: bool, reason: str | None) -> dict[str, Any]:
    return {
        'aplus_yaw_patch_enabled': True,
        'aplus_yaw_patch_applied': bool(applied),
        'aplus_yaw_patch_region': 'a_plus',
        'aplus_yaw_patch_reference_frame': int(reference.reference_frame),
        'aplus_yaw_patch_theta_ref_rad': float(reference.theta_ref_rad),
        'aplus_yaw_patch_theta_after_rad': None,
        'aplus_yaw_patch_theta_error_rad': None,
        'aplus_yaw_patch_yaw_delta_rad': 0.0,
        'aplus_yaw_patch_proxy_local_xy_m': np.asarray(reference.proxy_local_xy_m, dtype=np.float32).tolist(),
        'aplus_yaw_patch_attach_semantics': 'hammer_follows_endpose_yaw',
        'aplus_yaw_patch_disabled_reason': reason,
    }
