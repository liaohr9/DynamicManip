"""CuRobo MotionGen backend for DynamicAug joint_action synthesis."""
from __future__ import annotations

from functools import lru_cache
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares

from . import ik_utils
from utils.demo import motion_plan_adapter


def _row_pose(row: np.ndarray, active_arm: str) -> tuple[np.ndarray, np.ndarray]:
    row = np.asarray(row, dtype=np.float64).reshape(-1)
    if row.shape[0] == 7:
        start = 0
    elif active_arm == "right":
        start = 7
    else:
        start = 0
    if row.shape[0] < start + 6:
        raise ValueError(f"endpose 行维度不足，无法提取 {active_arm} xyz/rpy: shape={row.shape}")
    return row[start:start + 3].astype(np.float64), row[start + 3:start + 6].astype(np.float64)


def _robot_pose_for_side(ctx, active_arm: str) -> tuple[np.ndarray, np.ndarray]:
    if active_arm == "left":
        robot_pose = getattr(ctx, "ik_robot_pose_left", None)
    else:
        robot_pose = getattr(ctx, "ik_robot_pose_right", None)
    if robot_pose is None:
        raise RuntimeError(f"curobo_motiongen 缺少 ik_robot_pose_{active_arm}")
    robot_pose = np.asarray(robot_pose, dtype=np.float64).reshape(-1)
    if robot_pose.shape[0] < 7:
        raise RuntimeError(f"ik_robot_pose_{active_arm} 必须是 [x,y,z,qw,qx,qy,qz]: {robot_pose}")
    world_from_base = ik_utils.pose7_to_matrix(robot_pose[:7])
    return robot_pose[:7], world_from_base


def _side_endpose_mats(ctx, active_arm: str) -> tuple[np.ndarray, np.ndarray, float]:
    if active_arm == "left":
        G = np.asarray(getattr(ctx, "ik_global_trans_matrix_left", np.eye(3)), dtype=np.float64).reshape(3, 3)
        D = np.asarray(getattr(ctx, "ik_delta_matrix_left", np.eye(3)), dtype=np.float64).reshape(3, 3)
        bias = float(getattr(ctx, "ik_gripper_bias_left", 0.0))
    else:
        G = np.asarray(getattr(ctx, "ik_global_trans_matrix_right", np.eye(3)), dtype=np.float64).reshape(3, 3)
        D = np.asarray(getattr(ctx, "ik_delta_matrix_right", np.eye(3)), dtype=np.float64).reshape(3, 3)
        bias = float(getattr(ctx, "ik_gripper_bias_right", 0.0))
    return G, D, bias


def _active_link_base_rotation(ctx, active_arm: str, current_q: np.ndarray, active_joint_names: list[str]) -> np.ndarray:
    tf_by_link = _active_link_base_transforms(ctx, active_arm, current_q, active_joint_names)
    ee_link = str(getattr(ctx, "ik_end_link_name", "link6") or "link6")
    if ee_link not in tf_by_link:
        ee_link = "link6"
    if ee_link not in tf_by_link:
        raise RuntimeError(f"curobo_motiongen FK 缺少末端链路: {ee_link}")
    return np.asarray(tf_by_link[ee_link], dtype=np.float64).reshape(4, 4)[:3, :3]


def _active_link_base_transforms(ctx, active_arm: str, current_q: np.ndarray, active_joint_names: list[str]) -> dict[str, np.ndarray]:
    urdf_path = ik_utils.resolve_ctx_urdf_path(ctx, active_arm)
    tree = ik_utils.parse_urdf_kinematic_tree(str(urdf_path))
    q = np.asarray(current_q, dtype=np.float64).reshape(-1)
    return ik_utils.compute_link_transforms_from_joint_positions(
        tree,
        {str(name): float(value) for name, value in zip(active_joint_names, q.tolist())},
        root_link=tree.root_link,
    )


def _target_pose7_from_endpose_row(
    ctx,
    row: np.ndarray,
    active_arm: str,
    *,
    current_q: np.ndarray | None = None,
    active_joint_names: list[str] | None = None,
) -> np.ndarray:
    # 这里必须走 motion_plan_adapter 的共享 target helper，保证 motion-plan
    # follow/recover 和 joint_action synthesis 都把 DynamicAug 保存的 endpose
    # 反解到同一个 CuRobo ee_link/link6 target。
    xyz, rpy = _row_pose(row, active_arm)

    if bool(getattr(ctx, "ik_use_orientation", True)):
        target_rpy = rpy
    else:
        if current_q is None or active_joint_names is None:
            raise RuntimeError("curobo_motiongen position-only 模式缺少 current_q/active_joint_names")
        _robot_pose, world_from_base = _robot_pose_for_side(ctx, active_arm)
        R_link_base = _active_link_base_rotation(ctx, active_arm, current_q, active_joint_names)
        G, D, _bias = _side_endpose_mats(ctx, active_arm)
        R_end_world = world_from_base[:3, :3] @ R_link_base @ np.asarray(G @ D, dtype=np.float64).reshape(3, 3)
        target_rpy = ik_utils.rot_to_euler_xyz(R_end_world)

    return motion_plan_adapter._target_gripper_pose7_from_endpose(
        ctx,
        xyz=np.asarray(xyz, dtype=np.float64).reshape(3),
        rpy=np.asarray(target_rpy, dtype=np.float64).reshape(3),
        active_arm=active_arm,
    )


def _target_error_from_q(ctx, active_arm: str, q: np.ndarray, target_pose7: np.ndarray, active_joint_names: list[str]) -> tuple[float, float]:
    world_from_link = _world_from_active_link(ctx, active_arm, q, active_joint_names)
    target_tf = ik_utils.pose7_to_matrix(np.asarray(target_pose7, dtype=np.float64).reshape(7))
    pos_err = float(np.linalg.norm(world_from_link[:3, 3] - target_tf[:3, 3]))
    rot_err = float(ik_utils.rotation_geodesic_distance(world_from_link[:3, :3], target_tf[:3, :3]))
    return pos_err, rot_err


def _world_from_active_link(ctx, active_arm: str, q: np.ndarray, active_joint_names: list[str]) -> np.ndarray:
    tf_by_link = _active_link_base_transforms(ctx, active_arm, q, active_joint_names)
    ee_link = str(getattr(ctx, "ik_end_link_name", "link6") or "link6")
    if ee_link not in tf_by_link:
        ee_link = "link6"
    if ee_link not in tf_by_link:
        raise RuntimeError(f"curobo_motiongen FK 缺少末端链路: {ee_link}")
    _robot_pose, world_from_base = _robot_pose_for_side(ctx, active_arm)
    return world_from_base @ np.asarray(tf_by_link[ee_link], dtype=np.float64).reshape(4, 4)


def _pose_error_from_q(ctx, active_arm: str, q: np.ndarray, target_pose7: np.ndarray, active_joint_names: list[str]) -> np.ndarray:
    world_from_link = _world_from_active_link(ctx, active_arm, q, active_joint_names)
    target_tf = ik_utils.pose7_to_matrix(np.asarray(target_pose7, dtype=np.float64).reshape(7))
    pos_err = target_tf[:3, 3] - world_from_link[:3, 3]
    rot_rel = world_from_link[:3, :3].T @ target_tf[:3, :3]
    angle = ik_utils.rotation_geodesic_distance(np.eye(3, dtype=np.float64), rot_rel)
    if angle <= 1e-12:
        rot_err = np.zeros((3,), dtype=np.float64)
    else:
        axis = np.asarray([
            rot_rel[2, 1] - rot_rel[1, 2],
            rot_rel[0, 2] - rot_rel[2, 0],
            rot_rel[1, 0] - rot_rel[0, 1],
        ], dtype=np.float64) / (2.0 * np.sin(angle))
        rot_err = axis * angle
    return np.concatenate([pos_err, rot_err], axis=0).astype(np.float64)


@lru_cache(maxsize=16)
def _joint_limits_for_names(urdf_path: str, active_joint_names: tuple[str, ...]) -> tuple[tuple[float, ...], tuple[float, ...]]:
    root = ET.parse(str(urdf_path)).getroot()
    by_name = {str(joint.get('name') or ''): joint for joint in root.findall('joint')}
    lower: list[float] = []
    upper: list[float] = []
    for name in active_joint_names:
        joint_elem = by_name.get(str(name), None)
        limit_elem = None if joint_elem is None else joint_elem.find('limit')
        lo = None if limit_elem is None else limit_elem.get('lower', None)
        hi = None if limit_elem is None else limit_elem.get('upper', None)
        lower.append(float(lo) if lo is not None else -float('inf'))
        upper.append(float(hi) if hi is not None else float('inf'))
    return tuple(lower), tuple(upper)


def _local_refine_q(
    ctx,
    active_arm: str,
    seed_q: np.ndarray,
    target_pose7: np.ndarray,
    active_joint_names: list[str],
) -> tuple[np.ndarray | None, dict[str, Any]]:
    seed = np.asarray(seed_q, dtype=np.float64).reshape(-1)
    dof = int(seed.size)
    try:
        urdf_path = ik_utils.resolve_ctx_urdf_path(ctx, active_arm)
        lower_raw, upper_raw = _joint_limits_for_names(str(urdf_path), tuple(str(name) for name in active_joint_names[:dof]))
        lower = np.asarray(lower_raw, dtype=np.float64).reshape(dof)
        upper = np.asarray(upper_raw, dtype=np.float64).reshape(dof)
    except Exception:
        lower = np.full((dof,), -np.inf, dtype=np.float64)
        upper = np.full((dof,), np.inf, dtype=np.float64)
    lower = np.where(np.isfinite(lower), lower, seed - np.pi * 2.0)
    upper = np.where(np.isfinite(upper), upper, seed + np.pi * 2.0)
    seed = np.minimum(np.maximum(seed, lower), upper)
    pos_weight = float(getattr(ctx, "curobo_motiongen_local_refine_position_weight", 20.0) or 20.0)
    rot_weight = float(getattr(ctx, "curobo_motiongen_local_refine_rotation_weight", 0.25) or 0.25)
    stay_weight = float(getattr(ctx, "curobo_motiongen_local_refine_stay_weight", 0.02) or 0.02)

    def residual_for_seed(seed_ref: np.ndarray):
        def residual(q_raw: np.ndarray) -> np.ndarray:
            q = np.asarray(q_raw, dtype=np.float64).reshape(-1)
            pose_err = _pose_error_from_q(ctx, active_arm, q, target_pose7, active_joint_names)
            return np.concatenate([
                pose_err[:3] * pos_weight,
                pose_err[3:] * rot_weight,
                (q - seed_ref) * stay_weight,
            ], axis=0)
        return residual

    seed_candidates = [seed]
    if bool(getattr(ctx, "curobo_motiongen_local_refine_multi_seed", True)):
        zero = np.minimum(np.maximum(np.zeros((dof,), dtype=np.float64), lower), upper)
        mid = np.where(np.isfinite(lower + upper), (lower + upper) * 0.5, zero)
        seed_candidates.extend([zero, np.minimum(np.maximum(mid, lower), upper)])
        if dof >= 6:
            for cand in (
                [0.0, 1.0, -1.0, 0.0, 0.0, 0.0],
                [0.0, 2.2, -2.2, 0.0, 1.0, 0.2],
                [0.2, 2.8, -2.6, 0.5, 1.0, -0.6],
                [-0.2, 2.8, -2.6, 0.5, 1.0, -0.6],
                [0.1, 2.4, -1.6, -0.6, -1.2, 0.6],
            ):
                arr = np.asarray(cand[:dof], dtype=np.float64)
                seed_candidates.append(np.minimum(np.maximum(arr, lower), upper))

    best_q = None
    best_meta: dict[str, Any] | None = None
    best_score = float("inf")
    try:
        for seed_idx, seed_candidate in enumerate(seed_candidates):
            seed_ref = np.asarray(seed_candidate, dtype=np.float64).reshape(-1)
            res = least_squares(
                residual_for_seed(seed_ref),
                seed_ref,
                bounds=(lower, upper),
                max_nfev=max(int(getattr(ctx, "curobo_motiongen_local_refine_max_nfev", 120) or 120), 1),
                ftol=float(getattr(ctx, "curobo_motiongen_local_refine_tol", 1e-6) or 1e-6),
                xtol=float(getattr(ctx, "curobo_motiongen_local_refine_tol", 1e-6) or 1e-6),
                gtol=float(getattr(ctx, "curobo_motiongen_local_refine_tol", 1e-6) or 1e-6),
            )
            q = np.minimum(np.maximum(np.asarray(res.x, dtype=np.float64), lower), upper).astype(np.float32)
            pos_err, rot_err = _target_error_from_q(ctx, active_arm, q, target_pose7, active_joint_names)
            score = float(pos_err + 0.01 * rot_err)
            if score < best_score:
                best_score = score
                best_q = q
                best_meta = {
                    "local_refine_success": bool(res.success),
                    "local_refine_cost": float(res.cost),
                    "local_refine_pos_err": float(pos_err),
                    "local_refine_rot_err": float(rot_err),
                    "local_refine_seed_idx": int(seed_idx),
                    "local_refine_seed_count": int(len(seed_candidates)),
                }
        pos_accept = float(getattr(ctx, "curobo_motiongen_local_refine_position_tol", 3.5e-2) or 3.5e-2)
        rot_accept = float(getattr(ctx, "curobo_motiongen_local_refine_rotation_tol", 1.0) or 1.0)
        if best_q is not None and best_meta is not None:
            if float(best_meta.get("local_refine_pos_err", float("inf"))) <= pos_accept and float(best_meta.get("local_refine_rot_err", float("inf"))) <= rot_accept:
                return best_q, best_meta
            return None, best_meta
        return None, {"local_refine_error": "no_seed_candidates"}
    except Exception as exc:
        return None, {"local_refine_error": repr(exc)}


def _extract_initial_q(ctx, init_qpos: np.ndarray | None, active_arm: str, dof: int) -> tuple[np.ndarray, dict[str, Any]]:
    # WAM 跨 embodiment 时，传入的 init_qpos 常常来自源 ARX-X5，不能直接当 Piper seed。
    # 因此默认优先使用本 backend 上一次产出的 Piper q；只有显式允许时才吃外部 init_qpos。
    prev_q = getattr(ctx, "_curobo_motiongen_last_active_q", None)
    if prev_q is not None:
        arr = np.asarray(prev_q, dtype=np.float32).reshape(-1)
        if arr.size >= dof:
            return arr[:dof].copy(), {"seed_source": "curobo_motiongen_previous_q"}
    if bool(getattr(ctx, "curobo_motiongen_use_external_init_qpos", False)) and init_qpos is not None:
        active_q = motion_plan_adapter._extract_active_qpos(ctx, init_qpos, active_arm)
        if active_q is not None and active_q.size >= dof:
            return np.asarray(active_q[:dof], dtype=np.float32), {"seed_source": "init_qpos"}
    return np.zeros((dof,), dtype=np.float32), {"seed_source": "zeros_target_embodiment"}


def _goal_indices(total: int, mode: str, stride: int) -> list[int]:
    if total <= 0:
        return []
    if mode != "waypoint":
        return [total - 1]
    stride = max(int(stride), 1)
    indices = list(range(stride, total, stride))
    if not indices or indices[-1] != total - 1:
        indices.append(total - 1)
    return [int(i) for i in indices]


def solve_arm_sequence(ctx, ep_endpose: np.ndarray, init_qpos: np.ndarray | None = None, active_arm: str | None = None) -> np.ndarray:
    ep_endpose = np.asarray(ep_endpose, dtype=np.float64)
    if ep_endpose.ndim != 2 or ep_endpose.shape[0] == 0:
        raise ValueError(f"curobo_motiongen endpose 形状非法: {ep_endpose.shape}")
    total = int(ep_endpose.shape[0])
    active_side = motion_plan_adapter._resolve_active_side(ctx, active_arm)

    yml_path = motion_plan_adapter._resolve_curobo_yml_path(ctx, active_arm=active_side)
    if not yml_path:
        raise RuntimeError("curobo_motiongen 未找到 curobo yml，请检查 dynamic_motion_plan_curobo_yml_path 或 embodiment 配置")
    active_joint_names = motion_plan_adapter._get_active_joint_names(ctx, active_arm=active_side)
    if not active_joint_names:
        raise RuntimeError("curobo_motiongen 未解析到 active_joint_names")
    dof = len(active_joint_names)
    robot_pose, _world_from_base = _robot_pose_for_side(ctx, active_side)
    planner, cache_hit = motion_plan_adapter._get_or_create_planner(
        robot_pose=robot_pose,
        active_joint_names=active_joint_names,
        yml_path=yml_path,
    )

    current_q, seed_meta = _extract_initial_q(ctx, init_qpos, active_side, dof)
    mode = str(getattr(ctx, "curobo_motiongen_synth_mode", "terminal_only") or "terminal_only").strip().lower()
    if mode not in {"terminal_only", "waypoint"}:
        mode = "terminal_only"
    stride = int(getattr(ctx, "curobo_motiongen_waypoint_stride", 12) or 12)

    segments: list[np.ndarray] = [np.asarray(current_q, dtype=np.float32).reshape(1, -1)]
    for goal_idx in _goal_indices(total, mode, stride):
        target_pose7 = _target_pose7_from_endpose_row(
            ctx,
            ep_endpose[goal_idx],
            active_side,
            current_q=current_q,
            active_joint_names=active_joint_names,
        )
        goal_pos_err, goal_rot_err = _target_error_from_q(ctx, active_side, current_q, target_pose7, active_joint_names)
        pos_tol = float(getattr(ctx, "curobo_motiongen_current_q_position_tol", 2e-3) or 2e-3)
        rot_tol = float(getattr(ctx, "curobo_motiongen_current_q_rotation_tol", 3e-2) or 3e-2)
        if goal_pos_err <= pos_tol and goal_rot_err <= rot_tol:
            joint_path = np.asarray(current_q, dtype=np.float32).reshape(1, -1)
        else:
            result = planner.plan_path(current_q, target_pose7)
            status = str(result.get("status", "Fail"))
            if status.lower() != "success":
                refined_q = None
                refine_meta: dict[str, Any] = {}
                if bool(getattr(ctx, "curobo_motiongen_local_refine_on_plan_fail", True)):
                    refined_q, refine_meta = _local_refine_q(ctx, active_side, current_q, target_pose7, active_joint_names)
                if refined_q is None:
                    raise RuntimeError(
                        "CUROBO_MOTIONGEN_FAIL: "
                        f"goal_idx={goal_idx}, active_side={active_side}, yml={yml_path}, "
                        f"seed_source={seed_meta.get('seed_source')}, cache_hit={cache_hit}, "
                        f"target_pose_source={motion_plan_adapter.CUROBO_TARGET_POSE_CONVENTION}, "
                        f"reason={result.get('reason', 'unknown')}, "
                        f"current_q_pos_err={goal_pos_err}, current_q_rot_err={goal_rot_err}, "
                        f"local_refine={refine_meta}, "
                        f"target_pose7={target_pose7.tolist()}"
                    )
                joint_path = np.stack(
                    [np.asarray(current_q, dtype=np.float32), np.asarray(refined_q, dtype=np.float32)],
                    axis=0,
                )
            else:
                joint_path = np.asarray(result.get("position", np.zeros((0, dof), dtype=np.float32)), dtype=np.float32)
        if joint_path.ndim != 2 or joint_path.shape[0] == 0 or joint_path.shape[1] != dof:
            raise RuntimeError(f"CUROBO_MOTIONGEN_FAIL: planner 返回 joint_path 形状非法: {joint_path.shape}, dof={dof}")
        if segments and joint_path.shape[0] > 1:
            segments.append(joint_path[1:])
        else:
            segments.append(joint_path)
        current_q = np.asarray(joint_path[-1], dtype=np.float32).copy()

    full_path = np.concatenate(segments, axis=0) if segments else np.zeros((1, dof), dtype=np.float32)
    if total == 1:
        # task adapter 逐帧调用时，输入只有单个目标帧；此时需要写回规划终点，
        # 不能经过 1 帧 resample 取到 full_path 的起点 seed。
        q_seq = np.asarray(current_q, dtype=np.float32).reshape(1, -1)
    else:
        q_seq = motion_plan_adapter._resample_joint_path(full_path, total).astype(np.float32)
        q_seq[0, :dof] = np.asarray(segments[0][0], dtype=np.float32)
    setattr(ctx, "_curobo_motiongen_last_active_q", np.asarray(q_seq[-1, :dof], dtype=np.float32).copy())
    return q_seq[:, :min(6, dof)].astype(np.float32)
