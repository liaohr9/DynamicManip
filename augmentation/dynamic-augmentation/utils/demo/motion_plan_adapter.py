from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import os
import numpy as np
import transforms3d as t3d

from ..ik import ik_synth, ik_utils
from . import robot_loader_helper


@dataclass(frozen=True)
class MotionPlanResult:
    ok: bool
    xyz_schedule: np.ndarray
    last_qpos: np.ndarray | None = None
    meta: dict[str, Any] = field(default_factory=dict)


class _DirectCuroboPlanner:
    def __init__(self, *, robot_pose: np.ndarray, active_joint_names: Sequence[str], yml_path: str):
        import toppra as ta
        from curobo.types.math import Pose as CuroboPose
        from curobo.types.robot import JointState
        from curobo.util import logger
        from curobo.wrap.reacher.motion_gen import MotionGen, MotionGenConfig, MotionGenPlanConfig
        import torch
        import yaml

        self._CuroboPose = CuroboPose
        self._JointState = JointState
        self._MotionGenPlanConfig = MotionGenPlanConfig
        self._torch = torch
        ta.setup_logging('CRITICAL')
        logger.setup_logger(level='error', logger_name='curobo')

        self.robot_pose = np.asarray(robot_pose, dtype=np.float64).reshape(-1)
        self.active_joint_names = [str(name) for name in active_joint_names]
        self.yml_path = str(yml_path)
        if self.robot_pose.shape[0] < 7:
            raise ValueError('robot_pose 必须是 [x,y,z,qw,qx,qy,qz]')
        if not self.active_joint_names:
            raise ValueError('active_joint_names 不能为空')
        if not os.path.exists(self.yml_path):
            raise FileNotFoundError(f'未找到 curobo yml: {self.yml_path}')

        with open(self.yml_path, 'r', encoding='utf-8') as f:
            yml_data = yaml.safe_load(f) or {}
        planner_cfg = dict(yml_data.get('planner', {}) or {})
        frame_bias = planner_cfg.get('frame_bias', [0.0, 0.0, 0.0])
        self.frame_bias = np.asarray(frame_bias, dtype=np.float64).reshape(3)

        world_config = {
            'cuboid': {
                'table': {
                    'dims': [0.7, 2, 0.04],
                    'pose': [
                        float(self.robot_pose[1]),
                        0.0,
                        float(0.74 - self.robot_pose[2]),
                        1.0,
                        0.0,
                        0.0,
                        0.0,
                    ],
                },
            }
        }
        motion_gen_config = MotionGenConfig.load_from_robot_config(
            self.yml_path,
            world_config,
            interpolation_dt=1 / 250,
            num_trajopt_seeds=1,
        )
        self.motion_gen = MotionGen(motion_gen_config)
        self.motion_gen.warmup(warmup_js_trajopt=True)

    def _trans_from_world_to_base(self, target_pose7: np.ndarray) -> np.ndarray:
        base_mat = ik_utils.pose7_to_matrix(self.robot_pose)
        target_mat = ik_utils.pose7_to_matrix(target_pose7)
        rel_mat = np.linalg.inv(base_mat) @ target_mat
        pose = np.zeros((7,), dtype=np.float64)
        pose[:3] = rel_mat[:3, 3]
        pose[3:] = np.asarray(t3d.quaternions.mat2quat(rel_mat[:3, :3]), dtype=np.float64)
        pose[:3] += self.frame_bias
        return pose

    def plan_path(self, curr_joint_pos: np.ndarray, target_gripper_pose7: np.ndarray) -> dict[str, Any]:
        active_q = np.asarray(curr_joint_pos, dtype=np.float32).reshape(-1)
        if active_q.size != len(self.active_joint_names):
            raise ValueError(
                f'planner qpos 维度不匹配: q={active_q.size} active_joint_names={len(self.active_joint_names)}'
            )
        if not self._torch.cuda.is_available():
            return {'status': 'Fail', 'reason': 'torch.cuda 不可用，无法运行 curobo'}

        target_base_pose7 = self._trans_from_world_to_base(np.asarray(target_gripper_pose7, dtype=np.float64).reshape(7))
        goal_pose = self._CuroboPose.from_list(target_base_pose7.tolist())
        start_joint_states = self._JointState.from_position(
            self._torch.tensor(active_q, dtype=self._torch.float32).cuda().reshape(1, -1),
            joint_names=self.active_joint_names,
        )
        plan_config = self._MotionGenPlanConfig(max_attempts=10)
        self.motion_gen.reset(reset_seed=True)
        result = self.motion_gen.plan_single(start_joint_states, goal_pose, plan_config)
        if not bool(result.success.item()):
            return {'status': 'Fail', 'reason': 'curobo plan_single failed'}
        return {
            'status': 'Success',
            'position': np.asarray(result.interpolated_plan.position.to('cpu'), dtype=np.float32),
            'velocity': np.asarray(result.interpolated_plan.velocity.to('cpu'), dtype=np.float32),
        }

    def plan_joint_path(self, curr_joint_pos: np.ndarray, target_joint_pos: np.ndarray) -> dict[str, Any]:
        active_q = np.asarray(curr_joint_pos, dtype=np.float32).reshape(-1)
        goal_q = np.asarray(target_joint_pos, dtype=np.float32).reshape(-1)
        if active_q.size != len(self.active_joint_names):
            raise ValueError(
                f'planner qpos 维度不匹配: q={active_q.size} active_joint_names={len(self.active_joint_names)}'
            )
        if goal_q.size != len(self.active_joint_names):
            raise ValueError(
                f'planner goal_q 维度不匹配: q={goal_q.size} active_joint_names={len(self.active_joint_names)}'
            )
        if not self._torch.cuda.is_available():
            return {'status': 'Fail', 'reason': 'torch.cuda 不可用，无法运行 curobo'}

        start_joint_states = self._JointState.from_position(
            self._torch.tensor(active_q, dtype=self._torch.float32).cuda().reshape(1, -1),
            joint_names=self.active_joint_names,
        )
        goal_joint_states = self._JointState.from_position(
            self._torch.tensor(goal_q, dtype=self._torch.float32).cuda().reshape(1, -1),
            joint_names=self.active_joint_names,
        )
        plan_config = self._MotionGenPlanConfig(max_attempts=10)
        self.motion_gen.reset(reset_seed=True)
        result = self.motion_gen.plan_single_js(start_joint_states, goal_joint_states, plan_config)
        if not bool(result.success.item()):
            return {'status': 'Fail', 'reason': 'curobo plan_single_js failed'}
        return {
            'status': 'Success',
            'position': np.asarray(result.interpolated_plan.position.to('cpu'), dtype=np.float32),
            'velocity': np.asarray(result.interpolated_plan.velocity.to('cpu'), dtype=np.float32),
        }


_PLANNER_CACHE: dict[tuple[Any, ...], _DirectCuroboPlanner] = {}
CUROBO_TARGET_POSE_CONVENTION = 'dynamicaug_saved_endpose_to_cyclemanip_curobo_target'


def _planner_cache_key(*, robot_pose: np.ndarray, active_joint_names: Sequence[str], yml_path: str) -> tuple[Any, ...]:
    robot_pose_key = tuple(np.asarray(robot_pose, dtype=np.float64).reshape(-1).round(8).tolist())
    joint_names_key = tuple(str(name) for name in active_joint_names)
    yml_key = os.path.abspath(os.path.expanduser(str(yml_path)))
    return (yml_key, joint_names_key, robot_pose_key)


def _get_or_create_planner(*, robot_pose: np.ndarray, active_joint_names: Sequence[str], yml_path: str) -> tuple[_DirectCuroboPlanner, bool]:
    cache_key = _planner_cache_key(robot_pose=robot_pose, active_joint_names=active_joint_names, yml_path=yml_path)
    planner = _PLANNER_CACHE.get(cache_key)
    if planner is not None:
        return planner, True
    planner = _DirectCuroboPlanner(
        robot_pose=np.asarray(robot_pose, dtype=np.float64).reshape(-1),
        active_joint_names=active_joint_names,
        yml_path=yml_path,
    )
    _PLANNER_CACHE[cache_key] = planner
    return planner, False


def maybe_warmup_planners(ctx, *, active_arm: str | None = None) -> dict[str, Any]:
    meta: dict[str, Any] = {
        'motion_plan_enabled': bool(_motion_plan_enabled(ctx)),
        'planner_backend': 'curobo',
        'warmed_sides': [],
        'cache_hits': [],
    }
    if not bool(meta['motion_plan_enabled']):
        meta['status'] = 'skipped_disabled'
        return meta
    yml_path = _resolve_curobo_yml_path(ctx, active_arm=active_arm)
    if not yml_path:
        meta['status'] = 'skipped_missing_yml'
        return meta
    if active_arm is None or str(active_arm).strip().lower() == 'auto':
        sides = [_resolve_active_side(ctx, active_arm)]
    else:
        side = str(active_arm).strip().lower()
        if side not in {'left', 'right'}:
            side = _resolve_active_side(ctx, active_arm)
        sides = [side]

    for side in sides:
        active_joint_names = _get_active_joint_names(ctx, active_arm=side)
        if not active_joint_names:
            meta['status'] = 'skipped_missing_joint_names'
            return meta
        robot_pose = getattr(ctx, f'ik_robot_pose_{side}', None)
        if robot_pose is None:
            continue
        planner, cache_hit = _get_or_create_planner(
            robot_pose=np.asarray(robot_pose, dtype=np.float64).reshape(-1),
            active_joint_names=active_joint_names,
            yml_path=yml_path,
        )
        _ = planner
        meta['warmed_sides'].append(str(side))
        meta['cache_hits'].append(bool(cache_hit))

    meta['status'] = 'ready' if meta['warmed_sides'] else 'skipped_missing_robot_pose'
    return meta


def _resolve_active_side(ctx, active_arm: str | None) -> str:
    aa = str(active_arm or getattr(ctx, '_runtime_active_arm', None) or getattr(ctx, 'active_arm', 'auto')).lower()
    if aa in {'left', 'right'}:
        return aa
    return 'right' if int(getattr(ctx, '_ee_xyz_start', 0) or 0) == 7 else 'left'


def _motion_plan_enabled(ctx) -> bool:
    follow_mode = str(getattr(ctx, 'dynamic_follow_branch_mode', 'legacy') or 'legacy').strip().lower()
    recover_mode = str(getattr(ctx, 'dynamic_recover_mode', follow_mode) or follow_mode).strip().lower()
    return follow_mode == 'motion_plan' or recover_mode == 'motion_plan'


def _side_mats(ctx, side: str):
    if side == 'left':
        G = np.asarray(getattr(ctx, 'ik_global_trans_matrix_left', np.eye(3)), dtype=np.float64).reshape(3, 3)
        D = np.asarray(getattr(ctx, 'ik_delta_matrix_left', np.eye(3)), dtype=np.float64).reshape(3, 3)
        bias = float(getattr(ctx, 'ik_gripper_bias_left', 0.0))
        robot_pose = getattr(ctx, 'ik_robot_pose_left', None)
    else:
        G = np.asarray(getattr(ctx, 'ik_global_trans_matrix_right', np.eye(3)), dtype=np.float64).reshape(3, 3)
        D = np.asarray(getattr(ctx, 'ik_delta_matrix_right', np.eye(3)), dtype=np.float64).reshape(3, 3)
        bias = float(getattr(ctx, 'ik_gripper_bias_right', 0.0))
        robot_pose = getattr(ctx, 'ik_robot_pose_right', None)

    robot_pose_arr = None if robot_pose is None else np.asarray(robot_pose, dtype=np.float64).reshape(-1)
    base_to_world = np.eye(4, dtype=np.float64)
    if robot_pose_arr is not None and robot_pose_arr.shape[0] >= 7:
        base_to_world = ik_utils.pose7_to_matrix(robot_pose_arr[:7])
    return G, D, bias, robot_pose_arr, base_to_world


def _resolve_curobo_yml_path(ctx, active_arm: str | None = None) -> str | None:
    configured = getattr(ctx, 'dynamic_motion_plan_curobo_yml_path', None)
    if configured is not None and str(configured).strip() != '':
        yml_path = os.path.expanduser(str(configured).strip())
        if os.path.exists(yml_path):
            return yml_path
        return None
    embodiment = getattr(ctx, 'embodiment', None)
    if embodiment is not None and bool(getattr(ctx, 'dynamic_resolve_robot_from_embodiment', False)):
        side = _resolve_active_side(ctx, active_arm)
        name = robot_loader_helper.select_embodiment_side_name(embodiment, side)
        if name:
            try:
                yml_path = robot_loader_helper.resolve_curobo_yml_for_embodiment(
                    name,
                    registry_path=getattr(ctx, 'embodiment_config_registry_path', None),
                )
                if yml_path and os.path.exists(yml_path):
                    return yml_path
            except Exception:
                pass
    urdf_path = getattr(ctx, 'ik_urdf_path', None)
    if urdf_path is None:
        return None
    urdf = os.path.expanduser(str(urdf_path))
    if not os.path.isabs(urdf):
        urdf = os.path.join(getattr(ctx, 'data_root', ''), urdf)
    candidate = os.path.join(os.path.dirname(urdf), 'curobo.yml')
    if os.path.exists(candidate):
        return candidate
    return None


def _get_active_joint_names(ctx, active_arm: str | None = None) -> list[str]:
    try:
        import_spec = robot_loader_helper.build_robot_import_spec(ctx, active_arm=str(active_arm or _resolve_active_side(ctx, active_arm)))
        if import_spec.arm_joint_names:
            return [str(name) for name in import_spec.arm_joint_names]
    except Exception:
        pass
    names = list(getattr(ctx, 'ik_revolute_joint_names', None) or [])
    if names:
        return [str(name) for name in names]
    chain = ik_synth.get_ik_chain(ctx, active_arm=active_arm)
    rev_idxs = list(getattr(ctx, '_ik_rev_idxs', None) or [])
    if not rev_idxs:
        rev_idxs = [i for i, lk in enumerate(chain.links) if getattr(lk, 'joint_type', None) == 'revolute']
    return [str(getattr(chain.links[i], 'name', f'joint_{i}')) for i in rev_idxs]


def _extract_active_qpos(ctx, seed_qpos: np.ndarray | None, active_arm: str) -> np.ndarray | None:
    if seed_qpos is None:
        return None
    q = np.asarray(seed_qpos, dtype=np.float32).reshape(-1)
    if q.size == 0:
        return None
    active_names = _get_active_joint_names(ctx, active_arm=active_arm)
    dof = len(active_names)
    if dof <= 0:
        return None
    if q.size >= 14 and dof <= 7:
        return np.asarray(q[7:7 + dof] if active_arm == 'right' else q[:dof], dtype=np.float32)
    if q.size >= dof:
        return np.asarray(q[:dof], dtype=np.float32)
    return None


def _solve_seed_active_q_from_endpose_row(ctx, seed_endpose_row: np.ndarray | None, active_arm: str) -> tuple[np.ndarray | None, dict[str, Any]]:
    if seed_endpose_row is None:
        return None, {'reason': '缺少 seed_endpose_row'}
    try:
        endpose_row = np.asarray(seed_endpose_row, dtype=np.float32).reshape(1, -1)
        if endpose_row.shape[1] <= 0:
            return None, {'reason': 'seed_endpose_row 为空'}
        joint_action_vec, _joint_parts = ik_synth.synth_joint_action_vector_from_endpose(
            ctx,
            endpose_row,
            init_qpos=None,
            active_arm=active_arm,
        )
        joint_action_vec = np.asarray(joint_action_vec, dtype=np.float32)
        if joint_action_vec.ndim != 2 or joint_action_vec.shape[0] == 0:
            return None, {'reason': 'seed_endpose_row IK 返回空 joint_action'}
        active_q = _extract_active_qpos(ctx, np.asarray(joint_action_vec[0], dtype=np.float32), active_arm)
        if active_q is None:
            return None, {
                'reason': '无法从 seed_endpose_row IK 结果提取 active_q',
                'joint_action_shape': list(joint_action_vec.shape),
            }
        return np.asarray(active_q, dtype=np.float32), {
            'seed_endpose_shape': list(endpose_row.shape),
            'joint_action_shape': list(joint_action_vec.shape),
        }
    except Exception as exc:
        return None, {'reason': f'seed_endpose_row IK 失败: {exc!r}'}


def _target_gripper_pose7_from_endpose(ctx, *, xyz: np.ndarray, rpy: np.ndarray, active_arm: str) -> np.ndarray:
    """把 DynamicAug 保存的 endpose 显式转换成 CycleManip 风格的 CuRobo target。"""
    G, D, bias, _robot_pose, _base_to_world = _side_mats(ctx, active_arm)
    R_saved_endpose = ik_utils.euler_xyz_to_rot(float(rpy[0]), float(rpy[1]), float(rpy[2]))
    offset = float(getattr(ctx, 'ik_gripper_offset', 0.12))
    xyz_arr = np.asarray(xyz, dtype=np.float64).reshape(3)
    if bool(getattr(ctx, 'ik_is_endpose', True)):
        # CycleManip 的 self.move 使用 get_*_ee_pose()，保存数据使用 get_*_endpose()；两者相差固定 tool offset。
        action_xyz = xyz_arr - R_saved_endpose @ np.array([offset, 0.0, 0.0], dtype=np.float64)
    else:
        action_xyz = xyz_arr
    cfg = getattr(ctx, 'cfg', None) or getattr(ctx, '_raw_cfg', None)
    use_global_trans = bool(
        getattr(ctx, 'dynamic_motion_plan_target_include_global_trans_matrix', False)
        or getattr(cfg, 'dynamic_motion_plan_target_include_global_trans_matrix', False)
    )
    # 新主线默认保持保存 endpose -> ee_link 的 D 约定；LoopBreaker piper 旧 CFO
    # source 的 link6 姿态仍按 G@D 反解，任务配置显式声明后才走该分支。
    saved_to_link = np.asarray(G @ D if use_global_trans else D, dtype=np.float64).reshape(3, 3)
    link_rot = R_saved_endpose @ np.linalg.inv(saved_to_link)
    link_pos = action_xyz + R_saved_endpose @ np.array([offset - bias, 0.0, 0.0], dtype=np.float64)
    quat = np.asarray(t3d.quaternions.mat2quat(link_rot), dtype=np.float64)
    return np.concatenate([link_pos, quat], axis=0).astype(np.float64)


def _fk_endpose_xyz_from_active_q(ctx, *, active_q: np.ndarray, active_arm: str) -> np.ndarray:
    chain = ik_synth.get_ik_chain(ctx, active_arm=active_arm)
    rev_idxs = list(getattr(ctx, '_ik_rev_idxs', None) or [])
    if not rev_idxs:
        rev_idxs = [i for i, lk in enumerate(chain.links) if getattr(lk, 'joint_type', None) == 'revolute']
    q = np.asarray(active_q, dtype=np.float64).reshape(-1)
    full_q = np.zeros((len(chain.links),), dtype=np.float64)
    for idx, qi in zip(rev_idxs, q.tolist()):
        full_q[idx] = float(qi)
    ee_mat = np.asarray(chain.forward_kinematics(full_q), dtype=np.float64)
    pos_ee_base = ee_mat[:3, 3]
    R_ee_base = ee_mat[:3, :3]
    G, D, bias, _robot_pose, base_to_world = _side_mats(ctx, active_arm)
    R_end_base = R_ee_base @ G @ D
    is_endpose = bool(getattr(ctx, 'ik_is_endpose', True))
    offset = float(getattr(ctx, 'ik_gripper_offset', 0.12))
    dis = bias if is_endpose else (bias - offset)
    pos_end_base = pos_ee_base + R_end_base @ np.array([dis, 0.0, 0.0], dtype=np.float64)
    pos_end_world = (base_to_world @ np.array([pos_end_base[0], pos_end_base[1], pos_end_base[2], 1.0], dtype=np.float64))[:3]
    return np.asarray(pos_end_world, dtype=np.float32)


def _resample_joint_path(joint_path: np.ndarray, target_len: int) -> np.ndarray:
    arr = np.asarray(joint_path, dtype=np.float32)
    target_len = max(int(target_len), 0)
    if target_len <= 0:
        return np.zeros((0, arr.shape[1] if arr.ndim == 2 else 0), dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(f'joint_path 形状非法: {arr.shape}')
    if arr.shape[0] == target_len:
        return arr.astype(np.float32)
    if arr.shape[0] == 1:
        return np.repeat(arr.astype(np.float32), target_len, axis=0)
    src_t = np.linspace(0.0, 1.0, arr.shape[0], dtype=np.float64)
    dst_t = np.linspace(0.0, 1.0, target_len, dtype=np.float64)
    out = np.zeros((target_len, arr.shape[1]), dtype=np.float32)
    for j in range(arr.shape[1]):
        out[:, j] = np.interp(dst_t, src_t, arr[:, j]).astype(np.float32)
    return out


def _select_waypoint_indices(xyz_schedule: np.ndarray, *, stride: int, min_dist: float) -> list[int]:
    xyz = np.asarray(xyz_schedule, dtype=np.float32)
    if xyz.ndim != 2 or xyz.shape[0] == 0:
        return []
    stride = max(int(stride), 1)
    min_dist = max(float(min_dist), 0.0)
    indices = [0]
    last_xyz = np.asarray(xyz[0], dtype=np.float32)
    for idx in range(1, int(xyz.shape[0]) - 1):
        if idx % stride != 0:
            continue
        curr = np.asarray(xyz[idx], dtype=np.float32)
        if float(np.linalg.norm(curr - last_xyz)) >= min_dist:
            indices.append(int(idx))
            last_xyz = curr
    final_idx = int(xyz.shape[0] - 1)
    if indices[-1] != final_idx:
        indices.append(final_idx)
    return indices


def _goal_indices_from_waypoints(waypoint_indices: Sequence[int], *, total_frames: int) -> list[int]:
    goal_indices = [int(idx) for idx in waypoint_indices if int(idx) != 0]
    if not goal_indices and int(total_frames) > 0:
        goal_indices = [int(total_frames) - 1]
    return goal_indices


def _resolve_follow_update_mode(ctx, metadata: dict[str, Any] | None = None) -> str:
    stage = str((metadata or {}).get('stage', '') or '').strip().lower()
    if stage != 'follow':
        return 'terminal_only'
    override = str(
        (metadata or {}).get('follow_update_mode_override', '')
        or (metadata or {}).get('planner_follow_update_mode_override', '')
        or ''
    ).strip().lower()
    if override in {'terminal_only', 'multi_update'}:
        return override
    follow_cycle_idx = (metadata or {}).get('follow_cycle_idx', None)
    if (
        follow_cycle_idx is not None
        and int(follow_cycle_idx) == 0
        and not bool((metadata or {}).get('allow_first_follow_multi_update', False))
    ):
        return 'terminal_only'
    mode = str(getattr(ctx, 'dynamic_motion_plan_follow_update_mode', 'terminal_only') or 'terminal_only').strip().lower()
    if mode not in {'terminal_only', 'multi_update'}:
        return 'terminal_only'
    return mode


def _resolve_follow_reaction_lag_frames(
    ctx,
    metadata: dict[str, Any] | None = None,
    *,
    follow_update_mode: str | None = None,
) -> int:
    stage = str((metadata or {}).get('stage', '') or '').strip().lower()
    if stage != 'follow':
        return 0
    follow_cycle_idx = (metadata or {}).get('follow_cycle_idx', None)
    try:
        if follow_cycle_idx is None or int(follow_cycle_idx) <= 0:
            return 0
    except (TypeError, ValueError):
        return 0
    mode = str(follow_update_mode or _resolve_follow_update_mode(ctx, metadata) or 'terminal_only').strip().lower()
    if mode != 'multi_update':
        return 0
    return max(int(getattr(ctx, 'dynamic_motion_plan_follow_reaction_lag_frames', 0) or 0), 0)


def _apply_follow_reaction_lag(xyz_schedule: np.ndarray, *, lag_frames: int) -> np.ndarray:
    xyz = np.asarray(xyz_schedule, dtype=np.float32)
    lag_frames = max(int(lag_frames), 0)
    if xyz.ndim != 2 or xyz.shape[0] == 0 or lag_frames <= 0:
        return np.asarray(xyz, dtype=np.float32).copy()
    src_indices = np.maximum(np.arange(int(xyz.shape[0]), dtype=np.int32) - lag_frames, 0)
    return np.asarray(xyz[src_indices], dtype=np.float32)


def _build_motion_plan_meta(
    *,
    meta: dict[str, Any],
    planner_cache_hit: bool,
    target_mode: str,
    yml_path: str,
    active_side: str,
    seed_meta: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    out = {
        **meta,
        'planner_backend': 'curobo',
        'planner_cache_hit': bool(planner_cache_hit),
        'planner_target_mode': str(target_mode),
        'planner_target_pose_convention': CUROBO_TARGET_POSE_CONVENTION,
        'planner_yml_path': str(yml_path),
        'active_arm': str(active_side),
        'seed_source': 'seed_endpose_ik',
        **seed_meta,
    }
    if extra:
        out.update(extra)
    return out


def _joint_path_to_xyz_schedule(
    ctx,
    *,
    joint_path: np.ndarray,
    target_len: int,
    active_side: str,
    anchor_xyz: np.ndarray | None,
    include_anchor_frame: bool,
) -> tuple[np.ndarray, np.ndarray]:
    sampled_joint_path = _resample_joint_path(joint_path, int(target_len))
    xyz_schedule = np.asarray([
        _fk_endpose_xyz_from_active_q(ctx, active_q=np.asarray(row, dtype=np.float32), active_arm=active_side)
        for row in sampled_joint_path
    ], dtype=np.float32)
    if include_anchor_frame and xyz_schedule.shape[0] > 0 and anchor_xyz is not None:
        xyz_schedule[0] = np.asarray(anchor_xyz, dtype=np.float32).reshape(3)
    return sampled_joint_path, xyz_schedule


def _apply_follow_output_speed_limit(
    xyz_schedule: np.ndarray,
    *,
    max_xyz_delta_per_frame: float,
    anchor_xyz: np.ndarray | None,
    include_anchor_frame: bool,
) -> tuple[np.ndarray, dict[str, Any]]:
    xyz = np.asarray(xyz_schedule, dtype=np.float32)
    max_delta = float(max(max_xyz_delta_per_frame, 0.0))
    if xyz.ndim != 2 or xyz.shape[0] == 0 or max_delta <= 0.0:
        return np.asarray(xyz, dtype=np.float32).copy(), {
            'planner_output_speed_limit_applied': False,
            'planner_output_speed_limit_value': float(max_delta),
        }
    limited = np.asarray(xyz, dtype=np.float32).copy()
    start_idx = 0
    if include_anchor_frame and anchor_xyz is not None and limited.shape[0] > 0:
        limited[0] = np.asarray(anchor_xyz, dtype=np.float32).reshape(3)
        start_idx = 1
    clipped_steps = 0
    max_before = 0.0
    max_after = 0.0
    for idx in range(start_idx, int(limited.shape[0])):
        prev = np.asarray(limited[idx - 1], dtype=np.float32)
        curr = np.asarray(limited[idx], dtype=np.float32)
        delta = np.asarray(curr - prev, dtype=np.float32)
        dist = float(np.linalg.norm(delta))
        max_before = max(max_before, dist)
        if dist > max_delta and dist > 1e-8:
            limited[idx] = np.asarray(prev + (delta / dist) * max_delta, dtype=np.float32)
            clipped_steps += 1
        max_after = max(max_after, float(np.linalg.norm(np.asarray(limited[idx] - prev, dtype=np.float32))))
    return limited, {
        'planner_output_speed_limit_applied': True,
        'planner_output_speed_limit_value': float(max_delta),
        'planner_output_speed_limit_clipped_steps': int(clipped_steps),
        'planner_output_speed_limit_max_step_before': float(max_before),
        'planner_output_speed_limit_max_step_after': float(max_after),
    }


def _plan_terminal_only(
    ctx,
    *,
    planner: _DirectCuroboPlanner,
    planner_cache_hit: bool,
    active_side: str,
    target_xyz: np.ndarray,
    target_rpy: np.ndarray,
    seed_active_q: np.ndarray,
    yml_path: str,
    meta: dict[str, Any],
    seed_meta: dict[str, Any],
    anchor_xyz: np.ndarray | None,
    include_anchor_frame: bool,
) -> MotionPlanResult:
    terminal_idx = int(target_xyz.shape[0] - 1)
    current_q = np.asarray(seed_active_q, dtype=np.float32).copy()
    target_pose7 = _target_gripper_pose7_from_endpose(
        ctx,
        xyz=np.asarray(target_xyz[terminal_idx, :3], dtype=np.float64),
        rpy=np.asarray(target_rpy[terminal_idx, :3], dtype=np.float64),
        active_arm=active_side,
    )
    plan_result = planner.plan_path(current_q, target_pose7)
    status = str(plan_result.get('status', 'Fail'))
    common_meta = _build_motion_plan_meta(
        meta=meta,
        planner_cache_hit=planner_cache_hit,
        target_mode='terminal_only',
        yml_path=yml_path,
        active_side=active_side,
        seed_meta=seed_meta,
        extra={
            'planner_terminal_idx': int(terminal_idx),
        },
    )
    if status.lower() != 'success':
        reason = str(plan_result.get('reason', 'planner failed'))
        return MotionPlanResult(
            False,
            target_xyz,
            last_qpos=current_q,
            meta={
                **common_meta,
                'reason': reason,
            },
        )
    joint_path = np.asarray(plan_result.get('position', np.zeros((0, current_q.shape[0]), dtype=np.float32)), dtype=np.float32)
    if joint_path.ndim != 2 or joint_path.shape[0] == 0:
        return MotionPlanResult(
            False,
            target_xyz,
            last_qpos=current_q,
            meta={
                **common_meta,
                'reason': 'planner 返回空 joint path',
            },
        )
    current_q = np.asarray(joint_path[-1], dtype=np.float32).copy()
    sampled_joint_path, xyz_schedule = _joint_path_to_xyz_schedule(
        ctx,
        joint_path=joint_path,
        target_len=int(target_xyz.shape[0]),
        active_side=active_side,
        anchor_xyz=anchor_xyz,
        include_anchor_frame=include_anchor_frame,
    )
    follow_speed_limit_meta = {}
    if str(meta.get('stage', '') or '').strip().lower() == 'follow':
        max_xyz_delta_per_frame = float(getattr(ctx, 'dynamic_motion_plan_follow_max_xyz_delta_per_frame', 0.02) or 0.02)
        xyz_schedule, follow_speed_limit_meta = _apply_follow_output_speed_limit(
            xyz_schedule,
            max_xyz_delta_per_frame=max_xyz_delta_per_frame,
            anchor_xyz=anchor_xyz,
            include_anchor_frame=include_anchor_frame,
        )
    return MotionPlanResult(
        True,
        xyz_schedule=xyz_schedule,
        last_qpos=np.asarray(current_q, dtype=np.float32),
        meta={
            **common_meta,
            'planner_joint_path_steps': int(joint_path.shape[0]),
            'planner_resampled_steps': int(sampled_joint_path.shape[0]),
            **follow_speed_limit_meta,
        },
    )


def _plan_follow_multi_update(
    ctx,
    *,
    planner: _DirectCuroboPlanner,
    planner_cache_hit: bool,
    active_side: str,
    target_xyz: np.ndarray,
    target_rpy: np.ndarray,
    seed_active_q: np.ndarray,
    yml_path: str,
    meta: dict[str, Any],
    seed_meta: dict[str, Any],
    anchor_xyz: np.ndarray | None,
    include_anchor_frame: bool,
) -> MotionPlanResult:
    current_q = np.asarray(seed_active_q, dtype=np.float32).copy()
    planning_xyz = np.asarray(target_xyz, dtype=np.float32).copy()
    follow_z_reference = float(planning_xyz[-1, 2])
    planning_xyz[:, 2] = follow_z_reference
    unlagged_planning_xyz = np.asarray(planning_xyz, dtype=np.float32).copy()
    reaction_lag_frames = _resolve_follow_reaction_lag_frames(
        ctx,
        meta,
        follow_update_mode='multi_update',
    )
    planning_xyz = _apply_follow_reaction_lag(
        planning_xyz,
        lag_frames=reaction_lag_frames,
    )
    waypoint_stride = max(int(getattr(ctx, 'dynamic_motion_plan_waypoint_stride', 6) or 6), 1)
    waypoint_min_dist = max(float(getattr(ctx, 'dynamic_motion_plan_waypoint_min_dist', 0.01) or 0.01), 0.0)
    unlagged_waypoint_indices = _select_waypoint_indices(unlagged_planning_xyz, stride=waypoint_stride, min_dist=waypoint_min_dist)
    waypoint_indices = _select_waypoint_indices(planning_xyz, stride=waypoint_stride, min_dist=waypoint_min_dist)
    unlagged_goal_indices = _goal_indices_from_waypoints(unlagged_waypoint_indices, total_frames=int(target_xyz.shape[0]))
    goal_indices = _goal_indices_from_waypoints(waypoint_indices, total_frames=int(target_xyz.shape[0]))
    follow_cycle_idx = meta.get('follow_cycle_idx', None)

    common_meta = _build_motion_plan_meta(
        meta=meta,
        planner_cache_hit=planner_cache_hit,
        target_mode='follow_multi_update',
        yml_path=yml_path,
        active_side=active_side,
        seed_meta=seed_meta,
        extra={
            'planner_terminal_idx': int(target_xyz.shape[0] - 1),
            'planner_waypoint_indices': [int(idx) for idx in waypoint_indices],
            'planner_goal_indices': [int(idx) for idx in goal_indices],
            'planner_waypoint_count': int(len(waypoint_indices)),
            'planner_goal_count': int(len(goal_indices)),
            'planner_waypoint_indices_unlagged': [int(idx) for idx in unlagged_waypoint_indices],
            'planner_goal_indices_unlagged': [int(idx) for idx in unlagged_goal_indices],
            'planner_waypoint_count_unlagged': int(len(unlagged_waypoint_indices)),
            'planner_goal_count_unlagged': int(len(unlagged_goal_indices)),
            'planner_waypoint_stride': int(waypoint_stride),
            'planner_waypoint_min_dist': float(waypoint_min_dist),
            'planner_follow_z_reference': float(follow_z_reference),
            'planner_follow_update_mode': 'multi_update',
            'planner_follow_reaction_lag_frames': int(reaction_lag_frames),
            'planner_follow_reaction_lag_applied': bool(reaction_lag_frames > 0),
            'planner_follow_reaction_lag_mode': 'hold_then_delay_track',
            'planner_follow_reaction_lag_source': 'dynamic_motion_plan_follow_reaction_lag_frames',
            'planner_follow_reaction_lag_stage': str(meta.get('stage', '') or ''),
            'planner_follow_reaction_lag_cycle_idx': None if follow_cycle_idx is None else int(follow_cycle_idx),
        },
    )

    concat_segments = [np.asarray(current_q, dtype=np.float32).reshape(1, -1)]
    subplan_lengths: list[int] = []
    for goal_order, frame_idx in enumerate(goal_indices):
        target_pose7 = _target_gripper_pose7_from_endpose(
            ctx,
            xyz=np.asarray(planning_xyz[frame_idx, :3], dtype=np.float64),
            rpy=np.asarray(target_rpy[frame_idx, :3], dtype=np.float64),
            active_arm=active_side,
        )
        plan_result = planner.plan_path(current_q, target_pose7)
        status = str(plan_result.get('status', 'Fail'))
        if status.lower() != 'success':
            reason = str(plan_result.get('reason', 'planner failed'))
            return MotionPlanResult(
                False,
                target_xyz,
                last_qpos=current_q,
                meta={
                    **common_meta,
                    'reason': reason,
                    'planner_failed_goal_order': int(goal_order),
                    'planner_failed_waypoint_idx': int(frame_idx),
                    'planner_failed_frame_idx': int(frame_idx),
                    'planner_subplan_lengths': [int(v) for v in subplan_lengths],
                    'planner_concat_steps': int(sum(int(seg.shape[0]) for seg in concat_segments)),
                },
            )
        joint_path = np.asarray(plan_result.get('position', np.zeros((0, current_q.shape[0]), dtype=np.float32)), dtype=np.float32)
        if joint_path.ndim != 2 or joint_path.shape[0] == 0:
            return MotionPlanResult(
                False,
                target_xyz,
                last_qpos=current_q,
                meta={
                    **common_meta,
                    'reason': 'planner 返回空 joint path',
                    'planner_failed_goal_order': int(goal_order),
                    'planner_failed_waypoint_idx': int(frame_idx),
                    'planner_failed_frame_idx': int(frame_idx),
                    'planner_subplan_lengths': [int(v) for v in subplan_lengths],
                    'planner_concat_steps': int(sum(int(seg.shape[0]) for seg in concat_segments)),
                },
            )
        subplan_lengths.append(int(joint_path.shape[0]))
        segment = np.asarray(joint_path, dtype=np.float32)
        if segment.shape[0] > 0 and np.allclose(segment[0], concat_segments[-1][-1], atol=1e-6):
            segment = segment[1:]
        if segment.shape[0] > 0:
            concat_segments.append(segment)
        current_q = np.asarray(joint_path[-1], dtype=np.float32).copy()

    concat_joint_path = np.asarray(np.concatenate(concat_segments, axis=0), dtype=np.float32)
    sampled_joint_path, xyz_schedule = _joint_path_to_xyz_schedule(
        ctx,
        joint_path=concat_joint_path,
        target_len=int(target_xyz.shape[0]),
        active_side=active_side,
        anchor_xyz=anchor_xyz,
        include_anchor_frame=include_anchor_frame,
    )
    follow_speed_limit_meta = {}
    if str(meta.get('stage', '') or '').strip().lower() == 'follow':
        max_xyz_delta_per_frame = float(getattr(ctx, 'dynamic_motion_plan_follow_max_xyz_delta_per_frame', 0.02) or 0.02)
        xyz_schedule, follow_speed_limit_meta = _apply_follow_output_speed_limit(
            xyz_schedule,
            max_xyz_delta_per_frame=max_xyz_delta_per_frame,
            anchor_xyz=anchor_xyz,
            include_anchor_frame=include_anchor_frame,
        )
    return MotionPlanResult(
        True,
        xyz_schedule=xyz_schedule,
        last_qpos=np.asarray(current_q, dtype=np.float32),
        meta={
            **common_meta,
            'planner_subplan_lengths': [int(v) for v in subplan_lengths],
            'planner_concat_steps': int(concat_joint_path.shape[0]),
            'planner_joint_path_steps': int(concat_joint_path.shape[0]),
            'planner_resampled_steps': int(sampled_joint_path.shape[0]),
            **follow_speed_limit_meta,
        },
    )


def plan_xyz_schedule(
    *,
    ctx,
    active_arm: str,
    target_xyz_schedule: np.ndarray,
    target_rpy_schedule: np.ndarray,
    seed_endpose_row: np.ndarray | None,
    anchor_xyz: np.ndarray | None = None,
    include_anchor_frame: bool = False,
    metadata: dict[str, Any] | None = None,
) -> MotionPlanResult:
    meta = dict(metadata or {})
    try:
        active_side = _resolve_active_side(ctx, active_arm)
        target_xyz = np.asarray(target_xyz_schedule, dtype=np.float32)
        target_rpy = np.asarray(target_rpy_schedule, dtype=np.float32)
        if target_xyz.ndim != 2 or target_xyz.shape[1] < 3:
            return MotionPlanResult(False, target_xyz, meta={**meta, 'reason': f'target_xyz_schedule shape 非法: {target_xyz.shape}'})
        if target_rpy.ndim != 2 or target_rpy.shape[1] < 3 or target_rpy.shape[0] < target_xyz.shape[0]:
            return MotionPlanResult(False, target_xyz, meta={**meta, 'reason': f'target_rpy_schedule shape 非法: {target_rpy.shape}'})
        if target_xyz.shape[0] == 0:
            return MotionPlanResult(True, target_xyz, meta={**meta, 'planner_target_mode': 'empty_schedule'})
        yml_path = _resolve_curobo_yml_path(ctx, active_arm=active_arm)
        if not yml_path:
            return MotionPlanResult(False, target_xyz, meta={**meta, 'reason': '未找到可用 curobo.yml'})
        robot_pose = getattr(ctx, f'ik_robot_pose_{active_side}', None)
        if robot_pose is None:
            return MotionPlanResult(False, target_xyz, meta={**meta, 'reason': f'缺少 ik_robot_pose_{active_side}'})
        active_joint_names = _get_active_joint_names(ctx, active_arm=active_side)
        seed_active_q, seed_meta = _solve_seed_active_q_from_endpose_row(ctx, seed_endpose_row, active_side)
        if seed_active_q is None:
            return MotionPlanResult(False, target_xyz, meta={**meta, **seed_meta})

        planner, planner_cache_hit = _get_or_create_planner(
            robot_pose=np.asarray(robot_pose, dtype=np.float64).reshape(-1),
            active_joint_names=active_joint_names,
            yml_path=yml_path,
        )
        follow_update_mode = _resolve_follow_update_mode(ctx, meta)
        if follow_update_mode == 'multi_update':
            return _plan_follow_multi_update(
                ctx,
                planner=planner,
                planner_cache_hit=planner_cache_hit,
                active_side=active_side,
                target_xyz=target_xyz,
                target_rpy=target_rpy,
                seed_active_q=seed_active_q,
                yml_path=yml_path,
                meta=meta,
                seed_meta=seed_meta,
                anchor_xyz=anchor_xyz,
                include_anchor_frame=include_anchor_frame,
            )
        return _plan_terminal_only(
            ctx,
            planner=planner,
            planner_cache_hit=planner_cache_hit,
            active_side=active_side,
            target_xyz=target_xyz,
            target_rpy=target_rpy,
            seed_active_q=seed_active_q,
            yml_path=yml_path,
            meta=meta,
            seed_meta=seed_meta,
            anchor_xyz=anchor_xyz,
            include_anchor_frame=include_anchor_frame,
        )
    except Exception as exc:
        return MotionPlanResult(False, np.asarray(target_xyz_schedule, dtype=np.float32), meta={**meta, 'reason': repr(exc)})
