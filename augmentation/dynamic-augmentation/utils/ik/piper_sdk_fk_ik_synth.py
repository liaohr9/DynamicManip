"""Piper SDK FK based numeric IK backend for offline joint_action synthesis."""
from __future__ import annotations

import importlib.util
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from . import ik_utils


DEFAULT_PIPER_FK_PATH = (
    Path(__file__).resolve().parents[3]
    / "assets/embodiments/bbhd_realworld_piper/kinematics/piper_fk.py"
)


@dataclass
class PiperSdkIkTarget:
    position: np.ndarray
    rotation: np.ndarray | None = None


class PiperSdkFkIkSolver:
    def __init__(self, ctx):
        self.fk_path = Path(
            str(getattr(ctx, "piper_sdk_fk_ik_fk_path", DEFAULT_PIPER_FK_PATH))
        ).expanduser()
        self.fk = self._load_fk_class()(dh_is_offset=int(getattr(ctx, 'piper_sdk_fk_ik_dh_is_offset', 1) or 1))
        self.nq = 6
        self.lower = np.asarray(
            getattr(ctx, 'piper_sdk_fk_ik_lower_limits', [-2.6179, -3.14, -2.967, -1.745, -1.22, -3.14]),
            dtype=np.float64,
        ).reshape(6)
        self.upper = np.asarray(
            getattr(ctx, 'piper_sdk_fk_ik_upper_limits', [2.6179, 3.14, 0.5, 1.745, 1.22, 3.14]),
            dtype=np.float64,
        ).reshape(6)
        self.position_weight = float(getattr(ctx, 'piper_sdk_fk_ik_position_weight', 1.0) or 1.0)
        self.orientation_weight = float(getattr(ctx, 'piper_sdk_fk_ik_orientation_weight', 0.05) or 0.05)
        self.max_iter = int(getattr(ctx, 'piper_sdk_fk_ik_max_iter', 80) or 80)
        self.tol = float(getattr(ctx, 'piper_sdk_fk_ik_tol', 1e-4) or 1e-4)
        self.damping = float(getattr(ctx, 'piper_sdk_fk_ik_damping', 1e-4) or 1e-4)
        self.step_size = float(getattr(ctx, 'piper_sdk_fk_ik_step_size', 0.5) or 0.5)
        self.fd_eps = float(getattr(ctx, 'piper_sdk_fk_ik_fd_eps', 1e-5) or 1e-5)
        self.max_joint_step = float(getattr(ctx, 'piper_sdk_fk_ik_max_joint_step', math.radians(30.0)) or math.radians(30.0))
        self.joint_bias_rad = np.asarray(
            getattr(ctx, 'piper_sdk_fk_ik_joint_bias_rad', [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            dtype=np.float64,
        ).reshape(6)
        self.prev_q = np.zeros((6,), dtype=np.float64)

    def _load_fk_class(self):
        fk_path = self.fk_path
        if not fk_path.exists():
            raise FileNotFoundError(f"未找到 piper_sdk FK 文件: {fk_path}")
        spec = importlib.util.spec_from_file_location('demogen_piper_sdk_fk', str(fk_path))
        if spec is None or spec.loader is None:
            raise RuntimeError(f"无法加载 piper_sdk FK 文件: {fk_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.C_PiperForwardKinematics

    def _clip(self, q: np.ndarray) -> np.ndarray:
        q = np.asarray(q, dtype=np.float64).reshape(6).copy()
        return np.minimum(np.maximum(q, self.lower), self.upper)

    def _fk_joint_vector(self, q: np.ndarray) -> np.ndarray:
        q = self._clip(q)
        return q + self.joint_bias_rad

    def fk_pose(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        q_fk = self._fk_joint_vector(q)
        pose = np.asarray(self.fk.CalFK(q_fk.tolist())[-1], dtype=np.float64).reshape(6)
        pos = pose[:3] / 1000.0
        rpy = np.deg2rad(pose[3:6])
        rot = ik_utils.euler_xyz_to_rot(float(rpy[0]), float(rpy[1]), float(rpy[2]))
        return pos, rot

    def _error(self, q: np.ndarray, target: PiperSdkIkTarget) -> np.ndarray:
        pos, rot = self.fk_pose(q)
        pos_err = np.asarray(target.position, dtype=np.float64).reshape(3) - pos
        if target.rotation is None:
            return self.position_weight * pos_err
        target_rot = np.asarray(target.rotation, dtype=np.float64).reshape(3, 3)
        rot_err_mat = rot.T @ target_rot
        cos_theta = float(np.clip((np.trace(rot_err_mat) - 1.0) * 0.5, -1.0, 1.0))
        angle = math.acos(cos_theta)
        if angle <= 1e-12:
            ori_err = np.zeros((3,), dtype=np.float64)
        else:
            axis = np.asarray([
                rot_err_mat[2, 1] - rot_err_mat[1, 2],
                rot_err_mat[0, 2] - rot_err_mat[2, 0],
                rot_err_mat[1, 0] - rot_err_mat[0, 1],
            ], dtype=np.float64) / (2.0 * math.sin(angle))
            ori_err = axis * angle
        return np.concatenate([self.position_weight * pos_err, self.orientation_weight * ori_err], axis=0)

    def _jacobian(self, q: np.ndarray, target: PiperSdkIkTarget, err0: np.ndarray) -> np.ndarray:
        J = np.zeros((err0.size, 6), dtype=np.float64)
        for j in range(6):
            qp = q.copy()
            qp[j] += self.fd_eps
            qp = self._clip(qp)
            ep = self._error(qp, target)
            J[:, j] = (ep - err0) / max(float(qp[j] - q[j]), 1e-12)
        return J

    def solve(self, target: PiperSdkIkTarget, seed: np.ndarray | None = None) -> np.ndarray:
        if seed is None:
            q0 = self.prev_q.copy()
        else:
            seed = np.asarray(seed, dtype=np.float64).reshape(-1)
            q0 = seed[:6].copy() if seed.size >= 6 else self.prev_q.copy()
        q0 = self._clip(q0)

        def residual(q_raw):
            return self._error(self._clip(q_raw), target)

        res = least_squares(
            residual,
            q0,
            bounds=(self.lower, self.upper),
            max_nfev=max(int(self.max_iter), 1),
            ftol=self.tol,
            xtol=self.tol,
            gtol=self.tol,
        )
        q = self._clip(res.x)
        self.prev_q = q.copy()
        return q


def get_piper_sdk_fk_ik_solver(ctx) -> PiperSdkFkIkSolver:
    solver = getattr(ctx, '_piper_sdk_fk_ik_solver', None)
    if solver is None:
        solver = PiperSdkFkIkSolver(ctx)
        ctx._piper_sdk_fk_ik_solver = solver
    return solver


def solve_arm_sequence(ctx, targets: list[PiperSdkIkTarget], init_qpos: np.ndarray | None = None) -> np.ndarray:
    solver = get_piper_sdk_fk_ik_solver(ctx)
    q = None
    per_frame_seed = None
    if init_qpos is not None:
        init_qpos = np.asarray(init_qpos, dtype=np.float64)
        if init_qpos.ndim == 2 and init_qpos.shape[0] >= len(targets):
            per_frame_seed = init_qpos
        else:
            init_qpos = init_qpos.reshape(-1)
            if init_qpos.size >= solver.nq:
                q = init_qpos[:solver.nq]
    out = np.zeros((len(targets), solver.nq), dtype=np.float64)
    for i, target in enumerate(targets):
        seed = q
        if per_frame_seed is not None:
            seed_row = np.asarray(per_frame_seed[i], dtype=np.float64).reshape(-1)
            if seed_row.size >= 14:
                seed = seed_row[7:13]
            elif seed_row.size >= solver.nq:
                seed = seed_row[:solver.nq]
        try:
            q = solver.solve(target, seed=seed)
        except Exception as exc:
            raise RuntimeError(
                'Piper SDK FK IK sequence failed: '
                f'frame={int(i)}, '
                f'target_position={np.asarray(target.position, dtype=np.float64).reshape(-1).tolist()}, '
                f'target_rotation={None if target.rotation is None else np.asarray(target.rotation, dtype=np.float64).reshape(3, 3).tolist()}, '
                f'seed={None if seed is None else np.asarray(seed, dtype=np.float64).reshape(-1).tolist()}, '
                f'error={exc!r}'
            ) from exc
        out[i] = q
    return out
