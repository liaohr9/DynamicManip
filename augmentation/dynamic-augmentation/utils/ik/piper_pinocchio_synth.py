"""Piper-specific Pinocchio IK backend for offline joint_action synthesis."""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from . import ik_utils


@dataclass
class PiperIkTarget:
    position: np.ndarray
    rotation: np.ndarray | None = None


class PiperPinocchioSolver:
    def __init__(self, ctx):
        try:
            import pinocchio as pin  # type: ignore
        except Exception as e:
            raise RuntimeError(
                "joint_action_synth_backend=piper_pinocchio 需要 pinocchio。"
            ) from e

        self.pin = pin

        urdf = os.path.expanduser(str(ik_utils.resolve_ctx_urdf_path(ctx, getattr(ctx, 'active_arm', None))))
        if not os.path.isabs(urdf):
            urdf = os.path.join(str(getattr(ctx, 'data_root', '.')), urdf)
        if not os.path.exists(urdf):
            raise FileNotFoundError(f"未找到 Piper IK URDF: {urdf}")
        self.urdf_path = urdf

        self.model = pin.buildModelFromUrdf(urdf)
        lock_names = [str(x) for x in getattr(ctx, 'piper_pinocchio_lock_joints', ['joint7', 'joint8'])]
        lock_ids = [self.model.getJointId(name) for name in lock_names if self.model.existJointName(name)]
        if lock_ids:
            self.model = pin.buildReducedModel(self.model, lock_ids, np.zeros(self.model.nq))
        self.data = self.model.createData()

        end_joint_name = str(getattr(ctx, 'piper_pinocchio_ee_parent_joint', 'joint6') or 'joint6')
        frame_name = str(getattr(ctx, 'piper_pinocchio_ee_frame_name', 'demogen_ee') or 'demogen_ee')
        if not self.model.existJointName(end_joint_name):
            raise RuntimeError(f"Piper Pinocchio model 中不存在末端父关节: {end_joint_name}")
        if not self.model.existFrame(frame_name):
            self.model.addFrame(
                pin.Frame(
                    frame_name,
                    self.model.getJointId(end_joint_name),
                    pin.SE3.Identity(),
                    pin.FrameType.OP_FRAME,
                )
            )
            self.data = self.model.createData()
        self.ee_frame_name = frame_name
        self.ee_frame_id = self.model.getFrameId(frame_name)

        self.joint_names = [str(x) for x in getattr(ctx, 'ik_revolute_joint_names', ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6'])]
        self.nq = int(self.model.nq)
        self.nv = int(self.model.nv)
        if self.nq != len(self.joint_names) or self.nv != len(self.joint_names):
            raise RuntimeError(
                f"Piper reduced model nq/nv={self.nq}/{self.nv}，但 ik_revolute_joint_names={len(self.joint_names)}。"
            )

        self.lower = np.asarray(self.model.lowerPositionLimit, dtype=np.float64).reshape(-1)
        self.upper = np.asarray(self.model.upperPositionLimit, dtype=np.float64).reshape(-1)
        self.default_q = np.zeros((self.nq,), dtype=np.float64)
        self.prev_q = self.default_q.copy()

        self.position_weight = float(getattr(ctx, 'piper_pinocchio_position_weight', 1.0) or 1.0)
        self.orientation_weight = float(getattr(ctx, 'piper_pinocchio_orientation_weight', 0.1) or 0.1)
        self.max_iter = int(getattr(ctx, 'piper_pinocchio_max_iter', 80) or 80)
        self.tol = float(getattr(ctx, 'piper_pinocchio_tol', 1e-4) or 1e-4)
        self.damping = float(getattr(ctx, 'piper_pinocchio_damping', 1e-4) or 1e-4)
        self.step_size = float(getattr(ctx, 'piper_pinocchio_step_size', 0.5) or 0.5)
        self.max_joint_step = float(getattr(ctx, 'piper_pinocchio_max_joint_step', np.deg2rad(30.0)) or np.deg2rad(30.0))

    def _clip(self, q: np.ndarray) -> np.ndarray:
        q = np.asarray(q, dtype=np.float64).reshape(self.nq).copy()
        return np.minimum(np.maximum(q, self.lower), self.upper)

    def _frame_pose(self, q: np.ndarray):
        self.pin.forwardKinematics(self.model, self.data, q)
        self.pin.updateFramePlacements(self.model, self.data)
        return self.data.oMf[self.ee_frame_id]

    def _target_pose(self, target: PiperIkTarget, current_pose):
        p = np.asarray(target.position, dtype=np.float64).reshape(3)
        if target.rotation is None:
            R = current_pose.rotation
        else:
            R = np.asarray(target.rotation, dtype=np.float64).reshape(3, 3)
        return self.pin.SE3(R, p)

    def solve(self, target: PiperIkTarget, seed: np.ndarray | None = None) -> np.ndarray:
        if seed is None:
            q = self.prev_q.copy()
        else:
            seed_q = np.asarray(seed, dtype=np.float64).reshape(-1)
            q = seed_q[:self.nq].copy() if seed_q.size >= self.nq else self.prev_q.copy()
        q = self._clip(q)
        seed_q = q.copy()

        best_q = q.copy()
        best_err = float('inf')
        converged = False
        active_rows = slice(0, 6) if target.rotation is not None else slice(0, 3)
        weights = np.array(
            [self.position_weight, self.position_weight, self.position_weight,
             self.orientation_weight, self.orientation_weight, self.orientation_weight],
            dtype=np.float64,
        )[active_rows]

        for _ in range(self.max_iter):
            current_pose = self._frame_pose(q)
            target_pose = self._target_pose(target, current_pose)
            err6 = np.asarray((self.pin.log6(current_pose.inverse() * target_pose)).vector, dtype=np.float64).reshape(6)
            err = err6[active_rows]
            weighted_err = weights * err
            err_norm = float(np.linalg.norm(weighted_err))
            if err_norm < best_err:
                best_err = err_norm
                best_q = q.copy()
            if err_norm <= self.tol:
                converged = True
                break

            J6 = self.pin.computeFrameJacobian(self.model, self.data, q, self.ee_frame_id, self.pin.ReferenceFrame.LOCAL)
            J = np.asarray(J6[active_rows, :], dtype=np.float64)
            JW = weights[:, None] * J
            A = JW @ JW.T + self.damping * np.eye(JW.shape[0], dtype=np.float64)
            dq = JW.T @ np.linalg.solve(A, weighted_err)
            dq_norm = float(np.max(np.abs(dq))) if dq.size else 0.0
            if dq_norm > self.max_joint_step:
                dq = dq * (self.max_joint_step / dq_norm)
            q = self.pin.integrate(self.model, q, self.step_size * dq)
            q = self._clip(q)

        if not converged:
            raise RuntimeError(f"Piper Pinocchio IK 求解未收敛，best_error={best_err:.6g}")

        if np.max(np.abs(best_q - seed_q)) > self.max_joint_step:
            self.prev_q = self.default_q.copy()
        else:
            self.prev_q = best_q.copy()
        return best_q

    def fk(self, q: np.ndarray) -> np.ndarray:
        pose = self._frame_pose(self._clip(q))
        return np.asarray(pose.homogeneous, dtype=np.float64)


def get_piper_solver(ctx) -> PiperPinocchioSolver:
    solver = getattr(ctx, '_piper_pinocchio_solver', None)
    if solver is None:
        solver = PiperPinocchioSolver(ctx)
        ctx._piper_pinocchio_solver = solver
    return solver


def solve_arm_sequence(ctx, targets: list[PiperIkTarget], init_qpos: np.ndarray | None = None) -> np.ndarray:
    solver = get_piper_solver(ctx)
    q = None
    if init_qpos is not None:
        init_qpos = np.asarray(init_qpos, dtype=np.float64).reshape(-1)
        if init_qpos.size >= solver.nq:
            q = init_qpos[:solver.nq]
    out = np.zeros((len(targets), solver.nq), dtype=np.float64)
    for i, target in enumerate(targets):
        q = solver.solve(target, seed=q)
        out[i] = q
    return out
