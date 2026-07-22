"""Trajectory editing helpers shared by augmentation pipelines."""

from __future__ import annotations

from typing import List

import numpy as np


def append_end_pose_frame(traj_end_poses: List[np.ndarray], source_end_pose_frame: np.ndarray, ee_slice: slice, ee_xyz: np.ndarray) -> np.ndarray:
    """Copy a source end-pose frame, replace active EE xyz, and append it."""
    full_end_pose = source_end_pose_frame.copy()
    full_end_pose[ee_slice] = ee_xyz
    traj_end_poses.append(full_end_pose)
    return full_end_pose


def build_axis_then_xy_step_actions(start_pos: np.ndarray, end_pos: np.ndarray, num_steps: int, z_step_size: float = 0.015) -> List[np.ndarray]:
    """Reproduce the legacy one-stage non-linear interpolation schedule."""
    xy_stage_frame = int(num_steps)
    step_actions: List[np.ndarray] = []
    z_action = float(end_pos[2] - start_pos[2])
    xy_action = end_pos[:2] - start_pos[:2]

    if z_action != 0:
        z_action = np.sign(z_action) * round(np.abs(z_action), 3)
        z_step_num = int(np.abs(z_action) / z_step_size)
        for _ in range(z_step_num):
            step_actions.append(np.array([0, 0, np.sign(z_action) * z_step_size]))
            xy_stage_frame -= 1

    if xy_stage_frame > 0:
        action = xy_action / xy_stage_frame
        for _ in range(xy_stage_frame):
            step_actions.append(np.array([*action, 0]))

    return step_actions[::-1]


def interpolate_motion_xyz(start_pos: np.ndarray, end_pos: np.ndarray, step_idx: int, num_steps: int) -> np.ndarray:
    """Linear interpolation for the given step index."""
    ratio = (step_idx + 1) / num_steps
    return start_pos + (end_pos - start_pos) * ratio


def accumulate_step_actions(start_pos: np.ndarray, step_actions: List[np.ndarray], step_idx: int) -> np.ndarray:
    """Apply precomputed step actions up to step_idx."""
    return start_pos + np.sum(step_actions[: step_idx + 1], axis=0)


def source_frame_xyz(source_demo: dict, frame_idx: int, ee_slice: slice) -> np.ndarray:
    """Read EE xyz from a source demo frame."""
    return source_demo["end_pose"][frame_idx][ee_slice].copy()


def compute_trans_sofar(current_xyz: np.ndarray, source_demo: dict, frame_idx: int, ee_slice: slice) -> np.ndarray:
    """Compute EE offset relative to source trajectory for a frame."""
    return current_xyz - source_demo["end_pose"][frame_idx][ee_slice]


def compute_stage_offset(last_generated_xyz: np.ndarray, source_demo: dict, source_frame_idx: int, ee_slice: slice) -> np.ndarray:
    """Compute constant offset for subsequent skill stages."""
    return last_generated_xyz - source_demo["end_pose"][source_frame_idx][ee_slice]


def offset_source_xyz(source_demo: dict, frame_idx: int, ee_slice: slice, offset: np.ndarray) -> np.ndarray:
    """Shift a source EE xyz by a constant offset."""
    return source_demo["end_pose"][frame_idx][ee_slice].copy() + offset