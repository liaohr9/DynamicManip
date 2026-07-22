"""Shared stage runners for DynamicAug augmentation pipelines.

这里只放阶段级循环执行器：把 EE schedule 写成 end_pose/pointcloud 帧。
它不拥有 scene truth，也不解释任务语义；scene/object/robot contract 仍由对应
controller/entity/runtime 层负责。
"""

from __future__ import annotations

from typing import Callable, List, Tuple

import numpy as np

from utils.demo import trajectory_edit


def _emit_stage_progress(progress_callback, *, stage_name: str, completed: int, total: int):
    if progress_callback is None:
        return
    try:
        progress_callback(f"{stage_name} {int(completed)}/{int(total)}")
    except Exception:
        return


def run_motion_stage(
    *,
    source_demo: dict,
    stage_window,
    current_frame: int,
    traj_end_poses: List[np.ndarray],
    traj_pcds: List[np.ndarray],
    ee_slice: slice,
    xyz_builder: Callable[[int, int], np.ndarray],
    scene_builder: Callable[[int, np.ndarray], np.ndarray],
    pointcloud_finalizer: Callable[[int, np.ndarray], np.ndarray] | None = None,
    stage_name: str = 'motion',
    progress_callback: Callable[[str], None] | None = None,
) -> Tuple[int, np.ndarray]:
    """Run a motion stage frame-by-frame and append trajectory/scene outputs."""
    last_xyz = trajectory_edit.source_frame_xyz(source_demo, current_frame, ee_slice)

    total_steps = int(stage_window.length)
    _emit_stage_progress(progress_callback, stage_name=stage_name, completed=0, total=total_steps)

    for step_idx in range(total_steps):
        new_end_pose_xyz = xyz_builder(step_idx, current_frame)
        trajectory_edit.append_end_pose_frame(
            traj_end_poses,
            source_demo["end_pose"][current_frame],
            ee_slice,
            new_end_pose_xyz,
        )
        scene = scene_builder(current_frame, new_end_pose_xyz)
        traj_pcds.append(pointcloud_finalizer(current_frame, scene) if pointcloud_finalizer is not None else scene)
        last_xyz = new_end_pose_xyz
        current_frame += 1
        _emit_stage_progress(progress_callback, stage_name=stage_name, completed=step_idx + 1, total=total_steps)

    return current_frame, last_xyz


def run_offset_skill_stage(
    *,
    source_demo: dict,
    stage_window,
    current_frame: int,
    traj_end_poses: List[np.ndarray],
    traj_pcds: List[np.ndarray],
    ee_slice: slice,
    offset: np.ndarray,
    scene_builder: Callable[[int, np.ndarray], np.ndarray],
    pointcloud_finalizer: Callable[[int, np.ndarray], np.ndarray] | None = None,
    stage_name: str = 'skill',
    progress_callback: Callable[[str], None] | None = None,
) -> int:
    """Run a skill stage whose EE xyz is source xyz plus a constant offset."""
    total_steps = int(stage_window.end - current_frame)
    completed = 0
    _emit_stage_progress(progress_callback, stage_name=stage_name, completed=0, total=total_steps)

    while current_frame < stage_window.end:
        new_end_pose_xyz = trajectory_edit.offset_source_xyz(source_demo, current_frame, ee_slice, offset)
        trajectory_edit.append_end_pose_frame(
            traj_end_poses,
            source_demo["end_pose"][current_frame],
            ee_slice,
            new_end_pose_xyz,
        )
        scene = scene_builder(current_frame, new_end_pose_xyz)
        traj_pcds.append(pointcloud_finalizer(current_frame, scene) if pointcloud_finalizer is not None else scene)
        current_frame += 1
        completed += 1
        _emit_stage_progress(progress_callback, stage_name=stage_name, completed=completed, total=total_steps)

    return current_frame


def run_schedule_skill_stage(
    *,
    source_demo: dict,
    stage_window,
    current_frame: int,
    traj_end_poses: List[np.ndarray],
    traj_pcds: List[np.ndarray],
    ee_slice: slice,
    xyz_schedule: np.ndarray,
    scene_builder: Callable[[int, np.ndarray], np.ndarray],
    pointcloud_finalizer: Callable[[int, np.ndarray], np.ndarray] | None = None,
    stage_name: str = 'skill',
    progress_callback: Callable[[str], None] | None = None,
) -> int:
    """Run a skill stage whose EE xyz is given by a per-frame schedule."""
    total_steps = int(stage_window.end - current_frame)
    completed = 0
    _emit_stage_progress(progress_callback, stage_name=stage_name, completed=0, total=total_steps)

    while current_frame < stage_window.end:
        new_end_pose_xyz = np.asarray(xyz_schedule[int(current_frame)], dtype=np.float32)
        trajectory_edit.append_end_pose_frame(
            traj_end_poses,
            source_demo["end_pose"][current_frame],
            ee_slice,
            new_end_pose_xyz,
        )
        scene = scene_builder(current_frame, new_end_pose_xyz)
        traj_pcds.append(pointcloud_finalizer(current_frame, scene) if pointcloud_finalizer is not None else scene)
        current_frame += 1
        completed += 1
        _emit_stage_progress(progress_callback, stage_name=stage_name, completed=completed, total=total_steps)

    return current_frame


__all__ = [
    'run_motion_stage',
    'run_offset_skill_stage',
    'run_schedule_skill_stage',
]
