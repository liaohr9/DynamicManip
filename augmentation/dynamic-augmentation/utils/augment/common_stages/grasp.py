"""Reusable grasp-stage helpers.

Current grasp abstraction is intentionally minimal:
- frame window is source-driven;
- EE xyz is replayed from the source segment;
- stage output is produced frame-by-frame in the current scene builder.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Tuple

import numpy as np

from utils.demo import trajectory_edit


@dataclass(frozen=True)
class GraspStageWindow:
    start: int
    end: int
    attach_start: int

    @property
    def length(self) -> int:
        return max(0, int(self.end) - int(self.start))

    def substage_name_for_frame(self, frame_idx: int) -> str:
        return 'motion1' if int(frame_idx) < int(self.attach_start) else 'skill1'


def build_grasp_stage_window(stage_plan) -> GraspStageWindow:
    return GraspStageWindow(
        start=int(stage_plan.motion_1.start),
        end=int(stage_plan.skill_1.end),
        attach_start=int(stage_plan.skill_1.start),
    )


def build_source_driven_grasp_schedule(source_demo: dict, *, grasp_window: GraspStageWindow, ee_slice: slice) -> np.ndarray:
    schedule = np.zeros((int(grasp_window.length), 3), dtype=np.float32)
    for local_idx, frame_idx in enumerate(range(int(grasp_window.start), int(grasp_window.end))):
        schedule[int(local_idx)] = trajectory_edit.source_frame_xyz(source_demo, int(frame_idx), ee_slice)
    return schedule.astype(np.float32)


def run_source_driven_grasp_stage(
    *,
    source_demo: dict,
    grasp_window: GraspStageWindow,
    current_frame: int,
    traj_end_poses: List[np.ndarray],
    traj_pcds: List[np.ndarray],
    ee_slice: slice,
    xyz_schedule: np.ndarray,
    scene_builder: Callable[[int, np.ndarray], np.ndarray],
    pointcloud_finalizer: Callable[[int, np.ndarray], np.ndarray] | None = None,
    stage_name: str = 'grasp',
    progress_callback: Callable[[str], None] | None = None,
) -> Tuple[int, np.ndarray]:
    total_steps = int(grasp_window.length)
    if progress_callback is not None:
        try:
            progress_callback(f"{stage_name} 0/{int(total_steps)}")
        except Exception:
            pass

    last_xyz = trajectory_edit.source_frame_xyz(source_demo, current_frame, ee_slice)
    for local_idx in range(total_steps):
        frame_idx = int(current_frame)
        new_end_pose_xyz = np.asarray(xyz_schedule[int(local_idx)], dtype=np.float32)
        trajectory_edit.append_end_pose_frame(
            traj_end_poses,
            source_demo['end_pose'][frame_idx],
            ee_slice,
            new_end_pose_xyz,
        )
        scene = scene_builder(frame_idx, new_end_pose_xyz)
        traj_pcds.append(pointcloud_finalizer(frame_idx, scene) if pointcloud_finalizer is not None else scene)
        last_xyz = new_end_pose_xyz
        current_frame += 1
        if progress_callback is not None:
            try:
                progress_callback(f"{stage_name} {int(local_idx + 1)}/{int(total_steps)}")
            except Exception:
                pass

    return current_frame, np.asarray(last_xyz, dtype=np.float32)


def apply_source_driven_grasp_schedule(generated: np.ndarray, *, stage_plan, source_demo: dict, ee_slice: slice) -> np.ndarray:
    """把 grasp 阶段写入全长 EE schedule。

    主链只需要知道“执行 grasp 阶段”，具体窗口与 source-driven schedule 写入规则
    收在 grasp 模块内，避免任务层继续手写阶段循环。
    """
    updated = np.asarray(generated, dtype=np.float32).copy()
    grasp_window = build_grasp_stage_window(stage_plan)
    grasp_schedule = build_source_driven_grasp_schedule(
        source_demo,
        grasp_window=grasp_window,
        ee_slice=ee_slice,
    )
    for local_step_idx, source_frame_idx in enumerate(range(int(grasp_window.start), int(grasp_window.end))):
        updated[int(source_frame_idx)] = np.asarray(grasp_schedule[int(local_step_idx)], dtype=np.float32)
    return updated


__all__ = [
    'GraspStageWindow',
    'build_grasp_stage_window',
    'build_source_driven_grasp_schedule',
    'run_source_driven_grasp_stage',
    'apply_source_driven_grasp_schedule',
]
