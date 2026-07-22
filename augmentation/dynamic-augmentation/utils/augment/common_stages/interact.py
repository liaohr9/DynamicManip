"""Reusable interact-stage helpers.

Current interact abstraction is intentionally thin:
- semantic source is the source skill segment (currently `skill2`);
- runtime schedule is the source segment delta replayed from a new anchor;
- follow-end => interact-start is decided by upstream scheduling, not by a new state machine here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List

import numpy as np

from . import stage_runner
from utils.demo import trajectory_edit


@dataclass(frozen=True)
class InteractStageWindow:
    start: int
    end: int

    @property
    def length(self) -> int:
        return max(0, int(self.end) - int(self.start))


def build_interact_stage_window(stage_plan) -> InteractStageWindow:
    return InteractStageWindow(
        start=int(stage_plan.skill_2.start),
        end=int(stage_plan.skill_2.end),
    )


def build_source_interact_template(source_demo: dict, *, interact_window: InteractStageWindow, ee_slice: slice) -> np.ndarray:
    schedule = np.zeros((int(interact_window.length), 3), dtype=np.float32)
    for local_idx, frame_idx in enumerate(range(int(interact_window.start), int(interact_window.end))):
        schedule[int(local_idx)] = trajectory_edit.source_frame_xyz(source_demo, int(frame_idx), ee_slice)
    return schedule.astype(np.float32)


def build_target_offset_interact_schedule(source_interact_template: np.ndarray, *, anchor_xyz: np.ndarray) -> np.ndarray:
    source_template = np.asarray(source_interact_template, dtype=np.float32)
    if source_template.ndim != 2 or source_template.shape[1] < 3:
        raise ValueError(f'source_interact_template 必须是 (T,3+) 轨迹，当前 shape={source_template.shape}')
    if int(source_template.shape[0]) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    anchor = np.asarray(anchor_xyz, dtype=np.float32).reshape(3)
    template_xyz = np.asarray(source_template[:, :3], dtype=np.float32)
    template_delta = template_xyz - template_xyz[0:1]
    return (anchor[None, :] + template_delta).astype(np.float32)


def run_target_offset_interact_stage(
    *,
    source_demo: dict,
    interact_window: InteractStageWindow,
    current_frame: int,
    traj_end_poses: List[np.ndarray],
    traj_pcds: List[np.ndarray],
    ee_slice: slice,
    xyz_schedule: np.ndarray,
    scene_builder: Callable[[int, np.ndarray], np.ndarray],
    pointcloud_finalizer: Callable[[int, np.ndarray], np.ndarray] | None = None,
    stage_name: str = 'interact',
    progress_callback: Callable[[str], None] | None = None,
) -> int:
    return stage_runner.run_schedule_skill_stage(
        source_demo=source_demo,
        stage_window=interact_window,
        current_frame=current_frame,
        traj_end_poses=traj_end_poses,
        traj_pcds=traj_pcds,
        ee_slice=ee_slice,
        xyz_schedule=xyz_schedule,
        scene_builder=scene_builder,
        pointcloud_finalizer=pointcloud_finalizer,
        stage_name=stage_name,
        progress_callback=progress_callback,
    )


def apply_target_offset_interact_schedule(
    generated: np.ndarray,
    *,
    source_demo: dict,
    stage_plan,
    ee_slice: slice,
    anchor_xyz: np.ndarray,
) -> np.ndarray:
    """把 interact 阶段按 anchor 写入全长 EE schedule。"""
    updated = np.asarray(generated, dtype=np.float32).copy()
    interact_window = build_interact_stage_window(stage_plan)
    source_interact_template = build_source_interact_template(
        source_demo,
        interact_window=interact_window,
        ee_slice=ee_slice,
    )
    if int(interact_window.length) <= 0:
        return updated
    interact_schedule = build_target_offset_interact_schedule(
        source_interact_template,
        anchor_xyz=np.asarray(anchor_xyz, dtype=np.float32),
    )
    for local_step_idx, source_frame_idx in enumerate(range(int(interact_window.start), int(interact_window.end))):
        updated[int(source_frame_idx)] = np.asarray(interact_schedule[int(local_step_idx)], dtype=np.float32)
    return updated


__all__ = [
    'InteractStageWindow',
    'build_interact_stage_window',
    'build_source_interact_template',
    'build_target_offset_interact_schedule',
    'run_target_offset_interact_stage',
    'apply_target_offset_interact_schedule',
]
