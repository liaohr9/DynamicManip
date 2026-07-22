"""Lightweight stage plan abstractions for DynamicAug augmentation.

这个模块是通用阶段 contract 的最小事实源：只描述 source demo 中各阶段窗口，
不承载 task-specific 语义、scene 装配或机器人/物体 runtime 细节。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

build_two_stage_plan = None  # replaced after build_multi_stage_plan is defined


@dataclass(frozen=True)
class StageWindow:
    name: str
    start: int
    end: int
    kind: str

    @property
    def length(self) -> int:
        return max(0, self.end - self.start)


@dataclass(frozen=True)
class StagePlan:
    motion_1: StageWindow
    skill_1: StageWindow
    motion_2: StageWindow | None = None
    skill_2: StageWindow | None = None
    motion_3: StageWindow | None = None
    semantic_stage_ranges: dict[str, Any] = field(default_factory=dict)
    grasp_attach_start: int | None = None
    recover_target_frame: int | None = None
    follow_source_range: tuple[int, int] | None = None


def build_one_stage_plan(skill_1_frame: int, total_frames: int) -> StagePlan:
    return StagePlan(
        motion_1=StageWindow(name='motion-1', start=0, end=int(skill_1_frame), kind='motion'),
        skill_1=StageWindow(name='skill-1', start=int(skill_1_frame), end=int(total_frames), kind='skill'),
    )


def build_multi_stage_plan(
    skill_1_frame: int,
    motion_2_frame: int,
    skill_2_frame: int,
    total_frames: int,
    motion_3_frame: int | None = None,
) -> StagePlan:
    skill_2_end = int(total_frames) if motion_3_frame is None else int(motion_3_frame)
    return StagePlan(
        motion_1=StageWindow(name='motion-1', start=0, end=int(skill_1_frame), kind='motion'),
        skill_1=StageWindow(name='skill-1', start=int(skill_1_frame), end=int(motion_2_frame), kind='skill'),
        motion_2=StageWindow(name='motion-2', start=int(motion_2_frame), end=int(skill_2_frame), kind='motion'),
        skill_2=StageWindow(name='skill-2', start=int(skill_2_frame), end=int(skill_2_end), kind='skill'),
        motion_3=None if motion_3_frame is None else StageWindow(name='motion-3', start=int(motion_3_frame), end=int(total_frames), kind='motion'),
    )


def build_annotated_four_stage_plan(
    *,
    grasp_start: int,
    grasp_end_inclusive: int,
    attach_start: int,
    interact_start: int,
    interact_end_inclusive: int,
    recover_target_frame: int,
    total_frames: int,
) -> StagePlan:
    """把新式 grasp/follow/interact/recover 标注映射到现有 StagePlan contract。

    follow 在新语义下没有 source frame 窗口；这里把 motion_2 设为 grasp 结束处的
    零长度锚点，只用于告诉动态 follow 从哪里接上，不代表旧 motion 源段。
    """
    grasp_start = int(grasp_start)
    grasp_end_exclusive = int(grasp_end_inclusive) + 1
    attach_start = int(attach_start)
    interact_start = int(interact_start)
    interact_end_exclusive = int(interact_end_inclusive) + 1
    recover_target_frame = int(recover_target_frame)
    total_frames = int(total_frames)
    return StagePlan(
        motion_1=StageWindow(name='grasp-pre-attach', start=grasp_start, end=attach_start, kind='grasp'),
        skill_1=StageWindow(name='grasp-attached', start=attach_start, end=grasp_end_exclusive, kind='grasp'),
        motion_2=StageWindow(name='follow-generated-anchor', start=grasp_end_exclusive, end=grasp_end_exclusive, kind='follow'),
        skill_2=StageWindow(name='interact-source', start=interact_start, end=interact_end_exclusive, kind='interact'),
        motion_3=StageWindow(name='recover-motion-plan', start=interact_end_exclusive, end=total_frames, kind='recover'),
        semantic_stage_ranges={
            'grasp': [grasp_start, int(grasp_end_inclusive)],
            'follow': None,
            'interact': [interact_start, int(interact_end_inclusive)],
            'recover': {'target_frame': recover_target_frame},
        },
        grasp_attach_start=attach_start,
        recover_target_frame=recover_target_frame,
        follow_source_range=None,
    )


build_two_stage_plan = build_multi_stage_plan


__all__ = [
    'StageWindow',
    'StagePlan',
    'build_one_stage_plan',
    'build_multi_stage_plan',
    'build_annotated_four_stage_plan',
    'build_two_stage_plan',
]
