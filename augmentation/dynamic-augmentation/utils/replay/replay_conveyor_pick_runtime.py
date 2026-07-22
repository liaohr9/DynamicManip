"""Replay conveyor-pick 阶段运行时计划。

这里承接 augment_two_stage.py 里原本内联的 replay attachment state 与
DynamicStagePlan 构造逻辑，避免 replay 分支继续让主链文件膨胀。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from utils.demo import dynamic_stage_runtime, dynamic_trajectory_edit


@dataclass(frozen=True)
class ReplayConveyorPickSemanticWindow:
    name: str
    start: int
    end: int
    kind: dynamic_stage_runtime.DynamicStageKind
    attachment_state: dynamic_trajectory_edit.AttachmentState


def build_replay_conveyor_pick_semantic_windows(
    *,
    total_frames: int,
    stage_frames: dict[str, tuple[int, int]],
    global_indices: dict[str, int],
) -> tuple[ReplayConveyorPickSemanticWindow, ...]:
    frame_count = int(total_frames)
    attach_idx = int(global_indices.get('attach', frame_count))
    release_idx = int(global_indices.get('release', frame_count))
    windows: list[ReplayConveyorPickSemanticWindow] = []

    def _add(name: str, start: int, end: int, kind: dynamic_stage_runtime.DynamicStageKind, attachment_state: dynamic_trajectory_edit.AttachmentState) -> None:
        if int(end) <= int(start):
            return
        windows.append(
            ReplayConveyorPickSemanticWindow(
                name=str(name),
                start=int(start),
                end=int(end),
                kind=kind,
                attachment_state=attachment_state,
            )
        )

    _add('recover1', *stage_frames['recover1'], dynamic_stage_runtime.DynamicStageKind.RECOVER, dynamic_trajectory_edit.AttachmentState.DETACHED)
    _add('follow1', *stage_frames['follow1'], dynamic_stage_runtime.DynamicStageKind.FOLLOW, dynamic_trajectory_edit.AttachmentState.DETACHED)
    interact1_start, interact1_end = stage_frames['interact1']
    _add('interact1_pre_attach', interact1_start, min(attach_idx, interact1_end), dynamic_stage_runtime.DynamicStageKind.COMMIT_HIT, dynamic_trajectory_edit.AttachmentState.DETACHED)
    _add('interact1_attached', max(attach_idx, interact1_start), interact1_end, dynamic_stage_runtime.DynamicStageKind.ATTACHED, dynamic_trajectory_edit.AttachmentState.ATTACHED)
    _add('recover2', *stage_frames['recover2'], dynamic_stage_runtime.DynamicStageKind.RECOVER, dynamic_trajectory_edit.AttachmentState.ATTACHED)
    interact2_start, interact2_end = stage_frames['interact2']
    _add('interact2_attached', interact2_start, min(release_idx, interact2_end), dynamic_stage_runtime.DynamicStageKind.ATTACHED, dynamic_trajectory_edit.AttachmentState.ATTACHED)
    _add('interact2_post_release', max(release_idx, interact2_start), interact2_end, dynamic_stage_runtime.DynamicStageKind.COMMIT_HIT, dynamic_trajectory_edit.AttachmentState.DETACHED)
    return tuple(windows)


@dataclass(frozen=True)
class ReplayConveyorPickRuntimePlan:
    attachment_state_schedule: dynamic_trajectory_edit.AttachmentStateSchedule | None
    dynamic_stage_plan: dynamic_stage_runtime.DynamicStagePlan | None


def _append_window(
    windows: list[dynamic_stage_runtime.DynamicStageWindow],
    *,
    name: str,
    start: int,
    end: int,
    kind: dynamic_stage_runtime.DynamicStageKind,
) -> None:
    if int(end) <= int(start):
        return
    windows.append(
        dynamic_stage_runtime.DynamicStageWindow(
            kind=kind,
            start_frame=int(start),
            end_frame=int(end) - 1,
            meta={'stage_name': str(name)},
        )
    )


def build_replay_conveyor_pick_runtime_plan(
    *,
    enabled: bool,
    source_demo_idx: int,
    task_entrypoint: str,
    total_frames: int,
    stage_frames: dict[str, tuple[int, int]] | None,
    global_indices: dict[str, int] | None,
) -> ReplayConveyorPickRuntimePlan:
    """构造 replay conveyor-pick 的 attachment 状态与阶段窗口。

    这个函数只处理纯运行时计划，不碰具体物体几何或 scene 拼装。
    """
    if not enabled or stage_frames is None or global_indices is None:
        return ReplayConveyorPickRuntimePlan(None, None)

    frame_count = int(total_frames)
    attach_idx = int(global_indices.get('attach', frame_count))
    release_idx = int(global_indices.get('release', frame_count))

    attachment_state_schedule = dynamic_trajectory_edit.AttachmentStateSchedule(
        states=tuple(
            dynamic_trajectory_edit.AttachmentState.ATTACHED
            if attach_idx <= frame_idx < release_idx
            else dynamic_trajectory_edit.AttachmentState.DETACHED
            for frame_idx in range(frame_count)
        ),
        meta={
            'source_demo_idx': int(source_demo_idx),
            'task_entrypoint': str(task_entrypoint),
            'dynamic_mode': 'replay_conveyor_pick',
            'stage_order': ['recover1', 'follow1', 'interact1', 'recover2', 'interact2'],
        },
    )

    semantic_windows = build_replay_conveyor_pick_semantic_windows(
        total_frames=frame_count,
        stage_frames=stage_frames,
        global_indices=global_indices,
    )
    windows: list[dynamic_stage_runtime.DynamicStageWindow] = []
    for semantic_window in semantic_windows:
        _append_window(
            windows,
            name=semantic_window.name,
            start=semantic_window.start,
            end=semantic_window.end,
            kind=semantic_window.kind,
        )

    dynamic_stage_plan = dynamic_stage_runtime.DynamicStagePlan(
        total_frames=frame_count,
        windows=tuple(windows),
        event_triggers=(
            dynamic_stage_runtime.EventTriggerRecord(name='attach_switch', frame_idx=int(attach_idx), payload={'stage': 'interact1'}),
            dynamic_stage_runtime.EventTriggerRecord(name='release_switch', frame_idx=int(release_idx), payload={'stage': 'interact2'}),
        ),
        meta={
            'dynamic_layout': 'replay_conveyor_pick',
            'stage_order': ['recover1', 'follow1', 'interact1', 'recover2', 'interact2'],
            'stage_frames': {str(k): [int(v[0]), int(v[1])] for k, v in dict(stage_frames).items()},
        },
    )
    return ReplayConveyorPickRuntimePlan(attachment_state_schedule, dynamic_stage_plan)


__all__ = [
    'ReplayConveyorPickRuntimePlan',
    'ReplayConveyorPickSemanticWindow',
    'build_replay_conveyor_pick_runtime_plan',
    'build_replay_conveyor_pick_semantic_windows',
]
