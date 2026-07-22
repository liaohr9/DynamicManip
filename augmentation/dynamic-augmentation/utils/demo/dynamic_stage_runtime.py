"""Dynamic stage plan helpers for follow / commit / hover / recover event windows."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Sequence

from .dynamic_trajectory_edit import AttachmentStateSchedule


class DynamicStageKind(str, Enum):
    IDLE = 'idle'
    FOLLOW = 'follow'
    HOVER = 'hover'
    COMMIT_HIT = 'commit_hit'
    ATTACHED = 'attached'
    RECOVER = 'recover'
    RETRY = 'retry'


@dataclass(frozen=True)
class DynamicStageWindow:
    kind: DynamicStageKind
    start_frame: int
    end_frame: int
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def frame_range(self) -> tuple[int, int]:
        return int(self.start_frame), int(self.end_frame)


@dataclass(frozen=True)
class EventTriggerRecord:
    name: str
    frame_idx: int
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DynamicStagePlan:
    total_frames: int
    windows: tuple[DynamicStageWindow, ...]
    event_triggers: tuple[EventTriggerRecord, ...] = ()
    meta: dict[str, Any] = field(default_factory=dict)

    def stage_kind_for_frame(self, frame_idx: int) -> DynamicStageKind:
        frame = int(frame_idx)
        for window in self.windows:
            if int(window.start_frame) <= frame <= int(window.end_frame):
                return window.kind
        return DynamicStageKind.IDLE

    def frame_kind_series(self) -> list[str]:
        return [self.stage_kind_for_frame(frame_idx).value for frame_idx in range(max(int(self.total_frames), 0))]

    def summary(self) -> dict[str, Any]:
        counts: dict[str, int] = {}
        for kind in self.frame_kind_series():
            counts[kind] = counts.get(kind, 0) + 1
        return {
            'total_frames': int(self.total_frames),
            'dynamic_stage_kinds': [window.kind.value for window in self.windows],
            'dynamic_stage_windows': [
                {
                    'kind': window.kind.value,
                    'frame_range': [int(window.start_frame), int(window.end_frame)],
                    'meta': dict(window.meta),
                }
                for window in self.windows
            ],
            'dynamic_event_triggers': [
                {
                    'name': str(record.name),
                    'frame_idx': int(record.frame_idx),
                    'payload': dict(record.payload),
                }
                for record in self.event_triggers
            ],
            'counts': counts,
            'meta': dict(self.meta),
        }

    def debug_series(self) -> dict[str, Any]:
        return {
            'visualization_group': 'dynamic_debug',
            'suggested_subdir': 'dynamic_debug/stage_runtime',
            'frame_stage_kind': self.frame_kind_series(),
            'summary': self.summary(),
        }


def _normalize_frame_range(frame_range: Sequence[int] | None) -> tuple[int, int] | None:
    if frame_range is None:
        return None
    if len(frame_range) != 2:
        raise ValueError(f'frame_range 需要长度为 2，当前={frame_range}')
    start = int(frame_range[0])
    end = int(frame_range[1])
    if end < start:
        raise ValueError(f'非法 frame_range: {frame_range}')
    return start, end


def _apply_range(frame_kinds: list[DynamicStageKind], frame_range: tuple[int, int] | None, kind: DynamicStageKind):
    if frame_range is None or len(frame_kinds) == 0:
        return
    start, end = frame_range
    start = max(start, 0)
    end = min(end, len(frame_kinds) - 1)
    for idx in range(start, end + 1):
        frame_kinds[idx] = kind


def _compress_windows(frame_kinds: Sequence[DynamicStageKind]) -> tuple[DynamicStageWindow, ...]:
    if len(frame_kinds) == 0:
        return ()
    windows: list[DynamicStageWindow] = []
    start = 0
    current = frame_kinds[0]
    for idx in range(1, len(frame_kinds)):
        if frame_kinds[idx] == current:
            continue
        windows.append(DynamicStageWindow(kind=current, start_frame=start, end_frame=idx - 1))
        start = idx
        current = frame_kinds[idx]
    windows.append(DynamicStageWindow(kind=current, start_frame=start, end_frame=len(frame_kinds) - 1))
    return tuple(windows)


def resolve_commit_stage(commit_frame_range: Sequence[int] | None) -> DynamicStageWindow | None:
    frame_range = _normalize_frame_range(commit_frame_range)
    if frame_range is None:
        return None
    return DynamicStageWindow(kind=DynamicStageKind.COMMIT_HIT, start_frame=frame_range[0], end_frame=frame_range[1])


def resolve_recover_stage(recover_frame_range: Sequence[int] | None) -> DynamicStageWindow | None:
    frame_range = _normalize_frame_range(recover_frame_range)
    if frame_range is None:
        return None
    return DynamicStageWindow(kind=DynamicStageKind.RECOVER, start_frame=frame_range[0], end_frame=frame_range[1])


def build_dynamic_stage_plan(
    *,
    total_frames: int,
    attachment_state_schedule: AttachmentStateSchedule | None = None,
    follow_frame_range: Sequence[int] | None = None,
    hover_frame_range: Sequence[int] | None = None,
    hover_frame_ranges: Sequence[Sequence[int]] | None = None,
    commit_frame_range: Sequence[int] | None = None,
    recover_frame_range: Sequence[int] | None = None,
    retry_frame_ranges: Sequence[Sequence[int]] | None = None,
    event_triggers: Sequence[EventTriggerRecord] | None = None,
    meta: Mapping[str, Any] | None = None,
) -> DynamicStagePlan:
    num_frames = max(int(total_frames), 0)
    frame_kinds = [DynamicStageKind.IDLE for _ in range(num_frames)]
    if num_frames > 0:
        default_follow = _normalize_frame_range(follow_frame_range) or (0, num_frames - 1)
        _apply_range(frame_kinds, default_follow, DynamicStageKind.FOLLOW)
    _apply_range(frame_kinds, _normalize_frame_range(hover_frame_range), DynamicStageKind.HOVER)
    for extra_hover_range in hover_frame_ranges or ():
        _apply_range(frame_kinds, _normalize_frame_range(extra_hover_range), DynamicStageKind.HOVER)
    _apply_range(frame_kinds, _normalize_frame_range(commit_frame_range), DynamicStageKind.COMMIT_HIT)
    _apply_range(frame_kinds, _normalize_frame_range(recover_frame_range), DynamicStageKind.RECOVER)
    for retry_range in retry_frame_ranges or ():
        _apply_range(frame_kinds, _normalize_frame_range(retry_range), DynamicStageKind.RETRY)

    if attachment_state_schedule is not None:
        for idx in range(min(num_frames, len(attachment_state_schedule.states))):
            state = attachment_state_schedule.states[idx]
            if state.value == 'attached':
                frame_kinds[idx] = DynamicStageKind.ATTACHED
            elif state.value == 'recover':
                frame_kinds[idx] = DynamicStageKind.RECOVER
            elif state.value == 'commit':
                frame_kinds[idx] = DynamicStageKind.COMMIT_HIT
            elif state.value == 'hover' and frame_kinds[idx] == DynamicStageKind.IDLE:
                frame_kinds[idx] = DynamicStageKind.HOVER

    windows = _compress_windows(frame_kinds)
    return DynamicStagePlan(
        total_frames=num_frames,
        windows=windows,
        event_triggers=tuple(event_triggers or ()),
        meta=dict(meta or {}),
    )


def stage_kind_for_frame(plan: DynamicStagePlan, frame_idx: int) -> DynamicStageKind:
    return plan.stage_kind_for_frame(frame_idx)


__all__ = [
    'DynamicStageKind',
    'DynamicStagePlan',
    'DynamicStageWindow',
    'EventTriggerRecord',
    'build_dynamic_stage_plan',
    'resolve_commit_stage',
    'resolve_recover_stage',
    'stage_kind_for_frame',
]