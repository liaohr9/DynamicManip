from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from utils.demo import joint_action_layout


@dataclass(frozen=True)
class ReplayConveyorPickGripperPlan:
    active_arm: str
    active_gripper_part: str
    schedule: np.ndarray
    source_frame_ref: np.ndarray
    frame_source: tuple[str, ...]
    meta: dict[str, Any]


def _clip_source_frame(source_frame: int, source_len: int) -> int:
    return int(np.clip(int(source_frame), 0, max(int(source_len) - 1, 0)))


def _source_value(source_schedule: np.ndarray, source_frame: int) -> float:
    source_len = int(source_schedule.shape[0])
    if source_len <= 0:
        raise ValueError('source gripper schedule 为空，无法构造 replay conveyor-pick gripper policy。')
    return float(source_schedule[_clip_source_frame(int(source_frame), source_len)])


def _stage_bounds(stage_frames: Mapping[str, Sequence[int]], name: str) -> tuple[int, int]:
    raw = stage_frames[str(name)]
    if len(raw) != 2:
        raise ValueError(f'stage_frames[{name!r}] 非法: {raw}')
    return int(raw[0]), int(raw[1])


def _fill_range(
    schedule: np.ndarray,
    source_frame_ref: np.ndarray,
    frame_source: list[str],
    start: int,
    end: int,
    *,
    value: float | None = None,
    source_frame: int | None = None,
    source_schedule: np.ndarray,
    source_frame_schedule: np.ndarray,
    rule: str,
) -> None:
    start_i = max(int(start), 0)
    end_i = min(int(end), int(schedule.shape[0]))
    if end_i <= start_i:
        return
    for frame_idx in range(start_i, end_i):
        if value is None:
            src = int(source_frame_schedule[frame_idx])
            val = _source_value(source_schedule, src)
        else:
            src = int(source_frame if source_frame is not None else source_frame_schedule[frame_idx])
            val = float(value)
        schedule[frame_idx] = float(val)
        source_frame_ref[frame_idx] = _clip_source_frame(src, int(source_schedule.shape[0]))
        frame_source[frame_idx] = str(rule)


def _summarize_window(name: str, start: int, end: int, rule: str, schedule: np.ndarray, source_frame_ref: np.ndarray) -> dict[str, Any]:
    start_i = max(int(start), 0)
    end_i = min(int(end), int(schedule.shape[0]))
    values = np.asarray(schedule[start_i:end_i], dtype=np.float32)
    refs = np.asarray(source_frame_ref[start_i:end_i], dtype=np.int32)
    if values.size == 0:
        return {
            'name': str(name),
            'start': int(start_i),
            'end': int(end_i),
            'rule': str(rule),
            'count': 0,
            'constant': True,
            'max_abs_delta': 0.0,
            'source_frame_first': None,
            'source_frame_last': None,
        }
    diffs = np.abs(np.diff(values)) if values.shape[0] > 1 else np.zeros((0,), dtype=np.float32)
    return {
        'name': str(name),
        'start': int(start_i),
        'end': int(end_i),
        'rule': str(rule),
        'count': int(values.shape[0]),
        'min': float(np.min(values)),
        'max': float(np.max(values)),
        'first': float(values[0]),
        'last': float(values[-1]),
        'constant': bool(float(np.max(diffs)) <= 1e-6 if diffs.size else True),
        'max_abs_delta': float(np.max(diffs)) if diffs.size else 0.0,
        'source_frame_first': int(refs[0]) if refs.size else None,
        'source_frame_last': int(refs[-1]) if refs.size else None,
    }


def _source_frame_from_params(params: Mapping[str, Any], key: str, fallback: int) -> int:
    value = dict(params or {}).get(str(key), None)
    if value is None:
        return int(fallback)
    return int(value)


def build_replay_conveyor_pick_gripper_plan(
    *,
    active_arm: str,
    source_joint_state_gripper_schedule: np.ndarray | None,
    source_frame_schedule: np.ndarray,
    stage_frames: Mapping[str, Sequence[int]],
    global_indices: Mapping[str, int],
    params: Mapping[str, Any] | None = None,
    strict: bool = False,
) -> ReplayConveyorPickGripperPlan | None:
    joint_state_schedule = None
    if source_joint_state_gripper_schedule is not None:
        candidate_joint_state_schedule = np.asarray(source_joint_state_gripper_schedule, dtype=np.float32).reshape(-1)
        if candidate_joint_state_schedule.shape[0] > 0:
            joint_state_schedule = candidate_joint_state_schedule
    if joint_state_schedule is None:
        if strict:
            raise ValueError('缺少 source_joint_state_gripper_schedule，无法构造 replay conveyor-pick gripper policy。')
        return None

    source_schedule = np.asarray(joint_state_schedule, dtype=np.float32).reshape(-1)
    semantic_schedule = np.asarray(joint_state_schedule, dtype=np.float32).reshape(-1)
    semantic_schedule_name = 'source_joint_state_gripper_schedule'
    source_map = np.asarray(source_frame_schedule, dtype=np.int32).reshape(-1)
    total_frames = int(source_map.shape[0])
    if total_frames <= 0:
        return ReplayConveyorPickGripperPlan(
            active_arm=joint_action_layout.normalize_active_arm(active_arm),
            active_gripper_part=joint_action_layout.active_gripper_part_name(active_arm),
            schedule=np.zeros((0,), dtype=np.float32),
            source_frame_ref=np.zeros((0,), dtype=np.int32),
            frame_source=(),
            meta={'policy_name': 'replay_conveyor_pick_semantic_gripper_policy', 'status': 'empty'},
        )
    if source_schedule.shape[0] <= 0:
        if strict:
            raise ValueError('source_joint_state_gripper_schedule 为空，无法构造 replay conveyor-pick gripper policy。')
        return None

    schedule = np.zeros((total_frames,), dtype=np.float32)
    source_frame_ref = np.zeros((total_frames,), dtype=np.int32)
    frame_source = ['unassigned'] * total_frames
    params_dict = dict(params or {})
    attach_idx = int(global_indices.get('attach', total_frames))
    release_idx = int(global_indices.get('release', total_frames))

    recover1_start, recover1_end = _stage_bounds(stage_frames, 'recover1')
    follow1_start, follow1_end = _stage_bounds(stage_frames, 'follow1')
    interact1_start, interact1_end = _stage_bounds(stage_frames, 'interact1')
    recover2_start, recover2_end = _stage_bounds(stage_frames, 'recover2')
    interact2_start, interact2_end = _stage_bounds(stage_frames, 'interact2')

    recover1_target_source = _source_frame_from_params(params_dict, 'recover1_target_source_frame', source_map[min(max(recover1_end - 1, 0), total_frames - 1)])
    recover2_target_source = _source_frame_from_params(params_dict, 'recover2_target_source_frame', source_map[min(max(recover2_end - 1, 0), total_frames - 1)])
    attach_source = _source_frame_from_params(params_dict, 'attach_source_frame', source_map[min(max(attach_idx, 0), total_frames - 1)])
    release_source = _source_frame_from_params(params_dict, 'release_source_frame', source_map[min(max(release_idx, 0), total_frames - 1)])

    recover1_value = _source_value(source_schedule, recover1_target_source)
    follow1_hold_source = _source_frame_from_params(params_dict, 'follow1_hold_source_frame', source_map[min(max(follow1_start, 0), total_frames - 1)])
    follow1_hold_value = _source_value(source_schedule, follow1_hold_source)
    attach_value = _source_value(semantic_schedule, attach_source)
    interact2_initial_value = _source_value(semantic_schedule, interact2_start)
    release_value = _source_value(semantic_schedule, release_source)
    interact1_pre_attach_rule = 'interact1_pre_attach_source_joint_state_replay'
    interact1_pre_attach_source_schedule = np.asarray(joint_state_schedule, dtype=np.float32)
    interact1_pre_attach_source_frame_schedule = np.arange(total_frames, dtype=np.int32)
    interact1_attached_rule = 'interact1_attached_source_joint_state_replay'
    interact1_attached_source_schedule = np.asarray(joint_state_schedule, dtype=np.float32)
    interact1_attached_source_frame_schedule = np.arange(total_frames, dtype=np.int32)
    interact2_rule = 'interact2_source_joint_state_replay'
    interact2_source_schedule = np.asarray(joint_state_schedule, dtype=np.float32)
    interact2_source_frame_schedule = np.arange(total_frames, dtype=np.int32)

    _fill_range(schedule, source_frame_ref, frame_source, recover1_start, recover1_end, value=recover1_value, source_frame=recover1_target_source, source_schedule=source_schedule, source_frame_schedule=source_map, rule='recover1_hold_target_frame')
    _fill_range(schedule, source_frame_ref, frame_source, follow1_start, follow1_end, value=follow1_hold_value, source_frame=follow1_hold_source, source_schedule=source_schedule, source_frame_schedule=source_map, rule='follow1_hold_start_open')
    _fill_range(schedule, source_frame_ref, frame_source, interact1_start, min(attach_idx, interact1_end), source_schedule=interact1_pre_attach_source_schedule, source_frame_schedule=interact1_pre_attach_source_frame_schedule, rule=interact1_pre_attach_rule)
    _fill_range(schedule, source_frame_ref, frame_source, max(attach_idx, interact1_start), interact1_end, source_schedule=interact1_attached_source_schedule, source_frame_schedule=interact1_attached_source_frame_schedule, rule=interact1_attached_rule)
    _fill_range(schedule, source_frame_ref, frame_source, recover2_start, recover2_end, value=interact2_initial_value, source_frame=interact2_start, source_schedule=source_schedule, source_frame_schedule=source_map, rule='recover2_hold_interact2_initial')
    # interact2 整段改为逐帧重播 source joint_state/source gripper 语义，
    # 不再在 release 前后强行切成两个常值平台，也不再额外拆 recover3 尾段。
    _fill_range(schedule, source_frame_ref, frame_source, interact2_start, interact2_end, source_schedule=interact2_source_schedule, source_frame_schedule=interact2_source_frame_schedule, rule=interact2_rule)

    for frame_idx, rule in enumerate(frame_source):
        if rule == 'unassigned':
            src = int(source_map[frame_idx])
            schedule[frame_idx] = _source_value(source_schedule, src)
            source_frame_ref[frame_idx] = _clip_source_frame(src, int(source_schedule.shape[0]))
            frame_source[frame_idx] = 'fallback_source_replay'

    summaries = [
        _summarize_window('recover1', recover1_start, recover1_end, 'recover1_hold_target_frame', schedule, source_frame_ref),
        _summarize_window('follow1', follow1_start, follow1_end, 'follow1_hold_start_open', schedule, source_frame_ref),
        _summarize_window('interact1_pre_attach', interact1_start, min(attach_idx, interact1_end), interact1_pre_attach_rule, schedule, source_frame_ref),
        _summarize_window('interact1_attached', max(attach_idx, interact1_start), interact1_end, interact1_attached_rule, schedule, source_frame_ref),
        _summarize_window('recover2', recover2_start, recover2_end, 'recover2_hold_interact2_initial', schedule, source_frame_ref),
        _summarize_window('interact2', interact2_start, interact2_end, interact2_rule, schedule, source_frame_ref),
    ]
    summary_by_name = {item['name']: item for item in summaries}
    active_arm_norm = joint_action_layout.normalize_active_arm(active_arm)
    meta = {
        'policy_name': 'replay_conveyor_pick_semantic_gripper_policy',
        'status': 'enabled',
        'active_arm': active_arm_norm,
        'active_gripper_part': joint_action_layout.active_gripper_part_name(active_arm_norm),
        'source_schedule_length': int(source_schedule.shape[0]),
        'source_joint_state_schedule_length': None if joint_state_schedule is None else int(joint_state_schedule.shape[0]),
        'semantic_schedule_for_attached_stages': str(semantic_schedule_name),
        'output_frame_count': int(total_frames),
        'event_frames': {
            'attach': int(attach_idx),
            'release': int(release_idx),
        },
        'event_source_frames': {
            'recover1_target': _clip_source_frame(recover1_target_source, int(source_schedule.shape[0])),
            'follow1_hold': _clip_source_frame(follow1_hold_source, int(source_schedule.shape[0])),
            'recover2_target': _clip_source_frame(recover2_target_source, int(source_schedule.shape[0])),
            'attach': _clip_source_frame(attach_source, int(source_schedule.shape[0])),
            'release': _clip_source_frame(release_source, int(source_schedule.shape[0])),
        },
        'event_values': {
            'recover1': float(recover1_value),
            'follow1_hold': float(follow1_hold_value),
            'attach': float(attach_value),
            'interact2_initial': float(interact2_initial_value),
            'release': float(release_value),
        },
        'stage_summaries': summaries,
        'validation': {
            'recover1_constant': bool(summary_by_name['recover1'].get('constant', True)),
            'recover1_max_abs_delta': float(summary_by_name['recover1'].get('max_abs_delta', 0.0)),
            'follow1_constant_open': bool(summary_by_name['follow1'].get('constant', True)),
            'follow1_max_abs_delta': float(summary_by_name['follow1'].get('max_abs_delta', 0.0)),
            'attached_constant_before_release': bool(summary_by_name['interact1_attached'].get('constant', True) and summary_by_name['recover2'].get('constant', True)),
            'interact2_replayed_from_source': bool(True),
            'interact2_constant': bool(summary_by_name['interact2'].get('constant', True)),
        },
    }
    return ReplayConveyorPickGripperPlan(
        active_arm=active_arm_norm,
        active_gripper_part=joint_action_layout.active_gripper_part_name(active_arm_norm),
        schedule=schedule.astype(np.float32),
        source_frame_ref=source_frame_ref.astype(np.int32),
        frame_source=tuple(str(v) for v in frame_source),
        meta=meta,
    )


def apply_gripper_plan_to_joint_action_parts(parts: Mapping[str, Any], plan: ReplayConveyorPickGripperPlan | None) -> dict[str, np.ndarray]:
    if plan is None:
        return {str(k): np.asarray(v, dtype=np.float32) for k, v in dict(parts).items()}
    return joint_action_layout.replace_active_gripper_schedule_in_parts(parts, plan.active_arm, plan.schedule)


def apply_gripper_plan_to_joint_action_vector(vector: np.ndarray, plan: ReplayConveyorPickGripperPlan | None) -> np.ndarray:
    if plan is None:
        return np.asarray(vector, dtype=np.float32)
    return joint_action_layout.replace_active_gripper_schedule_in_vector(vector, plan.active_arm, plan.schedule)
