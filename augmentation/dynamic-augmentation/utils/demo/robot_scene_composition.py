from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np

from . import scene_edit


def _normalize_arm_side(arm: str | None) -> str | None:
    resolved = str(arm or '').strip().lower()
    return None if resolved == '' else resolved


@dataclass(frozen=True)
class DualArmSceneResolution:
    active_scene: np.ndarray | None
    inactive_scene: np.ndarray | None
    ordered_robot_scenes: list[np.ndarray | None]
    ordered_articulated_inputs: list[scene_edit.ArticulatedGeometryStateObservationInput]
    arm_slots: list[dict[str, Any]]
    active_input_count: int
    inactive_input_count: int


def resolve_dual_arm_scene_resolution(
    *,
    scene_controller_runtime,
    robot_scene_runtime_bundle,
    resolved_active_arm: str,
    teleoperator_arm_order: Sequence[str],
    teleoperator_arm_name_resolver: Callable[[str | None], str | None],
    frame_idx: int,
    reference: np.ndarray,
    route2_output_contract_enabled: bool,
) -> DualArmSceneResolution:
    """统一组装 active/inactive 双臂在 scene 与 route2 中的输入。

    这里显式只读 controller 中已经注册并可见的 robot requests，避免 active arm
    继续走 mainline 外部直连、inactive arm 走 frozen request 的不对称路径。
    """
    all_frame_states, all_articulated_inputs, all_arm_slots = scene_controller_runtime.resolved_robot_scene_inputs(
        frame_idx=int(frame_idx),
        frozen_only=False,
    )
    active_side = _normalize_arm_side(
        robot_scene_runtime_bundle.active_arm_side(fallback=str(resolved_active_arm))
    )
    inactive_side = _normalize_arm_side(robot_scene_runtime_bundle.inactive_arm_side())

    frame_states_by_side: dict[str, list[Any]] = {}
    inputs_by_side: dict[str, list[scene_edit.ArticulatedGeometryStateObservationInput]] = {}
    slot_by_side: dict[str, dict[str, Any]] = {}
    input_offset = 0
    frame_offset = 0
    for slot in all_arm_slots:
        side_key = _normalize_arm_side(str(slot.get('arm', '') or ''))
        input_count = int(slot.get('frame_state_count', 0) or 0)
        if side_key is None:
            input_offset += input_count
            frame_offset += input_count
            continue
        frame_states_by_side[side_key] = list(all_frame_states[frame_offset:frame_offset + input_count])
        inputs_by_side[side_key] = list(all_articulated_inputs[input_offset:input_offset + input_count])
        slot_by_side[side_key] = dict(slot)
        input_offset += input_count
        frame_offset += input_count

    active_frame_states = list(frame_states_by_side.get(str(active_side), ())) if active_side is not None else []
    inactive_frame_states = list(frame_states_by_side.get(str(inactive_side), ())) if inactive_side is not None else []
    active_inputs = list(inputs_by_side.get(str(active_side), ())) if active_side is not None else []
    inactive_inputs = list(inputs_by_side.get(str(inactive_side), ())) if inactive_side is not None else []

    active_scene = None
    if active_frame_states and (not route2_output_contract_enabled):
        active_scene = scene_edit.concat_articulated_role_frame_states(active_frame_states, reference=reference)
    inactive_scene = None
    if inactive_frame_states and (not route2_output_contract_enabled):
        inactive_scene = scene_edit.concat_articulated_role_frame_states(inactive_frame_states, reference=reference)

    scene_by_side: dict[str, np.ndarray | None] = {}
    if active_scene is not None and active_side is not None:
        scene_by_side[str(active_side)] = active_scene
    if inactive_scene is not None and inactive_side is not None:
        scene_by_side[str(inactive_side)] = inactive_scene
    ordered_robot_scenes = [scene_by_side.get(str(side)) for side in teleoperator_arm_order]

    ordered_articulated_inputs: list[scene_edit.ArticulatedGeometryStateObservationInput] = []
    arm_slots: list[dict[str, Any]] = []
    for side in teleoperator_arm_order:
        side_key = str(side)
        side_inputs = list(inputs_by_side.get(side_key, ()))
        slot = dict(slot_by_side.get(side_key, {}) or {})
        runtime_enabled = bool(slot.get('runtime_enabled', False))
        arm_slots.append({
            'arm': side_key,
            'arm_label': teleoperator_arm_name_resolver(side_key),
            'frame_state_count': int(len(side_inputs)),
            'robot_id': slot.get('robot_id', None),
            'runtime_enabled': runtime_enabled,
            'frozen': bool(slot.get('frozen', False)),
        })
        ordered_articulated_inputs.extend(side_inputs)

    return DualArmSceneResolution(
        active_scene=active_scene,
        inactive_scene=inactive_scene,
        ordered_robot_scenes=ordered_robot_scenes,
        ordered_articulated_inputs=ordered_articulated_inputs,
        arm_slots=arm_slots,
        active_input_count=int(len(active_inputs)),
        inactive_input_count=int(len(inactive_inputs)),
    )


__all__ = [
    'DualArmSceneResolution',
    'resolve_dual_arm_scene_resolution',
]
