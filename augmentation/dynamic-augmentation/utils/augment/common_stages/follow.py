"""Common follow-stage wrapper for augment pipelines.

This stage currently reuses the dynamic trajectory editing helpers as the
stable follow backbone until the dedicated follow stage module is fully split.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from utils.demo import dynamic_trajectory_edit, trajectory_edit

FollowEditSpec = dynamic_trajectory_edit.FollowEditSpec
AttachmentState = dynamic_trajectory_edit.AttachmentState
AttachmentStateSchedule = dynamic_trajectory_edit.AttachmentStateSchedule
DynamicTrajectoryEditResult = dynamic_trajectory_edit.DynamicTrajectoryEditResult
follow = dynamic_trajectory_edit.follow
apply_follow_edit_to_generated_ee_schedule = dynamic_trajectory_edit.apply_follow_edit_to_generated_ee_schedule
build_attachment_state_schedule = dynamic_trajectory_edit.build_attachment_state_schedule
follow_with_meta = dynamic_trajectory_edit._follow_branch_with_meta


def build_known_target_tracking_spec(
    *,
    per_frame_step_xy: float,
    source: str = "common_follow_stage",
) -> FollowEditSpec:
    """构造 motion2 已知目标跟踪用的 follow 参数。

    motion2 只是把 EE 追到已知 target schedule，不应在任务主链里重复展开一整套
    FollowEditSpec 字段；这里把阶段参数集中到 follow 模块中。
    """
    step_xy = float(per_frame_step_xy)
    return FollowEditSpec(
        reaction_delay=0,
        follow_stride=1,
        follow_speed=step_xy,
        align_threshold_xy=step_xy,
        descent_step=0.0,
        recover_step=0.0,
        retry_budget=0,
        max_step_xy=step_xy,
        deadband_xy=0.0,
        near_step_xy=step_xy,
        damping_near=0.0,
        speed_match_min=1.0,
        speed_match_max=1.0,
        control_horizon=1.0,
        accel_rate=0.0,
        post_stop_speed_floor=step_xy,
        motion_speed_epsilon=0.0,
        near_smooth_range_xy=step_xy,
        output_smooth_alpha=0.0,
        stop_output_smooth_alpha=0.0,
        output_max_delta_xy=step_xy,
        meta={
            'source': str(source),
            'stage': 'motion2',
            'mode': 'known_target_tracking',
        },
    )


def run_known_target_motion2_stage(
    generated: np.ndarray,
    *,
    source_demo: dict[str, Any],
    stage_plan,
    ee_slice: slice,
    target_translation_schedule: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """执行 motion2 已知目标 follow 段。

    返回更新后的 generated schedule 与 motion2 末端位置。该函数只负责 follow 阶段，
    不处理 interact/recover，避免 common stage 重新长成大编排器。
    """
    updated = np.asarray(generated, dtype=np.float32).copy()
    if stage_plan.motion_2 is None or int(stage_plan.motion_2.length) <= 0:
        anchor_idx = max(int(stage_plan.skill_1.end) - 1, 0)
        return updated, np.asarray(updated[anchor_idx], dtype=np.float32)

    start_end_pose = np.asarray(updated[int(stage_plan.skill_1.end) - 1], dtype=np.float32)
    target_translation_schedule = np.asarray(target_translation_schedule, dtype=np.float32)
    motion2_target_schedule = np.asarray([
        trajectory_edit.source_frame_xyz(source_demo, int(source_frame_idx), ee_slice)
        + np.asarray(target_translation_schedule[int(source_frame_idx)], dtype=np.float32)
        for source_frame_idx in range(int(stage_plan.motion_2.start), int(stage_plan.motion_2.end))
    ], dtype=np.float32)
    total_step_xy = float(np.linalg.norm(
        np.asarray(motion2_target_schedule[-1, :2], dtype=np.float32) - np.asarray(start_end_pose[:2], dtype=np.float32)
    ))
    nominal_step_xy = max(total_step_xy / max(int(stage_plan.motion_2.length), 1), 1e-4)
    per_frame_step_xy = nominal_step_xy
    if int(motion2_target_schedule.shape[0]) > 1:
        per_frame_step_xy = max(
            per_frame_step_xy,
            float(np.max(np.linalg.norm(np.diff(motion2_target_schedule[:, :2], axis=0), axis=1))),
        )

    motion2_schedule = follow(
        motion2_target_schedule,
        motion2_target_schedule,
        follow_spec=build_known_target_tracking_spec(per_frame_step_xy=per_frame_step_xy),
        follow_frame_range=(0, int(motion2_target_schedule.shape[0]) - 1),
        anchor_xyz=start_end_pose,
    )
    last_motion2_xyz = np.asarray(start_end_pose, dtype=np.float32)
    for local_step_idx, source_frame_idx in enumerate(range(int(stage_plan.motion_2.start), int(stage_plan.motion_2.end))):
        updated[int(source_frame_idx)] = np.asarray(motion2_schedule[int(local_step_idx)], dtype=np.float32)
        last_motion2_xyz = np.asarray(motion2_schedule[int(local_step_idx)], dtype=np.float32)
    return updated, last_motion2_xyz


def build_default_four_stage_ee_schedule(
    *,
    frame_count: int,
    grasp_schedule_writer: Callable[[np.ndarray], np.ndarray],
    motion2_schedule_builder: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
    interact_schedule_writer: Callable[[np.ndarray, np.ndarray], np.ndarray],
    recover_schedule_writer: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """构造默认 grasp->follow->interact->recover 四阶段 EE schedule。

    这个 helper 故意只编排 EE 轨迹阶段顺序，不碰 scene/runtime 语义；让默认四阶段
    主编排离开 augment_two_stage.py，但仍落在通用阶段子目录中。
    """
    generated = np.zeros((int(frame_count), 3), dtype=np.float32)
    generated = np.asarray(grasp_schedule_writer(generated), dtype=np.float32)
    generated, last_motion2_xyz = motion2_schedule_builder(np.asarray(generated, dtype=np.float32))
    generated = np.asarray(interact_schedule_writer(np.asarray(generated, dtype=np.float32), np.asarray(last_motion2_xyz, dtype=np.float32)), dtype=np.float32)
    generated = np.asarray(recover_schedule_writer(np.asarray(generated, dtype=np.float32)), dtype=np.float32)
    return np.asarray(generated, dtype=np.float32)


__all__ = [
    "FollowEditSpec",
    "AttachmentState",
    "AttachmentStateSchedule",
    "DynamicTrajectoryEditResult",
    "follow",
    "apply_follow_edit_to_generated_ee_schedule",
    "build_attachment_state_schedule",
    "follow_with_meta",
    "build_known_target_tracking_spec",
    "run_known_target_motion2_stage",
    "build_default_four_stage_ee_schedule",
]
