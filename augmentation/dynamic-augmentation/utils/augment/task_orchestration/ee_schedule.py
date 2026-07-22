"""Two-stage EE schedule builders.

该模块只负责按 two-stage 阶段规则生成 EE xyz schedule，不绑定 robot、不写 scene。
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from utils.augment.common_stages import follow as common_follow_stage, grasp as common_grasp_stage, interact as common_interact_stage, recover as common_recover_stage


def build_generated_ee_xyz_schedule(
    *,
    frame_count: int,
    source_demo: dict[str, Any],
    stage_plan: Any,
    ee_slice: slice,
    robot_static_target_translation: np.ndarray,
    plan_initial_dynamic_target_motion: Callable[[], dict[str, Any] | None],
    active_ee_rpy_schedule: np.ndarray,
    compose_generated_endpose_seed_row: Callable[[int, np.ndarray], np.ndarray],
    ctx,
    resolved_active_arm: str,
    profiler=None,
) -> np.ndarray:
    def _grasp_schedule_writer(generated: np.ndarray) -> np.ndarray:
        return common_grasp_stage.apply_source_driven_grasp_schedule(
            generated,
            source_demo=source_demo,
            stage_plan=stage_plan,
            ee_slice=ee_slice,
        )

    def _motion2_schedule_builder(generated: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        motion2_target_translation_schedule = np.repeat(
            np.asarray(robot_static_target_translation, dtype=np.float32)[None, :],
            int(frame_count),
            axis=0,
        )
        initial_dynamic_target_plan = plan_initial_dynamic_target_motion()
        if initial_dynamic_target_plan is not None:
            motion2_target_translation_schedule = np.asarray(
                initial_dynamic_target_plan['target_translation_schedule'],
                dtype=np.float32,
            )
        start_end_pose_m2 = np.asarray(generated[int(stage_plan.skill_1.end) - 1], dtype=np.float32)
        last_motion2_xyz = np.asarray(start_end_pose_m2, dtype=np.float32)
        if stage_plan.motion_2 is not None and int(stage_plan.motion_2.length) > 0:
            generated, last_motion2_xyz = common_follow_stage.run_known_target_motion2_stage(
                generated,
                source_demo=source_demo,
                stage_plan=stage_plan,
                ee_slice=ee_slice,
                target_translation_schedule=motion2_target_translation_schedule,
            )
        return np.asarray(generated, dtype=np.float32), np.asarray(last_motion2_xyz, dtype=np.float32)

    def _interact_schedule_writer(generated: np.ndarray, last_motion2_xyz: np.ndarray) -> np.ndarray:
        return common_interact_stage.apply_target_offset_interact_schedule(
            generated,
            source_demo=source_demo,
            stage_plan=stage_plan,
            ee_slice=ee_slice,
            anchor_xyz=last_motion2_xyz,
        )

    def _recover_schedule_writer(generated: np.ndarray) -> np.ndarray:
        recover_window = common_recover_stage.build_recover_stage_window(stage_plan)
        if recover_window is None:
            return np.asarray(generated, dtype=np.float32)
        return common_recover_stage.apply_recover_execution_plan(
            generated,
            ctx=ctx,
            source_demo=source_demo,
            stage_plan=stage_plan,
            ee_slice=ee_slice,
            anchor_xyz=np.asarray(generated[int(stage_plan.skill_2.end) - 1], dtype=np.float32),
            target_rpy_schedule=np.asarray([
                np.asarray(active_ee_rpy_schedule[min(max(int(src_idx), 0), active_ee_rpy_schedule.shape[0] - 1)], dtype=np.float32)
                for src_idx in np.arange(int(recover_window.start), int(recover_window.end), dtype=np.int32).tolist()
            ], dtype=np.float32),
            seed_endpose_row=compose_generated_endpose_seed_row(int(stage_plan.skill_2.end) - 1, np.asarray(generated[int(stage_plan.skill_2.end) - 1], dtype=np.float32)),
            resolved_active_arm=str(resolved_active_arm),
        )

    if profiler is not None:
        with profiler.time_block('build_generated_ee_xyz_schedule'):
            return common_follow_stage.build_default_four_stage_ee_schedule(
                frame_count=int(frame_count),
                grasp_schedule_writer=_grasp_schedule_writer,
                motion2_schedule_builder=_motion2_schedule_builder,
                interact_schedule_writer=_interact_schedule_writer,
                recover_schedule_writer=_recover_schedule_writer,
            )

    return common_follow_stage.build_default_four_stage_ee_schedule(
        frame_count=int(frame_count),
        grasp_schedule_writer=_grasp_schedule_writer,
        motion2_schedule_builder=_motion2_schedule_builder,
        interact_schedule_writer=_interact_schedule_writer,
        recover_schedule_writer=_recover_schedule_writer,
    )


__all__ = ['build_generated_ee_xyz_schedule']
