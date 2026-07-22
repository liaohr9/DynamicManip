from __future__ import annotations

from dataclasses import dataclass
import glob
import os
import re
from typing import Any

import numpy as np
from termcolor import cprint

from utils.demo import camera_entity, generation_orchestrator, geometry_enhancement, motion_plan_adapter, role_geometry_edit, scene_edit, task_adapter
from utils.demo import robot_articulation_runtime
from utils.ik import ik_synth, ik_utils
from utils.io import hdf5_io


TASK_ENTRYPOINT = "place_moving_object_plasticbox_arx_dynamic"
RUNTIME_CONTRACT = "loopbreaker_plasticbox_mainline_v1"
RIGHT_ARM_SLICE = slice(7, 13)
RIGHT_GRIPPER_INDEX = 13
LEFT_ARM_SLICE = slice(0, 6)
LEFT_GRIPPER_INDEX = 6
DEFAULT_TARGET_BOX_POSE = [0.0, -0.13, 0.741, 0.0, 0.0, 0.70710678, 0.70710678]
EXPERT_RIGHT_TOP_DOWN_LITTLE_LEFT_QUAT_WXYZ = np.asarray([-0.353523, 0.61239, -0.353524, -0.61239], dtype=np.float32)
DEFAULT_STAGE_ANCHORS = {
    "static_close_start": 48,
    "static_lift_start": 78,
    "static_place_start": 94,
}


@dataclass(frozen=True)
class ParsedLoopBreakerPlasticboxSource:
    source_demo_idx: int
    source_pool_index: int
    source_path: str | None
    mask_demo_idx: int | str
    source_demo: dict[str, Any]
    point_clouds: np.ndarray
    end_pose: np.ndarray
    joint_action: np.ndarray
    object_pos: dict[str, np.ndarray]
    source_frame_count: int
    frame_dt_s: float
    attach_frame: int
    lift_frame: int
    place_frame: int
    release_frame: int
    object_keep_masks: dict[int, np.ndarray]
    object_reference_center: np.ndarray
    target_box_pose: np.ndarray
    right_gripper: np.ndarray


@dataclass(frozen=True)
class LoopBreakerGenerationRequest:
    moving_start_x: float
    moving_speed_m_per_s: float
    grasp_start_progress: float
    reaction_delay_frames: int


def loopbreaker_plasticbox_augment(ctx, n_demos, render_video=False, gen_mode="random"):
    del gen_mode
    total_n_demos = int(n_demos)
    source_episode_paths = _resolve_source_episode_paths(ctx)
    source_request_totals = _distribute_total_requests(total_n_demos, len(source_episode_paths))
    setattr(ctx, "_loopbreaker_source_episode_paths", source_episode_paths)
    setattr(ctx, "_loopbreaker_source_request_totals", source_request_totals)
    ctx.n_source_episodes = len(source_episode_paths)
    cprint(
        f"[LoopBreaker] full augmentation: source_count={len(source_episode_paths)} total_n_gen={total_n_demos} per_source={source_request_totals}",
        "cyan",
    )
    adapter = LoopBreakerPlasticboxTaskAdapter(
        ctx,
        config=task_adapter.build_task_adapter_config(ctx),
        ops=task_adapter.build_task_adapter_ops(ctx),
    )
    handling_state = generation_orchestrator.build_handling_state(ctx, n_demos=total_n_demos)
    generation_orchestrator.run_source_episode_requests(
        ctx,
        adapter=adapter,
        handling_state=handling_state,
        request_batch_factory=lambda parsed, source_demo_idx: _build_request_batch(
            ctx,
            parsed,
            source_demo_idx,
            int(source_request_totals[int(source_demo_idx)]),
            total_n_demos,
        ),
        retry_request_factory=lambda base_request, source_demo_idx: _resample_request(ctx, source_demo_idx, base_request),
        render_video=render_video,
    )
    return generation_orchestrator.persist_handling_state(ctx, handling_state=handling_state)


class LoopBreakerPlasticboxTaskAdapter(task_adapter.TaskAdapter):
    @property
    def task_name(self) -> str:
        return "loopbreaker-place-moving-object-plasticbox-arx"

    def build_source_parsing_config(self):
        return None

    def build_source_parsing_ops(self):
        return None

    def parse_source_demo(self, demo_idx: int) -> ParsedLoopBreakerPlasticboxSource:
        source_path = _source_path_for_demo_idx(self.ctx, int(demo_idx))
        if source_path is not None:
            hdf5_io.load_from_hdf5(self.ctx, source_path)
            source_demo = self.ctx.replay_buffer.get_episode(0)
        else:
            source_demo = self.ctx.replay_buffer.get_episode(int(demo_idx))
            source_path = getattr(self.ctx, "_source_h5_path", None)
        point_clouds = np.asarray(source_demo["point_cloud"], dtype=np.float32)
        end_pose = _resolve_source_endpose(self.ctx, source_demo, point_clouds.shape[0])
        joint_action = _resolve_source_joint_action(self.ctx, source_demo, end_pose)
        object_pos = _load_source_object_pos(self.ctx)
        source_frame_count = int(point_clouds.shape[0])
        right_gripper = joint_action[:, RIGHT_GRIPPER_INDEX] if joint_action.ndim == 2 and joint_action.shape[1] > RIGHT_GRIPPER_INDEX else np.ones((source_frame_count,), dtype=np.float32)
        attach_frame = _resolve_int_attr(self.ctx, "loopbreaker_static_attach_frame", _infer_attach_frame(right_gripper))
        lift_frame = _resolve_int_attr(
            self.ctx,
            "loopbreaker_static_lift_frame",
            _infer_lift_frame(object_pos.get("moving_block"), DEFAULT_STAGE_ANCHORS["static_lift_start"]),
        )
        place_frame = _resolve_int_attr(
            self.ctx,
            "loopbreaker_static_place_frame",
            _infer_place_frame(object_pos.get("moving_block"), DEFAULT_STAGE_ANCHORS["static_place_start"]),
        )
        release_frame = _resolve_int_attr(self.ctx, "loopbreaker_static_release_frame", _infer_release_frame(right_gripper, source_frame_count))
        attach_frame = _clip_frame(attach_frame, source_frame_count)
        lift_frame = _clip_frame(max(lift_frame, attach_frame), source_frame_count)
        place_frame = _clip_frame(max(place_frame, lift_frame), source_frame_count)
        release_frame = _clip_frame(max(release_frame, place_frame), source_frame_count)
        frame_dt_s = _resolve_float_attr(self.ctx, "loopbreaker_frame_dt_s", 1.0 / 30.0)
        mask_demo_idx = _mask_demo_idx_for_source(self.ctx, int(demo_idx))
        object_keep_masks = _build_object_keep_masks(self.ctx, mask_demo_idx, point_clouds, attach_frame, release_frame)
        moving_block_pose = object_pos.get("moving_block")
        if moving_block_pose is not None and moving_block_pose.ndim == 2 and moving_block_pose.shape[0] > 0:
            object_reference_center = np.asarray(moving_block_pose[min(attach_frame, moving_block_pose.shape[0] - 1), :3], dtype=np.float32)
        else:
            object_reference_center = _masked_center(point_clouds[min(attach_frame, source_frame_count - 1)], object_keep_masks.get(attach_frame))
        target_box_pose = _resolve_target_box_pose(object_pos.get("target_box"))
        return ParsedLoopBreakerPlasticboxSource(
            source_demo_idx=int(demo_idx),
            source_pool_index=int(demo_idx),
            source_path=None if source_path is None else str(source_path),
            mask_demo_idx=mask_demo_idx,
            source_demo=source_demo,
            point_clouds=point_clouds,
            end_pose=end_pose,
            joint_action=joint_action,
            object_pos=object_pos,
            source_frame_count=source_frame_count,
            frame_dt_s=float(frame_dt_s),
            attach_frame=attach_frame,
            lift_frame=lift_frame,
            place_frame=place_frame,
            release_frame=release_frame,
            object_keep_masks=object_keep_masks,
            object_reference_center=object_reference_center,
            target_box_pose=target_box_pose,
            right_gripper=np.asarray(right_gripper, dtype=np.float32),
        )

    def build_episode_draft(self, parsed_source, request: LoopBreakerGenerationRequest | dict[str, Any]) -> task_adapter.EpisodeDraft:
        if isinstance(request, dict):
            request = LoopBreakerGenerationRequest(
                moving_start_x=float(request["moving_start_x"]),
                moving_speed_m_per_s=float(request["moving_speed_m_per_s"]),
                grasp_start_progress=float(request["grasp_start_progress"]),
                reaction_delay_frames=int(request.get("reaction_delay_frames", 0)),
            )
        schedule = _build_programmatic_schedule(self.ctx, parsed_source, request)
        generated_end_pose, generated_joint_action, motion_meta = _synthesize_programmatic_robot_action(
            self.ctx,
            parsed_source,
            schedule,
        )
        generated_object_pos = _build_object_pos_schedule(parsed_source, schedule)
        generated_point_cloud = _build_pointcloud_schedule(
            self.ctx,
            parsed_source,
            schedule,
            generated_object_pos,
            generated_end_pose,
            generated_joint_action,
        )
        stage_frames = _stage_frames_from_schedule(schedule.stage_names)
        meta = {
            "runtime_contract": RUNTIME_CONTRACT,
            "task_entrypoint": str(getattr(self.ctx, "task_entrypoint", TASK_ENTRYPOINT) or TASK_ENTRYPOINT),
            "object_identity_model": "separate",
            "resolved_active_arm": "right",
            "pointcloud_output_contract": str(getattr(self.ctx, "pointcloud_output_contract", "canonical_observation")),
            "stage_graph_shape": "loopbreaker_env_reference_state_machine",
            "stage_frames": stage_frames,
            "loopbreaker_plasticbox": {
                "source_demo_idx": int(parsed_source.source_demo_idx),
                "source_pool_index": int(parsed_source.source_pool_index),
                "source_path": parsed_source.source_path,
                "mask_demo_idx": parsed_source.mask_demo_idx,
                "source_frame_count": int(parsed_source.source_frame_count),
                "generated_frame_count": int(generated_end_pose.shape[0]),
                "moving_start_x": float(schedule.moving_start_x),
                "moving_target_x": float(schedule.moving_target_x),
                "moving_y": float(schedule.moving_y),
                "moving_speed_m_per_s": float(schedule.moving_speed_m_per_s),
                "grasp_start_progress": float(schedule.grasp_start_progress),
                "reaction_delay_frames": int(schedule.reaction_delay_frames),
                "schedule_mode": str(getattr(self.ctx, "loopbreaker_schedule_mode", "programmatic") or "programmatic"),
                "source_joint_action_authority": bool(_use_source_joint_replay_schedule(self.ctx)),
                "source_timing_authority": bool(_use_expert_timed_randomized_schedule(self.ctx)),
                "augmentation_mode": _loopbreaker_augmentation_mode(self.ctx),
                "grasp_start_trigger_x": float(schedule.grasp_start_trigger_x),
                "grasp_attempt_frame": int(schedule.grasp_attempt_frame),
                "grasp_success_frame": int(schedule.grasp_success_frame),
                "place_target_xyz": np.asarray(schedule.place_target_xyz, dtype=np.float32).astype(float).tolist(),
                "grasp_anchor_x": float(schedule.grasp_anchor_x),
                "contact_offset_xyz": np.asarray(schedule.contact_offset_xyz, dtype=np.float32).astype(float).tolist(),
                "motion_plan": motion_meta,
                "attach_frame": int(schedule.attach_generated_frame),
                "release_frame": int(schedule.release_generated_frame),
                "target_box_pose": parsed_source.target_box_pose.astype(float).tolist(),
                "target_box_model": "062_plasticbox/model_data5.json",
                "static_roles": ["target_box", "conveyer_belt"],
                "joint_action_layout": "left6_left_gripper_right6_right_gripper",
                "source_usage": "frame0_static_background_template_and_seed_only",
            },
            "dynamic_debug": {
                "stage_schedule": schedule.stage_names,
                "env_state_machine": schedule.env_state_machine_debug,
            },
        }
        validation_draft = task_adapter.EpisodeDraft(
            end_pose=generated_end_pose,
            point_cloud=generated_point_cloud,
            joint_action=_joint_action_dict(generated_joint_action),
            object_pos=generated_object_pos,
            source_demo_idx=int(parsed_source.source_demo_idx),
            meta=meta,
        )
        validation = self.validate_episode(validation_draft)
        if not bool(validation.passed):
            raise RuntimeError(
                "IK_FAIL:loopbreaker_validation:"
                f"{validation.reason}:metrics={validation.metrics}"
            )
        return task_adapter.EpisodeDraft(
            end_pose=generated_end_pose,
            point_cloud=generated_point_cloud,
            joint_action=_joint_action_dict(generated_joint_action),
            object_pos=generated_object_pos,
            source_demo_idx=int(parsed_source.source_demo_idx),
            meta=meta,
            validation=validation,
        )

    def validate_episode(self, episode_draft: task_adapter.EpisodeDraft) -> task_adapter.ValidationReport:
        point_cloud = np.asarray(episode_draft.point_cloud)
        joint_action = episode_draft.joint_action or {}
        joint_vector = np.asarray(joint_action.get("vector", [])) if isinstance(joint_action, dict) else np.asarray(joint_action)
        object_pos = episode_draft.object_pos or {}
        meta = episode_draft.meta or {}
        lb_meta = dict(meta.get("loopbreaker_plasticbox", {}) or {})
        dynamic_debug = dict(meta.get("dynamic_debug", {}) or {})
        env_debug = dict(dynamic_debug.get("env_state_machine", {}) or {})
        metrics = {
            "frame_count": int(point_cloud.shape[0]) if point_cloud.ndim >= 1 else 0,
            "pointcloud_shape": list(point_cloud.shape),
            "joint_action_shape": list(joint_vector.shape),
            "object_keys": sorted(str(k) for k in object_pos.keys()) if isinstance(object_pos, dict) else [],
        }
        if point_cloud.ndim != 3 or point_cloud.shape[0] <= 0 or point_cloud.shape[2] < 3:
            return task_adapter.ValidationReport(False, "pointcloud_shape_invalid", "validation", metrics)
        if point_cloud.shape[1] != int(getattr(self.ctx, "_pcd_num", 2048) or 2048):
            return task_adapter.ValidationReport(False, "pointcloud_count_invalid", "validation", metrics)
        if not np.all(np.isfinite(point_cloud[:, :, :3])):
            return task_adapter.ValidationReport(False, "pointcloud_non_finite", "validation", metrics)
        if joint_vector.ndim != 2 or joint_vector.shape[0] != point_cloud.shape[0] or joint_vector.shape[1] < 14:
            return task_adapter.ValidationReport(False, "joint_action_shape_invalid", "validation", metrics)
        if not np.all(np.isfinite(joint_vector[:, :14])):
            return task_adapter.ValidationReport(False, "joint_action_non_finite", "validation", metrics)
        if not isinstance(object_pos, dict) or "moving_block" not in object_pos or "target_box" not in object_pos:
            return task_adapter.ValidationReport(False, "object_pos_keys_missing", "validation", metrics)
        moving = np.asarray(object_pos["moving_block"])
        target = np.asarray(object_pos["target_box"])
        if moving.ndim != 2 or moving.shape[0] != point_cloud.shape[0] or moving.shape[1] < 3:
            return task_adapter.ValidationReport(False, "moving_object_pos_shape_invalid", "validation", metrics)
        if target.ndim != 2 or target.shape[0] != point_cloud.shape[0] or target.shape[1] < 3:
            return task_adapter.ValidationReport(False, "target_object_pos_shape_invalid", "validation", metrics)
        if not np.all(np.isfinite(moving[:, :3])) or not np.all(np.isfinite(target[:, :3])):
            return task_adapter.ValidationReport(False, "object_pos_non_finite", "validation", metrics)

        frame_count = int(point_cloud.shape[0])
        attempt_frame = int(lb_meta.get("grasp_attempt_frame", -1))
        success_frame = int(lb_meta.get("grasp_success_frame", -1))
        attach_frame = int(lb_meta.get("attach_frame", -1))
        release_frame = int(lb_meta.get("release_frame", -1))
        metrics.update({
            "moving_start_x": float(moving[0, 0]),
            "moving_end_xyz": moving[-1, :3].astype(float).tolist(),
            "target_xyz": target[-1, :3].astype(float).tolist(),
            "grasp_attempt_frame": attempt_frame,
            "grasp_success_frame": success_frame,
            "attach_frame": attach_frame,
            "release_frame": release_frame,
        })
        if not (0 <= attempt_frame <= success_frame == attach_frame < release_frame < frame_count):
            return task_adapter.ValidationReport(False, "grasp_attach_release_order_invalid", "validation", metrics)

        source_joint_replay = bool(lb_meta.get("source_joint_action_authority", False) or env_debug.get("source_joint_action_authority", False))
        source_timed_randomized = bool(lb_meta.get("source_timing_authority", False) or env_debug.get("source_timing_authority", False) or _use_expert_timed_randomized_schedule(self.ctx))
        contact = dict(env_debug.get("last_contact_release_surrogate", {}) or {})
        metrics["contact_surrogate"] = contact
        if not source_joint_replay:
            if not bool(contact.get("gripper_closed", False)) or not bool(contact.get("near_grasp_geometry", False)):
                return task_adapter.ValidationReport(False, "contact_surrogate_failed", "validation", metrics)

        lift_threshold = float(_resolve_float_attr(self.ctx, "loopbreaker_grasp_success_lift_height", 0.04))
        post_attach_z_max = float(np.max(moving[attach_frame:release_frame + 1, 2]))
        lift_delta = post_attach_z_max - float(moving[attach_frame, 2])
        metrics["post_attach_lift_delta_z"] = float(lift_delta)
        if lift_delta <= lift_threshold:
            return task_adapter.ValidationReport(False, "object_lift_height_too_small", "validation", metrics)

        target_xy_tol = max(float(_resolve_float_attr(self.ctx, "loopbreaker_place_xy_reach_tol", 0.008)) * 2.0, 0.02)
        if source_joint_replay:
            final_gap_z = float(abs(float(moving[-1, 2]) - float(lb_meta.get("place_target_xyz", [0.0, 0.0, moving[-1, 2]])[2])))
            target_z_tol = max(float(_resolve_float_attr(self.ctx, "loopbreaker_place_z_reach_tol", 0.008)) * 4.0, 0.04)
        else:
            target_z_tol = max(float(_resolve_float_attr(self.ctx, "loopbreaker_place_z_reach_tol", 0.008)) * 4.0, 0.04)
            final_gap_z = float(abs(float(moving[-1, 2]) - (float(target[-1, 2]) + float(_resolve_float_attr(self.ctx, "loopbreaker_place_release_z_offset", 0.05)) + float(_resolve_float_attr(self.ctx, "loopbreaker_object_half_z", 0.020)) * 0.25)))
        final_gap_xy = float(np.linalg.norm(moving[-1, :2] - target[-1, :2]))
        metrics["final_gap_xy_to_target"] = final_gap_xy
        metrics["final_gap_z_to_release_height"] = final_gap_z
        if final_gap_xy > target_xy_tol or final_gap_z > target_z_tol:
            return task_adapter.ValidationReport(False, "final_object_pose_not_in_target", "validation", metrics)

        pre_attach_dx = np.diff(moving[:attach_frame + 1, 0])
        metrics["pre_attach_min_dx"] = float(np.min(pre_attach_dx)) if pre_attach_dx.size else 0.0
        monotonic_tol = 5e-4 if source_joint_replay else 1e-5
        if pre_attach_dx.size and float(np.min(pre_attach_dx)) < -float(monotonic_tol):
            return task_adapter.ValidationReport(False, "moving_object_not_monotonic_before_attach", "validation", metrics)

        stage_schedule = list(dynamic_debug.get("stage_schedule", []) or [])
        right_step = np.linalg.norm(np.diff(joint_vector[:, RIGHT_ARM_SLICE], axis=0), axis=1)
        moving_right_step = right_step
        if len(stage_schedule) == frame_count and right_step.size:
            prev_stage = np.asarray(stage_schedule[:-1], dtype=object)
            next_stage = np.asarray(stage_schedule[1:], dtype=object)
            wait_transition = np.asarray(
                [str(a) in {"start_object_motion", "wait_grasp_start_trigger"} and str(b) == "hover_pre_grasp" for a, b in zip(prev_stage, next_stage)],
                dtype=bool,
            )
            if wait_transition.shape == right_step.shape:
                moving_right_step = right_step[~wait_transition]
                metrics["right_joint_wait_to_hover_step_max"] = float(np.max(right_step[wait_transition])) if np.any(wait_transition) else 0.0
        metrics["right_joint_step_max"] = float(np.max(moving_right_step)) if moving_right_step.size else 0.0
        metrics["right_joint_step_p95"] = float(np.percentile(moving_right_step, 95)) if moving_right_step.size else 0.0
        if moving_right_step.size and float(np.max(moving_right_step)) > float(_resolve_float_attr(self.ctx, "loopbreaker_validation_right_joint_step_max", 0.35)):
            return task_adapter.ValidationReport(False, "right_joint_step_too_large", "validation", metrics)
        gripper = joint_vector[:, RIGHT_GRIPPER_INDEX]
        metrics["right_gripper_min"] = float(np.min(gripper))
        metrics["right_gripper_max"] = float(np.max(gripper))
        if float(np.min(gripper)) < -1e-4 or float(np.max(gripper)) > 1.0001:
            return task_adapter.ValidationReport(False, "right_gripper_range_invalid", "validation", metrics)

        if len(stage_schedule) == frame_count and not source_joint_replay:
            wait_mask = np.asarray(
                [str(name) in {"start_object_motion", "wait_grasp_start_trigger"} for name in stage_schedule],
                dtype=bool,
            )
            wait_count = int(np.count_nonzero(wait_mask))
            metrics["dynamic_wait_frame_count"] = wait_count
            if wait_count > 0:
                wait_joint = _programmatic_dynamic_wait_joint_action()
                wait_right_norm = np.linalg.norm(joint_vector[wait_mask, RIGHT_ARM_SLICE] - wait_joint[RIGHT_ARM_SLICE].reshape(1, -1), axis=1)
                wait_left_norm = np.linalg.norm(joint_vector[wait_mask, LEFT_ARM_SLICE] - wait_joint[LEFT_ARM_SLICE].reshape(1, -1), axis=1)
                wait_right_gripper_err = np.abs(joint_vector[wait_mask, RIGHT_GRIPPER_INDEX] - float(wait_joint[RIGHT_GRIPPER_INDEX]))
                wait_left_gripper_err = np.abs(joint_vector[wait_mask, LEFT_GRIPPER_INDEX] - float(wait_joint[LEFT_GRIPPER_INDEX]))
                metrics["dynamic_wait_right_arm_l2_max"] = float(np.max(wait_right_norm)) if wait_right_norm.size else 0.0
                metrics["dynamic_wait_left_arm_l2_max"] = float(np.max(wait_left_norm)) if wait_left_norm.size else 0.0
                metrics["dynamic_wait_right_gripper_err_max"] = float(np.max(wait_right_gripper_err)) if wait_right_gripper_err.size else 0.0
                metrics["dynamic_wait_left_gripper_err_max"] = float(np.max(wait_left_gripper_err)) if wait_left_gripper_err.size else 0.0
                wait_arm_tol = float(_resolve_float_attr(self.ctx, "loopbreaker_validation_wait_arm_l2_max", 1e-4))
                wait_gripper_tol = float(_resolve_float_attr(self.ctx, "loopbreaker_validation_wait_gripper_abs_max", 1e-4))
                if metrics["dynamic_wait_right_arm_l2_max"] > wait_arm_tol or metrics["dynamic_wait_left_arm_l2_max"] > wait_arm_tol:
                    return task_adapter.ValidationReport(False, "dynamic_wait_joint_not_home", "validation", metrics)
                if metrics["dynamic_wait_right_gripper_err_max"] > wait_gripper_tol or metrics["dynamic_wait_left_gripper_err_max"] > wait_gripper_tol:
                    return task_adapter.ValidationReport(False, "dynamic_wait_gripper_not_open", "validation", metrics)

        speed_min = float(_resolve_float_attr(self.ctx, "loopbreaker_moving_object_speed_min_m_per_s", 0.055296))
        speed_max = float(_resolve_float_attr(self.ctx, "loopbreaker_moving_object_speed_max_m_per_s", speed_min))
        sampled_speed = float(lb_meta.get("moving_speed_m_per_s", speed_min))
        metrics["moving_speed_m_per_s"] = sampled_speed
        if sampled_speed < min(speed_min, speed_max) - 1e-6 or sampled_speed > max(speed_min, speed_max) + 1e-6:
            return task_adapter.ValidationReport(False, "moving_speed_out_of_config_range", "validation", metrics)

        return task_adapter.ValidationReport(True, "ok", "validation", metrics)


@dataclass(frozen=True)
class LoopBreakerSchedule:
    stage_names: list[str]
    object_xyz: np.ndarray
    ee_xyz: np.ndarray
    ee_rpy: np.ndarray
    gripper: np.ndarray
    moving_start_x: float
    moving_target_x: float
    moving_y: float
    object_z: float
    moving_speed_m_per_s: float
    grasp_start_progress: float
    reaction_delay_frames: int
    grasp_anchor_x: float
    contact_offset_xyz: np.ndarray
    attach_generated_frame: int
    release_generated_frame: int
    grasp_start_trigger_x: float
    grasp_attempt_frame: int
    grasp_success_frame: int
    place_target_xyz: np.ndarray
    env_state_machine_debug: dict[str, Any]


def _build_request_batch(ctx, parsed_source, source_demo_idx: int, n_demos: int, total_n_demos: int) -> generation_orchestrator.SourceRequestBatch:
    source_path = getattr(parsed_source, "source_path", None)
    return generation_orchestrator.SourceRequestBatch(
        request_factory=lambda accepted_idx: _sample_request(ctx, source_demo_idx, accepted_idx),
        total=int(n_demos),
        parse_summary=(
            f"[LoopBreaker] source={int(source_demo_idx)} "
            f"request_count={int(n_demos)}/{int(total_n_demos)} "
            f"source_path={source_path}"
        ),
    )


def _sample_request(ctx, source_demo_idx: int, accepted_idx: int = 0) -> generation_orchestrator.DraftBuildRequest:
    start_x_min = _resolve_float_attr(ctx, "loopbreaker_moving_object_start_x_min", -0.23)
    start_x_max = _resolve_float_attr(ctx, "loopbreaker_moving_object_start_x_max", -0.16)
    speed_min = _resolve_float_attr(ctx, "loopbreaker_moving_object_speed_min_m_per_s", 0.055296)
    speed_max = _resolve_float_attr(ctx, "loopbreaker_moving_object_speed_max_m_per_s", speed_min * 1.15)
    progress_min = _resolve_float_attr(ctx, "loopbreaker_grasp_start_progress_min", 0.05)
    progress_max = _resolve_float_attr(ctx, "loopbreaker_grasp_start_progress_max", 0.35)
    delay_min = _resolve_int_attr(ctx, "loopbreaker_reaction_delay_frames_min", 0)
    delay_max = _resolve_int_attr(ctx, "loopbreaker_reaction_delay_frames_max", 3)
    if delay_max < delay_min:
        delay_min, delay_max = delay_max, delay_min
    moving_start_x = float(np.random.uniform(start_x_min, start_x_max))
    moving_speed = float(np.random.uniform(speed_min, speed_max))
    grasp_progress = float(np.random.uniform(progress_min, progress_max))
    reaction_delay = int(np.random.randint(int(delay_min), int(delay_max) + 1))
    request = LoopBreakerGenerationRequest(
        moving_start_x=moving_start_x,
        moving_speed_m_per_s=moving_speed,
        grasp_start_progress=grasp_progress,
        reaction_delay_frames=reaction_delay,
    )
    return generation_orchestrator.DraftBuildRequest(
        args=(request,),
        render_name=(
            f"loopbreaker_plasticbox_src{int(source_demo_idx):02d}_"
            f"req{int(accepted_idx):04d}_x{moving_start_x:+.3f}_"
            f"v{moving_speed:.3f}_p{grasp_progress:.2f}.mp4"
        ),
    )


def _resample_request(ctx, source_demo_idx: int, base_request: generation_orchestrator.DraftBuildRequest) -> generation_orchestrator.DraftBuildRequest:
    del base_request
    return _sample_request(ctx, source_demo_idx)


def _resolve_source_episode_paths(ctx) -> list[str | None]:
    current_source = str(getattr(ctx, "_source_h5_path", "") or "").strip()
    source_count = _resolve_int_attr(ctx, "loopbreaker_source_count", 1)
    source_count = max(int(source_count), 1)
    if not current_source:
        return [None]
    source_dir = os.path.dirname(current_source)
    paths = sorted(
        glob.glob(os.path.join(source_dir, "episode*.hdf5")),
        key=_episode_path_sort_key,
    )
    if not paths:
        return [current_source]
    paths = paths[: min(int(source_count), len(paths))]
    if not paths:
        paths = [current_source]
    return [str(path) for path in paths]


def _episode_path_sort_key(path: str) -> tuple[int, str]:
    match = re.search(r"episode(?:_)?(\d+)\.hdf5$", os.path.basename(str(path)))
    return (int(match.group(1)) if match else -1, str(path))


def _distribute_total_requests(total_n_demos: int, source_count: int) -> list[int]:
    total = max(int(total_n_demos), 0)
    count = max(int(source_count), 1)
    base = total // count
    remainder = total % count
    return [base + (1 if idx < remainder else 0) for idx in range(count)]


def _source_path_for_demo_idx(ctx, demo_idx: int) -> str | None:
    paths = getattr(ctx, "_loopbreaker_source_episode_paths", None)
    if not paths:
        return None
    idx = int(demo_idx)
    if idx < 0 or idx >= len(paths):
        return None
    value = paths[idx]
    return None if value is None else str(value)


def _mask_demo_idx_for_source(ctx, demo_idx: int) -> int | str:
    ids = getattr(ctx, "mask_demo_ids", None)
    if ids is not None:
        try:
            if len(ids) > 0:
                idx = int(demo_idx)
                value = ids[idx] if len(ids) > idx else ids[0]
                try:
                    return int(value)
                except Exception:
                    return str(value)
        except Exception:
            pass
    return int(demo_idx) + int(getattr(ctx, "mask_demo_idx_offset", 0) or 0)


def _resolve_source_endpose(ctx, source_demo: dict[str, Any], frame_count: int) -> np.ndarray:
    end_pose = source_demo.get("end_pose", None)
    if end_pose is None:
        end_pose = getattr(ctx, "_source_endpose", None)
    try:
        arr = np.asarray(end_pose, dtype=np.float32)
    except Exception:
        arr = np.zeros((frame_count, 14), dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        arr = np.zeros((frame_count, 14), dtype=np.float32)
    if arr.shape[0] < frame_count:
        arr = _pad_to_length(arr, frame_count)
    if arr.shape[1] < 14:
        padded = np.zeros((arr.shape[0], 14), dtype=np.float32)
        padded[:, :arr.shape[1]] = arr
        arr = padded
    return arr[:frame_count, :14]


def _resolve_source_joint_action(ctx, source_demo: dict[str, Any], end_pose: np.ndarray) -> np.ndarray:
    joint_action = source_demo.get("joint_action", None)
    if isinstance(joint_action, dict):
        joint_action = joint_action.get("vector", None)
    if joint_action is None:
        joint_action = getattr(ctx, "_source_joint_action", None)
    if joint_action is None:
        joint_action = end_pose
    arr = np.asarray(joint_action, dtype=np.float32)
    if arr.ndim != 2:
        arr = np.zeros((end_pose.shape[0], 14), dtype=np.float32)
    if arr.shape[0] < end_pose.shape[0]:
        arr = _pad_to_length(arr, end_pose.shape[0])
    if arr.shape[1] < 14:
        padded = np.zeros((arr.shape[0], 14), dtype=np.float32)
        padded[:, :arr.shape[1]] = arr
        arr = padded
    return arr[: end_pose.shape[0], :14]


def _load_source_object_pos(ctx) -> dict[str, np.ndarray]:
    path = getattr(ctx, "_source_h5_path", None)
    if not path:
        return {}
    try:
        import h5py

        out = {}
        with h5py.File(path, "r") as h5:
            if "object_pos" in h5:
                for name in h5["object_pos"].keys():
                    out[str(name)] = np.asarray(h5["object_pos"][name][()], dtype=np.float32)
        return out
    except Exception as exc:
        cprint(f"[WARN] LoopBreaker object_pos 读取失败: {exc}", "yellow")
        return {}


def _build_object_keep_masks(ctx, demo_idx: int | str, point_clouds: np.ndarray, attach_frame: int, release_frame: int) -> dict[int, np.ndarray]:
    frame_indices = sorted(set([0, attach_frame, release_frame]))
    masks: dict[int, np.ndarray] = {}
    moving_pos = _load_source_object_pos(ctx).get("moving_block")
    use_geometry_pose_mask = _use_source_joint_replay_schedule(ctx) or _use_expert_timed_randomized_schedule(ctx)
    for frame_idx in frame_indices:
        pcd = np.asarray(point_clouds[_clip_frame(frame_idx, point_clouds.shape[0])], dtype=np.float32)
        center = None
        if moving_pos is not None and moving_pos.ndim == 2 and moving_pos.shape[0] > frame_idx:
            center = np.asarray(moving_pos[frame_idx, :3], dtype=np.float32)
        if use_geometry_pose_mask:
            keep_mask = _nearest_object_mask_from_pose(pcd, center)
        else:
            try:
                keep_mask = _object_keep_mask_from_sam_mask_id(ctx, pcd, demo_idx, frame_idx)
                keep_mask = _constrain_object_mask_to_pose(pcd, keep_mask, center)
            except Exception as exc:
                cprint(f"[WARN] LoopBreaker frame={frame_idx} object mask 不可用，回退到几何近邻: {exc}", "yellow")
                keep_mask = _nearest_object_mask_from_pose(pcd, center)
        masks[int(frame_idx)] = np.asarray(keep_mask, dtype=bool)
    return masks


def _object_keep_mask_from_sam_mask_id(ctx, pcd: np.ndarray, mask_demo_idx: int | str, frame_idx: int) -> np.ndarray:
    role = "object"
    mask_names = dict(getattr(ctx, "mask_names", {}) or {})
    if role not in mask_names:
        raise RuntimeError(f"Unknown mask role: {role}")
    dilate_px = _resolve_mask_dilate_px(ctx, role)
    cache_key = (str(mask_demo_idx), role, int(dilate_px))
    cache = getattr(ctx, "_sam_mask_cache", None)
    mask = cache.get(cache_key) if isinstance(cache, dict) and cache_key in cache else None
    if mask is None:
        import imageio.v2 as imageio

        mask_root = getattr(ctx, "mask_root", None) or os.getenv("DYNAMICAUG_MASK_ROOT", None)
        if mask_root:
            mask_path = os.path.join(os.path.expanduser(str(mask_root)), str(mask_demo_idx), f"{mask_names[role]}.jpg")
        else:
            mask_path = os.path.join(str(ctx.data_root), "sam_mask", str(ctx.source_name), str(mask_demo_idx), f"{mask_names[role]}.jpg")
        mask_img = imageio.imread(mask_path)
        mask_arr = np.asarray(mask_img)
        if mask_arr.ndim == 3:
            mask_arr = mask_arr[..., 0]
        mask = mask_arr > 128
        if int(dilate_px) > 0:
            mask = ctx._dilate_bool_mask(mask, int(dilate_px))
        if isinstance(cache, dict):
            cache[cache_key] = mask
    cam = getattr(ctx, "mask_camera", None)
    if cam is None or str(cam).strip() == "":
        cam = getattr(ctx, "visibility_camera", None) or getattr(ctx, "video_camera", None) or "head_camera"
    if isinstance(cam, str) and cam.lower() in ["all", "any"]:
        cam = "head_camera"
    params = ctx._get_camera_params(str(cam), int(frame_idx))
    if params is None:
        raise RuntimeError(f"camera params missing for frame={frame_idx}, cam={cam}")
    K, E, w, h = params
    _filtered_pcd, keep_mask = ctx._filter_world_pcd_by_2d_mask(pcd, mask, K, E, w, h)
    return np.asarray(keep_mask, dtype=bool)


def _resolve_mask_dilate_px(ctx, role: str) -> int:
    value = getattr(ctx, "mask_dilate_px", 0)
    try:
        if isinstance(value, dict):
            value = value.get(str(role), 0)
        return int(value or 0)
    except Exception:
        return 0


def _constrain_object_mask_to_pose(pcd: np.ndarray, keep_mask: np.ndarray | None, center: np.ndarray | None) -> np.ndarray:
    pose_mask = _nearest_object_mask_from_pose(pcd, center)
    if keep_mask is None:
        return pose_mask
    keep = np.asarray(keep_mask, dtype=bool)
    if keep.shape[0] != pose_mask.shape[0]:
        return pose_mask
    constrained = keep & pose_mask
    if np.count_nonzero(constrained) >= 8:
        return constrained
    return pose_mask


def _nearest_object_mask_from_pose(pcd: np.ndarray, center: np.ndarray | None, radius: float = 0.032) -> np.ndarray:
    if pcd.size == 0:
        return np.zeros((0,), dtype=bool)
    xyz = np.asarray(pcd[:, :3], dtype=np.float32)
    if center is None:
        center = np.median(xyz, axis=0)
    center = np.asarray(center, dtype=np.float32).reshape(3)
    delta = np.abs(xyz - center.reshape(1, 3))
    dist = np.linalg.norm(xyz - center.reshape(1, 3), axis=1)
    mask = (delta[:, 0] <= radius) & (delta[:, 1] <= radius) & (delta[:, 2] <= radius) & (dist <= radius * 1.35)
    if np.count_nonzero(mask) < 8:
        take = min(max(24, int(xyz.shape[0] * 0.012)), xyz.shape[0])
        idx = np.argsort(dist)[:take]
        mask = np.zeros((xyz.shape[0],), dtype=bool)
        mask[idx] = True
    return mask


def _use_source_joint_replay_schedule(ctx) -> bool:
    mode = str(getattr(ctx, "loopbreaker_schedule_mode", "programmatic") or "programmatic").strip().lower()
    return mode in {"source_joint_replay", "expert_aligned_source_joint", "expert_replay"}


def _use_expert_timed_randomized_schedule(ctx) -> bool:
    mode = str(getattr(ctx, "loopbreaker_schedule_mode", "programmatic") or "programmatic").strip().lower()
    return mode in {"expert_timed_randomized", "source_timing_randomized", "expert_timed_random"}


def _loopbreaker_augmentation_mode(ctx) -> str:
    if _use_source_joint_replay_schedule(ctx):
        return "loopbreaker_source_joint_replay_route2"
    if _use_expert_timed_randomized_schedule(ctx):
        return "loopbreaker_expert_timed_randomized_route2"
    return "loopbreaker_env_reference_state_machine_route2_no_replay"


def _build_source_joint_replay_schedule(ctx, parsed: ParsedLoopBreakerPlasticboxSource, request: LoopBreakerGenerationRequest) -> LoopBreakerSchedule:
    moving_pose = np.asarray(parsed.object_pos.get("moving_block"), dtype=np.float32)
    if moving_pose.ndim != 2 or moving_pose.shape[0] <= 0 or moving_pose.shape[1] < 3:
        raise RuntimeError("IK_FAIL:loopbreaker_source_joint_replay:missing_moving_block_object_pos")
    frame_count = int(moving_pose.shape[0])
    joint_action = np.asarray(parsed.joint_action, dtype=np.float32)
    if joint_action.ndim != 2 or joint_action.shape[0] < frame_count or joint_action.shape[1] <= RIGHT_GRIPPER_INDEX:
        raise RuntimeError("IK_FAIL:loopbreaker_source_joint_replay:missing_joint_action_vector")

    object_xyz = np.asarray(moving_pose[:frame_count, :3], dtype=np.float32).copy()
    joint_action = np.asarray(joint_action[:frame_count, :14], dtype=np.float32).copy()
    source_endpose = np.asarray(parsed.end_pose, dtype=np.float32)
    source_endpose_valid = bool(source_endpose.ndim == 2 and source_endpose.shape[0] >= frame_count and source_endpose.shape[1] >= 13)
    if source_endpose_valid and float(np.linalg.norm(source_endpose[:frame_count, 7:10])) > 1e-5:
        ee_xyz = np.asarray(source_endpose[:frame_count, 7:10], dtype=np.float32).copy()
        ee_rpy = np.asarray(source_endpose[:frame_count, 10:13], dtype=np.float32).copy()
    else:
        ee_xyz = _build_source_joint_replay_ee_placeholder(ctx, parsed, object_xyz, joint_action)
        ee_rpy = _build_programmatic_rpy_schedule(ctx, parsed, frame_count)

    gripper = np.asarray(joint_action[:, RIGHT_GRIPPER_INDEX], dtype=np.float32).reshape(-1)
    arm_step = np.linalg.norm(np.diff(joint_action[:, RIGHT_ARM_SLICE], axis=0), axis=1) if frame_count > 1 else np.zeros((0,), dtype=np.float32)
    object_step = np.linalg.norm(np.diff(object_xyz[:, :3], axis=0), axis=1) if frame_count > 1 else np.zeros((0,), dtype=np.float32)
    arm_move = np.where(arm_step > _resolve_float_attr(ctx, "loopbreaker_expert_arm_move_eps", 1e-4))[0]
    object_move = np.where(object_step > _resolve_float_attr(ctx, "loopbreaker_expert_object_move_eps", 1e-6))[0]
    close_start_candidates = np.where(gripper < _resolve_float_attr(ctx, "loopbreaker_expert_gripper_close_start_threshold", 0.95))[0]
    close_done_candidates = np.where(gripper < _resolve_float_attr(ctx, "loopbreaker_expert_gripper_closed_threshold", 0.05))[0]
    close_mid_candidates = np.where(gripper < _resolve_float_attr(ctx, "loopbreaker_expert_gripper_attach_threshold", 0.5))[0]
    if close_mid_candidates.size == 0:
        raise RuntimeError("IK_FAIL:loopbreaker_source_joint_replay:no_gripper_close_window")
    attach_frame = int(close_done_candidates[0] if close_done_candidates.size > 0 else close_mid_candidates[0])
    closed_tail = close_done_candidates if close_done_candidates.size > 0 else close_mid_candidates
    last_closed = int(closed_tail[-1])
    reopen_candidates = np.where((np.arange(frame_count) > last_closed) & (gripper > _resolve_float_attr(ctx, "loopbreaker_expert_gripper_open_threshold", 0.95)))[0]
    release_frame = int(reopen_candidates[0]) if reopen_candidates.size > 0 else _infer_release_frame(gripper, frame_count)
    release_frame = int(np.clip(max(release_frame, attach_frame + 1), 0, frame_count - 1))
    grasp_attempt_frame = int(close_start_candidates[0] if close_start_candidates.size > 0 else close_mid_candidates[0])
    arm_start_frame = int(arm_move[0] + 1) if arm_move.size > 0 else 0
    object_motion_end = int(object_move[-1] + 1) if object_move.size > 0 else 0

    stage_names: list[str] = []
    for frame_idx in range(frame_count):
        if frame_idx < arm_start_frame:
            stage_names.append("wait_grasp_start_trigger")
        elif frame_idx < grasp_attempt_frame:
            stage_names.append("hover_pre_grasp")
        elif frame_idx <= attach_frame:
            stage_names.append("grasp_while_moving")
        elif frame_idx < min(release_frame, max(attach_frame + 1, int(np.argmax(object_xyz[:, 2])) if object_xyz.size else attach_frame + 1)):
            stage_names.append("lift")
        elif frame_idx <= last_closed:
            stage_names.append("place_align_xy")
        elif frame_idx <= release_frame:
            stage_names.append("place_open_gripper")
        elif frame_idx <= object_motion_end:
            stage_names.append("place_settle_wait")
        elif frame_idx < frame_count - 1:
            stage_names.append("return_selected_arm_to_origin")
        else:
            stage_names.append("completed")

    place_target_xyz = _resolve_programmatic_place_object_xyz(ctx, parsed)
    speed = float(request.moving_speed_m_per_s)
    if object_move.size > 0:
        dt = max(float(parsed.frame_dt_s), 1e-6)
        dx = np.abs(np.diff(object_xyz[:, 0]))
        pre_attach_mask = np.zeros_like(object_step, dtype=bool)
        pre_attach_mask[: max(int(attach_frame), 0)] = True
        moving_dx = dx[(object_step > _resolve_float_attr(ctx, "loopbreaker_expert_object_move_eps", 1e-6)) & pre_attach_mask]
        if moving_dx.size > 0:
            speed = float(np.median(moving_dx) / dt)
    debug = {
        "state_machine": "loopbreaker_source_joint_replay_v1",
        "source_joint_action_authority": True,
        "arm_start_frame": int(arm_start_frame),
        "object_motion_end_frame": int(object_motion_end),
        "gripper_close_start_frame": int(grasp_attempt_frame),
        "gripper_attach_frame": int(attach_frame),
        "gripper_last_closed_frame": int(last_closed),
        "release_frame": int(release_frame),
        "place_target_xyz": np.asarray(place_target_xyz, dtype=np.float32).astype(float).tolist(),
        "expert_timing_reference": {
            "right_arm_move_start": 75,
            "close_lt_0_95": 133,
            "close_lt_0_5": 144,
            "close_lt_0_05": 155,
            "reopen_gt_0_95": 260,
        },
        "failures": [],
    }
    contact_offset = np.asarray(ee_xyz[attach_frame] - object_xyz[attach_frame], dtype=np.float32)
    schedule = LoopBreakerSchedule(
        stage_names=stage_names,
        object_xyz=object_xyz,
        ee_xyz=np.asarray(ee_xyz, dtype=np.float32),
        ee_rpy=np.asarray(ee_rpy, dtype=np.float32),
        gripper=gripper.astype(np.float32),
        moving_start_x=float(object_xyz[0, 0]),
        moving_target_x=float(object_xyz[min(object_motion_end, frame_count - 1), 0]),
        moving_y=float(object_xyz[0, 1]),
        object_z=float(object_xyz[0, 2]),
        moving_speed_m_per_s=float(speed),
        grasp_start_progress=float(request.grasp_start_progress),
        reaction_delay_frames=int(request.reaction_delay_frames),
        grasp_anchor_x=float(object_xyz[attach_frame, 0]),
        contact_offset_xyz=contact_offset,
        attach_generated_frame=int(attach_frame),
        release_generated_frame=int(release_frame),
        grasp_start_trigger_x=float(object_xyz[arm_start_frame, 0]),
        grasp_attempt_frame=int(grasp_attempt_frame),
        grasp_success_frame=int(attach_frame),
        place_target_xyz=np.asarray(place_target_xyz, dtype=np.float32),
        env_state_machine_debug=debug,
    )
    setattr(ctx, "_loopbreaker_source_joint_replay_action", joint_action.astype(np.float32))
    return schedule


def _build_source_joint_replay_ee_placeholder(ctx, parsed: ParsedLoopBreakerPlasticboxSource, object_xyz: np.ndarray, joint_action: np.ndarray) -> np.ndarray:
    frame_count = int(object_xyz.shape[0])
    fallback = np.asarray([object_xyz[0, 0], object_xyz[0, 1], object_xyz[0, 2] + 0.12], dtype=np.float32)
    try:
        home = _programmatic_dynamic_home_pose_from_joint_action(ctx, joint_action[0])
        if home is not None and np.all(np.isfinite(home[0])):
            fallback = np.asarray(home[0], dtype=np.float32)
    except Exception:
        pass
    ee_xyz = np.repeat(fallback.reshape(1, 3), frame_count, axis=0).astype(np.float32)
    close_mid = np.where(np.asarray(joint_action[:, RIGHT_GRIPPER_INDEX], dtype=np.float32) < 0.5)[0]
    attach_frame = int(close_mid[0]) if close_mid.size > 0 else min(frame_count - 1, parsed.attach_frame)
    contact_offset = _resolve_programmatic_contact_offset(ctx, parsed, 1.0)
    start = np.asarray(ee_xyz[0], dtype=np.float32)
    contact = np.asarray(object_xyz[attach_frame] + contact_offset, dtype=np.float32)
    if attach_frame > 0:
        for frame_idx in range(attach_frame + 1):
            progress = float(frame_idx) / float(max(attach_frame, 1))
            smooth = progress * progress * (3.0 - 2.0 * progress)
            ee_xyz[frame_idx] = start + smooth * (contact - start)
    attached = np.where(np.arange(frame_count) >= attach_frame)[0]
    if attached.size > 0:
        ee_xyz[attached] = object_xyz[attached] + contact_offset.reshape(1, 3)
    return ee_xyz.astype(np.float32)


def _build_programmatic_schedule(ctx, parsed: ParsedLoopBreakerPlasticboxSource, request: LoopBreakerGenerationRequest) -> LoopBreakerSchedule:
    if _use_source_joint_replay_schedule(ctx):
        return _build_source_joint_replay_schedule(ctx, parsed, request)

    moving_start_x = float(request.moving_start_x)
    moving_y = _resolve_float_attr(ctx, "loopbreaker_moving_object_y", -0.25)
    moving_target_x = _resolve_float_attr(ctx, "loopbreaker_moving_object_target_x", 0.38)
    speed = max(abs(float(request.moving_speed_m_per_s)), 1e-6)
    object_z = _resolve_object_z(ctx, parsed)
    dt = max(float(parsed.frame_dt_s), 1e-6)
    direction = 1.0 if float(moving_target_x) >= float(moving_start_x) else -1.0
    grasp_trigger_x = _resolve_programmatic_grasp_anchor_x(ctx, moving_start_x, moving_target_x, float(request.grasp_start_progress))
    trigger_x_tol = _resolve_float_attr(ctx, "loopbreaker_grasp_start_x_tol", 0.01)

    hover_pre_grasp_dis = _resolve_float_attr(ctx, "loopbreaker_hover_pre_grasp_dis", 0.12)
    final_grasp_dis = _resolve_float_attr(ctx, "loopbreaker_final_grasp_dis", 0.002)
    hover_target_lead_time = _resolve_float_attr(ctx, "loopbreaker_dynamic_hover_target_lead_time", 0.25)
    follow_duration_max = _resolve_float_attr(ctx, "loopbreaker_dynamic_follow_duration_max", 6.5)
    stop_dist_eps = _resolve_float_attr(ctx, "loopbreaker_dynamic_stop_dist_eps", 0.008)
    motion_speed_eps = _resolve_float_attr(ctx, "loopbreaker_dynamic_motion_speed_eps", 0.004)
    follow_stride = max(_resolve_int_attr(ctx, "loopbreaker_dynamic_follow_update_stride", 1), 1)
    follow_max_step_xy = _resolve_float_attr(ctx, "loopbreaker_dynamic_follow_max_step_xy", 0.04)
    follow_deadband = _resolve_float_attr(ctx, "loopbreaker_dynamic_follow_deadband", 0.004)
    follow_lead_time = _resolve_float_attr(ctx, "loopbreaker_dynamic_follow_lead_time", 0.35)
    expert_move_max_xyz_step = max(_resolve_float_attr(ctx, "loopbreaker_expert_move_max_xyz_step", 0.008), 1e-6)
    expert_follow_move_max_xyz_step = max(_resolve_float_attr(ctx, "loopbreaker_expert_follow_move_max_xyz_step", 0.006), 1e-6)
    expert_min_move_frames = max(_resolve_int_attr(ctx, "loopbreaker_expert_min_move_frames", 4), 1)
    grasp_target_lead_time = _resolve_float_attr(ctx, "loopbreaker_dynamic_grasp_target_lead_time", 0.0)
    grasp_progress_min = _resolve_float_attr(ctx, "loopbreaker_dynamic_grasp_progress_min", 0.05)
    grasp_trigger_x_tol = _resolve_float_attr(ctx, "loopbreaker_dynamic_grasp_trigger_x", 0.06)
    grasp_trigger_y_tol = _resolve_float_attr(ctx, "loopbreaker_dynamic_grasp_trigger_y", 0.012)
    grasp_backoff = _resolve_float_attr(ctx, "loopbreaker_dynamic_grasp_target_backoff", 0.015)
    grasp_y_offset = _resolve_float_attr(ctx, "loopbreaker_dynamic_grasp_y_offset", -0.01)
    descend_steps = max(_resolve_int_attr(ctx, "loopbreaker_dynamic_descend_steps", 4), 1)
    descend_lead_time = _resolve_float_attr(ctx, "loopbreaker_dynamic_descend_lead_time", 0.30)
    descend_xy_max_step = _resolve_float_attr(ctx, "loopbreaker_dynamic_descend_xy_max_step", 0.03)
    descend_close_start = _resolve_float_attr(ctx, "loopbreaker_dynamic_descend_close_start", 0.25)
    descend_forward_offset = _resolve_float_attr(ctx, "loopbreaker_dynamic_descend_forward_offset", 0.01)
    descend_extra_depth = _resolve_float_attr(ctx, "loopbreaker_dynamic_descend_extra_depth", 0.012)
    fast_close_steps = max(_resolve_int_attr(ctx, "loopbreaker_fast_gripper_close_steps", 40), 1)
    gripper_hold_closed_value = float(np.clip(_resolve_float_attr(ctx, "loopbreaker_gripper_hold_closed_value", 0.12), 0.0, 1.0))
    post_grasp_wait_frames = max(1, int(round(_resolve_float_attr(ctx, "loopbreaker_post_grasp_wait", 0.12) / dt)))
    post_grasp_lift = _resolve_float_attr(ctx, "loopbreaker_post_grasp_lift", 0.12)
    grasp_success_lift_height = _resolve_float_attr(ctx, "loopbreaker_grasp_success_lift_height", 0.04)
    place_approach_clearance = _resolve_float_attr(ctx, "loopbreaker_place_approach_clearance", 0.04)
    place_release_z_offset = _resolve_float_attr(ctx, "loopbreaker_place_release_z_offset", 0.05)
    place_xy_step_max = _resolve_float_attr(ctx, "loopbreaker_place_xy_step_max", 0.035)
    place_z_step_max = _resolve_float_attr(ctx, "loopbreaker_place_z_step_max", 0.025)
    place_xy_reach_tol = _resolve_float_attr(ctx, "loopbreaker_place_xy_reach_tol", 0.008)
    place_z_reach_tol = _resolve_float_attr(ctx, "loopbreaker_place_z_reach_tol", 0.008)
    release_open_frames = max(_resolve_int_attr(ctx, "loopbreaker_release_open_frames", 12), 1)
    settle_frames = max(1, int(round((_resolve_float_attr(ctx, "loopbreaker_post_release_settle", 0.25) + _resolve_float_attr(ctx, "loopbreaker_post_release_settle_recheck", 0.10)) / dt)))
    recover_frames = max(_resolve_int_attr(ctx, "loopbreaker_recover_frames", 24), 1)

    dynamic_home_fallback_xyz = np.asarray([
        moving_start_x,
        moving_y + grasp_y_offset,
        object_z + hover_pre_grasp_dis,
    ], dtype=np.float32)
    dynamic_home_endpose = _programmatic_dynamic_home_endpose(
        ctx,
        parsed,
        fallback_xyz=dynamic_home_fallback_xyz,
    )
    source_seed_ee = np.asarray(dynamic_home_endpose[7:10], dtype=np.float32)
    if not np.all(np.isfinite(source_seed_ee)) or float(np.linalg.norm(source_seed_ee)) < 1e-5:
        source_seed_ee = dynamic_home_fallback_xyz.copy()
    source_home_ee = source_seed_ee.copy()

    stage_names: list[str] = []
    object_xyz_rows: list[np.ndarray] = []
    ee_xyz_rows: list[np.ndarray] = []
    gripper_rows: list[float] = []
    debug: dict[str, Any] = {
        "state_machine": "loopbreaker_expert_timed_randomized_v1" if _use_expert_timed_randomized_schedule(ctx) else "loopbreaker_env_reference_offline_v2",
        "source_timing_authority": bool(_use_expert_timed_randomized_schedule(ctx)),
        "grasp_start_trigger_x": float(grasp_trigger_x),
        "motion_direction": float(direction),
        "dynamic_wait_home_endpose_xyz": np.asarray(source_seed_ee, dtype=np.float32).astype(float).tolist(),
        "dynamic_wait_home_joint_action": _programmatic_dynamic_wait_joint_action().astype(float).tolist(),
        "failures": [],
    }

    object_current = np.asarray([moving_start_x, moving_y, object_z], dtype=np.float32)
    ee_current = np.asarray(source_seed_ee, dtype=np.float32).copy()
    gripper_current = 1.0
    motion_active = True
    motion_frozen = False
    attached = False
    object_from_ee: np.ndarray | None = None
    grasp_attempt_frame = -1
    grasp_success_frame = -1
    release_generated_frame = -1

    def append_frame(stage_name: str, *, sync_attached: bool = True) -> int:
        nonlocal object_current
        if sync_attached and attached and object_from_ee is not None:
            object_current = np.asarray(ee_current + object_from_ee, dtype=np.float32)
        stage_names.append(str(stage_name))
        object_xyz_rows.append(np.asarray(object_current, dtype=np.float32).copy())
        ee_xyz_rows.append(np.asarray(ee_current, dtype=np.float32).copy())
        gripper_rows.append(float(gripper_current))
        return len(stage_names) - 1

    def fail(reason: str) -> None:
        debug["failures"].append(str(reason))
        raise RuntimeError(f"IK_FAIL:loopbreaker_env_state_machine:{reason}")

    def has_reached_grasp_start_trigger() -> bool:
        x = float(object_current[0])
        if direction > 0.0:
            return x >= float(grasp_trigger_x) - float(trigger_x_tol)
        return x <= float(grasp_trigger_x) + float(trigger_x_tol)

    def current_object_velocity() -> np.ndarray:
        if motion_active and not motion_frozen and not attached:
            return np.asarray([direction * speed, 0.0, 0.0], dtype=np.float32)
        return np.zeros((3,), dtype=np.float32)

    def advance_moving_object() -> bool:
        nonlocal object_current, motion_active, motion_frozen
        if attached or not motion_active or motion_frozen:
            return False
        next_x = float(object_current[0]) + float(direction) * float(speed) * float(dt)
        reached_end = (direction > 0.0 and next_x >= moving_target_x) or (direction < 0.0 and next_x <= moving_target_x)
        if reached_end:
            object_current[0] = float(moving_target_x)
            motion_active = False
            motion_frozen = True
            return True
        object_current[0] = float(next_x)
        return False

    def clip_xy_step(delta_xy: np.ndarray, max_step: float) -> np.ndarray:
        delta = np.asarray(delta_xy, dtype=np.float32).reshape(2)
        norm = float(np.linalg.norm(delta))
        if norm > float(max_step) and norm > 1e-8:
            delta = delta * (float(max_step) / norm)
        return np.asarray(delta, dtype=np.float32)

    def move_ee_towards(
        target_xyz: np.ndarray,
        stage_name: str,
        *,
        max_xyz_step: float | None = None,
        min_frames: int | None = None,
        advance_object_each_frame: bool = True,
        gripper_target: float | None = None,
        stop_on_attach: bool = False,
    ) -> bool:
        nonlocal ee_current, gripper_current
        target = np.asarray(target_xyz, dtype=np.float32).reshape(3)
        start = np.asarray(ee_current, dtype=np.float32).copy()
        delta = np.asarray(target - start, dtype=np.float32)
        dist = float(np.linalg.norm(delta))
        step = float(max_xyz_step if max_xyz_step is not None else expert_move_max_xyz_step)
        frames = max(int(min_frames if min_frames is not None else expert_min_move_frames), 1)
        if dist > 1e-8:
            frames = max(frames, int(np.ceil(dist / max(step, 1e-6))))
        gripper_start = float(gripper_current)
        for local_idx in range(frames):
            progress = float(local_idx + 1) / float(max(frames, 1))
            smooth = progress * progress * (3.0 - 2.0 * progress)
            ee_current[:] = start + smooth * delta
            if gripper_target is not None:
                gripper_current = float(gripper_start + smooth * (float(gripper_target) - gripper_start))
            if advance_object_each_frame:
                advance_moving_object()
            append_frame(stage_name)
            if stop_on_attach and attach_if_surrogate_passes():
                return True
        return False

    def attach_if_surrogate_passes() -> bool:
        nonlocal attached, motion_active, motion_frozen, object_from_ee, grasp_success_frame
        if attached:
            return True
        ok, metrics = _env_contact_release_surrogate(ctx, object_current, ee_current, gripper_current)
        debug["last_contact_release_surrogate"] = metrics
        if not ok:
            return False
        attached = True
        motion_active = False
        motion_frozen = True
        object_from_ee = np.asarray(object_current - ee_current, dtype=np.float32)
        grasp_success_frame = len(stage_names) - 1
        debug["grasp_success_frame"] = int(grasp_success_frame)
        debug["object_from_ee_after_attach"] = object_from_ee.astype(float).tolist()
        return True

    append_frame("start_object_motion")
    startup_frames = max(1, int(np.ceil(max(2.0 * dt, 0.01) / dt)))
    for _ in range(startup_frames):
        advance_moving_object()
        append_frame("start_object_motion")

    wait_remain_dist = max(0.0, abs(float(grasp_trigger_x) - float(object_current[0])))
    wait_sec = float(np.clip(wait_remain_dist / max(speed, 1e-6) + 0.8, 2.0, 8.0))
    wait_steps = max(1, int(np.ceil(wait_sec / dt)))
    wait_step_idx = 0
    while not has_reached_grasp_start_trigger() and wait_step_idx < wait_steps:
        reached_end = advance_moving_object()
        append_frame("wait_grasp_start_trigger")
        wait_step_idx += 1
        if reached_end and not has_reached_grasp_start_trigger():
            break
    debug["wait_grasp_start_steps"] = int(wait_step_idx)
    if not has_reached_grasp_start_trigger():
        fail("wait_grasp_start_trigger_failed")

    hover_xy = np.asarray(object_current[:2], dtype=np.float32).copy()
    hover_xy[0] = float(hover_xy[0] + direction * speed * hover_target_lead_time)
    hover_xy[0] = float(min(hover_xy[0], moving_target_x) if direction > 0.0 else max(hover_xy[0], moving_target_x))
    hover_xy[1] = float(moving_y + grasp_y_offset)
    hover_target = np.asarray([hover_xy[0], hover_xy[1], object_z + hover_pre_grasp_dis], dtype=np.float32)
    hover_start = ee_current.copy()
    configured_hover_frames = _resolve_int_attr(ctx, "loopbreaker_hover_pregrasp_frames", 0)
    if configured_hover_frames > 0:
        hover_frames = configured_hover_frames
    else:
        hover_dist = float(np.linalg.norm(hover_target - hover_start))
        hover_frames = int(np.clip(np.ceil(hover_dist / max(follow_max_step_xy, 0.01)), 8, 48))
    move_ee_towards(
        hover_target,
        "hover_pre_grasp",
        max_xyz_step=expert_move_max_xyz_step,
        min_frames=hover_frames,
        advance_object_each_frame=True,
    )

    planner_start_xy = np.asarray(object_current[:2], dtype=np.float32).copy()
    dynamic_target_xy = np.asarray([moving_target_x, moving_y], dtype=np.float32)
    delta_xy = dynamic_target_xy - planner_start_xy
    target_dist = float(np.linalg.norm(delta_xy))
    if target_dist < 1e-6:
        fail("cyclemanip_heuristic_planner_target_dist")
    direction_xy = delta_xy / max(target_dist, 1e-8)
    duration = max(1.6, min(float(follow_duration_max), target_dist / max(speed, 1e-6) + 0.8))
    planner_steps = max(90, int(np.ceil(duration / dt)))
    planner_steps = min(planner_steps, max(_resolve_int_attr(ctx, "loopbreaker_attempt_step_limit", 1200) - len(stage_names), 1))
    delay_steps = max(int(request.reaction_delay_frames), 0)
    debug.update({
        "planner_steps": int(planner_steps),
        "planner_delay_steps": int(delay_steps),
        "dynamic_target_xy": dynamic_target_xy.astype(float).tolist(),
        "planner_start_xy": planner_start_xy.astype(float).tolist(),
        "target_dist": float(target_dist),
    })

    for planner_i in range(planner_steps):
        cur_xy = np.asarray(object_current[:2], dtype=np.float32).copy()
        block_vel = current_object_velocity()
        traveled = float(np.dot(cur_xy - planner_start_xy, direction_xy))
        remain = float(target_dist - traveled)
        block_speed = float(np.linalg.norm(block_vel[:2]))
        target_err_norm = float(np.linalg.norm(dynamic_target_xy - cur_xy))
        progress = float(np.clip(traveled / max(target_dist, 1e-6), 0.0, 1.0))
        reached_target = bool(
            target_err_norm <= float(stop_dist_eps)
            or (remain <= float(stop_dist_eps) and block_speed <= float(motion_speed_eps))
        )

        if planner_i >= delay_steps and planner_i % follow_stride == 0:
            predicted_xy = cur_xy + follow_lead_time * block_vel[:2]
            predicted_xy[1] = float(predicted_xy[1] + grasp_y_offset)
            follow_xy = np.asarray(predicted_xy - ee_current[:2], dtype=np.float32)
            if float(np.linalg.norm(follow_xy)) < float(follow_deadband):
                follow_xy = np.zeros((2,), dtype=np.float32)
            else:
                follow_xy = clip_xy_step(follow_xy, follow_max_step_xy)
            if float(np.linalg.norm(follow_xy)) >= float(follow_deadband):
                move_target = np.asarray([ee_current[0] + follow_xy[0], ee_current[1] + follow_xy[1], object_z + hover_pre_grasp_dis], dtype=np.float32)
                move_ee_towards(
                    move_target,
                    "cyclemanip_heuristic_planner",
                    max_xyz_step=expert_follow_move_max_xyz_step,
                    min_frames=expert_min_move_frames,
                    advance_object_each_frame=True,
                )
            cur_xy = np.asarray(object_current[:2], dtype=np.float32).copy()
            block_vel = current_object_velocity()
            traveled = float(np.dot(cur_xy - planner_start_xy, direction_xy))
            remain = float(target_dist - traveled)
            block_speed = float(np.linalg.norm(block_vel[:2]))
            target_err_norm = float(np.linalg.norm(dynamic_target_xy - cur_xy))
            progress = float(np.clip(traveled / max(target_dist, 1e-6), 0.0, 1.0))
            reached_target = bool(
                target_err_norm <= float(stop_dist_eps)
                or (remain <= float(stop_dist_eps) and block_speed <= float(motion_speed_eps))
            )
            debug["last_follow"] = {
                "planner_i": int(planner_i),
                "progress": float(progress),
                "predicted_xy": predicted_xy.astype(float).tolist(),
                "follow_xy": follow_xy.astype(float).tolist(),
                "ee_xy": ee_current[:2].astype(float).tolist(),
            }

        frame_idx = append_frame("cyclemanip_heuristic_planner")

        if progress >= grasp_progress_min:
            grasp_target_xy = cur_xy + grasp_target_lead_time * block_vel[:2]
            grasp_target_xy[0] = float(grasp_target_xy[0] - direction * grasp_backoff)
            grasp_target_xy[1] = float(grasp_target_xy[1] + grasp_y_offset)
            grasp_err_xy = np.asarray(grasp_target_xy - ee_current[:2], dtype=np.float32)
            debug["last_grasp_trigger_check"] = {
                "frame_idx": int(frame_idx),
                "planner_i": int(planner_i),
                "progress": float(progress),
                "grasp_target_xy": grasp_target_xy.astype(float).tolist(),
                "grasp_err_xy": grasp_err_xy.astype(float).tolist(),
            }
            if abs(float(grasp_err_xy[0])) <= float(grasp_trigger_x_tol) and abs(float(grasp_err_xy[1])) <= float(grasp_trigger_y_tol):
                grasp_attempt_frame = int(frame_idx)
                debug["grasp_attempt_frame"] = int(grasp_attempt_frame)
                debug["grasp_attempt_planner_i"] = int(planner_i)
                start_pose = ee_current.copy()
                total_descend = max(float(hover_pre_grasp_dis) - float(final_grasp_dis), 0.0)
                final_z = float(start_pose[2] - total_descend - descend_extra_depth)

                for descend_step in range(descend_steps):
                    cur_obj = np.asarray(object_current, dtype=np.float32).copy()
                    block_vel = current_object_velocity()
                    descend_target_xy = np.asarray(cur_obj[:2], dtype=np.float32) + descend_lead_time * block_vel[:2]
                    descend_target_xy[0] = float(descend_target_xy[0] - direction * grasp_backoff + direction * descend_forward_offset)
                    descend_target_xy[1] = float(descend_target_xy[1] + grasp_y_offset)
                    center_err_xy = descend_target_xy - ee_current[:2]
                    center_err_xy = clip_xy_step(center_err_xy, descend_xy_max_step)
                    descend_target = np.asarray(ee_current, dtype=np.float32).copy()
                    descend_target[:2] = descend_target[:2] + center_err_xy
                    descend_progress = float(descend_step + 1) / float(max(descend_steps, 1))
                    descend_target[2] = float(max(final_z, start_pose[2] - descend_progress * total_descend))
                    gripper_target = 1.0
                    if descend_progress >= descend_close_start:
                        close_progress = (descend_progress - descend_close_start) / max(1.0 - descend_close_start, 1e-6)
                        gripper_target = float(np.clip(1.0 - close_progress * (1.0 - gripper_hold_closed_value), gripper_hold_closed_value, 1.0))
                    if move_ee_towards(
                        descend_target,
                        "grasp_while_moving",
                        max_xyz_step=expert_follow_move_max_xyz_step,
                        min_frames=expert_min_move_frames,
                        advance_object_each_frame=True,
                        gripper_target=gripper_target,
                        stop_on_attach=True,
                    ):
                        break

                if not attached:
                    close_start = float(gripper_current)
                    for close_idx in range(fast_close_steps):
                        close_progress = float(close_idx + 1) / float(max(fast_close_steps, 1))
                        gripper_current = float(np.clip(close_start + close_progress * (gripper_hold_closed_value - close_start), gripper_hold_closed_value, 1.0))
                        advance_moving_object()
                        append_frame("grasp_while_moving")
                        if attach_if_surrogate_passes():
                            break

                if not attached:
                    fail("grasp_while_moving_no_contact_release")

                if gripper_current > gripper_hold_closed_value:
                    close_start = float(gripper_current)
                    for close_idx in range(fast_close_steps):
                        close_progress = float(close_idx + 1) / float(max(fast_close_steps, 1))
                        gripper_current = float(np.clip(close_start + close_progress * (gripper_hold_closed_value - close_start), gripper_hold_closed_value, 1.0))
                        append_frame("grasp_close_settle")

                gripper_current = gripper_hold_closed_value
                for _ in range(post_grasp_wait_frames):
                    append_frame("grasp_attach")
                break

        if attached:
            break
        if reached_target:
            break
        advance_moving_object()

    if not attached:
        fail("target_reached_before_grasp")

    lift_start_object_z = float(object_current[2])
    lift_frames = max(4, int(np.ceil(post_grasp_lift / 0.01)))
    lift_start_ee = ee_current.copy()
    lift_target_ee = np.asarray(lift_start_ee, dtype=np.float32).copy()
    lift_target_ee[2] = float(lift_start_ee[2] + post_grasp_lift)
    gripper_current = gripper_hold_closed_value
    move_ee_towards(
        lift_target_ee,
        "lift",
        max_xyz_step=expert_move_max_xyz_step,
        min_frames=lift_frames,
        advance_object_each_frame=False,
        gripper_target=gripper_hold_closed_value,
    )
    object_lift_height = float(object_current[2] - lift_start_object_z)
    debug["post_lift_delta_z"] = float(object_lift_height)
    if object_lift_height <= float(grasp_success_lift_height):
        fail("grasp_failed_to_lift")

    place_target_xyz = _resolve_programmatic_place_object_xyz(ctx, parsed)
    release_ee_xyz = np.asarray(place_target_xyz - object_from_ee, dtype=np.float32)
    release_ee_xyz[2] = float(release_ee_xyz[2] + place_release_z_offset)
    approach_ee_xyz = release_ee_xyz.copy()
    approach_ee_xyz[2] = float(approach_ee_xyz[2] + place_approach_clearance)
    pre_align_target_z = max(float(approach_ee_xyz[2]), float(ee_current[2]))

    def move_z_to(target_z: float, stage_name: str, max_iter: int = 40) -> None:
        for _ in range(max_iter):
            delta_z = float(target_z - ee_current[2])
            if abs(delta_z) <= float(place_z_reach_tol):
                return
            step_z = float(np.clip(delta_z, -place_z_step_max, place_z_step_max))
            target_step = np.asarray(ee_current, dtype=np.float32).copy()
            target_step[2] = float(ee_current[2] + step_z)
            move_ee_towards(
                target_step,
                stage_name,
                max_xyz_step=expert_move_max_xyz_step,
                min_frames=expert_min_move_frames,
                advance_object_each_frame=False,
                gripper_target=gripper_current,
            )
        if abs(float(target_z - ee_current[2])) > max(float(place_z_reach_tol), float(place_z_step_max) * 0.5):
            fail(f"{stage_name}_step_budget")

    def move_xy_to(target_xy: np.ndarray, stage_name: str, max_iter: int = 60) -> None:
        target_xy_arr = np.asarray(target_xy, dtype=np.float32).reshape(2)
        for _ in range(max_iter):
            delta_xy = target_xy_arr - ee_current[:2]
            remain_xy = float(np.linalg.norm(delta_xy))
            if remain_xy <= float(place_xy_reach_tol):
                return
            target_step = np.asarray(ee_current, dtype=np.float32).copy()
            target_step[:2] = target_step[:2] + clip_xy_step(delta_xy, place_xy_step_max)
            move_ee_towards(
                target_step,
                stage_name,
                max_xyz_step=expert_move_max_xyz_step,
                min_frames=expert_min_move_frames,
                advance_object_each_frame=False,
                gripper_target=gripper_current,
            )
        if float(np.linalg.norm(target_xy_arr - ee_current[:2])) > max(float(place_xy_reach_tol), float(place_xy_step_max) * 0.5):
            fail(f"{stage_name}_step_budget")

    gripper_current = gripper_hold_closed_value
    move_z_to(pre_align_target_z, "place_raise_clearance")
    ee_current[2] = float(pre_align_target_z)
    move_xy_to(release_ee_xyz[:2], "place_align_xy")
    move_z_to(float(release_ee_xyz[2]), "place_descend_small")

    release_start_object = np.asarray(ee_current + object_from_ee, dtype=np.float32)
    release_generated_frame = len(stage_names)
    for open_idx in range(release_open_frames):
        progress = float(open_idx + 1) / float(max(release_open_frames, 1))
        gripper_current = float(np.clip(gripper_hold_closed_value + progress * (1.0 - gripper_hold_closed_value), gripper_hold_closed_value, 1.0))
        object_current = np.asarray(release_start_object + progress * (place_target_xyz - release_start_object), dtype=np.float32)
        append_frame("place_open_gripper", sync_attached=False)
    attached = False
    object_from_ee = None
    object_current = np.asarray(place_target_xyz, dtype=np.float32).copy()
    gripper_current = 1.0

    for _ in range(settle_frames):
        append_frame("place_settle_wait", sync_attached=False)

    retreat_target = np.asarray(ee_current, dtype=np.float32).copy()
    retreat_target[2] = float(ee_current[2] + 0.08)
    retreat_frames = max(4, int(np.ceil(abs(float(retreat_target[2]) - float(ee_current[2])) / max(expert_move_max_xyz_step, 1e-6))))
    move_ee_towards(
        retreat_target,
        "retreat_after_place",
        max_xyz_step=expert_move_max_xyz_step,
        min_frames=retreat_frames,
        advance_object_each_frame=False,
        gripper_target=gripper_current,
    )

    move_ee_towards(
        source_home_ee,
        "return_selected_arm_to_origin",
        max_xyz_step=expert_move_max_xyz_step,
        min_frames=recover_frames,
        advance_object_each_frame=False,
        gripper_target=gripper_current,
    )
    append_frame("completed", sync_attached=False)

    object_xyz = np.asarray(object_xyz_rows, dtype=np.float32)
    ee_xyz = np.asarray(ee_xyz_rows, dtype=np.float32)
    gripper = np.asarray(gripper_rows, dtype=np.float32)
    ee_rpy = _build_programmatic_rpy_schedule(ctx, parsed, int(ee_xyz.shape[0]), prefer_expert_top_down=True)
    attach_frame = int(grasp_success_frame)
    if attach_frame < 0:
        fail("missing_attach_frame")
    if release_generated_frame < 0:
        release_generated_frame = int(ee_xyz.shape[0] - 1)

    debug.update({
        "generated_frame_count": int(ee_xyz.shape[0]),
        "grasp_attempt_frame": int(grasp_attempt_frame),
        "grasp_success_frame": int(grasp_success_frame),
        "release_generated_frame": int(release_generated_frame),
        "place_target_xyz": np.asarray(place_target_xyz, dtype=np.float32).astype(float).tolist(),
    })

    return LoopBreakerSchedule(
        stage_names=stage_names,
        object_xyz=object_xyz,
        ee_xyz=ee_xyz,
        ee_rpy=np.asarray(ee_rpy, dtype=np.float32),
        gripper=gripper,
        moving_start_x=float(moving_start_x),
        moving_target_x=float(moving_target_x),
        moving_y=float(moving_y),
        object_z=float(object_z),
        moving_speed_m_per_s=float(speed),
        grasp_start_progress=float(request.grasp_start_progress),
        reaction_delay_frames=int(request.reaction_delay_frames),
        grasp_anchor_x=float(object_xyz[attach_frame, 0]),
        contact_offset_xyz=np.asarray(ee_xyz[attach_frame] - object_xyz[attach_frame], dtype=np.float32),
        attach_generated_frame=int(attach_frame),
        release_generated_frame=int(release_generated_frame),
        grasp_start_trigger_x=float(grasp_trigger_x),
        grasp_attempt_frame=int(grasp_attempt_frame),
        grasp_success_frame=int(grasp_success_frame),
        place_target_xyz=np.asarray(place_target_xyz, dtype=np.float32),
        env_state_machine_debug=debug,
    )


def _env_contact_release_surrogate(ctx, object_xyz: np.ndarray, ee_xyz: np.ndarray, gripper_value: float) -> tuple[bool, dict[str, Any]]:
    object_arr = np.asarray(object_xyz, dtype=np.float32).reshape(3)
    ee_arr = np.asarray(ee_xyz, dtype=np.float32).reshape(3)
    gap = object_arr - ee_arr
    gap_xy = float(np.linalg.norm(gap[:2]))
    gap_z = float(gap[2])
    gripper_closed = bool(float(gripper_value) <= _resolve_float_attr(ctx, "loopbreaker_contact_release_gripper_max", 0.20))
    geom_xy_tol = _resolve_float_attr(ctx, "loopbreaker_eval_contact_release_geom_xy_tol", 0.016)
    geom_z_tol = _resolve_float_attr(ctx, "loopbreaker_eval_contact_release_geom_z_tol", 0.022)
    near_geometry = bool(gap_xy <= float(geom_xy_tol) and abs(gap_z) <= float(geom_z_tol))
    return bool(gripper_closed and near_geometry), {
        "gripper": float(gripper_value),
        "gripper_closed": bool(gripper_closed),
        "gap_xy": float(gap_xy),
        "gap_z": float(gap_z),
        "geom_xy_tol": float(geom_xy_tol),
        "geom_z_tol": float(geom_z_tol),
        "near_grasp_geometry": bool(near_geometry),
    }


def _resolve_programmatic_grasp_anchor_x(ctx, moving_start_x: float, moving_target_x: float, grasp_progress: float) -> float:
    progress = float(np.clip(grasp_progress, 0.0, 1.0))
    predicted_x = float(moving_start_x) + progress * (float(moving_target_x) - float(moving_start_x))
    min_x = _resolve_float_attr(ctx, "loopbreaker_grasp_anchor_x_min", min(float(moving_start_x), float(moving_target_x)))
    max_x = _resolve_float_attr(ctx, "loopbreaker_grasp_anchor_x_max", max(float(moving_start_x), float(moving_target_x)))
    if max_x < min_x:
        min_x, max_x = max_x, min_x
    return float(np.clip(predicted_x, min_x, max_x))


def _resolve_programmatic_contact_offset(ctx, parsed: ParsedLoopBreakerPlasticboxSource, direction: float) -> np.ndarray:
    backoff = _resolve_float_attr(ctx, "loopbreaker_dynamic_grasp_target_backoff", 0.015)
    forward_offset = _resolve_float_attr(ctx, "loopbreaker_dynamic_descend_forward_offset", 0.01)
    y_offset = _resolve_float_attr(ctx, "loopbreaker_dynamic_grasp_y_offset", -0.01)
    fallback = np.asarray([float(direction) * (-float(backoff) + float(forward_offset)), float(y_offset), 0.035], dtype=np.float32)
    source_contact = _resolve_static_source_contact_offset(parsed)
    if source_contact is None:
        return fallback
    source_contact = np.asarray(source_contact, dtype=np.float32)
    if not np.all(np.isfinite(source_contact)) or float(np.linalg.norm(source_contact)) < 1e-5:
        return fallback
    source_contact[0] = fallback[0]
    source_contact[1] = fallback[1]
    return source_contact


def _resolve_static_source_contact_offset(parsed: ParsedLoopBreakerPlasticboxSource) -> np.ndarray | None:
    end_pose = np.asarray(parsed.end_pose, dtype=np.float32)
    if end_pose.ndim != 2 or end_pose.shape[1] < 10 or end_pose.shape[0] == 0:
        return None
    contact_frame = int(np.clip(parsed.attach_frame, 0, end_pose.shape[0] - 1))
    ee_xyz = np.asarray(end_pose[contact_frame, 7:10], dtype=np.float32)
    obj_xyz = _source_object_xyz_at(parsed, contact_frame)
    if not np.all(np.isfinite(ee_xyz)) or float(np.linalg.norm(ee_xyz)) < 1e-5:
        return None
    return ee_xyz - obj_xyz


def _resolve_programmatic_place_object_xyz(ctx, parsed: ParsedLoopBreakerPlasticboxSource) -> np.ndarray:
    target_pose = np.asarray(parsed.target_box_pose, dtype=np.float32).reshape(7)
    x_offset = _resolve_float_attr(ctx, "loopbreaker_place_object_x_offset", 0.0)
    y_offset = _resolve_float_attr(ctx, "loopbreaker_place_object_y_offset", 0.0)
    z_offset = _resolve_float_attr(ctx, "loopbreaker_place_object_z_offset", 0.055)
    return np.asarray([target_pose[0] + x_offset, target_pose[1] + y_offset, target_pose[2] + z_offset], dtype=np.float32)


def _expert_right_top_down_little_left_rpy() -> np.ndarray:
    return ik_utils.rot_to_euler_xyz(ik_utils.quat2mat(EXPERT_RIGHT_TOP_DOWN_LITTLE_LEFT_QUAT_WXYZ)).astype(np.float32)


def _source_joint_fk_expert_grasp_rpy(ctx, parsed: ParsedLoopBreakerPlasticboxSource) -> np.ndarray | None:
    joint_action = np.asarray(parsed.joint_action, dtype=np.float32)
    if joint_action.ndim != 2 or joint_action.shape[1] <= RIGHT_GRIPPER_INDEX or joint_action.shape[0] == 0:
        return None
    gripper = np.asarray(joint_action[:, RIGHT_GRIPPER_INDEX], dtype=np.float32).reshape(-1)
    close_start_candidates = np.where(gripper < _resolve_float_attr(ctx, "loopbreaker_expert_gripper_close_start_threshold", 0.95))[0]
    close_mid_candidates = np.where(gripper < _resolve_float_attr(ctx, "loopbreaker_expert_gripper_attach_threshold", 0.5))[0]
    close_done_candidates = np.where(gripper < _resolve_float_attr(ctx, "loopbreaker_expert_gripper_closed_threshold", 0.05))[0]
    if close_mid_candidates.size == 0:
        return None
    start = int(close_start_candidates[0] if close_start_candidates.size > 0 else max(int(close_mid_candidates[0]) - 8, 0))
    end = int(close_done_candidates[0] if close_done_candidates.size > 0 else close_mid_candidates[0])
    if end < start:
        start, end = end, start
    window_frames = list(range(max(start, 0), min(end + 1, joint_action.shape[0])))
    if not window_frames:
        window_frames = [int(np.clip(close_mid_candidates[0], 0, joint_action.shape[0] - 1))]

    rpy_rows: list[np.ndarray] = []
    for frame_idx in window_frames:
        pose = _programmatic_dynamic_home_pose_from_joint_action(ctx, joint_action[int(frame_idx)])
        if pose is None:
            continue
        rpy = np.asarray(pose[1], dtype=np.float32).reshape(3)
        if np.all(np.isfinite(rpy)):
            rpy_rows.append(rpy)
    if not rpy_rows:
        return None
    rpy_arr = np.asarray(rpy_rows, dtype=np.float32)
    return np.median(rpy_arr, axis=0).astype(np.float32)


def _source_rpy_looks_like_placeholder(rpy: np.ndarray) -> bool:
    arr = np.asarray(rpy, dtype=np.float32).reshape(-1, 3)
    if arr.shape[0] == 0 or not np.all(np.isfinite(arr)):
        return True
    spread = np.nanmax(arr, axis=0) - np.nanmin(arr, axis=0)
    median = np.nanmedian(arr, axis=0)
    zero_like = bool(float(np.linalg.norm(median)) < 1e-5)
    yaw_only_home = bool(abs(float(median[0])) < 1e-3 and abs(float(median[1])) < 1e-3 and abs(abs(float(median[2])) - np.pi / 2.0) < 1e-2)
    constant_like = bool(float(np.linalg.norm(spread)) < 1e-3)
    return constant_like and (zero_like or yaw_only_home)


def _build_programmatic_rpy_schedule(ctx, parsed: ParsedLoopBreakerPlasticboxSource, frame_count: int, *, prefer_expert_top_down: bool = False) -> np.ndarray:
    if not prefer_expert_top_down:
        end_pose = np.asarray(parsed.end_pose, dtype=np.float32)
        if end_pose.ndim == 2 and end_pose.shape[1] >= 13 and end_pose.shape[0] > 0:
            rpy = np.asarray(end_pose[min(parsed.attach_frame, end_pose.shape[0] - 1), 10:13], dtype=np.float32)
            all_rpy = np.asarray(end_pose[: min(int(frame_count), end_pose.shape[0]), 10:13], dtype=np.float32)
            if np.all(np.isfinite(rpy)) and float(np.linalg.norm(rpy)) > 1e-6 and not _source_rpy_looks_like_placeholder(all_rpy):
                return np.repeat(rpy.reshape(1, 3), int(frame_count), axis=0).astype(np.float32)
    expert_rpy = _source_joint_fk_expert_grasp_rpy(ctx, parsed)
    if expert_rpy is None:
        expert_rpy = _expert_right_top_down_little_left_rpy()
    return np.repeat(np.asarray(expert_rpy, dtype=np.float32).reshape(1, 3), int(frame_count), axis=0).astype(np.float32)


def _synthesize_programmatic_robot_action(ctx, parsed: ParsedLoopBreakerPlasticboxSource, schedule: LoopBreakerSchedule) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    frame_count = int(schedule.ee_xyz.shape[0])
    if _use_source_joint_replay_schedule(ctx):
        replay_action = np.asarray(getattr(ctx, "_loopbreaker_source_joint_replay_action", parsed.joint_action), dtype=np.float32)
        if replay_action.ndim != 2 or replay_action.shape[0] < frame_count or replay_action.shape[1] < 14:
            raise RuntimeError("IK_FAIL:loopbreaker_source_joint_replay:joint_action_shape_invalid")
        joint_action = replay_action[:frame_count, :14].astype(np.float32).copy()
        end_pose = _source_joint_replay_endpose(ctx, parsed, schedule, joint_action)
        meta = {
            "schedule_authority": "loopbreaker_source_joint_replay",
            "source_joint_action_authority": True,
            "ik_requested": False,
            "ik_ok": True,
            "motion_plan_requested": False,
            "motion_plan_output_applied_to_schedule": False,
            "dynamic_wait_frame_count": int(np.count_nonzero(_programmatic_wait_stage_mask(schedule))),
        }
        return end_pose.astype(np.float32), joint_action.astype(np.float32), meta

    frame_count = int(schedule.ee_xyz.shape[0])
    dynamic_home_endpose = _programmatic_dynamic_home_endpose(
        ctx,
        parsed,
        fallback_xyz=np.asarray(schedule.ee_xyz[0], dtype=np.float32),
    )
    end_pose = np.repeat(dynamic_home_endpose.reshape(1, 14), frame_count, axis=0).astype(np.float32)
    end_pose[:, 7:10] = np.asarray(schedule.ee_xyz, dtype=np.float32)
    end_pose[:, 10:13] = np.asarray(schedule.ee_rpy, dtype=np.float32)
    end_pose[:, LEFT_GRIPPER_INDEX] = 1.0
    end_pose[:, RIGHT_GRIPPER_INDEX] = np.asarray(schedule.gripper, dtype=np.float32)
    wait_joint = _programmatic_dynamic_wait_joint_action()
    seed_joint = wait_joint.copy()
    joint_action = np.repeat(seed_joint.reshape(1, 14), frame_count, axis=0).astype(np.float32)
    joint_action[:, RIGHT_GRIPPER_INDEX] = np.asarray(schedule.gripper, dtype=np.float32)
    wait_mask = _programmatic_wait_stage_mask(schedule)
    diagnostic_motion_plan_enabled = bool(_resolve_bool_attr(ctx, "loopbreaker_diagnostic_motion_plan_enabled", False))
    meta: dict[str, Any] = {
        "schedule_authority": "loopbreaker_expert_timed_randomized" if _use_expert_timed_randomized_schedule(ctx) else "loopbreaker_env_reference_state_machine",
        "source_timing_authority": bool(_use_expert_timed_randomized_schedule(ctx)),
        "motion_plan_requested": bool(diagnostic_motion_plan_enabled),
        "motion_plan_output_applied_to_schedule": False,
        "ik_requested": True,
        "dynamic_wait_home_joint_action": wait_joint.astype(float).tolist(),
        "dynamic_wait_frame_count": int(np.count_nonzero(wait_mask)),
    }
    if diagnostic_motion_plan_enabled:
        try:
            plan_result = motion_plan_adapter.plan_xyz_schedule(
                ctx=ctx,
                active_arm="right",
                target_xyz_schedule=np.asarray(schedule.ee_xyz, dtype=np.float32),
                target_rpy_schedule=np.asarray(schedule.ee_rpy, dtype=np.float32),
                seed_endpose_row=np.asarray(dynamic_home_endpose, dtype=np.float32),
                anchor_xyz=np.asarray(schedule.ee_xyz[0], dtype=np.float32),
                include_anchor_frame=True,
                metadata={
                    "stage": "env_state_machine_diagnostic",
                    "mode": "loopbreaker_env_reference_state_machine_no_replay",
                    "attach_frame": int(schedule.attach_generated_frame),
                    "release_frame": int(schedule.release_generated_frame),
                },
            )
            meta["motion_plan_ok"] = bool(plan_result.ok)
            meta["motion_plan_meta"] = dict(plan_result.meta)
            if plan_result.ok and np.asarray(plan_result.xyz_schedule).shape == schedule.ee_xyz.shape:
                meta["motion_plan_xyz_preview_shape"] = list(np.asarray(plan_result.xyz_schedule).shape)
        except Exception as exc:
            meta["motion_plan_ok"] = False
            meta["motion_plan_error"] = repr(exc)
    else:
        meta["motion_plan_ok"] = False
        meta["motion_plan_meta"] = {"reason": "disabled_diagnostic_only"}
    try:
        vector, _parts = ctx._synth_joint_action_vector_from_endpose(end_pose[:, :13], init_qpos=seed_joint, active_arm="right")
        vector = np.asarray(vector, dtype=np.float32)
        if vector.ndim == 2 and vector.shape[0] == frame_count and vector.shape[1] >= 14:
            vector[:, LEFT_ARM_SLICE] = joint_action[:, LEFT_ARM_SLICE]
            vector[:, LEFT_GRIPPER_INDEX] = joint_action[:, LEFT_GRIPPER_INDEX]
            vector[:, RIGHT_GRIPPER_INDEX] = np.asarray(schedule.gripper, dtype=np.float32)
            joint_action = vector[:, :14]
            if wait_mask.shape[0] == frame_count and bool(np.any(wait_mask)):
                joint_action[wait_mask, :14] = wait_joint.reshape(1, 14)
                joint_action = _smooth_wait_to_hover_joint_action(schedule, joint_action, wait_joint)
            meta["ik_ok"] = True
        else:
            meta["ik_ok"] = False
            meta["ik_invalid_shape"] = list(vector.shape)
            raise RuntimeError(f"IK_FAIL:loopbreaker_joint_action_invalid_shape:{vector.shape}")
    except RuntimeError:
        raise
    except Exception as exc:
        meta["ik_ok"] = False
        meta["ik_error"] = repr(exc)
        raise RuntimeError(f"IK_FAIL:loopbreaker_joint_action_synthesis:{exc!r}") from exc
    return end_pose.astype(np.float32), joint_action.astype(np.float32), meta


def _source_joint_replay_endpose(
    ctx,
    parsed: ParsedLoopBreakerPlasticboxSource,
    schedule: LoopBreakerSchedule,
    joint_action: np.ndarray,
) -> np.ndarray:
    frame_count = int(schedule.ee_xyz.shape[0])
    source_endpose = np.asarray(parsed.end_pose, dtype=np.float32)
    if source_endpose.ndim == 2 and source_endpose.shape[0] >= frame_count and source_endpose.shape[1] >= 14 and float(np.linalg.norm(source_endpose[:frame_count, 7:10])) > 1e-5:
        end_pose = np.asarray(source_endpose[:frame_count, :14], dtype=np.float32).copy()
    else:
        end_pose = np.repeat(_programmatic_seed_endpose(parsed).reshape(1, 14), frame_count, axis=0).astype(np.float32)
    end_pose[:, 7:10] = np.asarray(schedule.ee_xyz, dtype=np.float32)
    end_pose[:, 10:13] = np.asarray(schedule.ee_rpy, dtype=np.float32)
    end_pose[:, LEFT_GRIPPER_INDEX] = np.asarray(joint_action[:, LEFT_GRIPPER_INDEX], dtype=np.float32)
    end_pose[:, RIGHT_GRIPPER_INDEX] = np.asarray(joint_action[:, RIGHT_GRIPPER_INDEX], dtype=np.float32)
    return end_pose.astype(np.float32)



def _programmatic_seed_endpose(parsed: ParsedLoopBreakerPlasticboxSource) -> np.ndarray:
    end_pose = np.asarray(parsed.end_pose, dtype=np.float32)
    if end_pose.ndim == 2 and end_pose.shape[1] >= 14 and end_pose.shape[0] > 0:
        row = np.asarray(end_pose[0, :14], dtype=np.float32).copy()
        if np.all(np.isfinite(row)):
            return row
    return np.zeros((14,), dtype=np.float32)


def _smooth_wait_to_hover_joint_action(schedule: LoopBreakerSchedule, joint_action: np.ndarray, wait_joint: np.ndarray) -> np.ndarray:
    out = np.asarray(joint_action, dtype=np.float32).copy()
    stage_names = [str(name) for name in schedule.stage_names]
    try:
        first_hover = next(idx for idx, name in enumerate(stage_names) if name == "hover_pre_grasp")
    except StopIteration:
        return out
    if first_hover <= 0 or first_hover >= out.shape[0]:
        return out
    try:
        last_hover = max(idx for idx, name in enumerate(stage_names) if name == "hover_pre_grasp")
    except ValueError:
        last_hover = first_hover
    blend_end = min(int(last_hover) + 1, out.shape[0] - 1)
    blend_len = int(blend_end - first_hover + 1)
    if blend_len <= 1:
        return out
    target = np.asarray(out[blend_end, :14], dtype=np.float32).copy()
    start = np.asarray(wait_joint[:14], dtype=np.float32).copy()
    for local_idx, frame_idx in enumerate(range(first_hover, blend_end + 1)):
        progress = float(local_idx + 1) / float(blend_len)
        smooth = progress * progress * (3.0 - 2.0 * progress)
        out[frame_idx, RIGHT_ARM_SLICE] = start[RIGHT_ARM_SLICE] + smooth * (target[RIGHT_ARM_SLICE] - start[RIGHT_ARM_SLICE])
        out[frame_idx, LEFT_ARM_SLICE] = start[LEFT_ARM_SLICE]
        out[frame_idx, LEFT_GRIPPER_INDEX] = start[LEFT_GRIPPER_INDEX]
        out[frame_idx, RIGHT_GRIPPER_INDEX] = float(schedule.gripper[frame_idx])
    return out


def _programmatic_dynamic_wait_joint_action() -> np.ndarray:
    row = np.zeros((14,), dtype=np.float32)
    row[LEFT_GRIPPER_INDEX] = 1.0
    row[RIGHT_GRIPPER_INDEX] = 1.0
    return row


def _programmatic_wait_stage_mask(schedule: LoopBreakerSchedule) -> np.ndarray:
    return np.asarray(
        [str(name) in {"start_object_motion", "wait_grasp_start_trigger"} for name in schedule.stage_names],
        dtype=bool,
    )


def _programmatic_dynamic_home_endpose(
    ctx,
    parsed: ParsedLoopBreakerPlasticboxSource,
    *,
    fallback_xyz: np.ndarray | None = None,
) -> np.ndarray:
    row = _programmatic_seed_endpose(parsed)
    if not np.all(np.isfinite(row)):
        row = np.zeros((14,), dtype=np.float32)
    home_pose = _programmatic_dynamic_home_pose_from_joint_action(ctx, _programmatic_dynamic_wait_joint_action())
    home_xyz = None if home_pose is None else np.asarray(home_pose[0], dtype=np.float32)
    if home_xyz is None and fallback_xyz is not None:
        home_xyz = np.asarray(fallback_xyz, dtype=np.float32).reshape(3)
    if home_xyz is not None and np.all(np.isfinite(home_xyz)):
        row[7:10] = np.asarray(home_xyz, dtype=np.float32).reshape(3)
    row[LEFT_GRIPPER_INDEX] = 1.0
    row[RIGHT_GRIPPER_INDEX] = 1.0
    if home_pose is not None:
        home_rpy = np.asarray(home_pose[1], dtype=np.float32).reshape(3)
        if np.all(np.isfinite(home_rpy)):
            row[10:13] = home_rpy
    if not np.all(np.isfinite(row[10:13])):
        row[10:13] = 0.0
    return row.astype(np.float32)


def _programmatic_dynamic_home_pose_from_joint_action(ctx, joint_action: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    try:
        active_q = np.asarray(joint_action, dtype=np.float32).reshape(-1)[RIGHT_ARM_SLICE]
        chain = ik_synth.get_ik_chain(ctx)
        rev_idxs = list(getattr(ctx, "_ik_rev_idxs", None) or [])
        if not rev_idxs:
            rev_idxs = [i for i, link in enumerate(chain.links) if getattr(link, "joint_type", None) == "revolute"]
        full_q = np.zeros((len(chain.links),), dtype=np.float64)
        for idx, q_value in zip(rev_idxs, active_q.tolist()):
            full_q[int(idx)] = float(q_value)
        ee_mat = np.asarray(chain.forward_kinematics(full_q), dtype=np.float64)
        pos_ee_base = ee_mat[:3, 3]
        rot_ee_base = ee_mat[:3, :3]
        global_trans = np.asarray(getattr(ctx, "ik_global_trans_matrix_right", np.eye(3)), dtype=np.float64).reshape(3, 3)
        delta = np.asarray(getattr(ctx, "ik_delta_matrix_right", np.eye(3)), dtype=np.float64).reshape(3, 3)
        bias = float(getattr(ctx, "ik_gripper_bias_right", 0.0))
        offset = float(getattr(ctx, "ik_gripper_offset", 0.12))
        dis = bias if bool(getattr(ctx, "ik_is_endpose", True)) else (bias - offset)
        rot_end_base = rot_ee_base @ global_trans @ delta
        pos_end_base = pos_ee_base + rot_end_base @ np.asarray([dis, 0.0, 0.0], dtype=np.float64)
        robot_pose = getattr(ctx, "ik_robot_pose_right", None)
        base_to_world = np.eye(4, dtype=np.float64)
        if robot_pose is not None:
            robot_pose_arr = np.asarray(robot_pose, dtype=np.float64).reshape(-1)
            if robot_pose_arr.shape[0] >= 7:
                base_to_world = ik_utils.pose7_to_matrix(robot_pose_arr[:7])
        home_xyz = (base_to_world @ np.asarray([pos_end_base[0], pos_end_base[1], pos_end_base[2], 1.0], dtype=np.float64))[:3]
        rot_end_world = base_to_world[:3, :3] @ rot_end_base
        home_rpy = ik_utils.rot_to_euler_xyz(rot_end_world)
        return np.asarray(home_xyz, dtype=np.float32), np.asarray(home_rpy, dtype=np.float32)
    except Exception:
        return None


def _build_object_pos_schedule(parsed: ParsedLoopBreakerPlasticboxSource, schedule: LoopBreakerSchedule) -> dict[str, np.ndarray]:
    moving_quat = _source_pose_quat(parsed.object_pos.get("moving_block"), default=[1.0, 0.0, 0.0, 0.0])
    moving_pose = np.zeros((int(schedule.object_xyz.shape[0]), 7), dtype=np.float32)
    moving_pose[:, :3] = np.asarray(schedule.object_xyz, dtype=np.float32)
    moving_pose[:, 3:7] = np.asarray(moving_quat, dtype=np.float32).reshape(1, 4)
    target = np.repeat(parsed.target_box_pose.reshape(1, 7).astype(np.float32), int(schedule.object_xyz.shape[0]), axis=0)
    return {
        "moving_block": moving_pose,
        "target_box": target,
    }


def _build_pointcloud_schedule(
    ctx,
    parsed: ParsedLoopBreakerPlasticboxSource,
    schedule: LoopBreakerSchedule,
    object_pos: dict[str, np.ndarray],
    generated_end_pose: np.ndarray,
    generated_joint_action: np.ndarray,
) -> np.ndarray:
    frame_count = int(schedule.object_xyz.shape[0])
    target_n = int(getattr(ctx, "_pcd_num", 2048) or 2048)
    output_contract = str(getattr(ctx, "pointcloud_output_contract", "geometry_state_camera_observation") or "geometry_state_camera_observation")
    canonical_sampling_mode = str(getattr(ctx, "pointcloud_canonical_sampling_mode", "camera_position") or "camera_position")

    assets = _get_loopbreaker_render_assets(ctx)
    moving_pose = np.asarray(object_pos["moving_block"], dtype=np.float32)
    target_pose = np.asarray(object_pos["target_box"], dtype=np.float32)
    object_inputs = _build_rigid_geometry_state_inputs_from_pose7(assets["object"], moving_pose, role="object")
    target_inputs = _build_rigid_geometry_state_inputs_from_pose7(assets["target"], target_pose, role="target")
    belt_pose = _loopbreaker_belt_pose(ctx)
    belt_inputs = [
        scene_edit.RigidGeometryStateObservationInput(
            asset=assets["conveyer_belt"],
            world_from_local=belt_pose,
            meta={"role": "conveyer_belt", "source": "loopbreaker_programmatic_static_mesh"},
        )
        for _ in range(frame_count)
    ]

    robot_runtime = robot_articulation_runtime.init_robot_articulation_runtime(
        ctx,
        enabled=True,
        resolved_active_arm="right",
        seed_qpos=_programmatic_dynamic_wait_joint_action(),
        fail_hard=True,
        strict=True,
    )
    if not bool(robot_runtime.enabled) or robot_runtime.asset is None:
        raise RuntimeError(f"LoopBreaker 初始化 articulated robot 失败: {robot_runtime.disabled_reason}")

    inactive_left_state = robot_articulation_runtime.materialize_robot_frame_state_from_joint_state(
        ctx,
        active_arm="left",
        joint_state_row=np.zeros((7,), dtype=np.float32),
        frame_idx=0,
    )
    inactive_left_asset = robot_articulation_runtime.get_cached_robot_articulation_resource(
        ctx,
        resolved_active_arm="left",
    ).asset
    inactive_inputs = () if inactive_left_state is None else _build_articulated_geometry_state_inputs([inactive_left_state], asset=inactive_left_asset)

    frames: list[np.ndarray] = []
    route2_metrics: list[dict[str, Any]] = []
    source_endpose_seed = _programmatic_dynamic_home_endpose(
        ctx,
        parsed,
        fallback_xyz=np.asarray(generated_end_pose[0, 7:10], dtype=np.float32),
    )
    route2_log_stride = max(_resolve_int_attr(ctx, "loopbreaker_route2_log_stride", 25), 0)
    cprint(f"[LoopBreaker] route2 render start: frames={frame_count} target_n={target_n}", "cyan")
    for frame_idx in range(frame_count):
        if route2_log_stride > 0 and (frame_idx == 0 or frame_idx == frame_count - 1 or frame_idx % route2_log_stride == 0):
            cprint(f"[LoopBreaker] route2 frame {frame_idx + 1}/{frame_count} stage={schedule.stage_names[frame_idx]}", "cyan")
        robot_frame_states = robot_articulation_runtime.synthesize_robot_frame_states(
            ctx,
            robot_runtime,
            frame_idx=int(frame_idx),
            source_endpose_row=np.asarray(source_endpose_seed, dtype=np.float32),
            ee_slice=slice(7, 10),
            new_end_pose_xyz=np.asarray(generated_end_pose[frame_idx, 7:10], dtype=np.float32),
            joint_action_row_override=np.asarray(generated_joint_action[frame_idx], dtype=np.float32),
            joint_action_source="loopbreaker_programmatic_ik_vector",
            gripper_value_override=float(schedule.gripper[frame_idx]),
            fail_hard=True,
            strict=True,
        )
        if not robot_frame_states:
            raise RuntimeError(f"LoopBreaker route2 frame={frame_idx} 未生成 articulated robot frame state")

        geometry_request = scene_edit.GeometryStateCameraFinalObservationRequest(
            rigid_geometry_states=(belt_inputs[frame_idx], target_inputs[frame_idx], object_inputs[frame_idx]),
            articulated_geometry_states=(
                tuple(_build_articulated_geometry_state_inputs(robot_frame_states, asset=robot_runtime.asset))
                + tuple(inactive_inputs)
            ),
            source_frame_idx=0,
            source_kind="loopbreaker_programmatic_full_render_scene",
            camera_request=camera_entity.active_context_camera_request(ctx, frame_idx=0),
            meta={
                "stage_name": str(schedule.stage_names[frame_idx]),
                "output_frame_idx": int(frame_idx),
                "route2_excludes_source_remainder": True,
                "rigid_roles": ["conveyer_belt", "target", "object"],
                "articulated_roles": [str(robot_runtime.asset.role), str(inactive_left_asset.role)],
            },
        )
        frame_pcd, metrics = scene_edit.finalize_output_pointcloud(
            ctx,
            np.zeros((0, 6), dtype=np.float32),
            int(frame_idx),
            output_contract=output_contract,
            target_n=target_n,
            canonical_sampling_mode=canonical_sampling_mode,
            geometry_state_camera_request=geometry_request,
        )
        frames.append(np.asarray(frame_pcd, dtype=np.float32))
        route2_metrics.append({
            "frame_idx": int(frame_idx),
            "stage_name": str(schedule.stage_names[frame_idx]),
            "route2_renderable_scene_primitive_count": int(metrics.get("route2_renderable_scene_primitive_count", 0)),
            "route2_articulated_geometry_state_count": int(metrics.get("route2_articulated_geometry_state_count", 0)),
            "post_resample_count": int(metrics.get("post_resample_count", np.asarray(frame_pcd).shape[0])),
            "visible_pixels": int(metrics.get("adapter_visible_pixels", 0)),
        })
    setattr(ctx, "_loopbreaker_last_route2_metrics", route2_metrics)
    return np.asarray(frames, dtype=np.float32)


def _get_loopbreaker_render_assets(ctx) -> dict[str, role_geometry_edit.RoleGeometryAsset]:
    cache = getattr(ctx, "_loopbreaker_render_asset_cache", None)
    if isinstance(cache, dict):
        return cache
    assets = {
        "object": _build_mesh_role_asset(
            ctx,
            role="object",
            mesh_name="000_block",
            visual_name="base0.glb",
            metadata_name="model_data0.json",
            fallback_rgb=np.asarray([235.0, 120.0, 35.0], dtype=np.float32),
            force_scale_to_bounds=np.asarray([0.040, 0.040, 0.040], dtype=np.float32),
        ),
        "target": _build_mesh_role_asset(
            ctx,
            role="target",
            mesh_name="062_plasticbox",
            visual_name="base5.glb",
            metadata_name="model_data5.json",
            fallback_rgb=np.asarray([40.0, 95.0, 190.0], dtype=np.float32),
        ),
        "conveyer_belt": _build_conveyor_belt_asset(ctx),
    }
    setattr(ctx, "_loopbreaker_render_asset_cache", assets)
    return assets


def _build_mesh_role_asset(
    ctx,
    *,
    role: str,
    mesh_name: str,
    visual_name: str,
    metadata_name: str,
    fallback_rgb: np.ndarray,
    force_scale_to_bounds: np.ndarray | None = None,
) -> role_geometry_edit.RoleGeometryAsset:
    root = _objects_root(ctx)
    mesh_dir = os.path.join(root, str(mesh_name))
    visual_path = os.path.join(mesh_dir, "visual", str(visual_name))
    metadata_path = os.path.join(mesh_dir, str(metadata_name))
    if not os.path.isfile(visual_path):
        raise FileNotFoundError(visual_path)
    if not os.path.isfile(metadata_path):
        raise FileNotFoundError(metadata_path)
    import json

    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f) or {}
    mesh = geometry_enhancement._load_trimesh_mesh(visual_path)
    mesh = geometry_enhancement._apply_metadata_transform(mesh, metadata)
    if force_scale_to_bounds is not None:
        mesh = _scale_mesh_to_bounds(mesh, np.asarray(force_scale_to_bounds, dtype=np.float32))
    pcd = geometry_enhancement._sample_mesh_surface(
        mesh,
        int(getattr(ctx, "geometry_enhancement_points_per_object", 2048) or 2048),
        np.asarray(fallback_rgb, dtype=np.float32),
    )
    renderable = role_geometry_edit.RenderableRoleMeshAsset(
        mesh_name=str(mesh_name),
        mesh_local=mesh,
        fallback_rgb=np.asarray(fallback_rgb, dtype=np.float32),
        source_visual_path=None,
        meta={
            "mesh_name": str(mesh_name),
            "visual_path": visual_path,
            "metadata_path": metadata_path,
            "role": str(role),
        },
    )
    return role_geometry_edit.build_role_geometry_asset(
        str(role),
        np.asarray(pcd, dtype=np.float32),
        renderable_mesh=renderable,
        meta={"modeling_kind": "loopbreaker_programmatic_mesh_asset", "mesh_name": str(mesh_name)},
    )


def _build_conveyor_belt_asset(ctx) -> role_geometry_edit.RoleGeometryAsset:
    asset = _build_mesh_role_asset(
        ctx,
        role="conveyer_belt",
        mesh_name="conveyer_belt",
        visual_name="base0.glb",
        metadata_name="model_data0.json",
        fallback_rgb=np.asarray([45.0, 45.0, 45.0], dtype=np.float32),
    )
    half_size = np.asarray([
        _resolve_float_attr(ctx, "loopbreaker_belt_half_x", 0.31),
        _resolve_float_attr(ctx, "loopbreaker_belt_half_y", 0.060),
        _resolve_float_attr(ctx, "loopbreaker_belt_half_z", 0.004),
    ], dtype=np.float32)
    target_bounds = half_size * 2.0
    mesh = _scale_mesh_to_bounds(asset.renderable_mesh.mesh_local, target_bounds)
    pcd = geometry_enhancement._sample_mesh_surface(mesh, 2048, np.asarray([45.0, 45.0, 45.0], dtype=np.float32))
    renderable = role_geometry_edit.RenderableRoleMeshAsset(
        mesh_name="conveyer_belt",
        mesh_local=mesh,
        fallback_rgb=np.asarray([45.0, 45.0, 45.0], dtype=np.float32),
        source_visual_path=None,
        meta={"mesh_name": "conveyer_belt", "role": "conveyer_belt"},
    )
    return role_geometry_edit.build_role_geometry_asset(
        "conveyer_belt",
        np.asarray(pcd, dtype=np.float32),
        renderable_mesh=renderable,
        meta={"modeling_kind": "loopbreaker_programmatic_conveyor_mesh_asset", "mesh_name": "conveyer_belt"},
    )


def _scale_mesh_to_bounds(mesh, target_size_xyz: np.ndarray):
    mesh = mesh.copy()
    bounds = np.asarray(mesh.bounds, dtype=np.float64)
    size = np.maximum(bounds[1] - bounds[0], 1e-9)
    scale = np.asarray(target_size_xyz, dtype=np.float64).reshape(3) / size.reshape(3)
    center = np.mean(bounds, axis=0)
    transform = np.eye(4, dtype=np.float64)
    transform[:3, 3] = -center
    mesh.apply_transform(transform)
    scale_tf = np.eye(4, dtype=np.float64)
    scale_tf[0, 0] = float(scale[0])
    scale_tf[1, 1] = float(scale[1])
    scale_tf[2, 2] = float(scale[2])
    mesh.apply_transform(scale_tf)
    return mesh


def _objects_root(ctx) -> str:
    configured = getattr(ctx, "geometry_enhancement_assets_root", None)
    if configured:
        return os.path.expanduser(str(configured))
    return os.path.join(os.getcwd(), "assets", "objects")


def _build_rigid_geometry_state_inputs_from_pose7(
    asset: role_geometry_edit.RoleGeometryAsset,
    pose_schedule: np.ndarray,
    *,
    role: str,
) -> list[scene_edit.RigidGeometryStateObservationInput]:
    out: list[scene_edit.RigidGeometryStateObservationInput] = []
    for frame_idx, pose in enumerate(np.asarray(pose_schedule, dtype=np.float32)):
        out.append(scene_edit.RigidGeometryStateObservationInput(
            asset=asset,
            world_from_local=_pose7_wxyz_to_matrix(pose),
            meta={"role": str(role), "frame_idx": int(frame_idx), "source": "loopbreaker_programmatic_pose7"},
        ))
    return out


def _build_articulated_geometry_state_inputs(frame_states, *, asset):
    out = []
    for state in list(frame_states or []):
        link_world_from_local = {}
        for link_state in tuple(getattr(state, "link_states", ()) or ()):
            link_name = getattr(link_state, "link_name", None)
            world_from_link = getattr(link_state, "world_from_link", None)
            if link_name is None or world_from_link is None:
                continue
            link_world_from_local[str(link_name)] = np.asarray(world_from_link, dtype=np.float32)
        out.append(scene_edit.ArticulatedGeometryStateObservationInput(
            asset=asset,
            link_world_from_local=link_world_from_local,
            base_world_pose=None if getattr(state, "base_world_pose", None) is None else np.asarray(state.base_world_pose, dtype=np.float32),
            meta=dict(getattr(state, "meta", {}) or {}),
        ))
    return tuple(out)


def _pose7_wxyz_to_matrix(pose: np.ndarray) -> np.ndarray:
    arr = np.asarray(pose, dtype=np.float32).reshape(7)
    out = np.eye(4, dtype=np.float32)
    out[:3, :3] = ik_utils.quat2mat(arr[3:7]).astype(np.float32)
    out[:3, 3] = arr[:3]
    return out


def _loopbreaker_belt_pose(ctx) -> np.ndarray:
    pose = np.eye(4, dtype=np.float32)
    pose[:3, 3] = np.asarray([
        0.0,
        _resolve_float_attr(ctx, "loopbreaker_moving_object_y", -0.25),
        _resolve_float_attr(ctx, "loopbreaker_belt_top_z", 0.745),
    ], dtype=np.float32)
    return pose



def _stage_frames_from_schedule(stage_names: list[str]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for idx, name in enumerate(stage_names):
        if name not in out:
            out[name] = {"start": int(idx), "end": int(idx)}
        out[name]["end"] = int(idx)
    return out


def _joint_action_dict(vector: np.ndarray) -> dict[str, np.ndarray]:
    vec = np.asarray(vector, dtype=np.float32)
    return {
        "vector": vec,
        "left_arm": vec[:, LEFT_ARM_SLICE],
        "left_gripper": vec[:, LEFT_GRIPPER_INDEX],
        "right_arm": vec[:, RIGHT_ARM_SLICE],
        "right_gripper": vec[:, RIGHT_GRIPPER_INDEX],
    }


def _resolve_object_z(ctx, parsed: ParsedLoopBreakerPlasticboxSource) -> float:
    explicit = getattr(ctx, "loopbreaker_object_table_z", None)
    if explicit is not None:
        try:
            return float(explicit)
        except Exception:
            pass
    belt_top_z = _resolve_float_attr(ctx, "loopbreaker_belt_top_z", 0.745)
    object_half_z = _resolve_float_attr(ctx, "loopbreaker_object_half_z", 0.020)
    return float(belt_top_z + object_half_z)


def _source_object_xyz_at(parsed: ParsedLoopBreakerPlasticboxSource, frame_idx: int) -> np.ndarray:
    moving = parsed.object_pos.get("moving_block")
    if moving is not None and moving.ndim == 2 and moving.shape[1] >= 3 and moving.shape[0] > 0:
        return np.asarray(moving[np.clip(frame_idx, 0, moving.shape[0] - 1), :3], dtype=np.float32)
    return np.asarray(parsed.object_reference_center, dtype=np.float32)


def _source_pose_quat(poses: np.ndarray | None, default: list[float]) -> np.ndarray:
    if poses is not None and poses.ndim == 2 and poses.shape[1] >= 7 and poses.shape[0] > 0:
        return np.asarray(poses[0, 3:7], dtype=np.float32)
    return np.asarray(default, dtype=np.float32)


def _resolve_target_box_pose(target_pose: np.ndarray | None) -> np.ndarray:
    if target_pose is not None and target_pose.ndim == 2 and target_pose.shape[1] >= 7 and target_pose.shape[0] > 0:
        return np.asarray(target_pose[0, :7], dtype=np.float32)
    return np.asarray(DEFAULT_TARGET_BOX_POSE, dtype=np.float32)


def _masked_center(pcd: np.ndarray, keep_mask: np.ndarray | None) -> np.ndarray:
    if keep_mask is not None and keep_mask.shape[0] == pcd.shape[0] and np.count_nonzero(keep_mask) > 0:
        return np.mean(np.asarray(pcd[keep_mask, :3], dtype=np.float32), axis=0)
    if pcd.size == 0:
        return np.zeros((3,), dtype=np.float32)
    return np.mean(np.asarray(pcd[:, :3], dtype=np.float32), axis=0)


def _infer_attach_frame(gripper: np.ndarray) -> int:
    arr = np.asarray(gripper, dtype=np.float32).reshape(-1)
    closed = np.where(arr < 0.5)[0]
    if closed.size > 0:
        return int(closed[0])
    return DEFAULT_STAGE_ANCHORS["static_close_start"]


def _infer_lift_frame(moving_pose: np.ndarray | None, fallback: int) -> int:
    if moving_pose is None or moving_pose.ndim != 2 or moving_pose.shape[0] == 0 or moving_pose.shape[1] < 3:
        return int(fallback)
    z0 = float(moving_pose[0, 2])
    lifted = np.where(np.asarray(moving_pose[:, 2], dtype=np.float32) > z0 + 0.01)[0]
    return int(lifted[0]) if lifted.size > 0 else int(fallback)


def _infer_place_frame(moving_pose: np.ndarray | None, fallback: int) -> int:
    if moving_pose is None or moving_pose.ndim != 2 or moving_pose.shape[0] == 0 or moving_pose.shape[1] < 2:
        return int(fallback)
    y0 = float(moving_pose[0, 1])
    moved = np.where(np.abs(np.asarray(moving_pose[:, 1], dtype=np.float32) - y0) > 0.03)[0]
    return int(moved[0]) if moved.size > 0 else int(fallback)


def _infer_release_frame(gripper: np.ndarray, frame_count: int) -> int:
    arr = np.asarray(gripper, dtype=np.float32).reshape(-1)
    closed = np.where(arr < 0.5)[0]
    if closed.size > 0:
        after = np.where((np.arange(arr.shape[0]) > int(closed[-1])) & (arr > 0.5))[0]
        if after.size > 0:
            return int(after[0])
    return max(int(frame_count) - 30, 0)


def _clip_frame(frame_idx: int, frame_count: int) -> int:
    return int(np.clip(int(frame_idx), 0, max(int(frame_count) - 1, 0)))


def _pad_to_length(arr: np.ndarray, length: int) -> np.ndarray:
    if arr.shape[0] >= length:
        return arr[:length]
    if arr.shape[0] == 0:
        pad_value = np.zeros(arr.shape[1:], dtype=arr.dtype)
    else:
        pad_value = arr[-1]
    pad = np.repeat(np.expand_dims(pad_value, axis=0), length - arr.shape[0], axis=0)
    return np.concatenate([arr, pad], axis=0)


def _resolve_bool_attr(ctx, name: str, default: bool = False) -> bool:
    try:
        value = getattr(ctx, name, default)
    except Exception:
        value = default
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _resolve_float_attr(ctx, name: str, default: float) -> float:
    try:
        value = getattr(ctx, name, default)
    except Exception:
        value = default
    if value is None or str(value).strip() == "":
        return float(default)
    return float(value)


def _resolve_int_attr(ctx, name: str, default: int) -> int:
    try:
        value = getattr(ctx, name, default)
    except Exception:
        value = default
    if value is None or str(value).strip() == "":
        return int(default)
    return int(value)
