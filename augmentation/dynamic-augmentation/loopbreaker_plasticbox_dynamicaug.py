from __future__ import annotations

import glob
import os
from typing import Any

import numpy as np

from dynamicaug_core import DynamicAug
from loopbreaker_plasticbox_mainline import loopbreaker_plasticbox_augment


class LoopBreakerPlasticboxDynamicAug(DynamicAug):
    def __init__(self, cfg):
        super().__init__(cfg)
        _copy_loopbreaker_config_attrs(self, cfg)

    def generate_demo(self):
        result = loopbreaker_plasticbox_augment(
            self,
            self.n_gen_per_source,
            render_video=self.render_video,
            gen_mode=self.gen_mode,
        )
        _hard_exit_after_route2_generate_if_needed(self)
        return result

    def save_episodes(self, generated_episodes, save_dir):
        episodes = list(generated_episodes)
        base_dir = save_dir.replace(".hdf5", "_episodes")
        before = set(glob.glob(os.path.join(base_dir, "episode*.hdf5"))) if os.path.isdir(base_dir) else set()
        result = super().save_episodes(episodes, save_dir)
        after = sorted(
            glob.glob(os.path.join(base_dir, "episode*.hdf5")),
            key=_episode_sort_key,
        )
        new_paths = [path for path in after if path not in before]
        if len(new_paths) < len(episodes):
            new_paths = after[-len(episodes):] if episodes else []
        for episode, episode_path in zip(episodes, new_paths):
            _patch_episode_object_pos(episode_path, episode.get("object_pos"))
        return result


def _copy_loopbreaker_config_attrs(ctx, cfg) -> None:
    for name in (
        "loopbreaker_source_count",
        "loopbreaker_schedule_mode",
        "loopbreaker_expert_arm_move_eps",
        "loopbreaker_expert_object_move_eps",
        "loopbreaker_expert_gripper_close_start_threshold",
        "loopbreaker_expert_gripper_attach_threshold",
        "loopbreaker_expert_gripper_closed_threshold",
        "loopbreaker_expert_gripper_open_threshold",
        "loopbreaker_place_object_x_offset",
        "loopbreaker_place_object_y_offset",
        "loopbreaker_place_object_z_offset",
        "loopbreaker_static_attach_frame",
        "loopbreaker_static_lift_frame",
        "loopbreaker_static_place_frame",
        "loopbreaker_static_release_frame",
        "loopbreaker_frame_dt_s",
        "loopbreaker_pregrasp_frame_count",
        "loopbreaker_pregrasp_frame_count_min",
        "loopbreaker_pregrasp_frame_count_max",
        "loopbreaker_moving_object_start_x_min",
        "loopbreaker_moving_object_start_x_max",
        "loopbreaker_moving_object_y",
        "loopbreaker_moving_object_target_x",
        "loopbreaker_moving_object_speed_m_per_s",
        "loopbreaker_moving_object_speed_min_m_per_s",
        "loopbreaker_moving_object_speed_max_m_per_s",
        "loopbreaker_grasp_start_progress",
        "loopbreaker_grasp_start_progress_min",
        "loopbreaker_grasp_start_progress_max",
        "loopbreaker_reaction_delay_frames_min",
        "loopbreaker_reaction_delay_frames_max",
        "loopbreaker_dynamic_descend_steps",
        "loopbreaker_dynamic_descend_lead_time",
        "loopbreaker_dynamic_descend_xy_max_step",
        "loopbreaker_dynamic_descend_close_start",
        "loopbreaker_dynamic_descend_forward_offset",
        "loopbreaker_dynamic_descend_extra_depth",
        "loopbreaker_dynamic_follow_duration_max",
        "loopbreaker_dynamic_follow_update_stride",
        "loopbreaker_dynamic_follow_max_step_xy",
        "loopbreaker_dynamic_follow_deadband",
        "loopbreaker_dynamic_follow_lead_time",
        "loopbreaker_expert_move_max_xyz_step",
        "loopbreaker_expert_follow_move_max_xyz_step",
        "loopbreaker_expert_min_move_frames",
        "loopbreaker_dynamic_grasp_target_lead_time",
        "loopbreaker_dynamic_grasp_progress_min",
        "loopbreaker_dynamic_grasp_trigger_x",
        "loopbreaker_dynamic_grasp_trigger_y",
        "loopbreaker_fast_gripper_close_steps",
        "loopbreaker_gripper_hold_closed_value",
        "loopbreaker_post_grasp_wait",
        "loopbreaker_post_grasp_lift",
        "loopbreaker_grasp_start_x_tol",
        "loopbreaker_grasp_success_lift_height",
        "loopbreaker_contact_release_gripper_max",
        "loopbreaker_eval_contact_release_geom_xy_tol",
        "loopbreaker_eval_contact_release_geom_z_tol",
        "loopbreaker_place_approach_clearance",
        "loopbreaker_place_release_z_offset",
        "loopbreaker_post_release_settle",
        "loopbreaker_post_release_settle_recheck",
        "loopbreaker_place_xy_step_max",
        "loopbreaker_place_z_step_max",
        "loopbreaker_place_xy_reach_tol",
        "loopbreaker_place_z_reach_tol",
        "loopbreaker_place_open_retry",
        "loopbreaker_place_slot_center_blend",
        "loopbreaker_policy_eval_close_threshold",
        "loopbreaker_policy_eval_close_guard_xy_tol",
        "loopbreaker_policy_eval_close_guard_z_tol",
        "loopbreaker_hover_pregrasp_frames",
        "loopbreaker_attempt_step_limit",
        "loopbreaker_place_align_frames",
        "loopbreaker_place_descend_frames",
        "loopbreaker_release_open_frames",
        "loopbreaker_recover_frames",
        "loopbreaker_follow_start_fraction",
        "loopbreaker_grasp_anchor_mode",
        "loopbreaker_grasp_anchor_x_min",
        "loopbreaker_grasp_anchor_x_max",
        "loopbreaker_speed_grasp_shift_gain",
        "loopbreaker_lag_grasp_shift_gain",
        "loopbreaker_grasp_shift_recover_frames",
        "dynamic_follow_branch_mode",
        "dynamic_recover_mode",
        "dynamic_motion_plan_curobo_yml_path",
        "dynamic_motion_plan_follow_update_mode",
        "dynamic_motion_plan_follow_reaction_lag_frames",
        "dynamic_motion_plan_waypoint_stride",
        "dynamic_motion_plan_waypoint_min_dist",
        "loopbreaker_dynamic_grasp_y_offset",
        "loopbreaker_dynamic_hover_target_lead_time",
        "loopbreaker_dynamic_stop_dist_eps",
        "loopbreaker_dynamic_motion_speed_eps",
        "loopbreaker_dynamic_grasp_target_backoff",
        "loopbreaker_target_box_pose",
        "loopbreaker_target_box_model",
        "loopbreaker_target_box_model_id",
        "loopbreaker_conveyer_belt_model",
        "loopbreaker_object_template_point_count",
        "loopbreaker_object_preserve_point_count",
    ):
        try:
            if hasattr(cfg, name):
                setattr(ctx, name, getattr(cfg, name))
        except Exception:
            pass
    try:
        env_source_count = os.getenv("LOOPBREAKER_PLASTICBOX_SOURCE_COUNT", "").strip()
        if env_source_count:
            ctx.loopbreaker_source_count = int(env_source_count)
    except Exception:
        pass


def _hard_exit_after_route2_generate_if_needed(ctx) -> None:
    contract = str(getattr(ctx, "pointcloud_output_contract", "") or "").strip().lower()
    if contract != "geometry_state_camera_observation":
        return
    if str(os.getenv("LOOPBREAKER_PLASTICBOX_ROUTE2_HARD_EXIT", "1") or "1").strip().lower() in {"0", "false", "no"}:
        return
    import sys

    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


def _episode_sort_key(path: str) -> tuple[int, str]:
    import re

    match = re.search(r"episode(?:_)?(\d+)\.hdf5$", os.path.basename(path))
    return (int(match.group(1)) if match else -1, path)


def _match_length(value: Any, frame_count: int) -> np.ndarray:
    arr = np.asarray(value)
    if arr.shape == ():
        return arr
    if arr.shape[0] == frame_count:
        return arr
    if arr.shape[0] > frame_count:
        return arr[:frame_count]
    if arr.shape[0] == 0:
        pad_value = np.zeros(arr.shape[1:], dtype=arr.dtype)
    else:
        pad_value = arr[-1]
    pad = np.repeat(np.expand_dims(pad_value, axis=0), frame_count - arr.shape[0], axis=0)
    return np.concatenate([arr, pad], axis=0)


def _patch_episode_object_pos(episode_path: str, object_pos: Any) -> None:
    if not object_pos or not os.path.isfile(episode_path):
        return
    if not isinstance(object_pos, dict):
        return

    import h5py

    with h5py.File(episode_path, "a") as h5:
        if "endpose" in h5:
            frame_count = int(h5["endpose"].shape[0])
        elif "pointcloud" in h5:
            frame_count = int(h5["pointcloud"].shape[0])
        else:
            frame_count = 0
        if "object_pos" in h5:
            del h5["object_pos"]
        group = h5.create_group("object_pos")
        for name, value in object_pos.items():
            if value is None:
                continue
            group.create_dataset(str(name), data=_match_length(value, frame_count), compression="gzip")
