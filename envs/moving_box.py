import json
import os

from ._base_task import Base_Task
from .utils import *
from .utils.save_file import save_pkl
import numpy as np
import sapien


PLACE_TRACE_ENABLED = False


def _place_trace(*args, **kwargs):
    if PLACE_TRACE_ENABLED:
        print(*args, **kwargs)


class moving_box(Base_Task):
    COLLECTION_VIDEO_FPS = 30
    EVAL_VIDEO_FPS = 30
    EVAL_POST_RESULT_EXTRA_FRAMES = 30
    EVAL_SUCCESS_HOLD_FRAMES = 30  # frames to continue running after success detection

    BELT_HALF_SIZE = np.array([0.31, 0.060, 0.004], dtype=np.float64)
    BELT_COLOR = (0.22, 0.22, 0.24)
    BELT_STRIPE_COLOR = (0.82, 0.82, 0.82)
    BELT_TOP_Z = 0.741 + BELT_HALF_SIZE[2]

    OBJECT_HALF_SIZE = np.array([0.020, 0.020, 0.020], dtype=np.float64)
    OBJECT_COLOR = (0.88, 0.42, 0.16)
    OBJECT_MASS = 0.025
    OBJECT_TABLE_Z = BELT_TOP_Z + OBJECT_HALF_SIZE[2]

    BOX_MOTION_X_MIN = -0.24
    BOX_MOTION_X_MAX = 0.24
    BOX_CENTER_MARGIN = 0.06
    OBJECT_MOTION_Y = -0.25
    BELT_EXIT_MARGIN = 0.05

    DYNAMIC_TARGET_X_MARGIN = 0.01
    DYNAMIC_TARGET_MIN_SHIFT = 0.05
    DYNAMIC_SLIDE_SPEED = 0.055296
    DYNAMIC_SLIDE_SPEED_RANDOM_SCALE_RANGE = (0.7, 1.3)
    DYNAMIC_FOLLOW_DURATION_MAX = 6.5
    DYNAMIC_REACTION_DELAY_RANGE = (0.00, 0.03)
    DYNAMIC_STOP_DIST_EPS = 0.008
    DYNAMIC_MOTION_SPEED_EPS = 0.004
    DYNAMIC_FOLLOW_UPDATE_STRIDE = 1
    DYNAMIC_FOLLOW_MAX_STEP_XY = 0.04
    DYNAMIC_FOLLOW_DEADBAND = 0.004
    DYNAMIC_FOLLOW_LEAD_TIME = 0.35
    DYNAMIC_GRASP_TARGET_LEAD_TIME = 0.0
    DYNAMIC_GRASP_TRIGGER_XY = 0.05
    DYNAMIC_GRASP_TRIGGER_X = 0.06
    DYNAMIC_GRASP_TRIGGER_Y = 0.012
    DYNAMIC_LATE_GRASP_PROGRESS_MIN = 0.95
    DYNAMIC_LATE_GRASP_TRIGGER_X = 0.65
    DYNAMIC_LATE_GRASP_TRIGGER_Y = 0.55
    DYNAMIC_GRASP_PROGRESS_MIN = 0.05
    DYNAMIC_GRASP_TARGET_BACKOFF = 0.015
    DYNAMIC_GRASP_Y_OFFSET = -0.01
    DYNAMIC_DESCEND_STEPS = 4
    DYNAMIC_DESCEND_LEAD_TIME = 0.30
    DYNAMIC_DESCEND_XY_MAX_STEP = 0.03
    DYNAMIC_DESCEND_CLOSE_START = 0.25
    DYNAMIC_DESCEND_FORWARD_OFFSET = 0.01
    DYNAMIC_DESCEND_EXTRA_DEPTH = 0.012
    DYNAMIC_GRASP_EE_OBJECT_Z_GAP = 0.028
    CONTACT_RELEASE_CONFIRM_STEPS = 1
    CONTACT_RELEASE_GRIPPER_MAX = 0.50
    CONTACT_RELEASE_CONTACT_GRIPPER_MAX = 0.50
    CONTACT_RELEASE_CONTACT_MIN_DESCEND_PROGRESS = 0.72
    CONTACT_RELEASE_GEOM_GRIPPER_MAX = 0.18
    CONTACT_RELEASE_GEOM_MIN_DESCEND_PROGRESS = 0.85
    EVAL_CONTACT_RELEASE_GEOM_XY_TOL = 0.030
    EVAL_CONTACT_RELEASE_GEOM_Z_TOL = 0.035
    EVAL_CONTACT_RELEASE_HANDOFF_STEPS = 90
    EVAL_CONTACT_RELEASE_HANDOFF_DECAY = 0.99
    HOVER_PRE_GRASP_DIS = 0.12
    FINAL_GRASP_PRE_DIS = 0.015
    FINAL_GRASP_DIS = 0.002
    DYNAMIC_HOVER_TARGET_LEAD_TIME = 0.25
    POST_GRASP_WAIT = 0.12
    POST_RELEASE_CONTACT_SAMPLE_STEPS = 30
    POST_RELEASE_STABLE_CONTACT_MIN_STEPS = 4
    POST_GRASP_LIFT = 0.12
    GRASP_SUCCESS_LIFT_HEIGHT = 0.04
    FAST_GRIPPER_CLOSE_STEPS = 40
    PLACE_APPROACH_CLEARANCE = 0.04
    PLACE_RELEASE_Z_OFFSET = 0.05
    POST_RELEASE_SETTLE = 0.25
    POST_RELEASE_SETTLE_RECHECK = 0.10
    PLACE_XY_STEP_MAX = 0.035
    PLACE_Z_STEP_MAX = 0.025
    PLACE_PRE_ALIGN_EE_HEIGHT_ABOVE_BOX = 0.24
    PLACE_RELEASE_EE_HEIGHT_ABOVE_BOX = 0.20
    PLACE_XY_REACH_TOL = 0.008
    PLACE_XY_LOOSE_TOL = 0.035
    PLACE_Z_REACH_TOL = 0.008
    PLACE_Z_LOOSE_TOL = 0.020
    PLACE_OPEN_RETRY = 3
    PLACE_SLOT_CENTER_BLEND = 0.35
    BOX_SUCCESS_XY_TOL = 0.004
    BOX_SUCCESS_EDGE_MARGIN = 0.008
    BOX_SUCCESS_SLOT_XY_TOL = 0.018
    BOX_SUCCESS_SETTLE_DRIFT_TOL = 0.003
    BOX_SUCCESS_Z_BOTTOM_TOL = 0.02
    BOX_SUCCESS_Z_TOP_TOL = 0.05
    GRASP_START_PROGRESS = 0.25
    GRASP_START_X_TOL = 0.01
    POLICY_EVAL_CLOSE_THRESHOLD = 0.2
    POLICY_EVAL_CLOSE_GUARD_XY_TOL = 0.01
    POLICY_EVAL_CLOSE_GUARD_Z_TOL = 0.01
    POLICY_EVAL_CLOSE_GUARD_HOLD_OPEN = 0.35

    TARGET_BOX_POSE = sapien.Pose([0.0, -0.13, 0.741], [0.0, 0.0, 0.70710678, 0.70710678])
    TARGET_BOX_MODEL_ID = 5
    TARGET_BOX_DIST_TH = 0.055
    TARGET_BOX_HEIGHT_TH = 0.05
    ACTIVE_ARM_TAG = ArmTag("right")
    HEAD_CAMERA_POSITION = [-0.032, -0.52, 1.35]
    HEAD_CAMERA_FORWARD = [0.0, 0.68, -1.2]

    def _has_dynamic_target(self):
        return hasattr(self, "moving_object") and self.moving_object is not None

    def _set_stage(self, stage_name: str):
        self.info["stage"] = stage_name

    def setup_demo(self, **kwags):
        for cfg_name in ("left_embodiment_config", "right_embodiment_config"):
            if cfg_name not in kwags:
                continue
            embodiment_config = kwags[cfg_name]
            for camera_info in embodiment_config.get("static_camera_list", []):
                if camera_info.get("name") == "head_camera":
                    camera_info["position"] = list(self.HEAD_CAMERA_POSITION)
                    camera_info["forward"] = list(self.HEAD_CAMERA_FORWARD)
                    break

        global PLACE_TRACE_ENABLED
        PLACE_TRACE_ENABLED = bool(kwags.get("eval_trace", False) or kwags.get("place_trace", False))
        requested_eval_object_scale = float(kwags.get("eval_object_scale", 1.0))
        if requested_eval_object_scale <= 0.0:
            raise ValueError("eval_object_scale must be positive")
        self.eval_object_scale = float(requested_eval_object_scale if kwags.get("eval_mode", False) else 1.0)
        self.object_half_size = np.asarray(self.OBJECT_HALF_SIZE, dtype=np.float64) * self.eval_object_scale
        self.object_table_z = float(self.BELT_TOP_Z + self.object_half_size[2])
        self.object_mass = float(self.OBJECT_MASS)
        for cfg_name in ("left_embodiment_config", "right_embodiment_config"):
            if cfg_name not in kwags:
                continue
            embodiment_config = kwags[cfg_name]
            embodiment_config["enabled"] = (cfg_name == "right_embodiment_config")

        self.plan_success = True
        self.logical_episode_success = False
        self.last_plan_fail_stage = None
        self.selected_arm_tag = None
        self.dynamic_target_pose = None
        self.dynamic_travel_xy = 0.0
        self.motion_started = False
        self.motion_active = False
        self.motion_frozen = False
        self.motion_direction = 1.0
        base_speed = float(self.DYNAMIC_SLIDE_SPEED)
        min_scale, max_scale = self.DYNAMIC_SLIDE_SPEED_RANDOM_SCALE_RANGE
        self.motion_speed = None
        self.dynamic_motion_velocity_xy = np.zeros(2, dtype=np.float64)
        self.initial_object_z = None
        self.place_target_pose = None
        self.target_slot = None
        self.motion_target_x = None
        self.motion_start_x = None
        self.motion_side_sign = 1.0
        self.start_on_left = False
        self.dynamic_replay_metadata = dict((kwags.get("traj_metadata", {}) or {}).get("dynamic_replay", {}) or {})
        self.dynamic_reaction_delay_sec = None
        self.grasp_start_trigger_x = None
        self.contact_release_watch_enabled = False
        self.contact_release_watch_arm = None
        self.contact_release_confirm_count = 0
        self.eval_handoff_velocity = None
        self.eval_handoff_steps_remaining = 0
        self.stable_collection_capture_enabled = False
        self.stable_collection_time_accumulator = 0.0
        self.stable_collection_next_capture_time = 0.0
        self.stable_collection_frame_count = 0
        self.stable_collection_last_capture_scene_step = None
        self.stable_collection_capture_step_deltas = []
        self.scene_step_count = 0
        self.scene_step_counter_enabled = False
        self.scene_timestep = float(kwags.get("timestep", 1 / 250))
        self.eval_dense_video_capture_enabled = False
        self.eval_dense_video_time_accumulator = 0.0
        self.eval_dense_video_next_capture_time = 0.0
        self.eval_dense_video_frame_count = 0
        self.eval_dense_video_last_capture_scene_step = None
        self.eval_dense_video_capture_step_deltas = []
        self.eval_post_result_hold_frames_remaining = 0
        self.eval_terminal_state = "pending"
        self.eval_task_success = None
        self.eval_video_result_tag = None
        self.policy_eval_grasp_debug_initialized = False
        self.policy_eval_close_guard_release_step = None
        _place_trace("[place_trace] setup_demo_begin", flush=True)
        super()._init_task_env_(**kwags)
        if self.motion_speed is None:
            self.motion_speed = self._select_dynamic_motion_speed(bool(kwags.get("eval_mode", False)))
        getter = getattr(self.scene, "get_timestep", None)
        if callable(getter):
            try:
                self.scene_timestep = float(getter())
            except Exception:
                pass
        self.info.setdefault("debug", {})["scene_timestep"] = float(self.scene_timestep)
        self.info.setdefault("debug", {})["scene_step_counter_enabled"] = False
        self.info.setdefault("debug", {})["eval_object_scale"] = float(self.eval_object_scale)
        self.info.setdefault("debug", {})["object_half_size"] = self._compact_pose(self.object_half_size)
        self.info.setdefault("debug", {})["object_table_z"] = float(np.round(self.object_table_z, 5))
        if self.eval_mode:
            setup_take_action_cnt = int(getattr(self, "take_action_cnt", 0))
            self.take_action_cnt = 0
            _place_trace(
                f"[place_trace] setup_demo_reset_take_action_cnt before={setup_take_action_cnt} after={self.take_action_cnt}",
                flush=True,
            )
        _place_trace("[place_trace] setup_demo_after_init_task_env", flush=True)

    def _select_dynamic_motion_speed(self, eval_mode: bool):
        replay_speed = self.dynamic_replay_metadata.get("motion_speed")
        if replay_speed is not None:
            return float(replay_speed)
        base_speed = float(self.DYNAMIC_SLIDE_SPEED)
        min_scale, max_scale = self.DYNAMIC_SLIDE_SPEED_RANDOM_SCALE_RANGE
        return float(np.random.uniform(base_speed * min_scale, base_speed * max_scale))

    def _record_capture_step_delta(self, deltas_attr: str, last_step_attr: str, current_step: int):
        last_step = getattr(self, last_step_attr, None)
        if last_step is not None:
            deltas = list(getattr(self, deltas_attr, []) or [])
            delta = int(current_step) - int(last_step)
            if delta >= 0:
                deltas.append(int(delta))
                setattr(self, deltas_attr, deltas)

    def _capture_step_delta_summary(self, deltas_attr: str):
        deltas = [int(x) for x in list(getattr(self, deltas_attr, []) or []) if int(x) >= 0]
        if not deltas:
            return {"count": 0, "min": None, "max": None, "unique": []}
        unique = sorted(set(deltas))
        return {
            "count": int(len(deltas)),
            "min": int(min(deltas)),
            "max": int(max(deltas)),
            "unique": [int(x) for x in unique[:8]],
        }

    def _stable_collection_capture_active(self):
        return bool(getattr(self, "stable_collection_capture_enabled", False))

    def _prepare_stable_collection_cache(self):
        if self.FRAME_IDX != 0:
            return
        self.folder_path = {"cache": f"{self.save_dir}/.cache/episode{self.ep_num}/"}
        for directory in self.folder_path.values():
            if not os.path.exists(directory):
                continue
            for file_name in os.listdir(directory):
                os.remove(os.path.join(directory, file_name))

    def _write_stable_collection_frame(self):
        if not self.save_data or self.eval_mode:
            return False
        self._prepare_stable_collection_cache()
        print("saving: episode = ", self.ep_num, " index = ", self.FRAME_IDX, end="\r")
        pkl_dic = self.get_obs()
        save_pkl(os.path.join(self.folder_path["cache"], f"{self.FRAME_IDX}.pkl"), pkl_dic)
        self.FRAME_IDX += 1
        self.stable_collection_frame_count = int(getattr(self, "stable_collection_frame_count", 0)) + 1
        current_step = int(getattr(self, "scene_step_count", 0))
        self._record_capture_step_delta(
            "stable_collection_capture_step_deltas",
            "stable_collection_last_capture_scene_step",
            current_step,
        )
        self.stable_collection_last_capture_scene_step = current_step
        debug = self.info.setdefault("debug", {})
        debug["stable_collection_frame_count"] = int(self.stable_collection_frame_count)
        debug["stable_collection_last_capture_scene_step"] = int(self.stable_collection_last_capture_scene_step)
        return True

    def _start_stable_collection_capture(self):
        if not self.save_data or self.eval_mode:
            self.stable_collection_capture_enabled = False
            return False
        self.stable_collection_capture_enabled = True
        self.stable_collection_time_accumulator = 0.0
        self.stable_collection_frame_count = 0
        self.stable_collection_last_capture_scene_step = None
        self.stable_collection_capture_step_deltas = []
        fps = float(max(getattr(self, "COLLECTION_VIDEO_FPS", 30), 1))
        self.stable_collection_next_capture_time = 1.0 / fps
        debug = self.info.setdefault("debug", {})
        debug["stable_collection_video_fps"] = int(fps)
        debug["stable_collection_capture_enabled"] = True
        if int(getattr(self, "FRAME_IDX", 0)) == 0:
            self._write_stable_collection_frame()
        return True

    def _stop_stable_collection_capture(self):
        was_enabled = bool(getattr(self, "stable_collection_capture_enabled", False))
        last_capture_step = getattr(self, "stable_collection_last_capture_scene_step", None)
        current_step = int(getattr(self, "scene_step_count", 0))
        if was_enabled and last_capture_step != current_step:
            self._write_stable_collection_frame()
        self.stable_collection_capture_enabled = False
        debug = self.info.setdefault("debug", {})
        debug["stable_collection_capture_enabled"] = False
        debug["stable_collection_frame_count"] = int(getattr(self, "stable_collection_frame_count", 0))
        debug["stable_collection_last_capture_scene_step"] = getattr(self, "stable_collection_last_capture_scene_step", None)
        debug["stable_collection_capture_step_deltas"] = self._capture_step_delta_summary(
            "stable_collection_capture_step_deltas"
        )
        return was_enabled

    def _maybe_capture_stable_collection_frame_on_scene_step(self):
        if not self._stable_collection_capture_active():
            return False
        fps = float(max(getattr(self, "COLLECTION_VIDEO_FPS", 30), 1))
        frame_interval = 1.0 / fps
        self.stable_collection_time_accumulator = (
            float(getattr(self, "stable_collection_time_accumulator", 0.0))
            + float(getattr(self, "scene_timestep", 1 / 250))
        )
        captured = False
        while self.stable_collection_time_accumulator + 1e-12 >= float(getattr(self, "stable_collection_next_capture_time", 0.0)):
            if not self._write_stable_collection_frame():
                break
            self.stable_collection_next_capture_time = (
                float(getattr(self, "stable_collection_next_capture_time", 0.0)) + frame_interval
            )
            captured = True
        return captured

    def _eval_scene_step_once(self):
        self._step_scene_with_motion()
        if not getattr(self, "scene_step_counter_enabled", False):
            self.scene_step_count = int(getattr(self, "scene_step_count", 0)) + 1
        self._after_eval_scene_step()

    def _init_policy_eval_grasp_debug(self):
        debug = self.info.setdefault("policy_eval_grasp_debug", {})
        debug.setdefault("active_arm", None)
        debug.setdefault("close_threshold", float(np.round(self.POLICY_EVAL_CLOSE_THRESHOLD, 5)))
        debug.setdefault("close_event_count", 0)
        debug.setdefault("first_close_step", None)
        debug.setdefault("first_close_action_cnt", None)
        debug.setdefault("first_close_gripper", None)
        debug.setdefault("first_close_gap_xy", None)
        debug.setdefault("first_close_gap_z", None)
        debug.setdefault("first_close_gap_xyz", None)
        debug.setdefault("first_close_object_pose", None)
        debug.setdefault("first_close_gripper_pose", None)
        debug.setdefault("first_close_contact_point_count", 0)
        debug.setdefault("first_close_contact_link_count", 0)
        debug.setdefault("first_close_had_contact", False)
        debug.setdefault("first_close_had_dual_contact", False)
        debug.setdefault("best_gap_xy", None)
        debug.setdefault("best_gap_xy_step", None)
        debug.setdefault("best_gap_xy_action_cnt", None)
        debug.setdefault("best_gap_xy_gripper", None)
        debug.setdefault("best_gap_xy_contact_point_count", 0)
        debug.setdefault("best_gap_xy_contact_link_count", 0)
        debug.setdefault("best_gap_xy_had_contact", False)
        debug.setdefault("best_gap_xy_had_dual_contact", False)
        debug.setdefault("best_gap_xy_object_pose", None)
        debug.setdefault("best_gap_xy_gripper_pose", None)
        debug.setdefault("best_gap_z_abs", None)
        debug.setdefault("best_gap_z_abs_step", None)
        debug.setdefault("best_gap_z_abs_action_cnt", None)
        debug.setdefault("best_gap_z_abs_gripper", None)
        debug.setdefault("best_gap_z_abs_contact_point_count", 0)
        debug.setdefault("best_gap_z_abs_contact_link_count", 0)
        debug.setdefault("best_gap_z_abs_had_contact", False)
        debug.setdefault("best_gap_z_abs_had_dual_contact", False)
        debug.setdefault("best_gap_z_abs_object_pose", None)
        debug.setdefault("best_gap_z_abs_gripper_pose", None)
        debug.setdefault("last_step", None)
        debug.setdefault("last_action_cnt", None)
        debug.setdefault("last_gripper", None)
        debug.setdefault("last_gripper_closed", None)
        debug.setdefault("last_gap_xy", None)
        debug.setdefault("last_gap_z", None)
        debug.setdefault("last_gap_xyz", None)
        debug.setdefault("last_object_pose", None)
        debug.setdefault("last_gripper_pose", None)
        debug.setdefault("last_contact_point_count", 0)
        debug.setdefault("last_contact_link_count", 0)
        debug.setdefault("last_had_contact", False)
        debug.setdefault("last_had_dual_contact", False)
        debug.setdefault("closed_with_contact_count", 0)
        debug.setdefault("closed_without_contact_count", 0)
        debug.setdefault("closed_with_dual_contact_count", 0)
        debug.setdefault("close_guard_enabled", False)
        debug.setdefault("close_guard_xy_tol", float(np.round(self.POLICY_EVAL_CLOSE_GUARD_XY_TOL, 5)))
        debug.setdefault("close_guard_z_tol", float(np.round(self.POLICY_EVAL_CLOSE_GUARD_Z_TOL, 5)))
        debug.setdefault("close_guard_hold_open", float(np.round(self.POLICY_EVAL_CLOSE_GUARD_HOLD_OPEN, 5)))
        debug.setdefault("close_guard_hold_count", 0)
        debug.setdefault("close_guard_release_count", 0)
        debug.setdefault("close_guard_first_hold_step", None)
        debug.setdefault("close_guard_first_release_step", None)
        return debug

    def _update_policy_eval_grasp_debug(self):
        if not getattr(self, "eval_mode", False):
            return
        if not self._has_dynamic_target():
            return

        arm_tag = self.selected_arm_tag if self.selected_arm_tag is not None else self._infer_active_arm_tag()
        if arm_tag is None:
            return

        if not getattr(self, "policy_eval_grasp_debug_initialized", False):
            self._init_policy_eval_grasp_debug()
            self.policy_eval_grasp_debug_initialized = True

        debug = self.info.setdefault("policy_eval_grasp_debug", {})
        debug["active_arm"] = str(arm_tag)

        object_pose = self._get_object_pose()
        gripper_pose = self._get_gripper_center_pose(arm_tag)
        if object_pose is None or gripper_pose is None:
            return

        object_pose = np.asarray(object_pose, dtype=np.float64).reshape(-1)
        gripper_pose = np.asarray(gripper_pose, dtype=np.float64).reshape(-1)
        if object_pose.size < 3 or gripper_pose.size < 3:
            return

        gap_vec = object_pose[:3] - gripper_pose[:3]
        gap_xy = float(np.linalg.norm(gap_vec[:2]))
        gap_z = float(gap_vec[2])
        gap_xyz = float(np.linalg.norm(gap_vec[:3]))
        gripper_val = float(self._get_selected_gripper_val(arm_tag))
        gripper_closed = bool(gripper_val <= float(self.POLICY_EVAL_CLOSE_THRESHOLD))
        contact_info = self._get_object_gripper_contact_info(arm_tag)
        contact_point_count = int(len(contact_info["positions"]))
        contact_link_count = int(contact_info["unique_link_count"])
        had_contact = bool(contact_point_count > 0)
        had_dual_contact = bool(contact_link_count >= 2)
        scene_step = int(getattr(self, "scene_step_count", 0))
        action_cnt = int(getattr(self, "take_action_cnt", 0))

        debug["last_step"] = scene_step
        debug["last_action_cnt"] = action_cnt
        debug["last_gripper"] = float(np.round(gripper_val, 5))
        debug["last_gripper_closed"] = gripper_closed
        debug["last_gap_xy"] = float(np.round(gap_xy, 5))
        debug["last_gap_z"] = float(np.round(gap_z, 5))
        debug["last_gap_xyz"] = float(np.round(gap_xyz, 5))
        debug["last_object_pose"] = self._compact_pose(object_pose[:3])
        debug["last_gripper_pose"] = self._compact_pose(gripper_pose[:3])
        debug["last_contact_point_count"] = contact_point_count
        debug["last_contact_link_count"] = contact_link_count
        debug["last_had_contact"] = had_contact
        debug["last_had_dual_contact"] = had_dual_contact

        best_gap_xy = debug.get("best_gap_xy")
        if best_gap_xy is None or gap_xy < float(best_gap_xy):
            debug["best_gap_xy"] = float(np.round(gap_xy, 5))
            debug["best_gap_xy_step"] = scene_step
            debug["best_gap_xy_action_cnt"] = action_cnt
            debug["best_gap_xy_gripper"] = float(np.round(gripper_val, 5))
            debug["best_gap_xy_contact_point_count"] = contact_point_count
            debug["best_gap_xy_contact_link_count"] = contact_link_count
            debug["best_gap_xy_had_contact"] = had_contact
            debug["best_gap_xy_had_dual_contact"] = had_dual_contact
            debug["best_gap_xy_object_pose"] = self._compact_pose(object_pose[:3])
            debug["best_gap_xy_gripper_pose"] = self._compact_pose(gripper_pose[:3])

        best_gap_z_abs = debug.get("best_gap_z_abs")
        gap_z_abs = abs(gap_z)
        if best_gap_z_abs is None or gap_z_abs < float(best_gap_z_abs):
            debug["best_gap_z_abs"] = float(np.round(gap_z_abs, 5))
            debug["best_gap_z_abs_step"] = scene_step
            debug["best_gap_z_abs_action_cnt"] = action_cnt
            debug["best_gap_z_abs_gripper"] = float(np.round(gripper_val, 5))
            debug["best_gap_z_abs_contact_point_count"] = contact_point_count
            debug["best_gap_z_abs_contact_link_count"] = contact_link_count
            debug["best_gap_z_abs_had_contact"] = had_contact
            debug["best_gap_z_abs_had_dual_contact"] = had_dual_contact
            debug["best_gap_z_abs_object_pose"] = self._compact_pose(object_pose[:3])
            debug["best_gap_z_abs_gripper_pose"] = self._compact_pose(gripper_pose[:3])

        if gripper_closed:
            if had_contact:
                debug["closed_with_contact_count"] = int(debug.get("closed_with_contact_count", 0)) + 1
            else:
                debug["closed_without_contact_count"] = int(debug.get("closed_without_contact_count", 0)) + 1
            if had_dual_contact:
                debug["closed_with_dual_contact_count"] = int(debug.get("closed_with_dual_contact_count", 0)) + 1

            if debug.get("first_close_step") is None:
                debug["close_event_count"] = int(debug.get("close_event_count", 0)) + 1
                debug["first_close_step"] = scene_step
                debug["first_close_action_cnt"] = action_cnt
                debug["first_close_gripper"] = float(np.round(gripper_val, 5))
                debug["first_close_gap_xy"] = float(np.round(gap_xy, 5))
                debug["first_close_gap_z"] = float(np.round(gap_z, 5))
                debug["first_close_gap_xyz"] = float(np.round(gap_xyz, 5))
                debug["first_close_object_pose"] = self._compact_pose(object_pose[:3])
                debug["first_close_gripper_pose"] = self._compact_pose(gripper_pose[:3])
                debug["first_close_contact_point_count"] = contact_point_count
                debug["first_close_contact_link_count"] = contact_link_count
                debug["first_close_had_contact"] = had_contact
                debug["first_close_had_dual_contact"] = had_dual_contact

        debug["contact_release_watch_enabled"] = bool(self.contact_release_watch_enabled)
        debug["contact_release_watch_arm"] = None if self.contact_release_watch_arm is None else str(self.contact_release_watch_arm)
        debug["contact_release_confirm_count"] = int(self.contact_release_confirm_count)
        debug["motion_active"] = bool(self.motion_active)
        debug["motion_frozen"] = bool(self.motion_frozen)
        heuristic_debug = self.info.get("heuristic_debug", {})
        if isinstance(heuristic_debug, dict):
            if "contact_release_triggered" in heuristic_debug:
                debug["contact_release_triggered"] = bool(heuristic_debug.get("contact_release_triggered", False))
            if "contact_release_mode" in heuristic_debug:
                debug["contact_release_mode"] = heuristic_debug.get("contact_release_mode")

    def _maybe_apply_policy_eval_close_guard(self, action):
        if not getattr(self, "eval_mode", False):
            return action
        if not self._has_dynamic_target():
            return action
        if str(os.environ.get("LOOPBREAKER_PLACE_CLOSE_GUARD", "0")).lower() not in {"1", "true", "yes", "on"}:
            return action

        arm_tag = self.selected_arm_tag if self.selected_arm_tag is not None else self._infer_active_arm_tag()
        if arm_tag != ArmTag("right"):
            return action

        action = np.asarray(action, dtype=np.float64).reshape(-1).copy()
        right_jointstate = np.asarray(self.robot.get_right_arm_jointState(), dtype=np.float64)
        left_jointstate = np.asarray(self.robot.get_left_arm_jointState(), dtype=np.float64)
        right_gripper_idx = (len(left_jointstate) - 1) + 1 + (len(right_jointstate) - 1)
        if right_gripper_idx < 0 or right_gripper_idx >= action.shape[0]:
            return action

        if not getattr(self, "policy_eval_grasp_debug_initialized", False):
            self._init_policy_eval_grasp_debug()
            self.policy_eval_grasp_debug_initialized = True
        debug = self.info.setdefault("policy_eval_grasp_debug", {})
        debug["close_guard_enabled"] = True

        object_pose = self._get_object_pose()
        gripper_pose = self._get_gripper_center_pose(arm_tag)
        if object_pose is None or gripper_pose is None:
            return action

        object_pose = np.asarray(object_pose, dtype=np.float64).reshape(-1)
        gripper_pose = np.asarray(gripper_pose, dtype=np.float64).reshape(-1)
        if object_pose.size < 3 or gripper_pose.size < 3:
            return action

        gap_xy = float(np.linalg.norm(object_pose[:2] - gripper_pose[:2]))
        gap_z = float(object_pose[2] - gripper_pose[2])
        want_close = bool(float(action[right_gripper_idx]) <= float(self.POLICY_EVAL_CLOSE_THRESHOLD))
        hold_open = bool(
            want_close
            and (
                gap_xy > float(self.POLICY_EVAL_CLOSE_GUARD_XY_TOL)
                or abs(gap_z) > float(self.POLICY_EVAL_CLOSE_GUARD_Z_TOL)
            )
        )

        scene_step = int(getattr(self, "scene_step_count", 0))
        debug["close_guard_last_gap_xy"] = float(np.round(gap_xy, 5))
        debug["close_guard_last_gap_z"] = float(np.round(gap_z, 5))
        debug["close_guard_last_want_close"] = want_close
        debug["close_guard_last_hold_open"] = hold_open
        debug["close_guard_last_step"] = scene_step

        if hold_open:
            action[right_gripper_idx] = max(float(action[right_gripper_idx]), float(self.POLICY_EVAL_CLOSE_GUARD_HOLD_OPEN))
            debug["close_guard_hold_count"] = int(debug.get("close_guard_hold_count", 0)) + 1
            if debug.get("close_guard_first_hold_step") is None:
                debug["close_guard_first_hold_step"] = scene_step
            self.policy_eval_close_guard_release_step = None
        elif want_close and self.policy_eval_close_guard_release_step is None:
            debug["close_guard_release_count"] = int(debug.get("close_guard_release_count", 0)) + 1
            if debug.get("close_guard_first_release_step") is None:
                debug["close_guard_first_release_step"] = scene_step
            self.policy_eval_close_guard_release_step = scene_step

        return action

    def _sync_policy_eval_contact_release_watch(self):
        if not getattr(self, "eval_mode", False):
            return
        if not self._has_dynamic_target():
            return

        arm_tag = self.selected_arm_tag if self.selected_arm_tag is not None else self._infer_active_arm_tag()
        if arm_tag is None:
            return

        debug = self.info.setdefault("policy_eval_grasp_debug", {})
        debug["contact_release_mode"] = "heuristic_like_any_contact"
        debug["contact_release_gripper_max"] = float(np.round(self.CONTACT_RELEASE_GRIPPER_MAX, 5))

        if self.motion_frozen or not self.motion_active:
            if self.contact_release_watch_enabled:
                self._disable_contact_release_watch()
            debug["contact_release_watch_enabled"] = False
            debug["contact_release_watch_arm"] = None
            return

        if self.contact_release_watch_enabled and self.contact_release_watch_arm == arm_tag:
            debug["contact_release_watch_enabled"] = True
            debug["contact_release_watch_arm"] = str(arm_tag)
            return

        self._enable_contact_release_watch(arm_tag)
        debug["contact_release_watch_enabled"] = True
        debug["contact_release_watch_arm"] = str(arm_tag)

    def _before_eval_action_step(self):
        self._sync_policy_eval_contact_release_watch()

    def _take_picture(self):
        if self._stable_collection_capture_active():
            return
        super()._take_picture()

    def _after_eval_scene_step(self):
        if getattr(self, "eval_mode", False):
            self._update_policy_eval_grasp_debug()
        super()._after_eval_scene_step()
        if (
            getattr(self, "eval_mode", False)
            and getattr(self, "eval_terminal_state", None) == "pending"
            and getattr(self, "eval_done", False)
            and getattr(self, "eval_success", False)
        ):
            self._finalize_eval_result(True, "policy_eval_place_success")

    def _get_current_head_camera_rgb(self):
        self._update_render()
        self.cameras.update_picture()
        return self.cameras.get_rgb().get("head_camera", {}).get("rgb")

    def _write_dense_eval_video_frame(self):
        ffmpeg = getattr(self, "eval_video_ffmpeg", None)
        if ffmpeg is None or getattr(ffmpeg, "stdin", None) is None:
            return False
        rgb = self._get_current_head_camera_rgb()
        if rgb is None:
            return False
        ffmpeg.stdin.write(rgb.tobytes())
        self.eval_dense_video_frame_count = int(getattr(self, "eval_dense_video_frame_count", 0)) + 1
        current_step = int(getattr(self, "scene_step_count", 0))
        self._record_capture_step_delta(
            "eval_dense_video_capture_step_deltas",
            "eval_dense_video_last_capture_scene_step",
            current_step,
        )
        self.eval_dense_video_last_capture_scene_step = current_step
        debug = self.info.setdefault("debug", {})
        debug["eval_dense_video_frame_count"] = int(self.eval_dense_video_frame_count)
        debug["eval_dense_video_last_capture_scene_step"] = int(self.eval_dense_video_last_capture_scene_step)
        return True

    def _start_dense_eval_video_capture(self):
        if not self.eval_mode or getattr(self, "eval_video_path", None) is None:
            self.eval_dense_video_capture_enabled = False
            return False
        self.eval_dense_video_capture_enabled = True
        self.eval_dense_video_time_accumulator = 0.0
        self.eval_dense_video_frame_count = 0
        self.eval_dense_video_last_capture_scene_step = None
        self.eval_dense_video_capture_step_deltas = []
        self.eval_post_result_hold_frames_remaining = int(max(0, getattr(self, "EVAL_POST_RESULT_EXTRA_FRAMES", 0)))
        fps = float(max(getattr(self, "EVAL_VIDEO_FPS", self.COLLECTION_VIDEO_FPS), 1))
        self.eval_dense_video_next_capture_time = 1.0 / fps
        debug = self.info.setdefault("debug", {})
        debug["eval_video_fps"] = int(fps)
        debug["eval_dense_video_capture_enabled"] = True
        return self._write_dense_eval_video_frame()

    def _stop_dense_eval_video_capture(self):
        was_enabled = bool(getattr(self, "eval_dense_video_capture_enabled", False))
        self.eval_dense_video_capture_enabled = False
        debug = self.info.setdefault("debug", {})
        debug["eval_dense_video_capture_enabled"] = False
        debug["eval_dense_video_frame_count"] = int(getattr(self, "eval_dense_video_frame_count", 0))
        debug["eval_dense_video_last_capture_scene_step"] = getattr(self, "eval_dense_video_last_capture_scene_step", None)
        debug["eval_dense_video_capture_step_deltas"] = self._capture_step_delta_summary(
            "eval_dense_video_capture_step_deltas"
        )
        return was_enabled

    def _maybe_capture_eval_video_frame_on_scene_step(self):
        if not getattr(self, "eval_dense_video_capture_enabled", False):
            return False
        ffmpeg = getattr(self, "eval_video_ffmpeg", None)
        if ffmpeg is None or getattr(ffmpeg, "stdin", None) is None:
            return False
        fps = float(max(getattr(self, "EVAL_VIDEO_FPS", self.COLLECTION_VIDEO_FPS), 1))
        frame_interval = 1.0 / fps
        self.eval_dense_video_time_accumulator = (
            float(getattr(self, "eval_dense_video_time_accumulator", 0.0))
            + float(getattr(self, "scene_timestep", 1 / 250))
        )
        captured = False
        while self.eval_dense_video_time_accumulator + 1e-12 >= float(getattr(self, "eval_dense_video_next_capture_time", 0.0)):
            if not self._write_dense_eval_video_frame():
                break
            self.eval_dense_video_next_capture_time = (
                float(getattr(self, "eval_dense_video_next_capture_time", 0.0)) + frame_interval
            )
            captured = True
        return captured

    def _capture_dense_eval_video_action_boundary_frame(self):
        if not getattr(self, "eval_dense_video_capture_enabled", False):
            return False
        return self._write_dense_eval_video_frame()

    def append_eval_video_tail_frames(self):
        if not self.eval_mode:
            return 0
        self._stop_dense_eval_video_capture()
        frame_count = int(max(0, getattr(self, "eval_post_result_hold_frames_remaining", 0)))
        if frame_count <= 0:
            return 0
        ffmpeg = getattr(self, "eval_video_ffmpeg", None)
        if ffmpeg is None or getattr(ffmpeg, "stdin", None) is None:
            return 0
        rgb = self._get_current_head_camera_rgb()
        if rgb is None:
            return 0
        frame_bytes = rgb.tobytes()
        for _ in range(frame_count):
            ffmpeg.stdin.write(frame_bytes)
        debug = self.info.setdefault("debug", {})
        debug["eval_post_result_tail_frames_appended"] = int(frame_count)
        self.eval_post_result_hold_frames_remaining = 0
        self.eval_done = True
        return frame_count

    def _finalize_eval_result(self, success, reason):
        if getattr(self, "eval_terminal_state", None) != "pending":
            return
        success = bool(success)
        self.eval_task_success = success
        self.eval_success = success
        self.eval_done = False
        self.eval_terminal_state = "success" if success else "fail"
        self.eval_video_result_tag = "task_success" if success else "task_fail"
        debug = self.info.setdefault("debug", {})
        debug["eval_task_success"] = bool(success)
        debug["eval_terminal_reason"] = str(reason)
        debug["eval_terminal_scene_step"] = int(getattr(self, "scene_step_count", 0))
        self.info.setdefault("info", {})["eval_task_result"] = ("success" if success else "fail")

    def export_episode_debug_json(self):
        if not self.eval_mode:
            return None
        eval_video_path = getattr(self, "eval_video_path", None)
        if eval_video_path is None:
            return None
        payload = {
            "task_name": self.task_name,
            "test_num": int(getattr(self, "test_num", -1)),
            "plan_success": bool(getattr(self, "plan_success", False)),
            "eval_done": bool(getattr(self, "eval_done", False)),
            "eval_success": bool(getattr(self, "eval_success", False)),
            "take_action_cnt": int(getattr(self, "take_action_cnt", 0)),
            "step_lim": getattr(self, "step_lim", None),
            "scene_step_count": int(getattr(self, "scene_step_count", 0)),
            "scene_timestep": float(getattr(self, "scene_timestep", 1 / 250)),
            "info": self.info,
        }
        json_path = os.path.join(str(eval_video_path), f"episode{int(getattr(self, 'test_num', -1))}.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        return json_path

    def _infer_active_arm_tag(self):
        if not self._has_dynamic_target():
            return None
        return self.ACTIVE_ARM_TAG

    def load_actors(self):
        belt_pose = sapien.Pose([0.0, self.OBJECT_MOTION_Y, self.BELT_TOP_Z], [1, 0, 0, 0])
        self.belt = create_box(
            scene=self,
            pose=belt_pose,
            half_size=self.BELT_HALF_SIZE.tolist(),
            color=self.BELT_COLOR,
            is_static=True,
            name="conveyor_belt",
        )
        self.belt_stripe = create_box(
            scene=self,
            pose=sapien.Pose([0.0, self.OBJECT_MOTION_Y, self.BELT_TOP_Z + 0.0045], [1, 0, 0, 0]),
            half_size=[0.24, 0.008, 0.0008],
            color=self.BELT_STRIPE_COLOR,
            is_static=True,
            name="conveyor_stripe",
        )

        start_on_left = True
        self.start_on_left = start_on_left
        belt_exit_abs_x = float(self.BELT_HALF_SIZE[0] + self.object_half_size[0] + self.BELT_EXIT_MARGIN)
        replay_start_x = self.dynamic_replay_metadata.get("start_x")
        if replay_start_x is None:
            start_x = float(np.random.uniform(-0.23, -0.16))
        else:
            start_x = float(replay_start_x)
        target_x = float(self.dynamic_replay_metadata.get("motion_target_x", belt_exit_abs_x))

        self.motion_side_sign = float(self.dynamic_replay_metadata.get("motion_side_sign", -1.0))
        self.motion_direction = float(self.dynamic_replay_metadata.get("motion_direction", 1.0 if target_x > start_x else -1.0))
        self.motion_target_x = target_x
        self.motion_start_x = start_x
        self.grasp_start_trigger_x = float(
            self.dynamic_replay_metadata.get(
                "grasp_start_trigger_x",
                start_x + self.GRASP_START_PROGRESS * (target_x - start_x),
            )
        )

        self.moving_object = create_box(
            scene=self,
            pose=sapien.Pose([start_x, self.OBJECT_MOTION_Y, self.object_table_z], [1, 0, 0, 0]),
            half_size=self.object_half_size.tolist(),
            color=self.OBJECT_COLOR,
            is_static=False,
            name="moving_block",
        )
        self.moving_object.set_mass(self.object_mass)
        self.initial_object_z = float(self.object_table_z)

        self.target_box = create_actor(
            scene=self,
            pose=self.TARGET_BOX_POSE,
            modelname="062_plasticbox",
            convex=True,
            is_static=True,
            model_id=self.TARGET_BOX_MODEL_ID,
        )

        self.add_prohibit_area(self.moving_object, padding=0.05)
        self.add_prohibit_area(self.target_box, padding=0.08)
        self.set_key_objects({
            "moving_block": self.moving_object,
            "target_box": self.target_box,
        })

    def get_traj_metadata(self):
        return {
            "dynamic_replay": {
                "motion_speed": float(self.motion_speed),
                "motion_direction": float(self.motion_direction),
                "motion_target_x": float(self.motion_target_x),
                "motion_side_sign": float(self.motion_side_sign),
                "start_on_left": bool(self.start_on_left),
                "start_x": float(self.motion_start_x),
                "grasp_start_trigger_x": float(self.grasp_start_trigger_x),
                "reaction_delay_sec": float(self.dynamic_reaction_delay_sec or 0.0),
            }
        }

    def _get_moving_object_dynamic_component(self):
        if not self._has_dynamic_target():
            return None
        actor_entity = getattr(self.moving_object, "actor", self.moving_object)
        getter = getattr(actor_entity, "find_component_by_type", None)
        if callable(getter):
            return getter(sapien.physx.PhysxRigidDynamicComponent)
        return None

    def _set_moving_object_kinematic(self, enabled: bool):
        dynamic_comp = self._get_moving_object_dynamic_component()
        if dynamic_comp is None:
            return
        try:
            dynamic_comp.set_kinematic(enabled)
        except Exception:
            pass
        if not enabled:
            dynamic_comp.set_linear_velocity(np.zeros(3, dtype=np.float64))
            dynamic_comp.set_angular_velocity(np.zeros(3, dtype=np.float64))

    def _set_moving_object_linear_velocity(self, linear_velocity):
        dynamic_comp = self._get_moving_object_dynamic_component()
        if dynamic_comp is None:
            return
        linear_velocity = np.asarray(linear_velocity, dtype=np.float64)
        dynamic_comp.set_linear_velocity(linear_velocity)
        dynamic_comp.set_angular_velocity(np.zeros(3, dtype=np.float64))

    def _apply_eval_contact_release_handoff(self):
        velocity = getattr(self, "eval_handoff_velocity", None)
        steps_remaining = int(getattr(self, "eval_handoff_steps_remaining", 0))
        if velocity is None or steps_remaining <= 0:
            return False
        self._set_moving_object_linear_velocity(velocity)
        debug = self.info.setdefault("heuristic_debug", {})
        debug["contact_release_handoff_velocity"] = self._compact_pose(velocity)
        debug["contact_release_handoff_steps_remaining"] = steps_remaining
        self.eval_handoff_velocity = np.asarray(velocity, dtype=np.float64) * float(self.EVAL_CONTACT_RELEASE_HANDOFF_DECAY)
        self.eval_handoff_steps_remaining = max(0, steps_remaining - 1)
        return True

    def _trigger_eval_contact_release(self, mode: str):
        inherited_velocity = np.array([
            self.motion_direction * self.motion_speed,
            0.0,
            0.0,
        ], dtype=np.float64)
        self.motion_started = False
        self.motion_active = False
        self.motion_frozen = True
        self.dynamic_motion_velocity_xy = np.zeros(2, dtype=np.float64)
        self._set_moving_object_kinematic(False)
        self._set_moving_object_linear_velocity(inherited_velocity)
        self.eval_handoff_velocity = inherited_velocity * float(self.EVAL_CONTACT_RELEASE_HANDOFF_DECAY)
        self.eval_handoff_steps_remaining = int(self.EVAL_CONTACT_RELEASE_HANDOFF_STEPS)
        self.info.setdefault("heuristic_debug", {})["contact_release_triggered"] = True
        self.info.setdefault("heuristic_debug", {})["contact_release_mode"] = str(mode)
        self.info.setdefault("heuristic_debug", {})["contact_release_inherited_velocity"] = self._compact_pose(inherited_velocity)
        self.info.setdefault("heuristic_debug", {})["contact_release_handoff_initial_velocity"] = self._compact_pose(self.eval_handoff_velocity)
        self.info.setdefault("heuristic_debug", {})["contact_release_handoff_decay"] = float(self.EVAL_CONTACT_RELEASE_HANDOFF_DECAY)
        self.info.setdefault("heuristic_debug", {})["contact_release_handoff_steps"] = int(self.EVAL_CONTACT_RELEASE_HANDOFF_STEPS)
        self._disable_contact_release_watch()

    def _get_object_pose(self):
        if not self._has_dynamic_target():
            return None
        return np.asarray(self.moving_object.get_pose().p, dtype=np.float64)

    def _get_object_linear_velocity(self):
        if self.motion_active and not self.motion_frozen:
            return np.array([
                self.dynamic_motion_velocity_xy[0],
                self.dynamic_motion_velocity_xy[1],
                0.0,
            ], dtype=np.float64)
        return np.zeros(3, dtype=np.float64)

    def _start_motion_if_needed(self):
        if not self._has_dynamic_target():
            return
        if self.motion_started or self.motion_frozen:
            return
        self.motion_started = True
        self.motion_active = True
        self._set_moving_object_kinematic(True)

    def _stop_dynamic_motion(self):
        if not self._has_dynamic_target():
            return
        self.motion_started = False
        self.motion_active = False
        self.motion_frozen = True
        self.dynamic_motion_velocity_xy = np.zeros(2, dtype=np.float64)
        self._set_moving_object_kinematic(False)

    def _advance_moving_object(self):
        if not self._has_dynamic_target() or not self.motion_active or self.motion_frozen:
            return

        actor_entity = getattr(self.moving_object, "actor", self.moving_object)
        pose = actor_entity.get_pose()
        pose_p = np.asarray(pose.p, dtype=np.float64).copy()
        dt = float(self.scene.get_timestep())
        next_x = pose_p[0] + self.motion_direction * self.motion_speed * dt
        end_x = float(self.motion_target_x)

        reached_end = (
            (self.motion_direction > 0 and next_x >= end_x)
            or (self.motion_direction < 0 and next_x <= end_x)
        )
        if reached_end:
            pose_p[0] = end_x
            actor_entity.set_pose(sapien.Pose(pose_p, pose.q))
            self._stop_dynamic_motion()
            return

        pose_p[0] = float(next_x)
        actor_entity.set_pose(sapien.Pose(pose_p, pose.q))
        self.dynamic_motion_velocity_xy = np.array([self.motion_direction * self.motion_speed, 0.0], dtype=np.float64)

    def _step_scene_with_motion(self):
        if self._maybe_release_dynamic_on_contact():
            self._apply_eval_contact_release_handoff()
            self.scene.step()
            return
        if self._has_dynamic_target():
            self._advance_moving_object()
        self._apply_eval_contact_release_handoff()
        self.scene.step()
        self._maybe_release_dynamic_on_contact()

    def _sample_dynamic_target_pose(self, arm_tag: ArmTag):
        del arm_tag
        cur_pose = self._get_object_pose()
        if cur_pose is None or cur_pose.size < 3 or self.motion_target_x is None:
            raise ValueError("failed to read object pose for dynamic target sampling")
        target = cur_pose.copy()
        target[0] = float(self.motion_target_x)
        target[1] = float(self.OBJECT_MOTION_Y)
        return target

    def _has_reached_grasp_start_trigger(self):
        obj_pose = self._get_object_pose()
        if obj_pose is None or obj_pose.size < 1:
            return False
        x = float(obj_pose[0])
        if self.grasp_start_trigger_x is None:
            return False
        if self.motion_direction > 0:
            return x >= float(self.grasp_start_trigger_x) - self.GRASP_START_X_TOL
        return x <= float(self.grasp_start_trigger_x) + self.GRASP_START_X_TOL

    def _wait_until_grasp_start_trigger(self):
        if not self._has_dynamic_target():
            return False
        obj_pose = self._get_object_pose()
        if obj_pose is None or obj_pose.size < 1:
            self.last_plan_fail_stage = "wait_grasp_start_trigger:no_object_pose"
            return False
        cur_x = float(obj_pose[0])
        if self.grasp_start_trigger_x is None:
            self.last_plan_fail_stage = "wait_grasp_start_trigger:no_trigger_x"
            return False
        trigger_x = float(self.grasp_start_trigger_x)
        remain_dist = max(0.0, abs(trigger_x - cur_x))
        wait_sec = remain_dist / max(self.motion_speed, 1e-6) + 0.8
        wait_sec = float(np.clip(wait_sec, 2.0, 8.0))
        max_steps = max(1, int(np.ceil(wait_sec / self.scene.get_timestep())))
        self.info["wait_grasp_start_sec"] = float(np.round(wait_sec, 5))
        self.info["wait_grasp_start_x"] = float(np.round(cur_x, 5))
        self.info["grasp_start_trigger_x"] = float(np.round(trigger_x, 5))
        save_freq = self.save_freq
        if save_freq is not None:
            self._take_picture()
        for step_idx in range(max_steps):
            if self._has_reached_grasp_start_trigger():
                self.info["grasp_start_step"] = int(step_idx)
                self.info["grasp_start_pose"] = self._compact_pose(self._get_object_pose())
                if save_freq is not None:
                    self._take_picture()
                return True
            self._step_scene_with_motion()
            if self.render_freq and step_idx % self.render_freq == 0:
                self._update_render()
                self.viewer.render()
            if save_freq is not None and step_idx % save_freq == 0:
                self._update_render()
                self._take_picture()
            if not self.motion_active and not self.motion_frozen:
                break
            if self.motion_frozen and not self._has_reached_grasp_start_trigger():
                break
        if save_freq is not None:
            self._take_picture()
        self.last_plan_fail_stage = "wait_grasp_start_trigger"
        return False

    def _prepare_hover_grasp_pose(self, arm_tag: ArmTag):
        grasp_pose_pair = self.choose_grasp_pose(
            self.moving_object,
            arm_tag=arm_tag,
            pre_dis=self.HOVER_PRE_GRASP_DIS,
            target_dis=self.FINAL_GRASP_DIS,
        )
        if grasp_pose_pair is None:
            return None
        try:
            pre_grasp_pose, _ = grasp_pose_pair
        except (TypeError, ValueError):
            pre_grasp_pose = None
        if pre_grasp_pose is None:
            return None
        pre_grasp_pose = np.asarray(pre_grasp_pose, dtype=np.float64).copy()
        self.info["hover_pre_grasp_pose"] = [float(x) for x in pre_grasp_pose.tolist()]
        return [float(x) for x in pre_grasp_pose.tolist()]

    def _get_gripper_center_pose(self, arm_tag: ArmTag):
        if arm_tag == ArmTag("left"):
            return np.asarray(self.robot.get_left_endpose(), dtype=np.float64)
        return np.asarray(self.robot.get_right_endpose(), dtype=np.float64)

    def _get_selected_gripper_links(self, arm_tag: ArmTag):
        gripper = self.robot.left_gripper if arm_tag == ArmTag("left") else self.robot.right_gripper
        return [g[0].child_link for g in gripper if g[0] is not None]

    def _get_object_gripper_contact_info(self, arm_tag: ArmTag):
        target_entity = getattr(self.moving_object, "actor", self.moving_object)
        target_ids = {id(target_entity)}
        target_name = self.moving_object.get_name()
        link_ids = {id(link) for link in self._get_selected_gripper_links(arm_tag)}
        unique_links = set()
        positions = []

        for contact in self.scene.get_contacts():
            body0 = contact.bodies[0].entity
            body1 = contact.bodies[1].entity
            if id(body0) in target_ids or body0.name == target_name:
                other = body1
            elif id(body1) in target_ids or body1.name == target_name:
                other = body0
            else:
                continue
            if id(other) not in link_ids:
                continue
            unique_links.add(id(other))
            for point in contact.points:
                positions.append(point.position)
        return {
            "positions": positions,
            "unique_link_count": len(unique_links),
        }

    def _get_dynamic_hover_center_xy(self):
        obj_pose = self._get_object_pose()
        if obj_pose is None or obj_pose.size < 2:
            return None
        lead_xy = np.asarray(obj_pose[:2], dtype=np.float64).copy()
        lead_xy[0] = float(lead_xy[0] + self.motion_direction * self.motion_speed * self.DYNAMIC_HOVER_TARGET_LEAD_TIME)
        lead_xy[1] = float(self.OBJECT_MOTION_Y + self.DYNAMIC_GRASP_Y_OFFSET)
        return lead_xy

    def _grasp_from_follow_pose(self, arm_tag: ArmTag, target_xy: np.ndarray, gripper_pos: float = 0.0):
        current_pose = np.asarray(self.get_arm_pose(arm_tag), dtype=np.float64).copy()
        descend_pose = current_pose.copy()
        descend_pose[0] = float(target_xy[0])
        descend_pose[1] = float(target_xy[1])
        descend_pose[2] = float(
            current_pose[2] - max(self.HOVER_PRE_GRASP_DIS - self.FINAL_GRASP_DIS, 0.0)
        )
        return arm_tag, [
            Action(
                arm_tag,
                "move",
                target_pose=descend_pose,
                constraint_pose=[1, 1, 1, 0, 0, 0],
            ),
            Action(arm_tag, "close", target_gripper_pos=gripper_pos),
        ]

    def _build_gripper_control(self, arm_tag: ArmTag, target_pos: float, num_step: int):
        current_pos = self._get_selected_gripper_val(arm_tag)
        result = np.linspace(current_pos, target_pos, num_step, dtype=np.float64)
        control = {
            "left_arm": None,
            "left_gripper": None,
            "right_arm": None,
            "right_gripper": None,
        }
        gripper_seq = {
            "result": result,
            "num_step": int(num_step),
            "per_step": float((target_pos - current_pos) / max(num_step, 1)),
        }
        if arm_tag == ArmTag("left"):
            control["left_gripper"] = gripper_seq
        else:
            control["right_gripper"] = gripper_seq
        return control

    def _fast_close_gripper(self, arm_tag: ArmTag, target_pos: float = 0.0):
        control_seq = self._build_gripper_control(
            arm_tag=arm_tag,
            target_pos=float(target_pos),
            num_step=self.FAST_GRIPPER_CLOSE_STEPS,
        )
        self.take_dense_action(control_seq)
        return bool(self.plan_success)

    def _build_arm_control_to_pose(self, arm_tag: ArmTag, target_pose):
        if arm_tag == ArmTag("left"):
            return self.left_move_to_pose(pose=target_pose, constraint_pose=[1, 1, 1, 0, 0, 0])
        return self.right_move_to_pose(pose=target_pose, constraint_pose=[1, 1, 1, 0, 0, 0])

    def _execute_follow_grasp(self, arm_tag: ArmTag, target_xy: np.ndarray):
        self._enable_contact_release_watch(arm_tag)
        start_pose = np.asarray(self.get_arm_pose(arm_tag), dtype=np.float64).copy()
        total_descend = max(self.HOVER_PRE_GRASP_DIS - self.FINAL_GRASP_DIS, 0.0)
        final_z = float(start_pose[2] - total_descend - self.DYNAMIC_DESCEND_EXTRA_DEPTH)
        initial_obj_pose = self._get_object_pose()
        if initial_obj_pose is not None and np.asarray(initial_obj_pose).size >= 3:
            final_z = min(final_z, float(initial_obj_pose[2]) + self.DYNAMIC_GRASP_EE_OBJECT_Z_GAP)
        heuristic_debug = self.info.setdefault("heuristic_debug", {})
        heuristic_debug["descend_start_pose"] = self._compact_pose(start_pose)
        heuristic_debug["descend_total_budget"] = float(np.round(total_descend, 5))
        heuristic_debug["descend_extra_depth"] = float(np.round(self.DYNAMIC_DESCEND_EXTRA_DEPTH, 5))
        heuristic_debug["descend_final_target_z"] = float(np.round(final_z, 5))
        heuristic_debug["descend_requested_target_xy"] = [float(x) for x in np.asarray(target_xy, dtype=np.float64).tolist()]

        for descend_step in range(self.DYNAMIC_DESCEND_STEPS):
            cur_pose = np.asarray(self.get_arm_pose(arm_tag), dtype=np.float64).copy()
            cur_obj_pose = self._get_object_pose()
            if cur_obj_pose is None or cur_obj_pose.size < 2:
                self._disable_contact_release_watch()
                return False
            block_vel = self._get_object_linear_velocity()
            grasp_target_xy = np.asarray(cur_obj_pose[:2], dtype=np.float64).copy()
            grasp_target_xy += self.DYNAMIC_DESCEND_LEAD_TIME * block_vel[:2]
            grasp_target_xy[0] = float(
                grasp_target_xy[0]
                - self.motion_direction * self.DYNAMIC_GRASP_TARGET_BACKOFF
                + self.motion_direction * self.DYNAMIC_DESCEND_FORWARD_OFFSET
            )
            grasp_target_xy[1] = float(grasp_target_xy[1] + self.DYNAMIC_GRASP_Y_OFFSET)

            gripper_center_pose = self._get_gripper_center_pose(arm_tag)
            center_err_xy = grasp_target_xy - gripper_center_pose[:2]
            center_err_norm = float(np.linalg.norm(center_err_xy))
            if center_err_norm > self.DYNAMIC_DESCEND_XY_MAX_STEP:
                center_err_xy *= self.DYNAMIC_DESCEND_XY_MAX_STEP / max(center_err_norm, 1e-8)

            descend_pose = cur_pose.copy()
            descend_pose[0] = float(descend_pose[0] + center_err_xy[0])
            descend_pose[1] = float(descend_pose[1] + center_err_xy[1])
            progress = float(descend_step + 1) / float(self.DYNAMIC_DESCEND_STEPS)
            descend_pose[2] = float(start_pose[2] + progress * (final_z - start_pose[2]))

            arm_control = self._build_arm_control_to_pose(arm_tag, descend_pose)
            if arm_control is None or self.plan_success is False:
                self._disable_contact_release_watch()
                return False

            gripper_target = 1.0
            if progress >= self.DYNAMIC_DESCEND_CLOSE_START:
                close_progress = (progress - self.DYNAMIC_DESCEND_CLOSE_START) / max(
                    1.0 - self.DYNAMIC_DESCEND_CLOSE_START, 1e-6
                )
                gripper_target = float(np.clip(1.0 - close_progress, 0.0, 1.0))
            gripper_control = self._build_gripper_control(
                arm_tag=arm_tag,
                target_pos=gripper_target,
                num_step=max(1, int(arm_control["position"].shape[0])),
            )
            control_seq = {
                "left_arm": None,
                "left_gripper": None,
                "right_arm": None,
                "right_gripper": None,
            }
            if arm_tag == ArmTag("left"):
                control_seq["left_arm"] = arm_control
                control_seq["left_gripper"] = gripper_control["left_gripper"]
            else:
                control_seq["right_arm"] = arm_control
                control_seq["right_gripper"] = gripper_control["right_gripper"]
            descend_gap_z = None
            if cur_obj_pose.size >= 3:
                descend_gap_z = float(descend_pose[2] - float(cur_obj_pose[2]))
            heuristic_debug["descend_step"] = int(descend_step + 1)
            heuristic_debug["descend_progress"] = float(np.round(progress, 5))
            heuristic_debug["descend_current_pose"] = self._compact_pose(cur_pose)
            heuristic_debug["descend_object_pose"] = self._compact_pose(cur_obj_pose)
            heuristic_debug["descend_object_velocity"] = self._compact_pose(block_vel)
            heuristic_debug["descend_target_xy"] = [
                float(x) for x in grasp_target_xy.tolist()
            ]
            heuristic_debug["descend_center_err_xy"] = self._compact_pose(center_err_xy)
            heuristic_debug["descend_center_err_norm"] = float(np.round(center_err_norm, 5))
            heuristic_debug["descend_pose"] = self._compact_pose(descend_pose)
            heuristic_debug["descend_target_z"] = float(np.round(descend_pose[2], 5))
            heuristic_debug["descend_gap_to_object_z"] = None if descend_gap_z is None else float(np.round(descend_gap_z, 5))
            heuristic_debug["descend_gripper_target"] = float(np.round(gripper_target, 5))
            _place_trace(
                "[place_trace] follow_grasp_descend "
                f"step={descend_step + 1}/{self.DYNAMIC_DESCEND_STEPS} "
                f"progress={round(progress, 4)} "
                f"ee_z={round(float(cur_pose[2]), 5)} "
                f"target_z={round(float(descend_pose[2]), 5)} "
                f"obj_z={round(float(cur_obj_pose[2]), 5) if cur_obj_pose.size >= 3 else 'na'} "
                f"gap_z={round(float(descend_gap_z), 5) if descend_gap_z is not None else 'na'} "
                f"xy_err={round(float(center_err_norm), 5)} "
                f"gripper={round(float(gripper_target), 5)}",
                flush=True,
            )
            self.take_dense_action(control_seq)
            if self.plan_success is False or (
                self.step_lim is not None and self.take_action_cnt >= self.step_lim
            ):
                self._disable_contact_release_watch()
                return False
            if self._moving_grasp_succeeded(arm_tag):
                break

        if self._get_selected_gripper_val(arm_tag) > 0.0 and not self._fast_close_gripper(arm_tag, target_pos=0.0):
            self._disable_contact_release_watch()
            return False
        contact_switched = self._release_object_to_dynamic_on_contact(arm_tag, self.POST_GRASP_WAIT)
        heuristic_debug = self.info.get("heuristic_debug", {})
        release_triggered = bool(heuristic_debug.get("contact_release_triggered", False))
        if not contact_switched and not release_triggered:
            self._disable_contact_release_watch()
        contact_switched = bool(contact_switched or release_triggered)
        moving_grasp_ok = self._moving_grasp_succeeded(arm_tag)
        stable_post_release_contact = self._has_stable_post_release_contact_from_history(
            heuristic_debug.get("post_release_contact_points", []),
            heuristic_debug.get("post_release_contact_links", []),
        )
        selected_gripper_closed = (
            self.is_left_gripper_close()
            if arm_tag == ArmTag("left")
            else self.is_right_gripper_close()
        )
        ready_for_lift = bool(moving_grasp_ok or (contact_switched and selected_gripper_closed and stable_post_release_contact))
        heuristic_debug = self.info.get("heuristic_debug", {})
        final_arm_pose = np.asarray(self.get_arm_pose(arm_tag), dtype=np.float64).copy()
        final_obj_pose = self._get_object_pose()
        heuristic_debug["follow_grasp_final_arm_pose"] = self._compact_pose(final_arm_pose)
        heuristic_debug["follow_grasp_final_object_pose"] = self._compact_pose(final_obj_pose)
        heuristic_debug["follow_grasp_contact_switched"] = bool(contact_switched)
        heuristic_debug["follow_grasp_stable_post_release_contact"] = bool(stable_post_release_contact)
        heuristic_debug["follow_grasp_ready_for_lift"] = bool(ready_for_lift)
        heuristic_debug["follow_grasp_selected_gripper_closed"] = bool(selected_gripper_closed)
        if final_obj_pose is not None and np.asarray(final_obj_pose).size >= 3:
            heuristic_debug["follow_grasp_final_gap_z"] = float(np.round(float(final_arm_pose[2]) - float(final_obj_pose[2]), 5))
        _place_trace(
            "[place_trace] follow_grasp_result "
            f"contact_switched={contact_switched} "
            f"moving_grasp_ok={moving_grasp_ok} "
            f"ready_for_lift={ready_for_lift} "
            f"link_count={heuristic_debug.get('moving_grasp_contact_link_count')} "
            f"point_count={heuristic_debug.get('moving_grasp_contact_point_count')} "
            f"contact_release_count={heuristic_debug.get('contact_release_confirm_count')} "
            f"motion_frozen={heuristic_debug.get('moving_grasp_motion_frozen')} "
            f"motion_active={heuristic_debug.get('moving_grasp_motion_active')} "
            f"final_gap_z={heuristic_debug.get('follow_grasp_final_gap_z')}",
            flush=True,
        )
        return ready_for_lift

    def _wait_until_motion_end(self, extra_wait: float = 0.1):
        if not self._has_dynamic_target():
            return
        if self.motion_active and not self.motion_frozen and self.motion_target_x is not None:
            obj_pose = self._get_object_pose()
            if obj_pose is not None and obj_pose.size >= 1:
                remain_dist = abs(float(self.motion_target_x) - float(obj_pose[0]))
                wait_sec = remain_dist / max(self.motion_speed, 1e-6) + float(extra_wait)
                self.wait(min(max(wait_sec, 0.0), 8.0))

    def _compute_dynamic_motion_state(self, start_xy, direction_xy, target_dist: float, stage_name: str):
        del stage_name
        cur_pose = self._get_object_pose()
        if cur_pose is None or cur_pose.size < 2:
            return None
        block_vel = self._get_object_linear_velocity()
        cur_xy = cur_pose[:2].copy()
        traveled = float(np.dot(cur_xy - start_xy, direction_xy))
        remain = float(target_dist - traveled)
        block_speed = float(np.linalg.norm(block_vel[:2]))
        return cur_xy, remain, block_vel, block_speed

    def _compute_follow_xy_command(self, arm_tag: ArmTag, predicted_xy):
        gripper_center_pose = self._get_gripper_center_pose(arm_tag)
        err_xy = np.asarray(predicted_xy, dtype=np.float64).reshape(-1)[:2] - gripper_center_pose[:2]
        err_norm = float(np.linalg.norm(err_xy))
        if err_norm < self.DYNAMIC_FOLLOW_DEADBAND:
            return np.zeros(2, dtype=np.float64)
        if err_norm > self.DYNAMIC_FOLLOW_MAX_STEP_XY:
            err_xy *= self.DYNAMIC_FOLLOW_MAX_STEP_XY / max(err_norm, 1e-8)
        return err_xy

    def _should_attempt_dynamic_grasp(self, progress: float, grasp_target_xy, gripper_center_xy):
        if float(progress) < float(self.DYNAMIC_GRASP_PROGRESS_MIN):
            return False
        grasp_err_xy = np.asarray(grasp_target_xy, dtype=np.float64).reshape(-1)[:2] - np.asarray(
            gripper_center_xy,
            dtype=np.float64,
        ).reshape(-1)[:2]
        if (
            abs(float(grasp_err_xy[0])) <= float(self.DYNAMIC_GRASP_TRIGGER_X)
            and abs(float(grasp_err_xy[1])) <= float(self.DYNAMIC_GRASP_TRIGGER_Y)
        ):
            return True
        return bool(
            float(progress) >= float(self.DYNAMIC_LATE_GRASP_PROGRESS_MIN)
            and abs(float(grasp_err_xy[0])) <= float(self.DYNAMIC_LATE_GRASP_TRIGGER_X)
            and abs(float(grasp_err_xy[1])) <= float(self.DYNAMIC_LATE_GRASP_TRIGGER_Y)
        )

    def _has_stable_post_release_contact_from_history(self, contact_points, contact_links):
        min_steps = int(self.POST_RELEASE_STABLE_CONTACT_MIN_STEPS)
        run_length = 0
        for point_count, link_count in zip(contact_points, contact_links):
            if int(point_count) > 0 and int(link_count) > 0:
                run_length += 1
                if run_length >= min_steps:
                    return True
            else:
                run_length = 0
        return False

    def _moving_grasp_succeeded(self, arm_tag: ArmTag):
        contact_info = self._get_object_gripper_contact_info(arm_tag)
        object_contacts = contact_info["positions"]
        unique_link_count = int(contact_info["unique_link_count"])
        selected_gripper_closed = (
            self.is_left_gripper_close()
            if arm_tag == ArmTag("left")
            else self.is_right_gripper_close()
        )
        object_pose = self._get_object_pose()
        object_height = None if object_pose is None or object_pose.size < 3 else float(object_pose[2])
        lifted_enough = bool(
            object_height is not None
            and self.initial_object_z is not None
            and object_height > float(self.initial_object_z) + 0.004
        )
        heuristic_debug = self.info.setdefault("heuristic_debug", {})
        heuristic_debug["moving_grasp_contact_point_count"] = int(len(object_contacts))
        heuristic_debug["moving_grasp_contact_link_count"] = unique_link_count
        heuristic_debug["moving_grasp_motion_frozen"] = bool(self.motion_frozen)
        heuristic_debug["moving_grasp_motion_active"] = bool(self.motion_active)
        heuristic_debug["moving_grasp_has_contact"] = bool(len(object_contacts) > 0)
        heuristic_debug["moving_grasp_object_height"] = None if object_height is None else float(np.round(object_height, 5))
        heuristic_debug["moving_grasp_lifted_enough"] = bool(lifted_enough)
        return bool(
            selected_gripper_closed
            and self.motion_frozen
            and (
                unique_link_count >= 2
                or (len(object_contacts) > 0 and lifted_enough)
            )
        )

    def _has_object_gripper_contact(self, arm_tag: ArmTag, require_dual_finger: bool = False):
        contact_info = self._get_object_gripper_contact_info(arm_tag)
        if require_dual_finger:
            return contact_info["unique_link_count"] >= 2
        return len(contact_info["positions"]) > 0

    def _enable_contact_release_watch(self, arm_tag: ArmTag):
        self.contact_release_watch_enabled = True
        self.contact_release_watch_arm = arm_tag
        self.contact_release_confirm_count = 0

    def _disable_contact_release_watch(self):
        self.contact_release_watch_enabled = False
        self.contact_release_watch_arm = None
        self.contact_release_confirm_count = 0

    def _maybe_release_dynamic_on_contact(self):
        if not self.contact_release_watch_enabled:
            return False
        if not self.motion_active or self.motion_frozen:
            return False
        arm_tag = self.contact_release_watch_arm
        if arm_tag is None:
            return False
        gripper_open = (
            self.robot.get_left_arm_jointState()[-1]
            if arm_tag == ArmTag("left")
            else self.robot.get_right_arm_jointState()[-1]
        )
        heuristic_debug = self.info.setdefault("heuristic_debug", {})
        heuristic_debug["contact_release_gripper"] = float(gripper_open)
        if float(gripper_open) > self.CONTACT_RELEASE_GRIPPER_MAX:
            self.contact_release_confirm_count = 0
            return False
        contact_info = self._get_object_gripper_contact_info(arm_tag)
        contact_point_count = int(len(contact_info["positions"]))
        contact_link_count = int(contact_info["unique_link_count"])
        heuristic_debug["contact_link_count"] = contact_link_count
        heuristic_debug["contact_point_count"] = contact_point_count
        heuristic_debug["contact_has_points"] = bool(contact_point_count > 0)

        object_pose = self._get_object_pose()
        gripper_pose = self._get_gripper_center_pose(arm_tag)
        near_grasp_geometry = False
        gap_xy = None
        gap_z = None
        if object_pose is not None and gripper_pose is not None:
            object_pose = np.asarray(object_pose, dtype=np.float64).reshape(-1)
            gripper_pose = np.asarray(gripper_pose, dtype=np.float64).reshape(-1)
            if object_pose.size >= 3 and gripper_pose.size >= 3:
                gap_xy = float(np.linalg.norm(object_pose[:2] - gripper_pose[:2]))
                gap_z = float(object_pose[2] - gripper_pose[2])
                near_grasp_geometry = bool(
                    gap_xy <= float(self.EVAL_CONTACT_RELEASE_GEOM_XY_TOL)
                    and abs(gap_z) <= float(self.EVAL_CONTACT_RELEASE_GEOM_Z_TOL)
                )
        heuristic_debug["contact_release_gap_xy"] = None if gap_xy is None else float(np.round(gap_xy, 5))
        heuristic_debug["contact_release_gap_z"] = None if gap_z is None else float(np.round(gap_z, 5))
        heuristic_debug["contact_release_near_grasp_geometry"] = bool(near_grasp_geometry)

        has_contact_signal = bool(contact_point_count > 0)
        descend_progress_value = heuristic_debug.get("descend_progress")
        has_descend_progress = descend_progress_value is not None
        descend_progress = float(descend_progress_value or 0.0)
        policy_eval_contact_signal_ready = bool(
            getattr(self, "eval_mode", False)
            and not has_descend_progress
            and has_contact_signal
        )
        policy_eval_closed_ready = bool(
            getattr(self, "eval_mode", False)
            and not has_descend_progress
            and float(gripper_open) <= float(self.POLICY_EVAL_CLOSE_THRESHOLD)
        )
        policy_eval_contact_ready = bool(policy_eval_contact_signal_ready and policy_eval_closed_ready)
        contact_ready = bool(
            has_contact_signal
            and float(gripper_open) <= float(self.CONTACT_RELEASE_CONTACT_GRIPPER_MAX)
            and descend_progress >= float(self.CONTACT_RELEASE_CONTACT_MIN_DESCEND_PROGRESS)
        )
        geometry_ready = bool(
            near_grasp_geometry
            and float(gripper_open) <= float(self.CONTACT_RELEASE_GEOM_GRIPPER_MAX)
            and descend_progress >= float(self.CONTACT_RELEASE_GEOM_MIN_DESCEND_PROGRESS)
        )
        heuristic_debug["contact_release_policy_eval_contact_ready"] = bool(policy_eval_contact_signal_ready)
        heuristic_debug["contact_release_policy_eval_closed_ready"] = bool(policy_eval_closed_ready)
        heuristic_debug["contact_release_contact_ready"] = bool(contact_ready or policy_eval_contact_ready)
        heuristic_debug["contact_release_geometry_ready"] = bool(geometry_ready)
        if not contact_ready and not geometry_ready and not policy_eval_contact_ready:
            self.contact_release_confirm_count = 0
            return False

        self.contact_release_confirm_count += 1
        heuristic_debug["contact_release_confirm_count"] = int(self.contact_release_confirm_count)
        if self.contact_release_confirm_count < self.CONTACT_RELEASE_CONFIRM_STEPS:
            return False

        release_mode = "confirmed_contact" if (contact_ready or policy_eval_contact_ready) else "geometry_fallback"
        self._trigger_eval_contact_release(release_mode)
        return True

    def _release_object_to_dynamic_on_contact(self, arm_tag: ArmTag, duration: float):
        self._enable_contact_release_watch(arm_tag)
        steps = max(1, int(np.ceil(duration / self.scene.get_timestep())))
        save_freq = self.save_freq
        if save_freq is not None:
            self._take_picture()

        contact_switched = False
        post_release_contact_points = []
        post_release_contact_links = []
        post_release_object_heights = []
        for step_idx in range(steps):
            self._step_scene_with_motion()
            if self.info.get("heuristic_debug", {}).get("contact_release_triggered", False):
                contact_switched = True
                self.info.setdefault("heuristic_debug", {})["contact_release_step"] = int(step_idx)
            if contact_switched and len(post_release_contact_points) < int(self.POST_RELEASE_CONTACT_SAMPLE_STEPS):
                contact_info = self._get_object_gripper_contact_info(arm_tag)
                post_release_contact_points.append(int(len(contact_info["positions"])))
                post_release_contact_links.append(int(contact_info["unique_link_count"]))
                object_pose = self._get_object_pose()
                post_release_object_heights.append(None if object_pose is None or object_pose.size < 3 else float(np.round(object_pose[2], 5)))
            if contact_switched and len(post_release_contact_points) >= int(self.POST_RELEASE_CONTACT_SAMPLE_STEPS):
                break
            if self.render_freq and step_idx % self.render_freq == 0:
                self._update_render()
                self.viewer.render()
            if save_freq is not None and step_idx % save_freq == 0:
                self._update_render()
                self._take_picture()

        if post_release_contact_points:
            debug = self.info.setdefault("heuristic_debug", {})
            debug["post_release_contact_points"] = post_release_contact_points
            debug["post_release_contact_links"] = post_release_contact_links
            debug["post_release_object_heights"] = post_release_object_heights

        if save_freq is not None:
            self._take_picture()
        self._disable_contact_release_watch()
        return contact_switched

    def _grasp_stage_success(self):
        if self.selected_arm_tag is None:
            return False
        object_pose = np.asarray(self.moving_object.get_pose().p, dtype=np.float64)
        object_contacts = self.get_gripper_actor_contact_position(self.moving_object.get_name())
        selected_gripper_closed = (
            self.is_left_gripper_close()
            if self.selected_arm_tag == ArmTag("left")
            else self.is_right_gripper_close()
        )
        object_lift_height = float(object_pose[2] - self.initial_object_z)
        contact_info = self._get_object_gripper_contact_info(self.selected_arm_tag)
        dual_link_contact = int(contact_info["unique_link_count"]) >= 2
        has_contact = len(object_contacts) > 0
        heuristic_debug = self.info.setdefault("heuristic_debug", {})
        heuristic_debug["post_lift_object_height"] = float(np.round(object_pose[2], 5))
        heuristic_debug["post_lift_delta_z"] = float(np.round(object_lift_height, 5))
        heuristic_debug["post_lift_contact_point_count"] = int(len(object_contacts))
        heuristic_debug["post_lift_contact_link_count"] = int(contact_info["unique_link_count"])
        heuristic_debug["post_lift_dual_link_contact"] = bool(dual_link_contact)
        return bool(
            object_lift_height > self.GRASP_SUCCESS_LIFT_HEIGHT
            and selected_gripper_closed
            and (has_contact or dual_link_contact)
        )

    def _get_attempt_step_limit(self):
        step_lim = getattr(self, "step_lim", None)
        if step_lim is None:
            return 1200
        return int(step_lim)

    def _remaining_attempt_steps(self):
        return max(0, self._get_attempt_step_limit() - self.take_action_cnt)

    def _step_or_timeout(self, stage_name: str, save_freq=None):
        del stage_name
        self._step_scene_with_motion()
        if self.render_freq:
            self._update_render()
            self.viewer.render()
        if save_freq is not None:
            self._update_render()
            self._take_picture()
        return True

    def _run_cyclemanip_heuristic_planner(self, arm_tag: ArmTag, stage_name: str):
        start_pose = self._get_object_pose()
        if start_pose is None or start_pose.size < 3:
            self.last_plan_fail_stage = f"{stage_name}:start_pose"
            return False

        try:
            target_pose = self._sample_dynamic_target_pose(arm_tag)
        except ValueError:
            self.last_plan_fail_stage = f"{stage_name}:sample_target"
            return False

        self.dynamic_target_pose = np.asarray(target_pose, dtype=np.float64).copy()
        delta_xy = self.dynamic_target_pose[:2] - start_pose[:2]
        target_dist = float(np.linalg.norm(delta_xy))
        if target_dist < 1e-6:
            self.last_plan_fail_stage = f"{stage_name}:target_dist"
            return False
        direction_xy = delta_xy / target_dist

        duration = max(1.6, min(self.DYNAMIC_FOLLOW_DURATION_MAX, target_dist / max(self.motion_speed, 1e-6) + 0.8))
        steps = max(90, int(np.ceil(duration / self.scene.get_timestep())))
        steps = min(steps, max(1, self._remaining_attempt_steps()))
        replay_delay = self.dynamic_replay_metadata.get("reaction_delay_sec")
        if replay_delay is None:
            delay_sec = float(np.random.uniform(*self.DYNAMIC_REACTION_DELAY_RANGE))
        else:
            delay_sec = float(replay_delay)
        self.dynamic_reaction_delay_sec = delay_sec
        delay_steps = int(np.ceil(delay_sec / self.scene.get_timestep()))
        save_freq = self.save_freq

        self.info["dynamic_target_pose"] = [float(x) for x in self.dynamic_target_pose.tolist()]
        self.info["dynamic_slide_speed"] = float(self.motion_speed)
        self.info["planner_type"] = "cyclemanip_reference_follow"
        remaining_attempt_steps = self._remaining_attempt_steps()
        _place_trace(
            f"[place_trace] heuristic_loop_begin steps={steps} delay_steps={delay_steps} target_dist={round(target_dist, 4)} take_action_cnt={self.take_action_cnt} step_lim={self.step_lim} remaining_attempt_steps={remaining_attempt_steps}",
            flush=True,
        )

        self._start_motion_if_needed()
        grasp_attempted = False

        for i in range(steps):
            motion_state = self._compute_dynamic_motion_state(
                start_xy=start_pose[:2].copy(),
                direction_xy=direction_xy,
                target_dist=target_dist,
                stage_name=stage_name,
            )
            if motion_state is None:
                self._stop_dynamic_motion()
                self.last_plan_fail_stage = f"{stage_name}:object_pose"
                return False

            cur_xy, remain, block_vel, block_speed = motion_state
            target_err_norm = float(np.linalg.norm(self.dynamic_target_pose[:2] - cur_xy))
            traveled = float(target_dist - remain)
            progress = float(np.clip(traveled / max(target_dist, 1e-6), 0.0, 1.0))
            reached_target = bool(
                target_err_norm <= self.DYNAMIC_STOP_DIST_EPS
                or (remain <= self.DYNAMIC_STOP_DIST_EPS and block_speed <= self.DYNAMIC_MOTION_SPEED_EPS)
            )
            if i == 0 or i == delay_steps or i % 20 == 0:
                _place_trace(
                    f"[place_trace] heuristic_loop_heartbeat i={i} progress={round(progress, 4)} remain={round(remain, 4)} block_speed={round(block_speed, 4)}",
                    flush=True,
                )

            if i >= delay_steps and i % self.DYNAMIC_FOLLOW_UPDATE_STRIDE == 0:
                predicted_xy = cur_xy + self.DYNAMIC_FOLLOW_LEAD_TIME * block_vel[:2]
                predicted_xy[1] = float(predicted_xy[1] + self.DYNAMIC_GRASP_Y_OFFSET)
                follow_xy = self._compute_follow_xy_command(arm_tag, predicted_xy)
                gripper_center_pose = self._get_gripper_center_pose(arm_tag)
                self.info["heuristic_debug"] = {
                    "progress": float(progress),
                    "target_err_norm": float(target_err_norm),
                    "block_speed": float(block_speed),
                    "predicted_xy": [float(x) for x in predicted_xy.tolist()],
                    "follow_xy": [float(x) for x in follow_xy.tolist()],
                    "gripper_center_xy": [float(x) for x in gripper_center_pose[:2].tolist()],
                    "grasp_attempted": bool(grasp_attempted),
                }
                if float(np.linalg.norm(follow_xy)) >= self.DYNAMIC_FOLLOW_DEADBAND:
                    _place_trace(
                        f"[place_trace] heuristic_follow_move_begin i={i} progress={round(progress, 4)} follow_xy={np.round(follow_xy, 4).tolist()}",
                        flush=True,
                    )
                    follow_ok = self.move(
                        self.move_by_displacement(
                            arm_tag,
                            x=float(follow_xy[0]),
                            y=float(follow_xy[1]),
                            z=0.0,
                            move_axis="world",
                        )
                    )
                    _place_trace(
                        f"[place_trace] heuristic_follow_move_done i={i} ok={follow_ok}",
                        flush=True,
                    )
                    if not follow_ok:
                        self.last_plan_fail_stage = f"{stage_name}:hover_follow"
                        self._stop_dynamic_motion()
                        return False

            if not grasp_attempted and progress >= self.DYNAMIC_GRASP_PROGRESS_MIN:
                grasp_target_xy = cur_xy.copy()
                grasp_target_xy += self.DYNAMIC_GRASP_TARGET_LEAD_TIME * block_vel[:2]
                grasp_target_xy[0] = float(
                    grasp_target_xy[0] - self.motion_direction * self.DYNAMIC_GRASP_TARGET_BACKOFF
                )
                grasp_target_xy[1] = float(grasp_target_xy[1] + self.DYNAMIC_GRASP_Y_OFFSET)
                gripper_center_pose = self._get_gripper_center_pose(arm_tag)
                grasp_err_xy = grasp_target_xy - gripper_center_pose[:2]
                grasp_err_norm = float(np.linalg.norm(grasp_err_xy))
                self.info.setdefault("heuristic_debug", {})["grasp_err_xy_norm"] = grasp_err_norm
                self.info.setdefault("heuristic_debug", {})["grasp_err_x"] = float(np.round(grasp_err_xy[0], 5))
                self.info.setdefault("heuristic_debug", {})["grasp_err_y"] = float(np.round(grasp_err_xy[1], 5))
                if self._should_attempt_dynamic_grasp(
                    progress=progress,
                    grasp_target_xy=grasp_target_xy,
                    gripper_center_xy=gripper_center_pose[:2],
                ):
                    grasp_attempted = True
                    self._set_stage("grasp_while_moving")
                    self.info.setdefault("heuristic_debug", {})["grasp_attempted"] = True
                    self.info.setdefault("heuristic_debug", {})["grasp_target_xy"] = [
                        float(x) for x in grasp_target_xy.tolist()
                    ]
                    grasp_ok = self._execute_follow_grasp(
                        arm_tag=arm_tag,
                        target_xy=grasp_target_xy,
                    )
                    if not grasp_ok:
                        self.last_plan_fail_stage = f"{stage_name}:grasp_while_moving"
                        self._wait_until_motion_end()
                        return False
                    self._stop_dynamic_motion()
                    return True

            if not self._step_or_timeout(stage_name, save_freq=save_freq):
                self._wait_until_motion_end()
                return False

            if reached_target:
                break

        self._wait_until_motion_end()
        if not grasp_attempted:
            self.last_plan_fail_stage = f"{stage_name}:target_reached_before_grasp"
        elif self.last_plan_fail_stage is None:
            self.last_plan_fail_stage = f"{stage_name}:moving_grasp_failed"
        return False

    def _compact_pose(self, pose):
        if pose is None:
            return None
        arr = np.asarray(pose, dtype=np.float64).reshape(-1)
        return [float(np.round(v, 5)) for v in arr.tolist()]

    def _get_box_slot_candidates(self):
        return [
            self.target_box.get_functional_point(0, "pose"),
            self.target_box.get_functional_point(1, "pose"),
        ]

    def _get_box_frame_metrics(self):
        box_pose_mat = self.target_box.get_pose().to_transformation_matrix()
        extents = np.asarray(self.target_box.config.get("extents", [0.20, 0.08, 0.14]), dtype=np.float64)
        scale = np.asarray(self.target_box.config.get("scale", [1.0, 1.0, 1.0]), dtype=np.float64)
        half_extents = 0.5 * extents * scale
        box_axes_world = box_pose_mat[:3, :3]
        vertical_axis = int(np.argmax(np.abs(box_axes_world[2, :])))
        horizontal_axes = [axis for axis in range(3) if axis != vertical_axis]
        return box_pose_mat, half_extents, vertical_axis, horizontal_axes

    def _build_stable_drop_pose(self, selected_slot_pose: sapien.Pose):
        slot_candidates = self._get_box_slot_candidates()
        selected_slot_world = np.asarray(selected_slot_pose.p, dtype=np.float64)
        midpoint_world = 0.5 * (
            np.asarray(slot_candidates[0].p, dtype=np.float64)
            + np.asarray(slot_candidates[1].p, dtype=np.float64)
        )
        blended_world = selected_slot_world.copy()
        blended_world[:2] = (
            (1.0 - self.PLACE_SLOT_CENTER_BLEND) * selected_slot_world[:2]
            + self.PLACE_SLOT_CENTER_BLEND * midpoint_world[:2]
        )

        box_pose_mat, half_extents, vertical_axis, horizontal_axes = self._get_box_frame_metrics()
        blended_local = np.linalg.inv(box_pose_mat) @ np.array([
            blended_world[0], blended_world[1], blended_world[2], 1.0
        ], dtype=np.float64)
        safe_horizontal_limits = np.maximum(
            half_extents[horizontal_axes] - self.object_half_size[:len(horizontal_axes)] - self.BOX_SUCCESS_EDGE_MARGIN,
            0.0,
        )
        clamped_local = blended_local.copy()
        local_before_clamp = clamped_local[:3].copy()
        for idx, axis in enumerate(horizontal_axes):
            limit = float(safe_horizontal_limits[idx])
            clamped_local[axis] = float(np.clip(clamped_local[axis], -limit, limit))
        clamped_local[vertical_axis] = float(blended_local[vertical_axis])
        world_target = box_pose_mat @ clamped_local
        stabilized_pose = sapien.Pose(world_target[:3], selected_slot_pose.q)
        debug = {
            "raw_slot_pose": self._compact_pose(selected_slot_world),
            "slot_midpoint_pose": self._compact_pose(midpoint_world),
            "blended_slot_pose": self._compact_pose(blended_world),
            "drop_target_local_before_clamp": self._compact_pose(local_before_clamp),
            "drop_target_local_after_clamp": self._compact_pose(clamped_local[:3]),
            "safe_horizontal_limits": self._compact_pose(safe_horizontal_limits),
            "horizontal_axes": [int(axis) for axis in horizontal_axes],
            "vertical_axis": int(vertical_axis),
        }
        return stabilized_pose, debug

    def _select_place_target_pose(self, arm_tag: ArmTag):
        del arm_tag
        object_fp_pose = self.moving_object.get_functional_point(0, "pose")
        object_fp_xy = np.asarray(object_fp_pose.p[:2], dtype=np.float64)
        candidates = self._get_box_slot_candidates()
        distances = [
            float(np.linalg.norm(np.asarray(candidate.p[:2], dtype=np.float64) - object_fp_xy))
            for candidate in candidates
        ]
        target_slot = int(np.argmin(distances))
        return target_slot, candidates[target_slot]

    def _build_place_waypoint_poses(self, arm_tag: ArmTag, target_pose: sapien.Pose):
        ee_pose = np.asarray(self.get_arm_pose(arm_tag), dtype=np.float64).copy()
        object_fp_pose = self.moving_object.get_functional_point(0, "pose")
        object_fp_pos = np.asarray(object_fp_pose.p, dtype=np.float64)
        target_pos = np.asarray(target_pose.p, dtype=np.float64)

        delta = target_pos - object_fp_pos
        release_pose = ee_pose.copy()
        release_pose[:3] += delta
        release_pose[2] += self.PLACE_RELEASE_Z_OFFSET

        approach_pose = release_pose.copy()
        approach_pose[2] = float(release_pose[2] + self.PLACE_APPROACH_CLEARANCE)
        return approach_pose, release_pose

    def _build_place_intermediate_pose(self, arm_tag: ArmTag, target_pose):
        current_pose = np.asarray(self.get_arm_pose(arm_tag), dtype=np.float64).copy()
        target_pose = np.asarray(target_pose, dtype=np.float64).copy()
        mid_pose = current_pose.copy()
        mid_pose[0] = float(0.5 * (current_pose[0] + target_pose[0]))
        mid_pose[1] = float(0.5 * (current_pose[1] + target_pose[1]))
        mid_pose[2] = float(max(current_pose[2], target_pose[2]) + 0.02)
        return mid_pose

    def _move_axis_in_chunks(self, arm_tag: ArmTag, target_value: float, axis: str, stage_name: str):
        axis_to_idx = {"x": 0, "y": 1}
        idx = axis_to_idx[axis]
        for _ in range(20):
            arm_pose = np.asarray(self.get_arm_pose(arm_tag), dtype=np.float64)
            delta = float(target_value - arm_pose[idx])
            if abs(delta) <= self.PLACE_XY_REACH_TOL:
                return True
            step = float(np.clip(delta, -self.PLACE_XY_STEP_MAX, self.PLACE_XY_STEP_MAX))
            kwargs = {"x": 0.0, "y": 0.0, "z": 0.0, "move_axis": "world"}
            kwargs[axis] = step
            if not self._checked_move(
                stage_name,
                self.move_by_displacement(arm_tag=arm_tag, **kwargs),
            ):
                arm_pose = np.asarray(self.get_arm_pose(arm_tag), dtype=np.float64)
                remain = abs(float(target_value - arm_pose[idx]))
                self.info.setdefault("place_debug", {})[f"{stage_name}_residual"] = float(np.round(remain, 5))
                return False
        arm_pose = np.asarray(self.get_arm_pose(arm_tag), dtype=np.float64)
        remain = abs(float(target_value - arm_pose[idx]))
        self.info.setdefault("place_debug", {})[f"{stage_name}_residual"] = float(np.round(remain, 5))
        self.last_plan_fail_stage = f"{stage_name}:step_budget"
        self._fail_with_debug(stage_name)
        return False

    def _move_xy_in_chunks(self, arm_tag: ArmTag, target_xy, stage_name: str):
        target_xy = np.asarray(target_xy, dtype=np.float64).reshape(-1)[:2]
        for _ in range(20):
            arm_pose = np.asarray(self.get_arm_pose(arm_tag), dtype=np.float64)
            delta_xy = target_xy - arm_pose[:2]
            remain = float(np.linalg.norm(delta_xy))
            if remain <= self.PLACE_XY_REACH_TOL:
                return True
            if remain > self.PLACE_XY_STEP_MAX:
                delta_xy *= self.PLACE_XY_STEP_MAX / max(remain, 1e-8)
            if not self._checked_move(
                stage_name,
                self.move_by_displacement(
                    arm_tag=arm_tag,
                    x=float(delta_xy[0]),
                    y=float(delta_xy[1]),
                    z=0.0,
                    move_axis="world",
                ),
            ):
                arm_pose = np.asarray(self.get_arm_pose(arm_tag), dtype=np.float64)
                residual_xy = target_xy - arm_pose[:2]
                residual = float(np.linalg.norm(residual_xy))
                self.info.setdefault("place_debug", {})[f"{stage_name}_residual"] = float(np.round(residual, 5))
                return False
        arm_pose = np.asarray(self.get_arm_pose(arm_tag), dtype=np.float64)
        residual = float(np.linalg.norm(target_xy - arm_pose[:2]))
        self.info.setdefault("place_debug", {})[f"{stage_name}_residual"] = float(np.round(residual, 5))
        self.last_plan_fail_stage = f"{stage_name}:step_budget"
        self._fail_with_debug(stage_name)
        return False

    def _move_z_in_chunks(self, arm_tag: ArmTag, target_z: float, stage_name: str):
        for _ in range(20):
            arm_pose = np.asarray(self.get_arm_pose(arm_tag), dtype=np.float64)
            delta_z = float(target_z - arm_pose[2])
            if abs(delta_z) <= self.PLACE_Z_REACH_TOL:
                return True
            step_z = float(np.clip(delta_z, -self.PLACE_Z_STEP_MAX, self.PLACE_Z_STEP_MAX))
            if not self._checked_move(
                stage_name,
                self.move_by_displacement(
                    arm_tag=arm_tag,
                    z=step_z,
                    move_axis="world",
                ),
            ):
                arm_pose = np.asarray(self.get_arm_pose(arm_tag), dtype=np.float64)
                remain = abs(float(target_z - arm_pose[2]))
                self.info.setdefault("place_debug", {})[f"{stage_name}_residual"] = float(np.round(remain, 5))
                return False
        arm_pose = np.asarray(self.get_arm_pose(arm_tag), dtype=np.float64)
        remain = abs(float(target_z - arm_pose[2]))
        self.info.setdefault("place_debug", {})[f"{stage_name}_residual"] = float(np.round(remain, 5))
        self.last_plan_fail_stage = f"{stage_name}:step_budget"
        self._fail_with_debug(stage_name)
        return False

    def _accept_loose_place_stage(self, stage_name: str, residual: float):
        self.plan_success = True
        self.last_plan_fail_stage = None
        self.info.setdefault("place_debug", {})[f"{stage_name}_residual"] = float(np.round(residual, 5))
        self.info.setdefault("place_debug", {})[f"{stage_name}_accepted_loose"] = True

    def _get_selected_gripper_val(self, arm_tag: ArmTag):
        return float(
            self.robot.get_left_gripper_val()
            if arm_tag == ArmTag("left")
            else self.robot.get_right_gripper_val()
        )

    def _is_selected_gripper_open(self, arm_tag: ArmTag):
        return bool(
            self.is_left_gripper_open_half()
            if arm_tag == ArmTag("left")
            else self.is_right_gripper_open_half()
        )

    def _open_gripper_with_retry(self, arm_tag: ArmTag):
        for open_attempt in range(self.PLACE_OPEN_RETRY):
            if not self._checked_move("place_open_gripper", self.open_gripper(arm_tag)):
                return False
            self.wait(max(6.0 * self.scene.get_timestep(), 0.06))
            self.info.setdefault("place_debug", {})["open_attempt"] = int(open_attempt + 1)
            self.info.setdefault("place_debug", {})["gripper_after_open"] = float(
                np.round(self._get_selected_gripper_val(arm_tag), 5)
            )
            if self._is_selected_gripper_open(arm_tag):
                return True
        self.last_plan_fail_stage = "place_open_gripper:not_open_enough"
        self._fail_with_debug("place_open_gripper")
        return False

    def _place_release_looks_good(self, arm_tag: ArmTag):
        return bool(self._evaluate_place_success(arm_tag)["success"])

    def _evaluate_place_success(self, arm_tag=None):
        if not self._has_dynamic_target() or not hasattr(self, "target_box"):
            return {"success": False}

        obj_pos = np.asarray(self.moving_object.get_pose().p, dtype=np.float64)
        box_pose_mat, half_extents, vertical_axis, horizontal_axes = self._get_box_frame_metrics()
        obj_local = np.linalg.inv(box_pose_mat) @ np.array([obj_pos[0], obj_pos[1], obj_pos[2], 1.0], dtype=np.float64)

        safe_horizontal_limits = np.maximum(
            half_extents[horizontal_axes] - self.object_half_size[:len(horizontal_axes)] - self.BOX_SUCCESS_EDGE_MARGIN,
            0.0,
        )
        legacy_horizontal_limits = np.maximum(
            half_extents[horizontal_axes] - self.object_half_size[:len(horizontal_axes)] + self.BOX_SUCCESS_XY_TOL,
            0.0,
        )
        vertical_half_extent = float(half_extents[vertical_axis])
        vertical_half_size = float(self.object_half_size[min(vertical_axis, len(self.object_half_size) - 1)])
        vertical_min = -vertical_half_extent + vertical_half_size - self.BOX_SUCCESS_Z_BOTTOM_TOL
        vertical_max = vertical_half_extent - vertical_half_size + self.BOX_SUCCESS_Z_TOP_TOL

        if arm_tag is None:
            arm_tag = self.selected_arm_tag if self.selected_arm_tag is not None else self._infer_active_arm_tag()
        if arm_tag is not None and self.selected_arm_tag is None:
            self.selected_arm_tag = arm_tag
        gripper_open = bool(arm_tag is not None and self._is_selected_gripper_open(arm_tag))
        released = bool(arm_tag is not None and not self._has_object_gripper_contact(arm_tag))

        horizontal_vals = obj_local[horizontal_axes]
        vertical_val = float(obj_local[vertical_axis])
        in_plane_a = abs(float(horizontal_vals[0])) <= float(safe_horizontal_limits[0])
        in_plane_b = abs(float(horizontal_vals[1])) <= float(safe_horizontal_limits[1])
        in_vertical = vertical_min <= vertical_val <= vertical_max

        target_xy_error = None
        within_slot_xy_tol = False
        target_local = None
        target_source = None
        target_pose = self.place_target_pose
        if target_pose is not None:
            target_source = "planned_place_target"
            target_pos = np.asarray(target_pose.p, dtype=np.float64)
            target_local = np.linalg.inv(box_pose_mat) @ np.array([
                target_pos[0], target_pos[1], target_pos[2], 1.0
            ], dtype=np.float64)
            target_xy_error = float(np.linalg.norm(obj_pos[:2] - target_pos[:2]))
            within_slot_xy_tol = bool(target_xy_error <= self.BOX_SUCCESS_SLOT_XY_TOL)
        else:
            target_source = "box_region_fallback"
            within_slot_xy_tol = True

        success = bool(
            gripper_open
            and released
            and in_plane_a
            and in_plane_b
            and in_vertical
            and within_slot_xy_tol
        )

        edge_margin_remaining = [
            float(np.round(safe_horizontal_limits[idx] - abs(float(horizontal_vals[idx])), 5))
            for idx in range(len(horizontal_axes))
        ]
        success_components = {
            "gripper_open": gripper_open,
            "released": released,
            "vertical_axis": int(vertical_axis),
            "horizontal_axes": [int(axis) for axis in horizontal_axes],
            "object_local_horizontal": self._compact_pose(horizontal_vals),
            "object_local_vertical": float(np.round(vertical_val, 5)),
            "target_source": target_source,
            "target_local": None if target_local is None else self._compact_pose(target_local[:3]),
            "target_xy_error": None if target_xy_error is None else float(np.round(target_xy_error, 5)),
            "within_slot_xy_tol": bool(within_slot_xy_tol),
            "in_plane_a": bool(in_plane_a),
            "in_plane_b": bool(in_plane_b),
            "in_vertical": bool(in_vertical),
            "vertical_min": float(np.round(vertical_min, 5)),
            "vertical_max": float(np.round(vertical_max, 5)),
            "horizontal_limits": self._compact_pose(safe_horizontal_limits),
            "legacy_horizontal_limits": self._compact_pose(legacy_horizontal_limits),
            "edge_margin_remaining": edge_margin_remaining,
            "success": success,
        }
        self.info.setdefault("place_debug", {})["object_local_in_box"] = self._compact_pose(obj_local[:3])
        self.info.setdefault("place_debug", {})["box_half_extents"] = self._compact_pose(half_extents)
        self.info.setdefault("place_debug", {})["success_check_components"] = success_components
        return success_components

    def _is_object_in_box(self):
        return bool(self._evaluate_place_success(self.selected_arm_tag)["success"])

    def _snapshot_debug_state(self):
        debug = {
            "motion_axis": "x",
            "motion_direction": float(self.motion_direction),
            "motion_speed": float(self.motion_speed),
            "motion_started": bool(self.motion_started),
            "motion_active": bool(self.motion_active),
            "motion_frozen": bool(self.motion_frozen),
            "motion_target_x": None if self.motion_target_x is None else float(self.motion_target_x),
        }
        if self._has_dynamic_target():
            debug["object_pose"] = self._compact_pose(self.moving_object.get_pose().p)
            debug["object_quat"] = self._compact_pose(self.moving_object.get_pose().q)
        if self.dynamic_target_pose is not None:
            debug["dynamic_target_pose"] = self._compact_pose(self.dynamic_target_pose)
        if self.place_target_pose is not None:
            debug["place_target_pose"] = self._compact_pose(self.place_target_pose.p)
        return debug

    def _fail_with_debug(self, reason, **extra):
        self.plan_success = False
        self.logical_episode_success = False
        if getattr(self, "eval_mode", False):
            self._finalize_eval_result(False, reason)
        arm_tag = getattr(self, "selected_arm_tag", None)
        if arm_tag is not None:
            heuristic_debug = self.info.setdefault("heuristic_debug", {})
            arm_pose = np.asarray(self.get_arm_pose(arm_tag), dtype=np.float64).copy()
            obj_pose = self._get_object_pose()
            heuristic_debug["failure_arm_pose"] = self._compact_pose(arm_pose)
            heuristic_debug["failure_object_pose"] = self._compact_pose(obj_pose)
            if obj_pose is not None and np.asarray(obj_pose).size >= 3:
                heuristic_debug["failure_gap_z"] = float(np.round(float(arm_pose[2]) - float(obj_pose[2]), 5))
        debug_info = {"debug": reason}
        debug_info.update(self._snapshot_debug_state())
        debug_info.update(extra)
        self.info["info"] = debug_info
        return self.info

    def _checked_move(self, stage, actions_by_arm1, actions_by_arm2=None):
        move_ok = self.move(actions_by_arm1, actions_by_arm2)
        if move_ok and self.plan_success:
            return True
        self.last_plan_fail_stage = stage
        self._fail_with_debug(stage)
        return False

    def _get_box_drop_pose(self):
        if not hasattr(self, "target_box"):
            return self.place_target_pose if self.place_target_pose is not None else self._get_box_slot_candidates()[0]
        if self.place_target_pose is not None:
            return self.place_target_pose
        return self._get_box_slot_candidates()[0]

    def _run_manual_place_sequence(self, arm_tag: ArmTag):
        self.target_slot, selected_slot_pose = self._select_place_target_pose(arm_tag)
        stabilized_drop_pose, drop_target_debug = self._build_stable_drop_pose(selected_slot_pose)
        self.place_target_pose = stabilized_drop_pose
        drop_target_pose = self._get_box_drop_pose()
        arm_pose = np.asarray(self.get_arm_pose(arm_tag), dtype=np.float64)
        approach_pose, release_pose = self._build_place_waypoint_poses(arm_tag, drop_target_pose)
        approach_pose = np.asarray(approach_pose, dtype=np.float64)
        release_pose = np.asarray(release_pose, dtype=np.float64)
        target_xy = np.asarray(release_pose[:2], dtype=np.float64)
        pre_align_target_z = max(float(approach_pose[2]), float(arm_pose[2]))
        release_target_z = float(release_pose[2])

        self.info["place_debug"] = {
            "target_slot": int(self.target_slot),
            "place_target_pose": self._compact_pose(self.place_target_pose.p),
            "selected_slot_pose": self._compact_pose(selected_slot_pose.p),
            "drop_target_pose": self._compact_pose(drop_target_pose.p),
            "start_ee_pose": self._compact_pose(arm_pose),
            "approach_ee_pose": self._compact_pose(approach_pose),
            "planned_release_ee_pose": self._compact_pose(release_pose),
            "target_xy": self._compact_pose(target_xy),
            "pre_align_target_z": float(np.round(pre_align_target_z, 5)),
            "release_target_z": float(np.round(release_target_z, 5)),
            "object_fp0_pose": self._compact_pose(self.moving_object.get_functional_point(0, "pose").p),
        }
        self.info["place_debug"].update(drop_target_debug)

        grasp_debug = self.info.get("policy_eval_grasp_debug")
        if isinstance(grasp_debug, dict):
            self.info.setdefault("place_debug", {})["policy_eval_grasp_debug_at_place_start"] = {
                "first_close_step": grasp_debug.get("first_close_step"),
                "first_close_action_cnt": grasp_debug.get("first_close_action_cnt"),
                "first_close_gap_xy": grasp_debug.get("first_close_gap_xy"),
                "first_close_gap_z": grasp_debug.get("first_close_gap_z"),
                "first_close_had_contact": grasp_debug.get("first_close_had_contact"),
                "first_close_had_dual_contact": grasp_debug.get("first_close_had_dual_contact"),
                "best_gap_xy": grasp_debug.get("best_gap_xy"),
                "best_gap_xy_step": grasp_debug.get("best_gap_xy_step"),
                "best_gap_xy_had_contact": grasp_debug.get("best_gap_xy_had_contact"),
                "best_gap_z_abs": grasp_debug.get("best_gap_z_abs"),
                "best_gap_z_abs_step": grasp_debug.get("best_gap_z_abs_step"),
                "closed_with_contact_count": grasp_debug.get("closed_with_contact_count"),
                "closed_without_contact_count": grasp_debug.get("closed_without_contact_count"),
                "closed_with_dual_contact_count": grasp_debug.get("closed_with_dual_contact_count"),
            }

        self._set_stage("place_raise_clearance")
        if not self._move_z_in_chunks(arm_tag, pre_align_target_z, "place_raise_clearance"):
            return False

        self._set_stage("place_align_xy")
        if not self._move_xy_in_chunks(arm_tag, target_xy, "place_align_xy"):
            return False

        self._set_stage("place_descend_small")
        if not self._move_z_in_chunks(arm_tag, release_target_z, "place_descend_small"):
            return False

        self._set_stage("place_open_gripper")
        self.info.setdefault("place_debug", {})["object_pose_before_open"] = self._compact_pose(self.moving_object.get_pose().p)
        self.info.setdefault("place_debug", {})["release_ee_pose"] = self._compact_pose(self.get_arm_pose(arm_tag))
        if not self._open_gripper_with_retry(arm_tag):
            return False

        self._set_stage("place_settle_wait")
        self.wait(self.POST_RELEASE_SETTLE)
        first_settle_pose = np.asarray(self.moving_object.get_pose().p, dtype=np.float64)
        self.info.setdefault("place_debug", {})["object_pose_after_settle"] = self._compact_pose(first_settle_pose)
        self.wait(self.POST_RELEASE_SETTLE_RECHECK)
        second_settle_pose = np.asarray(self.moving_object.get_pose().p, dtype=np.float64)
        settle_drift = float(np.linalg.norm(second_settle_pose - first_settle_pose))
        self.info.setdefault("place_debug", {})["object_pose_after_recheck"] = self._compact_pose(second_settle_pose)
        self.info.setdefault("place_debug", {})["settle_drift"] = float(np.round(settle_drift, 5))
        if settle_drift > self.BOX_SUCCESS_SETTLE_DRIFT_TOL:
            self.last_plan_fail_stage = "place_settle_drift"
            self._fail_with_debug("place_settle_drift")
            return False

        self._set_stage("retreat_after_place")
        retreat_ok = self._checked_move(
            "retreat_after_place",
            self.move_by_displacement(arm_tag, z=0.08, move_axis="world"),
        )
        if not retreat_ok:
            self.info.setdefault("place_debug", {})["retreat_after_place_failed"] = True
            return False
        self.info.setdefault("place_debug", {})["retreat_ee_pose"] = self._compact_pose(self.get_arm_pose(arm_tag))

        if not self._checked_move("return_selected_arm_to_origin", self.back_to_origin(arm_tag)):
            self.info.setdefault("place_debug", {})["return_to_origin_failed"] = True
            return False
        self.info.setdefault("place_debug", {})["return_origin_ee_pose"] = self._compact_pose(self.get_arm_pose(arm_tag))

        if not self._place_release_looks_good(arm_tag):
            self.last_plan_fail_stage = "place_release_validation"
            self._fail_with_debug("place_release_validation")
            return False
        return True

    def play_once(self):
        if not self.save_data or self.eval_mode:
            return self._play_once_impl()

        self._start_stable_collection_capture()
        original_scene_step = self.scene.step

        def stable_collection_wrapped_scene_step(*args, **kwargs):
            result = original_scene_step(*args, **kwargs)
            self.scene_step_count += 1
            self._maybe_capture_stable_collection_frame_on_scene_step()
            return result

        self.scene.step = stable_collection_wrapped_scene_step
        try:
            return self._play_once_impl()
        finally:
            self.scene.step = original_scene_step
            self._stop_stable_collection_capture()

    def _play_once_impl(self):
        self.plan_success = True
        self.logical_episode_success = False
        self.last_plan_fail_stage = None
        self.dynamic_travel_xy = 0.0

        arm_tag = self.ACTIVE_ARM_TAG
        if arm_tag is None:
            return self._fail_with_debug("infer_active_arm_failed")
        self.selected_arm_tag = arm_tag
        self.target_slot, self.place_target_pose = self._select_place_target_pose(arm_tag)

        self.info["info"] = {
            "{A}": "moving_block",
            "{B}": f"062_plasticbox/base{self.TARGET_BOX_MODEL_ID}",
            "{a}": str(arm_tag),
        }
        self.info["grasp_start_trigger_x"] = None if self.grasp_start_trigger_x is None else float(self.grasp_start_trigger_x)
        self.info["script_version"] = "cyclemanip_style_horizontal_place_v6_post_retreat_check"

        self._set_stage("start_object_motion")
        self._start_motion_if_needed()
        if not self.wait(max(2.0 * self.scene.get_timestep(), 0.01)):
            return self._fail_with_debug("start_object_motion_failed", last_plan_fail_stage=self.last_plan_fail_stage)

        self._set_stage("wait_grasp_start_trigger")
        if not self._wait_until_grasp_start_trigger():
            return self._fail_with_debug("wait_grasp_start_trigger_failed", last_plan_fail_stage=self.last_plan_fail_stage)

        self._set_stage("hover_pre_grasp")
        hover_pose = self._prepare_hover_grasp_pose(arm_tag)
        if hover_pose is None:
            return self._fail_with_debug("hover_pose_none", last_plan_fail_stage=self.last_plan_fail_stage)
        _place_trace("[place_trace] hover_move_begin", flush=True)
        hover_ok = self.move(self.move_to_pose(arm_tag, hover_pose))
        _place_trace(f"[place_trace] hover_move_done ok={hover_ok}", flush=True)
        if not hover_ok:
            return self._fail_with_debug("hover_pre_grasp_failed", last_plan_fail_stage=self.last_plan_fail_stage)

        self._set_stage("cyclemanip_heuristic_planner")
        _place_trace("[place_trace] heuristic_planner_begin", flush=True)
        planner_ok = self._run_cyclemanip_heuristic_planner(arm_tag, stage_name="cyclemanip_heuristic_planner")
        _place_trace(f"[place_trace] heuristic_planner_done ok={planner_ok}", flush=True)
        if not planner_ok:
            return self._fail_with_debug(
                "reference_moving_grasp_failed",
                last_plan_fail_stage=self.last_plan_fail_stage,
                heuristic_debug=self.info.get("heuristic_debug", {}),
            )

        self._set_stage("lift")
        lift_ok = self.move(
            self.move_by_displacement(
                arm_tag=arm_tag,
                z=self.POST_GRASP_LIFT,
                move_axis="world",
            )
        )
        if not lift_ok:
            return self._fail_with_debug("lift_failed", last_plan_fail_stage=self.last_plan_fail_stage)
        grasp_stage_success = self._grasp_stage_success()
        _place_trace(
            f"[place_trace] lift_done ok={lift_ok} grasp_stage_success={grasp_stage_success}",
            flush=True,
        )
        if not grasp_stage_success:
            return self._fail_with_debug(
                "grasp_failed_to_lift",
                last_plan_fail_stage=self.last_plan_fail_stage,
                heuristic_debug=self.info.get("heuristic_debug", {}),
            )

        self._set_stage("place_manual_sequence")
        place_ok = self._run_manual_place_sequence(arm_tag)
        if not place_ok:
            return self._fail_with_debug(
                "place_manual_sequence_failed",
                last_plan_fail_stage=self.last_plan_fail_stage,
                place_debug=self.info.get("place_debug", {}),
            )

        if not self.check_success():
            return self._fail_with_debug(
                "place_check_failed",
                last_plan_fail_stage=self.last_plan_fail_stage,
                place_debug=self.info.get("place_debug", {}),
            )

        self._finalize_eval_result(True, "place_check_success")
        self._set_stage("completed")
        self.logical_episode_success = True
        self.info["info"]["heuristic_debug"] = self.info.get("heuristic_debug", {})
        return self.info

    def _get_target_box_pose_candidates(self):
        return self._get_box_slot_candidates()

    def check_success(self):
        return bool(self._evaluate_place_success(self.selected_arm_tag)["success"])

    def wait(self, duration=1.0, save_freq=-1):
        if not self.plan_success:
            return False
        if duration <= 0:
            return True

        steps = int(duration / self.scene.get_timestep())
        save_freq = self.save_freq if save_freq == -1 else save_freq
        if save_freq is not None:
            self._take_picture()

        for step_idx in range(steps):
            self._step_scene_with_motion()
            if self.render_freq and step_idx % self.render_freq == 0:
                self._update_render()
                self.viewer.render()
            if save_freq is not None and step_idx % save_freq == 0:
                self._update_render()
                self._take_picture()

        if save_freq is not None:
            self._take_picture()
        return True

    def take_dense_action(self, control_seq, save_freq=-1):
        left_arm, left_gripper, right_arm, right_gripper = (
            control_seq["left_arm"],
            control_seq["left_gripper"],
            control_seq["right_arm"],
            control_seq["right_gripper"],
        )

        save_freq = self.save_freq if save_freq == -1 else save_freq
        if save_freq is not None:
            self._take_picture()

        max_control_len = 0
        if left_arm is not None:
            max_control_len = max(max_control_len, left_arm["position"].shape[0])
        if left_gripper is not None:
            max_control_len = max(max_control_len, left_gripper["num_step"])
        if right_arm is not None:
            max_control_len = max(max_control_len, right_arm["position"].shape[0])
        if right_gripper is not None:
            max_control_len = max(max_control_len, right_gripper["num_step"])

        for control_idx in range(max_control_len):
            if self.step_lim is not None and self.take_action_cnt >= self.step_lim:
                self.last_plan_fail_stage = f"{self.info.get('stage')}:step_budget"
                _place_trace(
                    f"[place_trace] take_dense_action_step_budget stage={self.info.get('stage')} take_action_cnt={self.take_action_cnt} step_lim={self.step_lim}",
                    flush=True,
                )
                return False

            if left_arm is not None and control_idx < left_arm["position"].shape[0]:
                self.robot.set_arm_joints(left_arm["position"][control_idx], left_arm["velocity"][control_idx], "left")
            if left_gripper is not None and control_idx < left_gripper["num_step"]:
                self.robot.set_gripper(left_gripper["result"][control_idx], "left", left_gripper["per_step"])
            if right_arm is not None and control_idx < right_arm["position"].shape[0]:
                self.robot.set_arm_joints(right_arm["position"][control_idx], right_arm["velocity"][control_idx], "right")
            if right_gripper is not None and control_idx < right_gripper["num_step"]:
                self.robot.set_gripper(right_gripper["result"][control_idx], "right", right_gripper["per_step"])

            self.take_action_cnt += 1
            self._step_scene_with_motion()
            if self.step_lim is not None and self.take_action_cnt >= self.step_lim:
                self.plan_success = False
                self.last_plan_fail_stage = f"{self.info.get('stage')}:step_budget"
                _place_trace(
                    f"[place_trace] take_dense_action_step_budget stage={self.info.get('stage')} take_action_cnt={self.take_action_cnt} step_lim={self.step_lim}",
                    flush=True,
                )
                return False

            if self.render_freq and control_idx % self.render_freq == 0:
                self._update_render()
                self.viewer.render()
            if save_freq is not None and control_idx % save_freq == 0:
                self._update_render()
                self._take_picture()

        if save_freq is not None:
            self._take_picture()
        return True

    def take_action(self, action, action_type="qpos"):
        del action_type
        if self.take_action_cnt == self.step_lim:
            return

        original_scene_step = None
        if self.eval_mode and getattr(self, "eval_dense_video_capture_enabled", False):
            self._capture_dense_eval_video_action_boundary_frame()
            original_scene_step = self.scene.step

            def eval_wrapped_scene_step(*args, **kwargs):
                result = original_scene_step(*args, **kwargs)
                self.scene_step_count += 1
                self._maybe_capture_eval_video_frame_on_scene_step()
                return result

            self.scene.step = eval_wrapped_scene_step

        try:
            self.take_action_cnt += 1
            print(f"step: \033[92m{self.take_action_cnt} / {self.step_lim}\033[0m", end="\r")

            self._update_render()
            if self.render_freq:
                self.viewer.render()

            actions = np.array([action])
            left_jointstate = self.robot.get_left_arm_jointState()
            right_jointstate = self.robot.get_right_arm_jointState()
            left_arm_dim = len(left_jointstate) - 1
            right_arm_dim = len(right_jointstate) - 1
            current_jointstate = np.array(left_jointstate + right_jointstate)

            left_arm_actions = actions[:, :left_arm_dim]
            left_gripper_actions = actions[:, left_arm_dim]
            right_arm_actions = actions[:, left_arm_dim + 1:left_arm_dim + right_arm_dim + 1]
            right_gripper_actions = actions[:, left_arm_dim + right_arm_dim + 1]

            left_current_qpos = current_jointstate[:left_arm_dim]
            right_current_qpos = current_jointstate[left_arm_dim + 1:left_arm_dim + right_arm_dim + 1]
            left_current_gripper = current_jointstate[left_arm_dim:left_arm_dim + 1]
            right_current_gripper = current_jointstate[left_arm_dim + right_arm_dim + 1:left_arm_dim + right_arm_dim + 2]

            left_path = np.vstack((left_current_qpos, left_arm_actions))
            left_gripper_path = np.hstack((left_current_gripper, left_gripper_actions))
            right_path = np.vstack((right_current_qpos, right_arm_actions))
            right_gripper_path = np.hstack((right_current_gripper, right_gripper_actions))

            topp_left_flag, topp_right_flag = True, True
            try:
                _, left_pos, left_vel, _, _ = self.robot.left_mplib_planner.TOPP(left_path, 1 / 250, verbose=True)
                left_result = {"position": left_pos, "velocity": left_vel}
                left_n_step = left_result["position"].shape[0]
            except Exception:
                topp_left_flag = False
                left_n_step = 50
            if left_n_step == 0:
                topp_left_flag = False
                left_n_step = 50

            try:
                _, right_pos, right_vel, _, _ = self.robot.right_mplib_planner.TOPP(right_path, 1 / 250, verbose=True)
                right_result = {"position": right_pos, "velocity": right_vel}
                right_n_step = right_result["position"].shape[0]
            except Exception:
                topp_right_flag = False
                right_n_step = 50
            if right_n_step == 0:
                topp_right_flag = False
                right_n_step = 50

            left_mod_num = left_n_step % len(left_gripper_actions)
            right_mod_num = right_n_step % len(right_gripper_actions)
            left_gripper_step = [0] + [
                left_n_step // len(left_gripper_actions) + (1 if i < left_mod_num else 0)
                for i in range(len(left_gripper_actions))
            ]
            right_gripper_step = [0] + [
                right_n_step // len(right_gripper_actions) + (1 if i < right_mod_num else 0)
                for i in range(len(right_gripper_actions))
            ]

            left_gripper = []
            for gripper_step in range(1, left_gripper_path.shape[0]):
                region_left_gripper = np.linspace(
                    left_gripper_path[gripper_step - 1],
                    left_gripper_path[gripper_step],
                    left_gripper_step[gripper_step] + 1,
                )[1:]
                left_gripper += region_left_gripper.tolist()
            left_gripper = np.array(left_gripper)

            right_gripper = []
            for gripper_step in range(1, right_gripper_path.shape[0]):
                region_right_gripper = np.linspace(
                    right_gripper_path[gripper_step - 1],
                    right_gripper_path[gripper_step],
                    right_gripper_step[gripper_step] + 1,
                )[1:]
                right_gripper += region_right_gripper.tolist()
            right_gripper = np.array(right_gripper)

            now_left_id, now_right_id = 0, 0
            while now_left_id < left_n_step or now_right_id < right_n_step:
                if now_left_id < left_n_step and now_left_id / left_n_step <= now_right_id / right_n_step:
                    if topp_left_flag:
                        self.robot.set_arm_joints(left_result["position"][now_left_id], left_result["velocity"][now_left_id], "left")
                    self.robot.set_gripper(left_gripper[now_left_id], "left")
                    now_left_id += 1

                if now_right_id < right_n_step and now_right_id / right_n_step <= now_left_id / left_n_step:
                    if topp_right_flag:
                        self.robot.set_arm_joints(right_result["position"][now_right_id], right_result["velocity"][now_right_id], "right")
                    self.robot.set_gripper(right_gripper[now_right_id], "right")
                    now_right_id += 1

                self._step_scene_with_motion()
                self._update_render()

                if self.check_success():
                    self._finalize_eval_result(True, "policy_eval_place_success")
                    if not self.dont_stop:
                        return

            self._update_render()
            if self.render_freq:
                self.viewer.render()
        finally:
            if original_scene_step is not None:
                self.scene.step = original_scene_step
            debug = self.info.setdefault("debug", {})
            debug["scene_step_count"] = int(getattr(self, "scene_step_count", 0))
            debug["eval_dense_video_frame_count"] = int(getattr(self, "eval_dense_video_frame_count", 0))
            debug["eval_dense_video_last_capture_scene_step"] = getattr(
                self,
                "eval_dense_video_last_capture_scene_step",
                None,
            )
            debug["eval_dense_video_capture_step_deltas"] = self._capture_step_delta_summary(
                "eval_dense_video_capture_step_deltas"
            )
