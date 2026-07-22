import json
import os

import numpy as np
import sapien

from ._GLOBAL_CONFIGS import *
from ._base_task import Base_Task
from .utils import *
from .utils.save_file import save_pkl


class beat_block(Base_Task):
    ACTIVE_ARM_TAG = ArmTag("right")
    COLLECTION_VIDEO_FPS = 30
    EVAL_VIDEO_FPS = 30
    EVAL_POST_RESULT_VIDEO_SECONDS = 1.0
    EVAL_POST_RESULT_EXTRA_FRAMES = 30
    EVAL_SUCCESS_CONTINUE_SECONDS = 2.0
    SCRIPT_VERSION = "beat_block_hammer_dynamic_repaired_20260512_slow_arm_v3"

    BLOCK_HALF_SIZE = np.array([0.025, 0.025, 0.025], dtype=np.float64)
    BLOCK_COLOR = (1, 0, 0)
    BLOCK_MASS = 0.05
    TABLE_Z = 0.76
    BLOCK_TABLE_Z = TABLE_Z + BLOCK_HALF_SIZE[2]

    HAMMER_POSE = sapien.Pose([0.10, -0.06, 0.783], [0, 0, 0.995, 0.105])
    # HAMMER_POSE = sapien.Pose([0.08, -0.06, 0.88], [0, 0, 0.995, 0.105])
    HAMMER_SUPPORT_HALF_SIZE = np.array([0.018, 0.018, 0.040], dtype=np.float64)


    BLOCK_LEFT_START_X_RANGE = (-0.07, 0.01)
    BLOCK_RIGHT_START_X_RANGE = (0.04, 0.10)
    BLOCK_START_Y_RANGE = (0.065, 0.115)
    BLOCK_X_BOUND = (-0.25, 0.18)
    BLOCK_Y_BOUND = (0.055, 0.18)

    BLOCK_SPEED_RANGE = (0.022 * 0.8 , 0.036 * 0.8 )
    EPISODE_STEP_LIMIT = 5000
    STRIKE_DELAY = 0.12
    FOLLOW_HEIGHT = 0.91
    FINAL_ALIGN_HEIGHT = 0.875
    FOLLOW_TRAIL_DISTANCE = 0.01
    FOLLOW_PREDICTION_SEQUENCE = (0.22, 0.10)
    FINAL_ALIGN_DELAY = 0.06
    FOLLOW_SETTLE_TIME = 0.10
    INITIAL_MOTION_WAIT = 0.18
    POST_STRIKE_WAIT = 0.18
    POST_HIT_LIFT_Z = 0.08
    SUCCESS_HOLD_TIME = 1.2
    ARM_SPEED_SCALE = 0.5
    ARM_TRAJECTORY_DENSIFY_FACTOR = 1
    slow_hammer_motion = False
    RIGHT_ARM_REACHABLE_EE_X_BAND = (-0.06, 0.14)
    RIGHT_ARM_REACHABLE_EE_Y_BAND = (-0.015, 0.055)
    HAMMER_TARGET_X_BAND = (-0.035, 0.14)
    MOTION_DIRECTION_CANDIDATE_COUNT = 8
    PREFERRED_INITIAL_RUNWAY_SEC = 3.0
    BOUNDARY_TARGET_MARGIN = 0.03
    DIRECTION_TILT_DEGREE = 8.0
    AUG_EVAL_DEFAULT = False
    AUG_EVAL_SCHEDULE_ALIGNMENT_DEFAULT = True
    AUG_EVAL_ATTACH_HAMMER_DEFAULT = False
    AUG_EVAL_ATTACH_HAMMER_DISTANCE = 0.18
    AUG_EVAL_GRIPPER_CENTER_OFFSET_FROM_EE = 0.12
    AUG_EVAL_HAMMER_CONTACT_POINT_LOCAL = np.array([0.000321394792990759, 0.0, -0.010031862184405327], dtype=np.float64)
    AUG_EVAL_HAMMER_FIXED_QUAT_WXYZ = np.array([0.011822730302810669, 0.007915119640529156, -0.9945245981216431, -0.10352948307991028], dtype=np.float64)
    AUG_EVAL_SCHEDULE_START_FRAME = 4
    AUG_EVAL_SCHEDULE_END_FRAME = 160
    AUG_EVAL_BLOCK_LEFT_START_X_RANGE = (-0.07, 0.01)
    AUG_EVAL_BLOCK_RIGHT_START_X_RANGE = (0.04, 0.10)
    AUG_EVAL_BLOCK_START_Y_RANGE = (0.00, 0.095)
    AUG_EVAL_HAMMER_XY_BOUNDS = ((0.08204988, -0.16024989), (0.11795013, 0.04024988))
    AUG_EVAL_INITIAL_CLEARANCE = 0.005
    EASY_EVAL_DEFAULT = False
    EASY_EVAL_LEFT_START_XY = (-0.045, 0.085)
    EASY_EVAL_RIGHT_START_XY = (0.09, 0.085)
    EASY_EVAL_BLOCK_SPEED = 0.029

    def _set_stage(self, stage_name: str):
        self.info["stage"] = stage_name

    def _bool_from_kwargs_or_env(self, kwargs, key: str, default: bool) -> bool:
        value = kwargs.get(key, None)
        if value is None:
            value = os.environ.get(key, None)
        if value is None:
            value = os.environ.get(key.upper(), None)
        if value is None:
            value = os.environ.get("AUG_EVAL", None)
        if value is None:
            return bool(default)
        if isinstance(value, str):
            text = value.strip().lower()
            if text in {"1", "true", "yes", "on"}:
                return True
            if text in {"0", "false", "no", "off"}:
                return False
            return bool(default)
        return bool(value)

    def _aug_eval_enabled_from_kwargs(self, kwargs) -> bool:
        return bool(kwargs.get("eval_mode", False)) and self._bool_from_kwargs_or_env(kwargs, "AugEval", self.AUG_EVAL_DEFAULT)

    def _aug_eval_schedule_alignment_enabled_from_kwargs(self, kwargs) -> bool:
        return bool(getattr(self, "aug_eval", False)) and self._bool_from_kwargs_or_env(
            kwargs,
            "AugEvalScheduleAlignment",
            self.AUG_EVAL_SCHEDULE_ALIGNMENT_DEFAULT,
        )

    def _easy_eval_enabled_from_kwargs(self, kwargs) -> bool:
        if not bool(kwargs.get("eval_mode", False)):
            return False
        value = kwargs.get("EasyEval", None)
        if value is None:
            value = kwargs.get("easy_eval", None)
        if value is None:
            value = os.environ.get("EasyEval", None)
        if value is None:
            value = os.environ.get("EASY_EVAL", None)
        if value is None:
            value = os.environ.get("EASYEVAL", None)
        if value is None:
            return bool(self.EASY_EVAL_DEFAULT)
        if isinstance(value, str):
            text = value.strip().lower()
            if text in {"1", "true", "yes", "on"}:
                return True
            if text in {"0", "false", "no", "off"}:
                return False
            return bool(self.EASY_EVAL_DEFAULT)
        return bool(value)

    def _easy_eval_block_start_side(self) -> str:
        if int(getattr(self, "test_num", 0) or 0) % 2 == 0:
            return "left"
        return "right"

    def _easy_eval_block_seed_pose_xy(self, start_side: str) -> tuple[float, float]:
        if str(start_side) == "left":
            return float(self.EASY_EVAL_LEFT_START_XY[0]), float(self.EASY_EVAL_LEFT_START_XY[1])
        return float(self.EASY_EVAL_RIGHT_START_XY[0]), float(self.EASY_EVAL_RIGHT_START_XY[1])

    def _easy_eval_block_velocity_xy(self, start_side: str) -> np.ndarray:
        speed = float(self.EASY_EVAL_BLOCK_SPEED)
        return np.asarray([speed, 0.0], dtype=np.float64) if str(start_side) == "left" else np.asarray([-speed, 0.0], dtype=np.float64)


    def _aug_eval_attach_hammer_enabled_from_kwargs(self, kwargs) -> bool:
        return bool(getattr(self, "aug_eval", False)) and self._bool_from_kwargs_or_env(
            kwargs,
            "AugEvalAttachHammer",
            self.AUG_EVAL_ATTACH_HAMMER_DEFAULT,
        )

    def _sanitize_aug_eval_block_pose_xy(self, xy, x_range, y_range):
        raw_xy = np.asarray(xy, dtype=np.float64).reshape(2).copy()
        safe_xy = raw_xy.copy()
        adjustments = []

        clipped_x = float(np.clip(safe_xy[0], *self.BLOCK_X_BOUND))
        clipped_y = float(np.clip(safe_xy[1], *self.BLOCK_Y_BOUND))
        if abs(clipped_x - float(safe_xy[0])) > 1e-8:
            adjustments.append({"kind": "motion_bound_x", "from": float(safe_xy[0]), "to": clipped_x})
            safe_xy[0] = clipped_x
        if abs(clipped_y - float(safe_xy[1])) > 1e-8:
            adjustments.append({"kind": "motion_bound_y", "from": float(safe_xy[1]), "to": clipped_y})
            safe_xy[1] = clipped_y

        hammer_min = np.asarray(self.AUG_EVAL_HAMMER_XY_BOUNDS[0], dtype=np.float64)
        hammer_max = np.asarray(self.AUG_EVAL_HAMMER_XY_BOUNDS[1], dtype=np.float64)
        expanded_min = hammer_min - self.BLOCK_HALF_SIZE[:2] - float(self.AUG_EVAL_INITIAL_CLEARANCE)
        expanded_max = hammer_max + self.BLOCK_HALF_SIZE[:2] + float(self.AUG_EVAL_INITIAL_CLEARANCE)
        inside = bool(np.all(safe_xy >= expanded_min) and np.all(safe_xy <= expanded_max))
        if inside:
            candidates = []
            eps = 1e-5
            allowed = ((max(float(x_range[0]), float(self.BLOCK_X_BOUND[0])), min(float(x_range[1]), float(self.BLOCK_X_BOUND[1]))),
                       (max(float(y_range[0]), float(self.BLOCK_Y_BOUND[0])), min(float(y_range[1]), float(self.BLOCK_Y_BOUND[1]))))
            for axis, edge in ((0, expanded_min[0] - eps), (0, expanded_max[0] + eps), (1, expanded_min[1] - eps), (1, expanded_max[1] + eps)):
                lo, hi = allowed[int(axis)]
                if float(lo) <= float(edge) <= float(hi):
                    candidate = safe_xy.copy()
                    candidate[int(axis)] = float(edge)
                    kind = "hammer_initial_safety_x" if int(axis) == 0 else "hammer_initial_safety_y"
                    candidates.append((float(np.linalg.norm(candidate - safe_xy)), candidate, kind))
            if candidates:
                _, candidate, kind = min(candidates, key=lambda item: item[0])
                adjustments.append({"kind": str(kind), "from": [float(v) for v in safe_xy], "to": [float(v) for v in candidate]})
                safe_xy = candidate
            else:
                adjustments.append({"kind": "hammer_initial_safety_no_feasible_projection"})

        return safe_xy, {
            "raw_sampled_start_xy": [float(v) for v in raw_xy],
            "visible_start_sanitized": bool(adjustments),
            "visible_start_sanitized_xy": [float(v) for v in safe_xy],
            "visible_start_adjustments": adjustments,
            "hammer_initial_xy_bounds": [[float(v) for v in hammer_min], [float(v) for v in hammer_max]],
            "block_hammer_expanded_xy_bounds": [[float(v) for v in expanded_min], [float(v) for v in expanded_max]],
            "block_hammer_initial_clearance": float(self.AUG_EVAL_INITIAL_CLEARANCE),
        }

    def setup_demo(self, **kwargs):
        for cfg_name in ("left_embodiment_config", "right_embodiment_config"):
            if cfg_name not in kwargs:
                continue
            kwargs[cfg_name]["enabled"] = (cfg_name == "right_embodiment_config")

        self.plan_success = True
        self.hammer_hit_success = False
        self.valid_hit_detected = False
        self.attempt_count = 0
        self.successful_hits = 0

        self.motion_started = False
        self.motion_active = False
        self.scene_step_count = 0
        self.scene_step_counter_enabled = False
        self.scene_timestep = 1 / 250

        self.contact_state = False
        self.contact_frames = 0
        self.contact_state_threshold = 2
        self.hit_detection_enabled = False

        self.eval_terminal_state = "pending"
        self.eval_task_success = None
        self.eval_video_result_tag = None
        self.eval_post_result_hold_frames_remaining = 0
        self.eval_post_result_extra_frames = int(
            max(0, round(float(self.EVAL_POST_RESULT_VIDEO_SECONDS) * float(self.EVAL_VIDEO_FPS)))
        )
        self.min_xy_dist_when_z_close = None  # Z满足条件时最小的欧几里得XY距离
        self.min_xy_dist_x_offset = None      # 对应的X偏移
        self.min_xy_dist_y_offset = None      # 对应的Y偏移
        self.best_z_offset = None  # 记录最小的Z偏移
        self.eval_dense_video_capture_enabled = False
        self.eval_dense_video_time_accumulator = 0.0
        self.eval_dense_video_next_capture_time = 0.0
        self.eval_dense_video_frame_count = 0
        self.eval_dense_video_last_capture_scene_step = None
        self.eval_dense_video_capture_step_deltas = []
        self.stable_collection_capture_enabled = False
        self.stable_collection_time_accumulator = 0.0
        self.stable_collection_next_capture_time = 0.0
        self.stable_collection_frame_count = 0
        self.stable_collection_last_capture_scene_step = None
        self.stable_collection_capture_step_deltas = []
        self.eval_post_hit_handling = False
        self.eval_post_hit_handled = False
        self.eval_success_continue_remaining_scene_steps = 0
        self.eval_success_continue_start_scene_step = None
        self.eval_success_continue_end_scene_step = None
        self.eval_hit_scene_step = None
        self.eval_block_stop_scene_step = None
        self.eval_lift_scene_step = None
        self.hammer_support = None
        self.hammer_head_to_ee_offset = None
        self.slow_hammer_motion = False

        seed = int(kwargs.get("seed", 0))
        self.motion_rng = np.random.default_rng(seed)
        self.aug_eval = self._aug_eval_enabled_from_kwargs(kwargs)
        self.easy_eval = self._easy_eval_enabled_from_kwargs(kwargs)
        self.aug_eval_schedule_alignment = self._aug_eval_schedule_alignment_enabled_from_kwargs(kwargs)
        self.aug_eval_attach_hammer = self._aug_eval_attach_hammer_enabled_from_kwargs(kwargs)
        self.aug_eval_hammer_attached = False
        self.aug_eval_schedule_start_frame = int(kwargs.get("AugEvalScheduleStartFrame", self.AUG_EVAL_SCHEDULE_START_FRAME))
        self.aug_eval_schedule_end_frame = int(kwargs.get("AugEvalScheduleEndFrame", self.AUG_EVAL_SCHEDULE_END_FRAME))
        self.aug_eval_schedule_started = False
        self.aug_eval_schedule_stopped = False
        self.block_speed = float(self.motion_rng.uniform(*self.BLOCK_SPEED_RANGE))
        if getattr(self, "easy_eval", False):
            self.block_speed = float(self.EASY_EVAL_BLOCK_SPEED)
        elif kwargs.get("eval_mode", False) and not self.aug_eval:
            self.block_speed *= 0.9
        self.block_direction_angle = 0.0
        self.block_velocity_xy = np.array([self.block_speed, 0.0], dtype=np.float64)
        self.block_start_side = None
        self.aug_eval_spawn_sanitization = None
        self.block_spawn_x_range = None
        self.block_spawn_y_range = None
        self.block_motion_target_corner = None
        self.block_motion_runway_sec = 0.0

        super()._init_task_env_(**kwargs)
        self._select_block_motion_velocity()

        getter = getattr(self.scene, "get_timestep", None)
        if callable(getter):
            try:
                self.scene_timestep = float(getter())
            except Exception:
                pass

        self.info["info"] = {"{A}": "020_hammer/base0", "{a}": str(self.ACTIVE_ARM_TAG)}
        self.info["script_version"] = self.SCRIPT_VERSION
        if getattr(self, "eval_mode", False):
            pass
        debug = self.info.setdefault("debug", {})
        debug["scene_timestep"] = float(self.scene_timestep)
        debug["AugEval"] = bool(getattr(self, "aug_eval", False))
        debug["EasyEval"] = bool(getattr(self, "easy_eval", False))
        debug["aug_eval_default"] = bool(self.AUG_EVAL_DEFAULT)
        debug["aug_eval_schedule_alignment"] = bool(getattr(self, "aug_eval_schedule_alignment", False))
        debug["aug_eval_attach_hammer"] = bool(getattr(self, "aug_eval_attach_hammer", False))
        debug["aug_eval_schedule_start_frame"] = int(getattr(self, "aug_eval_schedule_start_frame", self.AUG_EVAL_SCHEDULE_START_FRAME))
        debug["aug_eval_schedule_end_frame"] = int(getattr(self, "aug_eval_schedule_end_frame", self.AUG_EVAL_SCHEDULE_END_FRAME))
        debug["aug_eval_spawn_sanitization"] = getattr(self, "aug_eval_spawn_sanitization", None)
        debug["block_spawn_x_range"] = getattr(self, "block_spawn_x_range", None)
        debug["block_spawn_y_range"] = getattr(self, "block_spawn_y_range", None)
        debug["scene_step_counter_enabled"] = False
        debug["block_speed"] = float(self.block_speed)
        debug["block_velocity_xy"] = [float(v) for v in self.block_velocity_xy]
        debug["block_start_side"] = getattr(self, "block_start_side", None)
        debug["block_motion_target_corner"] = list(getattr(self, "block_motion_target_corner", []) or [])
        debug["block_motion_runway_sec"] = float(getattr(self, "block_motion_runway_sec", 0.0))
        debug["eval_post_result_video_seconds"] = float(self.EVAL_POST_RESULT_VIDEO_SECONDS)
        debug["eval_post_result_extra_frames"] = int(self.eval_post_result_extra_frames)
        debug["eval_success_continue_seconds"] = float(self.EVAL_SUCCESS_CONTINUE_SECONDS)

    def load_actors(self):
        self.hammer = create_actor(
            scene=self,
            pose=self.HAMMER_POSE,
            modelname="020_hammer",
            convex=True,
            model_id=0,
        )
        self.hammer.set_mass(0.001)
        self._create_hammer_support()

        if getattr(self, "easy_eval", False):
            start_side = self._easy_eval_block_start_side()
            start_x, start_y = self._easy_eval_block_seed_pose_xy(start_side)
            if start_side == "left":
                x_range = (float(start_x), float(start_x))
            else:
                x_range = (float(start_x), float(start_x))
            y_range = (float(start_y), float(start_y))
        else:
            start_side = "left" if float(self.motion_rng.uniform()) < 0.5 else "right"
            if getattr(self, "aug_eval", False):
                left_x_range = self.AUG_EVAL_BLOCK_LEFT_START_X_RANGE
                right_x_range = self.AUG_EVAL_BLOCK_RIGHT_START_X_RANGE
                y_range = self.AUG_EVAL_BLOCK_START_Y_RANGE
            else:
                left_x_range = self.BLOCK_LEFT_START_X_RANGE
                right_x_range = self.BLOCK_RIGHT_START_X_RANGE
                y_range = self.BLOCK_START_Y_RANGE
            if start_side == "left":
                x_range = left_x_range
            else:
                x_range = right_x_range
            start_x = float(self.motion_rng.uniform(*x_range))
            start_y = float(self.motion_rng.uniform(*y_range))
        self.block_start_side = start_side
        raw_block_xy = np.asarray([start_x, start_y], dtype=np.float64)
        if getattr(self, "aug_eval", False) and not getattr(self, "easy_eval", False):
            safe_block_xy, sanitize_meta = self._sanitize_aug_eval_block_pose_xy(raw_block_xy, x_range, y_range)
            start_x = float(safe_block_xy[0])
            start_y = float(safe_block_xy[1])
            self.aug_eval_spawn_sanitization = sanitize_meta
        self.block_spawn_x_range = [float(v) for v in x_range]
        self.block_spawn_y_range = [float(v) for v in y_range]
        block_pose = sapien.Pose([start_x, start_y, self.BLOCK_TABLE_Z], [1, 0, 0, 0])

        self.block = create_box(
            scene=self,
            pose=block_pose,
            half_size=self.BLOCK_HALF_SIZE.tolist(),
            color=self.BLOCK_COLOR,
            name="dynamic_block",
            is_static=False,
        )
        self.block.set_mass(self.BLOCK_MASS)
        self._set_block_kinematic(True)

        self.add_prohibit_area(self.hammer, padding=0.10)
        self.set_key_objects({"hammer": self.hammer, "block": self.block})

    def _get_block_dynamic_component(self):
        entity = getattr(self.block, "actor", self.block)
        getter = getattr(entity, "find_component_by_type", None)
        if callable(getter):
            return getter(sapien.physx.PhysxRigidDynamicComponent)
        return None

    def _estimate_motion_runway_distance(self, position_xy, direction_xy):
        position_xy = np.asarray(position_xy, dtype=np.float64)
        direction_xy = np.asarray(direction_xy, dtype=np.float64)
        norm = float(np.linalg.norm(direction_xy))
        if norm <= 1e-8:
            return 0.0
        direction_xy = direction_xy / norm
        candidate_distances = []
        bounds = (self.BLOCK_X_BOUND, self.BLOCK_Y_BOUND)
        for axis, axis_bounds in enumerate(bounds):
            component = float(direction_xy[axis])
            if abs(component) <= 1e-8:
                continue
            boundary = axis_bounds[1] if component > 0 else axis_bounds[0]
            distance = (float(boundary) - float(position_xy[axis])) / component
            if distance >= 0.0:
                candidate_distances.append(float(distance))
        if not candidate_distances:
            return 0.0
        return float(max(0.0, min(candidate_distances)))

    def _select_block_motion_velocity(self):
        block_pos = np.asarray(self.block.get_pose().p, dtype=np.float64)
        current_xy = np.asarray(block_pos[:2], dtype=np.float64)
        if getattr(self, "easy_eval", False):
            best_direction = np.asarray([1.0, 0.0], dtype=np.float64) if getattr(self, "block_start_side", "left") == "left" else np.asarray([-1.0, 0.0], dtype=np.float64)
            best_runway_distance = self._estimate_motion_runway_distance(current_xy, best_direction)
            best_runway_sec = float(best_runway_distance / max(float(self.block_speed), 1e-8))
            best_corner = current_xy + best_direction * float(best_runway_distance)
            self.block_motion_target_corner = [float(v) for v in best_corner]
            self.block_motion_runway_sec = float(best_runway_sec)
            self.block_direction_angle = float(np.arctan2(best_direction[1], best_direction[0]))
            self.block_velocity_xy = self._easy_eval_block_velocity_xy(getattr(self, "block_start_side", "left"))
            return
        tilt = np.deg2rad(float(self.DIRECTION_TILT_DEGREE))
        base_angle = 0.0 if getattr(self, "block_start_side", "left") == "left" else np.pi

        best_direction = None
        best_runway_sec = -1.0
        best_runway_distance = 0.0

        sample_count = max(1, int(self.MOTION_DIRECTION_CANDIDATE_COUNT))
        for sample_idx in range(sample_count):
            if sample_idx == 0:
                angle = base_angle
            else:
                angle = float(self.motion_rng.uniform(base_angle - tilt, base_angle + tilt))
            direction = np.array([np.cos(angle), np.sin(angle)], dtype=np.float64)
            runway_distance = self._estimate_motion_runway_distance(current_xy, direction)
            runway_sec = float(runway_distance / max(self.block_speed, 1e-8))
            if runway_sec > best_runway_sec:
                best_direction = direction
                best_runway_sec = runway_sec
                best_runway_distance = runway_distance

        if best_direction is None:
            best_direction = np.array([np.cos(base_angle), np.sin(base_angle)], dtype=np.float64)
            best_runway_sec = 0.0
            best_runway_distance = 0.0

        best_corner = current_xy + best_direction * float(best_runway_distance)
        self.block_motion_target_corner = [float(v) for v in best_corner]
        self.block_motion_runway_sec = float(best_runway_sec)
        self.block_direction_angle = float(np.arctan2(best_direction[1], best_direction[0]))
        self.block_velocity_xy = best_direction * float(self.block_speed)

    def _densify_arm_trajectory(self, result):
        if not isinstance(result, dict) or result.get("status") != "Success":
            return result
        position = result.get("position")
        velocity = result.get("velocity")
        factor = max(1, int(self.ARM_TRAJECTORY_DENSIFY_FACTOR))
        if factor <= 1 or position is None or not hasattr(position, "shape") or position.shape[0] < 2:
            return result

        dense_position = []
        dense_velocity = []
        for idx in range(position.shape[0] - 1):
            start = np.asarray(position[idx], dtype=np.float64)
            end = np.asarray(position[idx + 1], dtype=np.float64)
            start_velocity = np.asarray(velocity[idx], dtype=np.float64) if velocity is not None else np.zeros_like(start)
            end_velocity = np.asarray(velocity[idx + 1], dtype=np.float64) if velocity is not None else np.zeros_like(end)
            for sub_idx in range(factor):
                alpha = float(sub_idx) / float(factor)
                dense_position.append((1.0 - alpha) * start + alpha * end)
                dense_velocity.append(((1.0 - alpha) * start_velocity + alpha * end_velocity) / float(factor))
        dense_position.append(np.asarray(position[-1], dtype=np.float64))
        if velocity is not None:
            dense_velocity.append(np.asarray(velocity[-1], dtype=np.float64) / float(factor))
        else:
            dense_velocity.append(np.zeros_like(np.asarray(position[-1], dtype=np.float64)))
        result = result.copy()
        result["position"] = np.asarray(dense_position, dtype=np.float64)
        result["velocity"] = np.asarray(dense_velocity, dtype=np.float64)
        return result

    def right_move_to_pose(self, *args, **kwargs):
        result = super().right_move_to_pose(*args, **kwargs)
        if not bool(getattr(self, "slow_hammer_motion", False)):
            return result
        return self._densify_arm_trajectory(result)

    def _table_surface_z(self):
        return float(self.TABLE_Z)

    def _build_hidden_static_box(self, pose, half_size, name):
        builder = self.scene.create_actor_builder()
        builder.set_physx_body_type("static")
        builder.add_box_collision(
            pose=sapien.Pose([0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]),
            half_size=[float(v) for v in half_size],
            material=self.scene.default_physical_material,
        )
        builder.set_initial_pose(pose)
        return builder.build(name=name)

    def _get_hammer_support_anchor(self):
        if self.hammer is None:
            return None, None, None

        hammer_config = getattr(self.hammer, "config", None) or {}
        center = np.asarray(hammer_config.get("center", [0.0, 0.0, 0.0]), dtype=np.float64)
        extents = np.asarray(hammer_config.get("extents", [0.0, 0.0, 0.0]), dtype=np.float64)
        scale = np.asarray(hammer_config.get("scale", [1.0, 1.0, 1.0]), dtype=np.float64)
        half_extents = 0.5 * extents * scale
        local_center = center * scale

        local_corners = np.array(
            [
                local_center + np.array([sx, sy, sz], dtype=np.float64) * half_extents
                for sx in (-1.0, 1.0)
                for sy in (-1.0, 1.0)
                for sz in (-1.0, 1.0)
            ],
            dtype=np.float64,
        )

        pose_mat = self.hammer.get_pose().to_transformation_matrix()
        hom_corners = np.concatenate([local_corners, np.ones((local_corners.shape[0], 1), dtype=np.float64)], axis=1)
        world_corners = (pose_mat @ hom_corners.T).T[:, :3]
        min_z = float(np.min(world_corners[:, 2]))
        bottom_mask = world_corners[:, 2] <= min_z + 0.015
        bottom_points = world_corners[bottom_mask] if np.any(bottom_mask) else world_corners
        support_xy = np.mean(bottom_points[:, :2], axis=0)
        support_half_z = float(self.HAMMER_SUPPORT_HALF_SIZE[2])
        desired_support_z = float(min_z - support_half_z + 0.03)
        support_z = desired_support_z
        support_pose = sapien.Pose([float(support_xy[0]), float(support_xy[1]), support_z], [1.0, 0.0, 0.0, 0.0])
        return support_pose, world_corners, min_z, desired_support_z

    def _create_hammer_support(self):
        if self.hammer is None:
            return
        self._remove_hammer_support()
        support_pose, world_corners, min_z, desired_support_z = self._get_hammer_support_anchor()
        if support_pose is None:
            return
        self.hammer_support = self._build_hidden_static_box(
            support_pose,
            self.HAMMER_SUPPORT_HALF_SIZE,
            name="hammer_support",
        )
        if hasattr(self, "info"):
            debug = self.info.setdefault("debug", {})
            debug["hammer_support_pose"] = [float(v) for v in support_pose.p]
            debug["hammer_support_desired_z"] = float(desired_support_z)
            debug["hammer_support_world_center_xy"] = [float(v) for v in support_pose.p[:2]]
            debug["hammer_support_world_bounds_xy"] = [
                [float(np.min(world_corners[:, 0])), float(np.max(world_corners[:, 0]))],
                [float(np.min(world_corners[:, 1])), float(np.max(world_corners[:, 1]))],
            ]


    def _remove_hammer_support(self):
        if self.hammer_support is None:
            return
        try:
            self.scene.remove_entity(self.hammer_support)
        except Exception:
            pass
        self.hammer_support = None

    def _start_eval_hammer_support(self):
        if not self.eval_mode:
            return
        self._create_hammer_support()

    def _stop_eval_hammer_support(self):
        self._remove_hammer_support()

    def _should_remove_hammer_support_on_eval_rollout(self):
        return bool(getattr(self, "eval_mode", False)) and bool(getattr(self, "hammer_support", None))

    def _set_block_kinematic(self, enabled: bool):
        dynamic_comp = self._get_block_dynamic_component()
        if dynamic_comp is None:
            return
        try:
            dynamic_comp.set_kinematic(enabled)
        except Exception:
            pass

    def _get_hammer_dynamic_component(self):
        entity = getattr(self.hammer, "actor", self.hammer)
        getter = getattr(entity, "find_component_by_type", None)
        if callable(getter):
            return getter(sapien.physx.PhysxRigidDynamicComponent)
        return None

    def _set_hammer_kinematic(self, enabled: bool):
        dynamic_comp = self._get_hammer_dynamic_component()
        if dynamic_comp is None:
            return
        try:
            dynamic_comp.set_kinematic(enabled)
        except Exception:
            pass

    def _arm_pose_matrix(self, arm_tag):
        arm_pose = np.asarray(self.get_arm_pose(arm_tag), dtype=np.float64).reshape(-1)
        return sapien.Pose(arm_pose[:3].tolist(), arm_pose[3:7].tolist()).to_transformation_matrix()

    def _start_aug_eval_hammer_attach(self, arm_tag):
        if not bool(getattr(self, "eval_mode", False)):
            return False
        if not bool(getattr(self, "aug_eval_attach_hammer", False)):
            return False
        self.aug_eval_hammer_attached = True
        self._set_hammer_kinematic(True)
        debug = self.info.setdefault("debug", {})
        debug["aug_eval_hammer_attached"] = True
        debug["aug_eval_hammer_attach_mode"] = "fixed_training_gripper_contact_pose"
        debug["aug_eval_hammer_contact_point_local"] = [float(v) for v in self.AUG_EVAL_HAMMER_CONTACT_POINT_LOCAL]
        debug["aug_eval_hammer_fixed_quat_wxyz"] = [float(v) for v in self.AUG_EVAL_HAMMER_FIXED_QUAT_WXYZ]
        debug["aug_eval_hammer_attach_scene_step"] = int(getattr(self, "scene_step_count", 0))
        self._sync_aug_eval_attached_hammer()
        return True

    def _maybe_start_aug_eval_hammer_attach(self):
        if bool(getattr(self, "aug_eval_hammer_attached", False)):
            return False
        if not bool(getattr(self, "eval_mode", False)):
            return False
        if not bool(getattr(self, "aug_eval_attach_hammer", False)):
            return False
        if not self.is_right_gripper_close():
            return False
        ee_xyz = np.asarray(self.get_arm_pose(self.ACTIVE_ARM_TAG), dtype=np.float64).reshape(-1)[:3]
        hammer_xyz = np.asarray(getattr(self.hammer, "get_pose")().p, dtype=np.float64).reshape(3)
        distance = float(np.linalg.norm(ee_xyz - hammer_xyz))
        self.info.setdefault("debug", {})["aug_eval_hammer_attach_candidate_distance"] = distance
        if distance > float(self.AUG_EVAL_ATTACH_HAMMER_DISTANCE):
            return False
        return self._start_aug_eval_hammer_attach(self.ACTIVE_ARM_TAG)

    def _sync_aug_eval_attached_hammer(self):
        if not bool(getattr(self, "aug_eval_hammer_attached", False)):
            return False
        entity = getattr(self.hammer, "actor", self.hammer)
        ee_mat = self._arm_pose_matrix(self.ACTIVE_ARM_TAG)
        contact_world = ee_mat[:3, 3] + ee_mat[:3, :3] @ np.asarray([self.AUG_EVAL_GRIPPER_CENTER_OFFSET_FROM_EE, 0.0, 0.0], dtype=np.float64)
        hammer_quat = np.asarray(self.AUG_EVAL_HAMMER_FIXED_QUAT_WXYZ, dtype=np.float64).reshape(4)
        hammer_quat = hammer_quat / max(float(np.linalg.norm(hammer_quat)), 1e-12)
        hammer_rot = sapien.Pose([0.0, 0.0, 0.0], hammer_quat.tolist()).to_transformation_matrix()[:3, :3]
        hammer_xyz = contact_world - hammer_rot @ self.AUG_EVAL_HAMMER_CONTACT_POINT_LOCAL
        entity.set_pose(sapien.Pose(hammer_xyz.tolist(), hammer_quat.tolist()))
        return True

    def _start_motion_if_needed(self):
        if self.motion_started:
            return
        self.motion_started = True
        self.motion_active = not bool(getattr(self, "aug_eval_schedule_alignment", False))
        self._set_block_kinematic(True)

    def _update_aug_eval_schedule_alignment(self):
        if not bool(getattr(self, "aug_eval_schedule_alignment", False)):
            return
        if not bool(getattr(self, "motion_started", False)):
            return
        current_frame = int(round(float(getattr(self, "scene_step_count", 0)) * float(getattr(self, "scene_timestep", 1 / 250)) * float(self.COLLECTION_VIDEO_FPS)))
        start_frame = int(getattr(self, "aug_eval_schedule_start_frame", self.AUG_EVAL_SCHEDULE_START_FRAME))
        end_frame = int(getattr(self, "aug_eval_schedule_end_frame", self.AUG_EVAL_SCHEDULE_END_FRAME))
        if current_frame < start_frame:
            self.motion_active = False
            return
        if current_frame >= end_frame:
            if not bool(getattr(self, "aug_eval_schedule_stopped", False)):
                self.motion_active = False
                self.aug_eval_schedule_stopped = True
                self.info.setdefault("debug", {})["aug_eval_schedule_stop_scene_step"] = int(getattr(self, "scene_step_count", 0))
            return
        if not bool(getattr(self, "aug_eval_schedule_started", False)):
            self.motion_active = True
            self.aug_eval_schedule_started = True
            self.info.setdefault("debug", {})["aug_eval_schedule_start_scene_step"] = int(getattr(self, "scene_step_count", 0))

    def _start_block_motion(self):
        self._start_motion_if_needed()

    def _advance_block_motion(self):
        if not self.motion_active:
            return

        entity = getattr(self.block, "actor", self.block)
        pose = entity.get_pose()
        pose_p = np.asarray(pose.p, dtype=np.float64).copy()

        dt = float(self.scene_timestep)
        new_x = np.clip(pose_p[0] + self.block_velocity_xy[0] * dt, *self.BLOCK_X_BOUND)
        new_y = np.clip(pose_p[1] + self.block_velocity_xy[1] * dt, *self.BLOCK_Y_BOUND)

        pose_p[0] = float(new_x)
        pose_p[1] = float(new_y)
        entity.set_pose(sapien.Pose(pose_p, pose.q))

    def _mark_debug_scene_step(self, key, step=None):
        value = int(self.scene_step_count if step is None else step)
        self.info.setdefault("debug", {})[key] = value
        return value

    def _update_contact_state(self):
        is_contact = self._get_hit_state()

        if is_contact:
            if self.contact_state:
                self.contact_frames = 0
            else:
                self.contact_frames += 1
                if self.contact_frames >= self.contact_state_threshold:
                    self.contact_state = True
                    if self.hit_detection_enabled:
                        self.hammer_hit_success = True
                        self.valid_hit_detected = True
                        self.successful_hits = 1
                        if self.eval_hit_scene_step is None:
                            self.eval_hit_scene_step = self._mark_debug_scene_step("eval_hit_scene_step")
                    self.contact_frames = 0
        else:
            if not self.contact_state:
                self.contact_frames = 0
            else:
                self.contact_frames += 1
                if self.contact_frames >= self.contact_state_threshold:
                    self.contact_state = False
                    self.contact_frames = 0

    def _get_hit_state(self):
        hammer_pos = np.asarray(self.hammer.get_functional_point(0, "pose").p, dtype=np.float64)
        block_pos = np.asarray(self.block.get_pose().p, dtype=np.float64)

        xy_offset = np.abs(hammer_pos[:2] - block_pos[:2])
        xy_dist = float(np.linalg.norm(xy_offset))
        block_top_z = float(block_pos[2] + self.BLOCK_HALF_SIZE[2])
        z_to_top = float(hammer_pos[2] - block_top_z)
        top_z_abs = abs(z_to_top)

        debug = self.info.setdefault("debug", {})
        if self.min_xy_dist_when_z_close is None or xy_dist < self.min_xy_dist_when_z_close:
            self.min_xy_dist_when_z_close = xy_dist
            self.min_xy_dist_x_offset = float(xy_offset[0])
            self.min_xy_dist_y_offset = float(xy_offset[1])
        if self.best_z_offset is None or top_z_abs < self.best_z_offset:
            self.best_z_offset = top_z_abs
            debug["best_hit_geometry"] = {
                "hammer_pos": [float(v) for v in hammer_pos[:3]],
                "block_pos": [float(v) for v in block_pos[:3]],
                "xy_offset": [float(v) for v in xy_offset],
                "xy_dist": xy_dist,
                "z_to_block_top": z_to_top,
            }

        xy_margin = 0.010
        z_above_margin = 0.018
        z_below_margin = 0.010
        is_over_block = bool(
            xy_offset[0] <= float(self.BLOCK_HALF_SIZE[0] + xy_margin)
            and xy_offset[1] <= float(self.BLOCK_HALF_SIZE[1] + xy_margin)
        )
        is_centered_hit = bool(xy_dist <= float(np.linalg.norm(self.BLOCK_HALF_SIZE[:2]) + xy_margin))
        is_near_top = bool(-z_below_margin <= z_to_top <= z_above_margin)
        is_contact = bool(self.check_actors_contact(self.hammer.get_name(), self.block.get_name()))

        debug["last_hit_geometry"] = {
            "xy_offset": [float(v) for v in xy_offset],
            "xy_dist": xy_dist,
            "z_to_block_top": z_to_top,
            "is_over_block": is_over_block,
            "is_centered_hit": is_centered_hit,
            "is_near_top": is_near_top,
            "is_contact": is_contact,
        }
        return is_over_block and is_centered_hit and (is_contact or is_near_top)

    def _runtime_before_scene_step(self):
        self._update_aug_eval_schedule_alignment()
        self._maybe_start_aug_eval_hammer_attach()
        self._sync_aug_eval_attached_hammer()
        self._advance_block_motion()

    def _runtime_after_scene_step(self):
        self.scene_step_count = int(self.scene_step_count) + 1
        self._update_contact_state()
        self._maybe_capture_stable_collection_frame_on_scene_step()
        self.info.setdefault("debug", {})["total_scene_steps"] = int(self.scene_step_count)

    def _runtime_scene_step_once(self, step_fn, *args, **kwargs):
        self._runtime_before_scene_step()
        result = step_fn(*args, **kwargs)
        self._runtime_after_scene_step()
        return result

    def _run_with_runtime_scene_step_wrapper(self, callback):
        original_step = self.scene.step

        def wrapped_step(*args, **kwargs):
            return self._runtime_scene_step_once(original_step, *args, **kwargs)

        self.scene.step = wrapped_step
        try:
            return callback()
        finally:
            self.scene.step = original_step

    def _predict_axis_position(self, position, velocity, dt, bounds):
        lower, upper = bounds
        predicted = float(position) + float(velocity) * max(float(dt), 0.0)
        return float(np.clip(predicted, lower, upper))

    def _predict_block_xy(self, prediction_delay):
        block_pos = np.asarray(self.block.get_pose().p, dtype=np.float64)
        pred_x = self._predict_axis_position(
            block_pos[0], self.block_velocity_xy[0], prediction_delay, self.BLOCK_X_BOUND
        )
        pred_y = self._predict_axis_position(
            block_pos[1], self.block_velocity_xy[1], prediction_delay, self.BLOCK_Y_BOUND
        )
        return block_pos, pred_x, pred_y

    def _get_block_motion_direction(self):
        speed = float(np.linalg.norm(self.block_velocity_xy))
        if speed < 1e-8:
            return np.array([0.0, 1.0], dtype=np.float64)
        return self.block_velocity_xy / speed

    def _project_follow_target_xy_to_reachable_band(self, target_xy):
        target_xy = np.asarray(target_xy, dtype=np.float64).copy()
        ee_pose = self._build_hammer_head_pose(
            self.ACTIVE_ARM_TAG,
            target_x=target_xy[0],
            target_y=target_xy[1],
            target_z=self.FOLLOW_HEIGHT,
        )
        ee_pose[0] = float(np.clip(ee_pose[0], *self.RIGHT_ARM_REACHABLE_EE_X_BAND))
        ee_pose[1] = float(np.clip(ee_pose[1], *self.RIGHT_ARM_REACHABLE_EE_Y_BAND))
        hammer_to_ee_offset = self._get_hammer_head_to_ee_offset()
        target_xy[0] = float(np.clip(ee_pose[0] + hammer_to_ee_offset[0], *self.HAMMER_TARGET_X_BAND))
        target_xy[1] = float(np.clip(ee_pose[1] + hammer_to_ee_offset[1], *self.BLOCK_Y_BOUND))
        return target_xy

    def _pull_target_inside_motion_runway(self, target_xy, margin=None):
        target_xy = np.asarray(target_xy, dtype=np.float64).copy()
        margin = float(self.BOUNDARY_TARGET_MARGIN if margin is None else margin)
        direction = self._get_block_motion_direction()
        for axis, axis_bounds in enumerate((self.BLOCK_X_BOUND, self.BLOCK_Y_BOUND)):
            component = float(direction[axis])
            if component > 1e-8 and target_xy[axis] > axis_bounds[1] - margin:
                target_xy[axis] = float(axis_bounds[1] - margin)
            elif component < -1e-8 and target_xy[axis] < axis_bounds[0] + margin:
                target_xy[axis] = float(axis_bounds[0] + margin)
        return target_xy

    def _get_follow_target_xy(self, prediction_delay, trail_distance):
        block_pos, pred_x, pred_y = self._predict_block_xy(prediction_delay)
        target_xy = np.array([pred_x, pred_y], dtype=np.float64)
        if trail_distance > 0:
            target_xy -= self._get_block_motion_direction() * float(trail_distance)
        target_xy = self._pull_target_inside_motion_runway(target_xy)
        target_xy[0] = float(np.clip(target_xy[0], *self.BLOCK_X_BOUND))
        target_xy[1] = float(np.clip(target_xy[1], *self.BLOCK_Y_BOUND))
        target_xy = self._project_follow_target_xy_to_reachable_band(target_xy)
        target_xy = self._pull_target_inside_motion_runway(target_xy)
        target_xy[0] = float(np.clip(target_xy[0], *self.HAMMER_TARGET_X_BAND))
        return block_pos, target_xy

    def _measure_hammer_head_to_ee_offset(self):
        ee_pose = np.asarray(self.get_arm_pose(self.ACTIVE_ARM_TAG), dtype=np.float64)
        hammer_head_pose = self.hammer.get_functional_point(0, "pose").p
        return np.array(hammer_head_pose, dtype=np.float64) - ee_pose[:3]

    def _cache_hammer_head_to_ee_offset(self):
        offset = self._measure_hammer_head_to_ee_offset()
        self.hammer_head_to_ee_offset = offset
        self.info.setdefault("debug", {})["hammer_head_to_ee_offset"] = [float(v) for v in offset]
        return offset

    def _offset_is_reasonable(self, offset):
        offset = np.asarray(offset, dtype=np.float64)
        return bool(
            offset.shape[0] >= 3
            and np.all(np.isfinite(offset[:3]))
            and abs(float(offset[0])) <= 0.08
            and 0.04 <= float(offset[1]) <= 0.16
            and -0.22 <= float(offset[2]) <= -0.08
        )

    def _get_hammer_head_to_ee_offset(self):
        measured_offset = self._measure_hammer_head_to_ee_offset()
        if self._offset_is_reasonable(measured_offset):
            self.hammer_head_to_ee_offset = measured_offset
            self.info.setdefault("debug", {})["hammer_head_to_ee_offset"] = [float(v) for v in measured_offset]
            return measured_offset
        debug = self.info.setdefault("debug", {})
        debug["rejected_hammer_head_to_ee_offset"] = [float(v) for v in measured_offset]
        if self.hammer_head_to_ee_offset is None:
            return measured_offset
        return np.asarray(self.hammer_head_to_ee_offset, dtype=np.float64)

    def _build_hammer_head_pose(self, arm_tag, target_x, target_y, target_z):
        hammer_to_ee_offset = self._get_hammer_head_to_ee_offset()
        ee_pose = np.asarray(self.get_arm_pose(arm_tag), dtype=np.float64)
        target_pose = ee_pose.copy()
        target_pose[0] = float(target_x - hammer_to_ee_offset[0])
        target_pose[1] = float(target_y - hammer_to_ee_offset[1])
        target_pose[2] = float(target_z - hammer_to_ee_offset[2])
        return target_pose

    def _move_hammer_head(self, arm_tag, target_x, target_y, target_z, slow=False):
        target_pose = self._build_hammer_head_pose(arm_tag, target_x, target_y, target_z)
        previous_slow_hammer_motion = bool(getattr(self, "slow_hammer_motion", False))
        self.slow_hammer_motion = bool(slow)
        try:
            move_ok = self.move(self.move_to_pose(arm_tag, target_pose.tolist()))
        finally:
            self.slow_hammer_motion = previous_slow_hammer_motion
        return move_ok, target_pose

    def _fail(self, stage):
        self.plan_success = False
        self.info.setdefault("debug", {})["stage"] = stage
        return False

    def _checked_move(self, stage, actions):
        if self.move(actions):
            return True
        return self._fail(stage)

    def _checked_wait(self, duration, stage):
        if self.wait(duration):
            return True
        return self._fail(stage)

    def _record_pose_debug(self, key, pose):
        self.info.setdefault("debug", {})[key] = [float(v) for v in np.asarray(pose, dtype=np.float64)[:3]]

    def _stop_block_motion(self):
        self.motion_active = False
        self._set_block_kinematic(True)
        self.eval_block_stop_scene_step = self._mark_debug_scene_step("eval_block_stop_scene_step")

    def _lift_after_hit(self, arm_tag):
        lift_actions = self.move_by_displacement(arm_tag, z=self.POST_HIT_LIFT_Z, move_axis="world")
        return self._checked_move("post_hit_lift_failed", lift_actions)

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
            float(getattr(self, "stable_collection_time_accumulator", 0.0)) + float(self.scene_timestep)
        )
        captured = False
        while self.stable_collection_time_accumulator + 1e-12 >= float(
            getattr(self, "stable_collection_next_capture_time", 0.0)
        ):
            if not self._write_stable_collection_frame():
                break
            self.stable_collection_next_capture_time = (
                float(getattr(self, "stable_collection_next_capture_time", 0.0)) + frame_interval
            )
            captured = True
        return captured

    def _take_picture(self):
        if self._stable_collection_capture_active():
            return
        super()._take_picture()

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
        self.eval_post_result_hold_frames_remaining = int(max(0, self.eval_post_result_extra_frames))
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
        debug["eval_dense_video_last_capture_scene_step"] = getattr(
            self, "eval_dense_video_last_capture_scene_step", None
        )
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
            float(getattr(self, "eval_dense_video_time_accumulator", 0.0)) + float(self.scene_timestep)
        )
        captured = False
        while self.eval_dense_video_time_accumulator + 1e-12 >= float(
            getattr(self, "eval_dense_video_next_capture_time", 0.0)
        ):
            if not self._write_dense_eval_video_frame():
                break
            self.eval_dense_video_next_capture_time = (
                float(getattr(self, "eval_dense_video_next_capture_time", 0.0)) + frame_interval
            )
            captured = True
        return captured

    def _finalize_eval_result(self, success, reason):
        if self.eval_terminal_state != "pending":
            return
        success = bool(success)
        self.eval_task_success = success
        self.eval_success = bool(success)
        self.eval_done = False
        self.eval_terminal_state = "success" if success else "fail"
        self.eval_video_result_tag = "task_success" if success else "task_fail"
        self.eval_post_result_hold_frames_remaining = int(max(0, self.eval_post_result_extra_frames))
        self.eval_success_continue_remaining_scene_steps = 0
        if success:
            continue_seconds = float(max(0.0, getattr(self, "EVAL_SUCCESS_CONTINUE_SECONDS", 0.0)))
            scene_timestep = float(max(getattr(self, "scene_timestep", 1 / 250), 1e-6))
            continue_steps = int(np.ceil(continue_seconds / scene_timestep))
            self.eval_success_continue_remaining_scene_steps = int(max(0, continue_steps))
            self.eval_success_continue_start_scene_step = int(getattr(self, "scene_step_count", 0))
            self.eval_success_continue_end_scene_step = None
        else:
            self.eval_success_continue_start_scene_step = None
            self.eval_success_continue_end_scene_step = None
        debug = self.info.setdefault("debug", {})
        debug["eval_task_success"] = bool(success)
        debug["eval_terminal_reason"] = str(reason)
        debug["eval_terminal_scene_step"] = int(getattr(self, "scene_step_count", 0))
        debug["eval_video_fps"] = int(self.EVAL_VIDEO_FPS)
        debug["eval_post_result_video_seconds"] = float(self.EVAL_POST_RESULT_VIDEO_SECONDS)
        debug["eval_post_result_hold_frames"] = int(self.eval_post_result_hold_frames_remaining)
        debug["eval_success_continue_seconds"] = float(getattr(self, "EVAL_SUCCESS_CONTINUE_SECONDS", 0.0))
        debug["eval_success_continue_remaining_scene_steps"] = int(self.eval_success_continue_remaining_scene_steps)
        debug["eval_success_continue_start_scene_step"] = self.eval_success_continue_start_scene_step
        debug["eval_success_continue_end_scene_step"] = self.eval_success_continue_end_scene_step
        debug["eval_dense_video_capture_enabled"] = bool(getattr(self, "eval_dense_video_capture_enabled", False))
        debug["eval_dense_video_frame_count"] = int(getattr(self, "eval_dense_video_frame_count", 0))
        debug["eval_dense_video_last_capture_scene_step"] = getattr(
            self, "eval_dense_video_last_capture_scene_step", None
        )
        debug["eval_hit_scene_step"] = self.eval_hit_scene_step
        debug["eval_block_stop_scene_step"] = self.eval_block_stop_scene_step
        debug["eval_lift_scene_step"] = self.eval_lift_scene_step
        self.info.setdefault("info", {})["eval_task_result"] = ("success" if success else "fail")

    def append_eval_video_tail_frames(self):
        if not self.eval_mode:
            return 0
        self._stop_dense_eval_video_capture()
        if getattr(self, "eval_terminal_state", None) == "success":
            self.eval_post_result_hold_frames_remaining = 0
            self.info.setdefault("debug", {})["eval_post_result_tail_frames_appended"] = 0
            self.eval_done = True
            return 0
        frame_count = int(max(0, getattr(self, "eval_post_result_hold_frames_remaining", 0)))
        if frame_count <= 0:
            self.eval_done = True
            return 0
        ffmpeg = getattr(self, "eval_video_ffmpeg", None)
        if ffmpeg is None or getattr(ffmpeg, "stdin", None) is None:
            self.eval_done = True
            return 0
        rgb = self._get_current_head_camera_rgb()
        if rgb is None:
            self.eval_done = True
            return 0
        frame_bytes = rgb.tobytes()
        for _ in range(frame_count):
            ffmpeg.stdin.write(frame_bytes)
        self.info.setdefault("debug", {})["eval_post_result_tail_frames_appended"] = int(frame_count)
        self.eval_post_result_hold_frames_remaining = 0
        self.eval_done = True
        return frame_count

    def export_episode_debug_json(self):
        if not self.eval_mode:
            return None
        eval_video_path = getattr(self, "eval_video_path", None)
        if eval_video_path is None:
            return None
        debug = (getattr(self, "info", {}) or {}).get("debug", {}) or {}
        payload = {
            "task_name": self.task_name,
            "test_num": int(getattr(self, "test_num", -1)),
            "plan_success": bool(getattr(self, "plan_success", False)),
            "eval_terminal_state": getattr(self, "eval_terminal_state", None),
            "eval_terminal_reason": debug.get("eval_terminal_reason"),
            "eval_terminal_scene_step": debug.get("eval_terminal_scene_step"),
            "eval_task_success": getattr(self, "eval_task_success", None),
            "eval_video_result_tag": getattr(self, "eval_video_result_tag", None),
            "eval_done": bool(getattr(self, "eval_done", False)),
            "eval_hit_scene_step": self.eval_hit_scene_step,
            "eval_block_stop_scene_step": self.eval_block_stop_scene_step,
            "eval_lift_scene_step": self.eval_lift_scene_step,
            "take_action_cnt": int(getattr(self, "take_action_cnt", 0)),
            "step_lim": getattr(self, "step_lim", None),
            "scene_step_count": int(getattr(self, "scene_step_count", 0)),
            "scene_timestep": float(getattr(self, "scene_timestep", 1 / 250)),
            "attempt_count": int(getattr(self, "attempt_count", 0)),
            "block_speed": float(getattr(self, "block_speed", 0.0)),
            "block_velocity_xy": [float(v) for v in np.asarray(self.block_velocity_xy, dtype=np.float64)],
            "AugEval": bool(getattr(self, "aug_eval", False)),
            "aug_eval_schedule_alignment": bool(getattr(self, "aug_eval_schedule_alignment", False)),
            "aug_eval_attach_hammer": bool(getattr(self, "aug_eval_attach_hammer", False)),
            "aug_eval_hammer_attached": bool(getattr(self, "aug_eval_hammer_attached", False)),
            "aug_eval_schedule_start_frame": int(getattr(self, "aug_eval_schedule_start_frame", self.AUG_EVAL_SCHEDULE_START_FRAME)),
            "aug_eval_schedule_end_frame": int(getattr(self, "aug_eval_schedule_end_frame", self.AUG_EVAL_SCHEDULE_END_FRAME)),
            "aug_eval_spawn_sanitization": getattr(self, "aug_eval_spawn_sanitization", None),
            "block_start_side": getattr(self, "block_start_side", None),
            "block_spawn_x_range": getattr(self, "block_spawn_x_range", None),
            "block_spawn_y_range": getattr(self, "block_spawn_y_range", None),
            "block_motion_target_corner": list(getattr(self, "block_motion_target_corner", []) or []),
            "block_motion_runway_sec": float(getattr(self, "block_motion_runway_sec", 0.0)),
            "hammer_hit_success": bool(getattr(self, "hammer_hit_success", False)),
            "valid_hit_detected": bool(getattr(self, "valid_hit_detected", False)),
            "min_xy_dist_when_z_close": float(self.min_xy_dist_when_z_close) if self.min_xy_dist_when_z_close is not None else None,
            "min_xy_dist_x_offset": float(self.min_xy_dist_x_offset) if self.min_xy_dist_x_offset is not None else None,
            "min_xy_dist_y_offset": float(self.min_xy_dist_y_offset) if self.min_xy_dist_y_offset is not None else None,
            "best_z_offset": float(self.best_z_offset) if self.best_z_offset is not None else None,
            "eval_dense_video_frame_count": int(getattr(self, "eval_dense_video_frame_count", 0)),
            "eval_dense_video_capture_enabled": bool(getattr(self, "eval_dense_video_capture_enabled", False)),
            "eval_dense_video_last_capture_scene_step": getattr(
                self, "eval_dense_video_last_capture_scene_step", None
            ),
            "info": self.info,
        }
        json_path = os.path.join(str(eval_video_path), f"episode{int(getattr(self, 'test_num', -1))}.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        return json_path

    def _process_eval_hit_success(self):
        if self.eval_post_hit_handled:
            return
        self.eval_post_hit_handled = True
        self.eval_post_hit_handling = True
        try:
            self.hit_detection_enabled = False
            self._stop_block_motion()
            self.info.setdefault("debug", {})["block_motion_stopped"] = True
            self._finalize_eval_result(True, "valid_hit_detected")
        finally:
            self.eval_post_hit_handling = False

    def _update_eval_task_terminal_state(self):
        if not self.eval_mode or self.eval_terminal_state != "pending":
            return
        if self.eval_post_hit_handling:
            return
        if not self.plan_success:
            reason = self.info.setdefault("debug", {}).get("stage", "plan_failed")
            self._finalize_eval_result(False, reason)
            return
        if self.scene_step_count > self.EPISODE_STEP_LIMIT:
            self._finalize_eval_result(False, "scene_step_limit_reached")
            return
        if self.hammer_hit_success:
            self._process_eval_hit_success()

    def _before_eval_action_step(self):
        if not self.eval_mode:
            return
        self._start_motion_if_needed()
        # 评估模式下启用击中检测
        if not self.hit_detection_enabled:
            self.hit_detection_enabled = True

    def _after_eval_scene_step(self):
        if getattr(self, "eval_dense_video_capture_enabled", False):
            self._maybe_capture_eval_video_frame_on_scene_step()
        ee_capture_fn = getattr(self, "_maybe_capture_eval_ee_trajectory_on_scene_step", None)
        if callable(ee_capture_fn):
            ee_capture_fn()
        self._update_eval_task_terminal_state()
        if self.eval_terminal_state == "success":
            current_step = int(getattr(self, "scene_step_count", 0))
            start_step = getattr(self, "eval_success_continue_start_scene_step", None)
            remaining = int(max(0, getattr(self, "eval_success_continue_remaining_scene_steps", 0)))
            if start_step is not None and current_step == int(start_step):
                debug = self.info.setdefault("debug", {})
                debug["eval_success_continue_remaining_scene_steps"] = int(remaining)
                self.eval_done = False
                return
            if remaining > 0:
                remaining -= 1
                self.eval_success_continue_remaining_scene_steps = remaining
                debug = self.info.setdefault("debug", {})
                debug["eval_success_continue_remaining_scene_steps"] = int(remaining)
                if remaining <= 0:
                    self.eval_success_continue_end_scene_step = current_step
                    debug["eval_success_continue_end_scene_step"] = self.eval_success_continue_end_scene_step
                    self.eval_done = True
                else:
                    self.eval_done = False
                return
            self.eval_done = True
            return
        if self.eval_terminal_state != "pending":
            self.eval_done = True

    def _eval_scene_step_once(self):
        self._runtime_before_scene_step()
        self.scene.step()
        self._runtime_after_scene_step()
        self._after_eval_scene_step()

    def play_once(self):
        self.plan_success = True
        self.hammer_hit_success = False
        self.valid_hit_detected = False
        self.contact_state = False
        self.contact_frames = 0
        self.hit_detection_enabled = False
        self.attempt_count = 0
        self.scene_step_count = 0
        self.successful_hits = 0
        self.eval_hit_scene_step = None
        self.eval_block_stop_scene_step = None
        self.eval_lift_scene_step = None

        arm_tag = self.ACTIVE_ARM_TAG
        self.info["info"] = {"{A}": "020_hammer/base0", "{a}": str(arm_tag)}
        self.info["script_version"] = self.SCRIPT_VERSION
        debug_info = self.info.setdefault("debug", {})

        self._start_block_motion()

        original_step = self.scene.step
        original_save_freq = getattr(self, "save_freq", None)
        stable_collection_active = False

        def wrapped_step(*args, **kwargs):
            return self._runtime_scene_step_once(original_step, *args, **kwargs)

        self.scene.step = wrapped_step

        if self.save_data and not self.eval_mode:
            stable_collection_active = bool(self._start_stable_collection_capture())
            if stable_collection_active:
                self.save_freq = None

        try:
            if not self._checked_wait(self.INITIAL_MOTION_WAIT, "initial_motion_wait_failed"):
                return self.info

            grasp_actions = self.grasp_actor(self.hammer, arm_tag=arm_tag, pre_grasp_dis=0.12, grasp_dis=0.01)
            if not self._checked_move("grasp_hammer_failed", grasp_actions):
                return self.info

            self._stop_eval_hammer_support()

            lift_actions = self.move_by_displacement(arm_tag, z=0.08, move_axis="world")
            if not self._checked_move("lift_hammer_failed", lift_actions):
                return self.info

            self._cache_hammer_head_to_ee_offset()
            self.hit_detection_enabled = True

            follow_targets = []
            for follow_idx, prediction_delay in enumerate(self.FOLLOW_PREDICTION_SEQUENCE):
                self.attempt_count = follow_idx + 1
                block_pos, target_xy = self._get_follow_target_xy(
                    prediction_delay=prediction_delay,
                    trail_distance=self.FOLLOW_TRAIL_DISTANCE,
                )
                follow_targets.append(
                    {
                        "prediction_delay": float(prediction_delay),
                        "block_pos": [float(v) for v in block_pos[:3]],
                        "target_xy": [float(v) for v in target_xy],
                    }
                )
                move_ok, follow_pose = self._move_hammer_head(
                    arm_tag,
                    target_x=target_xy[0],
                    target_y=target_xy[1],
                    target_z=self.FOLLOW_HEIGHT,
                )
                self._record_pose_debug(f"follow_pose_{follow_idx}", follow_pose)
                if not move_ok:
                    self._fail(f"follow_pose_{follow_idx}_failed")
                    return self.info

                if not self._checked_wait(self.FOLLOW_SETTLE_TIME, f"follow_settle_{follow_idx}_failed"):
                    return self.info

            debug_info["follow_targets"] = follow_targets

            block_pos, align_xy = self._get_follow_target_xy(
                prediction_delay=self.FINAL_ALIGN_DELAY,
                trail_distance=0.0,
            )
            move_ok, align_pose = self._move_hammer_head(
                arm_tag,
                target_x=align_xy[0],
                target_y=align_xy[1],
                target_z=self.FINAL_ALIGN_HEIGHT,
            )
            self._record_pose_debug("final_align_pose", align_pose)
            debug_info["final_align_target_xy"] = [float(v) for v in align_xy]
            debug_info["final_align_block_pos"] = [float(v) for v in block_pos[:3]]
            if not move_ok:
                self._fail("final_align_failed")
                return self.info

            strike_z = float(block_pos[2] + self.BLOCK_HALF_SIZE[2] + 0.01)
            move_ok, strike_pose = self._move_hammer_head(
                arm_tag,
                target_x=align_xy[0],
                target_y=align_xy[1],
                target_z=strike_z,
                slow=True,
            )
            self._record_pose_debug("strike_pose", strike_pose)
            debug_info["strike_hammer_z"] = strike_z
            if not move_ok:
                self._fail("strike_failed")
                return self.info

            if not self._checked_wait(self.POST_STRIKE_WAIT, "post_strike_wait_failed"):
                return self.info

            if not self.hammer_hit_success:
                self._fail("strike_contact_not_detected")
                return self.info

            self.hit_detection_enabled = False
            self._stop_block_motion()
            debug_info["success_hold_time"] = float(self.SUCCESS_HOLD_TIME)
            debug_info["block_motion_stopped"] = True

            if not self._lift_after_hit(arm_tag):
                return self.info

            self.eval_lift_scene_step = self._mark_debug_scene_step("eval_lift_scene_step")
            debug_info["post_hit_lift_z"] = float(self.POST_HIT_LIFT_Z)
            debug_info["post_hit_arm_pose"] = [
                float(v) for v in np.asarray(self.get_arm_pose(arm_tag), dtype=np.float64)[:3]
            ]

            if not self._checked_wait(self.SUCCESS_HOLD_TIME, "success_hold_wait_failed"):
                return self.info

            return self.info
        finally:
            self.hit_detection_enabled = False
            self.scene.step = original_step
            self.save_freq = original_save_freq
            self._remove_hammer_support()
            if stable_collection_active:
                self._stop_stable_collection_capture()
            self.info.setdefault("debug", {})["attempt_count"] = self.attempt_count
            self.info.setdefault("debug", {})["hammer_hit_success"] = self.hammer_hit_success
            self.info.setdefault("debug", {})["valid_hit_detected"] = self.valid_hit_detected
            self.info.setdefault("debug", {})["total_scene_steps"] = int(self.scene_step_count)

    def check_success(self):
        if self.scene_step_count > self.EPISODE_STEP_LIMIT:
            return False
        return bool(self.hammer_hit_success)

    def record_loop_metric(self):
        if "hammer_pos_history" not in self.loop_metric:
            self.loop_metric["hammer_pos_history"] = []
            self.loop_metric["block_pos_history"] = []
            self.loop_metric["scene_steps"] = []

        hammer_pos = self.hammer.get_functional_point(0, "pose").p
        block_pos = self.block.get_pose().p

        self.loop_metric["hammer_pos_history"].append(hammer_pos.copy())
        self.loop_metric["block_pos_history"].append(block_pos.copy())
        self.loop_metric["scene_steps"].append(int(self.scene_step_count))

    def analyze_loop_metric(self):
        loop_times = int(getattr(self, "successful_hits", 0))
        return {
            "loop_times": loop_times,
            "gap_times": [],
            "hit_frames": [int(self.eval_hit_scene_step)] if self.eval_hit_scene_step is not None else [],
            "method": "single_hit_contact_detection",
            "hit_success": self.hammer_hit_success,
            "total_scene_steps": int(self.scene_step_count),
            "attempt_count": self.attempt_count,
            "block_speed": float(self.block_speed),
        }
