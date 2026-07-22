from ._base_task import Base_Task
from .utils import *
from .utils.save_file import save_pkl
import json
import os
import subprocess

import numpy as np
import sapien
from sapien.utils.viewer import Viewer


class catch_box(Base_Task):
    BOX_MODEL_NAME = "062_plasticbox"
    BOX_MODEL_ID = 5
    FALLING_OBJECT_COUNT = 1
    FALLING_ASSET_LIBRARY = [
        [("035_apple", 1)],
        [("050_bell", 1)],
        [("055_small-speaker", 1)],
        [("073_rubikscube", 1), ("073_rubikscube", 2)],
        [("107_soap", 0)],
    ]
    BOX_TABLE_POSE_LEFT = sapien.Pose([-0.18, -0.08, 0.741], [0.0, 0.0, 0.70710678, 0.70710678])
    BOX_TABLE_POSE_RIGHT = sapien.Pose([0.18, -0.08, 0.741], [0.0, 0.0, 0.70710678, 0.70710678])
    FALLING_STAGE_POSE = sapien.Pose([0.85, 0.75, 1.10], [0.5, 0.5, 0.5, 0.5])
    BOX_MASS = 0.05
    FALLING_MASS = 0.006
    BOX_GRASP_CONTACT_RIGHT = 0
    BOX_GRASP_CONTACT_LEFT = 2
    BOX_GRASP_PRE_DIS = 0.08
    BOX_LIFT_HEIGHT = 0.05
    BOX_CATCH_HEIGHT_MIN = 0.79
    READY_POSE_X_BAND = (0.145, 0.195)
    READY_POSE_Y_BAND = (-0.095, -0.065)
    READY_POSE_BAND_SLACK = 0.015
    READY_POSE_Z_MARGIN = 0.15
    READY_POSE_STEP_MAX = 0.16
    READY_POSE_MAX_STEPS = 6
    EVAL_READY_TRIGGER_SLACK = 0.05
    EVAL_READY_CONFIRM_STEPS = 2
    EVAL_RELEASE_BOX_Z_MIN = 0.78
    RELEASE_TARGET_X_BAND = (-0.03, 0.03)
    RELEASE_TARGET_Y_BAND = (-0.155, -0.105)
    RELEASE_DIST_MIN = 0.10
    RELEASE_DIST_MAX = 0.26
    RELEASE_INTER_OBJECT_DIST_MIN = 0.02
    RELEASE_OFFSET_FROM_FIRST_SCALE = 0.48
    RELEASE_OFFSET_X_JITTER = 0.025
    RELEASE_OFFSET_Y_JITTER = 0.008
    RELEASE_OFFSET_Y_BASE = 0.015
    RELEASE_OFFSET_Y_BY_OBJECT = (
        0.0,
        -1.0,
        1.0,
    )
    RELEASE_Z_MIN = 1.03
    RELEASE_Z_MAX = 1.08
    RELEASE_SETTLE_WAIT = 0.0
    PROJECTILE_GRAVITY = 9.81
    PROJECTILE_START_HEIGHT_MIN = 0.03
    PROJECTILE_START_HEIGHT_MAX = 0.05
    PROJECTILE_START_EDGE_MARGIN = 0.05
    PROJECTILE_START_X_BAND = (-0.10, 0.10)
    PROJECTILE_START_Y_JITTER = 0.02
    PROJECTILE_UPWARD_SPEED_Z_MIN = 2.9
    PROJECTILE_UPWARD_SPEED_Z_MAX = 3.25
    PROJECTILE_HORIZONTAL_SPEED_MIN = 0.25
    PROJECTILE_HORIZONTAL_SPEED_MAX = 0.95
    PROJECTILE_SPEED_SCALE_MIN = 0.8
    PROJECTILE_SPEED_SCALE_MAX = 1.2
    PROJECTILE_PITCH_JITTER_DEG = 10.0
    PROJECTILE_OBSERVE_WAIT = 0.03
    INTER_DROP_WAIT = 0.08
    OBJECT_IN_BOX_WAIT_TIMEOUT = 1.80
    OBJECT_BOTTOM_SETTLE_WAIT = 0.10
    OBJECT_IN_BOX_POLL_DT = 0.015
    POST_CATCH_WAIT = 1.20
    BOX_TRACK_STEP_MAX = 0.19
    BOX_TRACK_TOL = 0.012
    BOX_TRACK_MAX_STEPS = 4
    BOX_TRACK_LARGE_MOVE_X = 0.10
    PRE_RELEASE_LEAD_RATIO = 0.225
    CATCH_TARGET_BACKOFF = 0.025
    SUCCESS_XY_TOL = 0.03
    SUCCESS_Z_BOTTOM_TOL = 0.02
    SUCCESS_Z_TOP_TOL = 0.08
    HOLD_HEIGHT_TOL = 0.005
    ACTIVE_ARM_TAG = ArmTag("right")
    def _base_setup_demo(self, **kwargs):
        for cfg_name in ("left_embodiment_config", "right_embodiment_config"):
            if cfg_name not in kwargs:
                continue
            embodiment_config = kwargs[cfg_name]
            embodiment_config["enabled"] = (cfg_name == "right_embodiment_config")
            for camera_info in embodiment_config.get("static_camera_list", []):
                if camera_info.get("name") == "head_camera":
                    camera_info["position"] = [-0.032, -0.52, 1.7]
                    camera_info["forward"] = [0, 0.68, -0.85]
                    break

        self.plan_success = True
        self.active_arm_tag = self._infer_active_arm_tag()
        self.release_target_xy = None
        self.release_pose = None
        self.release_velocity = None
        self.release_time_to_catch = None
        self.initial_box_z = None
        self.box_catch_height = None
        self.catch_move_error = None
        self.ready_pose_xy = None
        self.falling_model_name = None
        self.falling_model_id = None
        self.falling_objects = []
        self.falling_object_assets = []
        self.release_target_xy_list = []
        self.release_pose_list = []
        self.release_velocity_list = []
        self.release_time_to_catch_list = []
        self.catch_move_errors = []
        self.success_check_enabled = False
        self.eval_release_triggered = False
        self.eval_ready_confirm_count = 0
        self.eval_release_object_idx = 0
        self.eval_last_debug_print_step = -1
        self.eval_debug_print_interval = 20
        self.eval_last_debug_signature = None
        super()._init_task_env_(**kwargs)
    def _base_load_actors(self):
        self.box_start_side = "right"
        box_pose = self.BOX_TABLE_POSE_RIGHT

        self.box = create_actor(
            scene=self,
            pose=box_pose,
            modelname=self.BOX_MODEL_NAME,
            convex=True,
            model_id=self.BOX_MODEL_ID,
        )
        self.box.set_mass(self.BOX_MASS)

        self.falling_objects = []
        self.falling_object_assets = []
        chosen_library_ids = np.random.choice(len(self.FALLING_ASSET_LIBRARY), size=self.FALLING_OBJECT_COUNT, replace=False)
        for idx, library_idx in enumerate(chosen_library_ids):
            asset_variants = self.FALLING_ASSET_LIBRARY[int(library_idx)]
            model_name, model_id = asset_variants[np.random.randint(len(asset_variants))]
            staged_pose = sapien.Pose(
                [
                    float(self.FALLING_STAGE_POSE.p[0] + 0.06 * idx),
                    float(self.FALLING_STAGE_POSE.p[1]),
                    float(self.FALLING_STAGE_POSE.p[2]),
                ],
                self.FALLING_STAGE_POSE.q,
            )
            falling_object = create_actor(
                scene=self,
                pose=staged_pose,
                modelname=model_name,
                convex=True,
                model_id=model_id,
            )
            falling_object.set_mass(self.FALLING_MASS)
            falling_object.set_name(f"falling_object_{idx}")
            self._set_actor_kinematic(falling_object, True)
            self.falling_objects.append(falling_object)
            self.falling_object_assets.append((model_name, model_id))

        self.falling_model_name, self.falling_model_id = self.falling_object_assets[0]
        self.falling_object = self.falling_objects[0]

        self.initial_box_z = float(self.box.get_pose().p[2])
        self.add_prohibit_area(self.box, padding=0.10)
        self.set_key_objects({
            "box": self.box,
            "falling_object": self.falling_object,
        })
    def _get_actor_dynamic_component(self, actor):
        entity = getattr(actor, "actor", actor)
        getter = getattr(entity, "find_component_by_type", None)
        if callable(getter):
            return getter(sapien.physx.PhysxRigidDynamicComponent)
        return None
    def _set_actor_kinematic(self, actor, enabled: bool):
        dynamic_comp = self._get_actor_dynamic_component(actor)
        if dynamic_comp is None:
            return
        try:
            dynamic_comp.set_kinematic(enabled)
        except Exception:
            pass
        if not enabled:
            dynamic_comp.set_linear_velocity(np.zeros(3, dtype=np.float64))
            dynamic_comp.set_angular_velocity(np.zeros(3, dtype=np.float64))
    def _set_actor_linear_velocity(self, actor, linear_velocity):
        dynamic_comp = self._get_actor_dynamic_component(actor)
        if dynamic_comp is None:
            return
        linear_velocity = np.asarray(linear_velocity, dtype=np.float64)
        dynamic_comp.set_linear_velocity(linear_velocity)
        dynamic_comp.set_angular_velocity(np.zeros(3, dtype=np.float64))
    def _get_actor_linear_velocity(self, actor):
        dynamic_comp = self._get_actor_dynamic_component(actor)
        if dynamic_comp is not None:
            getter = getattr(dynamic_comp, "get_linear_velocity", None)
            if callable(getter):
                try:
                    return np.asarray(getter(), dtype=np.float64)
                except Exception:
                    pass
        entity = getattr(actor, "actor", actor)
        for method_name in ("get_velocity", "get_linear_velocity"):
            getter = getattr(entity, method_name, None)
            if callable(getter):
                try:
                    vel = np.asarray(getter(), dtype=np.float64)
                    if vel.shape[0] >= 3:
                        return vel[:3]
                except Exception:
                    pass
        return None
    def _infer_active_arm_tag(self):
        return self.ACTIVE_ARM_TAG
    def _get_box_grasp_contact_id(self, arm_tag: ArmTag):
        return self.BOX_GRASP_CONTACT_LEFT if arm_tag == ArmTag("left") else self.BOX_GRASP_CONTACT_RIGHT
    def _base_wait_checked(self, duration, stage):
        if self.wait(duration):
            return True
        return self._fail(stage)
    def _base_checked_move(self, stage, actions_by_arm1, actions_by_arm2=None):
        if self.move(actions_by_arm1, actions_by_arm2):
            return True
        return self._fail(stage)
    def _fail(self, stage):
        self.plan_success = False
        self.info.setdefault("debug", {})["stage"] = stage
        self._update_eval_debug_summary(event=f"fail:{stage}")
        self._print_eval_debug(event=f"fail:{stage}", force=True)
        return False
    def _format_eval_debug_summary(self, event=None):
        debug = self.info.setdefault("debug", {})
        box_xy = self._current_box_center_xy()
        ee_pose = self._current_ee_pose()
        box_z = float(self.box.get_pose().p[2])
        held = self._box_still_held() if self.active_arm_tag is not None else False
        ready_res = self._eval_ready_residual() if self.active_arm_tag is not None else None
        release_pose = None if self.release_pose is None else [float(v) for v in self.release_pose.p]
        release_target_xy = None if self.release_target_xy is None else [float(v) for v in self.release_target_xy]
        summary = {
            "event": event,
            "step": int(getattr(self, "take_action_cnt", 0)),
            "stage": debug.get("stage"),
            "held": bool(held),
            "box_xy": [round(float(v), 4) for v in box_xy],
            "box_z": round(box_z, 4),
            "ee_xyz": [round(float(v), 4) for v in ee_pose[:3]],
            "ready_res": (None if ready_res is None else round(float(ready_res), 4)),
            "ready_confirm": int(self.eval_ready_confirm_count),
            "release_triggered": bool(self.eval_release_triggered),
            "release_object_idx": int(self.eval_release_object_idx),
            "success_check_enabled": bool(self.success_check_enabled),
            "release_pose": release_pose,
            "release_target_xy": release_target_xy,
        }
        return summary
    def _update_eval_debug_summary(self, event=None):
        summary = self._format_eval_debug_summary(event=event)
        self.info.setdefault("debug", {})["eval_summary"] = summary
        self.info.setdefault("info", {})["eval_debug"] = summary
        return summary
    def _print_eval_debug(self, event=None, force=False):
        if not self.eval_mode and not force:
            return
        summary = self._update_eval_debug_summary(event=event)
        step = int(summary["step"])
        signature = (
            summary["event"],
            summary["held"],
            summary["release_triggered"],
            summary["ready_confirm"],
            summary["stage"],
            summary["box_z"],
            summary["ready_res"],
        )
        if not force:
            if self.eval_last_debug_signature == signature and step - self.eval_last_debug_print_step < self.eval_debug_print_interval:
                return
            if step - self.eval_last_debug_print_step < self.eval_debug_print_interval and summary["event"] is None:
                return
        self.eval_last_debug_signature = signature
        self.eval_last_debug_print_step = step
        print(
            "[catch_box_eval] "
            f"event={summary['event']} "
            f"step={summary['step']} "
            f"held={int(summary['held'])} "
            f"box_xy={summary['box_xy']} "
            f"box_z={summary['box_z']:.4f} "
            f"ee_xyz={summary['ee_xyz']} "
            f"ready_res={summary['ready_res']} "
            f"confirm={summary['ready_confirm']}/{self.EVAL_READY_CONFIRM_STEPS} "
            f"released={int(summary['release_triggered'])} "
            f"release_idx={summary['release_object_idx']} "
            f"stage={summary['stage']}"
        )
    def _current_box_center_xy(self):
        return np.asarray(self.box.get_pose().p[:2], dtype=np.float64)
    def _current_ee_pose(self):
        return np.asarray(self.get_arm_pose(self.active_arm_tag), dtype=np.float64)
    def _get_ready_pose_xy_bounds(self, slack=0.0):
        slack = float(slack)
        x_sign = -1.0 if self.active_arm_tag == ArmTag("left") else 1.0
        x_min = x_sign * float(self.READY_POSE_X_BAND[0])
        x_max = x_sign * float(self.READY_POSE_X_BAND[1])
        x_bounds = np.sort(np.array([x_min, x_max], dtype=np.float64))
        y_bounds = np.array(self.READY_POSE_Y_BAND, dtype=np.float64)
        return (
            float(x_bounds[0] - slack),
            float(x_bounds[1] + slack),
            float(y_bounds[0] - slack),
            float(y_bounds[1] + slack),
        )
    def _project_box_xy_to_ready_band(self, box_xy, slack=0.0):
        box_xy = np.asarray(box_xy, dtype=np.float64)
        x_min, x_max, y_min, y_max = self._get_ready_pose_xy_bounds(slack=slack)
        return np.array(
            [
                float(np.clip(box_xy[0], x_min, x_max)),
                float(np.clip(box_xy[1], y_min, y_max)),
            ],
            dtype=np.float64,
        )
    def _ready_pose_residual(self, box_xy, slack=0.0):
        box_xy = np.asarray(box_xy, dtype=np.float64)
        return float(np.linalg.norm(box_xy - self._project_box_xy_to_ready_band(box_xy, slack=slack)))
    def _move_box_to_ready_pose(self):
        debug = self.info.setdefault("debug", {})
        initial_box_xy = self._current_box_center_xy()
        x_min, x_max, y_min, y_max = self._get_ready_pose_xy_bounds()
        debug["ready_pose_xy_band"] = [x_min, x_max, y_min, y_max]
        debug["ready_pose_initial_box_xy"] = [float(v) for v in initial_box_xy]

        current_pose = self._current_ee_pose()
        target_z = max(float(current_pose[2]), float(self.box.get_pose().p[2] + self.READY_POSE_Z_MARGIN))
        self.box_catch_height = target_z

        for _ in range(self.READY_POSE_MAX_STEPS):
            current_box_xy = self._current_box_center_xy()
            if self._ready_pose_residual(current_box_xy, slack=self.READY_POSE_BAND_SLACK) <= 1e-6:
                self.ready_pose_xy = current_box_xy.copy()
                debug["ready_pose_final_box_xy"] = [float(v) for v in current_box_xy]
                debug["ready_pose_residual"] = 0.0
                return True

            target_xy = self._project_box_xy_to_ready_band(current_box_xy)
            delta_xy = target_xy - current_box_xy
            step_xy = delta_xy.copy()
            step_norm = float(np.linalg.norm(step_xy))
            if step_norm > self.READY_POSE_STEP_MAX:
                step_xy *= self.READY_POSE_STEP_MAX / step_norm
            target_pose = self._current_ee_pose().copy()
            target_pose[0] += float(step_xy[0])
            target_pose[1] += float(step_xy[1])
            target_pose[2] = target_z
            if not self._checked_move("move_box_to_ready_pose_failed", self.move_to_pose(self.active_arm_tag, target_pose)):
                return False

        final_box_xy = self._current_box_center_xy()
        final_residual = self._ready_pose_residual(final_box_xy, slack=self.READY_POSE_BAND_SLACK)
        self.ready_pose_xy = final_box_xy.copy()
        debug["ready_pose_final_box_xy"] = [float(v) for v in final_box_xy]
        debug["ready_pose_residual"] = final_residual
        if final_residual <= 1e-6:
            return True
        return self._fail("ready_pose_outside_band")
    def _eval_ready_residual(self):
        return self._ready_pose_residual(self._current_box_center_xy(), slack=self.EVAL_READY_TRIGGER_SLACK)
    def _eval_ready_for_release(self):
        if self.eval_release_triggered:
            return False

        debug = self.info.setdefault("debug", {})
        current_box_xy = self._current_box_center_xy()
        box_z = float(self.box.get_pose().p[2])
        ee_z = float(self._current_ee_pose()[2])
        ready_residual = self._eval_ready_residual()
        held = self._box_still_held()

        debug["eval_ready_box_xy"] = [float(v) for v in current_box_xy]
        debug["eval_ready_box_z"] = box_z
        debug["eval_ready_ee_z"] = ee_z
        debug["eval_ready_residual"] = ready_residual
        debug["eval_box_held"] = bool(held)
        self._update_eval_debug_summary(event="eval_ready_check")

        return bool(held and box_z >= self.EVAL_RELEASE_BOX_Z_MIN and ready_residual <= 1e-6)
    def _sample_followup_release_xy(self, object_idx):
        first_target_xy = np.asarray(self.release_target_xy_list[0], dtype=np.float64)
        box_half_extents = self._get_box_half_extents()
        offset_x = float(box_half_extents[0] * self.RELEASE_OFFSET_FROM_FIRST_SCALE)
        signed_offset_x = -offset_x if object_idx == 1 else offset_x
        y_sign = self.RELEASE_OFFSET_Y_BY_OBJECT[min(object_idx, len(self.RELEASE_OFFSET_Y_BY_OBJECT) - 1)]

        candidate_xy = first_target_xy.copy()
        candidate_xy[0] += signed_offset_x + float(
            np.random.uniform(-self.RELEASE_OFFSET_X_JITTER, self.RELEASE_OFFSET_X_JITTER)
        )
        candidate_xy[1] += float(y_sign * self.RELEASE_OFFSET_Y_BASE) + float(
            np.random.uniform(-self.RELEASE_OFFSET_Y_JITTER, self.RELEASE_OFFSET_Y_JITTER)
        )
        candidate_xy[0] = float(np.clip(candidate_xy[0], -0.20, 0.20))
        candidate_xy[1] = float(np.clip(candidate_xy[1], self.RELEASE_TARGET_Y_BAND[0], self.RELEASE_TARGET_Y_BAND[1]))
        return candidate_xy
    def _sample_release_pose(self, object_idx, base_xy=None):
        if base_xy is None:
            base_xy = self._current_box_center_xy()
        base_xy = np.asarray(base_xy, dtype=np.float64)
        prev_targets = [np.asarray(xy, dtype=np.float64) for xy in self.release_target_xy_list]
        for _ in range(100):
            if object_idx == 0 or len(self.release_target_xy_list) == 0:
                candidate_xy = np.array([
                    float(np.random.uniform(*self.RELEASE_TARGET_X_BAND)),
                    float(np.random.uniform(*self.RELEASE_TARGET_Y_BAND)),
                ], dtype=np.float64)
            else:
                candidate_xy = self._sample_followup_release_xy(object_idx)
            dist = float(np.linalg.norm(candidate_xy - base_xy))
            if dist < self.RELEASE_DIST_MIN or dist > self.RELEASE_DIST_MAX:
                continue
            if any(float(np.linalg.norm(candidate_xy - prev_xy)) < self.RELEASE_INTER_OBJECT_DIST_MIN for prev_xy in prev_targets):
                continue
            release_z = float(np.random.uniform(self.RELEASE_Z_MIN, self.RELEASE_Z_MAX))
            return sapien.Pose([candidate_xy[0], candidate_xy[1], release_z], [0.5, 0.5, 0.5, 0.5])
        raise RuntimeError("failed to sample a valid release pose")
    def _prepare_release_pose(self, object_idx):
        base_xy = self.ready_pose_xy if self.ready_pose_xy is not None else self._current_box_center_xy()
        catch_target_pose = self._sample_release_pose(object_idx=object_idx, base_xy=base_xy)
        catch_target_xy = np.asarray(catch_target_pose.p[:2], dtype=np.float64).copy()
        launch_pose, launch_velocity, time_to_catch, release_target_xy = self._sample_projectile_launch(
            catch_target_xy, base_xy
        )
        return launch_pose, release_target_xy, launch_velocity, time_to_catch
    def _solve_projectile_time_to_height(self, start_z, initial_vz, target_z):
        a = -0.5 * self.PROJECTILE_GRAVITY
        b = float(initial_vz)
        c = float(start_z - target_z)
        disc = b * b - 4.0 * a * c
        if disc <= 0.0:
            return None
        sqrt_disc = float(np.sqrt(disc))
        roots = [
            (-b + sqrt_disc) / (2.0 * a),
            (-b - sqrt_disc) / (2.0 * a),
        ]
        positive_roots = [float(t) for t in roots if t > 1e-4]
        if not positive_roots:
            return None
        return max(positive_roots)
    def _predict_projectile_target_xy(self, launch_pose, launch_velocity, time_to_catch):
        start_p = np.asarray(launch_pose.p, dtype=np.float64)
        vel = np.asarray(launch_velocity, dtype=np.float64)
        return start_p[:2] + vel[:2] * float(time_to_catch)
    def _estimate_projectile_target_xy_from_actor(self, actor):
        obs_pose = np.asarray(actor.get_pose().p, dtype=np.float64)
        obs_vel = self._get_actor_linear_velocity(actor)
        if obs_vel is None:
            return None, None, None
        time_to_catch = self._solve_projectile_time_to_height(obs_pose[2], obs_vel[2], self.box_catch_height)
        if time_to_catch is None:
            return None, obs_pose, obs_vel
        target_xy = obs_pose[:2] + obs_vel[:2] * float(time_to_catch)
        horizontal_vel = np.asarray(obs_vel[:2], dtype=np.float64)
        horizontal_speed = float(np.linalg.norm(horizontal_vel))
        if horizontal_speed > 1e-6:
            # Shift the box center slightly along the incoming direction so the catch point
            # sits closer to the robot-base side instead of clipping the far wall.
            target_xy = target_xy + self.CATCH_TARGET_BACKOFF * (horizontal_vel / horizontal_speed)
        return np.asarray(target_xy, dtype=np.float64), obs_pose, np.asarray(obs_vel, dtype=np.float64)
    def _move_box_to_pre_release_lead(self, release_target_xy):
        current_xy = self._current_box_center_xy()
        release_target_xy = np.asarray(release_target_xy, dtype=np.float64)
        lead_xy = current_xy + self.PRE_RELEASE_LEAD_RATIO * (release_target_xy - current_xy)
        if np.linalg.norm(lead_xy - current_xy) <= self.BOX_TRACK_TOL:
            return True
        return self._move_box_center_to_target_xy_single(lead_xy)
    def _ensure_box_height(self):
        box_z = float(self.box.get_pose().p[2])
        if box_z < self.BOX_CATCH_HEIGHT_MIN:
            delta_z = self.BOX_CATCH_HEIGHT_MIN - box_z
            return self._checked_move(
                "raise_box_to_catch_height_failed",
                self.move_by_displacement(self.active_arm_tag, z=delta_z, move_axis="world"),
            )
        return True
    def _move_box_center_to_target_xy_single(self, target_xy):
        target_xy = np.asarray(target_xy, dtype=np.float64)
        for _ in range(self.BOX_TRACK_MAX_STEPS):
            current_box_xy = self._current_box_center_xy()
            delta_xy = target_xy - current_box_xy
            err = float(np.linalg.norm(delta_xy))
            self.catch_move_error = err
            if err <= self.BOX_TRACK_TOL:
                return True
            step_xy = delta_xy.copy()
            step_norm = float(np.linalg.norm(step_xy))
            if step_norm > self.BOX_TRACK_STEP_MAX:
                step_xy *= self.BOX_TRACK_STEP_MAX / step_norm
            ee_pose = self._current_ee_pose()
            target_pose = ee_pose.copy()
            target_pose[0] += float(step_xy[0])
            target_pose[1] += float(step_xy[1])
            target_pose[2] = max(float(target_pose[2]), float(self.box_catch_height))
            if not self._checked_move("track_box_center_failed", self.move_to_pose(self.active_arm_tag, target_pose)):
                return False
        self.catch_move_error = float(np.linalg.norm(target_xy - self._current_box_center_xy()))
        return self.catch_move_error <= self.BOX_TRACK_TOL + 0.015
    def _move_box_center_to_target_xy(self, target_xy):
        target_xy = np.asarray(target_xy, dtype=np.float64)
        current_xy = self._current_box_center_xy()
        delta_x = float(target_xy[0] - current_xy[0])
        cross_side_move = float(current_xy[0]) * float(target_xy[0]) < 0.0

        if abs(delta_x) > self.BOX_TRACK_LARGE_MOVE_X or cross_side_move:
            midpoint_xy = np.array([
                float(0.5 * (current_xy[0] + target_xy[0])),
                float(0.5 * (current_xy[1] + target_xy[1])),
            ], dtype=np.float64)
            if not self._move_box_center_to_target_xy_single(midpoint_xy):
                return False

        return self._move_box_center_to_target_xy_single(target_xy)
    def _box_still_held(self):
        box_contacts = self.get_gripper_actor_contact_position(self.box.get_name())
        gripper_closed = (
            self.is_left_gripper_close() if self.active_arm_tag == ArmTag("left") else self.is_right_gripper_close()
        )
        box_lifted = float(self.box.get_pose().p[2]) > self.initial_box_z + self.HOLD_HEIGHT_TOL
        return bool(gripper_closed and box_lifted and len(box_contacts) > 0)
    def _get_box_half_extents(self):
        extents = np.asarray(self.box.config.get("extents", [0.20, 0.08, 0.14]), dtype=np.float64)
        scale = np.asarray(self.box.config.get("scale", [1.0, 1.0, 1.0]), dtype=np.float64)
        return 0.5 * extents * scale
    def _get_object_local_in_box(self, actor):
        obj_pos = np.asarray(actor.get_pose().p, dtype=np.float64)
        box_pose_mat = self.box.get_pose().to_transformation_matrix()
        return np.linalg.inv(box_pose_mat) @ np.array([obj_pos[0], obj_pos[1], obj_pos[2], 1.0], dtype=np.float64)
    def _base_is_specific_object_in_box(self, actor, debug_key=None):
        obj_local = self._get_object_local_in_box(actor)
        half_extents = self._get_box_half_extents()
        in_x = abs(float(obj_local[0])) <= float(half_extents[0]) + self.SUCCESS_XY_TOL
        in_y = abs(float(obj_local[1])) <= float(half_extents[1]) + self.SUCCESS_XY_TOL
        in_z = (
            -float(half_extents[2]) - self.SUCCESS_Z_BOTTOM_TOL
            <= float(obj_local[2])
            <= float(half_extents[2]) + self.SUCCESS_Z_TOP_TOL
        )
        if debug_key is not None:
            self.info.setdefault("debug", {}).setdefault(debug_key, [float(x) for x in obj_local[:3]])
        self.info.setdefault("debug", {})["box_half_extents"] = [float(x) for x in half_extents]
        return bool(in_x and in_y and in_z)
    def _wait_until_object_reaches_box_bottom(self, actor, object_idx):
        elapsed = 0.0
        while elapsed < self.OBJECT_IN_BOX_WAIT_TIMEOUT:
            if self._is_specific_object_in_box(actor, debug_key=f"object_{object_idx}_local_in_box"):
                if not self._wait_checked(
                    self.OBJECT_BOTTOM_SETTLE_WAIT,
                    f"object_{object_idx}_bottom_settle_wait_failed",
                ):
                    return False
                return self._is_specific_object_in_box(actor, debug_key=f"object_{object_idx}_local_in_box")
            if not self._wait_checked(self.OBJECT_IN_BOX_POLL_DT, f"wait_object_{object_idx}_enter_box_failed"):
                return False
            elapsed += self.OBJECT_IN_BOX_POLL_DT
        return self._fail(f"object_{object_idx}_not_in_box_before_timeout")
    def _base_take_action(self, action, action_type="qpos"):
        if self.eval_mode and not self.eval_release_triggered:
            self._maybe_trigger_eval_release()
            if self.eval_success or not self.plan_success:
                return

        super().take_action(action, action_type=action_type)

        if self.eval_mode and not self.eval_release_triggered and not self.eval_success:
            self._maybe_trigger_eval_release()
        elif self.eval_mode:
            self._print_eval_debug(event="eval_post_action")

    _BASE_PROJECTILE_GRAVITY = PROJECTILE_GRAVITY
    _BASE_INTER_DROP_WAIT = INTER_DROP_WAIT
    _BASE_PROJECTILE_UPWARD_SPEED_Z_MIN = PROJECTILE_UPWARD_SPEED_Z_MIN
    _BASE_PROJECTILE_UPWARD_SPEED_Z_MAX = PROJECTILE_UPWARD_SPEED_Z_MAX
    _BASE_PROJECTILE_HORIZONTAL_SPEED_MIN = PROJECTILE_HORIZONTAL_SPEED_MIN
    _BASE_PROJECTILE_HORIZONTAL_SPEED_MAX = PROJECTILE_HORIZONTAL_SPEED_MAX
    _BASE_OBJECT_IN_BOX_WAIT_TIMEOUT = OBJECT_IN_BOX_WAIT_TIMEOUT
    _BASE_POST_CATCH_WAIT = POST_CATCH_WAIT

    WORLD_GRAVITY_G = _BASE_PROJECTILE_GRAVITY
    GRAVITY_SCALE = 1.0
    UNIFIED_GRAVITY = WORLD_GRAVITY_G * GRAVITY_SCALE
    RELEASE_TRIGGER_ACTION_STEP = 10
    SCRIPTED_RELEASE_DELAY_SECONDS = 0.5
    EVAL_RELEASE_DELAY_SECONDS = 0.0
    EVAL_POST_RESULT_VIDEO_SECONDS = 1.0
    EVAL_POST_RESULT_EXTRA_FRAMES = 30
    EVAL_SUCCESS_CONTINUE_SECONDS = 0.0
    EVAL_VIDEO_FPS = 30
    EVAL_RESULT_TIMEOUT_PAD_SECONDS = 0.3
    EVAL_SUCCESS_MIN_REALTIME_SECONDS = 3.0
    EVAL_FAIL_MAX_REALTIME_SECONDS = 5.0
    EVAL_SUCCESS_SETTLE_LINEAR_SPEED_MAX = 0.05
    EVAL_SUCCESS_SETTLE_CONFIRM_STEPS = 3
    SCRIPTED_INTER_RELEASE_DELAY_SECONDS = _BASE_INTER_DROP_WAIT
    SCRIPT_VERSION = "catch_falling_object_with_box_new_v9_longer_eval_tail"
    PROJECTILE_GRAVITY = UNIFIED_GRAVITY
    PROJECTILE_HORIZONTAL_SPEED_BOOST = 1.0
    PROJECTILE_HORIZONTAL_SPEED_MIN = 0.2
    PROJECTILE_HORIZONTAL_SPEED_MAX = 0.75
    PROJECTILE_UPWARD_SPEED_Z_MIN = 3.2
    PROJECTILE_UPWARD_SPEED_Z_MAX = 3.6
    PROJECTILE_START_OBJECT_CLEARANCE = 0.015
    BOX_CATCH_PLANE_INSET = 0.012
    CATCH_TARGET_BACKOFF = 0.01
    READY_POSE_STEP_MAX = 0.24
    READY_POSE_MAX_STEPS = 5
    BOX_TRACK_STEP_MAX = 0.28
    BOX_TRACK_MAX_STEPS = 3
    BOX_TRACK_LARGE_MOVE_X = 0.16
    VISUAL_OBS_SOURCE_CAMERA_NAME = "head_camera"
    VISUAL_OBS_CAMERA_NAME_SUFFIX = "_obs"
    VISUAL_OBS_CAMERA_NEAR = 0.1
    VISUAL_OBS_CAMERA_FAR = 100.0
    def _get_unified_gravity_vector(self):
        return np.array([0.0, 0.0, -float(self.UNIFIED_GRAVITY)], dtype=np.float64)
    def _get_visual_obs_camera_name(self):
        return f"{self.VISUAL_OBS_SOURCE_CAMERA_NAME}{self.VISUAL_OBS_CAMERA_NAME_SUFFIX}"
    def _mirror_visual_obs_camera_info(self, camera_info):
        source_position = np.asarray(camera_info.get("position", [0.0, 0.0, 0.0]), dtype=np.float64)
        mirrored_position = source_position.copy()
        mirrored_position[1] *= -1.0

        source_forward = np.asarray(camera_info.get("forward", [0.0, 1.0, -1.0]), dtype=np.float64)
        target_point = source_position + source_forward
        mirrored_target_point = target_point.copy()
        mirrored_target_point[1] *= -1.0
        mirrored_forward = mirrored_target_point - mirrored_position
        mirrored_forward_norm = float(np.linalg.norm(mirrored_forward))
        if mirrored_forward_norm <= 1e-8:
            mirrored_forward = np.array([0.0, -1.0, 0.0], dtype=np.float64)
        else:
            mirrored_forward = mirrored_forward / mirrored_forward_norm

        source_left = np.asarray(camera_info.get("left", [1.0, 0.0, 0.0]), dtype=np.float64)
        source_up = np.cross(source_forward, source_left)
        if float(np.linalg.norm(source_up)) <= 1e-8:
            source_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        source_up[1] *= -1.0
        mirrored_left = np.cross(source_up, mirrored_forward)
        mirrored_left_norm = float(np.linalg.norm(mirrored_left))
        if mirrored_left_norm <= 1e-8:
            mirrored_left = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        else:
            mirrored_left = mirrored_left / mirrored_left_norm

        mirrored_info = dict(camera_info)
        mirrored_info["name"] = self._get_visual_obs_camera_name()
        mirrored_info["position"] = mirrored_position.astype(np.float64).tolist()
        mirrored_info["forward"] = mirrored_forward.astype(np.float64).tolist()
        mirrored_info["left"] = mirrored_left.astype(np.float64).tolist()
        return mirrored_info
    def _new_inject_visual_obs_camera_config(self, kwargs):
        visual_obs_camera_name = self._get_visual_obs_camera_name()
        self.visual_obs_camera_name = visual_obs_camera_name
        self.visual_obs_camera_enabled = False
        self.visual_obs_camera_info = None

        for cfg_name in ("left_embodiment_config", "right_embodiment_config"):
            embodiment_config = kwargs.get(cfg_name)
            if embodiment_config is None:
                continue
            static_camera_list = embodiment_config.get("static_camera_list", [])
            source_camera_info = None
            for camera_info in static_camera_list:
                if camera_info.get("name") == self.VISUAL_OBS_SOURCE_CAMERA_NAME:
                    source_camera_info = dict(camera_info)
                    break
            if source_camera_info is None:
                continue
            self.visual_obs_camera_enabled = True
            self.visual_obs_camera_info = self._mirror_visual_obs_camera_info(source_camera_info)
            return
    def _ensure_visual_obs_camera(self):
        if not getattr(self, "visual_obs_camera_enabled", False):
            return None
        camera_name = getattr(self, "visual_obs_camera_name", self._get_visual_obs_camera_name())
        camera_entity = getattr(self, "visual_obs_camera_entity", None)
        if camera_entity is not None:
            return camera_entity

        cameras = getattr(self, "cameras", None)
        if cameras is not None:
            static_camera_name = list(getattr(cameras, "static_camera_name", []) or [])
            static_camera_list = list(getattr(cameras, "static_camera_list", []) or [])
            for name, camera in zip(static_camera_name, static_camera_list):
                if name == camera_name:
                    self.visual_obs_camera_entity = camera
                    return camera

        camera_info = getattr(self, "visual_obs_camera_info", None) or {}
        if not camera_info:
            return None
        camera_type = camera_info.get("type")
        if camera_type is None and getattr(cameras, "head_camera_type", None) is not None:
            camera_type = cameras.head_camera_type
        if cameras is None or camera_type is None:
            return None

        config_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "task_config", "_camera_config.yml")
        if not os.path.isfile(config_path):
            return None
        with open(config_path, "r", encoding="utf-8") as f:
            import yaml
            camera_args = yaml.load(f.read(), Loader=yaml.FullLoader)
        camera_config = camera_args.get(camera_type)
        if camera_config is None:
            return None

        cam_pos = np.asarray(camera_info.get("position", [0.0, 0.0, 0.0]), dtype=np.float64)
        cam_forward = np.asarray(camera_info.get("forward", [0.0, -1.0, 0.0]), dtype=np.float64)
        cam_left = np.asarray(camera_info.get("left", [1.0, 0.0, 0.0]), dtype=np.float64)
        cam_forward_norm = float(np.linalg.norm(cam_forward))
        cam_left_norm = float(np.linalg.norm(cam_left))
        if cam_forward_norm <= 1e-8 or cam_left_norm <= 1e-8:
            return None
        cam_forward = cam_forward / cam_forward_norm
        cam_left = cam_left / cam_left_norm
        cam_up = np.cross(cam_forward, cam_left)
        cam_up_norm = float(np.linalg.norm(cam_up))
        if cam_up_norm <= 1e-8:
            return None
        cam_up = cam_up / cam_up_norm
        mat44 = np.eye(4)
        mat44[:3, :3] = np.stack([cam_forward, cam_left, cam_up], axis=1)
        mat44[:3, 3] = cam_pos

        camera_entity = self.scene.add_camera(
            name=camera_name,
            width=int(camera_config["w"]),
            height=int(camera_config["h"]),
            fovy=np.deg2rad(camera_config["fovy"]),
            near=float(self.VISUAL_OBS_CAMERA_NEAR),
            far=float(self.VISUAL_OBS_CAMERA_FAR),
        )
        camera_entity.entity.set_pose(sapien.Pose(mat44))
        self.visual_obs_camera_entity = camera_entity
        return camera_entity
    def _capture_visual_obs_rgb_current_render(self):
        if not getattr(self, "visual_obs_camera_enabled", False):
            return None
        camera_entity = self._ensure_visual_obs_camera()
        if camera_entity is None:
            return None
        camera_entity.take_picture()
        camera_rgba = camera_entity.get_picture("Color")
        return (camera_rgba * 255).clip(0, 255).astype("uint8")[:, :, :3]
    def get_visual_obs_rgb(self):
        if not getattr(self, "visual_obs_camera_enabled", False):
            return None
        self._update_render()
        return self._capture_visual_obs_rgb_current_render()
    def _write_visual_obs_video_frame_current_render(self):
        rgb = self._capture_visual_obs_rgb_current_render()
        if rgb is None:
            return False
        return self._write_visual_obs_video_frame(rgb=rgb)
    def _write_visual_obs_video_frame(self, rgb=None):
        ffmpeg = getattr(self, "eval_visual_obs_video_ffmpeg", None)
        if ffmpeg is None or getattr(ffmpeg, "stdin", None) is None:
            return False
        if rgb is None:
            rgb = self.get_visual_obs_rgb()
        if rgb is None:
            return False
        ffmpeg.stdin.write(rgb.tobytes())
        self.eval_visual_obs_video_frame_count = int(getattr(self, "eval_visual_obs_video_frame_count", 0)) + 1
        return True
    def _start_eval_visual_obs_video_capture(self):
        self.eval_visual_obs_video_frame_count = 0
        if not self.eval_mode or getattr(self, "eval_video_path", None) is None:
            return False
        if not getattr(self, "visual_obs_camera_enabled", False):
            return False
        camera_entity = self._ensure_visual_obs_camera()
        if camera_entity is None:
            return False
        video_result_tag = getattr(self, "eval_video_result_tag", None) or "pending"
        eval_video_fps = int(getattr(self, "EVAL_VIDEO_FPS", 10))
        video_size = f"{int(camera_entity.width)}x{int(camera_entity.height)}"
        video_path = os.path.join(
            str(self.eval_video_path),
            f"episode{int(getattr(self, 'test_num', -1))}-{self.visual_obs_camera_name}-{video_result_tag}.mp4",
        )
        self.eval_visual_obs_video_ffmpeg = subprocess.Popen(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pixel_format",
                "rgb24",
                "-video_size",
                video_size,
                "-framerate",
                str(eval_video_fps),
                "-i",
                "-",
                "-pix_fmt",
                "yuv420p",
                "-vcodec",
                "libx264",
                "-crf",
                "23",
                video_path,
            ],
            stdin=subprocess.PIPE,
        )
        return True
    def _stop_eval_visual_obs_video_capture(self):
        ffmpeg = getattr(self, "eval_visual_obs_video_ffmpeg", None)
        if ffmpeg is None:
            return False
        if getattr(ffmpeg, "stdin", None) is not None:
            ffmpeg.stdin.close()
        ffmpeg.wait()
        del self.eval_visual_obs_video_ffmpeg
        return True
    def _rename_eval_visual_obs_video(self):
        if not getattr(self, "visual_obs_camera_enabled", False):
            return None
        eval_video_path = getattr(self, "eval_video_path", None)
        if eval_video_path is None:
            return None
        pending_video_path = os.path.join(
            str(eval_video_path),
            f"episode{int(getattr(self, 'test_num', -1))}-{self.visual_obs_camera_name}-pending.mp4",
        )
        final_video_result_tag = getattr(self, "eval_video_result_tag", None) or (
            "task_success" if getattr(self, "eval_terminal_state", None) == "success" else "task_fail"
            if getattr(self, "eval_terminal_state", None) == "fail" else "pending"
        )
        final_video_path = os.path.join(
            str(eval_video_path),
            f"episode{int(getattr(self, 'test_num', -1))}-{self.visual_obs_camera_name}-{final_video_result_tag}.mp4",
        )
        if os.path.exists(pending_video_path) and pending_video_path != final_video_path:
            os.rename(pending_video_path, final_video_path)
        return final_video_path
    def setup_scene(self, **kwargs):
        self.engine = sapien.Engine()
        from sapien.render import set_global_config

        set_global_config(max_num_materials=50000, max_num_textures=50000)
        self.renderer = sapien.SapienRenderer()
        self.engine.set_renderer(self.renderer)

        sapien.render.set_camera_shader_dir("rt")
        sapien.render.set_ray_tracing_samples_per_pixel(32)
        sapien.render.set_ray_tracing_path_depth(8)
        sapien.render.set_ray_tracing_denoiser("none")

        scene_config = sapien.SceneConfig()
        gravity_vector = self._get_unified_gravity_vector()
        scene_config.gravity = gravity_vector
        self.scene = self.engine.create_scene(scene_config)
        self.scene_gravity_override = gravity_vector.tolist()
        self.scene_gravity_override_applied = True
        self.scene.set_timestep(kwargs.get("timestep", 1 / 250))

        self.scene.add_ground(kwargs.get("ground_height", 0))
        self.scene.default_physical_material = self.scene.create_physical_material(
            kwargs.get("static_friction", 0.5),
            kwargs.get("dynamic_friction", 0.5),
            kwargs.get("restitution", 0),
        )
        self.scene.set_ambient_light(kwargs.get("ambient_light", [0.5, 0.5, 0.5]))
        shadow = kwargs.get("shadow", True)
        direction_lights = kwargs.get("direction_lights", [[[0, 0.5, -1], [0.5, 0.5, 0.5]]])
        self.direction_light_lst = []
        for direction_light in direction_lights:
            if self.random_light:
                direction_light[1] = [
                    np.random.rand(),
                    np.random.rand(),
                    np.random.rand(),
                ]
            self.direction_light_lst.append(
                self.scene.add_directional_light(direction_light[0], direction_light[1], shadow=shadow)
            )
        point_lights = kwargs.get("point_lights", [[[1, 0, 1.8], [1, 1, 1]], [[-1, 0, 1.8], [1, 1, 1]]])
        self.point_light_lst = []
        for point_light in point_lights:
            if self.random_light:
                point_light[1] = [np.random.rand(), np.random.rand(), np.random.rand()]
            self.point_light_lst.append(self.scene.add_point_light(point_light[0], point_light[1], shadow=shadow))

        if self.render_freq:
            self.viewer = Viewer(self.renderer)
            self.viewer.set_scene(self.scene)
            self.viewer.set_camera_xyz(
                x=kwargs.get("camera_xyz_x", 0.4),
                y=kwargs.get("camera_xyz_y", 0.22),
                z=kwargs.get("camera_xyz_z", 1.5),
            )
            self.viewer.set_camera_rpy(
                r=kwargs.get("camera_rpy_r", 0),
                p=kwargs.get("camera_rpy_p", -0.8),
                y=kwargs.get("camera_rpy_y", 2.45),
            )

        self.scene_step_count = 0
        self.scene_step_counter_enabled = False
        self.scene_timestep = float(kwargs.get("timestep", 1 / 250))
        getter = getattr(self.scene, "get_timestep", None)
        if callable(getter):
            try:
                self.scene_timestep = float(getter())
            except Exception:
                pass

        try:
            original_step = self.scene.step

            def counted_step(*args, **kwags):
                result = original_step(*args, **kwags)
                self.scene_step_count += 1
                return result

            self._original_scene_step = original_step
            self.scene.step = counted_step
            self.scene_step_counter_enabled = True
        except Exception:
            self._original_scene_step = None
    def _new_setup_demo(self, **kwargs):
        kwargs = dict(kwargs)
        kwargs["pcd_crop"] = True
        self._inject_visual_obs_camera_config(kwargs)
        self.visual_obs_camera_entity = None

        self.fixed_release_armed = False
        self.release_clock_start_action_step = 0
        self.release_clock_start_scene_step = 0
        self.release_delay_steps = 0
        self.scripted_release_triggered = False
        self.scripted_release_object_idx = 0
        self.scripted_action_step_count = 0
        self.preplanned_releases = []
        self.preplanned_base_xy = None
        self.preplanned_box_catch_height = None
        self.launch_sampling_debug = {}
        self.released_object_indices = set()
        self.scripted_play_once_active = False
        # if kwargs.get("eval_mode", False):
        #     print("[catch_box_new_trace] event=setup_demo_begin", flush=True)

        self._base_setup_demo(**kwargs)
        # if kwargs.get("eval_mode", False):
        #     print("[catch_box_new_trace] event=setup_demo_done", flush=True)

        self.eval_release_clock_armed = False
        self.eval_release_clock_start_scene_step = 0
        self.eval_release_delay_steps = 0
        self.eval_release_result_deadline_scene_step = 0
        self.eval_release_scene_step = None
        self.eval_success_earliest_scene_step = None
        self.eval_release_elapsed_seconds = 0.0
        self.eval_active_object_linear_speed = None
        self.eval_active_object_settle_confirm_count = 0
        self.eval_active_object_settled = False
        self.eval_release_waiting_for_hold = True
        self.eval_terminal_state = "pending"
        self.eval_task_success = None
        self.eval_video_result_tag = None
        self.eval_visual_obs_video_frame_count = 0
        self.eval_success_continue_remaining_scene_steps = 0
        self.eval_success_continue_start_scene_step = None
        self.eval_success_continue_end_scene_step = None
        self.eval_post_result_hold_frames_remaining = 0
        self.eval_post_result_extra_frames = int(self.EVAL_POST_RESULT_EXTRA_FRAMES)
        self.eval_dense_video_capture_enabled = False
        self.eval_dense_video_time_accumulator = 0.0
        self.eval_dense_video_next_capture_time = 0.0
        self.eval_dense_video_frame_count = 0
        self.eval_dense_video_last_capture_scene_step = None
    def load_actors(self):
        self._base_load_actors()
        # if self.eval_mode:
        #     print("[catch_box_new_trace] event=load_actors_done", flush=True)
        self._prepare_prepositioned_releases()
    def _get_ready_pose_xy_bounds_for_arm(self, arm_tag: ArmTag, slack=0.0):
        slack = float(slack)
        x_sign = -1.0 if arm_tag == ArmTag("left") else 1.0
        x_min = x_sign * float(self.READY_POSE_X_BAND[0])
        x_max = x_sign * float(self.READY_POSE_X_BAND[1])
        x_bounds = np.sort(np.array([x_min, x_max], dtype=np.float64))
        y_bounds = np.array(self.READY_POSE_Y_BAND, dtype=np.float64)
        return (
            float(x_bounds[0] - slack),
            float(x_bounds[1] + slack),
            float(y_bounds[0] - slack),
            float(y_bounds[1] + slack),
        )
    def _project_box_xy_to_ready_band_for_arm(self, box_xy, arm_tag: ArmTag, slack=0.0):
        box_xy = np.asarray(box_xy, dtype=np.float64)
        x_min, x_max, y_min, y_max = self._get_ready_pose_xy_bounds_for_arm(arm_tag, slack=slack)
        return np.array(
            [
                float(np.clip(box_xy[0], x_min, x_max)),
                float(np.clip(box_xy[1], y_min, y_max)),
            ],
            dtype=np.float64,
        )
    def _estimate_preplanned_base_xy(self):
        initial_box_xy = np.asarray(self.box.get_pose().p[:2], dtype=np.float64)
        return self._project_box_xy_to_ready_band_for_arm(initial_box_xy, self.ACTIVE_ARM_TAG)
    def _estimate_preplanned_box_catch_height(self):
        estimated_box_center_z = max(float(self.initial_box_z + self.BOX_LIFT_HEIGHT), float(self.BOX_CATCH_HEIGHT_MIN))
        return self._get_box_catch_plane_z(box_center_z=estimated_box_center_z)
    def _get_box_catch_plane_z(self, box_center_z=None):
        if box_center_z is None:
            box_center_z = float(self.box.get_pose().p[2])
        half_extents = self._get_box_half_extents()
        return float(box_center_z + float(half_extents[2]) - float(self.BOX_CATCH_PLANE_INSET))
    def _sample_projectile_launch(self, catch_target_xy, base_xy):
        launch_pose, launch_velocity, time_to_catch, _ = self._sample_projectile_launch_with_clearance(
            catch_target_xy,
            base_xy,
            self.falling_object,
        )
        boosted_velocity = np.asarray(launch_velocity, dtype=np.float64).copy()
        boosted_velocity[:2] *= float(self.PROJECTILE_HORIZONTAL_SPEED_BOOST)
        boosted_target_xy = np.asarray(launch_pose.p[:2], dtype=np.float64) + boosted_velocity[:2] * float(time_to_catch)
        return launch_pose, boosted_velocity, float(time_to_catch), np.asarray(boosted_target_xy, dtype=np.float64)
    def _get_actor_conservative_half_height(self, actor):
        config = getattr(actor, "config", {}) or {}
        extents = np.asarray(config.get("extents", [0.05, 0.05, 0.05]), dtype=np.float64)
        scale = np.asarray(config.get("scale", [1.0, 1.0, 1.0]), dtype=np.float64)
        half_extents = 0.5 * extents * scale
        return float(np.max(np.abs(half_extents)))
    def _sample_projectile_launch_with_clearance(self, catch_target_xy, base_xy, actor):
        catch_target_xy = np.asarray(catch_target_xy, dtype=np.float64)
        base_xy = np.asarray(base_xy, dtype=np.float64)
        table_z = float(self.table.get_pose().p[2])
        table_center_xy = np.asarray(self.table.get_pose().p[:2], dtype=np.float64)
        table_half_y = 0.35

        actor_half_height = self._get_actor_conservative_half_height(actor)
        min_start_height = max(
            float(self.PROJECTILE_START_HEIGHT_MIN),
            float(actor_half_height + self.PROJECTILE_START_OBJECT_CLEARANCE),
        )
        max_start_height = max(float(self.PROJECTILE_START_HEIGHT_MAX), float(min_start_height + 0.02))

        for _ in range(100):
            launch_x = float(table_center_xy[0] + np.random.uniform(*self.PROJECTILE_START_X_BAND))
            launch_y = float(
                table_center_xy[1]
                + table_half_y
                - self.PROJECTILE_START_EDGE_MARGIN
                + np.random.uniform(-self.PROJECTILE_START_Y_JITTER, self.PROJECTILE_START_Y_JITTER)
            )
            launch_z = table_z + float(np.random.uniform(min_start_height, max_start_height))
            upward_vz = float(np.random.uniform(self.PROJECTILE_UPWARD_SPEED_Z_MIN, self.PROJECTILE_UPWARD_SPEED_Z_MAX))
            time_to_catch = self._solve_projectile_time_to_height(launch_z, upward_vz, self.box_catch_height)
            if time_to_catch is None:
                continue

            vx = float((catch_target_xy[0] - launch_x) / time_to_catch)
            vy = float((catch_target_xy[1] - launch_y) / time_to_catch)
            horizontal_speed = float(np.linalg.norm([vx, vy]))
            if horizontal_speed < self.PROJECTILE_HORIZONTAL_SPEED_MIN or horizontal_speed > self.PROJECTILE_HORIZONTAL_SPEED_MAX:
                continue
            if vy >= -1e-4:
                continue

            speed_scale = float(np.random.uniform(self.PROJECTILE_SPEED_SCALE_MIN, self.PROJECTILE_SPEED_SCALE_MAX))
            pitch_jitter = float(np.deg2rad(np.random.uniform(-self.PROJECTILE_PITCH_JITTER_DEG, self.PROJECTILE_PITCH_JITTER_DEG)))
            horizontal_dir = np.array([vx, vy], dtype=np.float64) / horizontal_speed
            nominal_speed = float(np.linalg.norm([horizontal_speed, upward_vz]))
            nominal_pitch = float(np.arctan2(upward_vz, horizontal_speed))
            actual_pitch = nominal_pitch + pitch_jitter
            if actual_pitch <= np.deg2rad(5.0) or actual_pitch >= np.deg2rad(85.0):
                continue

            actual_speed = nominal_speed * speed_scale
            actual_horizontal_speed = float(actual_speed * np.cos(actual_pitch))
            actual_vz = float(actual_speed * np.sin(actual_pitch))
            if (
                actual_horizontal_speed < self.PROJECTILE_HORIZONTAL_SPEED_MIN
                or actual_horizontal_speed > self.PROJECTILE_HORIZONTAL_SPEED_MAX
            ):
                continue

            actual_vxy = horizontal_dir * actual_horizontal_speed
            actual_velocity = np.array([actual_vxy[0], actual_vxy[1], actual_vz], dtype=np.float64)
            actual_time_to_catch = self._solve_projectile_time_to_height(launch_z, actual_vz, self.box_catch_height)
            if actual_time_to_catch is None:
                continue
            actual_target_xy = np.array([
                launch_x + float(actual_vxy[0]) * float(actual_time_to_catch),
                launch_y + float(actual_vxy[1]) * float(actual_time_to_catch),
            ], dtype=np.float64)
            catch_dist = float(np.linalg.norm(actual_target_xy - base_xy))
            if catch_dist < self.RELEASE_DIST_MIN or catch_dist > self.RELEASE_DIST_MAX:
                continue

            launch_pose = sapien.Pose([launch_x, launch_y, launch_z], [0.5, 0.5, 0.5, 0.5])
            self.launch_sampling_debug = {
                "launch_object_half_height": float(actor_half_height),
                "launch_start_height_min": float(min_start_height),
                "launch_start_height_max": float(max_start_height),
            }
            return launch_pose, actual_velocity, float(actual_time_to_catch), actual_target_xy

        raise RuntimeError("failed to sample a valid projectile launch")
    def _is_object_supported_by_table(self, actor):
        return bool(self.check_actors_contact(actor.get_name(), self.table.get_name()))
    def _is_specific_object_in_box(self, actor, debug_key=None):
        in_box = self._base_is_specific_object_in_box(actor, debug_key=debug_key)
        touching_table = self._is_object_supported_by_table(actor)
        debug = self.info.setdefault("debug", {})
        if debug_key is not None:
            debug[f"{debug_key}_touching_table"] = bool(touching_table)
        return bool(in_box and not touching_table)
    def _sample_followup_release_xy_from_history(self, object_idx, target_history):
        first_target_xy = np.asarray(target_history[0], dtype=np.float64)
        box_half_extents = self._get_box_half_extents()
        offset_x = float(box_half_extents[0] * self.RELEASE_OFFSET_FROM_FIRST_SCALE)
        signed_offset_x = -offset_x if object_idx == 1 else offset_x
        y_sign = self.RELEASE_OFFSET_Y_BY_OBJECT[min(object_idx, len(self.RELEASE_OFFSET_Y_BY_OBJECT) - 1)]

        candidate_xy = first_target_xy.copy()
        candidate_xy[0] += signed_offset_x + float(
            np.random.uniform(-self.RELEASE_OFFSET_X_JITTER, self.RELEASE_OFFSET_X_JITTER)
        )
        candidate_xy[1] += float(y_sign * self.RELEASE_OFFSET_Y_BASE) + float(
            np.random.uniform(-self.RELEASE_OFFSET_Y_JITTER, self.RELEASE_OFFSET_Y_JITTER)
        )
        candidate_xy[0] = float(np.clip(candidate_xy[0], -0.20, 0.20))
        candidate_xy[1] = float(np.clip(candidate_xy[1], self.RELEASE_TARGET_Y_BAND[0], self.RELEASE_TARGET_Y_BAND[1]))
        return candidate_xy
    def _sample_release_pose_from_history(self, object_idx, base_xy, target_history):
        base_xy = np.asarray(base_xy, dtype=np.float64)
        prev_targets = [np.asarray(xy, dtype=np.float64) for xy in target_history]
        for _ in range(100):
            if object_idx == 0 or len(target_history) == 0:
                candidate_xy = np.array([
                    float(np.random.uniform(*self.RELEASE_TARGET_X_BAND)),
                    float(np.random.uniform(*self.RELEASE_TARGET_Y_BAND)),
                ], dtype=np.float64)
            else:
                candidate_xy = self._sample_followup_release_xy_from_history(object_idx, target_history)
            dist = float(np.linalg.norm(candidate_xy - base_xy))
            if dist < self.RELEASE_DIST_MIN or dist > self.RELEASE_DIST_MAX:
                continue
            if any(float(np.linalg.norm(candidate_xy - prev_xy)) < self.RELEASE_INTER_OBJECT_DIST_MIN for prev_xy in prev_targets):
                continue
            release_z = float(np.random.uniform(self.RELEASE_Z_MIN, self.RELEASE_Z_MAX))
            return candidate_xy, release_z
        raise RuntimeError("failed to sample a valid release pose")
    def _prepare_preplanned_release_pose(self, object_idx, base_xy, target_history):
        catch_target_xy, _ = self._sample_release_pose_from_history(object_idx=object_idx, base_xy=base_xy, target_history=target_history)
        launch_pose, launch_velocity, time_to_catch, release_target_xy = self._sample_projectile_launch(
            catch_target_xy, base_xy
        )
        return launch_pose, release_target_xy, launch_velocity, time_to_catch
    def _prepare_prepositioned_releases(self):
        # if self.eval_mode:
        #     print("[catch_box_new_trace] event=prepare_prepositioned_releases_begin", flush=True)
        self.preplanned_releases = []
        self.released_object_indices = set()
        self.preplanned_base_xy = self._estimate_preplanned_base_xy()
        self.preplanned_box_catch_height = self._estimate_preplanned_box_catch_height()

        previous_ready_pose_xy = self.ready_pose_xy
        previous_box_catch_height = self.box_catch_height
        self.ready_pose_xy = np.asarray(self.preplanned_base_xy, dtype=np.float64).copy()
        self.box_catch_height = float(self.preplanned_box_catch_height)

        target_history = []
        for object_idx, falling_object in enumerate(self.falling_objects):
            # if self.eval_mode:
            #     print(f"[catch_box_new_trace] event=prepare_prepositioned_release_one_begin object_idx={object_idx}", flush=True)
            launch_pose, release_target_xy, launch_velocity, time_to_catch = self._prepare_preplanned_release_pose(
                object_idx, self.preplanned_base_xy, target_history
            )
            target_history.append(np.asarray(release_target_xy, dtype=np.float64).copy())
            self.preplanned_releases.append({
                "pose": launch_pose,
                "target_xy": np.asarray(release_target_xy, dtype=np.float64).copy(),
                "velocity": np.asarray(launch_velocity, dtype=np.float64).copy(),
                "time_to_catch": float(time_to_catch),
            })

            entity = getattr(falling_object, "actor", falling_object)
            entity.set_pose(launch_pose)
            self._set_actor_kinematic(falling_object, True)
            self._set_actor_linear_velocity(falling_object, np.zeros(3, dtype=np.float64))
            # if self.eval_mode:
            #     print(f"[catch_box_new_trace] event=prepare_prepositioned_release_one_done object_idx={object_idx}", flush=True)

        self.ready_pose_xy = previous_ready_pose_xy
        self.box_catch_height = previous_box_catch_height
    def _load_preplanned_release(self, object_idx):
        if object_idx < len(self.preplanned_releases):
            plan = self.preplanned_releases[object_idx]
            self.release_pose = plan["pose"]
            self.release_target_xy = np.asarray(plan["target_xy"], dtype=np.float64).copy()
            self.release_velocity = np.asarray(plan["velocity"], dtype=np.float64).copy()
            self.release_time_to_catch = float(plan["time_to_catch"])
            return True
        return False
    def _release_falling_object(self, object_idx):
        if object_idx in self.released_object_indices:
            return True

        target_object = self.falling_objects[object_idx]
        self.falling_object = target_object
        self.falling_model_name, self.falling_model_id = self.falling_object_assets[object_idx]

        if not self._load_preplanned_release(object_idx):
            self.release_pose, self.release_target_xy, self.release_velocity, self.release_time_to_catch = (
                self._prepare_release_pose(object_idx)
            )

        self._set_actor_kinematic(target_object, False)
        self._set_actor_linear_velocity(target_object, self.release_velocity)
        self.released_object_indices.add(int(object_idx))

        self.release_pose_list.append([float(x) for x in self.release_pose.p])
        self.release_target_xy_list.append([float(x) for x in self.release_target_xy])
        self.release_velocity_list.append([float(x) for x in self.release_velocity])
        self.release_time_to_catch_list.append(float(self.release_time_to_catch))

        debug = self.info.setdefault("debug", {})
        debug.setdefault("release_mode", "fixed_step_prepositioned")
        debug.setdefault("release_pose_list", []).append([float(x) for x in self.release_pose.p])
        debug.setdefault("target_xy_list", []).append([float(x) for x in self.release_target_xy])
        debug.setdefault("release_velocity_list", []).append([float(x) for x in self.release_velocity])
        debug.setdefault("release_time_to_catch_list", []).append(float(self.release_time_to_catch))
        return self._wait_checked(self.RELEASE_SETTLE_WAIT, "release_wait_failed")
    def _trace_play_once(self, event, **extra):
        if not self.eval_mode:
            return
        payload = {
            "event": str(event),
            "action_step": int(getattr(self, "take_action_cnt", 0)),
            "scene_step": int(getattr(self, "scene_step_count", 0)),
            "released": sorted(int(idx) for idx in self.released_object_indices),
            "release_triggered": bool(self.scripted_release_triggered),
            "scripted_action_step": int(getattr(self, "scripted_action_step_count", 0)),
        }
        if self.active_arm_tag is not None:
            payload["box_xy"] = [round(float(x), 4) for x in self._current_box_center_xy()]
            payload["box_z"] = round(float(self.box.get_pose().p[2]), 4)
        for key, value in extra.items():
            if isinstance(value, np.ndarray):
                value = value.tolist()
            elif isinstance(value, (np.floating, np.integer)):
                value = value.item()
            payload[key] = value
        detail = " ".join(f"{k}={payload[k]}" for k in payload)
    def _scripted_release_enabled(self):
        return (not self.eval_mode) or bool(getattr(self, "scripted_play_once_active", False))
    def _seconds_to_scene_steps(self, duration_seconds):
        duration_seconds = float(max(0.0, duration_seconds))
        scene_timestep = float(max(getattr(self, "scene_timestep", 1 / 250), 1e-6))
        return int(max(0, round(duration_seconds / scene_timestep)))
    def _advance_scripted_action_step(self, reason):
        if not self._scripted_release_enabled():
            return
        self.scripted_action_step_count = int(self.scripted_action_step_count) + 1
        debug = self.info.setdefault("debug", {})
        debug["scripted_action_step"] = int(self.scripted_action_step_count)
        debug["scripted_action_step_reason"] = str(reason)
    def _checked_move(self, stage, actions_by_arm1, actions_by_arm2=None):
        success = self._base_checked_move(stage, actions_by_arm1, actions_by_arm2)
        if success and self._scripted_release_enabled():
            self._advance_scripted_action_step(f"move:{stage}")
        return success
    def _wait_checked(self, duration, stage):
        success = self._base_wait_checked(duration, stage)
        if success and self._scripted_release_enabled() and float(duration) > 0.0:
            self._advance_scripted_action_step(f"wait:{stage}")
        return success
    def _arm_scripted_release_clock(self):
        self.fixed_release_armed = True
        self.scripted_release_triggered = False
        self.scripted_release_object_idx = 0
        self.release_clock_start_action_step = int(self.scripted_action_step_count)
        self.release_clock_start_scene_step = int(getattr(self, "scene_step_count", 0))
        self.release_delay_steps = self._seconds_to_scene_steps(self.SCRIPTED_RELEASE_DELAY_SECONDS)
        debug = self.info.setdefault("debug", {})
        debug["fixed_release_step_threshold"] = int(self.RELEASE_TRIGGER_ACTION_STEP)
        debug["scripted_release_start_action_step"] = int(self.release_clock_start_action_step)
        debug["scripted_action_step"] = int(self.scripted_action_step_count)
        debug["release_delay_seconds"] = float(self.SCRIPTED_RELEASE_DELAY_SECONDS)
        debug["release_delay_steps"] = int(self.release_delay_steps)
        debug["release_clock_start_scene_step"] = int(self.release_clock_start_scene_step)
    def _arm_eval_release_clock(self):
        self.eval_release_clock_armed = True
        self.eval_release_clock_start_scene_step = int(getattr(self, "scene_step_count", 0))
        self.eval_release_delay_steps = self._seconds_to_scene_steps(self.EVAL_RELEASE_DELAY_SECONDS)
        min_success_steps = self._seconds_to_scene_steps(self.EVAL_SUCCESS_MIN_REALTIME_SECONDS)
        max_fail_steps = self._seconds_to_scene_steps(self.EVAL_FAIL_MAX_REALTIME_SECONDS)
        self.eval_success_earliest_scene_step = int(
            self.eval_release_clock_start_scene_step
            + self.eval_release_delay_steps
            + min_success_steps
        )
        self.eval_release_result_deadline_scene_step = int(
            self.eval_release_clock_start_scene_step
            + self.eval_release_delay_steps
            + max_fail_steps
            + self._seconds_to_scene_steps(self.EVAL_RESULT_TIMEOUT_PAD_SECONDS)
        )
        debug = self.info.setdefault("debug", {})
        debug["eval_release_delay_seconds"] = float(self.EVAL_RELEASE_DELAY_SECONDS)
        debug["eval_release_delay_steps"] = int(self.eval_release_delay_steps)
        debug["eval_release_clock_start_scene_step"] = int(self.eval_release_clock_start_scene_step)
        debug["eval_result_timeout_pad_seconds"] = float(self.EVAL_RESULT_TIMEOUT_PAD_SECONDS)
        debug["eval_success_min_realtime_seconds"] = float(self.EVAL_SUCCESS_MIN_REALTIME_SECONDS)
        debug["eval_fail_max_realtime_seconds"] = float(self.EVAL_FAIL_MAX_REALTIME_SECONDS)
        debug["eval_success_earliest_scene_step"] = int(self.eval_success_earliest_scene_step)
        debug["eval_release_result_deadline_scene_step"] = int(self.eval_release_result_deadline_scene_step)
    def _start_dense_eval_video_capture(self):
        if not self.eval_mode or getattr(self, "eval_video_path", None) is None:
            self.eval_dense_video_capture_enabled = False
            return False
        self.eval_dense_video_capture_enabled = True
        self.eval_dense_video_time_accumulator = 0.0
        self.eval_dense_video_frame_count = 0
        self.eval_dense_video_last_capture_scene_step = None
        fps = float(max(getattr(self, "EVAL_VIDEO_FPS", 30), 1))
        self.eval_dense_video_next_capture_time = 1.0 / fps
        self.info.setdefault("debug", {})["eval_dense_video_capture_enabled"] = True
        self._write_dense_eval_video_frame()
        self._write_visual_obs_video_frame_current_render()
        return True
    def _stop_dense_eval_video_capture(self):
        was_enabled = bool(getattr(self, "eval_dense_video_capture_enabled", False))
        self.eval_dense_video_capture_enabled = False
        self.info.setdefault("debug", {})["eval_dense_video_capture_stopped"] = was_enabled
        return was_enabled
    def _write_dense_eval_video_frame(self):
        ffmpeg = getattr(self, "eval_video_ffmpeg", None)
        if ffmpeg is None or getattr(ffmpeg, "stdin", None) is None:
            return False
        self._update_render()
        self.cameras.update_picture()
        rgb = self.cameras.get_rgb().get("head_camera", {}).get("rgb")
        if rgb is None:
            return False
        ffmpeg.stdin.write(rgb.tobytes())
        self._write_visual_obs_video_frame_current_render()
        self.eval_dense_video_frame_count = int(getattr(self, "eval_dense_video_frame_count", 0)) + 1
        self.eval_dense_video_last_capture_scene_step = int(getattr(self, "scene_step_count", 0))
        return True
    def _maybe_capture_eval_video_frame_on_scene_step(self):
        if not getattr(self, "eval_dense_video_capture_enabled", False):
            return False
        ffmpeg = getattr(self, "eval_video_ffmpeg", None)
        if ffmpeg is None or getattr(ffmpeg, "stdin", None) is None:
            return False
        fps = float(max(getattr(self, "EVAL_VIDEO_FPS", 30), 1))
        frame_interval = 1.0 / fps
        self.eval_dense_video_time_accumulator = float(getattr(self, "eval_dense_video_time_accumulator", 0.0)) + float(getattr(self, "scene_timestep", 1 / 250))
        captured = False
        while self.eval_dense_video_time_accumulator + 1e-12 >= float(getattr(self, "eval_dense_video_next_capture_time", 0.0)):
            if not self._write_dense_eval_video_frame():
                break
            self.eval_dense_video_next_capture_time = float(getattr(self, "eval_dense_video_next_capture_time", 0.0)) + frame_interval
            captured = True
        return captured
    def _capture_dense_eval_video_action_boundary_frame(self):
        if not getattr(self, "eval_dense_video_capture_enabled", False):
            return False
        return self._write_dense_eval_video_frame()
    def _eval_elapsed_scene_steps(self):
        return int(max(0, int(getattr(self, "scene_step_count", 0)) - int(self.eval_release_clock_start_scene_step)))
    def _eval_release_elapsed_scene_steps(self):
        release_scene_step = getattr(self, "eval_release_scene_step", None)
        if release_scene_step is None:
            return 0
        return int(max(0, int(getattr(self, "scene_step_count", 0)) - int(release_scene_step)))
    def _eval_release_elapsed_seconds(self):
        return float(self._eval_release_elapsed_scene_steps() * float(getattr(self, "scene_timestep", 1 / 250)))
    def _scripted_elapsed_action_steps(self):
        return int(max(0, int(self.scripted_action_step_count) - int(self.release_clock_start_action_step)))
    def _get_eval_active_object(self):
        object_idx = int(getattr(self, "eval_release_object_idx", 0)) - 1
        if object_idx < 0 or object_idx >= len(getattr(self, "falling_objects", [])):
            return None, None
        return object_idx, self.falling_objects[object_idx]
    def _update_eval_success_gate_debug(self, all_in_box, active_object_in_box, active_object_speed):
        elapsed_seconds = self._eval_release_elapsed_seconds()
        self.eval_release_elapsed_seconds = float(elapsed_seconds)
        self.eval_active_object_linear_speed = None if active_object_speed is None else float(active_object_speed)
        debug = self.info.setdefault("debug", {})
        debug["eval_release_scene_step"] = getattr(self, "eval_release_scene_step", None)
        debug["eval_release_elapsed_scene_steps"] = int(self._eval_release_elapsed_scene_steps())
        debug["eval_release_elapsed_seconds"] = float(elapsed_seconds)
        debug["eval_active_object_linear_speed"] = self.eval_active_object_linear_speed
        debug["eval_active_object_in_box"] = bool(active_object_in_box)
        debug["eval_all_objects_in_box"] = bool(all_in_box)
        debug["eval_active_object_settle_confirm_count"] = int(self.eval_active_object_settle_confirm_count)
        debug["eval_active_object_settled"] = bool(self.eval_active_object_settled)
        debug["eval_success_settle_linear_speed_max"] = float(self.EVAL_SUCCESS_SETTLE_LINEAR_SPEED_MAX)
        debug["eval_success_settle_confirm_steps"] = int(self.EVAL_SUCCESS_SETTLE_CONFIRM_STEPS)
    def _eval_success_gate_state(self):
        final_flags = []
        final_locals = []
        active_object_idx, active_object = self._get_eval_active_object()
        active_object_in_box = False
        active_object_speed = None

        for idx, actor in enumerate(self.falling_objects):
            in_box = self._is_specific_object_in_box(actor, debug_key=f"object_{idx}_local_in_box")
            final_flags.append(bool(in_box))
            final_locals.append([float(x) for x in self._get_object_local_in_box(actor)[:3]])
            if active_object_idx == idx:
                active_object_in_box = bool(in_box)
                velocity = self._get_actor_linear_velocity(actor)
                if velocity is not None:
                    active_object_speed = float(np.linalg.norm(np.asarray(velocity, dtype=np.float64)))

        self.info.setdefault("debug", {})["final_object_in_box_flags"] = final_flags
        self.info.setdefault("debug", {})["final_object_local_in_box_list"] = final_locals

        if active_object is None or not active_object_in_box:
            self.eval_active_object_settle_confirm_count = 0
            self.eval_active_object_settled = False
        else:
            if active_object_speed is not None and active_object_speed <= float(self.EVAL_SUCCESS_SETTLE_LINEAR_SPEED_MAX):
                self.eval_active_object_settle_confirm_count = int(self.eval_active_object_settle_confirm_count) + 1
            else:
                self.eval_active_object_settle_confirm_count = 0
            self.eval_active_object_settled = (
                int(self.eval_active_object_settle_confirm_count) >= int(self.EVAL_SUCCESS_SETTLE_CONFIRM_STEPS)
            )

        all_in_box = bool(all(final_flags))
        reached_time_gate = False
        if self.eval_release_scene_step is not None and self.eval_success_earliest_scene_step is not None:
            reached_time_gate = int(getattr(self, "scene_step_count", 0)) >= int(self.eval_success_earliest_scene_step)

        self._update_eval_success_gate_debug(all_in_box, active_object_in_box, active_object_speed)
        self.info.setdefault("debug", {})["eval_success_time_gate_reached"] = bool(reached_time_gate)
        self.info.setdefault("debug", {})["eval_success_eligible_after_settle"] = bool(
            all_in_box and self.eval_active_object_settled
        )
        self.info.setdefault("debug", {})["eval_success_eligible_after_time_gate"] = bool(
            all_in_box and reached_time_gate
        )
        return {
            "all_in_box": all_in_box,
            "active_object_in_box": bool(active_object_in_box),
            "active_object_speed": active_object_speed,
            "active_object_settled": bool(self.eval_active_object_settled),
            "time_gate_reached": bool(reached_time_gate),
        }
    def _finalize_eval_result(self, success, reason):
        if self.eval_terminal_state != "pending":
            return
        success = bool(success)
        self.eval_task_success = success
        self.eval_success = False
        self.eval_done = False
        self.eval_terminal_state = "success" if success else "fail"
        self.eval_video_result_tag = "task_success" if success else "task_fail"
        self.eval_post_result_hold_frames_remaining = int(max(0, self.eval_post_result_extra_frames))
        self.eval_success_continue_remaining_scene_steps = 0
        if success:
            continue_seconds = float(max(0.0, getattr(self, "EVAL_SUCCESS_CONTINUE_SECONDS", 0.0)))
            continue_steps = self._seconds_to_scene_steps(continue_seconds)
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
        debug["eval_dense_video_last_capture_scene_step"] = getattr(self, "eval_dense_video_last_capture_scene_step", None)
        debug["eval_visual_obs_camera_name"] = getattr(self, "visual_obs_camera_name", None)
        debug["eval_visual_obs_camera_enabled"] = bool(getattr(self, "visual_obs_camera_enabled", False))
        debug["eval_visual_obs_video_frame_count"] = int(getattr(self, "eval_visual_obs_video_frame_count", 0))
        self.info.setdefault("info", {})["eval_task_result"] = ("success" if success else "fail")
        self._print_eval_debug(event=("eval_task_success" if success else "eval_task_fail"), force=True)
    def append_eval_video_tail_frames(self):
        if not self.eval_mode:
            return 0
        self._stop_dense_eval_video_capture()
        if (
            getattr(self, "eval_terminal_state", None) == "success"
            and float(getattr(self, "EVAL_SUCCESS_CONTINUE_SECONDS", 0.0)) > 0.0
        ):
            self.eval_post_result_hold_frames_remaining = 0
            self.info.setdefault("debug", {})["eval_post_result_tail_frames_appended"] = 0
            self.eval_done = True
            return 0
        frame_count = int(max(0, getattr(self, "eval_post_result_hold_frames_remaining", 0)))
        if frame_count <= 0:
            return 0
        ffmpeg = getattr(self, "eval_video_ffmpeg", None)
        if ffmpeg is None or getattr(ffmpeg, "stdin", None) is None:
            return 0
        observation = getattr(self, "now_obs", {}) or {}
        rgb = observation.get("observation", {}).get("head_camera", {}).get("rgb")
        visual_obs_rgb = self.get_visual_obs_rgb()
        if rgb is None:
            return 0
        frame_bytes = rgb.tobytes()
        visual_obs_frame_bytes = None if visual_obs_rgb is None else visual_obs_rgb.tobytes()
        for _ in range(frame_count):
            ffmpeg.stdin.write(frame_bytes)
            if visual_obs_frame_bytes is not None:
                self._write_visual_obs_video_frame(rgb=visual_obs_rgb)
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
            "take_action_cnt": int(getattr(self, "take_action_cnt", 0)),
            "step_lim": getattr(self, "step_lim", None),
            "scene_step_count": int(getattr(self, "scene_step_count", 0)),
            "scene_timestep": float(getattr(self, "scene_timestep", 1 / 250)),
            "eval_release_scene_step": debug.get("eval_release_scene_step"),
            "eval_release_elapsed_scene_steps": debug.get("eval_release_elapsed_scene_steps"),
            "eval_release_elapsed_seconds": debug.get("eval_release_elapsed_seconds"),
            "eval_success_earliest_scene_step": debug.get("eval_success_earliest_scene_step"),
            "eval_release_result_deadline_scene_step": debug.get("eval_release_result_deadline_scene_step"),
            "eval_success_min_realtime_seconds": debug.get("eval_success_min_realtime_seconds"),
            "eval_fail_max_realtime_seconds": debug.get("eval_fail_max_realtime_seconds"),
            "eval_result_timeout_pad_seconds": debug.get("eval_result_timeout_pad_seconds"),
            "eval_active_object_linear_speed": debug.get("eval_active_object_linear_speed"),
            "eval_active_object_settle_confirm_count": debug.get("eval_active_object_settle_confirm_count"),
            "eval_active_object_in_box_confirm_count": debug.get("eval_active_object_in_box_confirm_count"),
            "eval_active_object_settled": debug.get("eval_active_object_settled"),
            "eval_active_object_in_box": debug.get("eval_active_object_in_box"),
            "eval_active_object_in_box_stable": debug.get("eval_active_object_in_box_stable"),
            "eval_all_objects_in_box": debug.get("eval_all_objects_in_box"),
            "eval_success_time_gate_reached": debug.get("eval_success_time_gate_reached"),
            "final_object_in_box_flags": debug.get("final_object_in_box_flags"),
            "final_object_local_in_box_list": debug.get("final_object_local_in_box_list"),
            "eval_dense_video_frame_count": int(getattr(self, "eval_dense_video_frame_count", 0)),
            "eval_dense_video_capture_enabled": bool(getattr(self, "eval_dense_video_capture_enabled", False)),
            "eval_dense_video_last_capture_scene_step": getattr(self, "eval_dense_video_last_capture_scene_step", None),
            "eval_visual_obs_camera_name": getattr(self, "visual_obs_camera_name", None),
            "eval_visual_obs_camera_enabled": bool(getattr(self, "visual_obs_camera_enabled", False)),
            "eval_visual_obs_video_frame_count": int(getattr(self, "eval_visual_obs_video_frame_count", 0)),
            "info": self.info,
        }
        json_path = os.path.join(str(eval_video_path), f"episode{int(getattr(self, 'test_num', -1))}.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        return json_path
    def _scripted_elapsed_scene_steps(self):
        return int(max(0, int(getattr(self, "scene_step_count", 0)) - int(self.release_clock_start_scene_step)))
    def _scripted_release_deadline_scene_steps(self, object_idx):
        return int(
            self.release_delay_steps
            + max(0, object_idx) * self._seconds_to_scene_steps(self.SCRIPTED_INTER_RELEASE_DELAY_SECONDS)
        )
    def _maybe_trigger_scripted_release(self):
        if not self._scripted_release_enabled() or not self.fixed_release_armed:
            return False
        if not self.plan_success:
            return False
        if self.scripted_release_object_idx >= len(self.falling_objects):
            return False

        elapsed_scene_steps = self._scripted_elapsed_scene_steps()
        object_idx = int(self.scripted_release_object_idx)
        debug = self.info.setdefault("debug", {})
        debug["scripted_release_elapsed_action_steps"] = int(self._scripted_elapsed_action_steps())
        debug["scripted_release_current_action_step"] = int(self.scripted_action_step_count)
        debug["scripted_release_elapsed_scene_steps"] = int(elapsed_scene_steps)
        debug["scripted_release_current_scene_step"] = int(getattr(self, "scene_step_count", 0))
        debug["scripted_release_deadline_scene_steps"] = int(self._scripted_release_deadline_scene_steps(object_idx))

        if elapsed_scene_steps < self._scripted_release_deadline_scene_steps(object_idx):
            return False

        if not self._release_falling_object(object_idx):
            return False

        self.scripted_release_triggered = True
        self.scripted_release_object_idx += 1
        debug["scripted_release_triggered"] = True
        debug["scripted_release_trigger_object_idx"] = int(object_idx)
        debug["scripted_release_trigger_action_step"] = int(self.scripted_action_step_count)
        debug["release_trigger_scene_step"] = int(getattr(self, "scene_step_count", 0))
        debug["release_elapsed_scene_steps"] = int(elapsed_scene_steps)
        return True
    def _wait_until_scripted_release(self, object_idx):
        if object_idx in self.released_object_indices:
            return True
        while object_idx not in self.released_object_indices:
            remaining_steps = self._scripted_release_deadline_scene_steps(object_idx) - self._scripted_elapsed_scene_steps()
            if remaining_steps <= 0:
                if self._maybe_trigger_scripted_release():
                    return True
                return False
            wait_duration = float(remaining_steps * float(self.scene_timestep))
            if not self._wait_checked(wait_duration, f"wait_release_{object_idx}_failed"):
                return False
        return True
    def _maybe_trigger_eval_release(self):
        if not self.eval_mode:
            return False
        if self.eval_release_triggered:
            return False
        if self.eval_release_object_idx >= len(self.falling_objects):
            return False
        if not self.plan_success:
            return False
        if self.active_arm_tag is None:
            return False

        debug = self.info.setdefault("debug", {})
        current_scene_step = int(getattr(self, "scene_step_count", 0))
        current_action_step = int(self.take_action_cnt)
        box_held = bool(self._box_still_held())
        debug["eval_box_held"] = bool(box_held)
        debug["eval_release_waiting_for_hold"] = bool(self.eval_release_waiting_for_hold)

        if not self.eval_release_clock_armed:
            if not box_held:
                debug["eval_release_mode"] = "scene_step_delay_after_grasp"
                debug["eval_release_current_step"] = int(current_action_step)
                debug["eval_release_current_scene_step"] = int(current_scene_step)
                self._print_eval_debug(event="eval_wait_hold_before_release")
                return False
            self.eval_release_waiting_for_hold = False
            self._arm_eval_release_clock()

        elapsed_scene_steps = self._eval_elapsed_scene_steps()
        debug["eval_release_current_step"] = int(current_action_step)
        debug["eval_release_current_scene_step"] = int(current_scene_step)
        debug["eval_release_elapsed_scene_steps"] = int(elapsed_scene_steps)
        debug["eval_release_wait_remaining_scene_steps"] = int(max(0, self.eval_release_delay_steps - elapsed_scene_steps))
        debug["eval_release_mode"] = "scene_step_delay_after_grasp"

        self._print_eval_debug(event="eval_wait_release")
        if elapsed_scene_steps < self.eval_release_delay_steps:
            return False

        if not box_held:
            debug["eval_release_blocked_reason"] = "box_not_held_at_release_time"
            self._print_eval_debug(event="eval_wait_hold_before_release")
            return False

        object_idx = int(self.eval_release_object_idx)
        self.ready_pose_xy = self._current_box_center_xy().copy()
        self.box_catch_height = self._get_box_catch_plane_z()
        debug["eval_release_ready_pose_xy"] = [float(v) for v in self.ready_pose_xy]
        debug["eval_release_box_catch_height"] = float(self.box_catch_height)
        debug["eval_release_trigger_scene_step"] = int(current_scene_step)

        if not self._release_falling_object(object_idx):
            return False

        self.eval_release_triggered = True
        self.eval_release_object_idx += 1
        self.eval_release_scene_step = int(current_scene_step)
        self.eval_release_elapsed_seconds = 0.0
        self.eval_active_object_linear_speed = None
        self.eval_active_object_settle_confirm_count = 0
        self.eval_active_object_settled = False
        self.success_check_enabled = True
        debug["eval_release_triggered"] = True
        debug["eval_release_trigger_step"] = int(current_action_step)
        debug["eval_release_elapsed_scene_steps"] = int(elapsed_scene_steps)
        debug["eval_release_scene_step"] = int(self.eval_release_scene_step)
        self._print_eval_debug(event="eval_release_triggered", force=True)
        return True
    def _update_eval_task_terminal_state(self):
        if not self.eval_mode or self.eval_terminal_state != "pending":
            return
        if not self.success_check_enabled:
            return

        gate_state = self._eval_success_gate_state()
        if gate_state["all_in_box"] and gate_state["active_object_settled"]:
            self._finalize_eval_result(True, "object_settled_in_box")
            return
        if gate_state["all_in_box"] and gate_state["time_gate_reached"]:
            self._finalize_eval_result(True, "object_in_box_after_time_gate")
            return

        current_scene_step = int(getattr(self, "scene_step_count", 0))
        if self.eval_release_triggered and current_scene_step >= int(self.eval_release_result_deadline_scene_step):
            self._finalize_eval_result(False, "object_not_stably_in_box_before_timeout")
    def _before_eval_action_step(self):
        if not self.eval_mode or self.eval_release_triggered:
            return
        self._maybe_trigger_eval_release()
    def _after_eval_scene_step(self):
        if self.eval_terminal_state == "pending" and not self.eval_release_triggered:
            self._maybe_trigger_eval_release()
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
                self.info.setdefault("debug", {})["eval_success_continue_remaining_scene_steps"] = int(remaining)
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
        elif self.check_success():
            self.eval_success = True
            self.eval_done = True
    def take_action(self, action, action_type="qpos"):
        if self.eval_mode and not self.eval_release_triggered:
            self._maybe_trigger_eval_release()
            if self.eval_done or not self.plan_success:
                return

        sparse_eval_video_path = None
        if self.eval_mode:
            if getattr(self, "eval_dense_video_capture_enabled", False):
                self._capture_dense_eval_video_action_boundary_frame()
                sparse_eval_video_path = getattr(self, "eval_video_path", None)
                if sparse_eval_video_path is not None:
                    self.eval_video_path = None

        try:
            self._base_take_action(action, action_type=action_type)
        finally:
            if sparse_eval_video_path is not None:
                self.eval_video_path = sparse_eval_video_path

        if self.eval_mode and not self.eval_release_triggered and self.eval_terminal_state == "pending":
            self._maybe_trigger_eval_release()
        elif self.eval_mode:
            self._print_eval_debug(event="eval_post_action")

        if self.eval_mode:
            self._update_eval_task_terminal_state()
            if self.eval_terminal_state == "pending" and int(self.take_action_cnt) >= int(self.step_lim):
                self._finalize_eval_result(False, "step_limit_reached_before_eval_terminal")
            if self.eval_terminal_state == "fail":
                self.eval_done = True
            elif self.eval_terminal_state == "success":
                self.eval_done = int(max(0, getattr(self, "eval_success_continue_remaining_scene_steps", 0))) <= 0
    def check_success(self):
        if not self.success_check_enabled:
            if self.eval_mode:
                self._update_eval_debug_summary(event="check_success_disabled")
            return False

        if self.eval_mode and self.eval_release_triggered:
            gate_state = self._eval_success_gate_state()
            success = bool(
                gate_state["all_in_box"]
                and (
                    gate_state["active_object_settled"]
                    or gate_state["time_gate_reached"]
                )
            )
            self.info.setdefault("debug", {})["eval_success_flag"] = success
            self._print_eval_debug(event=("check_success_true" if success else "check_success_false"), force=True)
            return success

        final_flags = []
        final_locals = []
        for idx, actor in enumerate(self.falling_objects):
            final_flags.append(self._is_specific_object_in_box(actor, debug_key=f"object_{idx}_local_in_box"))
            final_locals.append([float(x) for x in self._get_object_local_in_box(actor)[:3]])

        self.info.setdefault("debug", {})["final_object_in_box_flags"] = final_flags
        self.info.setdefault("debug", {})["final_object_local_in_box_list"] = final_locals
        success = bool(all(final_flags))
        return success
    TIME_SLOWDOWN = 3.0
    WORLD_GRAVITY_G = _BASE_PROJECTILE_GRAVITY
    GRAVITY_SCALE = 1.0 / (TIME_SLOWDOWN ** 2)
    UNIFIED_GRAVITY = WORLD_GRAVITY_G * GRAVITY_SCALE
    PROJECTILE_GRAVITY = UNIFIED_GRAVITY
    SCRIPT_VERSION = "catch_falling_object_with_box_easy_v3_stable_capture"
    COLLECTION_VIDEO_FPS = EVAL_VIDEO_FPS
    RELEASE_TARGET_X_BAND = (-0.05, 0.05)
    RELEASE_DIST_MAX = 0.28
    PROJECTILE_START_X_BAND = (-0.14, 0.14)
    PROJECTILE_UPWARD_SPEED_Z_MIN = _BASE_PROJECTILE_UPWARD_SPEED_Z_MIN / TIME_SLOWDOWN
    PROJECTILE_UPWARD_SPEED_Z_MAX = _BASE_PROJECTILE_UPWARD_SPEED_Z_MAX / TIME_SLOWDOWN
    PROJECTILE_HORIZONTAL_SPEED_MIN = _BASE_PROJECTILE_HORIZONTAL_SPEED_MIN / TIME_SLOWDOWN
    PROJECTILE_HORIZONTAL_SPEED_MAX = _BASE_PROJECTILE_HORIZONTAL_SPEED_MAX / TIME_SLOWDOWN
    PROJECTILE_SPEED_SCALE_MIN = 0.9
    PROJECTILE_SPEED_SCALE_MAX = 1.1
    PROJECTILE_PITCH_JITTER_DEG = 6.0
    PROJECTILE_OBSERVE_WAIT = 0.06
    OBJECT_IN_BOX_WAIT_TIMEOUT = _BASE_OBJECT_IN_BOX_WAIT_TIMEOUT * TIME_SLOWDOWN
    POST_CATCH_WAIT = _BASE_POST_CATCH_WAIT * TIME_SLOWDOWN
    READY_POSE_STEP_MAX = 0.06
    READY_POSE_MAX_STEPS = 12
    BOX_TRACK_STEP_MAX = 0.07
    BOX_TRACK_MAX_STEPS = 10
    BOX_TRACK_LARGE_MOVE_X = 0.05
    EVAL_SUCCESS_MIN_REALTIME_SECONDS = (
        EVAL_SUCCESS_MIN_REALTIME_SECONDS * TIME_SLOWDOWN
    )
    EVAL_FAIL_MAX_REALTIME_SECONDS = (
        EVAL_FAIL_MAX_REALTIME_SECONDS * TIME_SLOWDOWN
    )
    EVAL_RESULT_TIMEOUT_PAD_SECONDS = (
        EVAL_RESULT_TIMEOUT_PAD_SECONDS * TIME_SLOWDOWN
    )
    def _inject_visual_obs_camera_config(self, kwargs):
        self.visual_obs_camera_name = self._get_visual_obs_camera_name()
        self.visual_obs_camera_enabled = False
        self.visual_obs_camera_info = None
        if not kwargs.get("eval_mode", False):
            return
        self._new_inject_visual_obs_camera_config(kwargs)
    def setup_demo(self, **kwargs):
        self._new_setup_demo(**kwargs)
        self.stable_collection_capture_enabled = False
        self.stable_collection_time_accumulator = 0.0
        self.stable_collection_next_capture_time = 0.0
        self.stable_collection_frame_count = 0
        self.stable_collection_last_capture_scene_step = None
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
        self.stable_collection_last_capture_scene_step = int(getattr(self, "scene_step_count", 0))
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
        fps = float(max(getattr(self, "COLLECTION_VIDEO_FPS", getattr(self, "EVAL_VIDEO_FPS", 30)), 1))
        self.stable_collection_next_capture_time = 1.0 / fps
        debug = self.info.setdefault("debug", {})
        debug["stable_collection_capture_enabled"] = True
        debug["stable_collection_video_fps"] = float(fps)
        self._write_stable_collection_frame()
        return True
    def _stop_stable_collection_capture(self):
        was_enabled = bool(getattr(self, "stable_collection_capture_enabled", False))
        if was_enabled and getattr(self, "stable_collection_last_capture_scene_step", None) != int(getattr(self, "scene_step_count", 0)):
            self._write_stable_collection_frame()
        self.stable_collection_capture_enabled = False
        self.info.setdefault("debug", {})["stable_collection_capture_stopped"] = bool(was_enabled)
        return was_enabled
    def _maybe_capture_stable_collection_frame_on_scene_step(self):
        if not self._stable_collection_capture_active():
            return False
        fps = float(max(getattr(self, "COLLECTION_VIDEO_FPS", getattr(self, "EVAL_VIDEO_FPS", 30)), 1))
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
    def _take_picture(self):
        if self._stable_collection_capture_active():
            return
        Base_Task._take_picture(self)

    del _BASE_PROJECTILE_GRAVITY
    del _BASE_INTER_DROP_WAIT
    del _BASE_PROJECTILE_UPWARD_SPEED_Z_MIN
    del _BASE_PROJECTILE_UPWARD_SPEED_Z_MAX
    del _BASE_PROJECTILE_HORIZONTAL_SPEED_MIN
    del _BASE_PROJECTILE_HORIZONTAL_SPEED_MAX
    del _BASE_OBJECT_IN_BOX_WAIT_TIMEOUT
    del _BASE_POST_CATCH_WAIT

    SCRIPT_VERSION = "catch_falling_object_with_box_extra_easy_v1_continuous_tracking"
    EVAL_SUCCESS_CONTINUE_SECONDS = 2.0
    TRACK_REOBSERVE_WAIT = 0.03
    TRACK_TARGET_EMA_ALPHA = 0.45
    TRACK_USE_PRIVILEGED_BOOTSTRAP = True
    TRACK_FD_MIN_SCENE_STEPS = 2
    TRACK_MAX_LOST_UPDATES = 4
    TERMINAL_TRACKING_SECONDS = 1.0
    def _ensure_tracking_debug_lists(self):
        debug = self.info.setdefault("debug", {})
        debug["expert_tracking_mode"] = "continuous_closed_loop_fd"
        for key in (
            "tracking_iteration_count_list",
            "tracking_move_count_list",
            "tracking_exit_reason_list",
            "tracking_velocity_source_first_list",
            "tracking_velocity_source_history",
            "tracking_predicted_target_xy_history",
            "tracking_box_xy_before_move_history",
            "tracking_box_xy_after_move_history",
            "tracking_box_target_error_history",
            "tracking_release_to_entry_scene_steps_list",
            "tracking_release_to_entry_seconds_list",
            "tracking_final_object_local_in_box_list",
            "tracking_observed_pose_history",
            "tracking_observed_velocity_history",
            "tracking_time_to_catch_history",
        ):
            debug.setdefault(key, [])
        debug["terminal_tracking_seconds"] = float(self.TERMINAL_TRACKING_SECONDS)
        return debug
    def _predict_projectile_target_xy_from_state(self, obs_pose, obs_vel):
        obs_pose = np.asarray(obs_pose, dtype=np.float64)
        obs_vel = np.asarray(obs_vel, dtype=np.float64)
        time_to_catch = self._solve_projectile_time_to_height(obs_pose[2], obs_vel[2], self.box_catch_height)
        if time_to_catch is None:
            return None, None
        target_xy = obs_pose[:2] + obs_vel[:2] * float(time_to_catch)
        horizontal_vel = np.asarray(obs_vel[:2], dtype=np.float64)
        horizontal_speed = float(np.linalg.norm(horizontal_vel))
        if horizontal_speed > 1e-6:
            target_xy = target_xy + self.CATCH_TARGET_BACKOFF * (horizontal_vel / horizontal_speed)
        return np.asarray(target_xy, dtype=np.float64), float(time_to_catch)
    def _estimate_tracking_velocity(self, actor, obs_pose, prev_obs_pose, prev_scene_step, bootstrap_allowed):
        obs_pose = np.asarray(obs_pose, dtype=np.float64)
        current_scene_step = int(getattr(self, "scene_step_count", 0))
        if prev_obs_pose is not None and prev_scene_step is not None:
            scene_step_delta = int(current_scene_step - int(prev_scene_step))
            if scene_step_delta >= int(self.TRACK_FD_MIN_SCENE_STEPS):
                dt = float(scene_step_delta * float(getattr(self, "scene_timestep", 1 / 250)))
                if dt > 1e-6:
                    fd_vel = (obs_pose - np.asarray(prev_obs_pose, dtype=np.float64)) / dt
                    if np.all(np.isfinite(fd_vel)):
                        return np.asarray(fd_vel, dtype=np.float64), "finite_difference"

        actor_vel = self._get_actor_linear_velocity(actor)
        if actor_vel is None:
            return None, None
        actor_vel = np.asarray(actor_vel, dtype=np.float64)
        if not np.all(np.isfinite(actor_vel)):
            return None, None
        if bootstrap_allowed and bool(self.TRACK_USE_PRIVILEGED_BOOTSTRAP):
            return actor_vel, "actor_bootstrap"
        return actor_vel, "actor_fallback"
    def _observe_projectile_tracking_state(self, actor, prev_obs_pose=None, prev_scene_step=None, bootstrap_allowed=False):
        obs_pose = np.asarray(actor.get_pose().p, dtype=np.float64)
        if not np.all(np.isfinite(obs_pose)):
            return None
        obs_vel, velocity_source = self._estimate_tracking_velocity(
            actor,
            obs_pose=obs_pose,
            prev_obs_pose=prev_obs_pose,
            prev_scene_step=prev_scene_step,
            bootstrap_allowed=bootstrap_allowed,
        )
        if obs_vel is None:
            return {
                "obs_pose": obs_pose,
                "obs_vel": None,
                "target_xy": None,
                "time_to_catch": None,
                "velocity_source": None,
                "scene_step": int(getattr(self, "scene_step_count", 0)),
            }
        target_xy, time_to_catch = self._predict_projectile_target_xy_from_state(obs_pose, obs_vel)
        return {
            "obs_pose": obs_pose,
            "obs_vel": np.asarray(obs_vel, dtype=np.float64),
            "target_xy": None if target_xy is None else np.asarray(target_xy, dtype=np.float64),
            "time_to_catch": None if time_to_catch is None else float(time_to_catch),
            "velocity_source": velocity_source,
            "scene_step": int(getattr(self, "scene_step_count", 0)),
        }
    def _move_box_center_one_tracking_step(self, target_xy):
        target_xy = np.asarray(target_xy, dtype=np.float64)
        current_box_xy = self._current_box_center_xy()
        delta_xy = target_xy - current_box_xy
        err = float(np.linalg.norm(delta_xy))
        self.catch_move_error = err
        if err <= self.BOX_TRACK_TOL:
            return True
        step_xy = delta_xy.copy()
        step_norm = float(np.linalg.norm(step_xy))
        if step_norm > self.BOX_TRACK_STEP_MAX:
            step_xy *= self.BOX_TRACK_STEP_MAX / step_norm
        ee_pose = self._current_ee_pose()
        target_pose = ee_pose.copy()
        target_pose[0] += float(step_xy[0])
        target_pose[1] += float(step_xy[1])
        target_pose[2] = max(float(target_pose[2]), float(self.box_catch_height))
        return self._checked_move("track_box_center_failed", self.move_to_pose(self.active_arm_tag, target_pose))
    def _append_tracking_debug_record(
        self,
        *,
        actor,
        iteration_count,
        move_count,
        exit_reason,
        velocity_source_first,
        velocity_source_history,
        predicted_target_xy_history,
        box_xy_before_move_history,
        box_xy_after_move_history,
        box_target_error_history,
        observed_pose_history,
        observed_velocity_history,
        time_to_catch_history,
        release_scene_step,
        entry_scene_step,
    ):
        debug = self._ensure_tracking_debug_lists()
        debug["tracking_iteration_count_list"].append(int(iteration_count))
        debug["tracking_move_count_list"].append(int(move_count))
        debug["tracking_exit_reason_list"].append(str(exit_reason))
        debug["tracking_velocity_source_first_list"].append(velocity_source_first)
        debug["tracking_velocity_source_history"].append(list(velocity_source_history))
        debug["tracking_predicted_target_xy_history"].append(list(predicted_target_xy_history))
        debug["tracking_box_xy_before_move_history"].append(list(box_xy_before_move_history))
        debug["tracking_box_xy_after_move_history"].append(list(box_xy_after_move_history))
        debug["tracking_box_target_error_history"].append(list(box_target_error_history))
        debug["tracking_observed_pose_history"].append(list(observed_pose_history))
        debug["tracking_observed_velocity_history"].append(list(observed_velocity_history))
        debug["tracking_time_to_catch_history"].append(list(time_to_catch_history))
        if entry_scene_step is None:
            debug["tracking_release_to_entry_scene_steps_list"].append(None)
            debug["tracking_release_to_entry_seconds_list"].append(None)
        else:
            elapsed_scene_steps = int(max(0, int(entry_scene_step) - int(release_scene_step)))
            debug["tracking_release_to_entry_scene_steps_list"].append(elapsed_scene_steps)
            debug["tracking_release_to_entry_seconds_list"].append(
                float(elapsed_scene_steps * float(getattr(self, "scene_timestep", 1 / 250)))
            )
        debug["tracking_final_object_local_in_box_list"].append(
            [float(x) for x in self._get_object_local_in_box(actor)[:3]]
        )
    def _track_object_until_box_entry(self, actor, object_idx, release_scene_step):
        delay = self._terminal_tracking_start_delay(object_idx)
        if delay > 0.0:
            self.info.setdefault("debug", {}).setdefault("terminal_tracking_delay_list", []).append(float(delay))
            if not self._wait_checked(delay, f"terminal_tracking_delay_{object_idx}_failed"):
                return False
            self._trace_play_once("terminal_tracking_delay_done", object_idx=object_idx, delay=delay)

        if not self._wait_checked(self.PROJECTILE_OBSERVE_WAIT, f"observe_projectile_{object_idx}_failed"):
            return False
        self._trace_play_once("observe_projectile_done", object_idx=object_idx)

        self._ensure_tracking_debug_lists()
        velocity_source_history = []
        predicted_target_xy_history = []
        box_xy_before_move_history = []
        box_xy_after_move_history = []
        box_target_error_history = []
        observed_pose_history = []
        observed_velocity_history = []
        time_to_catch_history = []

        smoothed_target_xy = None
        prev_obs_pose = None
        prev_scene_step = None
        bootstrap_allowed = True
        lost_updates = 0
        iteration_count = 0
        move_count = 0
        velocity_source_first = None
        entry_scene_step = None
        exit_reason = "timeout_before_entry"
        recorded_first_observation = False
        max_track_scene_steps = self._seconds_to_scene_steps(self.OBJECT_IN_BOX_WAIT_TIMEOUT)

        while True:
            current_scene_step = int(getattr(self, "scene_step_count", 0))
            if current_scene_step - int(release_scene_step) > int(max_track_scene_steps):
                exit_reason = "timeout_before_entry"
                self._append_tracking_debug_record(
                    actor=actor,
                    iteration_count=iteration_count,
                    move_count=move_count,
                    exit_reason=exit_reason,
                    velocity_source_first=velocity_source_first,
                    velocity_source_history=velocity_source_history,
                    predicted_target_xy_history=predicted_target_xy_history,
                    box_xy_before_move_history=box_xy_before_move_history,
                    box_xy_after_move_history=box_xy_after_move_history,
                    box_target_error_history=box_target_error_history,
                    observed_pose_history=observed_pose_history,
                    observed_velocity_history=observed_velocity_history,
                    time_to_catch_history=time_to_catch_history,
                    release_scene_step=release_scene_step,
                    entry_scene_step=entry_scene_step,
                )
                return self._fail(f"object_{object_idx}_not_in_box_before_timeout")

            if self._is_specific_object_in_box(actor, debug_key=f"object_{object_idx}_local_in_box"):
                entry_scene_step = int(getattr(self, "scene_step_count", 0))
                exit_reason = "entered_box"
                settle_ok = self._wait_until_object_reaches_box_bottom(actor, object_idx)
                self._append_tracking_debug_record(
                    actor=actor,
                    iteration_count=iteration_count,
                    move_count=move_count,
                    exit_reason=exit_reason,
                    velocity_source_first=velocity_source_first,
                    velocity_source_history=velocity_source_history,
                    predicted_target_xy_history=predicted_target_xy_history,
                    box_xy_before_move_history=box_xy_before_move_history,
                    box_xy_after_move_history=box_xy_after_move_history,
                    box_target_error_history=box_target_error_history,
                    observed_pose_history=observed_pose_history,
                    observed_velocity_history=observed_velocity_history,
                    time_to_catch_history=time_to_catch_history,
                    release_scene_step=release_scene_step,
                    entry_scene_step=entry_scene_step,
                )
                return settle_ok

            if not self._box_still_held():
                exit_reason = "box_not_held"
                self._append_tracking_debug_record(
                    actor=actor,
                    iteration_count=iteration_count,
                    move_count=move_count,
                    exit_reason=exit_reason,
                    velocity_source_first=velocity_source_first,
                    velocity_source_history=velocity_source_history,
                    predicted_target_xy_history=predicted_target_xy_history,
                    box_xy_before_move_history=box_xy_before_move_history,
                    box_xy_after_move_history=box_xy_after_move_history,
                    box_target_error_history=box_target_error_history,
                    observed_pose_history=observed_pose_history,
                    observed_velocity_history=observed_velocity_history,
                    time_to_catch_history=time_to_catch_history,
                    release_scene_step=release_scene_step,
                    entry_scene_step=entry_scene_step,
                )
                return self._fail(f"box_dropped_during_tracking_{object_idx}")

            track_state = self._observe_projectile_tracking_state(
                actor,
                prev_obs_pose=prev_obs_pose,
                prev_scene_step=prev_scene_step,
                bootstrap_allowed=bootstrap_allowed,
            )
            iteration_count += 1
            bootstrap_allowed = False

            obs_pose = None if track_state is None else track_state.get("obs_pose")
            obs_vel = None if track_state is None else track_state.get("obs_vel")
            target_xy = None if track_state is None else track_state.get("target_xy")
            time_to_catch = None if track_state is None else track_state.get("time_to_catch")
            velocity_source = None if track_state is None else track_state.get("velocity_source")
            state_scene_step = int(getattr(self, "scene_step_count", 0)) if track_state is None else int(track_state["scene_step"])

            observed_pose_history.append(None if obs_pose is None else [float(x) for x in obs_pose])
            observed_velocity_history.append(None if obs_vel is None else [float(x) for x in obs_vel])
            time_to_catch_history.append(None if time_to_catch is None else float(time_to_catch))
            velocity_source_history.append(velocity_source)

            if obs_pose is not None:
                prev_obs_pose = np.asarray(obs_pose, dtype=np.float64)
                prev_scene_step = int(state_scene_step)

            if target_xy is None:
                predicted_target_xy_history.append(None)
                current_box_xy = self._current_box_center_xy()
                box_xy_before_move_history.append([float(x) for x in current_box_xy])
                box_xy_after_move_history.append([float(x) for x in current_box_xy])
                box_target_error_history.append(None)
                lost_updates += 1
                if lost_updates > int(self.TRACK_MAX_LOST_UPDATES):
                    exit_reason = "tracking_lost"
                    self._append_tracking_debug_record(
                        actor=actor,
                        iteration_count=iteration_count,
                        move_count=move_count,
                        exit_reason=exit_reason,
                        velocity_source_first=velocity_source_first,
                        velocity_source_history=velocity_source_history,
                        predicted_target_xy_history=predicted_target_xy_history,
                        box_xy_before_move_history=box_xy_before_move_history,
                        box_xy_after_move_history=box_xy_after_move_history,
                        box_target_error_history=box_target_error_history,
                        observed_pose_history=observed_pose_history,
                        observed_velocity_history=observed_velocity_history,
                        time_to_catch_history=time_to_catch_history,
                        release_scene_step=release_scene_step,
                        entry_scene_step=entry_scene_step,
                    )
                    return self._fail(f"track_projectile_{object_idx}_lost")
                if not self._wait_checked(self.TRACK_REOBSERVE_WAIT, f"track_reobserve_{object_idx}_failed"):
                    return False
                continue

            lost_updates = 0
            target_xy = np.asarray(target_xy, dtype=np.float64)
            if smoothed_target_xy is None:
                smoothed_target_xy = target_xy.copy()
            else:
                alpha = float(self.TRACK_TARGET_EMA_ALPHA)
                smoothed_target_xy = alpha * target_xy + (1.0 - alpha) * smoothed_target_xy
            self.release_target_xy = np.asarray(smoothed_target_xy, dtype=np.float64)
            self.release_time_to_catch = None if time_to_catch is None else float(time_to_catch)

            if velocity_source_first is None:
                velocity_source_first = velocity_source
            if not recorded_first_observation and obs_pose is not None and obs_vel is not None:
                debug = self.info.setdefault("debug", {})
                debug.setdefault("observed_pose_list", []).append([float(x) for x in obs_pose])
                debug.setdefault("observed_velocity_list", []).append([float(x) for x in obs_vel])
                debug.setdefault("observed_target_xy_list", []).append([float(x) for x in self.release_target_xy])
                recorded_first_observation = True

            current_box_xy = self._current_box_center_xy()
            box_error = float(np.linalg.norm(self.release_target_xy - current_box_xy))
            self.catch_move_error = box_error
            predicted_target_xy_history.append([float(x) for x in self.release_target_xy])
            box_xy_before_move_history.append([float(x) for x in current_box_xy])
            box_target_error_history.append(float(box_error))

            if box_error > self.BOX_TRACK_TOL:
                if not self._move_box_center_one_tracking_step(self.release_target_xy):
                    return False
                move_count += 1
                self._trace_play_once(
                    "move_box_center_tracking_step_done",
                    object_idx=object_idx,
                    catch_move_error=self.catch_move_error,
                    tracking_move_count=move_count,
                )
                box_xy_after_move_history.append([float(x) for x in self._current_box_center_xy()])
            else:
                box_xy_after_move_history.append([float(x) for x in current_box_xy])
                if not self._wait_checked(self.TRACK_REOBSERVE_WAIT, f"track_reobserve_{object_idx}_failed"):
                    return False
    def _terminal_tracking_start_delay(self, object_idx):
        if object_idx >= len(getattr(self, "preplanned_releases", [])):
            return 0.0
        time_to_catch = float(self.preplanned_releases[object_idx].get("time_to_catch", 0.0))
        final_tracking_seconds = float(self.TERMINAL_TRACKING_SECONDS)
        observe_wait = float(self.PROJECTILE_OBSERVE_WAIT)
        return float(max(0.0, time_to_catch - final_tracking_seconds - observe_wait))
    def _play_once_continuous_tracking(self):
        self.plan_success = True
        self.success_check_enabled = False
        self.active_arm_tag = self.ACTIVE_ARM_TAG
        self.fixed_release_armed = False
        self.scripted_release_triggered = False
        self.scripted_release_object_idx = 0
        self.scripted_action_step_count = 0
        self.released_object_indices = set()
        self.scripted_play_once_active = bool(self.eval_mode)

        try:
            self.info["info"] = {
                "{A}": f"{self.BOX_MODEL_NAME}/base{self.BOX_MODEL_ID}",
                "{B}": ", ".join([f"{name}/base{model_id}" for name, model_id in self.falling_object_assets]),
                "{a}": str(self.active_arm_tag),
            }
            self.info["script_version"] = self.SCRIPT_VERSION

            debug = self.info.setdefault("debug", {})
            debug["pcd_crop_enabled"] = True
            debug["world_gravity_g"] = float(self.WORLD_GRAVITY_G)
            debug["gravity_scale"] = float(self.GRAVITY_SCALE)
            debug["projectile_gravity"] = float(self.PROJECTILE_GRAVITY)
            debug["unified_gravity"] = float(self.UNIFIED_GRAVITY)
            debug["scene_gravity_override"] = list(self.scene_gravity_override)
            debug["scene_gravity_override_applied"] = bool(self.scene_gravity_override_applied)
            debug["preplanned_base_xy"] = [float(x) for x in np.asarray(self.preplanned_base_xy, dtype=np.float64)]
            debug["preplanned_box_catch_height"] = float(self.preplanned_box_catch_height)
            debug.update(dict(self.launch_sampling_debug))
            debug["preplanned_release_pose_list"] = [
                [float(x) for x in plan["pose"].p] for plan in self.preplanned_releases
            ]
            debug["preplanned_release_target_xy_list"] = [
                [float(x) for x in plan["target_xy"]] for plan in self.preplanned_releases
            ]
            debug["preplanned_release_velocity_list"] = [
                [float(x) for x in plan["velocity"]] for plan in self.preplanned_releases
            ]
            debug["preplanned_release_time_to_catch_list"] = [
                float(plan["time_to_catch"]) for plan in self.preplanned_releases
            ]
            debug["release_delay_seconds"] = float(self.SCRIPTED_RELEASE_DELAY_SECONDS)
            debug["release_inter_delay_seconds"] = float(self.SCRIPTED_INTER_RELEASE_DELAY_SECONDS)
            debug["scene_timestep"] = float(self.scene_timestep)
            debug["track_reobserve_wait"] = float(self.TRACK_REOBSERVE_WAIT)
            debug["track_target_ema_alpha"] = float(self.TRACK_TARGET_EMA_ALPHA)
            debug["track_fd_min_scene_steps"] = int(self.TRACK_FD_MIN_SCENE_STEPS)
            debug["track_max_lost_updates"] = int(self.TRACK_MAX_LOST_UPDATES)
            debug["track_use_privileged_bootstrap"] = bool(self.TRACK_USE_PRIVILEGED_BOOTSTRAP)
            self._ensure_tracking_debug_lists()

            self.release_pose_list = []
            self.release_target_xy_list = []
            self.release_velocity_list = []
            self.release_time_to_catch_list = []
            self.catch_move_errors = []

            if not self._checked_move(
                "grasp_box_failed",
                self.grasp_actor(
                    self.box,
                    arm_tag=self.active_arm_tag,
                    pre_grasp_dis=self.BOX_GRASP_PRE_DIS,
                    contact_point_id=self._get_box_grasp_contact_id(self.active_arm_tag),
                ),
            ):
                return self.info
            self._trace_play_once("grasp_box_done")

            self._maybe_trigger_scripted_release()
            self._trace_play_once("post_grasp_release_check")

            if not self._checked_move(
                "lift_box_failed",
                self.move_by_displacement(self.active_arm_tag, z=self.BOX_LIFT_HEIGHT, move_axis="world"),
            ):
                return self.info
            self._trace_play_once("lift_box_done")

            self._maybe_trigger_scripted_release()
            self._trace_play_once("post_lift_release_check")

            if not self._ensure_box_height():
                return self.info
            self._trace_play_once("ensure_box_height_done")

            self._maybe_trigger_scripted_release()
            self._trace_play_once("post_height_release_check")

            if not self._box_still_held():
                self._fail("box_not_held_after_lift")
                return self.info
            self._trace_play_once("box_still_held_after_lift")

            if not self._move_box_to_ready_pose():
                return self.info
            self._trace_play_once("move_box_to_ready_pose_done", ready_pose_xy=self.ready_pose_xy)

            self._maybe_trigger_scripted_release()
            self._trace_play_once("post_ready_release_check")

            self.box_catch_height = self._get_box_catch_plane_z()
            debug["box_catch_height"] = self.box_catch_height
            debug["box_opening_z"] = float(self._get_box_catch_plane_z())
            if self.ready_pose_xy is not None:
                debug["ready_pose_xy"] = [float(x) for x in self.ready_pose_xy]

            self._arm_scripted_release_clock()
            self._trace_play_once("arm_scripted_release_clock")

            for object_idx, falling_object in enumerate(self.falling_objects):
                self._trace_play_once("object_loop_begin", object_idx=object_idx)
                if not self._wait_until_scripted_release(object_idx):
                    return self.info
                self._trace_play_once("wait_until_scripted_release_done", object_idx=object_idx)
                release_scene_step = int(getattr(self, "scene_step_count", 0))

                if not self._track_object_until_box_entry(falling_object, object_idx, release_scene_step=release_scene_step):
                    return self.info
                self._trace_play_once("track_object_until_box_entry_done", object_idx=object_idx)

                self.catch_move_errors.append(None if self.catch_move_error is None else float(self.catch_move_error))
                if not self._box_still_held():
                    self._fail(f"box_dropped_before_object_{object_idx}_settled")
                    return self.info
                self._trace_play_once("box_still_held_after_object", object_idx=object_idx)

                if object_idx + 1 < len(self.falling_objects):
                    if not self._wait_checked(self.INTER_DROP_WAIT, f"inter_drop_wait_{object_idx}_failed"):
                        return self.info
                    self._trace_play_once("inter_drop_wait_done", object_idx=object_idx)

            if not self._wait_checked(self.POST_CATCH_WAIT, "post_catch_wait_failed"):
                return self.info
            self._trace_play_once("post_catch_wait_done")

            if not self._box_still_held():
                self._fail("box_dropped_before_finish")
                return self.info
            self._trace_play_once("box_still_held_before_finish")

            debug["catch_move_error_list"] = self.catch_move_errors
            self.success_check_enabled = True
            self._trace_play_once("play_once_done", success_check_enabled=self.success_check_enabled)
            return self.info
        finally:
            self.scripted_play_once_active = False
    def play_once(self):
        if not self.save_data or self.eval_mode:
            return self._play_once_continuous_tracking()

        self._start_stable_collection_capture()
        original_scene_step = self.scene.step

        def stable_collection_wrapped_scene_step(*args, **kwargs):
            result = original_scene_step(*args, **kwargs)
            self._maybe_capture_stable_collection_frame_on_scene_step()
            return result

        self.scene.step = stable_collection_wrapped_scene_step
        try:
            return self._play_once_continuous_tracking()
        finally:
            self.scene.step = original_scene_step
            self._stop_stable_collection_capture()
