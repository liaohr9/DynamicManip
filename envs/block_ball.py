import os

import numpy as np
import sapien.core as sapien
import transforms3d as t3d

from envs._base_task import Base_Task
from envs.utils import save_pkl
from envs.utils.action import Action, ArmTag
from envs.utils.actor_utils import Actor
from envs.utils.create_actor import create_actor, create_box, create_sphere


class block_ball(Base_Task):
    """Right-arm toy-hand interception task for a ball launched from the left side of the table."""

    SCRIPT_VERSION = "blocking_ball_toy_hand_fixed_fps_v1"
    COLLECTION_VIDEO_FPS = 30
    EVAL_VIDEO_FPS = 30
    EVAL_POST_RESULT_EXTRA_FRAMES = 12

    BALL_RADIUS = 0.02
    BALL_MASS = 0.05
    BALL_CLEARANCE = 0.003
    BALL_SPEED_RANGE = (0.30, 0.40)
    BALL_ANGLE_RANGE = (-np.pi / 18.0, np.pi / 18.0)
    BALL_START_X = -0.25
    BALL_START_Y_RANGE = (-0.08, 0.08)

    TOOL_INITIAL_POS = np.array([0.30, 0.0, 0.145], dtype=np.float64)
    TOOL_INITIAL_Q = [0.707, 0.0, 0.707, 0.0]
    TOOL_SCALE = [0.15, 0.15, 0.15]
    TOOL_MASS = 0.01
    TOOL_LIFT_Z = 0.08
    TOOL_GRASP_CONTACT_POINT_ID = 2
    TOOL_GRASP_PRE_DIS = 0.06
    TOOL_GRASP_TARGET_DIS = 0.01

    SUPPORT_OFFSET_X = 0.02
    SUPPORT_HALF_SIZE = [0.01, 0.03, 0.05]

    INTERCEPT_X = 0.12
    INTERCEPT_Y_RANGE = (-0.12, 0.12)
    TARGET_AREA = {
        "x_min": 0.18,
        "x_max": 0.30,
        "y_min": -0.16,
        "y_max": 0.16,
    }
    BALL_WORKSPACE = {
        "x_min": -0.55,
        "x_max": 0.45,
        "y_min": -0.35,
        "y_max": 0.35,
    }
    MONITOR_DURATION = 6.0
    REVERSE_VELOCITY_X = -0.015
    STOP_SPEED_RATIO = 0.25
    BALL_RELEASE_DELAY_SECONDS = 0.1
    HEAD_CAMERA_POSITION = [-0.032, -0.55, 1.50]
    HEAD_CAMERA_FORWARD = [0.0, 0.6,-0.65]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def _apply_task_head_camera_override(self, kwags):
        position = self.HEAD_CAMERA_POSITION
        forward = self.HEAD_CAMERA_FORWARD
        if position is None and forward is None:
            return None

        applied = {}
        if position is not None:
            applied["position"] = [float(v) for v in position]
        if forward is not None:
            applied["forward"] = [float(v) for v in forward]

        for cfg_name in ("left_embodiment_config", "right_embodiment_config"):
            embodiment_config = kwags.get(cfg_name)
            if embodiment_config is None:
                continue
            for camera_info in embodiment_config.get("static_camera_list", []):
                if camera_info.get("name") != "head_camera":
                    continue
                for key, value in applied.items():
                    camera_info[key] = list(value)
                break
        return applied

    def _seconds_to_scene_steps(self, duration_seconds):
        duration_seconds = float(max(0.0, duration_seconds))
        ts = float(max(getattr(self, "scene_timestep", 1 / 250), 1e-6))
        return int(max(0, round(duration_seconds / ts)))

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

    def _wrap_scene_step(self):
        try:
            original_step = self.scene.step

            def counted_step(*args, **kwargs):
                result = original_step(*args, **kwargs)
                self.scene_step_count += 1
                self._advance_runtime_on_scene_step()
                self._maybe_capture_stable_collection_frame_on_scene_step()
                return result

            self._original_scene_step = original_step
            self.scene.step = counted_step
            self.scene_step_counter_enabled = True
        except Exception:
            self._original_scene_step = None
            self.scene_step_counter_enabled = False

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

    def take_action(self, action, action_type="qpos"):
        if self.take_action_cnt == self.step_lim:
            return
        if self.eval_mode and getattr(self, "eval_dense_video_capture_enabled", False):
            self._capture_dense_eval_video_action_boundary_frame()
            original_eval_video_path = self.eval_video_path
            self.eval_video_path = None
            try:
                return super().take_action(action, action_type)
            finally:
                self.eval_video_path = original_eval_video_path
        return super().take_action(action, action_type)

    def _fail(self, stage):
        self.plan_success = False
        self.failure_reason = stage
        self.info["stage"] = str(stage)
        debug = self.info.setdefault("debug", {})
        debug["stage"] = str(stage)
        self._trace_play_once(f"fail:{stage}")
        return False

    def _advance_action_step(self, reason):
        self.action_step_count = int(self.action_step_count) + 1
        debug = self.info.setdefault("debug", {})
        debug["action_step"] = int(self.action_step_count)
        debug["action_step_reason"] = str(reason)

    def _checked_move(self, stage, actions_by_arm1, actions_by_arm2=None):
        if actions_by_arm1 is None:
            return self._fail(stage)
        try:
            result = self.move(actions_by_arm1, actions_by_arm2)
        except Exception:
            result = False
        if not result or not self.plan_success:
            return self._fail(stage)
        self._advance_action_step(f"move:{stage}")
        return True

    def _wait_checked(self, duration, stage):
        result = self.wait(duration)
        if not result:
            return self._fail(stage)
        if float(duration) > 0.0:
            self._advance_action_step(f"wait:{stage}")
        return True

    def _trace_play_once(self, detail, **kwargs):
        debug = self.info.setdefault("debug", {})
        trace_log = debug.setdefault("trace_log", [])
        entry = {
            "detail": detail,
            "scene_step": int(getattr(self, "scene_step_count", 0)),
            "action_step": int(getattr(self, "action_step_count", 0)),
        }
        entry.update({k: v for k, v in kwargs.items() if isinstance(v, (int, float, str, bool, list))})
        trace_log.append(entry)

    def setup_demo(self, is_test=False, **kwags):
        del is_test
        self.plan_success = True
        self.active_arm_tag = ArmTag("right")
        self.grasp_success = False
        self.ball_emitted = False
        self.ball_contact_with_tool = False
        self.intercept_success = False
        self.ball_in_target = False
        self.ball_crossed_fail_line = False
        self.failure_reason = ""
        self.ball_initial_velocity = np.zeros(3, dtype=np.float64)
        self.ball_launch_pose = None
        self.intercept_point = None
        self.left_support = None
        self.right_support = None
        self.no_friction_material = None
        self.scene_step_count = 0
        self.scene_step_counter_enabled = False
        self.scene_timestep = float(kwags.get("timestep", 1 / 250))
        self.action_step_count = 0
        self.ball_release_armed = False
        self.ball_release_triggered = False
        self.release_clock_start_scene_step = 0
        self.release_delay_steps = 0
        self.info = {}
        self.head_camera_override = self._apply_task_head_camera_override(kwags)

        self.stable_collection_capture_enabled = False
        self.stable_collection_time_accumulator = 0.0
        self.stable_collection_next_capture_time = 0.0
        self.stable_collection_frame_count = 0
        self.stable_collection_last_capture_scene_step = None
        self.stable_collection_capture_step_deltas = []

        self.eval_dense_video_capture_enabled = False
        self.eval_dense_video_time_accumulator = 0.0
        self.eval_dense_video_next_capture_time = 0.0
        self.eval_dense_video_frame_count = 0
        self.eval_dense_video_last_capture_scene_step = None
        self.eval_dense_video_capture_step_deltas = []
        self.eval_post_result_hold_frames_remaining = 0
        self.eval_terminal_state = "pending"
        self.eval_video_result_tag = None
        self.eval_done = False
        self.eval_success = False

        super()._init_task_env_(**kwags)

        getter = getattr(self.scene, "get_timestep", None)
        if callable(getter):
            try:
                self.scene_timestep = float(getter())
            except Exception:
                pass
        self._wrap_scene_step()

        self.info["script_version"] = self.SCRIPT_VERSION
        self.info.setdefault("debug", {})["scene_timestep"] = float(self.scene_timestep)
        self.info.setdefault("debug", {})["scene_step_counter_enabled"] = bool(self.scene_step_counter_enabled)
        self.info.setdefault("debug", {})["head_camera_override"] = (
            None
            if self.head_camera_override is None
            else {key: list(value) for key, value in self.head_camera_override.items()}
        )

    def _table_surface_z(self):
        return float(self.table.get_pose().p[2])

    def _table_pose(self, xyz, quat=None):
        pos = np.asarray(xyz, dtype=np.float64).copy()
        pos[2] += self._table_surface_z()
        return sapien.Pose(pos.tolist(), [1.0, 0.0, 0.0, 0.0] if quat is None else quat)

    def _ball_center_z(self):
        return self._table_surface_z() + self.BALL_RADIUS + self.BALL_CLEARANCE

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
            try:
                dynamic_comp.set_linear_velocity(np.zeros(3, dtype=np.float64))
            except Exception:
                pass
            try:
                dynamic_comp.set_angular_velocity(np.zeros(3, dtype=np.float64))
            except Exception:
                pass

    def _set_actor_linear_velocity(self, actor, linear_velocity):
        dynamic_comp = self._get_actor_dynamic_component(actor)
        if dynamic_comp is None:
            return
        linear_velocity = np.asarray(linear_velocity, dtype=np.float64)
        try:
            dynamic_comp.set_linear_velocity(linear_velocity)
        except Exception:
            pass
        try:
            dynamic_comp.set_angular_velocity(np.zeros(3, dtype=np.float64))
        except Exception:
            pass

    def _wake_actor_dynamic_body(self, actor):
        dynamic_comp = self._get_actor_dynamic_component(actor)
        if dynamic_comp is None:
            return
        for method_name in ("wake_up", "wake"):
            method = getattr(dynamic_comp, method_name, None)
            if callable(method):
                try:
                    method()
                    return
                except Exception:
                    pass

    def _lock_ball_to_table_plane(self, actor):
        dynamic_comp = self._get_actor_dynamic_component(actor)
        if dynamic_comp is None:
            return
        lock_axes = [False, False, True, True, True, True]
        method = getattr(dynamic_comp, "set_locked_motion_axes", None)
        if callable(method):
            for payload in (lock_axes, tuple(lock_axes)):
                try:
                    method(payload)
                    return
                except Exception:
                    pass
            try:
                method(*lock_axes)
                return
            except Exception:
                pass
        for attr in ("locked_motion_axes", "lock_motion_axes"):
            if hasattr(dynamic_comp, attr):
                try:
                    setattr(dynamic_comp, attr, lock_axes)
                    return
                except Exception:
                    pass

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

    def load_actors(self):
        self.no_friction_material = self.scene.create_physical_material(
            static_friction=0.0,
            dynamic_friction=0.0,
            restitution=0.2,
        )

        tool_initial_pose = self._table_pose(self.TOOL_INITIAL_POS, self.TOOL_INITIAL_Q)
        self.toy_hand = create_actor(
            scene=self,
            pose=tool_initial_pose,
            modelname="toy_hand_2",
            scale=(np.array(self.TOOL_SCALE) / np.array([0.3, 0.3, 0.3])).tolist(),
            convex=True,
            model_id=0,
        )
        if self.toy_hand is None:
            self.failure_reason = "toy_hand_asset_missing"
            self.plan_success = False
            return
        self.toy_hand.set_mass(self.TOOL_MASS)

        support_z = 0.045
        support_y = float(self.TOOL_INITIAL_POS[1] + 0.2)
        support_x = float(self.TOOL_INITIAL_POS[0])
        self.left_support = self._build_hidden_static_box(
            self._table_pose([support_x - self.SUPPORT_OFFSET_X, support_y, support_z]),
            self.SUPPORT_HALF_SIZE,
            name="left_support",
        )
        self.right_support = self._build_hidden_static_box(
            self._table_pose([support_x + self.SUPPORT_OFFSET_X, support_y, support_z]),
            self.SUPPORT_HALF_SIZE,
            name="right_support",
        )

        ball_start_y = float(np.random.uniform(*self.BALL_START_Y_RANGE))
        ball_pose = sapien.Pose(
            [float(self.BALL_START_X), ball_start_y, self._ball_center_z()],
            [1.0, 0.0, 0.0, 0.0],
        )
        ball_entity = create_sphere(
            scene=self,
            pose=ball_pose,
            radius=self.BALL_RADIUS,
            color=[0.0, 0.0, 1.0],
            name="ball",
        )
        self.ball = Actor(ball_entity, self._ball_actor_config(), mass=self.BALL_MASS)
        self.ball_launch_pose = ball_pose.p.tolist() + ball_pose.q.tolist()
        self.target_area = dict(self.TARGET_AREA)
        self.ball_speed = float(np.random.uniform(*self.BALL_SPEED_RANGE))
        self.ball_angle = float(np.random.uniform(*self.BALL_ANGLE_RANGE))
        self._prepare_ball_physics()

        self.add_prohibit_area(self.toy_hand, padding=0.08)
        self.set_key_objects({"toy_hand": self.toy_hand, "ball": self.ball})
        self.create_soccer_penalty_areas()

    def _ball_actor_config(self):
        identity = np.eye(4, dtype=np.float64).tolist()
        return {
            "center": [0.0, 0.0, 0.0],
            "extents": [2.0 * self.BALL_RADIUS] * 3,
            "scale": [1.0, 1.0, 1.0],
            "contact_points_pose": [identity],
            "functional_matrix": [identity],
            "target_pose": [identity],
            "contact_points_group": [[0]],
            "contact_points_mask": [True],
            "transform_matrix": identity,
        }

    def _prepare_ball_physics(self):
        dynamic_comp = self._get_actor_dynamic_component(self.ball)
        if dynamic_comp is None:
            self.failure_reason = "ball_dynamic_component_missing"
            self.plan_success = False
            return

        self._lock_ball_to_table_plane(self.ball)
        self._wake_actor_dynamic_body(self.ball)
        self._set_actor_linear_velocity(self.ball, [0.0, 0.0, 0.0])

        try:
            collision_shapes = list(dynamic_comp.get_collision_shapes() or [])
        except Exception:
            collision_shapes = []
        for shape in collision_shapes:
            setter = getattr(shape, "set_physical_material", None)
            if callable(setter):
                setter(self.no_friction_material)
            elif hasattr(shape, "physical_material"):
                shape.physical_material = self.no_friction_material

    def create_soccer_penalty_areas(self):
        large_width = 0.25
        large_depth = 0.35
        large_x = 0.20
        large_missing_depth = 0.20
        small_width = 0.16
        small_depth = 0.15
        small_x = 0.26
        small_missing_depth = 0.08
        thickness = 0.0012
        z = self._table_surface_z() + thickness / 2.0 + 0.0002

        specs = [
            ("large_penalty_left", [large_x + 0.005, 0.0, z], [0.005, large_width / 2.0, thickness / 2.0], (1.0, 0.0, 0.0, 0.3)),
            (
                "large_penalty_top",
                [large_x + (large_depth - large_missing_depth) / 2.0, large_width / 2.0, z],
                [(large_depth - large_missing_depth) / 2.0, 0.005, thickness / 2.0],
                (1.0, 0.0, 0.0, 0.3),
            ),
            (
                "large_penalty_bottom",
                [large_x + (large_depth - large_missing_depth) / 2.0, -large_width / 2.0, z],
                [(large_depth - large_missing_depth) / 2.0, 0.005, thickness / 2.0],
                (1.0, 0.0, 0.0, 0.3),
            ),
            ("small_penalty_left", [small_x + 0.005, 0.0, z + 0.0001], [0.005, small_width / 2.0, thickness / 2.0], (1.0, 0.0, 0.0, 0.5)),
            (
                "small_penalty_top",
                [small_x + (small_depth - small_missing_depth) / 2.0, small_width / 2.0, z + 0.0001],
                [(small_depth - small_missing_depth) / 2.0, 0.005, thickness / 2.0],
                (1.0, 0.0, 0.0, 0.5),
            ),
            (
                "small_penalty_bottom",
                [small_x + (small_depth - small_missing_depth) / 2.0, -small_width / 2.0, z + 0.0001],
                [(small_depth - small_missing_depth) / 2.0, 0.005, thickness / 2.0],
                (1.0, 0.0, 0.0, 0.5),
            ),
        ]
        self.penalty_area_visuals = []
        for name, pos, half_size, color in specs:
            self.penalty_area_visuals.append(
                create_box(
                    scene=self,
                    pose=sapien.Pose(pos, [1.0, 0.0, 0.0, 0.0]),
                    half_size=half_size,
                    color=color,
                    name=name,
                    is_static=True,
                )
            )

    def _calculate_intercept_point(self):
        ball_pos = np.asarray(self.ball.get_pose().p, dtype=np.float64)
        vx = max(self.ball_speed * np.cos(self.ball_angle), 1e-4)
        vy = self.ball_speed * np.sin(self.ball_angle)
        time_to_intercept = (self.INTERCEPT_X - ball_pos[0]) / vx
        intercept_y = float(ball_pos[1] + vy * time_to_intercept)
        intercept_y = float(np.clip(intercept_y, *self.INTERCEPT_Y_RANGE))
        return np.array([float(self.INTERCEPT_X), intercept_y, self._ball_center_z()], dtype=np.float64)

    def _get_intercept_target_pose(self):
        if self.intercept_point is None:
            self.intercept_point = self._calculate_intercept_point()
        try:
            functional_pose = self.toy_hand.get_functional_point(0, "pose")
            quat = functional_pose.q
        except Exception:
            quat = self.toy_hand.get_pose().q
        return sapien.Pose(self.intercept_point.tolist(), quat)

    def _get_tool_functional_point_position(self):
        try:
            return np.asarray(self.toy_hand.get_functional_point(0, "pose").p, dtype=np.float64)
        except Exception:
            return np.asarray(self.toy_hand.get_pose().p, dtype=np.float64)

    def _manual_tool_grasp_pose(self, pre_grasp_dis):
        contact_matrix = self.toy_hand.get_contact_point(self.TOOL_GRASP_CONTACT_POINT_ID, "matrix")
        align_matrix = np.array(
            [[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]],
            dtype=np.float64,
        )
        grasp_matrix = contact_matrix @ align_matrix
        grasp_rot = grasp_matrix[:3, :3]
        grasp_pos = grasp_matrix[:3, 3] + grasp_rot @ np.array(
            [-0.12 - pre_grasp_dis, 0.0, 0.0],
            dtype=np.float64,
        )
        grasp_quat = t3d.quaternions.mat2quat(grasp_rot)
        return grasp_pos.tolist() + grasp_quat.tolist()

    def _build_tool_grasp_action(self, arm_tag):
        pre_grasp_pose = np.asarray(self._manual_tool_grasp_pose(self.TOOL_GRASP_PRE_DIS), dtype=np.float64)
        grasp_pose = np.asarray(self._manual_tool_grasp_pose(self.TOOL_GRASP_TARGET_DIS), dtype=np.float64)
        min_pre_z = float(self._table_surface_z() + 0.18)
        min_grasp_z = float(self._table_surface_z() + 0.12)
        pre_grasp_pose[2] = max(float(pre_grasp_pose[2]), min_pre_z)
        grasp_pose[2] = max(float(grasp_pose[2]), min_grasp_z)
        hover_pose = pre_grasp_pose.copy()
        hover_pose[2] = max(float(pre_grasp_pose[2] + 0.08), float(self._table_surface_z() + 0.24))
        debug = self.info.setdefault("debug", {})
        debug["tool_grasp_hover_pose"] = [float(v) for v in hover_pose[:3]]
        debug["tool_grasp_pre_pose"] = [float(v) for v in pre_grasp_pose[:3]]
        debug["tool_grasp_pose"] = [float(v) for v in grasp_pose[:3]]
        return arm_tag, [
            Action(arm_tag, "move", target_pose=hover_pose.tolist()),
            Action(arm_tag, "move", target_pose=pre_grasp_pose.tolist()),
            Action(arm_tag, "move", target_pose=grasp_pose.tolist(), constraint_pose=[1, 1, 1, 0, 0, 0]),
            Action(arm_tag, "close", target_gripper_pos=0.0),
        ]

    def _get_tool_functional_point_to_ee_offset(self):
        ee_pose = np.asarray(self.get_arm_pose(self.active_arm_tag), dtype=np.float64)
        functional_pos = self._get_tool_functional_point_position()
        return functional_pos - ee_pose[:3]

    def _build_intercept_arm_pose(self):
        if self.intercept_point is None:
            self.intercept_point = self._calculate_intercept_point()
        ee_pose = np.asarray(self.get_arm_pose(self.active_arm_tag), dtype=np.float64).copy()
        offset = self._get_tool_functional_point_to_ee_offset()
        ee_pose[:3] = np.asarray(self.intercept_point, dtype=np.float64) - offset
        return ee_pose.tolist()

    def _arm_ball_release_clock(self):
        self.ball_release_armed = True
        self.ball_release_triggered = False
        self.release_clock_start_scene_step = int(self.scene_step_count)
        self.release_delay_steps = self._seconds_to_scene_steps(self.BALL_RELEASE_DELAY_SECONDS)
        debug = self.info.setdefault("debug", {})
        debug["ball_release_delay_seconds"] = float(self.BALL_RELEASE_DELAY_SECONDS)
        debug["ball_release_delay_steps"] = int(self.release_delay_steps)
        debug["ball_release_clock_start_scene_step"] = int(self.release_clock_start_scene_step)

    def _ball_release_elapsed_scene_steps(self):
        return int(self.scene_step_count) - int(self.release_clock_start_scene_step)

    def _emit_ball(self):
        dynamic_comp = self._get_actor_dynamic_component(self.ball)
        if dynamic_comp is None:
            self.failure_reason = "ball_dynamic_component_missing"
            self.plan_success = False
            return False

        vx = self.ball_speed * np.cos(self.ball_angle)
        vy = self.ball_speed * np.sin(self.ball_angle)
        self.ball_initial_velocity = np.array([vx, vy, 0.0], dtype=np.float64)
        self._wake_actor_dynamic_body(self.ball)
        self._set_actor_linear_velocity(self.ball, self.ball_initial_velocity)
        self.ball_emitted = True
        return True

    def _maybe_trigger_ball_release(self):
        if not self.ball_release_armed or self.ball_release_triggered:
            return False
        if self._ball_release_elapsed_scene_steps() < self.release_delay_steps:
            return False
        if not self._emit_ball():
            return False
        self.ball_release_triggered = True
        debug = self.info.setdefault("debug", {})
        debug["ball_release_trigger_scene_step"] = int(self.scene_step_count)
        debug["ball_release_trigger_action_step"] = int(self.action_step_count)
        debug["ball_release_elapsed_scene_steps"] = int(self._ball_release_elapsed_scene_steps())
        self._trace_play_once("ball_release_triggered")
        return True

    def _wait_until_ball_released(self):
        if self.ball_emitted:
            return True
        while not self.ball_release_triggered:
            remaining_steps = self.release_delay_steps - self._ball_release_elapsed_scene_steps()
            if remaining_steps <= 0:
                if self._maybe_trigger_ball_release():
                    return True
                return self._fail("ball_release_trigger_failed")
            wait_duration = float(remaining_steps * self.scene_timestep)
            if not self._wait_checked(wait_duration, "wait_ball_release_failed"):
                return False
        return True

    def _get_ball_velocity(self):
        velocity = self._get_actor_linear_velocity(self.ball)
        if velocity is None:
            return np.zeros(3, dtype=np.float64)
        return np.asarray(velocity, dtype=np.float64).reshape(-1)[:3]

    def _remove_supports(self):
        for attr_name in ("left_support", "right_support"):
            support = getattr(self, attr_name, None)
            if support is None:
                continue
            try:
                self.scene.remove_entity(support)
            except Exception:
                pass
            setattr(self, attr_name, None)

    def _tool_contacted_by_ball(self):
        try:
            return self.check_actors_contact(self.ball.get_name(), self.toy_hand.get_name())
        except Exception:
            return False

    def _check_ball_in_target_area(self):
        ball_pos = np.asarray(self.ball.get_pose().p, dtype=np.float64)
        return (
            self.target_area["x_min"] <= ball_pos[0] <= self.target_area["x_max"]
            and self.target_area["y_min"] <= ball_pos[1] <= self.target_area["y_max"]
        )

    def _ball_out_of_workspace(self):
        ball_pos = np.asarray(self.ball.get_pose().p, dtype=np.float64)
        return (
            ball_pos[0] < self.BALL_WORKSPACE["x_min"]
            or ball_pos[0] > self.BALL_WORKSPACE["x_max"]
            or ball_pos[1] < self.BALL_WORKSPACE["y_min"]
            or ball_pos[1] > self.BALL_WORKSPACE["y_max"]
        )

    def _advance_runtime_on_scene_step(self):
        debug = self.info.setdefault("debug", {})
        debug["scene_step_count"] = int(getattr(self, "scene_step_count", 0))
        self._maybe_trigger_ball_release()

        if not self.ball_emitted:
            return

        if self._tool_contacted_by_ball():
            self.ball_contact_with_tool = True

        if self._check_ball_in_target_area():
            self.ball_in_target = True
            if not self.failure_reason:
                self.failure_reason = "ball_entered_target_area"

        ball_pos = np.asarray(self.ball.get_pose().p, dtype=np.float64)
        if ball_pos[0] > self.target_area["x_max"]:
            self.ball_crossed_fail_line = True
            if not self.failure_reason:
                self.failure_reason = "ball_crossed_fail_line"

        if self.ball_contact_with_tool and not self.intercept_success:
            ball_vel = self._get_ball_velocity()
            speed_xy = float(np.linalg.norm(ball_vel[:2]))
            reversed_or_stopped = bool(
                ball_vel[0] <= self.REVERSE_VELOCITY_X
                or (speed_xy <= max(self.ball_speed * self.STOP_SPEED_RATIO, 0.02) and ball_pos[0] < self.target_area["x_min"])
            )
            if reversed_or_stopped:
                self.intercept_success = True

        if self._ball_out_of_workspace() and not self.intercept_success:
            if self.ball_contact_with_tool and ball_pos[0] < self.target_area["x_min"]:
                self.intercept_success = True
            elif not self.failure_reason:
                self.failure_reason = "ball_left_workspace"

        debug["ball_contact_with_tool"] = bool(self.ball_contact_with_tool)
        debug["ball_emitted"] = bool(self.ball_emitted)
        debug["ball_in_target"] = bool(self.ball_in_target)
        debug["ball_crossed_fail_line"] = bool(self.ball_crossed_fail_line)
        debug["intercept_success"] = bool(self.intercept_success)
        debug["ball_position"] = [float(x) for x in ball_pos[:3]]
        debug["ball_velocity"] = [float(x) for x in self._get_ball_velocity().tolist()]

    def _monitor_ball_motion(self):
        max_steps = self._seconds_to_scene_steps(self.MONITOR_DURATION)
        monitor_start_scene_step = int(self.scene_step_count)
        step = 0
        for step in range(max_steps):
            self.scene.step()
            if getattr(self, "render_freq", None) and step % self.render_freq == 0:
                self._update_render()
                if hasattr(self, "viewer") and self.viewer is not None:
                    self.viewer.render()
            if self.intercept_success or self.ball_in_target or self.ball_crossed_fail_line or self.failure_reason:
                break

        if not self.intercept_success and self.ball_contact_with_tool and not self.ball_in_target:
            ball_pos = np.asarray(self.ball.get_pose().p, dtype=np.float64)
            if ball_pos[0] < self.target_area["x_min"]:
                self.intercept_success = True

        if not self.intercept_success and not self.failure_reason:
            self.failure_reason = "monitor_timeout"

        debug = self.info.setdefault("debug", {})
        debug["monitor_scene_steps"] = int(self.scene_step_count) - monitor_start_scene_step
        debug["monitor_loop_steps"] = step + 1 if max_steps > 0 else 0

    def _before_eval_action_step(self):
        # 与专家脚本逻辑一致：抓取成功后才移除支撑和启动发射时钟
        # 检测抓取成功：toy hand高度超过桌面+0.05
        if not self.grasp_success:
            toy_hand_z = float(self.toy_hand.get_pose().p[2])
            table_z = self._table_surface_z()
            if toy_hand_z > table_z + 0.05:
                self.grasp_success = True
                debug = self.info.setdefault("debug", {})
                debug["grasp_success_detected_at_step"] = int(self.take_action_cnt)
                debug["toy_hand_z_at_grasp"] = float(toy_hand_z)
                debug["table_z_at_grasp"] = float(table_z)

        # 只有抓取成功后才移除支撑和启动发射时钟
        if self.grasp_success and not self.ball_release_armed:
            # 先移除支撑（与专家脚本一致）
            if self.left_support is not None or self.right_support is not None:
                self._remove_supports()
                debug = self.info.setdefault("debug", {})
                debug["supports_removed_at_step"] = int(self.take_action_cnt)
            # 启动发射时钟
            self._arm_ball_release_clock()

    def _mark_eval_terminal(self, success, reason):
        if self.eval_terminal_state != "pending":
            return
        self.eval_terminal_state = "success" if success else "fail"
        self.eval_success = bool(success)
        self.eval_done = True
        self.eval_video_result_tag = "task_success" if success else "task_fail"
        self.eval_post_result_hold_frames_remaining = int(max(0, getattr(self, "EVAL_POST_RESULT_EXTRA_FRAMES", 0)))
        debug = self.info.setdefault("debug", {})
        debug["eval_terminal_state"] = str(self.eval_terminal_state)
        debug["eval_terminal_reason"] = str(reason)
        debug["eval_terminal_scene_step"] = int(getattr(self, "scene_step_count", 0))

    def _after_eval_scene_step(self):
        self._maybe_capture_eval_video_frame_on_scene_step()
        if self.check_success():
            self._mark_eval_terminal(True, "intercept_success")
            return
        if self.failure_reason or self.ball_in_target or self.ball_crossed_fail_line:
            reason = self.failure_reason or "ball_monitor_failed"
            self._mark_eval_terminal(False, reason)

    def play_once(self, loop_times=1, **kwargs):
        del loop_times, kwargs
        self.action_step_count = 0
        self.ball_release_armed = False
        self.ball_release_triggered = False
        self.eval_terminal_state = "pending"
        self.eval_done = False
        self.eval_success = False
        self.eval_video_result_tag = None
        self.failure_reason = ""
        self.info["script_version"] = self.SCRIPT_VERSION
        self.info.setdefault("debug", {})["scene_timestep"] = float(self.scene_timestep)
        self.info.setdefault("debug", {})["scene_step_counter_enabled"] = bool(self.scene_step_counter_enabled)
        self.info.setdefault("debug", {})["ball_speed"] = float(self.ball_speed)
        self.info.setdefault("debug", {})["ball_angle_deg"] = float(np.degrees(self.ball_angle))
        self.info.setdefault("debug", {})["grasp_contact_point_id"] = "auto"
        self.info["stage"] = "start"

        if self.save_data and not self.eval_mode:
            self._start_stable_collection_capture()

        try:
            self._update_render()
            self._take_picture()
            self.intercept_point = self._calculate_intercept_point()
            self.info.setdefault("debug", {})["intercept_point"] = [float(x) for x in self.intercept_point]
            self.info["stage"] = "grasp_toy_hand"
            try:
                grasp_result = self.grasp_actor(
                    self.toy_hand,
                    arm_tag=self.active_arm_tag,
                    pre_grasp_dis=self.TOOL_GRASP_PRE_DIS,
                    grasp_dis=self.TOOL_GRASP_TARGET_DIS,
                    gripper_pos=0.0,
                )
            except Exception:
                grasp_result = None
            if not self._checked_move("grasp_toy_hand_failed", grasp_result):
                return self._finish_info()
            self._trace_play_once(
                "grasp_done",
                tool_pose=[float(x) for x in np.asarray(self.toy_hand.get_pose().p, dtype=np.float64).tolist()],
                ee_pose=[float(x) for x in np.asarray(self.get_arm_pose(self.active_arm_tag), dtype=np.float64).tolist()],
            )

            self.info["stage"] = "remove_supports"
            self._remove_supports()
            if not self._wait_checked(0.2, "post_support_remove_wait_failed"):
                return self._finish_info()
            self._trace_play_once(
                "supports_removed",
                tool_pose=[float(x) for x in np.asarray(self.toy_hand.get_pose().p, dtype=np.float64).tolist()],
                ee_pose=[float(x) for x in np.asarray(self.get_arm_pose(self.active_arm_tag), dtype=np.float64).tolist()],
            )

            self.info["stage"] = "lift_toy_hand"
            if not self._checked_move(
                "lift_toy_hand_failed",
                self.move_by_displacement(self.active_arm_tag, z=self.TOOL_LIFT_Z, move_axis="arm"),
            ):
                return self._finish_info()
            self._trace_play_once(
                "lift_done",
                tool_pose=[float(x) for x in np.asarray(self.toy_hand.get_pose().p, dtype=np.float64).tolist()],
                ee_pose=[float(x) for x in np.asarray(self.get_arm_pose(self.active_arm_tag), dtype=np.float64).tolist()],
            )

            self.grasp_success = bool(self.toy_hand.get_pose().p[2] > self._table_surface_z() + 0.05)
            if not self.grasp_success:
                self._fail("toy_hand_not_lifted")
                return self._finish_info()
            self._trace_play_once("grasp_confirmed")

            self.info["stage"] = "post_lift_wait"
            if not self._wait_checked(2.0, "post_lift_wait_failed"):
                return self._finish_info()

            self.info["stage"] = "arm_release_clock"
            self._arm_ball_release_clock()
            if not self._wait_until_ball_released():
                return self._finish_info()
            self._trace_play_once("ball_emitted")

            self.info["stage"] = "reaction_delay"
            reaction_delay = float(np.random.uniform(0.5, 1.5))
            self.info.setdefault("debug", {})["reaction_delay"] = reaction_delay
            if not self._wait_checked(reaction_delay, "reaction_delay_failed"):
                return self._finish_info()

            self.info["stage"] = "move_to_intercept"
            target_pose = self._get_intercept_target_pose()
            if not self._checked_move(
                "move_to_intercept_failed",
                self.place_actor(
                    self.toy_hand,
                    arm_tag=self.active_arm_tag,
                    target_pose=target_pose,
                    functional_point_id=0,
                    pre_dis=0.03,
                    dis=0.0,
                    is_open=False,
                ),
            ):
                return self._finish_info()
            self._trace_play_once(
                "at_intercept",
                tool_pose=[float(x) for x in np.asarray(self.toy_hand.get_pose().p, dtype=np.float64).tolist()],
                tool_fp=[float(x) for x in np.asarray(self._get_tool_functional_point_position(), dtype=np.float64).tolist()],
                ee_pose=[float(x) for x in np.asarray(self.get_arm_pose(self.active_arm_tag), dtype=np.float64).tolist()],
                ball_pose=[float(x) for x in np.asarray(self.ball.get_pose().p, dtype=np.float64).tolist()],
                ball_vel=[float(x) for x in np.asarray(self._get_ball_velocity(), dtype=np.float64).tolist()],
            )

            self.info["stage"] = "monitor_ball"
            self._monitor_ball_motion()
            self._trace_play_once(
                "monitor_done",
                intercept_success=self.intercept_success,
                ball_contact=self.ball_contact_with_tool,
                tool_fp=[float(x) for x in np.asarray(self._get_tool_functional_point_position(), dtype=np.float64).tolist()],
                ball_pose=[float(x) for x in np.asarray(self.ball.get_pose().p, dtype=np.float64).tolist()],
                ball_vel=[float(x) for x in np.asarray(self._get_ball_velocity(), dtype=np.float64).tolist()],
            )

            self.info["stage"] = "post_intercept_wait"
            if not self._wait_checked(2.0, "post_intercept_wait_failed"):
                return self._finish_info()

            self.info["stage"] = "reset"
            try:
                self.move(self.back_to_origin(self.active_arm_tag))
            except Exception:
                pass
            self._trace_play_once("reset_done")

            self.info["stage"] = "done"
            return self._finish_info()
        finally:
            if self.save_data and not self.eval_mode:
                self._stop_stable_collection_capture()

    def check_success(self, verbose=False):
        del verbose
        return bool(
            self.plan_success
            and self.grasp_success
            and self.ball_emitted
            and self.intercept_success
            and not self.ball_in_target
            and not self.ball_crossed_fail_line
        )

    def _finish_info(self):
        success = self.check_success()
        ball_pose = self.ball.get_pose()
        self.info["info"] = {"{A}": "toy hand", "{B}": "ball", "{a}": str(self.active_arm_tag)}
        self.info["blocking_ball"] = {
            "success": bool(success),
            "failure_reason": self.failure_reason,
            "active_arm": str(self.active_arm_tag),
            "ball_launch_pose": self.ball_launch_pose,
            "ball_launch_velocity": [float(x) for x in self.ball_initial_velocity.tolist()],
            "ball_final_pose": [float(x) for x in ball_pose.p.tolist() + ball_pose.q.tolist()],
            "ball_speed": float(self.ball_speed),
            "ball_angle_deg": float(np.degrees(self.ball_angle)),
            "intercept_point": None if self.intercept_point is None else [float(x) for x in self.intercept_point.tolist()],
            "grasp_success": bool(self.grasp_success),
            "ball_emitted": bool(self.ball_emitted),
            "ball_contact_with_tool": bool(self.ball_contact_with_tool),
            "ball_in_target": bool(self.ball_in_target),
            "ball_crossed_fail_line": bool(self.ball_crossed_fail_line),
        }
        debug = self.info.setdefault("debug", {})
        debug["stage"] = str(self.info.get("stage", "done" if success else self.failure_reason or "unknown"))
        debug["total_scene_steps"] = int(getattr(self, "scene_step_count", 0))
        debug["total_action_steps"] = int(getattr(self, "action_step_count", 0))
        debug["eval_terminal_state"] = str(getattr(self, "eval_terminal_state", "pending"))
        return self.info
