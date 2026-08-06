import json
import math
import os
import subprocess

import numpy as np
import sapien
import trimesh
import yaml

from ._base_task import Base_Task
from ._GLOBAL_CONFIGS import CONFIGS_PATH, GRASP_DIRECTION_DIC
from .utils import *


def _create_visual_annulus_plate(
    scene,
    pose: sapien.Pose,
    outer_radius: float,
    inner_radius: float,
    thickness: float,
    material,
    name: str = "",
    sections: int = 48,
):
    scene, pose = preprocess(scene, pose)

    angles = np.linspace(0.0, 2.0 * math.pi, sections, endpoint=False, dtype=np.float32)
    cos_vals = np.cos(angles)
    sin_vals = np.sin(angles)
    half_t = float(thickness) * 0.5

    vertices = []
    for z in (half_t, -half_t):
        for radius in (outer_radius, inner_radius):
            for c, s in zip(cos_vals, sin_vals):
                vertices.append([radius * c, radius * s, z])
    vertices = np.asarray(vertices, dtype=np.float32)

    def vid(layer_idx, radius_idx, seg_idx):
        return layer_idx * (2 * sections) + radius_idx * sections + (seg_idx % sections)

    faces = []
    for i in range(sections):
        j = (i + 1) % sections

        top_outer_i = vid(0, 0, i)
        top_outer_j = vid(0, 0, j)
        top_inner_i = vid(0, 1, i)
        top_inner_j = vid(0, 1, j)
        bottom_outer_i = vid(1, 0, i)
        bottom_outer_j = vid(1, 0, j)
        bottom_inner_i = vid(1, 1, i)
        bottom_inner_j = vid(1, 1, j)

        faces.append([top_outer_i, top_outer_j, top_inner_i])
        faces.append([top_outer_j, top_inner_j, top_inner_i])

        faces.append([bottom_outer_i, bottom_inner_i, bottom_outer_j])
        faces.append([bottom_outer_j, bottom_inner_i, bottom_inner_j])

        faces.append([top_outer_i, bottom_outer_i, top_outer_j])
        faces.append([top_outer_j, bottom_outer_i, bottom_outer_j])

        faces.append([top_inner_i, top_inner_j, bottom_inner_i])
        faces.append([top_inner_j, bottom_inner_j, bottom_inner_i])

    faces = np.asarray(faces, dtype=np.uint32)
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    normals = mesh.vertex_normals.astype(np.float32)
    uvs = np.empty((vertices.shape[0], 2), dtype=np.float32)
    uvs[:, 0] = 0.5 * (vertices[:, 0] / max(outer_radius, 1e-6) + 1.0)
    uvs[:, 1] = 0.5 * (vertices[:, 1] / max(outer_radius, 1e-6) + 1.0)

    entity = sapien.Entity()
    entity.set_name(name)
    entity.set_pose(pose)

    render_component = sapien.render.RenderBodyComponent()
    render_component.attach(
        sapien.render.RenderShapeTriangleMesh(vertices, faces, normals, uvs, material)
    )
    entity.add_component(render_component)
    scene.add_entity(entity)
    return entity



class whack_mole(Base_Task):
    HEAD_CAMERA_POSITION = [-0.032, -0.52, 1.70]
    HEAD_CAMERA_FORWARD = [0.0, 0.68, -1.3]
    HOLE_LAYOUT_LOCAL = np.array(
        [
            [-0.12, 0.165],
            [0.0, 0.165],
            [0.12, 0.165],
            [-0.12, 0.055],
            [0.0, 0.055],
            [0.12, 0.055],
            [-0.12, -0.055],
            [0.0, -0.055],
            [0.12, -0.055],
        ],
        dtype=np.float64,
    )
    HOLE_GROUP_CENTER_X = 0.0
    HOLE_CENTER_Y_RANGE = (-0.005, 0.015)
    HOLE_OUTER_RADIUS = 0.048
    HOLE_INNER_RADIUS = 0.030
    HOLE_VISUAL_THICKNESS = 0.0012
    HOLE_Z_OFFSET = 0.0015
    HOLE_SECTIONS = 56
    HOLE_REACHABILITY_MAX_TRIALS = 60
    FIXED_HAMMER_SIDE = "right"
    HAMMER_CENTER_X = {
        "left": -0.17,
        "right": 0.17,
    }
    HAMMER_CENTER_Y = -0.05795401707291603
    HAMMER_POSE_Q = {
        "left": [0.0, 0.0, 0.995, 0.105],
        "right": [0.0, 0.0, 0.995, 0.105],
    }
    HAMMER_SUPPORT_HALF_SIZE = np.array([0.002, 0.025, 0.035], dtype=np.float64)
    HAMMER_SUPPORT_OFFSET_X = 0.018
    HAMMER_SUPPORT_CENTER_Z = 0.035
    HAMMER_MASS = 0.02
    HAMMER_LIFT_Z = 0.07
    HAMMER_GRASP_HEIGHT_MARGIN = 0.04
    TARGET_BASE_HALF_SIZE = np.array([0.016, 0.016, 0.020], dtype=np.float64)
    TARGET_SIZE_SCALE_RANGE = (0.7, 1.3)
    TARGET_COLORS = [
        (0.86, 0.18, 0.18),
        (0.16, 0.53, 0.89),
        (0.18, 0.72, 0.36),
        (0.95, 0.66, 0.16),
        (0.92, 0.34, 0.72),
        (0.18, 0.78, 0.80),
        (0.98, 0.42, 0.28),
        (0.62, 0.34, 0.92),
        (0.94, 0.84, 0.18),
        (0.28, 0.85, 0.46),
    ]
    TARGET_STAGE_BASE = np.array([0.82, 0.82, 1.05], dtype=np.float64)
    TARGET_STAGE_STEP_Y = 0.08
    READY_SIDE_MARGIN_X = 0.08
    READY_MIN_Z = 0.92
    READY_ARM_QUAT = {
        "left": GRASP_DIRECTION_DIC["left_arm_perf"],
        "right": GRASP_DIRECTION_DIC["right_arm_perf"],
    }
    PRE_SPAWN_WAIT = 0.5
    POST_SPAWN_SETTLE = 0.12
    EVAL_FIRST_SPAWN_WAIT_SCENE_STEPS = 5000
    EVAL_SECOND_SPAWN_WAIT_SCENE_STEPS = 1500
    EVAL_THIRD_SPAWN_WAIT_SCENE_STEPS = 1500
    EVAL_POST_SPAWN_SETTLE_SCENE_STEPS = 25
    EVAL_VISIBLE_TIMEOUT = 2.0
    EVAL_VISIBLE_TIMEOUT_STEPS = 4000
    EVAL_HIT_CONFIRM_STEPS = 3
    EVAL_SUCCESS_HOLD_STEPS = 20
    EVAL_SUCCESS_DESPAWN_DELAY_SCENE_STEPS = 500
    EVAL_RING_FEEDBACK_DURATION = 1.0
    HOLE_RING_BASE_COLOR = [0.02, 0.02, 0.02, 1.0]
    HOLE_RING_SUCCESS_COLOR = [0.1, 0.8, 0.1, 1.0]
    HOLE_RING_FAILURE_COLOR = [0.9, 0.1, 0.1, 1.0]
    HIT_PRE_HEIGHT = 0.055
    HIT_DRIVE_DISTANCE = 0.05
    HIT_RETRACT_Z = 0.04
    CONTACT_SAMPLE_TIME = 0.20
    HIT_CONTACT_RADIUS = 0.032
    HIT_TARGET_XY_MARGIN_SCALE = 0.40
    HIT_TARGET_Z_TOLERANCE_SCALE = 0.35
    HIT_TARGET_XY_MIN_MARGIN = 0.005
    HIT_TARGET_Z_MIN_TOLERANCE = 0.006
    HIT_DESCENDING_VELOCITY_Z = -0.02
    HIT_TIP_ABOVE_TARGET_MAX = 0.045
    HIT_TIP_BELOW_TARGET_MAX = 0.010
    HIT_COUNT = 3
    HIT_SUCCESS_MIN = 3
    EVAL_HIT_SUCCESS_MIN = 2
    def _base_setup_demo(self, **kwargs):
        for cfg_name in ("left_embodiment_config", "right_embodiment_config"):
            if cfg_name not in kwargs:
                continue
            for camera_info in kwargs[cfg_name].get("static_camera_list", []):
                if camera_info.get("name") == "head_camera":
                    camera_info["position"] = list(self.HEAD_CAMERA_POSITION)
                    camera_info["forward"] = list(self.HEAD_CAMERA_FORWARD)
                    break

        domain_randomization = dict(kwargs.get("domain_randomization", {}))
        domain_randomization.update({
            "random_background": False,
            "cluttered_table": False,
            "clean_background_rate": 1,
            "random_light": False,
            "crazy_random_light_rate": 0,
        })
        kwargs["domain_randomization"] = domain_randomization

        self.plan_success = True
        self.hole_group_side = "center"
        self.hammer_side = None
        self.hole_group_center = None
        self.hole_centers = None
        self.hole_visuals = []
        self.hole_visual_materials = []
        self.selected_hole_indices = []
        self.active_arm_tag = None
        self.ready_pose = None
        self.final_pose = None
        self.hit_results = []
        self.successful_hits = 0
        self.grasp_success = False
        self.current_target_index = None
        self.current_target_hole = None
        self.current_target_actor = None
        self.current_target_spec = None
        self.target_actors = []
        self.target_specs = []
        self.target_half_heights = []
        self.sampled_hammer_pose = None
        self.hammer_support = None
        self.last_pre_hit_pose = None
        self.hole_sampling_trials = 0
        self.info = {}
        self.round_result_details = []
        self.last_hit_contact = None
        self.hit_contact_debug = []
        self.eval_rollout_active = False
        self.eval_rollout_in_take_action = False
        self.eval_round_phase = "inactive"
        self.eval_round_idx = 0
        self.eval_phase_elapsed = 0.0
        self.eval_phase_steps = 0
        self.eval_contact_seen = False
        self.eval_completed_rounds = 0
        self.eval_terminal_state = "pending"
        self.eval_visible_action_steps = 0
        self.eval_pending_round_finish = None
        self.eval_pending_round_reason = None
        self.eval_pending_round_hole_index = None
        self.eval_contact_streak_steps = 0
        self.eval_success_hold_steps_remaining = 0
        self.eval_success_despawn_delay_steps_remaining = 0
        self.eval_feedback_hole_index = None
        self.eval_feedback_steps_remaining = 0
        self.eval_feedback_post_terminal_state = None
        self.round_diagnostics = []
        self.episode_failure_reasons = []
        self.last_round_diagnostic = None
        self.diagnostic_json_path = None
        self._diagnostic_dump_written = False
        self.eval_spawn_wait_overrides = {
            "first": None,
            "second": None,
            "third": None,
        }
        for override_key, override_name in (
            ("first", "eval_first_spawn_wait_scene_steps"),
            ("second", "eval_second_spawn_wait_scene_steps"),
            ("third", "eval_third_spawn_wait_scene_steps"),
        ):
            override_value = kwargs.get(override_name)
            if override_value is None:
                continue
            override_steps = int(override_value)
            if override_steps < 0:
                raise ValueError(f"{override_name} must be >= 0, got {override_value}")
            self.eval_spawn_wait_overrides[override_key] = override_steps

        super()._init_task_env_(**kwargs)
    def _table_surface_z(self):
        return float(self.table.get_pose().p[2])
    def _make_material(self, base_color):
        material = sapien.render.RenderMaterial()
        material.base_color = [float(v) for v in base_color]
        material.roughness = 1.0
        material.metallic = 0.0
        return material
    def _make_black_material(self):
        return self._make_material(self.HOLE_RING_BASE_COLOR)
    def _set_hole_visual_color(self, hole_index, color):
        if hole_index is None:
            return
        hole_index = int(hole_index)
        if hole_index < 0 or hole_index >= len(self.hole_visual_materials):
            return
        self.hole_visual_materials[hole_index].base_color = [float(v) for v in color]
        self.scene.update_render()
    def _reset_hole_visual_color(self, hole_index):
        self._set_hole_visual_color(hole_index, self.HOLE_RING_BASE_COLOR)
    def _sample_hole_group_pose(self):
        center = np.array(
            [
                float(self.HOLE_GROUP_CENTER_X),
                float(np.random.uniform(*self.HOLE_CENTER_Y_RANGE)),
            ],
            dtype=np.float64,
        )
        return center, self.HOLE_LAYOUT_LOCAL + center
    def _plan_single_pose(self, arm_tag, pose, last_qpos=None, constraint_pose=None):
        if arm_tag == ArmTag("left"):
            return self.robot.left_plan_path(pose, constraint_pose=constraint_pose, last_qpos=last_qpos)
        return self.robot.right_plan_path(pose, constraint_pose=constraint_pose, last_qpos=last_qpos)
    def _get_ready_pose_for_layout(self, arm_tag, hole_group_center, hole_centers):
        min_x = float(np.min(hole_centers[:, 0]))
        max_x = float(np.max(hole_centers[:, 0]))
        center_y = float(hole_group_center[1])
        target_z = max(self.READY_MIN_Z, float(self.get_arm_pose(arm_tag)[2]))
        if arm_tag == ArmTag("left"):
            ready_xyz = np.array([min_x - self.READY_SIDE_MARGIN_X, center_y, target_z], dtype=np.float64)
        else:
            ready_xyz = np.array([max_x + self.READY_SIDE_MARGIN_X, center_y, target_z], dtype=np.float64)
        return self._compose_pose(arm_tag, ready_xyz, self.READY_ARM_QUAT[str(arm_tag)])
    def _get_reachability_probe_pose(self, arm_tag, hole_center_xy, ready_pose):
        probe_pose = np.asarray(ready_pose, dtype=np.float64).copy()
        probe_pose[0] = float(hole_center_xy[0])
        probe_pose[1] = float(hole_center_xy[1])
        probe_pose[2] = max(float(probe_pose[2]), self._table_surface_z() + 0.16)
        return probe_pose.tolist()
    def _is_hole_group_reachable(self, arm_tag, hole_group_center, hole_centers):
        ready_pose = self._get_ready_pose_for_layout(arm_tag, hole_group_center, hole_centers)
        ready_plan = self._plan_single_pose(arm_tag, ready_pose)
        if ready_plan.get("status") != "Success":
            return False

        ready_qpos = ready_plan["position"][-1]
        for hole_center_xy in hole_centers:
            probe_pose = self._get_reachability_probe_pose(arm_tag, hole_center_xy, ready_pose)
            probe_plan = self._plan_single_pose(arm_tag, probe_pose, last_qpos=ready_qpos)
            if probe_plan.get("status") != "Success":
                return False
        return True
    def _sample_reachable_hole_group_pose(self, arm_tag):
        fallback = None
        for trial_idx in range(1, self.HOLE_REACHABILITY_MAX_TRIALS + 1):
            center, hole_centers = self._sample_hole_group_pose()
            fallback = (center, hole_centers)
            if self._is_hole_group_reachable(arm_tag, center, hole_centers):
                self.hole_sampling_trials = trial_idx
                return center, hole_centers
        self.hole_sampling_trials = self.HOLE_REACHABILITY_MAX_TRIALS
        return fallback
    def _sample_hammer_pose(self):
        pose = sapien.Pose(
            [
                float(self.HAMMER_CENTER_X[self.hammer_side]),
                float(self.HAMMER_CENTER_Y),
                self._table_surface_z() + 0.043,
            ],
            self.HAMMER_POSE_Q[self.hammer_side],
        )
        self.sampled_hammer_pose = pose
        return pose
    def _build_hole_visuals(self):
        z = self._table_surface_z() + self.HOLE_Z_OFFSET
        self.hole_visuals = []
        self.hole_visual_materials = []
        for idx, center_xy in enumerate(self.hole_centers):
            material = self._make_black_material()
            hole_pose = sapien.Pose([float(center_xy[0]), float(center_xy[1]), z], [1.0, 0.0, 0.0, 0.0])
            visual = _create_visual_annulus_plate(
                self.scene,
                hole_pose,
                outer_radius=self.HOLE_OUTER_RADIUS,
                inner_radius=self.HOLE_INNER_RADIUS,
                thickness=self.HOLE_VISUAL_THICKNESS,
                material=material,
                name=f"hole_visual_{idx}",
                sections=self.HOLE_SECTIONS,
            )
            self.hole_visuals.append(visual)
            self.hole_visual_materials.append(material)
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
    def _create_hammer_support(self):
        if self.hammer is None:
            return
        hammer_pose = self.hammer.get_pose()
        toward_center = 1.0 if self.hammer_side == "left" else -1.0
        support_pose = sapien.Pose(
            [
                float(hammer_pose.p[0] + toward_center * self.HAMMER_SUPPORT_OFFSET_X),
                float(hammer_pose.p[1]),
                float(self._table_surface_z() + self.HAMMER_SUPPORT_CENTER_Z),
            ],
            [1.0, 0.0, 0.0, 0.0],
        )
        self.hammer_support = self._build_hidden_static_box(
            support_pose,
            self.HAMMER_SUPPORT_HALF_SIZE,
            name="hammer_support",
        )
    def _remove_hammer_support(self):
        if self.hammer_support is None:
            return
        try:
            self.scene.remove_entity(self.hammer_support)
        except Exception:
            pass
        self.hammer_support = None
    def _should_remove_hammer_support_on_eval_rollout(self):
        return False
    def _sample_target_spec(self):
        scales = np.random.uniform(
            self.TARGET_SIZE_SCALE_RANGE[0],
            self.TARGET_SIZE_SCALE_RANGE[1],
            size=3,
        )
        half_size = (self.TARGET_BASE_HALF_SIZE * scales).tolist()
        color = self.TARGET_COLORS[int(np.random.randint(0, len(self.TARGET_COLORS)))]
        return {
            "kind": "box",
            "half_size": [float(v) for v in half_size],
            "color": [float(v) for v in color],
        }
    def _stage_pose_for_target(self, target_idx):
        xyz = self.TARGET_STAGE_BASE.copy()
        xyz[1] += target_idx * self.TARGET_STAGE_STEP_Y
        return sapien.Pose(xyz.tolist(), [1.0, 0.0, 0.0, 0.0])
    def _create_round_targets(self):
        self.target_actors = []
        self.target_specs = []
        self.target_half_heights = []
        for idx in range(self.HIT_COUNT):
            spec = self._sample_target_spec()
            actor = create_box(
                scene=self,
                pose=self._stage_pose_for_target(idx),
                half_size=tuple(spec["half_size"]),
                color=tuple(spec["color"]),
                name=f"target_actor_{idx}",
                is_static=True,
            )
            self.target_actors.append(actor)
            self.target_specs.append(spec)
            self.target_half_heights.append(float(spec["half_size"][2]))
    def _manual_hammer_grasp_pose(self, pre_grasp_dis):
        contact_matrix = self.hammer.get_contact_point(0, "matrix")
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
    def _build_hammer_grasp_action(self, arm_tag):
        pre_grasp_pose, grasp_pose = self.choose_grasp_pose(
            self.hammer,
            arm_tag=arm_tag,
            pre_dis=0.12,
            target_dis=0.01,
        )

        if pre_grasp_pose is None or grasp_pose is None:
            pre_grasp_pose = self._manual_hammer_grasp_pose(pre_grasp_dis=0.09)
            grasp_pose = self._manual_hammer_grasp_pose(pre_grasp_dis=0.01)
        hover_pose = np.asarray(pre_grasp_pose, dtype=np.float64).copy()
        hover_pose[2] = max(
            float(hover_pose[2] + 0.10),
            self.READY_MIN_Z,
            self._table_surface_z() + 0.20,
        )

        return arm_tag, [
            Action(arm_tag, "move", target_pose=hover_pose.tolist()),
            Action(arm_tag, "move", target_pose=pre_grasp_pose),
            Action(arm_tag, "move", target_pose=grasp_pose, constraint_pose=[1, 1, 1, 0, 0, 0]),
            Action(arm_tag, "close", target_gripper_pos=0.0),
        ]
    def _set_actor_pose(self, actor, pose):
        actor.actor.set_pose(pose)
        self.scene.update_render()
    def _target_world_pose(self, hole_index, target_idx):
        hole_center = self.hole_centers[int(hole_index)]
        target_z = self._table_surface_z() + self.target_half_heights[target_idx]
        return sapien.Pose(
            [float(hole_center[0]), float(hole_center[1]), float(target_z)],
            [1.0, 0.0, 0.0, 0.0],
        )
    def _get_target_hit_pose(self, target_idx):
        actor = self.target_actors[target_idx]
        actor_pose = actor.get_pose()
        return sapien.Pose(
            [
                float(actor_pose.p[0]),
                float(actor_pose.p[1]),
                float(actor_pose.p[2] + self.target_half_heights[target_idx]),
            ],
            [1.0, 0.0, 0.0, 0.0],
        )
    def _get_pre_hit_pose(self, arm_tag, target_pose):
        ee_pose = np.asarray(self.get_arm_pose(arm_tag), dtype=np.float64)
        hammer_hit_pose = self.hammer.get_functional_point(0, "pose")
        hit_offset = np.asarray(hammer_hit_pose.p, dtype=np.float64) - ee_pose[:3]
        desired_hit_point = np.array(
            [
                float(target_pose.p[0]),
                float(target_pose.p[1]),
                float(target_pose.p[2] + self.HIT_PRE_HEIGHT),
            ],
            dtype=np.float64,
        )
        pre_hit_pose = ee_pose.copy()
        pre_hit_pose[:3] = desired_hit_point - hit_offset
        pre_hit_pose[2] = max(float(pre_hit_pose[2]), self._table_surface_z() + 0.16)
        return pre_hit_pose.tolist()
    def _spawn_target(self, round_idx, hole_index):
        self.current_target_index = int(round_idx)
        self.current_target_hole = int(hole_index)
        self.current_target_actor = self.target_actors[round_idx]
        self.current_target_spec = self.target_specs[round_idx]
        self._set_actor_pose(self.current_target_actor, self._target_world_pose(hole_index, round_idx))
    def _despawn_target(self):
        if self.current_target_actor is not None:
            self._set_actor_pose(self.current_target_actor, self._stage_pose_for_target(self.current_target_index))
        self.current_target_index = None
        self.current_target_hole = None
        self.current_target_actor = None
        self.current_target_spec = None
    def _compose_pose(self, arm_tag, xyz, quat=None):
        pose = np.asarray(self.get_arm_pose(arm_tag), dtype=np.float64).copy()
        pose[:3] = np.asarray(xyz, dtype=np.float64)
        if quat is not None:
            pose[3:] = np.asarray(quat, dtype=np.float64)
        return pose
    def _get_ready_pose(self, arm_tag):
        min_x = float(np.min(self.hole_centers[:, 0]))
        max_x = float(np.max(self.hole_centers[:, 0]))
        center_y = float(self.hole_group_center[1])
        target_z = max(self.READY_MIN_Z, float(self.get_arm_pose(arm_tag)[2]))
        if arm_tag == ArmTag("left"):
            ready_xyz = np.array([min_x - self.READY_SIDE_MARGIN_X, center_y, target_z], dtype=np.float64)
        else:
            ready_xyz = np.array([max_x + self.READY_SIDE_MARGIN_X, center_y, target_z], dtype=np.float64)
        return self._compose_pose(arm_tag, ready_xyz, self.READY_ARM_QUAT[str(arm_tag)])
    def _append_episode_failure_reason(self, reason, **details):
        entry = {"reason": reason}
        for key, value in details.items():
            entry[key] = value
        if entry not in self.episode_failure_reasons:
            self.episode_failure_reasons.append(entry)
        return entry
    def _round_diag_template(self):
        target_top_point = None
        target_top_z = None
        if self.current_target_index is not None and self.current_target_actor is not None:
            target_top_pose = self._get_target_hit_pose(self.current_target_index)
            target_top_point = np.asarray(target_top_pose.p, dtype=np.float64).tolist()
            target_top_z = float(self.current_target_actor.get_pose().p[2] + self.target_half_heights[self.current_target_index])
        return {
            "round_index": (None if self.current_target_index is None else int(self.current_target_index)),
            "hole_index": (None if self.current_target_hole is None else int(self.current_target_hole)),
            "target_spec": self.current_target_spec,
            "target_top_point": target_top_point,
            "target_top_z": target_top_z,
            "hammer_hit_pose": None,
            "hammer_velocity": None,
            "thresholds": {},
            "checks": {},
            "contact_candidates": [],
            "contact_found": False,
            "hit_success": False,
            "failure_reasons": [],
        }
    def _round_diag_add_failure(self, diag, reason):
        failures = diag.setdefault("failure_reasons", [])
        if reason not in failures:
            failures.append(reason)
    def _build_round_contact_diag(self, contact_position, hammer_hit_point, target_top_point, target_top_z, hammer_velocity_z, hammer_is_descending, target_side_margin, target_top_tolerance, hammer_contact_radius):
        hammer_distance = float(np.linalg.norm(contact_position - hammer_hit_point))
        target_xy_offset = float(np.linalg.norm(contact_position[:2] - target_top_point[:2]))
        target_z_offset = abs(float(contact_position[2] - target_top_z))
        hammer_tip_xy_offset = float(np.linalg.norm(hammer_hit_point[:2] - target_top_point[:2]))
        hammer_tip_z_offset = float(hammer_hit_point[2] - target_top_z)
        checks = {
            "hammer_distance": bool(hammer_distance <= hammer_contact_radius),
            "target_xy_offset": bool(target_xy_offset <= target_side_margin),
            "target_z_offset": bool(target_z_offset <= target_top_tolerance),
            "hammer_tip_xy_offset": bool(hammer_tip_xy_offset <= target_side_margin),
            "hammer_tip_z_offset": bool(-self.HIT_TIP_BELOW_TARGET_MAX <= hammer_tip_z_offset <= self.HIT_TIP_ABOVE_TARGET_MAX),
            "hammer_is_descending": bool(hammer_is_descending),
        }
        failure_reasons = [name for name, passed in checks.items() if not passed]
        return {
            "contact_position": contact_position.tolist(),
            "hammer_distance": hammer_distance,
            "target_xy_offset": target_xy_offset,
            "target_z_offset": target_z_offset,
            "hammer_tip_xy_offset": hammer_tip_xy_offset,
            "hammer_tip_z_offset": hammer_tip_z_offset,
            "hammer_velocity_z": hammer_velocity_z,
            "hammer_is_descending": bool(hammer_is_descending),
            "checks": checks,
            "is_precise": bool(all(checks.values())),
            "failure_reasons": failure_reasons,
        }
    def _dump_episode_diagnostics(self):
        if self._diagnostic_dump_written:
            return self.diagnostic_json_path
        diagnostic_dir = os.path.join(self.save_dir, "_episode_debug")
        os.makedirs(diagnostic_dir, exist_ok=True)
        status = "success" if bool(self.grasp_success and self.successful_hits >= self.HIT_SUCCESS_MIN and self.plan_success) else "fail"
        path = os.path.join(diagnostic_dir, f"episode{int(self.ep_num)}_{status}.json")
        payload = {
            "task_name": self.task_name,
            "episode_idx": int(self.ep_num),
            "status": status,
            "plan_success": bool(self.plan_success),
            "grasp_success": bool(self.grasp_success),
            "successful_hits": int(self.successful_hits),
            "hit_success_min": int(self.HIT_SUCCESS_MIN),
            "hit_count": int(self.HIT_COUNT),
            "hit_results": list(self.hit_results),
            "selected_holes": [int(x) for x in self.selected_hole_indices],
            "episode_failure_reasons": list(self.episode_failure_reasons),
            "round_diagnostics": list(self.round_diagnostics),
            "round_result_details": list(self.round_result_details),
            "last_hit_contact": self.last_hit_contact,
            "task_debug": self.info.get("debug", {}),
            "task_info": self.info.get("info", {}),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        self.diagnostic_json_path = path
        self._diagnostic_dump_written = True
        self._update_debug_info(self.info.get("debug", {}).get("stage", "diagnostic_dump"))
        return path
    def _update_debug_info(self, stage):
        self.info["debug"] = {
            "stage": stage,
            "hole_group_side": self.hole_group_side,
            "hammer_side": self.hammer_side,
            "selected_holes": list(self.selected_hole_indices),
            "successful_hits": int(self.successful_hits),
            "hit_results": list(self.hit_results),
            "current_target_hole": self.current_target_hole,
            "current_target_index": self.current_target_index,
            "active_arm": (None if self.active_arm_tag is None else str(self.active_arm_tag)),
            "grasp_success": bool(self.grasp_success),
            "plan_success": bool(self.plan_success),
            "sampled_hammer_pose": (
                None if self.sampled_hammer_pose is None else self.sampled_hammer_pose.p.tolist()
            ),
            "hole_sampling_trials": int(self.hole_sampling_trials),
            "ready_pose": (None if self.ready_pose is None else np.asarray(self.ready_pose[:3]).tolist()),
            "last_pre_hit_pose": (
                None if self.last_pre_hit_pose is None else np.asarray(self.last_pre_hit_pose[:3]).tolist()
            ),
            "hammer_pose": (None if not hasattr(self, "hammer") else self.hammer.get_pose().p.tolist()),
            "target_spec": self.current_target_spec,
            "last_hit_contact": self.last_hit_contact,
            "round_result_details": list(self.round_result_details),
            "hit_contact_debug": list(self.hit_contact_debug[-5:]),
            "round_diagnostics": list(self.round_diagnostics),
            "episode_failure_reasons": list(self.episode_failure_reasons),
            "diagnostic_json_path": self.diagnostic_json_path,
        }
    def _get_precise_hit_contact(self):
        if self.current_target_actor is None:
            return None
        target_name = self.current_target_actor.get_name()
        hammer_name = self.hammer.get_name()
        hammer_hit_pose = self.hammer.get_functional_point(0, "pose")
        hammer_hit_point = np.asarray(hammer_hit_pose.p, dtype=np.float64)
        target_top_pose = self._get_target_hit_pose(self.current_target_index)
        target_top_point = np.asarray(target_top_pose.p, dtype=np.float64)
        target_actor_pose = self.current_target_actor.get_pose()
        target_top_z = float(target_actor_pose.p[2] + self.target_half_heights[self.current_target_index])
        target_side_margin = max(
            self.HIT_TARGET_XY_MIN_MARGIN,
            float(self.current_target_spec["half_size"][0]),
            float(self.current_target_spec["half_size"][1]),
        ) * self.HIT_TARGET_XY_MARGIN_SCALE
        hammer_contact_radius = float(self.HIT_CONTACT_RADIUS)
        target_top_tolerance = max(
            self.HIT_TARGET_Z_MIN_TOLERANCE,
            float(self.current_target_spec["half_size"][2]) * self.HIT_TARGET_Z_TOLERANCE_SCALE,
        )
        hammer_velocity = self._get_actor_linear_velocity(self.hammer)
        hammer_velocity_z = None if hammer_velocity is None else float(hammer_velocity[2])
        hammer_is_descending = hammer_velocity_z is None or hammer_velocity_z <= self.HIT_DESCENDING_VELOCITY_Z

        round_diag = self._round_diag_template()
        round_diag["hammer_hit_pose"] = hammer_hit_point.tolist()
        round_diag["hammer_velocity"] = None if hammer_velocity is None else hammer_velocity.tolist()
        round_diag["thresholds"] = {
            "hammer_contact_radius": hammer_contact_radius,
            "target_side_margin": float(target_side_margin),
            "target_top_tolerance": float(target_top_tolerance),
            "hit_tip_above_target_max": float(self.HIT_TIP_ABOVE_TARGET_MAX),
            "hit_tip_below_target_max": float(self.HIT_TIP_BELOW_TARGET_MAX),
            "descending_velocity_z_max": float(self.HIT_DESCENDING_VELOCITY_Z),
        }
        round_diag["checks"] = {
            "has_target_actor": True,
            "contact_pair_found": False,
            "precise_contact_found": False,
            "hammer_is_descending": bool(hammer_is_descending),
        }

        contacts = self.scene.get_contacts()
        for contact in contacts:
            body0_name = contact.bodies[0].entity.name
            body1_name = contact.bodies[1].entity.name
            if not ((body0_name == hammer_name and body1_name == target_name) or (body0_name == target_name and body1_name == hammer_name)):
                continue
            round_diag["checks"]["contact_pair_found"] = True
            for point in contact.points:
                contact_position = np.asarray(point.position, dtype=np.float64)
                contact_diag = self._build_round_contact_diag(
                    contact_position,
                    hammer_hit_point,
                    target_top_point,
                    target_top_z,
                    hammer_velocity_z,
                    hammer_is_descending,
                    target_side_margin,
                    target_top_tolerance,
                    hammer_contact_radius,
                )
                round_diag["contact_candidates"].append(contact_diag)
                self.hit_contact_debug.append({
                    "round_index": (None if self.current_target_index is None else int(self.current_target_index)),
                    **contact_diag,
                })
                if contact_diag["is_precise"]:
                    round_diag["checks"]["precise_contact_found"] = True
                    round_diag["contact_found"] = True
                    round_diag["hit_success"] = True
                    round_diag["checks"]["hammer_is_descending"] = bool(hammer_is_descending)
                    self.last_round_diagnostic = round_diag
                    return {
                        "round_index": (None if self.current_target_index is None else int(self.current_target_index)),
                        "contact_position": contact_diag["contact_position"],
                        "hammer_distance": contact_diag["hammer_distance"],
                        "target_xy_offset": contact_diag["target_xy_offset"],
                        "target_z_offset": contact_diag["target_z_offset"],
                        "hammer_tip_xy_offset": contact_diag["hammer_tip_xy_offset"],
                        "hammer_tip_z_offset": contact_diag["hammer_tip_z_offset"],
                        "hammer_velocity_z": contact_diag["hammer_velocity_z"],
                        "hammer_is_descending": contact_diag["hammer_is_descending"],
                        "is_precise": True,
                    }

        if not round_diag["checks"]["contact_pair_found"]:
            self._round_diag_add_failure(round_diag, "no_hammer_target_contact")
        elif round_diag["contact_candidates"]:
            for contact_diag in round_diag["contact_candidates"]:
                for reason in contact_diag.get("failure_reasons", []):
                    self._round_diag_add_failure(round_diag, reason)
        if not hammer_is_descending:
            self._round_diag_add_failure(round_diag, "hammer_not_descending")
        self.last_round_diagnostic = round_diag
        return None
    def _get_actor_dynamic_component(self, actor):
        entity = getattr(actor, "actor", actor)
        getter = getattr(entity, "find_component_by_type", None)
        if callable(getter):
            return getter(sapien.physx.PhysxRigidDynamicComponent)
        return None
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
    def _finalize_episode_result_info(self):
        self.info.setdefault("info", {})
        self.info["info"]["eval_result_summary"] = {
            "hits": int(self.successful_hits),
            "successful_hits": int(self.successful_hits),
            "total_rounds": int(self.HIT_COUNT),
            "hit_results": list(self.hit_results),
            "round_result_details": list(self.round_result_details),
            "final_state": self.eval_terminal_state,
        }
        self._update_debug_info(f"eval_final_{self.eval_terminal_state}")
    def _handle_failure_after_threshold(self, stage):
        if self.successful_hits >= self.HIT_SUCCESS_MIN:
            self.plan_success = True
            self._append_episode_failure_reason(stage, tolerated_after_success=True)
            self._update_debug_info(f"{stage}_tolerated_after_success")
            return True
        self.plan_success = False
        self._append_episode_failure_reason(stage, tolerated_after_success=False)
        self._update_debug_info(stage)
        return False
    def _check_contact_window(self, duration):
        if self.current_target_actor is None:
            diag = self._round_diag_template()
            diag["checks"] = {"has_target_actor": False}
            diag["hit_success"] = False
            self._round_diag_add_failure(diag, "missing_target_actor")
            self.last_round_diagnostic = diag
            return False
        contact_debug = self._get_precise_hit_contact()
        hit = contact_debug is not None
        if hit:
            self.last_hit_contact = contact_debug

        if duration <= 0:
            diag = self.last_round_diagnostic or self._round_diag_template()
            diag["hit_success"] = bool(hit)
            if hit:
                diag["contact_found"] = True
                diag.setdefault("checks", {})["precise_contact_found"] = True
            elif not diag.get("failure_reasons"):
                self._round_diag_add_failure(diag, "no_precise_contact_in_window")
            self.round_diagnostics.append(diag)
            self.last_round_diagnostic = diag
            return hit

        save_freq = self.save_freq
        if save_freq is not None:
            self._take_picture()

        steps = max(1, int(duration / self.scene.get_timestep()))
        for step in range(steps):
            self.scene.step()
            contact_debug = self._get_precise_hit_contact()
            if contact_debug is not None:
                self.last_hit_contact = contact_debug
            hit = hit or (contact_debug is not None)
            if hit:
                break
            if self.render_freq and step % self.render_freq == 0:
                self._update_render()
                self.viewer.render()
            if save_freq is not None and step % save_freq == 0:
                self._update_render()
                self._take_picture()

        if save_freq is not None:
            self._take_picture()

        diag = self.last_round_diagnostic or self._round_diag_template()
        diag["hit_success"] = bool(hit)
        if hit:
            diag["contact_found"] = True
            diag.setdefault("checks", {})["precise_contact_found"] = True
        elif not diag.get("failure_reasons"):
            self._round_diag_add_failure(diag, "no_precise_contact_in_window")
        self.round_diagnostics.append(diag)
        self.last_round_diagnostic = diag
        return hit
    def _refresh_grasp_success(self):
        hammer_height = float(self.hammer.get_pose().p[2])
        self.grasp_success = hammer_height > self._table_surface_z() + self.HAMMER_GRASP_HEIGHT_MARGIN
        if not self.grasp_success:
            self._append_episode_failure_reason(
                "grasp_height_below_threshold",
                hammer_height=hammer_height,
                threshold=float(self._table_surface_z() + self.HAMMER_GRASP_HEIGHT_MARGIN),
            )
        return self.grasp_success
    def _current_target_contact(self):
        if self.current_target_actor is None:
            return False
        contact_debug = self._get_precise_hit_contact()
        if contact_debug is not None:
            self.last_hit_contact = contact_debug
            return True
        return False
    def _update_eval_contact_streak(self):
        if self._current_eval_target_hit():
            self.eval_contact_streak_steps += 1
        else:
            self.eval_contact_streak_steps = 0
        return self.eval_contact_streak_steps
    def _set_eval_phase(self, phase, *, reset_elapsed=True, contact_seen=False, update_debug=True):
        self.eval_round_phase = phase
        if reset_elapsed:
            self.eval_phase_elapsed = 0.0
        self.eval_phase_steps = 0
        self.eval_contact_seen = bool(contact_seen)
        if update_debug:
            suffix = f"_{self.eval_round_idx}" if phase not in {"inactive", "wait_for_grasp", "finished"} else ""
            self._update_debug_info(f"eval_{phase}{suffix}")
    def _resolved_eval_spawn_wait_steps(self, stage):
        if stage == "first":
            return self.eval_spawn_wait_overrides["first"] if self.eval_spawn_wait_overrides["first"] is not None else self.EVAL_FIRST_SPAWN_WAIT_SCENE_STEPS
        if stage == "second":
            return self.eval_spawn_wait_overrides["second"] if self.eval_spawn_wait_overrides["second"] is not None else self.EVAL_SECOND_SPAWN_WAIT_SCENE_STEPS
        if stage == "third":
            return self.eval_spawn_wait_overrides["third"] if self.eval_spawn_wait_overrides["third"] is not None else self.EVAL_THIRD_SPAWN_WAIT_SCENE_STEPS
        raise ValueError(f"Unknown spawn wait stage: {stage}")
    def _eval_spawn_wait_steps_limit(self):
        if self.eval_round_idx == 0:
            return self._resolved_eval_spawn_wait_steps("first")
        if self.eval_round_idx == 1:
            return self._resolved_eval_spawn_wait_steps("second")
        return self._resolved_eval_spawn_wait_steps("third")
    def _eval_post_spawn_settle_steps_limit(self):
        return self.EVAL_POST_SPAWN_SETTLE_SCENE_STEPS
    def _eval_visible_timeout_steps_limit(self):
        configured_steps = int(getattr(self, "EVAL_VISIBLE_TIMEOUT_STEPS", 0))
        if configured_steps > 0:
            return configured_steps
        scene_timestep = float(max(self.scene.get_timestep(), 1e-6))
        return max(1, int(math.ceil(float(self.EVAL_VISIBLE_TIMEOUT) / scene_timestep)))
    def _eval_feedback_steps_limit(self):
        scene_timestep = float(max(self.scene.get_timestep(), 1e-6))
        return max(1, int(math.ceil(float(self.EVAL_RING_FEEDBACK_DURATION) / scene_timestep)))
    def _start_eval_round_feedback(self, hit_success, hole_index):
        feedback_color = self.HOLE_RING_SUCCESS_COLOR if hit_success else self.HOLE_RING_FAILURE_COLOR
        self._set_hole_visual_color(hole_index, feedback_color)
        self.eval_feedback_hole_index = hole_index
        self.eval_feedback_steps_remaining = self._eval_feedback_steps_limit()
        if self.eval_completed_rounds >= self.HIT_COUNT:
            self.eval_feedback_post_terminal_state = (
                "success" if self.successful_hits >= self.EVAL_HIT_SUCCESS_MIN else "fail"
            )
        else:
            self.eval_feedback_post_terminal_state = None
        self._set_eval_phase("round_feedback")
    def _finish_eval_round(self, hit_success, reason=None):
        if self.eval_pending_round_finish is not None:
            return
        if reason is None:
            reason = "contact_hit" if hit_success else "visible_timeout"
        self._record_round_result(hit_success, reason)
        self.eval_pending_round_finish = bool(hit_success)
        self.eval_pending_round_reason = reason
        self.eval_pending_round_hole_index = (
            None if self.current_target_hole is None else int(self.current_target_hole)
        )
    def _finalize_eval_terminal_state(self, terminal_state):
        self.eval_terminal_state = terminal_state
        if terminal_state == "success":
            self.eval_success_hold_steps_remaining = int(self.EVAL_SUCCESS_HOLD_STEPS)
            self.eval_done = self.eval_success_hold_steps_remaining <= 0
            self._set_eval_phase("finished", update_debug=False)
            self._update_debug_info("eval_success_hold")
            return
        self.eval_success_hold_steps_remaining = 0
        self.eval_done = True
        self._set_eval_phase("finished")
    def _apply_pending_eval_round_finish(self):
        if self.eval_pending_round_finish is None:
            return False
        hit_success = bool(self.eval_pending_round_finish)
        feedback_hole_index = self.eval_pending_round_hole_index
        self.eval_pending_round_finish = None
        self.eval_pending_round_reason = None
        self.eval_pending_round_hole_index = None
        self.eval_contact_streak_steps = 0
        self.hit_results.append(hit_success)
        self.successful_hits += int(hit_success)
        self.eval_completed_rounds += 1
        self.eval_visible_action_steps = 0
        self.last_hit_contact = None
        if hit_success:
            self.eval_success_despawn_delay_steps_remaining = int(self.EVAL_SUCCESS_DESPAWN_DELAY_SCENE_STEPS)
            self.eval_feedback_hole_index = feedback_hole_index
            self.eval_feedback_post_terminal_state = None
            self._set_eval_phase("success_despawn_delay")
            return True
        self.eval_success_despawn_delay_steps_remaining = 0
        self._despawn_target()
        self._start_eval_round_feedback(hit_success, feedback_hole_index)
        return True
    def _maybe_activate_eval_rollout(self):
        if not self.eval_mode or self.eval_rollout_active:
            return
        self.eval_rollout_active = True
        self._despawn_target()
        if self._should_remove_hammer_support_on_eval_rollout():
            self._remove_hammer_support()
        self.hit_results = []
        self.successful_hits = 0
        self.round_result_details = []
        self.last_hit_contact = None
        self.hit_contact_debug = []
        self.eval_round_idx = 0
        self.eval_completed_rounds = 0
        self.eval_terminal_state = "pending"
        self.eval_done = False
        self.eval_success = False
        self.eval_phase_steps = 0
        self.eval_visible_action_steps = 0
        self.eval_pending_round_finish = None
        self.eval_pending_round_reason = None
        self.eval_pending_round_hole_index = None
        self.eval_contact_streak_steps = 0
        self.eval_success_hold_steps_remaining = 0
        self.eval_success_despawn_delay_steps_remaining = 0
        self.eval_feedback_hole_index = None
        self.eval_feedback_steps_remaining = 0
        self.eval_feedback_post_terminal_state = None
        self._set_eval_phase("wait_for_grasp")
    def _advance_eval_scheduler(self, *, scene_step=False, action_dt=0.0):
        if not self.eval_rollout_active or self.eval_round_phase in {"inactive", "finished"}:
            return

        if self.eval_round_phase == "wait_for_grasp":
            if self._refresh_grasp_success():
                self._set_eval_phase("pre_spawn_wait")
            return

        if scene_step and self.eval_round_phase == "pre_spawn_wait":
            if self.eval_round_idx >= len(self.selected_hole_indices):
                self._finalize_eval_terminal_state(
                    "success" if self.successful_hits >= self.EVAL_HIT_SUCCESS_MIN else "fail"
                )
                return
            self.eval_phase_steps += 1
            if self.eval_phase_steps >= self._eval_spawn_wait_steps_limit():
                hole_index = self.selected_hole_indices[self.eval_round_idx]
                self._spawn_target(self.eval_round_idx, hole_index)
                self.eval_visible_action_steps = 0
                self.eval_phase_elapsed = 0.0
                self.eval_contact_streak_steps = 0
                self._set_eval_phase("post_spawn_settle")
            return

        if scene_step and self.eval_round_phase == "post_spawn_settle":
            self.eval_phase_steps += 1
            if self.eval_phase_steps >= self._eval_post_spawn_settle_steps_limit():
                self.eval_visible_action_steps = 0
                self.eval_phase_elapsed = 0.0
                self.eval_contact_streak_steps = 0
                self._set_eval_phase("wait_for_contact")
            return

        if scene_step and self.eval_round_phase == "wait_for_contact":
            if self.current_target_actor is not None:
                self.eval_phase_steps += 1
                if self.eval_phase_steps >= self._eval_visible_timeout_steps_limit():
                    self._finish_eval_round(False, reason="visible_timeout")
                    return
            if self._update_eval_contact_streak() > 0:
                self._set_eval_phase("contact_sample", contact_seen=False)
            return

        if action_dt and self.eval_round_phase == "contact_sample":
            self.eval_phase_elapsed += float(action_dt)
            self.eval_contact_seen = self._update_eval_contact_streak() >= self.EVAL_HIT_CONFIRM_STEPS
            if self.eval_contact_seen:
                self._finish_eval_round(True, reason="contact_confirmed")
                return
            if self.eval_phase_elapsed >= self.CONTACT_SAMPLE_TIME:
                self._finish_eval_round(False, reason="contact_window_miss")
            return

        if scene_step and self.eval_round_phase == "success_despawn_delay":
            if self.eval_success_despawn_delay_steps_remaining > 0:
                self.eval_success_despawn_delay_steps_remaining -= 1
            if self.eval_success_despawn_delay_steps_remaining > 0:
                return
            feedback_hole_index = self.eval_feedback_hole_index
            self.eval_success_despawn_delay_steps_remaining = 0
            self._despawn_target()
            self._start_eval_round_feedback(True, feedback_hole_index)
            return

        if scene_step and self.eval_round_phase == "round_feedback":
            if self.eval_feedback_steps_remaining > 0:
                self.eval_feedback_steps_remaining -= 1
            if self.eval_feedback_steps_remaining > 0:
                return
            if self.eval_feedback_hole_index is not None:
                self._reset_hole_visual_color(self.eval_feedback_hole_index)
            self.eval_feedback_hole_index = None
            self.eval_success_despawn_delay_steps_remaining = 0
            terminal_state = self.eval_feedback_post_terminal_state
            self.eval_feedback_post_terminal_state = None
            if terminal_state is not None:
                self._finalize_eval_terminal_state(terminal_state)
                self._finalize_episode_result_info()
                print(
                    f"Whack-a-mole result | hits: {self.successful_hits}/{self.HIT_COUNT} | "
                    f"hit_results: {self.hit_results} | final: {self.eval_terminal_state}"
                )
                return
            self.eval_round_idx += 1
            self._set_eval_phase("pre_spawn_wait")
    def get_obs(self):
        obs = super().get_obs()
        self._maybe_activate_eval_rollout()
        if self._apply_pending_eval_round_finish():
            return obs
        if self.eval_rollout_active:
            self._advance_eval_scheduler(scene_step=False)
            self._apply_pending_eval_round_finish()
        return obs
    def take_action(self, action, action_type='qpos'):
        self.eval_rollout_in_take_action = True
        try:
            return super().take_action(action, action_type=action_type)
        finally:
            self.eval_rollout_in_take_action = False
    def take_action_fixed_dt(self, action, action_type='qpos', dt=None):
        self.eval_rollout_in_take_action = True
        try:
            return super().take_action_fixed_dt(
                action,
                action_type=action_type,
                dt=dt,
            )
        finally:
            self.eval_rollout_in_take_action = False
    def load_actors(self):
        self.hole_group_side = "center"
        self.hammer_side = self.FIXED_HAMMER_SIDE
        self.active_arm_tag = ArmTag("right")
        self.hole_group_center, self.hole_centers = self._sample_reachable_hole_group_pose(self.active_arm_tag)
        self.selected_hole_indices = [int(v) for v in np.random.randint(0, len(self.HOLE_LAYOUT_LOCAL), size=self.HIT_COUNT)]

        self._build_hole_visuals()

        self.hammer = create_actor(
            scene=self,
            pose=self._sample_hammer_pose(),
            modelname="020_hammer",
            convex=True,
            model_id=0,
        )
        self.hammer.set_mass(self.HAMMER_MASS)
        self._create_hammer_support()

        self._create_round_targets()

        self.add_prohibit_area(self.hammer, padding=0.10)
        self.prohibited_area.append(
            [
                float(np.min(self.hole_centers[:, 0]) - self.HOLE_OUTER_RADIUS - 0.03),
                float(np.min(self.hole_centers[:, 1]) - self.HOLE_OUTER_RADIUS - 0.03),
                float(np.max(self.hole_centers[:, 0]) + self.HOLE_OUTER_RADIUS + 0.03),
                float(np.max(self.hole_centers[:, 1]) + self.HOLE_OUTER_RADIUS + 0.03),
            ]
        )

        self.set_key_objects({"hammer": self.hammer})
    def check_success(self):
        if (
            self.eval_mode
            and self.eval_rollout_active
            and (
                self.eval_rollout_in_take_action
                or getattr(self, "eval_latency_catchup_active", False)
            )
        ):
            self._refresh_grasp_success()
            self._advance_eval_scheduler(scene_step=True, action_dt=self.scene.get_timestep())
        if not self.plan_success:
            self._dump_episode_diagnostics()
            return False
        if self.eval_rollout_active:
            if (
                self.eval_terminal_state == "success"
                and self.eval_completed_rounds >= self.HIT_COUNT
                and self.grasp_success
            ):
                if self.eval_success_hold_steps_remaining > 0:
                    self.eval_success_hold_steps_remaining -= 1
                    return False
                self.eval_done = True
                self._dump_episode_diagnostics()
                return True
            if self.eval_terminal_state == "fail":
                self._append_episode_failure_reason(
                    "eval_hit_count_below_threshold",
                    successful_hits=int(self.successful_hits),
                    required_hits=int(self.EVAL_HIT_SUCCESS_MIN),
                )
                self._dump_episode_diagnostics()
            return False
        success = bool(self.grasp_success and self.successful_hits >= self.HIT_SUCCESS_MIN)
        if not self.grasp_success:
            self._append_episode_failure_reason(
                "grasp_not_successful_at_final_check",
                successful_hits=int(self.successful_hits),
                required_hits=int(self.HIT_SUCCESS_MIN),
            )
        if self.successful_hits < self.HIT_SUCCESS_MIN:
            self._append_episode_failure_reason(
                "hit_count_below_threshold",
                successful_hits=int(self.successful_hits),
                required_hits=int(self.HIT_SUCCESS_MIN),
            )
        self._dump_episode_diagnostics()
        return success
    SUPPORT_GRASP_STABILIZE_WAIT = 0.20
    SUPPORT_POST_LIFT_WAIT = 0.15
    EVAL_HIT_SUCCESS_MIN = 3
    EVAL_HIT_CONFIRM_STEPS = 2
    CONTACT_SAMPLE_TIME = 0.30
    EVAL_PROXIMITY_HIT_MAX_ABOVE_TARGET = 0.005
    EVAL_TARGET_TOP_XY_EPSILON = 0.001
    EVAL_TARGET_TOP_CONTACT_EDGE_MARGIN = 0.004
    EVAL_FIRST_SPAWN_WAIT_SCENE_STEPS = (
        EVAL_FIRST_SPAWN_WAIT_SCENE_STEPS + 75
    )
    EVAL_SECOND_SPAWN_WAIT_SCENE_STEPS = (
        EVAL_SECOND_SPAWN_WAIT_SCENE_STEPS + 40
    )
    EVAL_THIRD_SPAWN_WAIT_SCENE_STEPS = (
        EVAL_THIRD_SPAWN_WAIT_SCENE_STEPS + 40
    )
    EVAL_VISIBLE_TIMEOUT_STEPS = EVAL_VISIBLE_TIMEOUT_STEPS + 150
    HIT_CONTACT_RADIUS = HIT_CONTACT_RADIUS * 1.25
    HIT_TARGET_XY_MARGIN_SCALE = 0.75
    HIT_TARGET_Z_TOLERANCE_SCALE = (
        HIT_TARGET_Z_TOLERANCE_SCALE * 1.5
    )
    HIT_DESCENDING_VELOCITY_Z = 0.01
    HIT_TIP_ABOVE_TARGET_MAX = HIT_TIP_ABOVE_TARGET_MAX * 1.5
    HIT_TIP_BELOW_TARGET_MAX = HIT_TIP_BELOW_TARGET_MAX * 1.5
    def _easy_setup_demo(self, **kwargs):
        self._base_setup_demo(**kwargs)
        self.eval_current_hit_source = None
        self.eval_last_hit_source = None
        self.eval_last_proximity_hit = None
        self.eval_contact_hit_rounds = 0
        self.eval_proximity_hit_rounds = 0
    def _json_safe(self, value):
        if value is None or isinstance(value, (bool, int, float, str)):
            return value
        if isinstance(value, dict):
            return {str(key): self._json_safe(val) for key, val in value.items()}
        if isinstance(value, (list, tuple, set)):
            return [self._json_safe(item) for item in value]

        tolist = getattr(value, "tolist", None)
        if callable(tolist):
            try:
                return self._json_safe(tolist())
            except Exception:
                pass

        item = getattr(value, "item", None)
        if callable(item):
            try:
                return self._json_safe(item())
            except Exception:
                pass

        if hasattr(value, "p") and hasattr(value, "q"):
            try:
                return {
                    "p": self._json_safe(value.p),
                    "q": self._json_safe(value.q),
                }
            except Exception:
                pass

        return repr(value)
    def _get_eval_target_top_metrics(self):
        if self.current_target_actor is None or self.current_target_index is None:
            return None

        hammer_hit_pose = self.hammer.get_functional_point(0, "pose")
        hammer_hit_point = np.asarray(hammer_hit_pose.p, dtype=np.float64)
        target_top_pose = self._get_target_hit_pose(self.current_target_index)
        target_top_point = np.asarray(target_top_pose.p, dtype=np.float64)
        target_actor_pose = self.current_target_actor.get_pose()
        target_top_z = float(target_actor_pose.p[2] + self.target_half_heights[self.current_target_index])
        half_size_x = float(self.current_target_spec["half_size"][0])
        half_size_y = float(self.current_target_spec["half_size"][1])
        legacy_center_margin = max(
            self.HIT_TARGET_XY_MIN_MARGIN,
            half_size_x,
            half_size_y,
        ) * self.HIT_TARGET_XY_MARGIN_SCALE
        tip_dx = float(hammer_hit_point[0] - target_top_point[0])
        tip_dy = float(hammer_hit_point[1] - target_top_point[1])
        tip_abs_dx = abs(tip_dx)
        tip_abs_dy = abs(tip_dy)
        tip_inside_target_x = bool(tip_abs_dx <= half_size_x + self.EVAL_TARGET_TOP_XY_EPSILON)
        tip_inside_target_y = bool(tip_abs_dy <= half_size_y + self.EVAL_TARGET_TOP_XY_EPSILON)

        tip_contact_edge_inside_target_x = bool(tip_abs_dx <= half_size_x + self.EVAL_TARGET_TOP_CONTACT_EDGE_MARGIN)
        tip_contact_edge_inside_target_y = bool(tip_abs_dy <= half_size_y + self.EVAL_TARGET_TOP_CONTACT_EDGE_MARGIN)

        return {
            "hammer_hit_point": hammer_hit_point,
            "target_top_point": target_top_point,
            "target_top_z": target_top_z,
            "half_size_x": half_size_x,
            "half_size_y": half_size_y,
            "legacy_center_margin": float(legacy_center_margin),
            "hammer_tip_xy_offset": float(np.linalg.norm(hammer_hit_point[:2] - target_top_point[:2])),
            "hammer_tip_z_offset": float(hammer_hit_point[2] - target_top_z),
            "tip_dx": tip_dx,
            "tip_dy": tip_dy,
            "tip_abs_dx": tip_abs_dx,
            "tip_abs_dy": tip_abs_dy,
            "tip_inside_target_x": tip_inside_target_x,
            "tip_inside_target_y": tip_inside_target_y,
            "tip_inside_target_top_footprint": bool(tip_inside_target_x and tip_inside_target_y),
            "tip_contact_edge_inside_target_x": tip_contact_edge_inside_target_x,
            "tip_contact_edge_inside_target_y": tip_contact_edge_inside_target_y,
            "tip_contact_edge_inside_target_top_footprint": bool(
                tip_contact_edge_inside_target_x and tip_contact_edge_inside_target_y
            ),
        }
    def _get_eval_contact_hit_debug(self):
        metrics = self._get_eval_target_top_metrics()
        if metrics is None:
            return None

        hammer_velocity = self._get_actor_linear_velocity(self.hammer)
        hammer_velocity_z = None if hammer_velocity is None else float(hammer_velocity[2])
        hammer_is_descending = hammer_velocity_z is None or hammer_velocity_z <= self.HIT_DESCENDING_VELOCITY_Z
        target_top_tolerance = max(
            self.HIT_TARGET_Z_MIN_TOLERANCE,
            float(self.current_target_spec["half_size"][2]) * self.HIT_TARGET_Z_TOLERANCE_SCALE,
        )
        hammer_contact_radius = float(self.HIT_CONTACT_RADIUS)
        target_name = self.current_target_actor.get_name()
        hammer_name = self.hammer.get_name()

        last_failure = None
        contacts = self.scene.get_contacts()
        for contact in contacts:
            body0_name = contact.bodies[0].entity.name
            body1_name = contact.bodies[1].entity.name
            if not ((body0_name == hammer_name and body1_name == target_name) or (body0_name == target_name and body1_name == hammer_name)):
                continue
            for point in contact.points:
                contact_position = np.asarray(point.position, dtype=np.float64)
                contact_dx = float(contact_position[0] - metrics["target_top_point"][0])
                contact_dy = float(contact_position[1] - metrics["target_top_point"][1])
                contact_abs_dx = abs(contact_dx)
                contact_abs_dy = abs(contact_dy)
                contact_inside_target_x = bool(contact_abs_dx <= metrics["half_size_x"] + self.EVAL_TARGET_TOP_XY_EPSILON)
                contact_inside_target_y = bool(contact_abs_dy <= metrics["half_size_y"] + self.EVAL_TARGET_TOP_XY_EPSILON)
                contact_inside_target_top_footprint = bool(contact_inside_target_x and contact_inside_target_y)
                contact_edge_inside_target_x = bool(contact_abs_dx <= metrics["half_size_x"] + self.EVAL_TARGET_TOP_CONTACT_EDGE_MARGIN)
                contact_edge_inside_target_y = bool(contact_abs_dy <= metrics["half_size_y"] + self.EVAL_TARGET_TOP_CONTACT_EDGE_MARGIN)
                contact_edge_inside_target_top_footprint = bool(
                    contact_edge_inside_target_x and contact_edge_inside_target_y
                )
                contact_z_offset = abs(float(contact_position[2] - metrics["target_top_z"]))
                hammer_distance = float(np.linalg.norm(contact_position - metrics["hammer_hit_point"]))
                checks = {
                    "has_hammer_target_contact": True,
                    "hammer_distance": bool(hammer_distance <= hammer_contact_radius),
                    "contact_inside_target_x": contact_inside_target_x,
                    "contact_inside_target_y": contact_inside_target_y,
                    "contact_inside_target_top_footprint": contact_inside_target_top_footprint,
                    "contact_edge_inside_target_x": contact_edge_inside_target_x,
                    "contact_edge_inside_target_y": contact_edge_inside_target_y,
                    "contact_edge_inside_target_top_footprint": contact_edge_inside_target_top_footprint,
                    "tip_inside_target_x": bool(metrics["tip_inside_target_x"]),
                    "tip_inside_target_y": bool(metrics["tip_inside_target_y"]),
                    "tip_inside_target_top_footprint": bool(metrics["tip_inside_target_top_footprint"]),
                    "tip_contact_edge_inside_target_x": bool(metrics["tip_contact_edge_inside_target_x"]),
                    "tip_contact_edge_inside_target_y": bool(metrics["tip_contact_edge_inside_target_y"]),
                    "tip_contact_edge_inside_target_top_footprint": bool(metrics["tip_contact_edge_inside_target_top_footprint"]),
                    "contact_near_target_top_z": bool(contact_z_offset <= target_top_tolerance),
                    "hammer_is_descending": bool(hammer_is_descending),
                    "legacy_center_margin_passed": bool(metrics["hammer_tip_xy_offset"] <= metrics["legacy_center_margin"]),
                }
                failure_reasons = []
                if not checks["hammer_distance"]:
                    failure_reasons.append("hammer_distance")
                if not checks["contact_edge_inside_target_x"]:
                    failure_reasons.append("contact_outside_target_x")
                if not checks["contact_edge_inside_target_y"]:
                    failure_reasons.append("contact_outside_target_y")
                if not checks["tip_contact_edge_inside_target_x"]:
                    failure_reasons.append("tip_outside_target_x")
                if not checks["tip_contact_edge_inside_target_y"]:
                    failure_reasons.append("tip_outside_target_y")
                if not checks["contact_near_target_top_z"]:
                    failure_reasons.append("contact_not_on_target_top_band")
                if not checks["hammer_is_descending"]:
                    failure_reasons.append("hammer_not_descending")

                payload = {
                    "hit_source": "contact",
                    "round_index": int(self.current_target_index),
                    "contact_position": contact_position.tolist(),
                    "hammer_hit_pose": metrics["hammer_hit_point"].tolist(),
                    "target_top_point": metrics["target_top_point"].tolist(),
                    "target_top_z": float(metrics["target_top_z"]),
                    "target_half_size": [float(metrics["half_size_x"]), float(metrics["half_size_y"])],
                    "hammer_distance": hammer_distance,
                    "contact_z_offset": contact_z_offset,
                    "hammer_velocity_z": hammer_velocity_z,
                    "hammer_is_descending": bool(hammer_is_descending),
                    "hammer_tip_xy_offset": float(metrics["hammer_tip_xy_offset"]),
                    "hammer_tip_z_offset": float(metrics["hammer_tip_z_offset"]),
                    "legacy_center_margin": float(metrics["legacy_center_margin"]),
                    "tip_dx": float(metrics["tip_dx"]),
                    "tip_dy": float(metrics["tip_dy"]),
                    "tip_abs_dx": float(metrics["tip_abs_dx"]),
                    "tip_abs_dy": float(metrics["tip_abs_dy"]),
                    "tip_inside_target_x": bool(metrics["tip_inside_target_x"]),
                    "tip_inside_target_y": bool(metrics["tip_inside_target_y"]),
                    "tip_inside_target_top_footprint": bool(metrics["tip_inside_target_top_footprint"]),
                    "tip_contact_edge_inside_target_x": bool(metrics["tip_contact_edge_inside_target_x"]),
                    "tip_contact_edge_inside_target_y": bool(metrics["tip_contact_edge_inside_target_y"]),
                    "tip_contact_edge_inside_target_top_footprint": bool(metrics["tip_contact_edge_inside_target_top_footprint"]),
                    "contact_dx": contact_dx,
                    "contact_dy": contact_dy,
                    "contact_abs_dx": contact_abs_dx,
                    "contact_abs_dy": contact_abs_dy,
                    "contact_inside_target_x": contact_inside_target_x,
                    "contact_inside_target_y": contact_inside_target_y,
                    "contact_inside_target_top_footprint": contact_inside_target_top_footprint,
                    "contact_edge_inside_target_x": contact_edge_inside_target_x,
                    "contact_edge_inside_target_y": contact_edge_inside_target_y,
                    "contact_edge_inside_target_top_footprint": contact_edge_inside_target_top_footprint,
                    "physics_contact_present": True,
                    "is_precise": bool(not failure_reasons),
                    "is_proximity": False,
                    "checks": checks,
                    "failure_reasons": failure_reasons,
                    "grasp_success": bool(getattr(self, "grasp_success", False)),
                }
                self.hit_contact_debug.append(payload)
                if not failure_reasons:
                    self.eval_last_proximity_hit = None
                    return payload
                last_failure = payload

        if last_failure is not None:
            self.eval_last_proximity_hit = None
            self.last_round_diagnostic = last_failure
        return None
    def _get_eval_proximity_hit_debug(self):
        metrics = self._get_eval_target_top_metrics()
        if metrics is None:
            return None

        checks = {
            "target_exists": True,
            "tip_inside_target_x": bool(metrics["tip_inside_target_x"]),
            "tip_inside_target_y": bool(metrics["tip_inside_target_y"]),
            "tip_inside_target_top_footprint": bool(metrics["tip_inside_target_top_footprint"]),
            "tip_contact_edge_inside_target_x": bool(metrics["tip_contact_edge_inside_target_x"]),
            "tip_contact_edge_inside_target_y": bool(metrics["tip_contact_edge_inside_target_y"]),
            "tip_contact_edge_inside_target_top_footprint": bool(metrics["tip_contact_edge_inside_target_top_footprint"]),
            "tip_above_target": bool(metrics["hammer_tip_z_offset"] >= 0.0),
            "tip_within_proximity_height": bool(metrics["hammer_tip_z_offset"] <= self.EVAL_PROXIMITY_HIT_MAX_ABOVE_TARGET),
            "legacy_center_margin_passed": bool(metrics["hammer_tip_xy_offset"] <= metrics["legacy_center_margin"]),
        }
        failure_reasons = []
        if not checks["tip_contact_edge_inside_target_x"]:
            failure_reasons.append("tip_outside_target_x")
        if not checks["tip_contact_edge_inside_target_y"]:
            failure_reasons.append("tip_outside_target_y")
        if not checks["tip_above_target"]:
            failure_reasons.append("tip_below_target_top")
        if not checks["tip_within_proximity_height"]:
            failure_reasons.append("tip_above_proximity_height")
        if failure_reasons:
            self.eval_last_proximity_hit = {
                "hit_source": "proximity",
                "round_index": int(self.current_target_index),
                "hammer_hit_pose": metrics["hammer_hit_point"].tolist(),
                "target_top_point": metrics["target_top_point"].tolist(),
                "target_top_z": float(metrics["target_top_z"]),
                "target_half_size": [float(metrics["half_size_x"]), float(metrics["half_size_y"])],
                "hammer_tip_xy_offset": float(metrics["hammer_tip_xy_offset"]),
                "hammer_tip_z_offset": float(metrics["hammer_tip_z_offset"]),
                "legacy_center_margin": float(metrics["legacy_center_margin"]),
                "tip_dx": float(metrics["tip_dx"]),
                "tip_dy": float(metrics["tip_dy"]),
                "tip_abs_dx": float(metrics["tip_abs_dx"]),
                "tip_abs_dy": float(metrics["tip_abs_dy"]),
                "tip_contact_edge_inside_target_x": bool(metrics["tip_contact_edge_inside_target_x"]),
                "tip_contact_edge_inside_target_y": bool(metrics["tip_contact_edge_inside_target_y"]),
                "tip_contact_edge_inside_target_top_footprint": bool(metrics["tip_contact_edge_inside_target_top_footprint"]),
                "physics_contact_present": False,
                "is_precise": False,
                "is_proximity": True,
                "checks": checks,
                "failure_reasons": failure_reasons,
                "grasp_success": bool(getattr(self, "grasp_success", False)),
            }
            return None

        return {
            "hit_source": "proximity",
            "round_index": int(self.current_target_index),
            "contact_position": metrics["hammer_hit_point"].tolist(),
            "hammer_hit_pose": metrics["hammer_hit_point"].tolist(),
            "target_top_point": metrics["target_top_point"].tolist(),
            "target_top_z": float(metrics["target_top_z"]),
            "target_half_size": [float(metrics["half_size_x"]), float(metrics["half_size_y"])],
            "hammer_tip_xy_offset": float(metrics["hammer_tip_xy_offset"]),
            "hammer_tip_z_offset": float(metrics["hammer_tip_z_offset"]),
            "legacy_center_margin": float(metrics["legacy_center_margin"]),
            "tip_dx": float(metrics["tip_dx"]),
            "tip_dy": float(metrics["tip_dy"]),
            "tip_abs_dx": float(metrics["tip_abs_dx"]),
            "tip_abs_dy": float(metrics["tip_abs_dy"]),
            "tip_inside_target_x": bool(metrics["tip_inside_target_x"]),
            "tip_inside_target_y": bool(metrics["tip_inside_target_y"]),
            "tip_inside_target_top_footprint": bool(metrics["tip_inside_target_top_footprint"]),
            "tip_contact_edge_inside_target_x": bool(metrics["tip_contact_edge_inside_target_x"]),
            "tip_contact_edge_inside_target_y": bool(metrics["tip_contact_edge_inside_target_y"]),
            "tip_contact_edge_inside_target_top_footprint": bool(metrics["tip_contact_edge_inside_target_top_footprint"]),
            "physics_contact_present": False,
            "is_precise": False,
            "is_proximity": True,
            "checks": checks,
            "failure_reasons": [],
            "grasp_success": bool(getattr(self, "grasp_success", False)),
        }
    def _current_eval_target_hit(self):
        if not self._refresh_grasp_success():
            self.eval_current_hit_source = None
            return False

        contact_hit = self._get_eval_contact_hit_debug()
        if contact_hit is not None:
            self.eval_current_hit_source = "contact"
            self.eval_last_hit_source = "contact"
            self.last_hit_contact = contact_hit
            self.last_round_diagnostic = contact_hit
            self.eval_last_proximity_hit = None
            return True

        proximity_hit = self._get_eval_proximity_hit_debug()
        if proximity_hit is not None:
            self.eval_current_hit_source = "proximity"
            self.eval_last_hit_source = "proximity"
            self.eval_last_proximity_hit = proximity_hit
            self.last_hit_contact = proximity_hit
            self.last_round_diagnostic = proximity_hit
            return True

        self.eval_current_hit_source = None
        return False
    def _record_round_result(self, hit_success, reason):
        hit_source = self.eval_current_hit_source if hit_success else None
        diag = self.eval_last_proximity_hit if (not hit_success and self.eval_last_proximity_hit is not None) else getattr(self, "last_round_diagnostic", None)
        diag_checks = {} if diag is None else self._json_safe(diag.get("checks", {}))
        diag_failures = [] if diag is None else self._json_safe(diag.get("failure_reasons", []))
        detail = {
            "round_index": int(self.eval_completed_rounds),
            "hole_index": (None if self.current_target_hole is None else int(self.current_target_hole)),
            "hit": bool(hit_success),
            "reason": reason,
            "contact": self.last_hit_contact,
            "hit_source": hit_source,
            "contact_hit": bool(hit_success and hit_source == "contact"),
            "proximity_hit": bool(hit_success and hit_source == "proximity"),
            "checks": diag_checks,
            "failure_reasons": diag_failures,
            "grasp_success": bool(getattr(self, "grasp_success", False)),
            "failed_due_to_xy": bool(any(
                failure in {
                    "tip_outside_target_x",
                    "tip_outside_target_y",
                    "contact_outside_target_x",
                    "contact_outside_target_y",
                }
                for failure in diag_failures
            )),
            "failed_due_to_height": bool(any(
                failure in {
                    "tip_below_target_top",
                    "tip_above_proximity_height",
                    "contact_not_on_target_top_band",
                }
                for failure in diag_failures
            )),
            "failed_due_to_grasp": bool(not getattr(self, "grasp_success", False)),
        }
        self.round_result_details.append(detail)
        if hit_success and hit_source == "contact":
            self.eval_contact_hit_rounds += 1
        if hit_success and hit_source == "proximity":
            self.eval_proximity_hit_rounds += 1
        self.eval_last_hit_source = hit_source if hit_success else self.eval_last_hit_source
        self.eval_current_hit_source = None
    def export_episode_debug_json(self):
        if not self.eval_mode:
            return None
        eval_video_path = getattr(self, "eval_video_path", None)
        if eval_video_path is None:
            return None

        eval_terminal_state = getattr(self, "eval_terminal_state", None)
        if eval_terminal_state == "success":
            eval_video_result_tag = "task_success"
        elif eval_terminal_state == "fail":
            eval_video_result_tag = "task_fail"
        else:
            eval_video_result_tag = "pending"

        payload = {
            "task_name": self.task_name,
            "test_num": int(getattr(self, "test_num", -1)),
            "eval_terminal_state": eval_terminal_state,
            "eval_video_result_tag": eval_video_result_tag,
            "eval_done": bool(getattr(self, "eval_done", False)),
            "plan_success": bool(getattr(self, "plan_success", False)),
            "grasp_success": bool(getattr(self, "grasp_success", False)),
            "successful_hits": int(getattr(self, "successful_hits", 0)),
            "eval_hit_success_min": int(getattr(self, "EVAL_HIT_SUCCESS_MIN", 0)),
            "hit_success_min": int(getattr(self, "HIT_SUCCESS_MIN", 0)),
            "hit_count": int(getattr(self, "HIT_COUNT", 0)),
            "hit_results": self._json_safe(getattr(self, "hit_results", [])),
            "selected_holes": self._json_safe(getattr(self, "selected_hole_indices", [])),
            "eval_round_phase": getattr(self, "eval_round_phase", None),
            "eval_round_idx": int(getattr(self, "eval_round_idx", 0)),
            "eval_completed_rounds": int(getattr(self, "eval_completed_rounds", 0)),
            "eval_phase_elapsed": float(getattr(self, "eval_phase_elapsed", 0.0)),
            "eval_phase_steps": int(getattr(self, "eval_phase_steps", 0)),
            "eval_contact_seen": bool(getattr(self, "eval_contact_seen", False)),
            "eval_contact_streak_steps": int(getattr(self, "eval_contact_streak_steps", 0)),
            "eval_pending_round_finish": self._json_safe(getattr(self, "eval_pending_round_finish", None)),
            "eval_current_hit_source": getattr(self, "eval_current_hit_source", None),
            "eval_last_hit_source": getattr(self, "eval_last_hit_source", None),
            "eval_contact_hit_rounds": int(getattr(self, "eval_contact_hit_rounds", 0)),
            "eval_proximity_hit_rounds": int(getattr(self, "eval_proximity_hit_rounds", 0)),
            "eval_last_proximity_hit": self._json_safe(getattr(self, "eval_last_proximity_hit", None)),
            "last_hit_contact": self._json_safe(getattr(self, "last_hit_contact", None)),
            "round_result_details": self._json_safe(getattr(self, "round_result_details", [])),
            "round_diagnostics": self._json_safe(getattr(self, "round_diagnostics", [])),
            "episode_failure_reasons": self._json_safe(getattr(self, "episode_failure_reasons", [])),
            "hit_contact_debug": self._json_safe(getattr(self, "hit_contact_debug", [])),
            "thresholds": {
                "eval_hit_confirm_steps": int(getattr(self, "EVAL_HIT_CONFIRM_STEPS", 0)),
                "contact_sample_time": float(getattr(self, "CONTACT_SAMPLE_TIME", 0.0)),
                "hit_contact_radius": float(getattr(self, "HIT_CONTACT_RADIUS", 0.0)),
                "hit_target_xy_margin_scale": float(getattr(self, "HIT_TARGET_XY_MARGIN_SCALE", 0.0)),
                "hit_target_z_tolerance_scale": float(getattr(self, "HIT_TARGET_Z_TOLERANCE_SCALE", 0.0)),
                "hit_descending_velocity_z": float(getattr(self, "HIT_DESCENDING_VELOCITY_Z", 0.0)),
                "hit_tip_above_target_max": float(getattr(self, "HIT_TIP_ABOVE_TARGET_MAX", 0.0)),
                "hit_tip_below_target_max": float(getattr(self, "HIT_TIP_BELOW_TARGET_MAX", 0.0)),
                "eval_first_spawn_wait_scene_steps": int(self._resolved_eval_spawn_wait_steps("first")),
                "eval_second_spawn_wait_scene_steps": int(self._resolved_eval_spawn_wait_steps("second")),
                "eval_third_spawn_wait_scene_steps": int(self._resolved_eval_spawn_wait_steps("third")),
                "eval_visible_timeout_steps": int(getattr(self, "EVAL_VISIBLE_TIMEOUT_STEPS", 0)),
                "eval_proximity_hit_max_above_target": float(getattr(self, "EVAL_PROXIMITY_HIT_MAX_ABOVE_TARGET", 0.0)),
                "eval_xy_acceptance_mode": "target_top_footprint_with_contact_edge_margin",
                "eval_target_top_xy_epsilon": float(getattr(self, "EVAL_TARGET_TOP_XY_EPSILON", 0.0)),
                "eval_target_top_contact_edge_margin": float(getattr(self, "EVAL_TARGET_TOP_CONTACT_EDGE_MARGIN", 0.0)),
            },
            "info": self._json_safe(getattr(self, "info", {})),
        }

        json_path = os.path.join(
            str(eval_video_path),
            f"episode{int(getattr(self, 'test_num', -1))}.json",
        )
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        return json_path
    def play_once(self):
        self.ready_pose = self._get_ready_pose(self.active_arm_tag)
        self.final_pose = self.ready_pose

        self._update_debug_info("grasp_hammer")
        self.move(self._build_hammer_grasp_action(self.active_arm_tag))
        if not self.plan_success:
            self._handle_failure_after_threshold("grasp_hammer_failed")
            return self.info

        self._update_debug_info("stabilize_grasp_with_support")
        self.wait(self.SUPPORT_GRASP_STABILIZE_WAIT)

        self._update_debug_info("lift_hammer")
        self.move(self.move_by_displacement(self.active_arm_tag, z=self.HAMMER_LIFT_Z, move_axis="arm"))
        if not self.plan_success:
            self._handle_failure_after_threshold("lift_hammer_failed")
            return self.info

        self._update_debug_info("stabilize_lift_with_support")
        self.wait(self.SUPPORT_POST_LIFT_WAIT)
        self._remove_hammer_support()

        hammer_height = float(self.hammer.get_pose().p[2])
        self.grasp_success = hammer_height > self._table_surface_z() + self.HAMMER_GRASP_HEIGHT_MARGIN
        if not self.grasp_success:
            self._append_episode_failure_reason(
                "grasp_height_below_threshold",
                hammer_height=hammer_height,
                threshold=float(self._table_surface_z() + self.HAMMER_GRASP_HEIGHT_MARGIN),
            )

        self._update_debug_info("move_ready_pose")
        self.move(self.move_to_pose(self.active_arm_tag, self.ready_pose))
        if not self.plan_success:
            self._handle_failure_after_threshold("move_ready_pose_failed")
            return self.info

        for round_idx, hole_index in enumerate(self.selected_hole_indices):
            self._update_debug_info(f"wait_round_{round_idx}")
            self.wait(self.PRE_SPAWN_WAIT)

            self._update_debug_info(f"spawn_round_{round_idx}")
            self._spawn_target(round_idx, hole_index)
            self.wait(self.POST_SPAWN_SETTLE)

            target_pose = self._get_target_hit_pose(round_idx)
            pre_hit_pose = self._get_pre_hit_pose(self.active_arm_tag, target_pose)
            self.last_pre_hit_pose = pre_hit_pose
            self._update_debug_info(f"approach_round_{round_idx}")
            self.move(self.move_to_pose(self.active_arm_tag, pre_hit_pose))
            if not self.plan_success:
                self._handle_failure_after_threshold(f"approach_round_{round_idx}_failed")
                return self.info

            self._update_debug_info(f"hit_round_{round_idx}")
            self.move(
                self.move_by_displacement(
                    self.active_arm_tag,
                    z=-self.HIT_DRIVE_DISTANCE,
                    move_axis="world",
                )
            )
            if not self.plan_success:
                self._handle_failure_after_threshold(f"hit_round_{round_idx}_failed")
                return self.info

            hit_success = self._check_contact_window(self.CONTACT_SAMPLE_TIME)
            self.hit_results.append(bool(hit_success))
            self.successful_hits += int(hit_success)
            self._update_debug_info(f"post_contact_round_{round_idx}")

            self._update_debug_info(f"retract_round_{round_idx}")
            self.move(self.move_by_displacement(self.active_arm_tag, z=self.HIT_RETRACT_Z, move_axis="arm"))
            if not self.plan_success:
                self._handle_failure_after_threshold(f"retract_round_{round_idx}_failed")
                return self.info

            self._despawn_target()
            self._update_debug_info(f"return_ready_round_{round_idx}")
            self.move(self.move_to_pose(self.active_arm_tag, self.ready_pose))
            if not self.plan_success:
                self._handle_failure_after_threshold(f"return_ready_round_{round_idx}_failed")
                return self.info

        self._update_debug_info("final_side_pose")
        self.move(self.move_to_pose(self.active_arm_tag, self.final_pose))
        if not self.plan_success:
            self._handle_failure_after_threshold("final_side_pose_failed")

        self.info["info"] = {
            "{A}": "020_hammer/base0",
            "{a}": str(self.active_arm_tag),
        }
        self._update_debug_info("finished")
        return self.info
    TARGET_BASE_HALF_SIZE = np.array([0.025, 0.025, 0.025], dtype=np.float64)
    TARGET_SIZE_SCALE_RANGE = (1.0, 1.0)
    VISUAL_OBS_CAMERA_NAME = "head_camera_obs"
    VISUAL_OBS_CAMERA_POSITION = [-0.032, 0.45, 1.35]
    VISUAL_OBS_CAMERA_FORWARD = [0.0, -0.6, -0.8]
    VISUAL_OBS_CAMERA_LEFT = [1.0, 0.0, 0.0]
    VISUAL_OBS_CAMERA_TYPE = "D435"
    VISUAL_OBS_CAMERA_NEAR = 0.1
    VISUAL_OBS_CAMERA_FAR = 100.0
    TARGET_COLORS = [
        (0.16, 0.53, 0.89),
    ]
    def setup_demo(self, **kwargs):
        self._easy_setup_demo(**kwargs)
        self.visual_obs_camera_name = self.VISUAL_OBS_CAMERA_NAME
        self.visual_obs_camera_enabled = bool(self.eval_mode)
        self.eval_visual_obs_camera_entity = None
        self.eval_visual_obs_video_ffmpeg = None
        self.eval_visual_obs_video_capture_enabled = False
        self.eval_visual_obs_video_frame_count = 0
        self.eval_visual_obs_video_last_capture_scene_step = None
    def _get_visual_obs_camera_name(self):
        return self.VISUAL_OBS_CAMERA_NAME
    def _get_visual_obs_camera_info(self):
        return {
            "name": self._get_visual_obs_camera_name(),
            "type": self.VISUAL_OBS_CAMERA_TYPE,
            "position": list(self.VISUAL_OBS_CAMERA_POSITION),
            "forward": list(self.VISUAL_OBS_CAMERA_FORWARD),
            "left": list(self.VISUAL_OBS_CAMERA_LEFT),
        }
    def _ensure_visual_obs_camera(self):
        camera_entity = getattr(self, "eval_visual_obs_camera_entity", None)
        if camera_entity is not None:
            return camera_entity
        if not getattr(self, "eval_mode", False):
            return None

        camera_info = self._get_visual_obs_camera_info()
        camera_type = camera_info.get("type", "D435")
        camera_config_path = os.path.join(CONFIGS_PATH, "_camera_config.yml")
        with open(camera_config_path, "r", encoding="utf-8") as f:
            camera_args = yaml.load(f.read(), Loader=yaml.FullLoader)
        camera_config = camera_args[camera_type]

        cam_pos = np.asarray(camera_info["position"], dtype=np.float64)
        cam_forward = np.asarray(camera_info["forward"], dtype=np.float64)
        cam_left = np.asarray(camera_info["left"], dtype=np.float64)
        cam_forward = cam_forward / np.linalg.norm(cam_forward)
        cam_left = cam_left / np.linalg.norm(cam_left)
        cam_up = np.cross(cam_forward, cam_left)
        cam_up = cam_up / np.linalg.norm(cam_up)

        mat44 = np.eye(4)
        mat44[:3, :3] = np.stack([cam_forward, cam_left, cam_up], axis=1)
        mat44[:3, 3] = cam_pos

        camera_entity = self.scene.add_camera(
            name=camera_info["name"],
            width=int(camera_config["w"]),
            height=int(camera_config["h"]),
            fovy=np.deg2rad(camera_config["fovy"]),
            near=float(self.VISUAL_OBS_CAMERA_NEAR),
            far=float(self.VISUAL_OBS_CAMERA_FAR),
        )
        camera_entity.entity.set_pose(sapien.Pose(mat44))
        self.eval_visual_obs_camera_entity = camera_entity

        debug = self.info.setdefault("debug", {})
        debug["eval_visual_obs_camera_name"] = camera_info["name"]
        debug["eval_visual_obs_camera_info"] = {
            "position": [float(x) for x in camera_info["position"]],
            "forward": [float(x) for x in cam_forward],
            "left": [float(x) for x in cam_left],
            "up": [float(x) for x in cam_up],
            "cam2world_gl": mat44.tolist(),
        }
        return camera_entity
    def _capture_visual_obs_rgb_current_render(self):
        camera_entity = self._ensure_visual_obs_camera()
        if camera_entity is None:
            return None
        camera_entity.take_picture()
        camera_rgba = camera_entity.get_picture("Color")
        return (camera_rgba * 255).clip(0, 255).astype("uint8")[:, :, :3]
    def get_visual_obs_rgb(self):
        if not getattr(self, "eval_mode", False):
            return None
        self._update_render()
        return self._capture_visual_obs_rgb_current_render()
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
        self.eval_visual_obs_video_last_capture_scene_step = int(getattr(self, "scene_step_count", 0))
        debug = self.info.setdefault("debug", {})
        debug["eval_visual_obs_video_frame_count"] = int(self.eval_visual_obs_video_frame_count)
        debug["eval_visual_obs_video_last_capture_scene_step"] = int(self.eval_visual_obs_video_last_capture_scene_step)
        return True
    def _start_eval_visual_obs_video_capture(self):
        self.eval_visual_obs_video_frame_count = 0
        self.eval_visual_obs_video_last_capture_scene_step = None
        self.eval_visual_obs_video_capture_enabled = False
        if not self.eval_mode or getattr(self, "eval_video_path", None) is None:
            return False

        camera_entity = self._ensure_visual_obs_camera()
        if camera_entity is None:
            return False

        video_result_tag = getattr(self, "eval_video_result_tag", None) or "pending"
        eval_video_fps = int(max(getattr(self, "EVAL_VIDEO_FPS", 10), 1))
        video_size = f"{int(camera_entity.width)}x{int(camera_entity.height)}"
        video_path = os.path.join(
            str(self.eval_video_path),
            f"episode{int(getattr(self, 'test_num', -1))}-{self._get_visual_obs_camera_name()}-{video_result_tag}.mp4",
        )
        self.eval_visual_obs_video_path = video_path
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
        self.eval_visual_obs_video_capture_enabled = True
        self.eval_visual_obs_video_time_accumulator = 0.0
        self.eval_visual_obs_video_next_capture_time = 1.0 / float(eval_video_fps)
        debug = self.info.setdefault("debug", {})
        debug["eval_visual_obs_camera_enabled"] = True
        debug["eval_visual_obs_video_path"] = video_path
        debug["eval_visual_obs_video_fps"] = int(eval_video_fps)
        return self._write_visual_obs_video_frame()
    def _maybe_capture_eval_video_frame_on_scene_step(self):
        if not getattr(self, "eval_visual_obs_video_capture_enabled", False):
            return False
        fps = float(max(getattr(self, "EVAL_VIDEO_FPS", 10), 1))
        frame_interval = 1.0 / fps
        self.eval_visual_obs_video_time_accumulator = (
            float(getattr(self, "eval_visual_obs_video_time_accumulator", 0.0))
            + float(getattr(self, "scene_timestep", 1 / 250))
        )
        captured = False
        while self.eval_visual_obs_video_time_accumulator + 1e-12 >= float(
            getattr(self, "eval_visual_obs_video_next_capture_time", 0.0)
        ):
            if not self._write_visual_obs_video_frame():
                break
            self.eval_visual_obs_video_next_capture_time = (
                float(getattr(self, "eval_visual_obs_video_next_capture_time", 0.0)) + frame_interval
            )
            captured = True
        return captured
    def _before_eval_action_step(self):
        Base_Task._before_eval_action_step(self)
        if getattr(self, "eval_timing_mode", "") != "fixed_scene_dt":
            self._write_visual_obs_video_frame()
    def append_eval_video_tail_frames(self):
        parent_tail_writer = getattr(super(), "append_eval_video_tail_frames", None)
        frame_count = int(parent_tail_writer() or 0) if callable(parent_tail_writer) else 0
        if frame_count <= 0:
            return frame_count
        visual_obs_rgb = self.get_visual_obs_rgb()
        if visual_obs_rgb is None:
            return frame_count
        for _ in range(frame_count):
            self._write_visual_obs_video_frame(rgb=visual_obs_rgb)
        return frame_count
    def _stop_eval_visual_obs_video_capture(self):
        self.eval_visual_obs_video_capture_enabled = False
        ffmpeg = getattr(self, "eval_visual_obs_video_ffmpeg", None)
        if ffmpeg is None:
            return False
        if getattr(ffmpeg, "stdin", None) is not None:
            ffmpeg.stdin.close()
        ffmpeg.wait()
        self.eval_visual_obs_video_ffmpeg = None
        self.info.setdefault("debug", {})["eval_visual_obs_video_capture_stopped"] = True
        return True
    def _rename_eval_visual_obs_video(self):
        eval_video_path = getattr(self, "eval_video_path", None)
        if eval_video_path is None:
            return None
        camera_name = self._get_visual_obs_camera_name()
        pending_video_path = os.path.join(
            str(eval_video_path),
            f"episode{int(getattr(self, 'test_num', -1))}-{camera_name}-pending.mp4",
        )
        final_video_result_tag = getattr(self, "eval_video_result_tag", None) or (
            "task_success" if getattr(self, "eval_terminal_state", None) == "success" else "task_fail"
            if getattr(self, "eval_terminal_state", None) == "fail" else "pending"
        )
        final_video_path = os.path.join(
            str(eval_video_path),
            f"episode{int(getattr(self, 'test_num', -1))}-{camera_name}-{final_video_result_tag}.mp4",
        )
        if os.path.exists(pending_video_path) and pending_video_path != final_video_path:
            os.rename(pending_video_path, final_video_path)
        self.info.setdefault("debug", {})["eval_visual_obs_video_path"] = final_video_path
        return final_video_path
    def _should_remove_hammer_support_on_eval_rollout(self):
        return True
