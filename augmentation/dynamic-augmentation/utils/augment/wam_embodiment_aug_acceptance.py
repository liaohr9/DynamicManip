"""WAM embodiment aug acceptance 专属主链副本。

这个文件从 wam_modular_mesh.py 拷贝而来；后续 embodiment augmentation
和 WAM 专属实验只在这里改，通用 scene、robot、object、camera、geometry、
motion-plan、attachment 与 common stages 仍继续复用共享模块。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import trimesh

from utils.augment import object_attachment_mainline
from utils.augment.common_stages import interact as interact_stage, recover as recover_stage, stage_plan
from utils.demo import (
    camera_entity,
    dynamic_trajectory_edit,
    generation_orchestrator,
    geometry_enhancement,
    role_geometry_edit,
    robot_articulation_runtime,
    robot_loader_helper,
    scene_controller,
    task_adapter,
)
from utils.demo import motion_plan_adapter, source_parsing
from utils.ik import ik_utils


WAM_TARGET_RGB255 = np.array([41.0, 135.0, 227.0], dtype=np.float32)
TARGET_FALLBACK_RGB = WAM_TARGET_RGB255.copy()
HAMMER_FALLBACK_RGB = np.array([156.0, 120.0, 74.0], dtype=np.float32)
TARGET_BOX_MESH_NAME = "sapien_box_blue"
TARGET_MESH_NAME_DEFAULT = "000_block"
HAMMER_MESH_NAME_DEFAULT = "020_hammer"
SOURCE_ENDPOSE_REBUILD_EMBODIMENT_DEFAULT = "ARX-X5"
RUNTIME_CONTRACT = "wam_embodiment_aug_grasp_follow_interact_recover_mesh_v1"
TASK_ENTRYPOINT = "wam_embodiment_aug_acceptance"
# WAM 没有从源场景提取 target 实物 mesh，而是把地鼠块声明成任务局部几何资产。
# 这里复用通用 task-declared asset contract；其他任务直接加载 mesh/primitive 时也应走同一身份。
TARGET_ASSET_FACTORY_ID = "procedural_box_mesh_factory_v1"
TARGET_ASSET_KIND = role_geometry_edit.TASK_DECLARED_GEOMETRY_ASSET_KIND
TARGET_ASSET_SCOPE = role_geometry_edit.TASK_DECLARED_GEOMETRY_ASSET_SCOPE
TARGET_ASSET_CONTRACT = role_geometry_edit.TASK_DECLARED_GEOMETRY_ASSET_CONTRACT
TARGET_ASSET_SOURCE_KIND = "procedural_primitive"
TARGET_RENDER_SOURCE = "task_declared_procedural_box_mesh"
WAM_TARGET_HALF_SIZE = np.array([0.025, 0.025, 0.025], dtype=np.float32)
WAM_TARGET_SIZE_SCALE_RANGE = (0.7, 1.3)
WAM_TARGET_COLORS_RGB01 = np.array(
    [
        [0.86, 0.18, 0.18],
        [0.16, 0.53, 0.89],
        [0.18, 0.72, 0.36],
        [0.95, 0.66, 0.16],
        [0.92, 0.34, 0.72],
        [0.18, 0.78, 0.80],
        [0.98, 0.42, 0.28],
        [0.62, 0.34, 0.92],
        [0.94, 0.84, 0.18],
        [0.28, 0.85, 0.46],
    ],
    dtype=np.float32,
)
WAM_TARGET_STAGE_BASE = np.array([0.82, 0.82, 1.05], dtype=np.float32)
WAM_TARGET_STAGE_STEP_Y = 0.08
WAM_EXPERT_HOLE_LAYOUT_LOCAL = np.array(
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
    dtype=np.float32,
)
WAM_EXPERT_HOLE_GROUP_CENTER_X = 0.0
WAM_EXPERT_HOLE_CENTER_Y_RANGE = (-0.005, 0.015)
WAM_EXPERT_TABLE_Z = 0.74
WAM_EXPERT_HAMMER_CENTER_X_RIGHT = 0.17
WAM_EXPERT_HAMMER_CENTER_Y = -0.05795401707291603

TARGET_BASE_HALF_SIZE = np.array([0.025, 0.025, 0.025], dtype=np.float32)
DEFAULT_GRASP_START = 0
DEFAULT_GRASP_END = 149
DEFAULT_INTERACT_START = 170
DEFAULT_INTERACT_END = 205
DEFAULT_RECOVER_TARGET_FRAME = 150
DEFAULT_FOLLOW_WAIT_FRAMES = 4
DEFAULT_FOLLOW_SPAWN_FRAMES = 2
DEFAULT_FOLLOW_APPROACH_FRAMES = 6
DEFAULT_RECOVER_RETRACT_FRAMES = 2
DEFAULT_RECOVER_DESPAWN_FRAMES = 2
DEFAULT_RECOVER_RETURN_READY_FRAMES = 4
DEFAULT_FINAL_IDLE_FRAMES = 2


def _round_count(ctx) -> int:
    return max(int(getattr(ctx, "dynamic_loop_times", 3) or 3), 1)


def _ctx_section(ctx, name: str):
    section = getattr(ctx, name, None)
    if section is not None:
        return section
    getter = getattr(ctx, "get", None)
    if callable(getter):
        try:
            return getter(name, None)
        except TypeError:
            return getter(name)
    return None


def _section_get(section, key: str, default):
    if section is None:
        return default
    getter = getattr(section, "get", None)
    if callable(getter):
        try:
            value = getter(key, default)
        except TypeError:
            value = getter(key)
        if value is not None:
            return value
    value = getattr(section, key, None)
    if value is None:
        return default
    return value


def _source_keyframes(ctx) -> dict[str, int]:
    section = _ctx_section(ctx, "source_keyframes")
    grasp_start = int(_section_get(section, "grasp_start", DEFAULT_GRASP_START) or DEFAULT_GRASP_START)
    grasp_end = int(_section_get(section, "grasp_end", DEFAULT_GRASP_END) or DEFAULT_GRASP_END)
    interact_start = int(_section_get(section, "interact_start", DEFAULT_INTERACT_START) or DEFAULT_INTERACT_START)
    interact_end = int(_section_get(section, "interact_end", DEFAULT_INTERACT_END) or DEFAULT_INTERACT_END)
    recover_target_frame = int(_section_get(section, "recover_target_frame", DEFAULT_RECOVER_TARGET_FRAME) or DEFAULT_RECOVER_TARGET_FRAME)
    return {
        "grasp_start": int(grasp_start),
        "grasp_end": max(int(grasp_end), int(grasp_start)),
        "interact_start": int(interact_start),
        "interact_end": max(int(interact_end), int(interact_start)),
        "recover_target_frame": int(recover_target_frame),
    }


def _timing_config(ctx, source_keyframes: dict[str, int]) -> dict[str, int]:
    section = _ctx_section(ctx, "modular_timing")
    grasp_frames = max(
        int(_section_get(section, "grasp_frames", source_keyframes["grasp_end"] - source_keyframes["grasp_start"] + 1) or 1),
        1,
    )
    interact_frames = max(
        int(_section_get(section, "interact_frames", source_keyframes["interact_end"] - source_keyframes["interact_start"] + 1) or 1),
        1,
    )
    return {
        "grasp_frames": int(grasp_frames),
        "follow_wait_frames": max(int(_section_get(section, "follow_wait_frames", DEFAULT_FOLLOW_WAIT_FRAMES) or 0), 0),
        "follow_spawn_frames": max(int(_section_get(section, "follow_spawn_frames", DEFAULT_FOLLOW_SPAWN_FRAMES) or 0), 0),
        "follow_approach_frames": max(int(_section_get(section, "follow_approach_frames", DEFAULT_FOLLOW_APPROACH_FRAMES) or 0), 0),
        "interact_frames": int(interact_frames),
        "recover_retract_frames": max(int(_section_get(section, "recover_retract_frames", DEFAULT_RECOVER_RETRACT_FRAMES) or 0), 0),
        "recover_despawn_frames": max(int(_section_get(section, "recover_despawn_frames", DEFAULT_RECOVER_DESPAWN_FRAMES) or 0), 0),
        "recover_return_ready_frames": max(int(_section_get(section, "recover_return_ready_frames", DEFAULT_RECOVER_RETURN_READY_FRAMES) or 0), 0),
        "final_idle_frames": max(int(_section_get(section, "final_idle_frames", DEFAULT_FINAL_IDLE_FRAMES) or 0), 0),
    }


def _round_frame_count(timing: dict[str, int]) -> int:
    return (
        int(timing["follow_wait_frames"])
        + int(timing["follow_spawn_frames"])
        + int(timing["follow_approach_frames"])
        + int(timing["interact_frames"])
        + int(timing["recover_retract_frames"])
        + int(timing["recover_despawn_frames"])
        + int(timing["recover_return_ready_frames"])
    )


def _total_episode_frames(round_count: int, timing: dict[str, int]) -> int:
    return int(timing["grasp_frames"]) + int(round_count) * _round_frame_count(timing) + int(timing["final_idle_frames"])


def _infer_wam_layout(frame_pcd: np.ndarray, *, round_count: int) -> tuple[float, np.ndarray, float]:
    frame = np.asarray(frame_pcd, dtype=np.float32)
    if frame.ndim != 2 or frame.shape[1] < 3:
        table_z = 0.78
        hole_centers = np.array([
            [-0.08, 0.02, table_z],
            [0.00, 0.08, table_z],
            [0.08, 0.02, table_z],
        ], dtype=np.float32)
        hidden_z = table_z - 0.08
        return float(table_z), hole_centers, float(hidden_z)

    xyz = np.asarray(frame[:, :3], dtype=np.float32)
    finite_mask = np.isfinite(xyz).all(axis=1)
    xyz = xyz[finite_mask]
    if xyz.size == 0:
        table_z = 0.78
        hole_centers = np.array([
            [-0.08, 0.02, table_z],
            [0.00, 0.08, table_z],
            [0.08, 0.02, table_z],
        ], dtype=np.float32)
        hidden_z = table_z - 0.08
        return float(table_z), hole_centers, float(hidden_z)

    min_xyz = np.min(xyz, axis=0)
    max_xyz = np.max(xyz, axis=0)
    center_xyz = np.median(xyz, axis=0)
    table_z = float(np.quantile(xyz[:, 2], 0.05))
    x_span = max(float(max_xyz[0] - min_xyz[0]), 0.18)
    x_spacing = float(np.clip(x_span * 0.18, 0.05, 0.10))
    y_margin = 0.05
    base_y = float(np.clip(center_xyz[1] + 0.04, float(min_xyz[1] + y_margin), float(max_xyz[1] - y_margin)))
    x_positions = np.array([-1.0, 0.0, 1.0], dtype=np.float32) * x_spacing + float(center_xyz[0])
    x_positions = np.clip(x_positions, float(min_xyz[0] + 0.05), float(max_xyz[0] - 0.05))
    hole_centers = np.stack([
        x_positions,
        np.full((3,), base_y, dtype=np.float32),
        np.full((3,), table_z, dtype=np.float32),
    ], axis=1)
    hidden_z = float(table_z - max(float(TARGET_BASE_HALF_SIZE[2]) * 2.5, 0.08))
    return float(table_z), hole_centers[: max(round_count, 3)], float(hidden_z)


@dataclass(frozen=True)
class ParsedWamEmbodimentAugAcceptanceSource:
    source_demo_idx: int
    source_demo: dict
    point_clouds: np.ndarray
    end_pose: np.ndarray
    source_joint_action: np.ndarray
    source_ee_xyz_schedule: np.ndarray
    source_ee_rotation_schedule: np.ndarray | None
    object_keyframe: source_parsing.RoleKeyframeObservation | None
    object_modeling_input: source_parsing.RoleModelingInput | None
    resolved_active_arm: str
    table_z: float
    hole_centers: np.ndarray
    hidden_z: float
    hammer_anchor_xy: np.ndarray
    expert_hole_center_y: float
    source_gripper_schedule: np.ndarray | None
    seed_qpos: np.ndarray | None = None


def _sample_wam_target_specs(round_count: int) -> list[dict[str, object]]:
    specs: list[dict[str, object]] = []
    for _ in range(max(int(round_count), 0)):
        scales = np.random.uniform(
            float(WAM_TARGET_SIZE_SCALE_RANGE[0]),
            float(WAM_TARGET_SIZE_SCALE_RANGE[1]),
            size=3,
        ).astype(np.float32)
        half_size = np.asarray(WAM_TARGET_HALF_SIZE * scales, dtype=np.float32)
        color_idx = int(np.random.randint(0, int(WAM_TARGET_COLORS_RGB01.shape[0])))
        rgb255 = np.asarray(WAM_TARGET_COLORS_RGB01[color_idx] * 255.0, dtype=np.float32)
        specs.append({
            "asset_factory_id": TARGET_ASSET_FACTORY_ID,
            "asset_kind": TARGET_ASSET_KIND,
            "asset_scope": TARGET_ASSET_SCOPE,
            "asset_contract": TARGET_ASSET_CONTRACT,
            "asset_source_kind": TARGET_ASSET_SOURCE_KIND,
            "mesh_name": TARGET_BOX_MESH_NAME,
            "half_size": half_size,
            "scale": scales,
            "color_rgb255": rgb255,
            "color_index": int(color_idx),
        })
    return specs


def _build_wam_random_hole_indices(round_count: int, hole_count: int) -> list[int]:
    if int(round_count) <= 0:
        return []
    if int(hole_count) <= 0:
        raise RuntimeError(f"WAM random hole selection requires positive hole_count, got {int(hole_count)}")
    return [int(v) for v in np.random.randint(0, int(hole_count), size=int(round_count)).tolist()]


class WamEmbodimentAugAcceptanceTaskAdapter(task_adapter.TaskAdapter):
    @property
    def task_name(self) -> str:
        return "wam-embodiment-aug-acceptance"

    def build_source_parsing_config(self):
        return None

    def build_source_parsing_ops(self):
        return None

    def parse_source_demo(self, demo_idx: int):
        source_demo = self.ctx.replay_buffer.get_episode(int(demo_idx))
        point_clouds = np.asarray(source_demo["point_cloud"])
        resolved_active_arm = _resolve_active_arm(self.ctx)
        source_joint_action = _resolve_source_joint_action(self.ctx, source_demo, expected_len=point_clouds.shape[0])
        end_pose = _resolve_source_end_pose(
            self.ctx,
            source_demo,
            source_joint_action=source_joint_action,
            resolved_active_arm=resolved_active_arm,
            expected_len=point_clouds.shape[0],
        )
        source_ee_xyz_schedule = _extract_active_ee_xyz_schedule_from_end_pose(end_pose, resolved_active_arm=resolved_active_arm)
        source_ee_rotation_schedule = _extract_active_ee_rotation_schedule_from_end_pose(
            end_pose,
            resolved_active_arm=resolved_active_arm,
        )
        object_keyframe, object_modeling_input = _build_wam_hammer_modeling_input(
            self.ctx,
            demo_idx=int(demo_idx),
            point_clouds=point_clouds,
        )
        _table_z_inferred, _hole_centers_inferred, hidden_z = _infer_wam_layout(point_clouds[0], round_count=_round_count(self.ctx))
        table_z = float(WAM_EXPERT_TABLE_Z)
        hammer_anchor_xy = _infer_wam_hammer_anchor_xy(parsed_source_hammer_schedule=None)
        expert_hole_center_y = _sample_wam_expert_hole_center_y()
        expert_hole_centers = _build_wam_expert_hole_centers(table_z=table_z, center_y=expert_hole_center_y)
        return ParsedWamEmbodimentAugAcceptanceSource(
            source_demo_idx=int(demo_idx),
            source_demo=source_demo,
            point_clouds=point_clouds,
            end_pose=end_pose,
            source_joint_action=source_joint_action,
            source_ee_xyz_schedule=np.asarray(source_ee_xyz_schedule, dtype=np.float32),
            source_ee_rotation_schedule=(
                None
                if source_ee_rotation_schedule is None
                else np.asarray(source_ee_rotation_schedule, dtype=np.float32)
            ),
            object_keyframe=object_keyframe,
            object_modeling_input=object_modeling_input,
            resolved_active_arm=str(resolved_active_arm),
            table_z=float(table_z),
            hole_centers=np.asarray(expert_hole_centers, dtype=np.float32),
            hidden_z=float(hidden_z),
            hammer_anchor_xy=np.asarray(hammer_anchor_xy, dtype=np.float32),
            expert_hole_center_y=float(expert_hole_center_y),
            source_gripper_schedule=_extract_active_gripper_schedule_from_end_pose(end_pose, resolved_active_arm=resolved_active_arm),
            seed_qpos=_resolve_seed_qpos(source_demo),
        )

    def build_episode_draft(self, parsed_source, request_slot: int = 0) -> task_adapter.EpisodeDraft:
        pointcloud_output_contract = task_adapter.normalize_pointcloud_output_contract(self.config.pointcloud_output_contract)
        if pointcloud_output_contract != task_adapter.ROUTE2_POINTCLOUD_OUTPUT_CONTRACT:
            raise RuntimeError(
                f"{self.task_name} 只支持 pointcloud_output_contract={task_adapter.ROUTE2_POINTCLOUD_OUTPUT_CONTRACT}，"
                f"当前为 {pointcloud_output_contract!r}"
            )

        round_count = _round_count(self.ctx)
        source_keyframes = _source_keyframes(self.ctx)
        timing = _timing_config(self.ctx, source_keyframes)
        total_frames = _total_episode_frames(round_count, timing)
        hole_indices = _build_wam_random_hole_indices(round_count, parsed_source.hole_centers.shape[0])
        source_frame_schedule = _build_wam_segmented_source_frame_schedule(
            source_len=len(parsed_source.end_pose),
            round_count=round_count,
            timing=timing,
            source_keyframes=source_keyframes,
        )

        target_specs = _sample_wam_target_specs(round_count)
        target_assets = [
            _build_wam_target_box_role_asset(
                self.ctx,
                spec=spec,
            )[0]
            for spec in target_specs
        ]
        target_mesh_name = TARGET_BOX_MESH_NAME
        hammer_asset, hammer_mesh_name, hammer_model_debug = _build_modeled_hammer_role_asset(
            self.ctx,
            parsed_source=parsed_source,
        )

        target_schedule, grasp_stage_frames, round_summaries = _build_target_transform_schedule(
            parsed_source=parsed_source,
            target_assets=target_assets,
            target_specs=target_specs,
            round_count=round_count,
            hole_indices=hole_indices,
            timing=timing,
            total_frames=total_frames,
            request_slot=request_slot,
        )
        follow_motion = _build_follow_motion_plan_schedule(
            self.ctx,
            parsed_source=parsed_source,
            timing=timing,
            hole_indices=hole_indices,
            total_frames=total_frames,
            source_frame_schedule=source_frame_schedule,
            round_summaries=round_summaries,
        )
        generated_ee_schedule, interact_motion = _retarget_wam_interact_schedule(
            parsed_source=parsed_source,
            source_keyframes=source_keyframes,
            ee_xyz_schedule=np.asarray(follow_motion["ee_xyz_schedule"], dtype=np.float32),
            round_summaries=round_summaries,
        )
        generated_ee_schedule, source_frame_schedule, recover_motion = _apply_wam_recover_motion_plan(
            self.ctx,
            parsed_source=parsed_source,
            source_keyframes=source_keyframes,
            ee_xyz_schedule=generated_ee_schedule,
            source_frame_schedule=source_frame_schedule,
            round_summaries=round_summaries,
        )
        generated_end_pose = np.asarray(parsed_source.end_pose[source_frame_schedule], dtype=np.float32)
        interact_round_debug = {
            int(item.get("round_index", -1)): dict(item)
            for item in list(interact_motion.get("rounds", []) or [])
            if int(item.get("round_index", -1)) >= 0
        }
        for round_idx, item in enumerate(round_summaries):
            debug_item = interact_round_debug.get(int(round_idx))
            if not debug_item:
                continue
            item["follow_frame_range"] = list(debug_item.get("follow_frame_range", []))
            item["interact_frame_range"] = list(debug_item.get("interact_frame_range", []))
            item["source_interact_frame_range"] = list(debug_item.get("source_interact_frame_range", []))
            item["follow_terminal_ee_xyz"] = list(debug_item.get("follow_terminal_ee_xyz", []))
            item["interact_anchor_xyz"] = list(debug_item.get("interact_anchor_xyz", []))
            item["interact_retargeted"] = bool(debug_item.get("interact_retargeted", False))
            item["interact_continuity_ok"] = bool(debug_item.get("continuity_ok", False))
        generated_end_pose = _apply_generated_ee_schedule_to_end_pose(
            generated_end_pose,
            ee_xyz_schedule=generated_ee_schedule,
            active_arm=parsed_source.resolved_active_arm,
        )
        hammer_stage_plan = _build_hammer_attachment_stage_plan(
            grasp_stage_frames=grasp_stage_frames,
            round_summaries=round_summaries,
            total_frames=total_frames,
        )
        hammer_attachment_meta = _build_hammer_attachment_meta(
            ctx=self.ctx,
            parsed_source=parsed_source,
            source_demo=parsed_source.source_demo,
            hammer_asset=hammer_asset,
            hammer_model_debug=hammer_model_debug,
            generated_ee_schedule=generated_ee_schedule,
            source_frame_schedule=source_frame_schedule,
            stage_plan_adapter=hammer_stage_plan,
        )
        rotation_retarget_meta = {
            "status": "disabled",
            "reason": "curobo_endpose_rpy_matches_wam_modular_mesh_mainline",
            "target_rotation_source": str(hammer_attachment_meta.get("ee_rotation_schedule_source", "")),
        }
        hammer_schedule = object_attachment_mainline.build_object_transform_schedule(
            generated_ee_xyz_schedule=generated_ee_schedule,
            object_contact_point_local=np.asarray(hammer_attachment_meta["object_contact_point_local"], dtype=np.float32),
            object_attach_start_frame=int(hammer_attachment_meta["object_attach_start_frame"]),
            active_ee_rotation_schedule=np.asarray(hammer_attachment_meta["active_ee_rotation_schedule"], dtype=np.float32),
            stage_plan=hammer_stage_plan,
            source_frame_idx_for_output_frame=lambda frame_idx: int(source_frame_schedule[int(frame_idx)]),
        )

        target_edit_results = [
            role_geometry_edit.edit_role_geometry_over_episode(
                self.ctx,
                role_geometry_edit.build_role_geometry_edit_request(
                    target_asset,
                    frame_count=total_frames,
                    edit_mode="per_frame_transform_schedule",
                    transform_schedule=target_schedule[int(round_idx)],
                    allow_source_frame_geometry=False,
                    attachment="wam-follow-interact-recover-target-schedule",
                    meta={
                        "semantic": "wam_embodiment_aug_acceptance_target_schedule",
                        "mesh_name": str(target_mesh_name),
                        "round_index": int(round_idx),
                        "target_spec": dict(round_summaries[int(round_idx)].get("target_spec", {}) or {}),
                    },
                ),
            )
            for round_idx, target_asset in enumerate(target_assets)
        ]
        hammer_edit_result = role_geometry_edit.edit_role_geometry_over_episode(
            self.ctx,
            role_geometry_edit.build_role_geometry_edit_request(
                hammer_asset,
                frame_count=total_frames,
                edit_mode="per_frame_transform_schedule",
                transform_schedule=hammer_schedule,
                allow_source_frame_geometry=False,
                attachment="wam-generated-ee-follow-hammer-schedule",
                meta={
                    "semantic": "wam_embodiment_aug_acceptance_hammer_schedule",
                    "mesh_name": str(hammer_mesh_name),
                    "canonical_model_cache_hit": bool(hammer_model_debug.get("canonical_model_cache_hit", False)),
                    "sampling_mode_override": str(hammer_model_debug.get("sampling_mode_override", "")),
                    "modeling_report": dict(hammer_model_debug.get("modeling_report", {}) or {}),
                    "canonical_model_debug": dict(hammer_model_debug.get("canonical_model_debug", {}) or {}),
                    "object_attach_start_frame": int(hammer_attachment_meta["object_attach_start_frame"]),
                    "object_contact_point_local": list(hammer_attachment_meta["object_contact_point_local"]),
                    "object_attach_source": str(hammer_attachment_meta["object_attach_source"]),
                    "object_rotation_follow_enabled": True,
                    "object_rotation_source": str(hammer_attachment_meta["object_rotation_source"]),
                    "object_rotation_pivot": "contact_point",
                    "hammer_follow_mode": "bbhl_mainline_attachment_schedule",
                    "hammer_attachment_source": "shared_bbhl_helper",
                    "gripper_schedule_source": str(hammer_attachment_meta["gripper_schedule_source"]),
                    "ee_rotation_schedule_source": str(hammer_attachment_meta["ee_rotation_schedule_source"]),
                    "stage_plan_adapter": dict(hammer_attachment_meta["stage_plan_adapter"]),
                },
            ),
        )

        # 前面的 follow/recover motion-plan 可能已经在 ctx 上留下 CuRobo 上一次 q。
        # 这是 WAM Piper adapter 自己重启完整 runtime 合成的边界；不要把这种
        # task-local seed 清理扩散到 shared runtime/backend。
        setattr(self.ctx, "_curobo_motiongen_last_active_q", None)

        robot_runtime = robot_articulation_runtime.init_robot_articulation_runtime(
            self.ctx,
            enabled=True,
            resolved_active_arm=parsed_source.resolved_active_arm,
            seed_qpos=parsed_source.seed_qpos,
            fail_hard=True,
            strict=True,
        )
        if not bool(robot_runtime.enabled) or robot_runtime.asset is None:
            raise RuntimeError(f"{self.task_name} 初始化 articulated robot 失败: {robot_runtime.disabled_reason}")
        ee_slice = slice(7, 10) if parsed_source.resolved_active_arm == "right" else slice(0, 3)
        inactive_robot_arm = "left" if parsed_source.resolved_active_arm == "right" else "right"
        inactive_joint_state = np.asarray(parsed_source.source_joint_action[0], dtype=np.float32)
        inactive_robot_static_state = robot_articulation_runtime.materialize_robot_frame_state_from_joint_state(
            self.ctx,
            active_arm=inactive_robot_arm,
            joint_state_row=inactive_joint_state,
            frame_idx=0,
        )
        if inactive_robot_static_state is None:
            raise RuntimeError(f"{self.task_name} 初始化 inactive articulated robot 失败: arm={inactive_robot_arm}")
        inactive_robot_asset = robot_articulation_runtime.get_cached_robot_articulation_resource(
            self.ctx,
            resolved_active_arm=inactive_robot_arm,
        ).asset

        target_frame_states_by_round = [
            tuple(result.frame_states or ())
            for result in target_edit_results
        ]
        hammer_frame_states = tuple(hammer_edit_result.frame_states or ())
        rigid_geometry_assets_by_state_id: dict[int, role_geometry_edit.RoleGeometryAsset] = {}
        rigid_geometry_assets_by_role: dict[str, role_geometry_edit.RoleGeometryAsset] = {}
        for result, asset in [*zip(target_edit_results, target_assets), (hammer_edit_result, hammer_asset)]:
            if result is None or asset is None:
                continue
            rigid_geometry_assets_by_role[str(getattr(asset, "role", "") or "")] = asset
            for state in list(getattr(result, "frame_states", []) or ()):
                rigid_geometry_assets_by_state_id[id(state)] = asset
        traj_pcds: list[np.ndarray] = []
        generated_joint_rows: list[np.ndarray] = []
        route2_frame_metrics: list[dict] = []

        # WAM 的 route2 pointcloud 现在也经由 SceneEditController 存取 request，避免
        # task 继续直接拼 camera request / finalize_output_pointcloud 旁路。
        route2_controller = _build_wam_component_scene_controller(
            self.ctx,
            output_contract=self.config.pointcloud_output_contract,
            source_frame_schedule=source_frame_schedule,
            articulated_asset=robot_runtime.asset,
            rigid_geometry_assets_by_state_id=rigid_geometry_assets_by_state_id,
            rigid_geometry_assets_by_role=rigid_geometry_assets_by_role,
        )
        inactive_articulated_inputs = route2_controller.build_articulated_geometry_state_inputs(
            [inactive_robot_static_state],
            asset=inactive_robot_asset,
        )
        empty_scene = np.zeros((0, 6), dtype=np.float32)
        camera_request_summary = route2_controller.build_camera_request_summary(frame_idx=0)

        for frame_idx in range(total_frames):
            source_frame_idx = int(source_frame_schedule[frame_idx])
            source_endpose_row = np.asarray(parsed_source.end_pose[source_frame_idx], dtype=np.float32)
            new_end_pose_xyz = np.asarray(generated_end_pose[frame_idx, ee_slice], dtype=np.float32)
            robot_frame_states = robot_articulation_runtime.synthesize_robot_frame_states(
                self.ctx,
                robot_runtime,
                frame_idx=frame_idx,
                source_endpose_row=source_endpose_row,
                ee_slice=ee_slice,
                new_end_pose_xyz=new_end_pose_xyz,
                fail_hard=True,
                strict=True,
            )
            if not robot_frame_states:
                raise RuntimeError(f"{self.task_name} frame={frame_idx} 未生成 articulated robot frame state")
            joint_action_row = dict(getattr(robot_frame_states[0], "meta", {}) or {}).get("joint_action_row", None)
            if joint_action_row is not None:
                generated_joint_rows.append(np.asarray(joint_action_row, dtype=np.float32).reshape(-1))

            rigid_frame_states = (
                *_target_frame_states_for_frame(frame_idx, round_summaries, target_frame_states_by_round),
                hammer_frame_states[frame_idx],
            )
            articulated_geometry_states = (
                tuple(route2_controller.build_articulated_geometry_state_inputs(robot_frame_states, asset=robot_runtime.asset))
                + tuple(inactive_articulated_inputs)
            )
            component_scene = route2_controller.finalize_component_scene(
                frame_idx,
                stage_name=_stage_name_for_frame(grasp_stage_frames, round_summaries, frame_idx),
                source_kind="wam_embodiment_aug_acceptance_components",
                scene=None,
                reference=empty_scene,
                rigid_frame_states=rigid_frame_states,
                articulated_geometry_states=articulated_geometry_states,
                meta={
                    "frame_idx": int(frame_idx),
                    "source_frame_idx": int(source_frame_idx),
                    "rigid_roles": ["target", "object"],
                    "articulated_roles": [str(robot_runtime.asset.role), str(inactive_robot_asset.role)],
                    "inactive_robot_arm": str(inactive_robot_arm),
                },
            )
            frame_pcd, frame_metrics = route2_controller.finalize_output_pointcloud(
                frame_idx,
                component_scene,
                output_contract=self.config.pointcloud_output_contract,
                target_n=self.config.point_cloud_target_count,
                canonical_sampling_mode=self.config.pointcloud_canonical_sampling_mode,
            )
            traj_pcds.append(np.asarray(frame_pcd, dtype=np.float32))
            route2_frame_metrics.append({
                "frame_idx": int(frame_idx),
                "source_frame_idx": int(source_frame_idx),
                "camera_request_summary": dict(frame_metrics.get("camera_request_summary", {}) or {}),
                "route2_rigid_geometry_state_count": int(frame_metrics.get("route2_rigid_geometry_state_count", 0)),
                "route2_articulated_geometry_state_count": int(frame_metrics.get("route2_articulated_geometry_state_count", 0)),
                "route2_renderable_scene_primitive_count": int(frame_metrics.get("route2_renderable_scene_primitive_count", 0)),
                "post_resample_count": int(frame_metrics.get("post_resample_count", 0)),
            })

        meta = {
            "task_entrypoint": TASK_ENTRYPOINT,
            "task_name": self.task_name,
            "pointcloud_output_contract": self.config.pointcloud_output_contract,
            "runtime_contract": RUNTIME_CONTRACT,
            "module_order": ["grasp", "follow", "interact", "recover"],
            "resolved_active_arm": str(parsed_source.resolved_active_arm),
            "source_keyframes": source_keyframes,
            "source_endpose_rebuild": _source_rebuild_meta(self.ctx, parsed_source.resolved_active_arm),
            "grasp_stage_frames": grasp_stage_frames,
            "round_count": int(round_count),
            "selected_hole_indices": [int(v) for v in hole_indices],
            "round_summaries": round_summaries,
            "successful_hits": int(round_count),
            "grasp_success": True,
            "interact_completed": True,
            "recover_completed": True,
            "hit_results": [dict(item["hit_results"]) for item in round_summaries],
            "geometry_assets": {
                "target_mesh_name": str(target_mesh_name),
                "target_asset_factory_id": TARGET_ASSET_FACTORY_ID,
                "target_asset_kind": TARGET_ASSET_KIND,
                "target_asset_scope": TARGET_ASSET_SCOPE,
                "target_asset_contract": TARGET_ASSET_CONTRACT,
                "target_asset_source_kind": TARGET_ASSET_SOURCE_KIND,
                "target_render_source": TARGET_RENDER_SOURCE,
                "hammer_mesh_name": str(hammer_mesh_name),
                "hammer_modeling_kind": str(hammer_asset.meta.get("modeling_kind", "")),
                "hammer_render_source": str(getattr(getattr(hammer_asset, "renderable_mesh", None), "meta", {}).get("render_source", "")),
                "robot_urdf_path": str(ik_utils.resolve_ctx_urdf_path(self.ctx, getattr(self.ctx, "active_arm", "right"))),
                "assets_root": str(getattr(self.ctx, "geometry_enhancement_assets_root", "")),
            },
            "robot_articulation_runtime": robot_runtime.to_meta_dict(),
            "target_role_edit_reports": [result.report.to_dict() for result in target_edit_results],
            "hammer_role_edit_report": hammer_edit_result.report.to_dict(),
            "route2_frame_metrics_head": route2_frame_metrics[: min(len(route2_frame_metrics), 8)],
            "pointcloud_visibility_camera": str(camera_request_summary.get("active_camera_id", "") or ""),
            "camera_request_summary": dict(camera_request_summary),
            "dynamic_debug": {
                "source_frame_schedule": source_frame_schedule.tolist(),
                "mesh_target_enabled": True,
                "hammer_mesh_enabled": True,
                "robot_articulated_enabled": True,
                "target_appearance_module": "follow",
                "target_disappearance_module": "recover",
                "hammer_follow_mode": "bbhl_mainline_attachment_schedule",
                "hammer_attachment_source": "shared_bbhl_helper",
                "object_attach_start_frame": int(hammer_attachment_meta["object_attach_start_frame"]),
                "object_contact_point_local": list(hammer_attachment_meta["object_contact_point_local"]),
                "gripper_schedule_source": str(hammer_attachment_meta["gripper_schedule_source"]),
                "ee_rotation_schedule_source": str(hammer_attachment_meta["ee_rotation_schedule_source"]),
                "target_orientation_retarget": dict(rotation_retarget_meta),
                "stage_plan_adapter": dict(hammer_attachment_meta["stage_plan_adapter"]),
                "robot_motion_source": "wam_follow_interact_motion_schedule",
                "inactive_robot_arm": str(inactive_robot_arm),
                "route2_geometry_state_camera": True,
                "bbhl_scene_builder_alignment": "target_robot_new_space_like",
                "timing": timing,
                "follow_motion_plan": {
                    "enabled": True,
                    "status": str(follow_motion.get("status", "disabled")),
                    "branch_mode": str(follow_motion.get("branch_mode", "legacy")),
                    "reaction_delay_frames": int(follow_motion.get("reaction_delay_frames", 0) or 0),
                    "settle_frames": int(follow_motion.get("settle_frames", 0) or 0),
                    "meta": dict(follow_motion.get("meta", {}) or {}),
                },
                "recover_motion_plan": dict(recover_motion or {}),
                "interact_motion": dict(interact_motion or {}),
                "hammer_keyframe_modeling": dict(hammer_model_debug),
            },
            "target_pool": {
                "kind": "mesh_target_pool",
                "pool_size": int(round_count),
                "target_stage_poses": [item["target_stage_pose"] for item in round_summaries],
                "target_spawn_poses": [item["target_spawn_pose"] for item in round_summaries],
            },
        }
        if len(generated_joint_rows) != int(total_frames):
            raise RuntimeError(
                f"{self.task_name} 生成的 Piper joint_action 帧数不完整: "
                f"{len(generated_joint_rows)} != {int(total_frames)}"
            )
        episode_joint_action_vector = np.asarray(generated_joint_rows, dtype=np.float32)
        if episode_joint_action_vector.ndim != 2 or episode_joint_action_vector.shape[1] < 14:
            raise RuntimeError(f"{self.task_name} 生成的 Piper joint_action 形状非法: {episode_joint_action_vector.shape}")
        gripper_idx = 13 if parsed_source.resolved_active_arm == "right" else 6
        generated_end_pose[:, gripper_idx] = episode_joint_action_vector[:, gripper_idx]
        episode_joint_action = {
            "vector": episode_joint_action_vector,
        }

        return task_adapter.EpisodeDraft(
            end_pose=generated_end_pose,
            point_cloud=traj_pcds,
            seed_qpos=None if parsed_source.seed_qpos is None else np.asarray(parsed_source.seed_qpos, dtype=np.float32),
            source_demo_idx=int(parsed_source.source_demo_idx),
            meta=meta,
            joint_action=episode_joint_action,
        )

    def validate_episode(self, episode_draft: task_adapter.EpisodeDraft) -> task_adapter.ValidationReport:
        meta = dict(getattr(episode_draft, "meta", {}) or {})
        round_summaries = list(meta.get("round_summaries", []) or [])
        grasp_stage_frames = dict(meta.get("grasp_stage_frames", {}) or {})
        robot_meta = dict(meta.get("robot_articulation_runtime", {}) or {})
        expected_round_count = int(meta.get("round_count", 0) or 0)
        passed = (
            len(round_summaries) == expected_round_count
            and bool(grasp_stage_frames)
            and str(meta.get("pointcloud_output_contract", "")) == task_adapter.ROUTE2_POINTCLOUD_OUTPUT_CONTRACT
            and bool(robot_meta.get("enabled", False))
            and int(robot_meta.get("frame_state_count", 0) or 0) == int(np.asarray(episode_draft.end_pose).shape[0])
            and all(
                all(stage_name in dict(item.get("stage_frames", {}) or {}) for stage_name in ("follow", "interact", "recover"))
                for item in round_summaries
            )
        )
        return task_adapter.ValidationReport(
            passed=bool(passed),
            reason="wam_embodiment_aug_acceptance_route2_layout_present" if passed else "wam_embodiment_aug_acceptance_route2_layout_mismatch",
            stage="task-runtime",
            metrics={
                "round_count": int(expected_round_count),
                "round_summary_count": int(len(round_summaries)),
                "frame_count": int(np.asarray(episode_draft.end_pose).shape[0]),
                "robot_frame_state_count": int(robot_meta.get("frame_state_count", 0) or 0),
            },
        )


def _resolve_active_arm(ctx) -> str:
    active_arm = str(getattr(ctx, "active_arm", "right") or "right").strip().lower()
    if active_arm not in {"left", "right"}:
        return "right"
    return active_arm


def _build_wam_hammer_modeling_input(
    ctx,
    *,
    demo_idx: int,
    point_clouds: np.ndarray,
) -> tuple[source_parsing.RoleKeyframeObservation, source_parsing.RoleModelingInput]:
    frame0_pcd = np.asarray(point_clouds[0], dtype=np.float32)
    object_pcd = ctx.get_objects_pcd_from_sam_mask(frame0_pcd, int(demo_idx), "object")
    object_pcd = np.asarray(object_pcd, dtype=np.float32)
    if object_pcd.ndim != 2 or object_pcd.shape[0] <= 0:
        raise RuntimeError(f"WAM hammer keyframe mask 为空，无法初始化 hammer ICP: demo_idx={int(demo_idx)}")
    object_bbox = np.asarray(ctx.pcd_bbox(object_pcd), dtype=np.float32)
    object_keyframe = source_parsing.RoleKeyframeObservation(
        role="object",
        frame_idx=0,
        point_cloud=np.asarray(object_pcd, dtype=np.float32),
        bbox=object_bbox,
        source_demo_idx=int(demo_idx),
        meta={"semantic": "wam-hammer-keyframe-frame0"},
    )
    object_modeling_input = source_parsing.RoleModelingInput(
        role="object",
        keyframe=object_keyframe,
        selection_scene_pcd=frame0_pcd,
        source_demo_idx=int(demo_idx),
        meta={"semantic": "wam-hammer-modeling-input-frame0"},
    )
    return object_keyframe, object_modeling_input


def _resolve_seed_qpos(source_demo: dict) -> np.ndarray | None:
    src_joint = source_demo.get("joint_action", None)
    if isinstance(src_joint, dict):
        src_joint = src_joint.get("vector", None)
    if src_joint is None:
        src_joint = source_demo.get("qpos", None)
    if src_joint is None:
        observation = source_demo.get("observation", None)
        if isinstance(observation, dict):
            src_joint = observation.get("qpos", None)
    if src_joint is None:
        return None
    arr = np.asarray(src_joint, dtype=np.float32)
    if arr.ndim == 1:
        return arr.copy()
    if arr.ndim == 2 and arr.shape[0] > 0:
        return np.asarray(arr[0], dtype=np.float32)
    return None


def _resolve_source_joint_action(ctx, source_demo: dict, *, expected_len: int) -> np.ndarray:
    src_joint = source_demo.get("joint_action", None)
    if isinstance(src_joint, dict):
        src_joint = src_joint.get("vector", None)
    if src_joint is None:
        src_joint = getattr(ctx, "_source_joint_action", None)
    if src_joint is None:
        raise RuntimeError("WAM embodiment aug source 缺少 joint_action/vector，无法驱动 articulated robot")
    arr = np.asarray(src_joint, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] < 14:
        raise RuntimeError(f"WAM embodiment aug source joint_action/vector 形状非法: {arr.shape}")
    if arr.shape[0] < int(expected_len):
        raise RuntimeError(f"WAM embodiment aug source joint_action/vector 帧数不足: {arr.shape[0]} < {expected_len}")
    return np.asarray(arr[: int(expected_len)], dtype=np.float32)


def _cfg_get(ctx, name: str, default):
    raw_cfg = getattr(ctx, "_raw_cfg", None)
    if raw_cfg is None:
        return default
    getter = getattr(raw_cfg, "get", None)
    if callable(getter):
        try:
            value = getter(name, default)
        except TypeError:
            value = getter(name)
        if value is not None:
            return value
    value = getattr(raw_cfg, name, None)
    return default if value is None else value


def _config_values(value) -> list:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    try:
        return list(value)
    except TypeError:
        return [value]


def _resolve_source_rebuild_embodiment_name(ctx, active_arm: str) -> str:
    configured = _cfg_get(ctx, "source_endpose_rebuild_embodiment", None)
    values = _config_values(configured)
    if values and str(values[0]).strip():
        selected = robot_loader_helper.select_embodiment_side_name(values, active_arm)
        if selected:
            return str(selected)
        return str(values[0])
    return SOURCE_ENDPOSE_REBUILD_EMBODIMENT_DEFAULT


def _should_force_source_endpose_rebuild(ctx) -> bool:
    override = dict(getattr(ctx, "_source_endpose_coordinate_override", {}) or {})
    source = str(override.get("source", "") or "")
    return "fallback_to_rebuild" in source or source == "rebuilt_from_joint_action_pose_yaml"


def _resolve_source_rebuild_spec(ctx, active_arm: str) -> dict[str, object]:
    cache = getattr(ctx, "_wam_source_endpose_rebuild_spec_by_arm", None)
    if cache is None or not isinstance(cache, dict):
        cache = {}
        setattr(ctx, "_wam_source_endpose_rebuild_spec_by_arm", cache)
    cache_key = str(active_arm)
    if cache_key in cache:
        return cache[cache_key]

    embodiment_name = _resolve_source_rebuild_embodiment_name(ctx, active_arm)
    embodiment_dir, config_path, embodiment_cfg = robot_loader_helper.load_embodiment_config_by_name(
        embodiment_name,
        registry_path=getattr(ctx, "embodiment_config_registry_path", None),
    )
    embodiment_values = _config_values(_cfg_get(ctx, "source_endpose_rebuild_embodiment", None))
    embodiment_distance = robot_loader_helper.select_embodiment_distance(embodiment_values)
    if embodiment_distance is None:
        embodiment_distance = robot_loader_helper.select_embodiment_distance(_config_values(_cfg_get(ctx, "source_embodiment", None)))
    if embodiment_distance is None:
        embodiment_distance = robot_loader_helper.select_embodiment_distance([embodiment_name, embodiment_name, 0.6])

    pose = robot_loader_helper.select_robot_pose_for_side(embodiment_cfg, active_arm, embodiment_distance)
    if pose is None:
        pose = getattr(ctx, f"ik_robot_pose_{active_arm}", None)
    joint_idx = 0 if active_arm == "left" else min(1, len(embodiment_cfg.arm_joint_names) - 1)
    joint_names = list(embodiment_cfg.arm_joint_names[joint_idx]) if embodiment_cfg.arm_joint_names else list(getattr(ctx, "ik_revolute_joint_names", None) or [])
    move_group = robot_loader_helper.select_tuple_value_for_side(tuple(embodiment_cfg.move_group), active_arm) or str(getattr(ctx, "ik_end_link_name", "link6") or "link6")
    # source fallback rebuild 必须复刻 wam_modular_mesh 主链的 endpose 定义。
    # 这里只借用 source embodiment 的 URDF / joint names / robot pose 来解释源 joint_action；
    # tool/endpose 坐标约定仍沿用 DynamicAug WAM 主链，而不是 embodiment config 里的
    # global_trans_matrix，否则 ARX-X5 会引入 roll 相差 pi 的等价但不可达目标姿态。
    global_trans = np.eye(3, dtype=np.float64)
    delta = np.eye(3, dtype=np.float64)
    gripper_bias = float(getattr(ctx, "source_endpose_rebuild_gripper_bias", getattr(ctx, f"ik_gripper_bias_{active_arm}", 0.12)) or 0.12)
    spec = {
        "embodiment_name": str(embodiment_name),
        "embodiment_dir": str(embodiment_dir),
        "config_path": str(config_path),
        "urdf_path": str(embodiment_cfg.urdf_path),
        "joint_names": [str(x) for x in joint_names],
        "ee_link_name": str(move_group),
        "robot_pose": None if pose is None else [float(x) for x in pose],
        "global_trans": global_trans,
        "delta": delta,
        "gripper_bias": gripper_bias,
    }
    cache[cache_key] = spec
    return spec


def _build_endpose_row_from_joint_row(ctx, joint_row: np.ndarray, *, active_arm: str) -> np.ndarray:
    row = np.zeros((14,), dtype=np.float32)
    joint_vec = np.asarray(joint_row, dtype=np.float32).reshape(-1)
    if joint_vec.shape[0] >= 14:
        row[6] = float(joint_vec[6])
        row[13] = float(joint_vec[13])
    spec = _resolve_source_rebuild_spec(ctx, active_arm)
    urdf_tree = spec.get("urdf_tree", None)
    if urdf_tree is None:
        urdf_tree = ik_utils.parse_urdf_kinematic_tree(str(spec["urdf_path"]))
        spec["urdf_tree"] = urdf_tree
    joint_names = list(spec.get("joint_names", []) or [])
    if not joint_names:
        raise RuntimeError("缺少 source endpose rebuild joint_names，无法从 joint_action 重建 endpose")
    arm_slice = slice(7, 13) if active_arm == "right" else slice(0, 6)
    arm_joint_values = np.asarray(joint_vec[arm_slice], dtype=np.float64)
    joint_positions_by_name = {
        str(name): float(value)
        for name, value in zip(joint_names, arm_joint_values.tolist())
    }
    base_from_link = ik_utils.compute_link_transforms_from_joint_positions(
        urdf_tree,
        joint_positions_by_name,
        root_link=urdf_tree.root_link,
    )
    ee_link_name = str(spec.get("ee_link_name", "link6") or "link6")
    if ee_link_name not in base_from_link:
        raise RuntimeError(f"source rebuild URDF FK 缺少末端链路: {ee_link_name}")
    world_from_base = np.eye(4, dtype=np.float64)
    robot_pose = spec.get("robot_pose", None)
    if robot_pose is not None:
        world_from_base = ik_utils.pose7_to_matrix(robot_pose)
    world_from_ee = np.asarray(world_from_base @ np.asarray(base_from_link[ee_link_name], dtype=np.float64), dtype=np.float64)
    world_from_endpose = ik_utils.compose_world_endpose_transform(
        world_from_ee=world_from_ee,
        global_trans_matrix=np.asarray(spec["global_trans"], dtype=np.float64).reshape(3, 3),
        delta_matrix=np.asarray(spec["delta"], dtype=np.float64).reshape(3, 3),
        gripper_bias=float(spec.get("gripper_bias", 0.0)),
        gripper_offset=float(getattr(ctx, "ik_gripper_offset", 0.12)),
        is_endpose=bool(getattr(ctx, "ik_is_endpose", True)),
    )
    pos = np.asarray(world_from_endpose[:3, 3], dtype=np.float32)
    rpy = np.asarray(ik_utils.rot_to_euler_xyz(world_from_endpose[:3, :3]), dtype=np.float32)
    if active_arm == "right":
        row[7:10] = pos
        row[10:13] = rpy
    else:
        row[0:3] = pos
        row[3:6] = rpy
    return row


def _resolve_source_end_pose(
    ctx,
    source_demo: dict,
    *,
    source_joint_action: np.ndarray,
    resolved_active_arm: str,
    expected_len: int,
) -> np.ndarray:
    raw = np.asarray(source_demo.get("end_pose", np.array([])), dtype=object)
    if not _should_force_source_endpose_rebuild(ctx):
        try:
            numeric = np.asarray(raw, dtype=np.float32)
            if numeric.ndim == 2 and numeric.shape[0] >= int(expected_len) and numeric.shape[1] >= 14 and np.all(np.isfinite(numeric[:, :14])):
                return np.asarray(numeric[: int(expected_len), :14], dtype=np.float32)
        except Exception:
            pass
    rebuilt = np.asarray([
        _build_endpose_row_from_joint_row(ctx, source_joint_action[idx], active_arm=resolved_active_arm)
        for idx in range(int(expected_len))
    ], dtype=np.float32)
    return rebuilt


def _source_rebuild_meta(ctx, active_arm: str) -> dict[str, object]:
    spec = _resolve_source_rebuild_spec(ctx, active_arm)
    return {
        "source_embodiment_name": str(spec.get("embodiment_name", "")),
        "source_embodiment_config_path": str(spec.get("config_path", "")),
        "source_urdf_path": str(spec.get("urdf_path", "")),
        "target_urdf_path": str(ik_utils.resolve_ctx_urdf_path(ctx, active_arm)),
        "active_arm": str(active_arm),
        "joint_names": [str(x) for x in list(spec.get("joint_names", []) or [])],
        "ee_link_name": str(spec.get("ee_link_name", "")),
        "robot_pose": None if spec.get("robot_pose", None) is None else [float(x) for x in list(spec.get("robot_pose", []))],
    }


def _extract_active_ee_xyz_schedule_from_end_pose(end_pose: np.ndarray, *, resolved_active_arm: str) -> np.ndarray:
    arr = np.asarray(end_pose, dtype=np.float32)
    xyz_slice = slice(7, 10) if resolved_active_arm == "right" else slice(0, 3)
    return np.asarray(arr[:, xyz_slice], dtype=np.float32)


def _extract_active_ee_rotation_schedule_from_end_pose(end_pose: np.ndarray, *, resolved_active_arm: str) -> np.ndarray:
    arr = np.asarray(end_pose, dtype=np.float32)
    rpy_slice = slice(10, 13) if resolved_active_arm == "right" else slice(3, 6)
    return np.asarray(arr[:, rpy_slice], dtype=np.float32)


def _extract_active_gripper_schedule_from_end_pose(end_pose: np.ndarray, *, resolved_active_arm: str) -> np.ndarray | None:
    arr = np.asarray(end_pose, dtype=np.float32)
    if arr.ndim != 2:
        return None
    if resolved_active_arm == "right":
        if arr.shape[1] < 14:
            return None
        return np.asarray(arr[:, 13], dtype=np.float32)
    if arr.shape[1] < 7:
        return None
    return np.asarray(arr[:, 6], dtype=np.float32)


def _build_box_role_asset(
    ctx,
    *,
    role: str,
    half_size: np.ndarray,
    rgb255: np.ndarray,
    mesh_name: str = TARGET_BOX_MESH_NAME,
):
    half = np.asarray(half_size, dtype=np.float32).reshape(3)
    rgb = np.asarray(rgb255, dtype=np.float32).reshape(3)
    mesh_local = trimesh.creation.box(extents=(half * 2.0).astype(np.float32))
    _force_mesh_vertex_color(mesh_local, rgb)
    sample_count = int(getattr(ctx, "geometry_enhancement_points_per_object", 2048) or 2048)
    point_cloud_local = geometry_enhancement._sample_mesh_surface(
        mesh_local,
        sample_count,
        fallback_rgb=rgb,
    )
    renderable_mesh = role_geometry_edit.RenderableRoleMeshAsset(
        mesh_name=str(mesh_name),
        mesh_local=mesh_local,
        fallback_rgb=rgb,
        source_visual_path=None,
        source_visual_local_from_mesh=None,
        meta={
            "render_source": "wam_sapien_box_target",
            "primitive": "box",
            "half_size": half.tolist(),
            "color_rgb255": rgb.tolist(),
            "mesh_has_embedded_color": True,
        },
    )
    asset = role_geometry_edit.build_role_geometry_asset(
        role=str(role),
        point_cloud_local=point_cloud_local,
        anchor_frame_idx=0,
        renderable_mesh=renderable_mesh,
        meta={
            "mesh_name": str(mesh_name),
            "modeling_kind": "synthetic_box_asset",
            "primitive": "box",
            "half_size": half.tolist(),
            "color_rgb255": rgb.tolist(),
            "render_source": "wam_sapien_box_target",
        },
    )
    return asset, str(mesh_name)


def _build_wam_target_box_role_asset(
    ctx,
    *,
    spec: dict[str, object],
):
    # WAM target 是任务局部的程序化地鼠块资产，不是从源 HDF5 或通用 object asset 库
    # 偷读出来的裸 mesh。这里负责把 task fixture 显式包装成 RoleGeometryAsset，后续
    # scene/route2 只消费 asset + per-frame state，不直接依赖 trimesh primitive。
    half_size = np.asarray(spec.get("half_size", WAM_TARGET_HALF_SIZE), dtype=np.float32).reshape(3)
    rgb255 = np.asarray(spec.get("color_rgb255", WAM_TARGET_RGB255), dtype=np.float32).reshape(3)
    mesh_name = str(spec.get("mesh_name", TARGET_BOX_MESH_NAME) or TARGET_BOX_MESH_NAME)
    asset, resolved_mesh_name = _build_box_role_asset(
        ctx,
        role="target",
        half_size=half_size,
        rgb255=rgb255,
        mesh_name=mesh_name,
    )
    asset_meta = {
        **dict(getattr(asset, "meta", {}) or {}),
        "asset_factory_id": TARGET_ASSET_FACTORY_ID,
        "asset_kind": TARGET_ASSET_KIND,
        "asset_scope": TARGET_ASSET_SCOPE,
        "asset_contract": TARGET_ASSET_CONTRACT,
        "asset_source_kind": TARGET_ASSET_SOURCE_KIND,
        "task_entrypoint": TASK_ENTRYPOINT,
        "role_scene_contract": "role_geometry_asset_plus_frame_state",
        "mesh_name": str(resolved_mesh_name),
    }
    renderable_mesh = getattr(asset, "renderable_mesh", None)
    if renderable_mesh is not None:
        renderable_mesh = role_geometry_edit.RenderableRoleMeshAsset(
            mesh_name=str(getattr(renderable_mesh, "mesh_name", resolved_mesh_name) or resolved_mesh_name),
            mesh_local=renderable_mesh.mesh_local,
            fallback_rgb=None if getattr(renderable_mesh, "fallback_rgb", None) is None else np.asarray(renderable_mesh.fallback_rgb, dtype=np.float32).reshape(3),
            source_visual_path=getattr(renderable_mesh, "source_visual_path", None),
            source_visual_local_from_mesh=getattr(renderable_mesh, "source_visual_local_from_mesh", None),
            source_visual_scale=getattr(renderable_mesh, "source_visual_scale", None),
            meta={
                **dict(getattr(renderable_mesh, "meta", {}) or {}),
                "asset_factory_id": TARGET_ASSET_FACTORY_ID,
                "asset_kind": TARGET_ASSET_KIND,
                "asset_scope": TARGET_ASSET_SCOPE,
                "asset_contract": TARGET_ASSET_CONTRACT,
                "asset_source_kind": TARGET_ASSET_SOURCE_KIND,
                "render_source": TARGET_RENDER_SOURCE,
            },
        )
    return role_geometry_edit.build_role_geometry_asset(
        role=str(asset.role),
        point_cloud_local=np.asarray(asset.point_cloud_local, dtype=np.float32),
        anchor_frame_idx=int(asset.anchor_frame_idx),
        local_from_anchor=None if asset.local_from_anchor is None else np.asarray(asset.local_from_anchor, dtype=np.float32),
        renderable_mesh=renderable_mesh,
        meta=asset_meta,
    ), str(resolved_mesh_name)


def _build_modeled_hammer_role_asset(
    ctx,
    *,
    parsed_source: ParsedWamEmbodimentAugAcceptanceSource,
) -> tuple[role_geometry_edit.RoleGeometryAsset, str, dict]:
    if not bool(getattr(ctx, "geometry_enhancement_enabled", False)):
        raise RuntimeError("WAM hammer ICP 建模要求 geometry_enhancement.enabled=true，当前未启用")
    if str(getattr(ctx, "geometry_enhancement_backend", "") or "").strip().lower() != "mesh":
        raise RuntimeError("WAM hammer ICP 建模仅支持 geometry_enhancement.backend=mesh")
    configured_mesh_name = str(dict(getattr(ctx, "geometry_enhancement_mesh_names", {}) or {}).get("object", "") or "").strip()
    if not configured_mesh_name:
        raise RuntimeError("WAM hammer ICP 建模缺少 geometry_enhancement.mesh_names.object 显式配置")
    object_modeling_input = parsed_source.object_modeling_input
    if object_modeling_input is None:
        raise RuntimeError("WAM hammer object_modeling_input 缺失，无法复用 BBHL ICP 建模链路")
    object_keyframe = parsed_source.object_keyframe
    if object_keyframe is None:
        raise RuntimeError("WAM hammer object_keyframe 缺失，无法复用 BBHL ICP 建模链路")
    sampling_mode_override = str(getattr(ctx, "geometry_enhancement_object_keyframe_sampling_mode", "") or "").strip().lower() or "full_surface"
    modeled_object, cache_hit = geometry_enhancement.get_cached_keyframe_role_model(
        ctx,
        object_modeling_input,
        sampling_mode_override=sampling_mode_override,
    )
    if getattr(modeled_object, "enhancement_result", None) is None or getattr(modeled_object.enhancement_result, "world_transform", None) is None:
        raise RuntimeError(
            f"WAM hammer ICP 建模未产出有效 mesh/world_transform: {modeled_object.enhancement_report.to_dict()}"
        )
    if not bool(getattr(modeled_object.enhancement_report, "success", False)):
        raise RuntimeError(f"WAM hammer ICP 建模失败: {modeled_object.enhancement_report.to_dict()}")
    mesh_name = str(
        getattr(getattr(modeled_object, "enhancement_result", None), "mesh_name", "")
        or getattr(modeled_object.asset, "meta", {}).get("mesh_name", "")
        or configured_mesh_name
        or HAMMER_MESH_NAME_DEFAULT
    )
    canonical_asset = modeled_object.asset
    hammer_asset = role_geometry_edit.build_role_geometry_asset(
        role=str(canonical_asset.role),
        point_cloud_local=np.asarray(canonical_asset.point_cloud_local, dtype=np.float32),
        anchor_frame_idx=int(getattr(canonical_asset, "anchor_frame_idx", 0)),
        local_from_anchor=None if getattr(canonical_asset, "local_from_anchor", None) is None else np.asarray(canonical_asset.local_from_anchor, dtype=np.float32),
        renderable_mesh=(
            None
            if getattr(canonical_asset, "renderable_mesh", None) is None
            else role_geometry_edit.RenderableRoleMeshAsset(
                mesh_name=str(getattr(canonical_asset.renderable_mesh, "mesh_name", mesh_name) or mesh_name),
                mesh_local=canonical_asset.renderable_mesh.mesh_local,
                fallback_rgb=None if getattr(canonical_asset.renderable_mesh, "fallback_rgb", None) is None else np.asarray(canonical_asset.renderable_mesh.fallback_rgb, dtype=np.float32).reshape(3),
                source_visual_path=getattr(canonical_asset.renderable_mesh, "source_visual_path", None),
                source_visual_local_from_mesh=getattr(canonical_asset.renderable_mesh, "source_visual_local_from_mesh", None),
                source_visual_scale=(
                    None
                    if getattr(canonical_asset.renderable_mesh, "source_visual_scale", None) is None
                    else np.asarray(canonical_asset.renderable_mesh.source_visual_scale, dtype=np.float32).reshape(3)
                ),
                meta={
                    **dict(getattr(canonical_asset.renderable_mesh, "meta", {}) or {}),
                    "render_source": "wam_hammer_keyframe_mesh_enhancement",
                },
            )
        ),
        meta={
            **dict(getattr(canonical_asset, "meta", {}) or {}),
            "mesh_name": str(mesh_name),
            "modeling_kind": "bbhl_canonical_keyframe_icp_asset",
            "render_source": "wam_hammer_keyframe_mesh_enhancement",
            "source_demo_idx": int(parsed_source.source_demo_idx),
            "canonical_model_cache_hit": bool(cache_hit),
            "sampling_mode_override": str(sampling_mode_override),
            "modeling_report": modeled_object.to_dict(),
        },
    )
    debug = {
        "enabled": True,
        "canonical_model_cache_hit": bool(cache_hit),
        "sampling_mode_override": str(sampling_mode_override),
        "mesh_name": str(mesh_name),
        "modeling_report": modeled_object.to_dict(),
        "canonical_model_debug": {
            "mode": "bbhl_canonical_keyframe_icp_asset",
        },
    }
    return hammer_asset, str(mesh_name), debug


def _build_mesh_role_asset(ctx, *, role: str, default_mesh_name: str, fallback_rgb: np.ndarray, force_rgb: np.ndarray | None = None):
    enhancer = getattr(ctx, "_geometry_enhancer", None)
    if enhancer is None:
        enhancer = geometry_enhancement.GeometryEnhancer(ctx)
        setattr(ctx, "_geometry_enhancer", enhancer)
    mesh_names = dict(getattr(ctx, "geometry_enhancement_mesh_names", {}) or {})
    mesh_name = str(mesh_names.get(str(role), default_mesh_name) or default_mesh_name)
    mesh_asset = enhancer.get_mesh_asset(mesh_name)
    mesh_local = mesh_asset.mesh_local.copy()
    if force_rgb is not None:
        _force_mesh_vertex_color(mesh_local, force_rgb)
    sample_count = int(getattr(ctx, "geometry_enhancement_points_per_object", 2048) or 2048)
    point_cloud_local = geometry_enhancement._sample_mesh_surface(
        mesh_local,
        sample_count,
        fallback_rgb=np.asarray(fallback_rgb, dtype=np.float32),
    )
    renderable_mesh = role_geometry_edit.RenderableRoleMeshAsset(
        mesh_name=str(mesh_name),
        mesh_local=mesh_local,
        fallback_rgb=np.asarray(fallback_rgb, dtype=np.float32).reshape(3),
        source_visual_path=None,
        source_visual_local_from_mesh=None,
        meta={
            "visual_path": str(mesh_asset.visual_path),
            "metadata_path": str(mesh_asset.metadata_path),
            "render_source": "wam_direct_mesh_asset",
            "force_rgb": (None if force_rgb is None else np.asarray(force_rgb, dtype=np.float32).reshape(3).tolist()),
            "mesh_has_embedded_color": bool(getattr(mesh_local, "visual", None) is not None),
        },
    )
    asset = role_geometry_edit.build_role_geometry_asset(
        role=str(role),
        point_cloud_local=point_cloud_local,
        anchor_frame_idx=0,
        renderable_mesh=renderable_mesh,
        meta={
            "mesh_name": str(mesh_name),
            "modeling_kind": "direct_mesh_asset",
            "assets_root": str(getattr(ctx, "geometry_enhancement_assets_root", "")),
            "force_rgb": (None if force_rgb is None else np.asarray(force_rgb, dtype=np.float32).reshape(3).tolist()),
        },
    )
    return asset, mesh_name


def _sample_wam_expert_hole_center_y() -> float:
    return float(np.random.uniform(*WAM_EXPERT_HOLE_CENTER_Y_RANGE))


def _infer_wam_hammer_anchor_xy(*, parsed_source_hammer_schedule: np.ndarray | None) -> np.ndarray:
    if parsed_source_hammer_schedule is None:
        return np.array([WAM_EXPERT_HAMMER_CENTER_X_RIGHT, WAM_EXPERT_HAMMER_CENTER_Y], dtype=np.float32)
    arr = np.asarray(parsed_source_hammer_schedule, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] <= 0 or arr.shape[1] < 2:
        return np.array([WAM_EXPERT_HAMMER_CENTER_X_RIGHT, WAM_EXPERT_HAMMER_CENTER_Y], dtype=np.float32)
    anchor = np.asarray(np.median(arr[:, :2], axis=0), dtype=np.float32).reshape(-1)
    if anchor.shape[0] < 2 or not np.all(np.isfinite(anchor[:2])):
        return np.array([WAM_EXPERT_HAMMER_CENTER_X_RIGHT, WAM_EXPERT_HAMMER_CENTER_Y], dtype=np.float32)
    return np.asarray(anchor[:2], dtype=np.float32)


def _infer_wam_expert_hole_center_y(frame_pcd: np.ndarray, *, hammer_anchor_xy: np.ndarray) -> float:
    frame = np.asarray(frame_pcd, dtype=np.float32)
    if frame.ndim != 2 or frame.shape[1] < 3:
        return float(np.asarray(hammer_anchor_xy, dtype=np.float32).reshape(-1)[1] + 0.113)
    xyz = np.asarray(frame[:, :3], dtype=np.float32)
    xyz = xyz[np.isfinite(xyz).all(axis=1)]
    if xyz.shape[0] <= 0:
        return float(np.asarray(hammer_anchor_xy, dtype=np.float32).reshape(-1)[1] + 0.113)
    y_min = float(np.min(xyz[:, 1]))
    y_max = float(np.max(xyz[:, 1]))
    hammer_y = float(np.asarray(hammer_anchor_xy, dtype=np.float32).reshape(-1)[1])
    candidate = hammer_y + 0.113
    return float(np.clip(candidate, y_min + 0.08, y_max - 0.08))


def _build_wam_expert_hole_centers(*, table_z: float, center_y: float) -> np.ndarray:
    local = np.asarray(WAM_EXPERT_HOLE_LAYOUT_LOCAL, dtype=np.float32)
    hole_centers = np.zeros((local.shape[0], 3), dtype=np.float32)
    hole_centers[:, 0] = local[:, 0] + float(WAM_EXPERT_HOLE_GROUP_CENTER_X)
    hole_centers[:, 1] = local[:, 1] + float(center_y)
    hole_centers[:, 2] = float(table_z)
    return hole_centers


def _pcd_bounds_center_extent(pcd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(pcd, dtype=np.float32)
    xyz = np.asarray(arr[:, :3], dtype=np.float32)
    lo = np.min(xyz, axis=0)
    hi = np.max(xyz, axis=0)
    return ((lo + hi) * 0.5).astype(np.float32), (hi - lo).astype(np.float32)


def _make_world_from_local(anchor_local: np.ndarray, world_anchor: np.ndarray, rotation: np.ndarray | None = None) -> np.ndarray:
    rot = np.eye(3, dtype=np.float32) if rotation is None else np.asarray(rotation, dtype=np.float32).reshape(3, 3)
    anchor_local = np.asarray(anchor_local, dtype=np.float32).reshape(3)
    world_anchor = np.asarray(world_anchor, dtype=np.float32).reshape(3)
    transform = np.eye(4, dtype=np.float32)
    transform[:3, :3] = rot
    transform[:3, 3] = world_anchor - rot @ anchor_local
    return transform


def _interpolate_transform(a: np.ndarray, b: np.ndarray, alpha: float) -> np.ndarray:
    out = np.asarray(a, dtype=np.float32).copy()
    out[:3, 3] = (1.0 - float(alpha)) * np.asarray(a, dtype=np.float32)[:3, 3] + float(alpha) * np.asarray(b, dtype=np.float32)[:3, 3]
    return out


def _fill_constant_transforms(schedule: np.ndarray, start: int, count: int, transform: np.ndarray) -> int:
    end = int(start + max(int(count), 0))
    if end > int(start):
        schedule[int(start):end] = np.repeat(np.asarray(transform, dtype=np.float32)[None, ...], end - int(start), axis=0)
    return end


def _force_mesh_vertex_color(mesh_local, rgb255: np.ndarray) -> None:
    import trimesh
    from trimesh.visual.material import PBRMaterial

    mesh = mesh_local
    vertex_count = int(np.asarray(getattr(mesh, "vertices", np.zeros((0, 3))), dtype=np.float32).shape[0])
    face_count = int(np.asarray(getattr(mesh, "faces", np.zeros((0, 3))), dtype=np.int32).shape[0])
    if vertex_count <= 0:
        return
    rgb = np.asarray(rgb255, dtype=np.float32).reshape(3)
    rgba = np.asarray([rgb[0], rgb[1], rgb[2], 255.0], dtype=np.uint8).reshape(1, 4)
    vertex_rgba = np.broadcast_to(rgba, (vertex_count, 4)).copy()
    mesh.visual = trimesh.visual.ColorVisuals(mesh=mesh, vertex_colors=vertex_rgba)
    if face_count > 0:
        mesh.visual.face_colors = np.broadcast_to(rgba, (face_count, 4)).copy()
    try:
        mesh.visual.material = PBRMaterial(baseColorFactor=rgba.reshape(4))
    except Exception:
        pass


def _fill_interpolated_transforms(schedule: np.ndarray, start: int, count: int, begin_tf: np.ndarray, end_tf: np.ndarray) -> int:
    cursor = int(start)
    for offset in range(max(int(count), 0)):
        alpha = float(offset + 1) / float(max(int(count), 1))
        schedule[cursor] = _interpolate_transform(begin_tf, end_tf, alpha)
        cursor += 1
    return cursor


def _build_target_transform_schedule(
    *,
    parsed_source: ParsedWamEmbodimentAugAcceptanceSource,
    target_assets,
    target_specs: list[dict[str, object]],
    round_count: int,
    hole_indices: list[int],
    timing: dict[str, int],
    total_frames: int,
    request_slot: int,
) -> tuple[list, dict[str, int], list[dict]]:
    target_assets = list(target_assets)
    if not target_assets:
        raise RuntimeError("WAM target transform schedule requires at least one target asset")
    schedules = [np.repeat(np.eye(4, dtype=np.float32)[None, ...], int(total_frames), axis=0) for _ in target_assets]
    target_anchor_locals: list[np.ndarray] = []
    target_extents: list[np.ndarray] = []
    for asset in target_assets:
        target_anchor_local, target_extent = _pcd_bounds_center_extent(asset.point_cloud_local)
        target_anchor_locals.append(np.asarray(target_anchor_local, dtype=np.float32))
        target_extents.append(np.asarray(target_extent, dtype=np.float32))
    cursor = 0
    grasp_stage_frames = {"start": 0, "end": int(timing["grasp_frames"])}
    for round_idx, schedule in enumerate(schedules):
        schedule[: int(timing["grasp_frames"])] = np.repeat(
            _make_world_from_local(target_anchor_locals[round_idx], _wam_stage_pose_center(round_idx))[None, ...],
            int(timing["grasp_frames"]),
            axis=0,
        )
    cursor = int(timing["grasp_frames"])
    round_summaries = []

    for round_idx, hole_index in enumerate(hole_indices):
        target_asset = target_assets[int(round_idx)]
        target_anchor_local = target_anchor_locals[int(round_idx)]
        target_extent = target_extents[int(round_idx)]
        target_spec_input = dict(target_specs[int(round_idx)] if int(round_idx) < len(target_specs) else {})
        target_half_size = np.asarray(target_spec_input.get("half_size", WAM_TARGET_HALF_SIZE), dtype=np.float32).reshape(3)
        target_half_height = float(target_half_size[2])
        target_rgb255 = np.asarray(target_spec_input.get("color_rgb255", WAM_TARGET_RGB255), dtype=np.float32).reshape(3)
        schedule = schedules[int(round_idx)]
        spawn_center = _wam_spawn_pose_center(parsed_source, hole_index=hole_index, target_half_height=target_half_height)
        stage_center = _wam_stage_pose_center(round_idx)
        visible_tf = _make_world_from_local(target_anchor_local, spawn_center)
        hidden_tf = _make_world_from_local(target_anchor_local, stage_center)
        target_hit_anchor = np.array([
            spawn_center[0],
            spawn_center[1],
            float(spawn_center[2] + target_half_height),
        ], dtype=np.float32)

        stage_frames: dict[str, dict[str, int]] = {}
        substage_frames: dict[str, dict[str, int]] = {}

        follow_start = int(cursor)
        wait_start = int(cursor)
        cursor = _fill_constant_transforms(schedule, cursor, timing["follow_wait_frames"], hidden_tf)
        substage_frames["wait"] = {"start": int(wait_start), "end": int(cursor)}
        spawn_start = int(cursor)
        cursor = _fill_constant_transforms(schedule, cursor, timing["follow_spawn_frames"], visible_tf)
        substage_frames["spawn"] = {"start": int(spawn_start), "end": int(cursor)}
        approach_start = int(cursor)
        cursor = _fill_constant_transforms(schedule, cursor, timing["follow_approach_frames"], visible_tf)
        substage_frames["approach"] = {"start": int(approach_start), "end": int(cursor)}
        stage_frames["follow"] = {"start": int(follow_start), "end": int(cursor)}

        interact_start = int(cursor)
        cursor = _fill_constant_transforms(schedule, cursor, timing["interact_frames"], visible_tf)
        substage_frames["hit_window"] = {"start": int(interact_start), "end": int(cursor)}
        stage_frames["interact"] = {"start": int(interact_start), "end": int(cursor)}

        recover_start = int(cursor)
        retract_start = int(cursor)
        cursor = _fill_constant_transforms(schedule, cursor, timing["recover_retract_frames"], visible_tf)
        substage_frames["retract"] = {"start": int(retract_start), "end": int(cursor)}
        despawn_start = int(cursor)
        cursor = _fill_constant_transforms(schedule, cursor, timing["recover_despawn_frames"], hidden_tf)
        substage_frames["despawn"] = {"start": int(despawn_start), "end": int(cursor)}
        return_ready_start = int(cursor)
        cursor = _fill_constant_transforms(schedule, cursor, timing["recover_return_ready_frames"], hidden_tf)
        substage_frames["return_ready"] = {"start": int(return_ready_start), "end": int(cursor)}
        stage_frames["recover"] = {"start": int(recover_start), "end": int(cursor)}

        round_summaries.append({
            "round_index": int(round_idx),
            "request_slot": int(request_slot),
            "hole_index": int(hole_index),
            "target_spec": {
                "kind": TARGET_ASSET_KIND,
                "asset_factory_id": str(target_asset.meta.get("asset_factory_id", TARGET_ASSET_FACTORY_ID)),
                "asset_scope": str(target_asset.meta.get("asset_scope", TARGET_ASSET_SCOPE)),
                "asset_contract": str(target_asset.meta.get("asset_contract", TARGET_ASSET_CONTRACT)),
                "asset_source_kind": str(target_asset.meta.get("asset_source_kind", TARGET_ASSET_SOURCE_KIND)),
                "role_scene_contract": str(target_asset.meta.get("role_scene_contract", "role_geometry_asset_plus_frame_state")),
                "mesh_name": str(target_asset.meta.get("mesh_name", TARGET_MESH_NAME_DEFAULT)),
                "extent": np.asarray(target_extent, dtype=np.float32).tolist(),
                "half_size": np.asarray(target_half_size, dtype=np.float32).tolist(),
                "scale": np.asarray(target_spec_input.get("scale", np.ones((3,), dtype=np.float32)), dtype=np.float32).reshape(3).tolist(),
                "color_index": int(target_spec_input.get("color_index", -1)),
                "color_rgb": (np.asarray(target_rgb255, dtype=np.float32) / 255.0).astype(np.float32).tolist(),
                "color_rgb255": np.asarray(target_rgb255, dtype=np.float32).tolist(),
            },
            "target_spawn_pose": spawn_center.tolist(),
            "target_stage_pose": stage_center.tolist(),
            "target_hit_anchor": target_hit_anchor.tolist(),
            "stage_frames": stage_frames,
            "substage_frames": substage_frames,
            "appearance_module": "follow",
            "disappearance_module": "recover",
            "interact_completed": True,
            "recover_completed": True,
            "hit_results": {
                "kind": "time_window_completion",
                "interact_completed": True,
            },
        })

    if cursor < int(total_frames):
        for round_idx, schedule in enumerate(schedules):
            final_hidden_tf = _make_world_from_local(target_anchor_locals[round_idx], _wam_stage_pose_center(round_idx))
            _fill_constant_transforms(schedule, cursor, int(total_frames) - int(cursor), final_hidden_tf)
    return schedules, grasp_stage_frames, round_summaries


def _rotation_schedule_row_to_matrix(ctx, row: np.ndarray | None) -> np.ndarray:
    if row is None:
        return np.eye(3, dtype=np.float32)
    rot_row = np.asarray(row, dtype=np.float32).reshape(-1)
    if rot_row.size < 3:
        return np.eye(3, dtype=np.float32)
    try:
        rot = ctx._euler_xyz_to_rot(float(rot_row[0]), float(rot_row[1]), float(rot_row[2]))
        return np.asarray(rot, dtype=np.float32).reshape(3, 3)
    except Exception:
        return np.eye(3, dtype=np.float32)


def _wam_stage_pose_center(round_idx: int) -> np.ndarray:
    center = np.asarray(WAM_TARGET_STAGE_BASE, dtype=np.float32).copy()
    center[1] += float(int(round_idx)) * float(WAM_TARGET_STAGE_STEP_Y)
    return center


def _wam_spawn_pose_center(parsed_source: ParsedWamEmbodimentAugAcceptanceSource, *, hole_index: int, target_half_height: float | None = None) -> np.ndarray:
    hole_center_xy = np.asarray(parsed_source.hole_centers[int(hole_index), :2], dtype=np.float32)
    half_height = float(WAM_TARGET_HALF_SIZE[2]) if target_half_height is None else float(target_half_height)
    return np.array([
        float(hole_center_xy[0]),
        float(hole_center_xy[1]),
        float(parsed_source.table_z + half_height),
    ], dtype=np.float32)


def _build_wam_follow_target_schedule(
    parsed_source: ParsedWamEmbodimentAugAcceptanceSource,
    *,
    hole_index: int,
    frame_count: int,
    round_summaries: list[dict] | None = None,
    round_idx: int | None = None,
) -> np.ndarray:
    target_half_height = _target_half_height_for_round(round_summaries, round_idx=int(hole_index if round_idx is None else round_idx))
    target_anchor = _build_wam_pre_hit_anchor(parsed_source, hole_index=hole_index, target_half_height=target_half_height)
    return np.repeat(np.asarray(target_anchor, dtype=np.float32).reshape(1, 3), int(max(frame_count, 0)), axis=0)


def _build_wam_target_hit_anchor(parsed_source: ParsedWamEmbodimentAugAcceptanceSource, *, hole_index: int, target_half_height: float | None = None, round_summaries: list[dict] | None = None, round_idx: int | None = None) -> np.ndarray:
    half_height = _target_half_height_for_round(round_summaries, round_idx=int(hole_index if round_idx is None else round_idx)) if target_half_height is None else float(target_half_height)
    spawn_center = _wam_spawn_pose_center(parsed_source, hole_index=hole_index, target_half_height=half_height)
    return np.array([
        float(spawn_center[0] + 0.05),
        float(spawn_center[1] - 0.05),
        float(spawn_center[2] + half_height),
    ], dtype=np.float32)


def _build_wam_pre_hit_anchor(parsed_source: ParsedWamEmbodimentAugAcceptanceSource, *, hole_index: int, target_half_height: float | None = None) -> np.ndarray:
    target_hit_anchor = _build_wam_target_hit_anchor(parsed_source, hole_index=hole_index, target_half_height=target_half_height)
    return np.array([
        float(target_hit_anchor[0]),
        float(target_hit_anchor[1]),
        float(target_hit_anchor[2] + 0.055),
    ], dtype=np.float32)


def _build_wam_follow_terminal_anchor(
    parsed_source: ParsedWamEmbodimentAugAcceptanceSource,
    *,
    hole_index: int,
    source_interact_first_xyz: np.ndarray | None,
    source_interact_hit_xyz: np.ndarray | None,
    round_summaries: list[dict] | None = None,
    round_idx: int | None = None,
) -> tuple[np.ndarray, str, np.ndarray | None]:
    target_half_height = _target_half_height_for_round(round_summaries, round_idx=int(hole_index if round_idx is None else round_idx))
    target_hit_anchor = _build_wam_target_hit_anchor(parsed_source, hole_index=hole_index, target_half_height=target_half_height)
    if source_interact_first_xyz is None or source_interact_hit_xyz is None:
        return _build_wam_pre_hit_anchor(parsed_source, hole_index=hole_index, target_half_height=target_half_height), "pre_hit_anchor_fallback", target_hit_anchor
    source_first = np.asarray(source_interact_first_xyz, dtype=np.float32).reshape(3)
    source_hit = np.asarray(source_interact_hit_xyz, dtype=np.float32).reshape(3)
    return source_first + (target_hit_anchor - source_hit), "source_interact_first_aligned_to_target_hit", target_hit_anchor


def _retarget_wam_schedule_terminal(schedule: np.ndarray, *, target_terminal_anchor: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    schedule_xyz = np.asarray(schedule, dtype=np.float32).copy()
    if schedule_xyz.ndim != 2 or schedule_xyz.shape[0] <= 0 or schedule_xyz.shape[1] < 3:
        return schedule_xyz, np.zeros((3,), dtype=np.float32)
    target_xyz = np.asarray(target_terminal_anchor, dtype=np.float32).reshape(3)
    terminal_offset = np.asarray(target_xyz - schedule_xyz[-1, :3], dtype=np.float32)
    if schedule_xyz.shape[0] == 1:
        schedule_xyz[0, :3] = target_xyz
        return schedule_xyz, terminal_offset
    alphas = np.linspace(0.0, 1.0, int(schedule_xyz.shape[0]), dtype=np.float32).reshape(-1, 1)
    schedule_xyz[:, :3] += alphas * terminal_offset.reshape(1, 3)
    schedule_xyz[-1, :3] = target_xyz
    return schedule_xyz, terminal_offset


def _resolve_follow_branch_mode(ctx) -> str:
    mode = str(getattr(ctx, "dynamic_follow_branch_mode", "motion_plan") or "motion_plan").strip().lower()
    return mode if mode else "motion_plan"


def _resolve_recover_branch_mode(ctx, follow_branch_mode: str | None = None) -> str:
    fallback_mode = str(follow_branch_mode or _resolve_follow_branch_mode(ctx) or "motion_plan").strip().lower()
    mode = str(getattr(ctx, "dynamic_recover_mode", fallback_mode) or fallback_mode).strip().lower()
    return mode if mode else fallback_mode


def _build_wam_recover_target_hold_execution_plan(
    *,
    recover_length: int,
    recover_start: int,
    recover_target_frame: int,
    anchor_xyz: np.ndarray,
    recover_target_xyz: np.ndarray,
    meta: dict[str, object],
) -> recover_stage.RecoverExecutionPlan:
    total = int(max(recover_length, 0))
    if total <= 0:
        return recover_stage.RecoverExecutionPlan(
            schedule=np.zeros((0, 3), dtype=np.float32),
            source_frame_schedule=np.zeros((0,), dtype=np.int32),
            bridge_frame_count=0,
            replay_start_frame=int(recover_start),
            meta=dict(meta),
        )
    anchor = np.asarray(anchor_xyz, dtype=np.float32).reshape(3)
    target = np.asarray(recover_target_xyz, dtype=np.float32).reshape(3)
    if total == 1:
        schedule = target.reshape(1, 3).astype(np.float32)
    else:
        alpha = np.linspace(0.0, 1.0, total, dtype=np.float32).reshape(-1, 1)
        schedule = (anchor.reshape(1, 3) * (1.0 - alpha) + target.reshape(1, 3) * alpha).astype(np.float32)
        schedule[0] = anchor
        schedule[-1] = target
    return recover_stage.RecoverExecutionPlan(
        schedule=schedule,
        source_frame_schedule=np.full((total,), int(recover_target_frame), dtype=np.int32),
        bridge_frame_count=int(total),
        replay_start_frame=int(recover_start + total),
        meta=dict(meta),
    )


def _apply_post_recover_wait_in_place(
    ee_xyz_schedule: np.ndarray,
    *,
    round_summaries: list[dict],
    round_idx: int,
    recover_end: int,
    terminal_xyz: np.ndarray,
) -> dict[str, object]:
    """recover 结束后保持末端原地等待，再把下一轮 approach 平滑接回原 follow 终点。"""
    schedule = np.asarray(ee_xyz_schedule, dtype=np.float32)
    terminal = np.asarray(terminal_xyz, dtype=np.float32).reshape(3)
    total_frames = int(schedule.shape[0])
    hold_start = int(np.clip(int(recover_end), 0, total_frames))
    if hold_start >= total_frames:
        return {
            "enabled": False,
            "reason": "recover_end_out_of_range",
            "hold_frame_range": [int(hold_start), int(hold_start - 1)],
            "blend_frame_range": [int(hold_start), int(hold_start - 1)],
        }

    next_item = None
    next_round_idx = int(round_idx) + 1
    if 0 <= next_round_idx < len(round_summaries):
        next_item = round_summaries[next_round_idx]

    if next_item is None:
        hold_end = total_frames
        blend_start = total_frames
        blend_end = total_frames
    else:
        next_stage_frames = dict(next_item.get("stage_frames", {}) or {})
        next_follow = dict(next_stage_frames.get("follow", {}) or {})
        next_substage = dict(next_item.get("substage_frames", {}) or {})
        next_approach = dict(next_substage.get("approach", {}) or {})
        follow_start = int(next_follow.get("start", hold_start) or hold_start)
        follow_end = int(next_follow.get("end", follow_start) or follow_start)
        approach_start = int(next_approach.get("start", follow_start) or follow_start)
        hold_end = int(np.clip(max(hold_start, approach_start), hold_start, total_frames))
        blend_start = int(np.clip(max(hold_end, follow_start), 0, total_frames))
        blend_end = int(np.clip(max(blend_start, follow_end), 0, total_frames))

    if hold_end > hold_start:
        schedule[hold_start:hold_end] = np.repeat(terminal.reshape(1, 3), int(hold_end - hold_start), axis=0)

    blend_delta_norm = 0.0
    if blend_end > blend_start:
        segment = np.asarray(schedule[blend_start:blend_end], dtype=np.float32).copy()
        if int(segment.shape[0]) > 0:
            delta = terminal - np.asarray(segment[0], dtype=np.float32).reshape(3)
            blend_delta_norm = float(np.linalg.norm(delta))
            if int(segment.shape[0]) == 1:
                weights = np.ones((1, 1), dtype=np.float32)
            else:
                weights = np.linspace(1.0, 0.0, int(segment.shape[0]), dtype=np.float32).reshape(-1, 1)
            schedule[blend_start:blend_end] = segment + weights * delta.reshape(1, 3)

    return {
        "enabled": True,
        "mode": "post_recover_wait_in_place",
        "next_round_index": None if next_item is None else int(next_round_idx),
        "hold_frame_range": [int(hold_start), int(max(hold_end - 1, hold_start - 1))],
        "blend_frame_range": [int(blend_start), int(max(blend_end - 1, blend_start - 1))],
        "terminal_xyz": terminal.tolist(),
        "blend_delta_norm": float(blend_delta_norm),
    }



def _apply_wam_recover_motion_plan(
    ctx,
    *,
    parsed_source: ParsedWamEmbodimentAugAcceptanceSource,
    source_keyframes: dict[str, int],
    ee_xyz_schedule: np.ndarray,
    source_frame_schedule: np.ndarray,
    round_summaries: list[dict],
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    updated_schedule = np.asarray(ee_xyz_schedule, dtype=np.float32).copy()
    updated_source_frame_schedule = np.asarray(source_frame_schedule, dtype=np.int32).copy()
    follow_branch_mode = _resolve_follow_branch_mode(ctx)
    recover_branch_mode = _resolve_recover_branch_mode(ctx, follow_branch_mode)
    recover_max_step_xy = float(
        getattr(ctx, "dynamic_recover_max_step_xy", getattr(ctx, "dynamic_follow_max_step_xy", 0.040)) or 0.040
    )
    recover_max_step_z = float(
        getattr(ctx, "dynamic_recover_max_step_z", getattr(ctx, "dynamic_hit_recover_step", 0.020)) or 0.020
    )
    recover_min_bridge_frame_count = int(getattr(ctx, "dynamic_recover_min_bridge_frame_count", 1) or 1)
    source_len = int(np.asarray(parsed_source.end_pose).shape[0])
    if source_len <= 0:
        return updated_schedule, updated_source_frame_schedule, {
            "enabled": False,
            "status": "missing_source_end_pose",
            "branch_mode": str(recover_branch_mode),
            "rounds": [],
        }

    max_source_idx = max(source_len - 1, 0)
    recover_target_frame = int(np.clip(int(source_keyframes.get("recover_target_frame", 0) or 0), 0, max_source_idx))
    round_debug: list[dict[str, object]] = []

    for round_idx, item in enumerate(round_summaries):
        stage_frames = dict(item.get("stage_frames", {}) or {})
        interact_bounds = dict(stage_frames.get("interact", {}) or {})
        recover_bounds = dict(stage_frames.get("recover", {}) or {})
        interact_end = int(interact_bounds.get("end", -1))
        recover_start = int(recover_bounds.get("start", -1))
        recover_end = int(recover_bounds.get("end", -1))
        recover_length = max(int(recover_end - recover_start), 0)
        round_index = int(item.get("round_index", round_idx))

        if interact_end <= 0 or recover_start < 0 or recover_length <= 0 or recover_end > int(updated_schedule.shape[0]):
            debug_item = {
                "round_index": int(round_index),
                "status": "skipped_invalid_stage_frames",
                "recover_frame_range": [int(recover_start), int(recover_end - 1)],
                "recover_motion_plan_status": "skipped_invalid_stage_frames",
                "recover_mode_requested": str(recover_branch_mode),
            }
            round_debug.append(debug_item)
            item.update(debug_item)
            continue

        anchor_frame = int(min(max(interact_end - 1, 0), updated_schedule.shape[0] - 1))
        anchor_xyz = np.asarray(updated_schedule[anchor_frame], dtype=np.float32)
        seed_source_frame_idx = int(np.clip(int(updated_source_frame_schedule[anchor_frame]), 0, max_source_idx))
        seed_source_endpose_row = np.asarray(parsed_source.end_pose[seed_source_frame_idx], dtype=np.float32)

        max_source_start = max(source_len - recover_length, 0)
        preferred_source_start = int(np.clip(recover_target_frame, 0, max_source_idx))
        recover_source_start = int(min(preferred_source_start, max_source_start))
        recover_source_end = int(recover_source_start + recover_length)
        recover_window = recover_stage.RecoverStageWindow(start=recover_source_start, end=recover_source_end)
        source_recover_template = np.asarray(
            parsed_source.source_ee_xyz_schedule[recover_window.start:recover_window.end],
            dtype=np.float32,
        )
        if int(source_recover_template.shape[0]) != int(recover_window.length):
            raise RuntimeError(
                f"WAM recover source template 长度不匹配: template={source_recover_template.shape[0]} window={recover_window.length}"
            )

        active_xyz_slice = slice(7, 10) if parsed_source.resolved_active_arm == "right" else slice(0, 3)
        active_rpy_slice = slice(10, 13) if parsed_source.resolved_active_arm == "right" else slice(3, 6)
        recover_target_endpose_row = np.asarray(parsed_source.end_pose[recover_target_frame], dtype=np.float32)
        recover_target_xyz = np.asarray(recover_target_endpose_row[active_xyz_slice], dtype=np.float32).reshape(3)
        recover_target_rpy = np.asarray(recover_target_endpose_row[active_rpy_slice], dtype=np.float32).reshape(3)
        if (
            parsed_source.source_ee_rotation_schedule is not None
            and int(parsed_source.source_ee_rotation_schedule.shape[0]) > int(recover_target_frame)
        ):
            recover_target_rpy = np.asarray(
                parsed_source.source_ee_rotation_schedule[recover_target_frame],
                dtype=np.float32,
            ).reshape(3)

        motion_plan_seed_endpose_row = _compose_motion_plan_seed_row(
            seed_source_endpose_row,
            anchor_xyz,
            active_arm=parsed_source.resolved_active_arm,
        )
        if recover_branch_mode == "motion_plan":
            active_side = motion_plan_adapter._resolve_active_side(ctx, parsed_source.resolved_active_arm)
            seed_active_q, seed_meta = motion_plan_adapter._solve_seed_active_q_from_endpose_row(
                ctx,
                motion_plan_seed_endpose_row,
                active_side,
            )
            recover_target_joint_row = np.asarray(parsed_source.source_joint_action[recover_target_frame], dtype=np.float32)
            target_active_q = motion_plan_adapter._extract_active_qpos(ctx, recover_target_joint_row, active_side)
            planner_meta: dict[str, object] = {}
            planner_fallback_reason = ""
            recover_execution_plan = None

            if seed_active_q is None:
                planner_fallback_reason = str(seed_meta.get("reason", "recover seed IK failed"))
                planner_meta = dict(seed_meta)
            elif target_active_q is None:
                planner_fallback_reason = "无法从 recover_target_frame 的 source_joint_action 提取 active_q"
                planner_meta = {
                    "recover_target_joint_shape": list(recover_target_joint_row.shape),
                }
            else:
                yml_path = motion_plan_adapter._resolve_curobo_yml_path(ctx, active_arm=active_side)
                robot_pose = getattr(ctx, f"ik_robot_pose_{active_side}", None)
                active_joint_names = motion_plan_adapter._get_active_joint_names(ctx, active_arm=active_side)
                if not yml_path:
                    planner_fallback_reason = "未找到可用 curobo.yml"
                    planner_meta = dict(seed_meta)
                elif robot_pose is None:
                    planner_fallback_reason = f"缺少 ik_robot_pose_{active_side}"
                    planner_meta = dict(seed_meta)
                elif not active_joint_names:
                    planner_fallback_reason = "缺少 active_joint_names"
                    planner_meta = dict(seed_meta)
                else:
                    planner, planner_cache_hit = motion_plan_adapter._get_or_create_planner(
                        robot_pose=np.asarray(robot_pose, dtype=np.float64).reshape(-1),
                        active_joint_names=active_joint_names,
                        yml_path=yml_path,
                    )
                    plan_result = planner.plan_joint_path(
                        np.asarray(seed_active_q, dtype=np.float32),
                        np.asarray(target_active_q, dtype=np.float32),
                    )
                    common_meta = motion_plan_adapter._build_motion_plan_meta(
                        meta={
                            "stage": "recover",
                            "mode": "motion_plan",
                            "planner_goal_type": "recover_target_frame_source_joint",
                        },
                        planner_cache_hit=planner_cache_hit,
                        target_mode="joint_target",
                        yml_path=yml_path,
                        active_side=active_side,
                        seed_meta=seed_meta,
                        extra={
                            "recover_target_frame": int(recover_target_frame),
                            "planner_target_active_q": np.asarray(target_active_q, dtype=np.float32).tolist(),
                        },
                    )
                    status = str(plan_result.get("status", "Fail"))
                    if status.lower() != "success":
                        planner_fallback_reason = str(plan_result.get("reason", "recover planner failed"))
                        planner_meta = {
                            **common_meta,
                            "reason": planner_fallback_reason,
                        }
                    else:
                        joint_path = np.asarray(
                            plan_result.get("position", np.zeros((0, np.asarray(target_active_q, dtype=np.float32).shape[0]), dtype=np.float32)),
                            dtype=np.float32,
                        )
                        if joint_path.ndim != 2 or joint_path.shape[0] == 0:
                            planner_fallback_reason = "planner 返回空 joint path"
                            planner_meta = {
                                **common_meta,
                                "reason": planner_fallback_reason,
                            }
                        else:
                            sampled_joint_path, recover_schedule = motion_plan_adapter._joint_path_to_xyz_schedule(
                                ctx,
                                joint_path=joint_path,
                                target_len=recover_length,
                                active_side=active_side,
                                anchor_xyz=anchor_xyz,
                                include_anchor_frame=True,
                            )
                            recover_execution_plan = recover_stage.RecoverExecutionPlan(
                                schedule=np.asarray(recover_schedule, dtype=np.float32),
                                source_frame_schedule=np.full((recover_length,), int(recover_target_frame), dtype=np.int32),
                                bridge_frame_count=int(recover_length),
                                replay_start_frame=int(recover_start + recover_length),
                                meta={
                                    "recover_mode": "motion_plan",
                                    "recover_strategy": "joint_target_from_recover_keyframe_source_q",
                                    "replay_removed": True,
                                    "gripper_policy": "hold_from_recover_target_frame",
                                    "planner_status": "success",
                                    "planner_backend": "curobo",
                                    "bridge_frame_count": int(recover_length),
                                    "recover_target_frame": int(recover_target_frame),
                                    "recover_target_xyz": recover_target_xyz.tolist(),
                                    "recover_target_rpy": recover_target_rpy.tolist(),
                                    "recover_target_active_q": np.asarray(target_active_q, dtype=np.float32).tolist(),
                                    "planner_meta": {
                                        **common_meta,
                                        "planner_joint_path_steps": int(joint_path.shape[0]),
                                        "planner_resampled_steps": int(sampled_joint_path.shape[0]),
                                    },
                                },
                            )

            if recover_execution_plan is None:
                recover_fallback_meta = {
                    "recover_mode": "motion_plan",
                    "recover_strategy": "target_frame_hold_after_planner_failure",
                    "replay_removed": True,
                    "gripper_policy": "hold_from_recover_target_frame",
                    "planner_status": "fallback_target_hold",
                    "planner_fallback_reason": str(planner_fallback_reason or "recover planner failed"),
                    "recover_target_frame": int(recover_target_frame),
                    "recover_target_xyz": recover_target_xyz.tolist(),
                    "recover_target_rpy": recover_target_rpy.tolist(),
                    "bridge_frame_count": int(recover_length),
                    "planner_meta": dict(planner_meta or {}),
                }
                recover_execution_plan = _build_wam_recover_target_hold_execution_plan(
                    recover_length=recover_length,
                    recover_start=recover_start,
                    recover_target_frame=recover_target_frame,
                    anchor_xyz=anchor_xyz,
                    recover_target_xyz=recover_target_xyz,
                    meta=recover_fallback_meta,
                )
        else:
            recover_target_rpy_schedule = None
            if parsed_source.source_ee_rotation_schedule is not None:
                recover_target_rpy_schedule = np.asarray(
                    parsed_source.source_ee_rotation_schedule[recover_window.start:recover_window.end],
                    dtype=np.float32,
                )
            recover_execution_plan = recover_stage.build_recover_execution_plan(
                source_recover_template,
                recover_window=recover_window,
                anchor_xyz=anchor_xyz,
                max_step_xy=recover_max_step_xy,
                max_step_z=recover_max_step_z,
                min_bridge_frame_count=recover_min_bridge_frame_count,
                mode=recover_branch_mode,
                motion_plan_ctx=ctx,
                motion_plan_target_rpy_schedule=recover_target_rpy_schedule,
                motion_plan_seed_endpose_row=motion_plan_seed_endpose_row,
                motion_plan_active_arm=parsed_source.resolved_active_arm,
            )
        recover_schedule = np.asarray(recover_execution_plan.schedule, dtype=np.float32)
        recover_source_schedule = np.asarray(recover_execution_plan.source_frame_schedule, dtype=np.int32)
        if int(recover_schedule.shape[0]) != int(recover_length):
            raise RuntimeError(
                f"WAM recover schedule 长度不匹配: recover={recover_schedule.shape[0]} window={recover_length}"
            )
        if int(recover_source_schedule.shape[0]) != int(recover_length):
            raise RuntimeError(
                f"WAM recover source_frame_schedule 长度不匹配: source={recover_source_schedule.shape[0]} window={recover_length}"
            )

        clipped_recover_source_schedule = np.clip(recover_source_schedule, 0, max_source_idx).astype(np.int32)
        updated_schedule[recover_start:recover_end] = recover_schedule
        updated_source_frame_schedule[recover_start:recover_end] = clipped_recover_source_schedule
        post_recover_wait_meta = _apply_post_recover_wait_in_place(
            updated_schedule,
            round_summaries=round_summaries,
            round_idx=int(round_idx),
            recover_end=int(recover_end),
            terminal_xyz=np.asarray(recover_schedule[-1], dtype=np.float32),
        )

        recover_meta = dict(getattr(recover_execution_plan, "meta", {}) or {})
        debug_item = {
            "round_index": int(round_index),
            "status": "ok",
            "recover_frame_range": [int(recover_start), int(recover_end - 1)],
            "recover_source_frame_range": [
                int(clipped_recover_source_schedule[0]),
                int(clipped_recover_source_schedule[-1]),
            ],
            "recover_source_window": [int(recover_source_start), int(recover_source_end - 1)],
            "recover_anchor_xyz": anchor_xyz.tolist(),
            "recover_mode_requested": str(recover_branch_mode),
            "recover_motion_plan_status": str(
                recover_meta.get("planner_status", recover_meta.get("recover_mode", recover_branch_mode))
            ),
            "recover_bridge_frame_count": int(recover_execution_plan.bridge_frame_count),
            "recover_replay_start_frame": int(recover_execution_plan.replay_start_frame),
            "recover_plan_meta": recover_meta,
            "post_recover_wait_in_place": post_recover_wait_meta,
        }
        fallback_reason = str(recover_meta.get("planner_fallback_reason", "") or "").strip()
        if fallback_reason:
            debug_item["recover_fallback_reason"] = fallback_reason
        round_debug.append(debug_item)
        item.update(debug_item)

    overall_status = "ok"
    if not round_debug:
        overall_status = "no_rounds"
    elif any(str(item.get("status", "")) != "ok" for item in round_debug):
        overall_status = "partial"

    return updated_schedule, updated_source_frame_schedule, {
        "enabled": True,
        "status": overall_status,
        "branch_mode": str(recover_branch_mode),
        "max_step_xy": float(recover_max_step_xy),
        "max_step_z": float(recover_max_step_z),
        "min_bridge_frame_count": int(recover_min_bridge_frame_count),
        "recover_target_frame": int(recover_target_frame),
        "rounds": round_debug,
    }


def _compose_motion_plan_seed_row(source_endpose_row: np.ndarray, anchor_xyz: np.ndarray, *, active_arm: str) -> np.ndarray:
    seed_row = np.asarray(source_endpose_row, dtype=np.float32).copy()
    xyz_slice = slice(7, 10) if active_arm == "right" else slice(0, 3)
    seed_row[xyz_slice] = np.asarray(anchor_xyz, dtype=np.float32).reshape(3)
    return seed_row


def _apply_generated_ee_schedule_to_end_pose(end_pose: np.ndarray, *, ee_xyz_schedule: np.ndarray, active_arm: str) -> np.ndarray:
    out = np.asarray(end_pose, dtype=np.float32).copy()
    xyz_slice = slice(7, 10) if active_arm == "right" else slice(0, 3)
    schedule = np.asarray(ee_xyz_schedule, dtype=np.float32)
    if out.shape[0] == schedule.shape[0]:
        out[:, xyz_slice] = schedule
    return out


def _build_wam_interact_template(parsed_source: ParsedWamEmbodimentAugAcceptanceSource, *, source_keyframes: dict[str, int]) -> np.ndarray:
    source_schedule = np.asarray(parsed_source.source_ee_xyz_schedule, dtype=np.float32)
    if source_schedule.ndim != 2 or source_schedule.shape[1] < 3:
        raise RuntimeError(f"WAM source EE xyz schedule 非法: shape={source_schedule.shape}")
    if source_schedule.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float32)
    max_idx = int(source_schedule.shape[0] - 1)
    interact_start = int(np.clip(int(source_keyframes.get("interact_start", 0) or 0), 0, max_idx))
    interact_end_inclusive = int(np.clip(int(source_keyframes.get("interact_end", interact_start) or interact_start), interact_start, max_idx))
    interact_stop = int(interact_end_inclusive + 1)
    template = np.asarray(source_schedule[interact_start:interact_stop], dtype=np.float32)
    if template.shape[0] == 0:
        return np.repeat(source_schedule[interact_start:interact_start + 1], 1, axis=0)
    return template.astype(np.float32)


def _build_wam_source_interact_anchor(parsed_source: ParsedWamEmbodimentAugAcceptanceSource) -> np.ndarray:
    if int(np.asarray(parsed_source.hole_centers).shape[0]) <= 0:
        return np.zeros((3,), dtype=np.float32)
    hole_center_xy = np.asarray(parsed_source.hole_centers[0, :2], dtype=np.float32)
    return np.array([
        float(hole_center_xy[0]),
        float(hole_center_xy[1]),
        float(parsed_source.table_z + float(WAM_TARGET_HALF_SIZE[2] * 2.0) + 0.055),
    ], dtype=np.float32)


def _retarget_wam_interact_schedule(
    *,
    parsed_source: ParsedWamEmbodimentAugAcceptanceSource,
    source_keyframes: dict[str, int],
    ee_xyz_schedule: np.ndarray,
    round_summaries: list[dict],
) -> tuple[np.ndarray, dict[str, object]]:
    updated_schedule = np.asarray(ee_xyz_schedule, dtype=np.float32).copy()
    source_interact_template = _build_wam_interact_template(parsed_source, source_keyframes=source_keyframes)
    if source_interact_template.shape[0] == 0:
        return updated_schedule, {
            "enabled": False,
            "status": "empty_source_interact_template",
            "source_interact_frame_range": [0, -1],
            "source_interact_template_length": 0,
            "rounds": [],
        }

    source_interact_anchor = np.asarray(source_interact_template[0, :3], dtype=np.float32)
    source_interact_hit_local_idx = int(np.argmin(source_interact_template[:, 2]))
    source_interact_hit_xyz = np.asarray(source_interact_template[source_interact_hit_local_idx, :3], dtype=np.float32)
    source_pre_hit_anchor = _build_wam_source_interact_anchor(parsed_source)
    follow_reference_offset_xy = np.asarray(source_pre_hit_anchor[:2] - source_interact_anchor[:2], dtype=np.float32)
    source_interact_start = int(np.clip(int(source_keyframes.get("interact_start", 0) or 0), 0, max(int(parsed_source.source_ee_xyz_schedule.shape[0]) - 1, 0)))
    source_interact_end = int(np.clip(int(source_keyframes.get("interact_end", source_interact_start) or source_interact_start), source_interact_start, max(int(parsed_source.source_ee_xyz_schedule.shape[0]) - 1, 0)))
    round_debug: list[dict[str, object]] = []

    for round_idx, item in enumerate(round_summaries):
        stage_frames = dict(item.get("stage_frames", {}) or {})
        follow_bounds = dict(stage_frames.get("follow", {}) or {})
        interact_bounds = dict(stage_frames.get("interact", {}) or {})
        follow_start = int(follow_bounds.get("start", -1))
        follow_end = int(follow_bounds.get("end", -1))
        interact_start = int(interact_bounds.get("start", -1))
        interact_end = int(interact_bounds.get("end", -1))
        interact_length = max(int(interact_end - interact_start), 0)
        if follow_start < 0 or follow_end <= follow_start or interact_start < 0 or interact_end <= interact_start or interact_length <= 0:
            round_debug.append({
                "round_index": int(round_idx),
                "status": "skipped_invalid_stage_frames",
                "follow_frame_range": [int(follow_start), int(follow_end - 1)],
                "interact_frame_range": [int(interact_start), int(interact_end - 1)],
            })
            continue
        follow_terminal_idx = int(min(max(follow_end - 1, 0), updated_schedule.shape[0] - 1))
        interact_anchor_xyz = np.asarray(updated_schedule[follow_terminal_idx], dtype=np.float32)
        hole_index = int(item.get("hole_index", round_idx))
        try:
            target_hit_anchor = _build_wam_target_hit_anchor(parsed_source, hole_index=hole_index, round_summaries=round_summaries, round_idx=round_idx)
            target_hit_anchor_source = "wam_offset_target_hit_anchor"
        except Exception:
            target_hit_anchor = np.asarray(item.get("target_hit_anchor", interact_anchor_xyz), dtype=np.float32).reshape(3)
            target_hit_anchor_source = "round_summary_target_hit_anchor"
        interact_offset = target_hit_anchor - source_interact_hit_xyz
        interact_schedule = np.asarray(source_interact_template, dtype=np.float32) + interact_offset.reshape(1, 3)
        if int(interact_schedule.shape[0]) != int(interact_length):
            if int(interact_schedule.shape[0]) > int(interact_length):
                interact_schedule = np.asarray(interact_schedule[:interact_length], dtype=np.float32)
            else:
                pad_row = np.asarray(interact_schedule[-1:], dtype=np.float32)
                pad = np.repeat(pad_row, int(interact_length - interact_schedule.shape[0]), axis=0)
                interact_schedule = np.concatenate([np.asarray(interact_schedule, dtype=np.float32), pad], axis=0)
        updated_schedule[interact_start:interact_end] = np.asarray(interact_schedule, dtype=np.float32)
        continuity_ok = bool(np.allclose(updated_schedule[interact_start], interact_anchor_xyz, atol=1e-6))
        round_debug.append({
            "round_index": int(round_idx),
            "status": "retargeted",
            "hole_index": int(item.get("hole_index", round_idx)),
            "follow_frame_range": [int(follow_start), int(follow_end - 1)],
            "interact_frame_range": [int(interact_start), int(interact_end - 1)],
            "source_interact_frame_range": [int(source_interact_start), int(source_interact_end)],
            "source_interact_first_ee_xyz": source_interact_anchor.tolist(),
            "source_interact_hit_xyz": source_interact_hit_xyz.tolist(),
            "source_interact_hit_local_idx": int(source_interact_hit_local_idx),
            "source_pre_hit_anchor_xyz": source_pre_hit_anchor.tolist(),
            "follow_reference_offset_xy": follow_reference_offset_xy.tolist(),
            "follow_terminal_ee_xyz": interact_anchor_xyz.tolist(),
            "interact_anchor_xyz": interact_anchor_xyz.tolist(),
            "target_hit_anchor_xyz": target_hit_anchor.tolist(),
            "target_hit_anchor_source": str(target_hit_anchor_source),
            "interact_offset_xyz": interact_offset.tolist(),
            "interact_retargeted": True,
            "continuity_ok": continuity_ok,
            "interact_schedule_head": np.asarray(interact_schedule[: min(3, interact_schedule.shape[0])], dtype=np.float32).tolist(),
            "interact_schedule_tail": np.asarray(interact_schedule[max(interact_schedule.shape[0] - 3, 0):], dtype=np.float32).tolist(),
        })
    return updated_schedule, {
        "enabled": True,
        "status": "ok",
        "source_interact_frame_range": [int(source_interact_start), int(source_interact_end)],
        "source_interact_template_length": int(source_interact_template.shape[0]),
        "source_interact_first_ee_xyz": source_interact_anchor.tolist(),
        "source_interact_hit_xyz": source_interact_hit_xyz.tolist(),
        "source_interact_hit_local_idx": int(source_interact_hit_local_idx),
        "source_pre_hit_anchor_xyz": source_pre_hit_anchor.tolist(),
        "follow_reference_offset_xy": follow_reference_offset_xy.tolist(),
        "rounds": round_debug,
    }


def _build_follow_motion_plan_schedule(
    ctx,
    *,
    parsed_source: ParsedWamEmbodimentAugAcceptanceSource,
    timing: dict[str, int],
    hole_indices: list[int],
    total_frames: int,
    source_frame_schedule: np.ndarray,
    round_summaries: list[dict] | None = None,
) -> dict[str, object]:
    base_schedule = np.asarray(parsed_source.source_ee_xyz_schedule[source_frame_schedule], dtype=np.float32)
    if base_schedule.shape[0] != int(total_frames):
        raise RuntimeError(f"WAM follow motion base schedule 帧数不匹配: {base_schedule.shape[0]} vs {total_frames}")
    ee_xyz_schedule = np.asarray(base_schedule, dtype=np.float32).copy()
    branch_mode = _resolve_follow_branch_mode(ctx)
    settle_frames = max(int(timing.get("follow_spawn_frames", 0) or 0), 0)
    planner_follow_update_mode = str(
        getattr(ctx, "dynamic_motion_plan_follow_update_mode", "terminal_only") or "terminal_only"
    ).strip().lower() or "terminal_only"
    planner_reaction_lag_frames = max(int(getattr(ctx, "dynamic_motion_plan_follow_reaction_lag_frames", 0) or 0), 0)
    # WAM 自己已经有 wait/spawn 子阶段；当 follow 走 motion-plan multi-update 时，
    # planner 内部还会再消费 dynamic_motion_plan_follow_reaction_lag_frames。
    # 所以任务层 manual reaction delay 默认必须收成 0，避免 follow 入口再额外 hold 一次。
    reaction_delay_default = 0 if branch_mode == "motion_plan" and planner_follow_update_mode == "multi_update" else 2
    configured_reaction_delay = getattr(ctx, "dynamic_follow_reaction_delay", None)
    if configured_reaction_delay is None:
        reaction_delay_frames = int(reaction_delay_default)
    else:
        reaction_delay_frames = max(int(configured_reaction_delay), 0)
    motion_plan_meta: dict[str, object] = {
        "rounds": [],
    }
    if not hole_indices:
        return {
            "ee_xyz_schedule": ee_xyz_schedule,
            "status": "no_rounds",
            "branch_mode": branch_mode,
            "reaction_delay_frames": int(reaction_delay_frames),
            "planner_reaction_lag_frames": int(planner_reaction_lag_frames),
            "settle_frames": int(settle_frames),
            "meta": motion_plan_meta,
        }

    maybe_warmup = getattr(motion_plan_adapter, "maybe_warmup_planners", None)
    if callable(maybe_warmup):
        motion_plan_meta["planner_warmup"] = dict(maybe_warmup(ctx, active_arm=parsed_source.resolved_active_arm) or {})

    source_keyframes = _source_keyframes(ctx)
    source_interact_template = _build_wam_interact_template(parsed_source, source_keyframes=source_keyframes)
    source_interact_first_xyz = None
    source_interact_hit_xyz = None
    if int(source_interact_template.shape[0]) > 0:
        source_interact_first_xyz = np.asarray(source_interact_template[0, :3], dtype=np.float32)
        source_interact_hit_xyz = np.asarray(
            source_interact_template[int(np.argmin(source_interact_template[:, 2])), :3],
            dtype=np.float32,
        )

    rotation_schedule = np.asarray(parsed_source.source_ee_rotation_schedule[source_frame_schedule], dtype=np.float32)
    cursor = int(timing["grasp_frames"])
    seed_source_endpose_row = np.asarray(parsed_source.end_pose[source_frame_schedule[max(cursor - 1, 0)]], dtype=np.float32)
    for round_idx, hole_index in enumerate(hole_indices):
        cursor += int(timing["follow_wait_frames"])
        spawn_start = int(cursor)
        cursor += int(timing["follow_spawn_frames"])
        motion_start = int(cursor)
        motion_count = int(timing["follow_approach_frames"])
        motion_end = min(int(motion_start + motion_count), int(total_frames))
        plan_anchor_frame = min(int(spawn_start), max(int(total_frames) - 1, 0))
        anchor_xyz = np.asarray(ee_xyz_schedule[plan_anchor_frame], dtype=np.float32)
        hold_end = min(int(motion_start + reaction_delay_frames), int(total_frames))
        if hold_end > spawn_start:
            ee_xyz_schedule[spawn_start:hold_end] = np.repeat(anchor_xyz.reshape(1, 3), hold_end - spawn_start, axis=0)
        if motion_end > hold_end:
            target_schedule = _build_wam_follow_target_schedule(
                parsed_source,
                hole_index=hole_index,
                frame_count=motion_end - hold_end,
                round_summaries=round_summaries,
                round_idx=round_idx,
            )
            target_rpy = np.asarray(rotation_schedule[hold_end:motion_end], dtype=np.float32)
            if target_rpy.shape[0] < int(target_schedule.shape[0]):
                pad = np.repeat(target_rpy[-1:, :], int(target_schedule.shape[0]) - int(target_rpy.shape[0]), axis=0)
                target_rpy = np.concatenate([target_rpy, pad], axis=0)
            follow_spec = dynamic_trajectory_edit.FollowEditSpec(
                reaction_delay=0,
                follow_stride=1,
                follow_speed=float(getattr(ctx, "dynamic_follow_speed", 0.15) or 0.15),
                align_threshold_xy=float(getattr(ctx, "dynamic_follow_align_threshold_xy", 0.014) or 0.014),
                descent_step=float(getattr(ctx, "dynamic_hit_descent_step", 0.016) or 0.016),
                recover_step=float(getattr(ctx, "dynamic_hit_recover_step", 0.050) or 0.050),
                retry_budget=int(getattr(ctx, "dynamic_retry_budget", 0) or 0),
                max_step_xy=float(getattr(ctx, "dynamic_follow_max_step_xy", 0.040) or 0.040),
                deadband_xy=float(getattr(ctx, "dynamic_follow_deadband_xy", 0.0048) or 0.0048),
                near_step_xy=float(getattr(ctx, "dynamic_follow_near_step_xy", 0.0050) or 0.0050),
                damping_near=float(getattr(ctx, "dynamic_follow_damping_near", 0.5) or 0.5),
                speed_match_min=float(getattr(ctx, "dynamic_follow_speed_match_min", 2.50) or 2.50),
                speed_match_max=float(getattr(ctx, "dynamic_follow_speed_match_max", 4.0) or 4.0),
                control_horizon=float(getattr(ctx, "dynamic_follow_control_horizon", 0.15) or 0.15),
                accel_rate=float(getattr(ctx, "dynamic_follow_accel_rate", 4.2) or 4.2),
                post_stop_speed_floor=float(getattr(ctx, "dynamic_follow_post_stop_speed_floor", 0.28) or 0.28),
                motion_speed_epsilon=float(getattr(ctx, "dynamic_motion_speed_epsilon", 0.01) or 0.01),
                near_smooth_range_xy=float(getattr(ctx, "dynamic_follow_near_smooth_range_xy", 0.036) or 0.036),
                output_smooth_alpha=float(getattr(ctx, "dynamic_follow_output_smooth_alpha", 0.55) or 0.55),
                stop_output_smooth_alpha=float(getattr(ctx, "dynamic_follow_stop_output_smooth_alpha", 0.50) or 0.50),
                output_max_delta_xy=float(getattr(ctx, "dynamic_follow_output_max_delta_xy", 0.010) or 0.010),
                meta={
                    "source": "wam_embodiment_aug_acceptance",
                    # 与通用 follow mainline 保持一致：首轮 cycle_idx=0，避免第一轮也被
                    # multi-update 分支错误当成“已进入持续追踪轮”。
                    "follow_cycle_idx": int(round_idx),
                },
            )
            follow_result = dynamic_trajectory_edit.apply_follow_edit_to_generated_ee_schedule(
                generated_ee_schedule=np.asarray(ee_xyz_schedule[hold_end:motion_end], dtype=np.float32),
                target_schedule=target_schedule,
                follow_spec=follow_spec,
                follow_frame_range=(0, int(target_schedule.shape[0]) - 1),
                anchor_xyz=anchor_xyz,
                commit_spec=None,
                recover_spec=None,
                attached_frame_range=(0, int(target_schedule.shape[0]) - 1),
                meta={
                    "source_demo_idx": int(parsed_source.source_demo_idx),
                    "task_entrypoint": TASK_ENTRYPOINT,
                    "dynamic_segment": "wam_follow_round",
                    "cycle_idx": int(round_idx),
                    "hit_idx": int(round_idx + 1),
                    "follow_cycle_idx": int(round_idx),
                    "spawn_hold_frames": int(max(hold_end - spawn_start, 0)),
                    "manual_reaction_delay_frames": int(reaction_delay_frames),
                },
                mode=branch_mode,
                motion_plan_ctx=ctx,
                motion_plan_target_rpy_schedule=target_rpy,
                motion_plan_seed_endpose_row=_compose_motion_plan_seed_row(
                    seed_source_endpose_row,
                    anchor_xyz,
                    active_arm=parsed_source.resolved_active_arm,
                ),
                motion_plan_active_arm=parsed_source.resolved_active_arm,
            )
            raw_follow_schedule = np.asarray(follow_result.edited_ee_xyz_schedule, dtype=np.float32)
            follow_terminal_anchor, follow_terminal_strategy, target_hit_anchor = _build_wam_follow_terminal_anchor(
                parsed_source,
                hole_index=hole_index,
                source_interact_first_xyz=source_interact_first_xyz,
                source_interact_hit_xyz=source_interact_hit_xyz,
                round_summaries=round_summaries,
                round_idx=round_idx,
            )
            retargeted_follow_schedule, follow_terminal_offset_xyz = _retarget_wam_schedule_terminal(
                raw_follow_schedule,
                target_terminal_anchor=follow_terminal_anchor,
            )
            ee_xyz_schedule[hold_end:motion_end] = retargeted_follow_schedule
            round_meta = dict(follow_result.meta)
            motion_plan_meta["rounds"].append({
                "round_index": int(round_idx),
                "hole_index": int(hole_index),
                "spawn_start": int(spawn_start),
                "hold_end": int(hold_end),
                "follow_start": int(motion_start),
                "follow_end": int(motion_end),
                "target_anchor": _build_wam_pre_hit_anchor(
                    parsed_source,
                    hole_index=hole_index,
                    target_half_height=_target_half_height_for_round(round_summaries, round_idx=round_idx),
                ).tolist(),
                "target_hit_anchor": (None if target_hit_anchor is None else np.asarray(target_hit_anchor, dtype=np.float32).tolist()),
                "follow_terminal_anchor": np.asarray(follow_terminal_anchor, dtype=np.float32).tolist(),
                "follow_terminal_anchor_strategy": str(follow_terminal_strategy),
                "follow_terminal_offset_xyz": np.asarray(follow_terminal_offset_xyz, dtype=np.float32).tolist(),
                "source_interact_first_xyz": (None if source_interact_first_xyz is None else np.asarray(source_interact_first_xyz, dtype=np.float32).tolist()),
                "source_interact_hit_xyz": (None if source_interact_hit_xyz is None else np.asarray(source_interact_hit_xyz, dtype=np.float32).tolist()),
                "motion_plan_status": str(round_meta.get("motion_plan_status", "legacy")),
                "motion_plan_meta": dict(round_meta.get("motion_plan_meta", {}) or {}),
            })
        else:
            follow_terminal_anchor, follow_terminal_strategy, target_hit_anchor = _build_wam_follow_terminal_anchor(
                parsed_source,
                hole_index=hole_index,
                source_interact_first_xyz=source_interact_first_xyz,
                source_interact_hit_xyz=source_interact_hit_xyz,
                round_summaries=round_summaries,
                round_idx=round_idx,
            )
            motion_plan_meta["rounds"].append({
                "round_index": int(round_idx),
                "hole_index": int(hole_index),
                "spawn_start": int(spawn_start),
                "hold_end": int(hold_end),
                "follow_start": int(motion_start),
                "follow_end": int(motion_end),
                "target_anchor": _build_wam_pre_hit_anchor(
                    parsed_source,
                    hole_index=hole_index,
                    target_half_height=_target_half_height_for_round(round_summaries, round_idx=round_idx),
                ).tolist(),
                "target_hit_anchor": (None if target_hit_anchor is None else np.asarray(target_hit_anchor, dtype=np.float32).tolist()),
                "follow_terminal_anchor": np.asarray(follow_terminal_anchor, dtype=np.float32).tolist(),
                "follow_terminal_anchor_strategy": str(follow_terminal_strategy),
                "follow_terminal_offset_xyz": [0.0, 0.0, 0.0],
                "source_interact_first_xyz": (None if source_interact_first_xyz is None else np.asarray(source_interact_first_xyz, dtype=np.float32).tolist()),
                "source_interact_hit_xyz": (None if source_interact_hit_xyz is None else np.asarray(source_interact_hit_xyz, dtype=np.float32).tolist()),
                "motion_plan_status": "skipped_empty_window",
                "motion_plan_meta": {},
            })
        cursor = motion_end
        cursor += int(timing["interact_frames"])
        cursor += int(timing["recover_retract_frames"])
        cursor += int(timing["recover_despawn_frames"])
        cursor += int(timing["recover_return_ready_frames"])
        seed_source_endpose_row = np.asarray(parsed_source.end_pose[source_frame_schedule[min(max(cursor - 1, 0), len(source_frame_schedule) - 1)]], dtype=np.float32)

    return {
        "ee_xyz_schedule": ee_xyz_schedule,
        "status": "ok",
        "branch_mode": branch_mode,
        "reaction_delay_frames": int(reaction_delay_frames),
        "settle_frames": int(settle_frames),
        "meta": motion_plan_meta,
    }


def _build_hammer_attachment_stage_plan(
    *,
    grasp_stage_frames: dict[str, int],
    round_summaries: list[dict],
    total_frames: int,
) -> stage_plan.StagePlan:
    motion_1 = stage_plan.StageWindow(
        name="motion-1",
        start=0,
        end=int(grasp_stage_frames.get("start", 0) or 0),
        kind="motion",
    )
    skill_1 = stage_plan.StageWindow(
        name="skill-1",
        start=int(grasp_stage_frames.get("start", 0) or 0),
        end=int(grasp_stage_frames.get("end", 0) or 0),
        kind="skill",
    )
    motion_2 = None
    skill_2 = None
    motion_3 = None
    if round_summaries:
        stage_frames = dict(round_summaries[0].get("stage_frames", {}) or {})
        follow_bounds = dict(stage_frames.get("follow", {}) or {})
        interact_bounds = dict(stage_frames.get("interact", {}) or {})
        recover_bounds = dict(stage_frames.get("recover", {}) or {})
        motion_2 = stage_plan.StageWindow(
            name="motion-2",
            start=int(follow_bounds.get("start", skill_1.end) or skill_1.end),
            end=int(follow_bounds.get("end", skill_1.end) or skill_1.end),
            kind="motion",
        )
        skill_2 = stage_plan.StageWindow(
            name="skill-2",
            start=int(interact_bounds.get("start", motion_2.end) or motion_2.end),
            end=int(interact_bounds.get("end", motion_2.end) or motion_2.end),
            kind="skill",
        )
        motion_3 = stage_plan.StageWindow(
            name="motion-3",
            start=int(recover_bounds.get("start", skill_2.end) or skill_2.end),
            end=int(recover_bounds.get("end", total_frames) or total_frames),
            kind="motion",
        )
    return stage_plan.StagePlan(
        motion_1=motion_1,
        skill_1=skill_1,
        motion_2=motion_2,
        skill_2=skill_2,
        motion_3=motion_3,
    )



def _stage_plan_to_meta(plan: stage_plan.StagePlan) -> dict[str, dict[str, object] | None]:
    def _window_meta(window):
        if window is None:
            return None
        return {
            "name": str(window.name),
            "kind": str(window.kind),
            "start": int(window.start),
            "end": int(window.end),
        }

    return {
        "motion_1": _window_meta(plan.motion_1),
        "skill_1": _window_meta(plan.skill_1),
        "motion_2": _window_meta(plan.motion_2),
        "skill_2": _window_meta(plan.skill_2),
        "motion_3": _window_meta(plan.motion_3),
    }



def _build_hammer_attachment_meta(
    *,
    ctx,
    parsed_source: ParsedWamEmbodimentAugAcceptanceSource,
    source_demo: dict,
    hammer_asset,
    hammer_model_debug: dict,
    generated_ee_schedule: np.ndarray,
    source_frame_schedule: np.ndarray,
    stage_plan_adapter: stage_plan.StagePlan,
) -> dict[str, object]:
    gripper_schedule, gripper_schedule_source = object_attachment_mainline.extract_active_gripper_schedule(
        ctx=ctx,
        parsed_source=parsed_source,
        source_demo=source_demo,
        resolved_active_arm=parsed_source.resolved_active_arm,
    )
    object_attach_start_frame = object_attachment_mainline.compute_object_attach_start_frame(
        stage_plan=stage_plan_adapter,
        gripper_schedule=gripper_schedule,
    )
    active_ee_rotation_schedule, ee_rotation_schedule_source = object_attachment_mainline.extract_active_ee_rotation_schedule(
        parsed_source=parsed_source,
        source_demo=source_demo,
        resolved_active_arm=parsed_source.resolved_active_arm,
    )
    object_contact_point_local = object_attachment_mainline.resolve_modeled_object_contact_point_local(
        ctx,
        modeled_object=None,
        asset=hammer_asset,
        role="object",
    )
    if object_contact_point_local is None:
        object_contact_point_local = np.mean(np.asarray(hammer_asset.point_cloud_local[:, :3], dtype=np.float32), axis=0)
    return {
        "object_attach_start_frame": int(object_attach_start_frame),
        "object_contact_point_local": np.asarray(object_contact_point_local, dtype=np.float32).tolist(),
        "object_attach_source": str(gripper_schedule_source),
        "object_rotation_source": str(ee_rotation_schedule_source),
        "gripper_schedule_source": str(gripper_schedule_source),
        "ee_rotation_schedule_source": str(ee_rotation_schedule_source),
        "active_ee_rotation_schedule": np.asarray(active_ee_rotation_schedule, dtype=np.float32).tolist(),
        "stage_plan_adapter": _stage_plan_to_meta(stage_plan_adapter),
    }


def _target_frame_states_for_frame(
    frame_idx: int,
    round_summaries: list[dict],
    target_frame_states_by_round: list[tuple],
) -> tuple:
    inputs = []
    for round_idx, round_inputs in enumerate(target_frame_states_by_round):
        if int(frame_idx) >= len(round_inputs):
            continue
        item = dict(round_summaries[int(round_idx)] if int(round_idx) < len(round_summaries) else {})
        stage_frames = dict(item.get("stage_frames", {}) or {})
        follow_bounds = dict(stage_frames.get("follow", {}) or {})
        interact_bounds = dict(stage_frames.get("interact", {}) or {})
        recover_bounds = dict(stage_frames.get("recover", {}) or {})
        visible = (
            int(follow_bounds.get("start", -1)) <= int(frame_idx) < int(follow_bounds.get("end", -1))
            or int(interact_bounds.get("start", -1)) <= int(frame_idx) < int(interact_bounds.get("end", -1))
            or int(recover_bounds.get("start", -1)) <= int(frame_idx) < int(recover_bounds.get("end", -1))
        )
        if visible:
            inputs.append(round_inputs[int(frame_idx)])
    return tuple(inputs)


def _target_half_height_for_round(round_summaries: list[dict] | None, *, round_idx: int) -> float:
    for item in list(round_summaries or []):
        if int(item.get("round_index", -1)) != int(round_idx):
            continue
        spec = dict(item.get("target_spec", {}) or {})
        half_size = spec.get("half_size", None)
        if half_size is None:
            continue
        arr = np.asarray(half_size, dtype=np.float32).reshape(-1)
        if arr.size >= 3 and np.all(np.isfinite(arr[:3])):
            return float(arr[2])
    return float(WAM_TARGET_HALF_SIZE[2])


def _build_wam_component_scene_controller(
    ctx,
    *,
    output_contract: str,
    source_frame_schedule: np.ndarray,
    articulated_asset=None,
    rigid_geometry_assets_by_state_id: dict[int, role_geometry_edit.RoleGeometryAsset] | None = None,
    rigid_geometry_assets_by_role: dict[str, role_geometry_edit.RoleGeometryAsset] | None = None,
) -> scene_controller.SceneEditController:
    controller = scene_controller.SceneEditController()
    for camera in camera_entity.build_context_camera_entities(ctx):
        controller.add_camera(camera)
    controller.bind_compose_context(
        scene_controller.SceneComposeContext(
            ctx=ctx,
            route2_output_contract_enabled=(
                str(output_contract) == str(task_adapter.ROUTE2_POINTCLOUD_OUTPUT_CONTRACT)
            ),
            route2_source_frame_idx_getter=lambda frame_idx, schedule=np.asarray(source_frame_schedule, dtype=np.int32): int(schedule[int(frame_idx)]),
            rigid_geometry_assets_by_state_id=dict(rigid_geometry_assets_by_state_id or {}),
            rigid_geometry_assets_by_role=dict(rigid_geometry_assets_by_role or {}),
            articulated_asset=articulated_asset,
        )
    )
    controller.build()
    return controller


def _stage_name_for_frame(grasp_stage_frames: dict[str, int], round_summaries: list[dict], frame_idx: int) -> str:
    if int(grasp_stage_frames.get("start", -1)) <= int(frame_idx) < int(grasp_stage_frames.get("end", -1)):
        return "grasp"
    for item in round_summaries:
        stage_frames = dict(item.get("stage_frames", {}) or {})
        for stage_name in ("follow", "interact", "recover"):
            bounds = dict(stage_frames.get(stage_name, {}) or {})
            if int(bounds.get("start", -1)) <= int(frame_idx) < int(bounds.get("end", -1)):
                return stage_name
    return "idle"


def _build_request(source_demo_idx: int, request_slot: int) -> generation_orchestrator.DraftBuildRequest:
    return generation_orchestrator.DraftBuildRequest(
        args=(int(request_slot),),
        render_name=f"wam_embodiment_aug_acceptance_src{int(source_demo_idx)}_slot{int(request_slot)}.mp4",
    )


def build_request_batch(parsed_source: ParsedWamEmbodimentAugAcceptanceSource, source_demo_idx: int, n_demos: int) -> generation_orchestrator.SourceRequestBatch:
    round_count = max(int(getattr(parsed_source, "hole_centers", np.zeros((3, 3), dtype=np.float32)).shape[0]), 3)
    return generation_orchestrator.SourceRequestBatch(
        request_factory=lambda accepted_count: _build_request(source_demo_idx, int(accepted_count)),
        total=int(n_demos),
        parse_summary=(
            f"WAM embodiment aug acceptance: rounds={round_count} "
            f"holes={parsed_source.hole_centers[:, :2].round(4).tolist()} arm={parsed_source.resolved_active_arm}"
        ),
    )


def resample_request(_ctx, source_demo_idx: int, base_request: generation_orchestrator.DraftBuildRequest):
    request_slot = 0
    if base_request.args:
        request_slot = int(base_request.args[0]) + 1
    return _build_request(source_demo_idx, request_slot)


def _build_wam_segmented_source_frame_schedule(
    *,
    source_len: int,
    round_count: int,
    timing: dict[str, int],
    source_keyframes: dict[str, int],
) -> np.ndarray:
    total_frames = _total_episode_frames(round_count, timing)
    if int(total_frames) <= 0:
        return np.zeros((0,), dtype=np.int32)
    if int(source_len) <= 0:
        return np.zeros((int(total_frames),), dtype=np.int32)

    max_idx = max(int(source_len) - 1, 0)
    grasp_start = int(np.clip(int(source_keyframes.get("grasp_start", 0) or 0), 0, max_idx))
    grasp_end = int(np.clip(int(source_keyframes.get("grasp_end", grasp_start) or grasp_start), grasp_start, max_idx))
    interact_start = int(np.clip(int(source_keyframes.get("interact_start", grasp_end) or grasp_end), 0, max_idx))
    interact_end = int(np.clip(int(source_keyframes.get("interact_end", interact_start) or interact_start), interact_start, max_idx))
    recover_target_frame = int(np.clip(int(source_keyframes.get("recover_target_frame", grasp_end) or grasp_end), 0, max_idx))

    def _segment(dst_count: int, src_start: int, src_end: int) -> np.ndarray:
        count = int(max(dst_count, 0))
        if count <= 0:
            return np.zeros((0,), dtype=np.int32)
        start = int(np.clip(src_start, 0, max_idx))
        end = int(np.clip(src_end, start, max_idx))
        if count == 1:
            return np.asarray([start], dtype=np.int32)
        return np.rint(np.linspace(start, end, count)).astype(np.int32)

    chunks: list[np.ndarray] = []
    chunks.append(_segment(int(timing["grasp_frames"]), grasp_start, grasp_end))

    round_follow_count = int(timing["follow_wait_frames"]) + int(timing["follow_spawn_frames"]) + int(timing["follow_approach_frames"])
    round_interact_count = int(timing["interact_frames"])
    round_recover_count = (
        int(timing["recover_retract_frames"])
        + int(timing["recover_despawn_frames"])
        + int(timing["recover_return_ready_frames"])
    )
    for _ in range(int(round_count)):
        chunks.append(_segment(round_follow_count, recover_target_frame, recover_target_frame))
        chunks.append(_segment(round_interact_count, interact_start, interact_end))
        chunks.append(_segment(round_recover_count, recover_target_frame, recover_target_frame))

    final_idle = int(timing.get("final_idle_frames", 0) or 0)
    if final_idle > 0:
        chunks.append(_segment(final_idle, recover_target_frame, recover_target_frame))

    schedule = np.concatenate(chunks, axis=0) if chunks else np.zeros((0,), dtype=np.int32)
    if schedule.shape[0] != int(total_frames):
        raise RuntimeError(
            f"WAM segmented source frame schedule 帧数不匹配: {schedule.shape[0]} vs {int(total_frames)}"
        )
    return np.asarray(schedule, dtype=np.int32)


__all__ = [
    "ParsedWamEmbodimentAugAcceptanceSource",
    "WamEmbodimentAugAcceptanceTaskAdapter",
    "build_request_batch",
    "resample_request",
]
