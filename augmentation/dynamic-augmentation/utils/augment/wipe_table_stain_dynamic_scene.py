from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import trimesh

from utils.demo import geometry_enhancement, role_geometry_edit


STAIN_EVENT_COUNT = 3
STAIN_X_RANGE = (0.12, 0.18)
STAIN_Y_RANGE = (-0.09, -0.03)
STAIN_RADIUS_X = 0.075
STAIN_RADIUS_Y = 0.05
STAIN_VISUAL_AREA_SCALE = 0.8
WIPE_HALF_AMPLITUDE = 0.02
WIPE_CONTACT_HEIGHT = 0.035
APPROACH_HEIGHT = 0.10
DROPLET_RADIUS = 0.0160
DROPLET_DROP_HEIGHT = 0.60
OVERLAY_Z_OFFSET = 0.0015
OVERLAY_THICKNESS = 0.0005
STAIN_COLOR_RGB255 = np.array([68.0, 82.0, 92.0], dtype=np.float32)
DROPLET_COLOR_RGB255 = np.array([72.0, 92.0, 110.0], dtype=np.float32)

STAIN_ASSET_FACTORY_ID = "wipe_table_stain_procedural_overlay_factory_v1"
DROPLET_ASSET_FACTORY_ID = "wipe_table_stain_procedural_droplet_factory_v1"
WIPE_ASSET_KIND = role_geometry_edit.TASK_DECLARED_GEOMETRY_ASSET_KIND
WIPE_ASSET_SCOPE = role_geometry_edit.TASK_DECLARED_GEOMETRY_ASSET_SCOPE
WIPE_ASSET_CONTRACT = role_geometry_edit.TASK_DECLARED_GEOMETRY_ASSET_CONTRACT
WIPE_ASSET_SOURCE_KIND = "task_procedural_no_icp"
WIPE_RENDER_SOURCE = "wipe_expert_procedural_stain_droplet"


@dataclass(frozen=True)
class WipeStainEvent:
    event_idx: int
    center_xy: np.ndarray
    table_z: float
    stain_radius_xy: np.ndarray
    droplet_spawn_pose: np.ndarray
    stain_center_pose: np.ndarray
    follow_target_anchor: np.ndarray
    target_hit_anchor: np.ndarray


@dataclass(frozen=True)
class WipeStainEventGeometry:
    event: WipeStainEvent
    stain_asset: role_geometry_edit.RoleGeometryAsset
    droplet_asset: role_geometry_edit.RoleGeometryAsset
    stain_schedule: np.ndarray
    droplet_schedule: np.ndarray
    round_summary: dict


def _force_mesh_vertex_color(mesh_local, rgb255: np.ndarray) -> None:
    from trimesh.visual.material import PBRMaterial

    rgb = np.asarray(rgb255, dtype=np.float32).reshape(3)
    vertex_count = int(np.asarray(getattr(mesh_local, "vertices", np.zeros((0, 3))), dtype=np.float32).shape[0])
    face_count = int(np.asarray(getattr(mesh_local, "faces", np.zeros((0, 3))), dtype=np.int32).shape[0])
    if vertex_count <= 0:
        return
    rgba = np.asarray([rgb[0], rgb[1], rgb[2], 255.0], dtype=np.uint8).reshape(1, 4)
    mesh_local.visual = trimesh.visual.ColorVisuals(mesh=mesh_local, vertex_colors=np.broadcast_to(rgba, (vertex_count, 4)).copy())
    if face_count > 0:
        mesh_local.visual.face_colors = np.broadcast_to(rgba, (face_count, 4)).copy()
    try:
        mesh_local.visual.material = PBRMaterial(baseColorFactor=rgba.reshape(4))
    except Exception:
        pass


def _translation_transform(xyz: np.ndarray) -> np.ndarray:
    transform = np.eye(4, dtype=np.float32)
    transform[:3, 3] = np.asarray(xyz, dtype=np.float32).reshape(3)
    return transform


def _hidden_transform(event_idx: int) -> np.ndarray:
    return _translation_transform(np.array([0.82, 0.72 + 0.06 * int(event_idx), 1.10], dtype=np.float32))


def _build_stain_overlay_mesh(radius_xy: np.ndarray) -> trimesh.Trimesh:
    radius = np.asarray(radius_xy, dtype=np.float32).reshape(2)
    mesh = trimesh.creation.cylinder(radius=1.0, height=1.0, sections=48)
    vertices = np.asarray(mesh.vertices, dtype=np.float32).copy()
    vertices[:, 0] *= float(radius[0])
    vertices[:, 1] *= float(radius[1])
    vertices[:, 2] *= float(OVERLAY_THICKNESS)
    out = trimesh.Trimesh(vertices=vertices, faces=np.asarray(mesh.faces, dtype=np.uint32).copy(), process=False)
    _force_mesh_vertex_color(out, STAIN_COLOR_RGB255)
    return out


def _build_droplet_mesh() -> trimesh.Trimesh:
    mesh = trimesh.creation.icosphere(subdivisions=3, radius=float(DROPLET_RADIUS))
    _force_mesh_vertex_color(mesh, DROPLET_COLOR_RGB255)
    return mesh


def _build_procedural_asset(
    ctx,
    *,
    role: str,
    mesh_name: str,
    mesh_local: trimesh.Trimesh,
    fallback_rgb: np.ndarray,
    meta: dict,
) -> role_geometry_edit.RoleGeometryAsset:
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
        source_visual_scale=None,
        meta={
            **dict(meta),
            "render_source": WIPE_RENDER_SOURCE,
            "mesh_has_embedded_color": True,
        },
    )
    return role_geometry_edit.build_role_geometry_asset(
        role=str(role),
        point_cloud_local=point_cloud_local,
        anchor_frame_idx=0,
        renderable_mesh=renderable_mesh,
        meta={
            **dict(meta),
            "mesh_name": str(mesh_name),
            "modeling_kind": "wipe_expert_task_procedural_no_icp",
            "render_source": WIPE_RENDER_SOURCE,
            "uses_mask_or_icp": False,
            "asset_kind": WIPE_ASSET_KIND,
            "asset_scope": WIPE_ASSET_SCOPE,
            "asset_contract": WIPE_ASSET_CONTRACT,
            "asset_source_kind": WIPE_ASSET_SOURCE_KIND,
            "role_scene_contract": "role_geometry_asset_plus_frame_state",
        },
    )


def sample_wipe_stain_events(*, round_count: int, table_z: float) -> list[WipeStainEvent]:
    events: list[WipeStainEvent] = []
    for event_idx in range(max(int(round_count), 0)):
        center_xy = np.array([
            float(np.random.uniform(STAIN_X_RANGE[0], STAIN_X_RANGE[1])),
            float(np.random.uniform(STAIN_Y_RANGE[0], STAIN_Y_RANGE[1])),
        ], dtype=np.float32)
        stain_radius_xy = np.array([
            float(STAIN_RADIUS_X * STAIN_VISUAL_AREA_SCALE),
            float(STAIN_RADIUS_Y * STAIN_VISUAL_AREA_SCALE),
        ], dtype=np.float32)
        droplet_spawn_pose = np.array([
            float(center_xy[0]),
            float(center_xy[1]),
            float(table_z + DROPLET_DROP_HEIGHT),
        ], dtype=np.float32)
        stain_center_pose = np.array([
            float(center_xy[0]),
            float(center_xy[1]),
            float(table_z + OVERLAY_Z_OFFSET),
        ], dtype=np.float32)
        # 专家脚本右臂从污渍右侧起擦：start_x = center_x + WIPE_HALF_AMPLITUDE。
        target_hit_anchor = np.array([
            float(center_xy[0] + WIPE_HALF_AMPLITUDE),
            float(center_xy[1]),
            float(table_z + WIPE_CONTACT_HEIGHT),
        ], dtype=np.float32)
        follow_target_anchor = np.array([
            float(target_hit_anchor[0]),
            float(target_hit_anchor[1]),
            float(table_z + APPROACH_HEIGHT),
        ], dtype=np.float32)
        events.append(WipeStainEvent(
            event_idx=int(event_idx),
            center_xy=center_xy,
            table_z=float(table_z),
            stain_radius_xy=stain_radius_xy,
            droplet_spawn_pose=droplet_spawn_pose,
            stain_center_pose=stain_center_pose,
            follow_target_anchor=follow_target_anchor,
            target_hit_anchor=target_hit_anchor,
        ))
    return events


def build_wipe_stain_event_geometries(
    ctx,
    *,
    round_count: int,
    timing: dict[str, int],
    total_frames: int,
    table_z: float,
    request_slot: int,
) -> tuple[list[WipeStainEventGeometry], dict[str, int], list[dict]]:
    events = sample_wipe_stain_events(round_count=round_count, table_z=table_z)
    grasp_stage_frames = {"start": 0, "end": int(timing["grasp_frames"])}
    cursor = int(timing["grasp_frames"])
    outputs: list[WipeStainEventGeometry] = []
    round_summaries: list[dict] = []

    for event in events:
        stain_asset = _build_procedural_asset(
            ctx,
            role=f"stain_{event.event_idx}",
            mesh_name="wipe_table_stain_overlay",
            mesh_local=_build_stain_overlay_mesh(event.stain_radius_xy),
            fallback_rgb=STAIN_COLOR_RGB255,
            meta={
                "asset_factory_id": STAIN_ASSET_FACTORY_ID,
                "primitive": "ellipse_plate",
                "event_idx": int(event.event_idx),
                "stain_radius_xy": np.asarray(event.stain_radius_xy, dtype=np.float32).tolist(),
            },
        )
        droplet_asset = _build_procedural_asset(
            ctx,
            role=f"droplet_{event.event_idx}",
            mesh_name="wipe_table_stain_droplet",
            mesh_local=_build_droplet_mesh(),
            fallback_rgb=DROPLET_COLOR_RGB255,
            meta={
                "asset_factory_id": DROPLET_ASSET_FACTORY_ID,
                "primitive": "sphere",
                "event_idx": int(event.event_idx),
                "radius": float(DROPLET_RADIUS),
            },
        )

        stain_schedule = np.repeat(_hidden_transform(event.event_idx)[None, ...], int(total_frames), axis=0)
        droplet_schedule = np.repeat(_hidden_transform(event.event_idx)[None, ...], int(total_frames), axis=0)

        stage_frames: dict[str, dict[str, int]] = {}
        substage_frames: dict[str, dict[str, int]] = {}
        follow_start = int(cursor)
        wait_start = int(cursor)
        cursor += int(timing["follow_wait_frames"])
        substage_frames["wait"] = {"start": int(wait_start), "end": int(cursor)}
        spawn_start = int(cursor)
        cursor += int(timing["follow_spawn_frames"])
        substage_frames["spawn"] = {"start": int(spawn_start), "end": int(cursor)}
        approach_start = int(cursor)
        cursor += int(timing["follow_approach_frames"])
        substage_frames["approach"] = {"start": int(approach_start), "end": int(cursor)}
        stage_frames["follow"] = {"start": int(follow_start), "end": int(cursor)}
        interact_start = int(cursor)
        cursor += int(timing["interact_frames"])
        substage_frames["hit_window"] = {"start": int(interact_start), "end": int(cursor)}
        stage_frames["interact"] = {"start": int(interact_start), "end": int(cursor)}

        droplet_visible_start = int(follow_start)
        droplet_visible_end = int(min(max(follow_start + max(int(timing["follow_approach_frames"]) // 3, 8), follow_start + 1), interact_start))
        if droplet_visible_end <= droplet_visible_start:
            droplet_visible_end = int(min(interact_start + 1, total_frames))
        stain_visible_start = int(max(droplet_visible_end, follow_start))
        stain_visible_end = int(stage_frames["interact"]["end"])

        if droplet_visible_end > droplet_visible_start:
            count = droplet_visible_end - droplet_visible_start
            for offset, frame_idx in enumerate(range(droplet_visible_start, droplet_visible_end)):
                alpha = 0.0 if count <= 1 else float(offset) / float(count - 1)
                xyz = (1.0 - alpha) * event.droplet_spawn_pose + alpha * np.array([
                    float(event.center_xy[0]),
                    float(event.center_xy[1]),
                    float(event.table_z + DROPLET_RADIUS),
                ], dtype=np.float32)
                droplet_schedule[int(frame_idx)] = _translation_transform(xyz)
        if stain_visible_end > stain_visible_start:
            stain_schedule[stain_visible_start:stain_visible_end] = np.repeat(
                _translation_transform(event.stain_center_pose)[None, ...],
                stain_visible_end - stain_visible_start,
                axis=0,
            )

        summary = {
            "round_index": int(event.event_idx),
            "request_slot": int(request_slot),
            "hole_index": int(event.event_idx),
            "target_spec": {
                "kind": WIPE_ASSET_KIND,
                "asset_factory_id": STAIN_ASSET_FACTORY_ID,
                "asset_scope": WIPE_ASSET_SCOPE,
                "asset_contract": WIPE_ASSET_CONTRACT,
                "asset_source_kind": WIPE_ASSET_SOURCE_KIND,
                "role_scene_contract": "role_geometry_asset_plus_frame_state",
                "mesh_name": "wipe_table_stain_overlay",
                "uses_mask_or_icp": False,
                "stain_radius_xy": np.asarray(event.stain_radius_xy, dtype=np.float32).tolist(),
                "color_rgb255": STAIN_COLOR_RGB255.tolist(),
            },
            "stain_event": {
                "event_idx": int(event.event_idx),
                "center_xy": np.asarray(event.center_xy, dtype=np.float32).tolist(),
                "stain_center_pose": np.asarray(event.stain_center_pose, dtype=np.float32).tolist(),
                "droplet_spawn_pose": np.asarray(event.droplet_spawn_pose, dtype=np.float32).tolist(),
                "droplet_radius": float(DROPLET_RADIUS),
                "stain_radius_xy": np.asarray(event.stain_radius_xy, dtype=np.float32).tolist(),
                "uses_mask_or_icp": False,
                "procedural_source": "CycleManip wipe_table_stain_dynamic expert constants",
            },
            "target_spawn_pose": np.asarray(event.droplet_spawn_pose, dtype=np.float32).tolist(),
            "target_stage_pose": np.asarray(event.stain_center_pose, dtype=np.float32).tolist(),
            "target_hit_anchor": np.asarray(event.target_hit_anchor, dtype=np.float32).tolist(),
            "follow_target_anchor": np.asarray(event.follow_target_anchor, dtype=np.float32).tolist(),
            "stage_frames": stage_frames,
            "substage_frames": substage_frames,
            "droplet_visible_frames": {"start": int(droplet_visible_start), "end": int(droplet_visible_end)},
            "stain_visible_frames": {"start": int(stain_visible_start), "end": int(stain_visible_end)},
            "appearance_module": "follow",
            "disappearance_module": "interact",
            "interact_completed": True,
            "recover_completed": int(event.event_idx) == int(len(events) - 1),
            "hit_results": {
                "kind": "time_window_completion",
                "interact_completed": True,
            },
        }
        round_summaries.append(summary)
        outputs.append(WipeStainEventGeometry(
            event=event,
            stain_asset=stain_asset,
            droplet_asset=droplet_asset,
            stain_schedule=stain_schedule.astype(np.float32),
            droplet_schedule=droplet_schedule.astype(np.float32),
            round_summary=summary,
        ))

    return outputs, grasp_stage_frames, round_summaries


__all__ = [
    "STAIN_ASSET_FACTORY_ID",
    "DROPLET_ASSET_FACTORY_ID",
    "WIPE_ASSET_KIND",
    "WIPE_ASSET_SCOPE",
    "WIPE_ASSET_CONTRACT",
    "WIPE_ASSET_SOURCE_KIND",
    "WIPE_RENDER_SOURCE",
    "WipeStainEvent",
    "WipeStainEventGeometry",
    "build_wipe_stain_event_geometries",
]
