"""Shared translated-target scene helpers for augment pipelines."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np


def build_translated_target_stage_scene(
    *,
    frame_idx: int,
    stage_name: str,
    stage_end_pose_xyz: np.ndarray,
    prepared_source_pcd: np.ndarray,
    source_scene_reference: np.ndarray,
    stage_translation: np.ndarray,
    record_target_flow_debug: Callable[[str, int, np.ndarray, np.ndarray], None],
    resolve_stage_role_bundle: Callable[[int, str], tuple[Any, Any]],
    robot_frame_states_builder: Callable[[int, np.ndarray], Any],
    compose_stage_scene: Callable[..., np.ndarray],
    build_base_scene: Callable[[str, np.ndarray, np.ndarray, int], np.ndarray],
    make_stage_debug_hook: Callable[[str, int], Any],
    record_integrity_debug: Callable[[str, int, np.ndarray, np.ndarray], None],
    route2_output_scene: Callable[..., np.ndarray],
    compose_translation: np.ndarray | None = None,
    route2_meta_builder: Callable[[Any], dict[str, Any] | None] | None = None,
    route2_source_observation_builder: Callable[..., np.ndarray | None] | None = None,
    route2_supplemental_pointcloud_builder: Callable[..., Any] | None = None,
    route2_articulated_geometry_states_builder: Callable[..., Any] | None = None,
    route2_source_kind: str | None = None,
    use_async_runtime: bool = False,
) -> np.ndarray:
    """统一处理 translated-target 类阶段的公共 scene 骨架。

    这里保留阶段差异输入，只收口 prepare/debug/runtime compose/route2 output
    这一层固定流程，让任务主链继续朝“只表达阶段语义”收窄。
    """
    frame_idx = int(frame_idx)
    stage_end_pose_xyz = np.asarray(stage_end_pose_xyz, dtype=np.float32)
    stage_translation = np.asarray(stage_translation, dtype=np.float32)
    compose_translation = np.asarray(
        stage_translation if compose_translation is None else compose_translation,
        dtype=np.float32,
    )

    record_target_flow_debug(stage_name, frame_idx, prepared_source_pcd, stage_translation)
    resolved_stage_name, stage_bundle = resolve_stage_role_bundle(frame_idx, stage_name)
    robot_states = robot_frame_states_builder(frame_idx, stage_end_pose_xyz)
    route2_source_observation_scene = None
    if route2_source_observation_builder is not None:
        route2_source_observation_scene = route2_source_observation_builder(
            frame_idx=frame_idx,
            stage_name=resolved_stage_name,
            source_pcd=source_scene_reference,
            stage_bundle=stage_bundle,
            stage_translation=compose_translation,
            debug_hook=make_stage_debug_hook(resolved_stage_name, frame_idx),
        )
    route2_supplemental_pointcloud_parts = None
    if route2_supplemental_pointcloud_builder is not None:
        route2_supplemental_pointcloud_parts = route2_supplemental_pointcloud_builder(
            frame_idx=frame_idx,
            stage_name=resolved_stage_name,
            source_pcd=source_scene_reference,
            stage_bundle=stage_bundle,
            stage_translation=compose_translation,
            debug_hook=make_stage_debug_hook(resolved_stage_name, frame_idx),
        )
    route2_articulated_geometry_states = None
    if route2_articulated_geometry_states_builder is not None:
        route2_articulated_geometry_states = route2_articulated_geometry_states_builder(
            frame_idx=frame_idx,
            stage_name=resolved_stage_name,
            robot_states=robot_states,
            stage_bundle=stage_bundle,
        )
    compose_kwargs = {}
    if route2_source_observation_scene is not None:
        compose_kwargs['route2_source_observation_scene'] = route2_source_observation_scene
        compose_kwargs['route2_source_kind'] = str(route2_source_kind or 'source_observation_without_rpc')
    elif route2_source_kind is not None:
        compose_kwargs['route2_source_kind'] = str(route2_source_kind)
    if route2_articulated_geometry_states is not None:
        compose_kwargs['route2_articulated_geometry_states'] = route2_articulated_geometry_states
    if route2_supplemental_pointcloud_parts is not None:
        compose_kwargs['route2_supplemental_pointcloud_parts'] = route2_supplemental_pointcloud_parts
    scene = compose_stage_scene(
        frame_idx,
        stage_name=resolved_stage_name,
        source_pcd=source_scene_reference,
        robot_states=robot_states,
        stage_bundle=stage_bundle,
        stage_translation=compose_translation,
        base_scene_builder=lambda: build_base_scene(resolved_stage_name, prepared_source_pcd, stage_translation, frame_idx),
        debug_hook=make_stage_debug_hook(resolved_stage_name, frame_idx),
        route2_meta=None if route2_meta_builder is None else route2_meta_builder(stage_bundle),
        use_async_runtime=use_async_runtime,
        **compose_kwargs,
    )
    record_integrity_debug(resolved_stage_name, frame_idx, scene, prepared_source_pcd)
    return route2_output_scene(scene, reference=source_scene_reference)


__all__ = ["build_translated_target_stage_scene"]
