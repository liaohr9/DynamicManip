"""Two-stage mesh debug and guard helpers.

这些函数只负责 mesh 建模结果的调试输出与必需字段校验，不负责构建 scene 或
修改对象状态。后续如果完全脱离 two-stage 上下文，再上移到 object/scene 层。
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
from termcolor import cprint


def emit_keyframe_mesh_registration(
    role_name: str,
    modeled_result,
    *,
    cache_hit: bool,
    sampling_mode_override: str,
    enabled: bool,
) -> None:
    if not enabled or modeled_result is None:
        return
    enhancement_result = getattr(modeled_result, 'enhancement_result', None)
    enhancement_report = getattr(modeled_result, 'enhancement_report', None)
    report_dict = {} if enhancement_report is None else dict(enhancement_report.to_dict())
    metrics = dict(report_dict.get('metrics', {}) or {})
    payload = {
        'role': str(role_name),
        'frame_idx': int(getattr(modeled_result, 'frame_idx', 0)),
        'canonical_model_cache_hit': bool(cache_hit),
        'sampling_mode_override': str(sampling_mode_override),
        'mesh_name': None if enhancement_result is None else str(getattr(enhancement_result, 'mesh_name', '')),
        'report_stage': report_dict.get('stage'),
        'report_success': report_dict.get('success'),
        'report_reason': report_dict.get('reason'),
        'matching_strategy': metrics.get('matching_strategy'),
        'matching_observed_count': metrics.get('matching_observed_count'),
        'observed_count': metrics.get('observed_count'),
        'enhanced_count': metrics.get('enhanced_count'),
        'fitness': metrics.get('fitness'),
        'inlier_rmse': metrics.get('inlier_rmse'),
        'reselection_fitness': metrics.get('reselection_fitness'),
        'reselection_inlier_rmse': metrics.get('reselection_inlier_rmse'),
        'coarse_mean_nn': metrics.get('coarse_mean_nn'),
        'final_mean_nn': metrics.get('final_mean_nn'),
        'selection_reference_bbox': metrics.get('selection_reference_bbox'),
        'transformed_reference_bbox_selected_count': metrics.get('transformed_reference_bbox_selected_count'),
        'world_transform': None if enhancement_result is None or getattr(enhancement_result, 'world_transform', None) is None else np.asarray(enhancement_result.world_transform, dtype=np.float32).tolist(),
    }
    cprint(f"[MESH_REG][frame0] {json.dumps(payload, ensure_ascii=False, sort_keys=True)}", 'cyan')


def require_keyframe_mesh_model(role_name: str, modeled_result, *, required: bool) -> None:
    if not required:
        return
    role = str(role_name)
    enhancement_result = getattr(modeled_result, 'enhancement_result', None)
    enhancement_report = getattr(modeled_result, 'enhancement_report', None)
    if enhancement_result is None or getattr(enhancement_result, 'world_transform', None) is None:
        raise RuntimeError(
            f'{role} keyframe mesh modeling 未产出有效 mesh/world_transform: '
            f"{None if enhancement_report is None else enhancement_report.to_dict()}"
        )
    if not bool(getattr(enhancement_report, 'success', False)):
        raise RuntimeError(
            f'{role} keyframe mesh modeling 失败: '
            f"{None if enhancement_report is None else enhancement_report.to_dict()}"
        )
    renderable_mesh = getattr(getattr(modeled_result, 'asset', None), 'renderable_mesh', None)
    if renderable_mesh is None or not str(getattr(renderable_mesh, 'source_visual_path', '') or '').strip():
        raise RuntimeError(f'{role} keyframe mesh modeling 缺少 source visual mesh，无法走 renderer-backed textured rigid path。')
    if getattr(renderable_mesh, 'source_visual_local_from_mesh', None) is None:
        raise RuntimeError(f'{role} keyframe mesh modeling 缺少 source_visual_local_from_mesh，无法对齐原始 visual mesh。')


__all__ = ['emit_keyframe_mesh_registration', 'require_keyframe_mesh_model']
