from __future__ import annotations

from typing import Any

import numpy as np

from utils.demo import demo_helpers, scene_edit


class TargetFlowDebugger:
    """Owns temporary target-flow diagnostics for two-stage BBHL generation."""

    def __init__(
        self,
        ctx,
        *,
        enabled: bool,
        source_demo_idx: int,
        target_bbox: np.ndarray,
        resolved_active_arm: str,
    ):
        self.ctx = ctx
        self.enabled = bool(enabled)
        self.source_demo_idx = int(source_demo_idx)
        self.target_bbox = np.asarray(target_bbox, dtype=np.float32)
        self.resolved_active_arm = str(resolved_active_arm)
        self.records: list[dict[str, Any]] = []

    def current_arm_split_config(self) -> dict[str, Any]:
        resolver = getattr(self.ctx, '_resolve_arm_split_config', None)
        if callable(resolver):
            return dict(resolver(active_arm=self.resolved_active_arm))
        axis = str(getattr(self.ctx, 'arm_split_axis', 'x')).lower()
        split_value = float(getattr(self.ctx, 'arm_split_value', -0.05))
        static_is_less = bool(getattr(self.ctx, 'arm_split_left_is_less', True))
        mirrored = False
        if self.resolved_active_arm == 'left' and axis == 'x':
            split_value = -split_value
            static_is_less = not static_is_less
            mirrored = True
        return {
            'enabled': bool(getattr(self.ctx, 'arm_split_enabled', False)),
            'axis': axis,
            'split_value': split_value,
            'static_is_less': static_is_less,
            'active_arm': self.resolved_active_arm,
            'mirrored': mirrored,
        }

    def _json_ready(self, value):
        if isinstance(value, dict):
            return {str(k): self._json_ready(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [self._json_ready(v) for v in value]
        if isinstance(value, np.ndarray):
            return self._json_ready(value.tolist())
        if isinstance(value, np.generic):
            return value.item()
        return value

    def append(self, stage_name, frame_idx, event, **payload):
        if not self.enabled:
            return
        record = {
            'stage': str(stage_name),
            'frame_idx': int(frame_idx),
            'event': str(event),
        }
        for key, value in payload.items():
            record[str(key)] = self._json_ready(value)
        self.records.append(record)

    def make_stage_debug_hook(self, stage_name, frame_idx):
        if not self.enabled:
            return None

        def _hook(payload):
            payload = dict(payload or {})
            event = payload.pop('event', 'scene_debug')
            self.append(stage_name, frame_idx, event, **payload)

        return _hook

    def compute_divide_masks(self, pcd, bbox_list):
        n = int(pcd.shape[0]) if pcd is not None else 0
        assigned = np.zeros((n,), dtype=bool)
        selected = []
        for bbox in bbox_list:
            mask = scene_edit.bbox_contains_mask(pcd, bbox)
            if mask is None or mask.shape[0] != n:
                mask = np.zeros((n,), dtype=bool)
            mask = np.asarray(mask, dtype=bool) & (~assigned)
            selected.append(mask)
            assigned |= mask
        return selected, (~assigned)

    def compute_static_mask(self, pcd, *, extra_movable_bbox=None):
        n = int(pcd.shape[0]) if pcd is not None else 0
        if n <= 0:
            return np.zeros((0,), dtype=bool)
        if not bool(getattr(self.ctx, 'arm_split_enabled', False)):
            return np.zeros((n,), dtype=bool)

        split_cfg = self.current_arm_split_config()
        axis = str(split_cfg.get('axis', 'x')).lower()
        ai = {'x': 0, 'y': 1, 'z': 2}.get(axis, 0)
        split_value = float(split_cfg.get('split_value', -0.05))
        static_is_less = bool(split_cfg.get('static_is_less', True))
        coord = np.asarray(pcd[:, ai], dtype=np.float32)
        static_mask = coord < split_value if static_is_less else coord > split_value

        if extra_movable_bbox is not None:
            extra_movable_mask = scene_edit.bbox_contains_mask(pcd, extra_movable_bbox)
            if extra_movable_mask is not None and extra_movable_mask.shape[0] == static_mask.shape[0]:
                static_mask = static_mask & (~np.asarray(extra_movable_mask, dtype=bool))
        return np.asarray(static_mask, dtype=bool)

    def record_target_flow(self, stage_name, frame_idx, prepared_pcd, *, bbox_list, target_mask, scene_mask, scene_translation, target_translation, extra_movable_bbox=None):
        if not self.enabled:
            return

        target_mask = np.asarray(target_mask, dtype=bool)
        scene_mask = np.asarray(scene_mask, dtype=bool)
        static_mask = self.compute_static_mask(prepared_pcd, extra_movable_bbox=extra_movable_bbox)
        movable_mask = scene_mask & (~static_mask)
        split_cfg = self.current_arm_split_config()

        payload = {
            'prepared_count': int(prepared_pcd.shape[0]),
            'target_bbox_count': int(np.sum(target_mask)),
            'scene_branch_count': int(np.sum(scene_mask)),
            'scene_static_count': int(np.sum(scene_mask & static_mask)),
            'scene_movable_count': int(np.sum(movable_mask)),
            'bbox_count_by_role': [int(np.sum(mask)) for mask in bbox_list],
            'target_translation': np.asarray(target_translation, dtype=np.float32),
            'scene_translation': np.asarray(scene_translation, dtype=np.float32),
            'target_vs_scene_translation_gap_norm': float(np.linalg.norm(np.asarray(target_translation, dtype=np.float32) - np.asarray(scene_translation, dtype=np.float32))),
            'target_vs_static_translation_gap_norm': float(np.linalg.norm(np.asarray(target_translation, dtype=np.float32))),
            'active_arm': str(self.resolved_active_arm),
            'arm_split_enabled': bool(split_cfg.get('enabled', False)),
            'arm_split_axis': str(split_cfg.get('axis', 'x')),
            'arm_split_value': float(split_cfg.get('split_value', -0.05)),
            'arm_split_left_is_less': bool(split_cfg.get('static_is_less', True)),
            'arm_split_mirrored': bool(split_cfg.get('mirrored', False)),
        }

        try:
            _proxy_pcd, proxy_keep_mask = demo_helpers.get_objects_pcd_and_keep_mask_from_sam_mask(
                self.ctx,
                prepared_pcd,
                self.source_demo_idx,
                'target',
                frame_idx=frame_idx,
            )
        except Exception as exc:
            payload['target_proxy_error'] = repr(exc)
            proxy_keep_mask = None

        if proxy_keep_mask is not None and proxy_keep_mask.shape[0] == prepared_pcd.shape[0]:
            proxy_keep_mask = np.asarray(proxy_keep_mask, dtype=bool)
            payload.update({
                'target_proxy_kind': 'single_mask_projected_to_current_frame_not_ground_truth',
                'target_proxy_count': int(np.sum(proxy_keep_mask)),
                'target_bbox_proxy_overlap_count': int(np.sum(target_mask & proxy_keep_mask)),
                'target_bbox_proxy_only_count': int(np.sum(target_mask & (~proxy_keep_mask))),
                'target_proxy_bbox_miss_count': int(np.sum(proxy_keep_mask & (~target_mask))),
                'target_proxy_bbox_miss_scene_count': int(np.sum(proxy_keep_mask & (~target_mask) & scene_mask)),
                'target_proxy_bbox_miss_scene_static_count': int(np.sum(proxy_keep_mask & (~target_mask) & scene_mask & static_mask)),
                'target_proxy_bbox_miss_scene_movable_count': int(np.sum(proxy_keep_mask & (~target_mask) & movable_mask)),
            })

        self.append(stage_name, frame_idx, 'target_flow', **payload)

    def record_translated_target_integrity(self, stage_name, frame_idx, final_scene_pcd, *, prepared_pcd, target_translation, ops):
        if not self.enabled:
            return

        try:
            target_proxy_pcd, proxy_keep_mask = demo_helpers.get_objects_pcd_and_keep_mask_from_sam_mask(
                self.ctx,
                prepared_pcd,
                self.source_demo_idx,
                'target',
                frame_idx=frame_idx,
            )
        except Exception as exc:
            self.append(stage_name, frame_idx, 'translated_target_integrity', target_proxy_error=repr(exc))
            return

        if target_proxy_pcd is None or target_proxy_pcd.shape[0] == 0 or final_scene_pcd is None or final_scene_pcd.shape[0] == 0:
            self.append(
                stage_name,
                frame_idx,
                'translated_target_integrity',
                target_proxy_count=0 if target_proxy_pcd is None else int(target_proxy_pcd.shape[0]),
                final_scene_count=0 if final_scene_pcd is None else int(final_scene_pcd.shape[0]),
            )
            return

        expected = ops.pcd_translate(target_proxy_pcd, target_translation)
        diffs = expected[:, None, :3] - np.asarray(final_scene_pcd[None, :, :3], dtype=np.float32)
        min_dists = np.sqrt(np.min(np.sum(diffs * diffs, axis=2), axis=1))

        def _within(thresh):
            return int(np.sum(min_dists <= float(thresh)))

        self.append(
            stage_name,
            frame_idx,
            'translated_target_integrity',
            target_proxy_count=int(target_proxy_pcd.shape[0]),
            proxy_keep_mask_count=int(np.sum(np.asarray(proxy_keep_mask, dtype=bool))) if proxy_keep_mask is not None else None,
            final_scene_count=int(final_scene_pcd.shape[0]),
            target_translation=np.asarray(target_translation, dtype=np.float32),
            nearest_mean=float(np.mean(min_dists)),
            nearest_max=float(np.max(min_dists)),
            nearest_p95=float(np.percentile(min_dists, 95)),
            recovered_within_0p002_count=_within(0.002),
            recovered_within_0p003_count=_within(0.003),
            recovered_within_0p005_count=_within(0.005),
            missing_over_0p003_count=int(np.sum(min_dists > 0.003)),
            missing_over_0p005_count=int(np.sum(min_dists > 0.005)),
        )

    def record_initial_pointwise_transform_consistency(self, stage_name, frame_idx, final_scene_pcd, *, source_demo, target_translation, ops):
        if not self.enabled or int(frame_idx) != 0:
            return

        try:
            source_frame0_pcd = np.asarray(source_demo['point_cloud'][0])
            source_target_pcd, _source_keep_mask = demo_helpers.get_objects_pcd_and_keep_mask_from_sam_mask(
                self.ctx,
                source_frame0_pcd,
                self.source_demo_idx,
                'target',
                frame_idx=0,
            )
        except Exception as exc:
            self.append(stage_name, frame_idx, 'initial_pointwise_transform_consistency', error=repr(exc))
            return

        if source_target_pcd is None or source_target_pcd.shape[0] == 0 or final_scene_pcd is None or final_scene_pcd.shape[0] == 0:
            self.append(
                stage_name,
                frame_idx,
                'initial_pointwise_transform_consistency',
                source_target_count=0 if source_target_pcd is None else int(source_target_pcd.shape[0]),
                final_scene_count=0 if final_scene_pcd is None else int(final_scene_pcd.shape[0]),
            )
            return

        expected_target_pcd = ops.pcd_translate(source_target_pcd, target_translation)
        final_xyz = np.asarray(final_scene_pcd[:, :3], dtype=np.float32)
        expected_xyz = np.asarray(expected_target_pcd[:, :3], dtype=np.float32)
        source_xyz = np.asarray(source_target_pcd[:, :3], dtype=np.float32)

        diffs = expected_xyz[:, None, :] - final_xyz[None, :, :]
        d2 = np.sum(diffs * diffs, axis=2)
        nn_idx = np.argmin(d2, axis=1)
        nearest_xyz = final_xyz[nn_idx]

        implied_translation = nearest_xyz - source_xyz
        expected_translation = np.broadcast_to(np.asarray(target_translation, dtype=np.float32), implied_translation.shape)
        residual_vec = implied_translation - expected_translation
        residual_norm = np.linalg.norm(residual_vec, axis=1)

        rounded_implied = np.round(implied_translation, 6)
        unique_implied_count = int(np.unique(rounded_implied, axis=0).shape[0])
        unique_nn_scene_count = int(np.unique(nn_idx).shape[0])

        worst_order = np.argsort(residual_norm)[::-1][:20]
        worst_points = []
        for idx in worst_order.tolist():
            worst_points.append({
                'point_idx': int(idx),
                'source_xyz': source_xyz[idx],
                'nearest_scene_xyz': nearest_xyz[idx],
                'implied_translation': implied_translation[idx],
                'residual_vec': residual_vec[idx],
                'residual_norm': float(residual_norm[idx]),
                'nearest_scene_idx': int(nn_idx[idx]),
            })

        def _count_over(thresh):
            return int(np.sum(residual_norm > float(thresh)))

        self.append(
            stage_name,
            frame_idx,
            'initial_pointwise_transform_consistency',
            source_target_count=int(source_target_pcd.shape[0]),
            final_scene_count=int(final_scene_pcd.shape[0]),
            expected_translation=np.asarray(target_translation, dtype=np.float32),
            implied_translation_mean=np.mean(implied_translation, axis=0),
            implied_translation_std=np.std(implied_translation, axis=0),
            residual_norm_min=float(np.min(residual_norm)),
            residual_norm_mean=float(np.mean(residual_norm)),
            residual_norm_p90=float(np.percentile(residual_norm, 90)),
            residual_norm_p95=float(np.percentile(residual_norm, 95)),
            residual_norm_p99=float(np.percentile(residual_norm, 99)),
            residual_norm_max=float(np.max(residual_norm)),
            residual_over_1e4_count=_count_over(1e-4),
            residual_over_1e3_count=_count_over(1e-3),
            residual_over_3e3_count=_count_over(3e-3),
            residual_over_5e3_count=_count_over(5e-3),
            unique_implied_translation_count=unique_implied_count,
            unique_nearest_scene_point_count=unique_nn_scene_count,
            worst_points=worst_points,
        )

    def _bbox_payload(self, pcd):
        if pcd is None or pcd.shape[0] == 0:
            return {
                'pcd_count': 0,
                'bbox': None,
            }
        return {
            'pcd_count': int(pcd.shape[0]),
            'bbox': np.asarray(self.ctx.pcd_bbox(pcd), dtype=np.float32),
        }

    def record_initial_target_frame0_debug(self, *, source_demo, target_translation, ops):
        if not self.enabled:
            return

        frame_idx = 0
        source_frame0_pcd = np.asarray(source_demo['point_cloud'][frame_idx])
        source_target_pcd, source_keep_mask = demo_helpers.get_objects_pcd_and_keep_mask_from_sam_mask(
            self.ctx,
            source_frame0_pcd,
            self.source_demo_idx,
            'target',
            frame_idx=frame_idx,
        )
        transformed_target_pcd = ops.pcd_translate(source_target_pcd, target_translation)
        self.append(
            'motion1',
            frame_idx,
            'initial_target_frame0',
            source_frame0_target={
                **self._bbox_payload(source_target_pcd),
                'keep_mask_count': int(np.sum(np.asarray(source_keep_mask, dtype=bool))) if source_keep_mask is not None else None,
                'mask': demo_helpers.get_sam_mask_debug_info(self.ctx, self.source_demo_idx, 'target'),
            },
            transformed_frame0_target={
                **self._bbox_payload(transformed_target_pcd),
                'translation': np.asarray(target_translation, dtype=np.float32),
            },
        )

    def build_meta(self) -> dict[str, Any]:
        if not self.enabled:
            return {}

        flow_records = [rec for rec in self.records if rec.get('event') == 'target_flow']
        integrity_records = [rec for rec in self.records if rec.get('event') == 'translated_target_integrity']

        def _top(metric, k=5):
            ranked = sorted(
                flow_records,
                key=lambda rec: float(rec.get(metric, -1) or -1),
                reverse=True,
            )
            return [
                {
                    'stage': rec.get('stage'),
                    'frame_idx': rec.get('frame_idx'),
                    metric: rec.get(metric),
                }
                for rec in ranked[:k]
            ]

        def _top_integrity(metric, k=5):
            ranked = sorted(
                integrity_records,
                key=lambda rec: float(rec.get(metric, -1) or -1),
                reverse=True,
            )
            return [
                {
                    'stage': rec.get('stage'),
                    'frame_idx': rec.get('frame_idx'),
                    metric: rec.get(metric),
                }
                for rec in ranked[:k]
            ]

        def _first_record(event_name, stage_name, frame_idx):
            for rec in self.records:
                if rec.get('event') == event_name and rec.get('stage') == stage_name and int(rec.get('frame_idx', -1)) == int(frame_idx):
                    return rec
            return None

        return {
            'debug_temp_instrumentation': {
                'enabled': True,
                'env_flag': 'DYNAMICAUG_DEBUG_TARGET_FLOW=1',
                'cleanup_keys': ['debug_temp_instrumentation', 'debug_target_flow'],
                'cleanup_files': [
                    'dynamic-augmentation/utils/augment/augment_two_stage.py',
                    'dynamic-augmentation/utils/demo/scene_edit.py',
                    'dynamic-augmentation/utils/demo/demo_helpers.py',
                    'dynamic-augmentation/utils/demo/target_flow_debug.py',
                ],
                'note': 'Temporary target-flow instrumentation for crack diagnosis; safe to remove after analysis.',
            },
            'debug_target_flow': {
                'version': '2026-03-19-target-flow-v2',
                'source_target_bbox': np.asarray(self.target_bbox, dtype=np.float32),
                'record_count': int(len(self.records)),
                'records': self.records,
                'summary': {
                    'initial_target_frame0': _first_record('initial_target_frame0', 'motion1', 0),
                    'initial_pointwise_transform_consistency': _first_record('initial_pointwise_transform_consistency', 'motion1', 0),
                    'initial_motion1_frame0_target_flow': _first_record('target_flow', 'motion1', 0),
                    'initial_motion1_frame0_translated_target_integrity': _first_record('translated_target_integrity', 'motion1', 0),
                    'top_proxy_bbox_miss_scene_frames': _top('target_proxy_bbox_miss_scene_count'),
                    'top_proxy_bbox_miss_scene_static_frames': _top('target_proxy_bbox_miss_scene_static_count'),
                    'top_proxy_bbox_miss_scene_movable_frames': _top('target_proxy_bbox_miss_scene_movable_count'),
                    'top_bbox_proxy_only_frames': _top('target_bbox_proxy_only_count'),
                    'top_scene_translation_gap_frames': _top('target_vs_scene_translation_gap_norm'),
                    'top_initial_integrity_missing_over_0p003_frames': _top_integrity('missing_over_0p003_count'),
                    'top_initial_integrity_missing_over_0p005_frames': _top_integrity('missing_over_0p005_count'),
                    'top_initial_integrity_nearest_p95_frames': _top_integrity('nearest_p95'),
                },
            },
        }


__all__ = ['TargetFlowDebugger']