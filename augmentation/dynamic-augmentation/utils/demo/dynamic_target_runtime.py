"""Runtime helpers for moving-target schedules used by dynamic enhancement."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np


def _coerce_vec3(value, *, name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float32).reshape(-1)
    if arr.shape[0] != 3:
        raise ValueError(f'{name} 必须是 3 维向量，当前 shape={arr.shape}')
    return arr


def _coerce_rotation(value, *, name: str) -> np.ndarray | None:
    if value is None:
        return None
    arr = np.asarray(value, dtype=np.float32).reshape(-1)
    if arr.shape[0] not in {3, 4, 9}:
        raise ValueError(f'{name} 仅支持 3/4/9 维旋转表示，当前 shape={arr.shape}')
    return arr


def _normalize_frame_range(start_frame: int, end_frame: int) -> tuple[int, int]:
    start = int(start_frame)
    end = int(end_frame)
    if end < start:
        raise ValueError(f'非法 frame range: start={start}, end={end}')
    return start, end


@dataclass(frozen=True)
class MovingTargetPose:
    frame_idx: int
    translation: np.ndarray
    rotation: np.ndarray | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def to_metadata_dict(self) -> dict[str, Any]:
        payload = {
            'frame_idx': int(self.frame_idx),
            'translation': np.asarray(self.translation, dtype=np.float32).tolist(),
        }
        if self.rotation is not None:
            payload['rotation'] = np.asarray(self.rotation, dtype=np.float32).tolist()
        if self.meta:
            payload['meta'] = dict(self.meta)
        return payload


@dataclass(frozen=True)
class MovingTargetScheduleSpec:
    kind: str
    start_frame: int
    end_frame: int
    start_translation: np.ndarray
    end_translation: np.ndarray | None = None
    waypoints: tuple[np.ndarray, ...] = ()
    start_rotation: np.ndarray | None = None
    end_rotation: np.ndarray | None = None
    jitter_scale: float = 0.0
    seed: int = 0
    meta: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_inputs(
        cls,
        *,
        kind: str,
        start_frame: int,
        end_frame: int,
        start_translation,
        end_translation=None,
        waypoints: Sequence[Sequence[float]] | None = None,
        start_rotation=None,
        end_rotation=None,
        jitter_scale: float = 0.0,
        seed: int = 0,
        meta: Mapping[str, Any] | None = None,
    ) -> 'MovingTargetScheduleSpec':
        start, end = _normalize_frame_range(start_frame, end_frame)
        return cls(
            kind=str(kind),
            start_frame=start,
            end_frame=end,
            start_translation=_coerce_vec3(start_translation, name='start_translation'),
            end_translation=None if end_translation is None else _coerce_vec3(end_translation, name='end_translation'),
            waypoints=tuple(_coerce_vec3(item, name='waypoint') for item in (waypoints or ())),
            start_rotation=_coerce_rotation(start_rotation, name='start_rotation'),
            end_rotation=_coerce_rotation(end_rotation, name='end_rotation'),
            jitter_scale=float(jitter_scale),
            seed=int(seed),
            meta=dict(meta or {}),
        )


@dataclass(frozen=True)
class MovingTargetSchedule:
    spec: MovingTargetScheduleSpec
    poses: tuple[MovingTargetPose, ...]

    def __post_init__(self):
        expected = self.spec.end_frame - self.spec.start_frame + 1
        if len(self.poses) != expected:
            raise ValueError(f'schedule pose 数量不匹配：expected={expected}, actual={len(self.poses)}')

    @property
    def frame_range(self) -> tuple[int, int]:
        return self.spec.start_frame, self.spec.end_frame

    def pose_at_frame(self, frame_idx: int) -> MovingTargetPose:
        frame = int(frame_idx)
        start, end = self.frame_range
        if frame <= start:
            return self.poses[0]
        if frame >= end:
            return self.poses[-1]
        return self.poses[frame - start]

    def translation_array(self) -> np.ndarray:
        return np.asarray([pose.translation for pose in self.poses], dtype=np.float32)

    def rotation_array(self) -> np.ndarray | None:
        if any(pose.rotation is not None for pose in self.poses):
            first = next((pose.rotation for pose in self.poses if pose.rotation is not None), None)
            if first is None:
                return None
            fallback = np.asarray(first, dtype=np.float32)
            return np.asarray([
                np.asarray(pose.rotation if pose.rotation is not None else fallback, dtype=np.float32)
                for pose in self.poses
            ], dtype=np.float32)
        return None

    def debug_summary(self) -> dict[str, Any]:
        xyz = self.translation_array()
        deltas = np.diff(xyz, axis=0) if xyz.shape[0] > 1 else np.zeros((0, 3), dtype=np.float32)
        step_norm = np.linalg.norm(deltas, axis=1) if deltas.size != 0 else np.zeros((0,), dtype=np.float32)
        return {
            'frame_range': [int(self.spec.start_frame), int(self.spec.end_frame)],
            'num_frames': int(xyz.shape[0]),
            'kind': str(self.spec.kind),
            'translation_min': np.min(xyz, axis=0).tolist() if xyz.size != 0 else None,
            'translation_max': np.max(xyz, axis=0).tolist() if xyz.size != 0 else None,
            'step_l2_mean': float(np.mean(step_norm)) if step_norm.size != 0 else 0.0,
            'step_l2_max': float(np.max(step_norm)) if step_norm.size != 0 else 0.0,
            'start_pose': self.poses[0].to_metadata_dict(),
            'end_pose': self.poses[-1].to_metadata_dict(),
            'waypoint_count': int(len(self.spec.waypoints)),
        }

    def metadata_summary(self) -> dict[str, Any]:
        summary = self.debug_summary()
        summary.update({
            'moving_target_enabled': True,
            'moving_target_schedule_kind': str(self.spec.kind),
            'moving_target_frame_range': [int(self.spec.start_frame), int(self.spec.end_frame)],
            'moving_target_start_pose': self.poses[0].to_metadata_dict(),
            'moving_target_end_pose': self.poses[-1].to_metadata_dict(),
            'moving_target_waypoints': [pose.tolist() for pose in self.spec.waypoints],
        })
        return summary

    def debug_series(self) -> dict[str, Any]:
        xyz = self.translation_array()
        return {
            'visualization_group': 'dynamic_debug',
            'suggested_subdir': 'dynamic_debug/target_schedule',
            'frame_indices': list(range(int(self.spec.start_frame), int(self.spec.end_frame) + 1)),
            'translation_xyz': xyz.tolist(),
            'summary': self.debug_summary(),
        }


def _lerp_vec(start: np.ndarray, end: np.ndarray, alpha: float) -> np.ndarray:
    a = float(np.clip(alpha, 0.0, 1.0))
    return np.asarray(start, dtype=np.float32) * (1.0 - a) + np.asarray(end, dtype=np.float32) * a


def _build_pose_sequence(
    frame_indices: Sequence[int],
    translations: np.ndarray,
    *,
    rotation_schedule: np.ndarray | None,
    meta_builder,
) -> tuple[MovingTargetPose, ...]:
    poses = []
    for local_idx, frame_idx in enumerate(frame_indices):
        rotation = None if rotation_schedule is None else np.asarray(rotation_schedule[local_idx], dtype=np.float32)
        poses.append(
            MovingTargetPose(
                frame_idx=int(frame_idx),
                translation=np.asarray(translations[local_idx], dtype=np.float32),
                rotation=rotation,
                meta=dict(meta_builder(local_idx, int(frame_idx)) or {}),
            )
        )
    return tuple(poses)


def sample_linear_target_schedule(spec: MovingTargetScheduleSpec) -> MovingTargetSchedule:
    start, end = spec.start_frame, spec.end_frame
    num_frames = end - start + 1
    end_translation = spec.end_translation if spec.end_translation is not None else spec.start_translation
    if num_frames == 1:
        translations = np.asarray([spec.start_translation], dtype=np.float32)
    else:
        alphas = np.linspace(0.0, 1.0, num_frames, dtype=np.float32)
        translations = np.asarray([_lerp_vec(spec.start_translation, end_translation, alpha) for alpha in alphas], dtype=np.float32)

    rotation_schedule = None
    if spec.start_rotation is not None or spec.end_rotation is not None:
        rot_start = spec.start_rotation if spec.start_rotation is not None else spec.end_rotation
        rot_end = spec.end_rotation if spec.end_rotation is not None else rot_start
        if num_frames == 1:
            rotation_schedule = np.asarray([rot_start], dtype=np.float32)
        else:
            alphas = np.linspace(0.0, 1.0, num_frames, dtype=np.float32)
            rotation_schedule = np.asarray([_lerp_vec(rot_start, rot_end, alpha) for alpha in alphas], dtype=np.float32)

    frame_indices = list(range(start, end + 1))
    poses = _build_pose_sequence(
        frame_indices,
        translations,
        rotation_schedule=rotation_schedule,
        meta_builder=lambda local_idx, _frame_idx: {
            'schedule_kind': 'linear',
            'progress': 0.0 if num_frames <= 1 else float(local_idx / float(num_frames - 1)),
        },
    )
    return MovingTargetSchedule(spec=spec, poses=poses)


def sample_piecewise_target_schedule(spec: MovingTargetScheduleSpec) -> MovingTargetSchedule:
    return sample_piecewise_target_schedule_with_anchor_alphas(spec, anchor_alphas=None)


def sample_piecewise_target_schedule_with_anchor_alphas(
    spec: MovingTargetScheduleSpec,
    *,
    anchor_alphas: Sequence[float] | np.ndarray | None = None,
) -> MovingTargetSchedule:
    if spec.end_translation is None:
        raise ValueError('piecewise schedule 需要 end_translation')
    anchors = [spec.start_translation, *spec.waypoints, spec.end_translation]
    start, end = spec.start_frame, spec.end_frame
    frame_indices = list(range(start, end + 1))
    num_frames = len(frame_indices)
    if num_frames == 1:
        translations = np.asarray([anchors[0]], dtype=np.float32)
    else:
        if anchor_alphas is None:
            anchor_positions = np.linspace(0.0, 1.0, len(anchors), dtype=np.float32)
        else:
            anchor_positions = np.asarray(anchor_alphas, dtype=np.float32).reshape(-1)
            if anchor_positions.shape[0] != len(anchors):
                raise ValueError(f'anchor_alphas 数量必须等于 anchors 数量: {anchor_positions.shape[0]} != {len(anchors)}')
            if float(anchor_positions[0]) != 0.0 or float(anchor_positions[-1]) != 1.0:
                raise ValueError('anchor_alphas 必须以 0.0 开始并以 1.0 结束。')
            if np.any(np.diff(anchor_positions) <= 0.0):
                raise ValueError('anchor_alphas 必须严格递增。')
        frame_positions = np.linspace(0.0, 1.0, num_frames, dtype=np.float32)
        anchors_arr = np.asarray(anchors, dtype=np.float32)
        translations = np.stack([
            np.interp(frame_positions, anchor_positions, anchors_arr[:, axis]) for axis in range(3)
        ], axis=1).astype(np.float32)

    poses = _build_pose_sequence(
        frame_indices,
        translations,
        rotation_schedule=None,
        meta_builder=lambda local_idx, _frame_idx: {
            'schedule_kind': 'piecewise',
            'waypoint_count': int(len(spec.waypoints)),
            'progress': 0.0 if num_frames <= 1 else float(local_idx / float(num_frames - 1)),
        },
    )
    return MovingTargetSchedule(spec=spec, poses=poses)


def sample_jitter_target_schedule(spec: MovingTargetScheduleSpec) -> MovingTargetSchedule:
    base = sample_piecewise_target_schedule(spec) if spec.waypoints else sample_linear_target_schedule(spec)
    if float(spec.jitter_scale) <= 0.0:
        return base

    rng = np.random.default_rng(int(spec.seed))
    xyz = np.asarray(base.translation_array(), dtype=np.float32)
    noise = rng.normal(loc=0.0, scale=float(spec.jitter_scale), size=xyz.shape).astype(np.float32)
    jittered = xyz + noise
    poses = _build_pose_sequence(
        range(spec.start_frame, spec.end_frame + 1),
        jittered,
        rotation_schedule=base.rotation_array(),
        meta_builder=lambda local_idx, frame_idx: {
            **dict(base.poses[local_idx].meta),
            'schedule_kind': 'jitter',
            'noise_translation': noise[local_idx].tolist(),
            'frame_idx': int(frame_idx),
        },
    )
    return MovingTargetSchedule(spec=spec, poses=poses)


def build_moving_target_schedule(spec: MovingTargetScheduleSpec) -> MovingTargetSchedule:
    kind = str(spec.kind or 'linear').strip().lower()
    if kind in {'static', 'constant', 'hold'}:
        static_spec = MovingTargetScheduleSpec(
            kind='static',
            start_frame=spec.start_frame,
            end_frame=spec.end_frame,
            start_translation=spec.start_translation,
            end_translation=spec.start_translation,
            waypoints=(),
            start_rotation=spec.start_rotation,
            end_rotation=spec.start_rotation,
            jitter_scale=0.0,
            seed=spec.seed,
            meta=dict(spec.meta),
        )
        return sample_linear_target_schedule(static_spec)
    if kind in {'linear', 'lerp'}:
        return sample_linear_target_schedule(spec)
    if kind in {'piecewise', 'waypoint', 'waypoints'}:
        return sample_piecewise_target_schedule(spec)
    if kind in {'jitter', 'noisy'}:
        return sample_jitter_target_schedule(spec)
    raise ValueError(f'未知 moving target schedule kind: {spec.kind}')


def build_moving_target_schedule_with_anchor_alphas(
    spec: MovingTargetScheduleSpec,
    *,
    anchor_alphas: Sequence[float] | np.ndarray | None,
) -> MovingTargetSchedule:
    kind = str(spec.kind or 'linear').strip().lower()
    if kind not in {'piecewise', 'waypoint', 'waypoints'}:
        return build_moving_target_schedule(spec)
    return sample_piecewise_target_schedule_with_anchor_alphas(spec, anchor_alphas=anchor_alphas)


def target_pose_at_frame(schedule: MovingTargetSchedule, frame_idx: int) -> MovingTargetPose:
    return schedule.pose_at_frame(frame_idx)


__all__ = [
    'MovingTargetPose',
    'MovingTargetScheduleSpec',
    'MovingTargetSchedule',
    'build_moving_target_schedule',
    'build_moving_target_schedule_with_anchor_alphas',
    'sample_linear_target_schedule',
    'sample_piecewise_target_schedule',
    'sample_piecewise_target_schedule_with_anchor_alphas',
    'sample_jitter_target_schedule',
    'target_pose_at_frame',
]
