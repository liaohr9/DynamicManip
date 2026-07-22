"""Task-layer base abstractions for DynamicAug adapters.

This module makes the task-layer contract explicit: a concrete adapter must
declare how it parses source demos and how it builds generated episode drafts.
The goal is similar in spirit to CycleManip's `_base_task.py`, but scoped to
DynamicAug's task-adapter layer rather than simulator/runtime control.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional

import numpy as np

from . import source_parsing, task_entity


@dataclass
class ValidationReport:
    """Structured validation result for a generated episode."""

    passed: bool
    reason: str = ""
    stage: Optional[str] = None
    metrics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": bool(self.passed),
            "reason": self.reason,
            "stage": self.stage,
            "metrics": dict(self.metrics),
        }


@dataclass
class EpisodeDraft:
    """Structured intermediate representation of a generated episode."""

    end_pose: np.ndarray
    point_cloud: np.ndarray
    seed_qpos: Optional[np.ndarray] = None
    source_demo_idx: Optional[int] = None
    stage_plan: Any = None
    transforms: Dict[str, Any] = field(default_factory=dict)
    meta: Dict[str, Any] = field(default_factory=dict)
    validation: Optional[ValidationReport] = None
    joint_action: Optional[Any] = None
    object_pos: Optional[Any] = None

    def build_meta(self) -> Dict[str, Any]:
        meta = dict(self.meta)
        if self.source_demo_idx is not None:
            meta.setdefault("source_demo_idx", int(self.source_demo_idx))
        if self.transforms:
            meta.setdefault("transforms", self.transforms)
        if self.validation is not None:
            meta["validation"] = self.validation.to_dict()
        return meta

    def to_episode_dict(self) -> dict:
        """Convert the draft into the legacy save_episodes-compatible mapping."""
        episode = {
            "end_pose": np.asarray(self.end_pose),
            "point_cloud": self.point_cloud if isinstance(self.point_cloud, list) else np.asarray(self.point_cloud),
        }
        if self.seed_qpos is not None:
            episode["seed_qpos"] = np.asarray(self.seed_qpos)
        if self.joint_action is not None:
            if isinstance(self.joint_action, dict):
                episode["joint_action"] = {
                    str(k): np.asarray(v) if str(k) == "vector" or not isinstance(v, (str, bytes)) else v
                    for k, v in self.joint_action.items()
                }
            else:
                episode["joint_action"] = np.asarray(self.joint_action)
        if self.object_pos is not None:
            if isinstance(self.object_pos, dict):
                episode["object_pos"] = {
                    str(k): np.asarray(v) if not isinstance(v, (str, bytes)) else v
                    for k, v in self.object_pos.items()
                }
            else:
                episode["object_pos"] = np.asarray(self.object_pos)

        meta = self.build_meta()
        if meta:
            episode["_dynamicaug_meta"] = meta
        return episode


@dataclass(frozen=True)
class TaskAdapterConfig:
    """Explicit task-layer configuration consumed by adapters."""

    ee_xyz_slice: slice
    use_linear_interpolation: bool = False
    point_cloud_target_count: int = 2048
    pointcloud_output_contract: str = 'canonical_observation'
    pointcloud_canonical_sampling_mode: str = 'camera_position'
    pointcloud_canonical_insufficient_policy: str = 'report'


@dataclass(frozen=True)
class TaskAdapterOps:
    """Explicit task-layer operations that adapters are allowed to call."""

    pcd_divide: Callable[..., Any]
    pcd_translate: Callable[..., Any]
    split_left_static_points: Optional[Callable[..., Any]] = None
    resample_pcd: Optional[Callable[..., Any]] = None


ROUTE1_POINTCLOUD_OUTPUT_CONTRACT = 'canonical_observation'
ROUTE2_POINTCLOUD_OUTPUT_CONTRACT = 'geometry_state_camera_observation'
DEBUG_POINTCLOUD_OUTPUT_CONTRACT = 'debug_fuller_pointcloud'
SUPPORTED_POINTCLOUD_OUTPUT_CONTRACTS = frozenset({
    ROUTE1_POINTCLOUD_OUTPUT_CONTRACT,
    ROUTE2_POINTCLOUD_OUTPUT_CONTRACT,
    DEBUG_POINTCLOUD_OUTPUT_CONTRACT,
})


def normalize_pointcloud_output_contract(value: Any) -> str:
    contract = str(value or ROUTE1_POINTCLOUD_OUTPUT_CONTRACT).strip().lower()
    if contract not in SUPPORTED_POINTCLOUD_OUTPUT_CONTRACTS:
        raise ValueError(f'Unsupported pointcloud_output_contract: {contract}')
    return contract


def build_task_adapter_config(ctx) -> TaskAdapterConfig:
    """Build the explicit task-layer config view from the legacy DynamicAug runtime."""
    return TaskAdapterConfig(
        ee_xyz_slice=ctx._ee_xyz_slice(),
        use_linear_interpolation=bool(getattr(ctx, 'use_linear_interpolation', False)),
        point_cloud_target_count=int(getattr(ctx, '_pcd_num', 2048) or 2048),
        pointcloud_output_contract=normalize_pointcloud_output_contract(getattr(ctx, 'pointcloud_output_contract', ROUTE1_POINTCLOUD_OUTPUT_CONTRACT)),
        pointcloud_canonical_sampling_mode=str(getattr(ctx, 'pointcloud_canonical_sampling_mode', 'camera_position') or 'camera_position').strip().lower(),
        pointcloud_canonical_insufficient_policy=str(getattr(ctx, 'pointcloud_canonical_insufficient_policy', 'report') or 'report').strip().lower(),
    )


def build_task_adapter_ops(ctx) -> TaskAdapterOps:
    """Build the explicit task-layer operation surface from the legacy runtime."""
    return TaskAdapterOps(
        pcd_divide=ctx.pcd_divide,
        pcd_translate=ctx.pcd_translate,
        split_left_static_points=getattr(ctx, '_split_left_static_points', None),
        resample_pcd=getattr(ctx, '_resample_pcd', None),
    )


class BaseTaskAdapter(ABC):
    """Explicit base class for DynamicAug task adapters.

    A concrete task adapter must implement these task-layer hooks:

    1. `task_name`: identify the adapter/task family.
    2. `build_source_parsing_config()`: declare parser-side config.
    3. `build_source_parsing_ops()`: declare parser-side operations.
    4. `parse_source_demo(demo_idx)`: package one source demo into structured task input.
    5. `build_episode_draft(...)`: turn parsed source + task params into one generated draft.

    `validate_episode(...)` stays optional and defaults to a no-op report.
    """

    def __init__(self, ctx, *, config: Optional[TaskAdapterConfig] = None, ops: Optional[TaskAdapterOps] = None):
        self.ctx = ctx
        self.config = config if config is not None else build_task_adapter_config(ctx)
        self.ops = ops if ops is not None else build_task_adapter_ops(ctx)
        self._task_runner: task_entity.TaskAdapterRunner | None = None

    @property
    @abstractmethod
    def task_name(self) -> str:
        """Human-readable task adapter name."""

    def build_task_entity(self) -> task_entity.BaseTaskEntity:
        """默认把当前 adapter 包成最薄的 TaskEntity。

        子类后续可覆盖该入口，逐步显式提供 objects / robots / cameras / stage specs，
        而不用一次性改动旧 build_episode_draft 主链。
        """
        return task_entity.TaskAdapterBackedTaskEntity.from_adapter(self)

    @property
    def task_runner(self) -> task_entity.TaskAdapterRunner:
        if self._task_runner is None:
            self._task_runner = task_entity.TaskAdapterRunner(
                adapter=self,
                task_entity=self.build_task_entity(),
            )
        return self._task_runner

    @abstractmethod
    def build_source_parsing_config(self) -> source_parsing.SourceParsingConfig:
        """Declare parser-side configuration for this task adapter."""

    @abstractmethod
    def build_source_parsing_ops(self) -> source_parsing.SourceParsingOps:
        """Declare parser-side operations for this task adapter."""

    @abstractmethod
    def parse_source_demo(self, demo_idx: int):
        """Parse one source demo into a structured intermediate object."""

    @abstractmethod
    def build_episode_draft(self, parsed_source, *args, **kwargs) -> EpisodeDraft:
        """Build one generated episode draft from parsed source context."""

    def validate_episode(self, episode_draft: EpisodeDraft) -> ValidationReport:
        """Default no-op validation hook; concrete adapters may extend it."""
        return ValidationReport(passed=True, reason="not_run")