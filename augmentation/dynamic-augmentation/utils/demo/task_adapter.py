"""Compatibility exports for DynamicAug task-adapter abstractions.

The real task-layer contract now lives in `_base_task.py` so that the required
virtual hooks are explicit and easy to read from a single file.
"""

from ._base_task import (
    BaseTaskAdapter,
    DEBUG_POINTCLOUD_OUTPUT_CONTRACT,
    EpisodeDraft,
    ROUTE1_POINTCLOUD_OUTPUT_CONTRACT,
    ROUTE2_POINTCLOUD_OUTPUT_CONTRACT,
    SUPPORTED_POINTCLOUD_OUTPUT_CONTRACTS,
    TaskAdapterConfig,
    TaskAdapterOps,
    ValidationReport,
    build_task_adapter_config,
    build_task_adapter_ops,
    normalize_pointcloud_output_contract,
)
from .task_entity import BaseTaskEntity, TaskAdapterBackedTaskEntity, TaskAdapterRunner, TaskStageGraph, TaskStageSpec
from .task_spec import TaskSpec, TaskSpecIssue, TaskSpecValidationReport, load_task_spec, summarize_task_spec, validate_task_spec


TaskAdapter = BaseTaskAdapter

__all__ = [
    "BaseTaskAdapter",
    "TaskAdapter",
    "EpisodeDraft",
    "ValidationReport",
    "TaskAdapterConfig",
    "TaskAdapterOps",
    "BaseTaskEntity",
    "TaskStageGraph",
    "TaskStageSpec",
    "TaskAdapterBackedTaskEntity",
    "TaskAdapterRunner",
    "TaskSpec",
    "TaskSpecIssue",
    "TaskSpecValidationReport",
    "load_task_spec",
    "summarize_task_spec",
    "validate_task_spec",
    "ROUTE1_POINTCLOUD_OUTPUT_CONTRACT",
    "ROUTE2_POINTCLOUD_OUTPUT_CONTRACT",
    "DEBUG_POINTCLOUD_OUTPUT_CONTRACT",
    "SUPPORTED_POINTCLOUD_OUTPUT_CONTRACTS",
    "normalize_pointcloud_output_contract",
    "build_task_adapter_config",
    "build_task_adapter_ops",
]
