"""Task contract compatibility exports."""

from utils.demo._base_task import BaseTaskAdapter
from utils.demo.task_adapter import TaskAdapter, EpisodeDraft, ValidationReport
from utils.demo.task_spec import TaskSpec, TaskSpecIssue, TaskSpecValidationReport, load_task_spec, summarize_task_spec, validate_task_spec

__all__ = [
    "BaseTaskAdapter",
    "TaskAdapter",
    "EpisodeDraft",
    "ValidationReport",
    "TaskSpec",
    "TaskSpecIssue",
    "TaskSpecValidationReport",
    "load_task_spec",
    "summarize_task_spec",
    "validate_task_spec",
]
