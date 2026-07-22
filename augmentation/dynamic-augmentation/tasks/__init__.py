"""Maintained task entrypoint for the public DynamicManip release.

The private development tree contains experimental task adapters and presets.
The public package intentionally exports only the whack-a-mole path used to
produce and validate the released stage-aware training workflow.
"""

from . import whack_a_mole
from .base import BaseTaskAdapter, EpisodeDraft, TaskAdapter, ValidationReport


def resolve_generate_demo_entrypoint(task_or_ctx):
    """Resolve the task-specific dynamic-augmentation entrypoint from neutral runtime state.

    Preference order:
    1. explicit named task entrypoint from runtime/config
    2. legacy fallback by task_n_object
    """
    if hasattr(task_or_ctx, 'task_n_object'):
        task_n_object = int(getattr(task_or_ctx, 'task_n_object'))
        task_entrypoint = str(getattr(task_or_ctx, 'task_entrypoint', '') or '').strip().lower()
    else:
        task_n_object = int(task_or_ctx)
        task_entrypoint = ''

    if task_entrypoint in whack_a_mole.MESH_MODULAR_TASK_ENTRYPOINTS:
        return whack_a_mole.whack_a_mole_modular_mesh_augment
    raise NotImplementedError(
        "The public DynamicAug subset supports only whack_a_mole_modular_mesh; "
        f"got entrypoint={task_entrypoint!r}, task_n_object={task_n_object}"
    )

__all__ = [
    "whack_a_mole",
    "resolve_generate_demo_entrypoint",
    "BaseTaskAdapter",
    "TaskAdapter",
    "EpisodeDraft",
    "ValidationReport",
]
