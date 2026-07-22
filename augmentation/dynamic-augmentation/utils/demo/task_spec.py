"""Read-only TaskSpec schema utilities for the DynamicAug v2 task front door.

This module intentionally stops at load/validate/summary. It does not compile a
spec into route2 requests, does not replace Hydra configs, and does not drive
episode generation. That keeps the public v2 contract useful before collaborator
mainline code is merged, without changing existing task call shapes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml


TASK_SPEC_REQUIRED_SECTIONS = (
    "task",
    "source",
    "robot",
    "roles",
    "stages",
    "observation",
    "validation",
    "preset",
)

TASK_SPEC_OPTIONAL_SECTIONS = (
    "expert",
    "metadata",
)

# v2 docs initially showed task identity as top-level fields. Keep that read-only
# shape accepted while the canonical nested `task:` section stabilizes.
TASK_SPEC_TOP_LEVEL_IDENTITY_KEYS = frozenset(("task_name", "display_name", "version", "entrypoint"))

_TASK_ALLOWED_KEYS = frozenset(("name", "task_name", "entrypoint", "display_name", "version"))
_SOURCE_ALLOWED_KEYS = frozenset(("path", "source_path", "name", "camera", "mask_root", "mask_idx"))
_ROBOT_ALLOWED_KEYS = frozenset(("embodiment", "active_arm", "control", "profile"))
_OBSERVATION_ALLOWED_KEYS = frozenset(("pointcloud_contract", "camera", "target_count", "crop", "robot_geometry", "route2"))
_VALIDATION_ALLOWED_KEYS = frozenset(("level", "policies", "checks", "route2_fallback_allowed", "manual_review"))
_PRESET_ALLOWED_KEYS = frozenset(("name", "output_name", "stages", "n_gen", "batch_size", "gpu", "paths"))

_ALLOWED_KEYS_BY_SECTION = {
    "task": _TASK_ALLOWED_KEYS,
    "source": _SOURCE_ALLOWED_KEYS,
    "robot": _ROBOT_ALLOWED_KEYS,
    "observation": _OBSERVATION_ALLOWED_KEYS,
    "validation": _VALIDATION_ALLOWED_KEYS,
    "preset": _PRESET_ALLOWED_KEYS,
}

_BUILTIN_STAGE_RECIPES = frozenset(
    (
        "grasp_follow_interact_recover",
        "loop_follow_interact_recover",
        "projectile_release_catch_hold",
        "replay_window",
        "place_moving_object",
        "single_interact",
    )
)

_SUPPORTED_POINTCLOUD_CONTRACTS = frozenset(
    (
        "canonical_observation",
        "geometry_state_camera_observation",
        "debug_fuller_pointcloud",
    )
)

_ROLE_IDENTITY_MODELS = frozenset(("separate", "shared", "pool"))


@dataclass(frozen=True)
class TaskSpecIssue:
    section: str
    field: str
    message: str
    severity: str = "error"

    def to_dict(self) -> dict[str, Any]:
        return {
            "section": self.section,
            "field": self.field,
            "message": self.message,
            "severity": self.severity,
        }

    def format(self) -> str:
        location = self.section
        if self.field:
            location = f"{location}.{self.field}"
        return f"[{self.severity}] {location}: {self.message}"


@dataclass(frozen=True)
class TaskSpecValidationReport:
    issues: tuple[TaskSpecIssue, ...] = ()

    @property
    def passed(self) -> bool:
        return not any(issue.severity == "error" for issue in self.issues)

    def errors(self) -> list[TaskSpecIssue]:
        return [issue for issue in self.issues if issue.severity == "error"]

    def warnings(self) -> list[TaskSpecIssue]:
        return [issue for issue in self.issues if issue.severity == "warning"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "issues": [issue.to_dict() for issue in self.issues],
        }

    def format(self) -> str:
        if not self.issues:
            return "TaskSpec validation passed."
        return "\n".join(issue.format() for issue in self.issues)


@dataclass(frozen=True)
class TaskSpec:
    raw: Mapping[str, Any]
    path: str | None = None
    validation: TaskSpecValidationReport = field(default_factory=TaskSpecValidationReport)

    @property
    def task_name(self) -> str:
        task = _section_mapping(self.raw, "task")
        return str(task.get("name") or task.get("task_name") or "").strip()

    @property
    def entrypoint(self) -> str:
        task = _section_mapping(self.raw, "task")
        return str(task.get("entrypoint") or self.task_name).strip()

    @property
    def stage_recipe(self) -> str:
        stages = _section_mapping(self.raw, "stages")
        return str(stages.get("recipe") or "").strip()

    @property
    def role_names(self) -> list[str]:
        roles = self.raw.get("roles", {})
        if isinstance(roles, Mapping):
            return [str(name) for name in roles.keys()]
        if isinstance(roles, Sequence) and not isinstance(roles, (str, bytes)):
            names = []
            for row in roles:
                if isinstance(row, Mapping):
                    names.append(str(row.get("role") or row.get("name") or "").strip())
            return [name for name in names if name]
        return []

    def summary(self) -> dict[str, Any]:
        observation = _section_mapping(self.raw, "observation")
        validation = _section_mapping(self.raw, "validation")
        preset = _section_mapping(self.raw, "preset")
        source = _section_mapping(self.raw, "source")
        return {
            "task_name": self.task_name,
            "entrypoint": self.entrypoint,
            "spec_path": self.path,
            "source": {
                "name": source.get("name"),
                "path": source.get("path") or source.get("source_path"),
                "camera": source.get("camera"),
            },
            "roles": self.role_names,
            "stage_recipe": self.stage_recipe,
            "observation": {
                "pointcloud_contract": observation.get("pointcloud_contract"),
                "camera": observation.get("camera"),
                "target_count": observation.get("target_count"),
            },
            "validation": {
                "level": validation.get("level"),
                "route2_fallback_allowed": validation.get("route2_fallback_allowed"),
            },
            "preset": {
                "name": preset.get("name"),
                "output_name": preset.get("output_name"),
                "stages": preset.get("stages"),
            },
            "validation_passed": self.validation.passed,
            "validation_issue_count": len(self.validation.issues),
        }

    def require_valid(self) -> "TaskSpec":
        if not self.validation.passed:
            raise ValueError(self.validation.format())
        return self


def load_task_spec(path: str | Path, *, validate: bool = True) -> TaskSpec:
    spec_path = Path(path)
    with spec_path.open("r", encoding="utf-8") as f:
        loaded = yaml.safe_load(f) or {}
    if not isinstance(loaded, Mapping):
        raise ValueError(f"TaskSpec root must be a mapping: {spec_path}")
    report = validate_task_spec(loaded) if validate else TaskSpecValidationReport()
    return TaskSpec(raw=dict(loaded), path=str(spec_path), validation=report)


def validate_task_spec(spec: Mapping[str, Any]) -> TaskSpecValidationReport:
    issues: list[TaskSpecIssue] = []

    for section in TASK_SPEC_REQUIRED_SECTIONS:
        if section not in spec:
            issues.append(TaskSpecIssue(section, "", "required section is missing"))

    for section, value in spec.items():
        if section in TASK_SPEC_REQUIRED_SECTIONS or section in TASK_SPEC_OPTIONAL_SECTIONS:
            continue
        if section in TASK_SPEC_TOP_LEVEL_IDENTITY_KEYS:
            continue
        issues.append(TaskSpecIssue(str(section), "", "unknown top-level section", severity="warning"))

    for section, allowed_keys in _ALLOWED_KEYS_BY_SECTION.items():
        value = spec.get(section)
        if value is None:
            continue
        if not isinstance(value, Mapping):
            issues.append(TaskSpecIssue(section, "", "section must be a mapping"))
            continue
        _append_unknown_key_warnings(issues, section, value, allowed_keys)

    _validate_task_section(issues, _section_mapping(spec, "task"))
    _validate_roles_section(issues, spec.get("roles"))
    _validate_stages_section(issues, _section_mapping(spec, "stages"))
    _validate_observation_section(issues, _section_mapping(spec, "observation"))
    _validate_preset_section(issues, _section_mapping(spec, "preset"))

    return TaskSpecValidationReport(issues=tuple(issues))


def summarize_task_spec(path_or_spec: str | Path | TaskSpec | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(path_or_spec, TaskSpec):
        return path_or_spec.summary()
    if isinstance(path_or_spec, (str, Path)):
        return load_task_spec(path_or_spec).summary()
    report = validate_task_spec(path_or_spec)
    return TaskSpec(raw=dict(path_or_spec), validation=report).summary()


def _section_mapping(spec: Mapping[str, Any], section: str) -> dict[str, Any]:
    value = spec.get(section, {})
    if isinstance(value, Mapping):
        return dict(value)
    if section == "task":
        return {key: spec[key] for key in TASK_SPEC_TOP_LEVEL_IDENTITY_KEYS if key in spec}
    return {}


def _append_unknown_key_warnings(
    issues: list[TaskSpecIssue],
    section: str,
    value: Mapping[str, Any],
    allowed_keys: frozenset[str],
) -> None:
    for key in value.keys():
        if str(key) not in allowed_keys:
            issues.append(TaskSpecIssue(section, str(key), "unknown field", severity="warning"))


def _validate_task_section(issues: list[TaskSpecIssue], task: Mapping[str, Any]) -> None:
    name = str(task.get("name") or task.get("task_name") or "").strip()
    if not name:
        issues.append(TaskSpecIssue("task", "name", "task name is required"))
    entrypoint = str(task.get("entrypoint") or name).strip()
    if not entrypoint:
        issues.append(TaskSpecIssue("task", "entrypoint", "task entrypoint is required"))


def _validate_roles_section(issues: list[TaskSpecIssue], roles: Any) -> None:
    if roles is None:
        return
    if not isinstance(roles, Mapping):
        issues.append(TaskSpecIssue("roles", "", "roles must be a mapping keyed by role name"))
        return
    if not roles:
        issues.append(TaskSpecIssue("roles", "", "at least one role is required"))
        return
    for role_name, role_spec in roles.items():
        role_key = str(role_name)
        if not role_key.strip():
            issues.append(TaskSpecIssue("roles", role_key, "role name must not be empty"))
        if not isinstance(role_spec, Mapping):
            issues.append(TaskSpecIssue("roles", role_key, "role spec must be a mapping"))
            continue
        identity_model = str(role_spec.get("identity_model") or role_spec.get("identity") or "").strip()
        if identity_model and identity_model not in _ROLE_IDENTITY_MODELS:
            issues.append(TaskSpecIssue("roles", f"{role_key}.identity_model", f"unsupported identity model: {identity_model}"))


def _validate_stages_section(issues: list[TaskSpecIssue], stages: Mapping[str, Any]) -> None:
    recipe = str(stages.get("recipe") or "").strip()
    if not recipe:
        issues.append(TaskSpecIssue("stages", "recipe", "stage recipe is required"))
    elif recipe not in _BUILTIN_STAGE_RECIPES:
        issues.append(TaskSpecIssue("stages", "recipe", f"unknown stage recipe: {recipe}", severity="warning"))


def _validate_observation_section(issues: list[TaskSpecIssue], observation: Mapping[str, Any]) -> None:
    contract = str(observation.get("pointcloud_contract") or "").strip()
    if not contract:
        issues.append(TaskSpecIssue("observation", "pointcloud_contract", "pointcloud contract is required"))
    elif contract not in _SUPPORTED_POINTCLOUD_CONTRACTS:
        issues.append(TaskSpecIssue("observation", "pointcloud_contract", f"unsupported pointcloud contract: {contract}"))
    target_count = observation.get("target_count")
    if target_count is not None:
        try:
            if int(target_count) <= 0:
                raise ValueError
        except Exception:
            issues.append(TaskSpecIssue("observation", "target_count", "target_count must be a positive integer"))


def _validate_preset_section(issues: list[TaskSpecIssue], preset: Mapping[str, Any]) -> None:
    stages = preset.get("stages")
    if stages is None:
        return
    if isinstance(stages, str):
        stage_values = [stages]
    elif isinstance(stages, Sequence):
        stage_values = [str(stage) for stage in stages]
    else:
        issues.append(TaskSpecIssue("preset", "stages", "stages must be a string or list of strings"))
        return
    unsupported = [stage for stage in stage_values if stage not in {"gen", "viz", "full", "extract", "mask", "wait_mask"}]
    if unsupported:
        issues.append(TaskSpecIssue("preset", "stages", f"unsupported preset stages: {unsupported}"))


__all__ = [
    "TASK_SPEC_REQUIRED_SECTIONS",
    "TASK_SPEC_TOP_LEVEL_IDENTITY_KEYS",
    "TaskSpec",
    "TaskSpecIssue",
    "TaskSpecValidationReport",
    "load_task_spec",
    "summarize_task_spec",
    "validate_task_spec",
]
