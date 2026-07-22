"""Common acceptance validation gate for generated DynamicAug artifacts.

The gate is intentionally read-only. It inspects generated HDF5 episodes and
optional visualization artifacts, then returns a structured report that presets
or future manifests can consume. It must not patch HDF5 files or encode
任务专属语义；BB/PMOP/CFOB/BBHD 的业务检查后续应作为独立 policy 接入。
"""

from __future__ import annotations

from dataclasses import dataclass, field
import argparse
import json
import re
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

META_GROUP_NAME = "_dynamicaug_meta"
LEGACY_META_GROUP_NAME = "_demogen_meta"
META_GROUP_CANDIDATES = (META_GROUP_NAME, LEGACY_META_GROUP_NAME)


POINTCLOUD_DATASET_CANDIDATES = ("pointcloud", "point_cloud")


@dataclass(frozen=True)
class ValidationGateIssue:
    check: str
    path: str
    message: str
    severity: str = "error"
    details: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "check": self.check,
            "path": self.path,
            "message": self.message,
            "severity": self.severity,
            "details": dict(self.details),
        }

    def format(self) -> str:
        location = f" {self.path}" if self.path else ""
        return f"[{self.severity}] {self.check}{location}: {self.message}"


@dataclass(frozen=True)
class ValidationGateConfig:
    require_meta: bool = True
    require_joint_action: bool = True
    require_object_pos: bool = True
    require_observation: bool = False
    require_joint_action_vector: bool = True
    route2_fallback_allowed: bool | None = None
    min_frame_count: int = 1
    min_point_count: int = 1
    min_point_dims: int = 3
    allow_nan_padding: bool = True
    max_sample_frames: int = 5


@dataclass(frozen=True)
class ValidationGateReport:
    artifact_path: str
    artifact_type: str
    issues: tuple[ValidationGateIssue, ...] = ()
    metrics: Mapping[str, Any] = field(default_factory=dict)
    meta: Mapping[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return not any(issue.severity == "error" for issue in self.issues)

    def errors(self) -> list[ValidationGateIssue]:
        return [issue for issue in self.issues if issue.severity == "error"]

    def warnings(self) -> list[ValidationGateIssue]:
        return [issue for issue in self.issues if issue.severity == "warning"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "artifact_path": self.artifact_path,
            "artifact_type": self.artifact_type,
            "passed": self.passed,
            "issues": [issue.to_dict() for issue in self.issues],
            "metrics": dict(self.metrics),
            "meta": dict(self.meta),
        }

    def format(self) -> str:
        if not self.issues:
            return f"Validation gate passed: {self.artifact_path}"
        return "\n".join(issue.format() for issue in self.issues)


@dataclass(frozen=True)
class AcceptanceManifest:
    reports: tuple[ValidationGateReport, ...]
    manual_review_checklist: tuple[str, ...] = ()

    @property
    def passed(self) -> bool:
        return all(report.passed for report in self.reports)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "reports": [report.to_dict() for report in self.reports],
            "manual_review_checklist": list(self.manual_review_checklist),
        }

    def format(self) -> str:
        if not self.reports:
            return "Acceptance manifest is empty."
        rows = [f"Acceptance manifest passed={self.passed}"]
        rows.extend(report.format() for report in self.reports)
        return "\n".join(rows)


def validate_episode_file(
    episode_path: str | Path,
    *,
    config: ValidationGateConfig | None = None,
    viz_artifact_paths: Sequence[str | Path] | None = None,
) -> ValidationGateReport:
    """Validate one generated episode HDF5 without modifying it."""
    cfg = config or ValidationGateConfig()
    path = Path(episode_path)
    issues: list[ValidationGateIssue] = []
    metrics: dict[str, Any] = {"episode_path": str(path)}
    meta: dict[str, Any] = {}

    if not path.is_file():
        issues.append(ValidationGateIssue("file_exists", str(path), "episode file does not exist"))
        return ValidationGateReport(str(path), "episode_hdf5", tuple(issues), metrics, meta)

    try:
        import h5py
    except Exception as exc:  # pragma: no cover - depends on runtime env
        issues.append(ValidationGateIssue("import", "h5py", f"h5py is required: {exc}"))
        return ValidationGateReport(str(path), "episode_hdf5", tuple(issues), metrics, meta)

    try:
        with h5py.File(path, "r") as f:
            root_keys = sorted(str(key) for key in f.keys())
            metrics["root_keys"] = root_keys
            _check_root_keys(issues, f, cfg)

            frame_count = _check_endpose(issues, metrics, f, cfg)
            pointcloud_frame_count = _check_pointcloud(issues, metrics, f, cfg)
            _check_frame_count_consistency(issues, "pointcloud", pointcloud_frame_count, frame_count)
            _check_joint_action(issues, metrics, f, cfg, frame_count)
            _check_object_pos(issues, metrics, f, cfg, frame_count)
            _check_observation(issues, metrics, f, cfg, frame_count)

            meta = _load_meta(f, issues, cfg)
            metrics["meta_present"] = bool(meta)
            fallback_status = extract_route2_fallback_status(meta)
            metrics["route2_fallback_detected"] = bool(fallback_status["detected"])
            metrics["route2_fallback_fields"] = fallback_status["fields"]
            if cfg.route2_fallback_allowed is False and fallback_status["detected"]:
                issues.append(
                    ValidationGateIssue(
                        "route2_fallback_policy",
                        META_GROUP_NAME,
                        "route2 fallback was detected but policy forbids fallback",
                        details={"fields": fallback_status["fields"]},
                    )
                )
    except Exception as exc:
        issues.append(ValidationGateIssue("hdf5_read", str(path), f"failed to read episode: {type(exc).__name__}: {exc}"))

    _check_viz_artifacts(issues, metrics, viz_artifact_paths or ())
    return ValidationGateReport(str(path), "episode_hdf5", tuple(issues), metrics, meta)


def validate_dataset_dir(
    dataset_dir: str | Path,
    *,
    config: ValidationGateConfig | None = None,
    latest_n: int | None = None,
    viz_artifact_paths: Sequence[str | Path] | None = None,
) -> AcceptanceManifest:
    """Validate episode*.hdf5 files under one generated dataset directory."""
    root = Path(dataset_dir)
    reports: list[ValidationGateReport] = []
    if not root.is_dir():
        reports.append(
            ValidationGateReport(
                str(root),
                "dataset_dir",
                (ValidationGateIssue("dataset_dir_exists", str(root), "dataset directory does not exist"),),
                {"dataset_dir": str(root)},
                {},
            )
        )
        return build_acceptance_manifest(reports)

    episode_paths = sorted(root.glob("episode*.hdf5"), key=_episode_sort_key)
    if latest_n is not None and int(latest_n) > 0:
        episode_paths = episode_paths[-int(latest_n):]
    if not episode_paths:
        reports.append(
            ValidationGateReport(
                str(root),
                "dataset_dir",
                (ValidationGateIssue("episode_files", str(root), "no episode*.hdf5 files found"),),
                {"dataset_dir": str(root)},
                {},
            )
        )
        return build_acceptance_manifest(reports)

    for idx, episode_path in enumerate(episode_paths):
        per_episode_viz = viz_artifact_paths if idx == len(episode_paths) - 1 else None
        reports.append(validate_episode_file(episode_path, config=config, viz_artifact_paths=per_episode_viz))
    return build_acceptance_manifest(reports)


def build_acceptance_manifest(
    reports: Iterable[ValidationGateReport],
    *,
    manual_review_checklist: Sequence[str] | None = None,
) -> AcceptanceManifest:
    return AcceptanceManifest(
        reports=tuple(reports),
        manual_review_checklist=tuple(str(item) for item in (manual_review_checklist or ())),
    )


def extract_route2_fallback_status(meta: Mapping[str, Any] | None) -> dict[str, Any]:
    fields: list[dict[str, Any]] = []
    detected = False

    def visit(value: Any, path: str) -> None:
        nonlocal detected
        if isinstance(value, Mapping):
            for key, child in value.items():
                key_text = str(key)
                child_path = f"{path}.{key_text}" if path else key_text
                lower_key = key_text.lower()
                if "fallback" in lower_key:
                    child_detected = _fallback_value_detected(child)
                    fields.append({"path": child_path, "value": _json_ready(child), "detected": child_detected})
                    detected = detected or child_detected
                visit(child, child_path)
        elif isinstance(value, list):
            for idx, child in enumerate(value):
                visit(child, f"{path}[{idx}]")

    visit(meta or {}, "")
    return {"detected": bool(detected), "fields": fields}


def _check_root_keys(issues: list[ValidationGateIssue], h5_obj: Any, cfg: ValidationGateConfig) -> None:
    for key in ("endpose",):
        if key not in h5_obj:
            issues.append(ValidationGateIssue("root_keys", key, "required root dataset is missing"))
    if not any(name in h5_obj for name in POINTCLOUD_DATASET_CANDIDATES):
        issues.append(ValidationGateIssue("root_keys", "pointcloud", "required pointcloud dataset is missing"))
    if cfg.require_joint_action and "joint_action" not in h5_obj:
        issues.append(ValidationGateIssue("root_keys", "joint_action", "required joint_action group is missing"))
    if cfg.require_object_pos and "object_pos" not in h5_obj:
        issues.append(ValidationGateIssue("root_keys", "object_pos", "required object_pos group is missing"))
    if cfg.require_observation and "observation" not in h5_obj:
        issues.append(ValidationGateIssue("root_keys", "observation", "required observation group is missing"))
    if cfg.require_meta and not any(name in h5_obj for name in META_GROUP_CANDIDATES):
        issues.append(ValidationGateIssue("root_keys", META_GROUP_NAME, "required metadata group is missing"))
    if LEGACY_META_GROUP_NAME in h5_obj and META_GROUP_NAME not in h5_obj:
        issues.append(ValidationGateIssue("metadata", LEGACY_META_GROUP_NAME, "legacy metadata group is used", severity="warning"))


def _check_endpose(issues: list[ValidationGateIssue], metrics: dict[str, Any], h5_obj: Any, cfg: ValidationGateConfig) -> int | None:
    if "endpose" not in h5_obj:
        return None
    ds = h5_obj["endpose"]
    shape = tuple(int(v) for v in ds.shape)
    metrics["endpose_shape"] = shape
    metrics["endpose_dtype"] = str(ds.dtype)
    if len(shape) != 2:
        issues.append(ValidationGateIssue("endpose_shape", "endpose", f"endpose must be 2D, got {shape}"))
        return None
    if shape[0] < int(cfg.min_frame_count):
        issues.append(ValidationGateIssue("endpose_shape", "endpose", f"frame count is too small: {shape[0]}"))
    if shape[1] < 3:
        issues.append(ValidationGateIssue("endpose_shape", "endpose", f"endpose dim must be >=3, got {shape[1]}"))
    if not np.issubdtype(ds.dtype, np.number):
        issues.append(ValidationGateIssue("endpose_dtype", "endpose", f"endpose dtype must be numeric, got {ds.dtype}"))
    return int(shape[0])


def _check_pointcloud(issues: list[ValidationGateIssue], metrics: dict[str, Any], h5_obj: Any, cfg: ValidationGateConfig) -> int | None:
    dataset_name = next((name for name in POINTCLOUD_DATASET_CANDIDATES if name in h5_obj), None)
    if dataset_name is None:
        return None
    if dataset_name != "pointcloud":
        issues.append(ValidationGateIssue("pointcloud_name", dataset_name, "legacy pointcloud dataset name is used", severity="warning"))
    ds = h5_obj[dataset_name]
    shape = tuple(int(v) for v in ds.shape)
    metrics["pointcloud_dataset"] = dataset_name
    metrics["pointcloud_shape"] = shape
    metrics["pointcloud_dtype"] = str(ds.dtype)
    if len(shape) != 3:
        issues.append(ValidationGateIssue("pointcloud_shape", dataset_name, f"pointcloud must be 3D (T,N,D), got {shape}"))
        return None
    if shape[0] < int(cfg.min_frame_count):
        issues.append(ValidationGateIssue("pointcloud_shape", dataset_name, f"frame count is too small: {shape[0]}"))
    if shape[1] < int(cfg.min_point_count):
        issues.append(ValidationGateIssue("pointcloud_shape", dataset_name, f"point count is too small: {shape[1]}"))
    if shape[2] < int(cfg.min_point_dims):
        issues.append(ValidationGateIssue("pointcloud_shape", dataset_name, f"point dim is too small: {shape[2]}"))
    if not np.issubdtype(ds.dtype, np.number):
        issues.append(ValidationGateIssue("pointcloud_dtype", dataset_name, f"pointcloud dtype must be numeric, got {ds.dtype}"))
    _check_pointcloud_sample(issues, metrics, ds, dataset_name, cfg)
    return int(shape[0])


def _check_pointcloud_sample(
    issues: list[ValidationGateIssue],
    metrics: dict[str, Any],
    ds: Any,
    dataset_name: str,
    cfg: ValidationGateConfig,
) -> None:
    if len(ds.shape) != 3 or int(ds.shape[0]) <= 0 or int(ds.shape[2]) < 3:
        return
    valid_counts: list[int] = []
    nonfinite_counts: list[int] = []
    for frame_idx in _sample_frame_indices(int(ds.shape[0]), int(cfg.max_sample_frames)):
        frame = np.asarray(ds[frame_idx])
        xyz = frame[:, :3]
        finite_xyz = np.isfinite(xyz).all(axis=1)
        valid_count = int(finite_xyz.sum())
        nonfinite_count = int((~np.isfinite(frame)).sum())
        valid_counts.append(valid_count)
        nonfinite_counts.append(nonfinite_count)
        if valid_count < int(cfg.min_point_count):
            issues.append(
                ValidationGateIssue(
                    "pointcloud_valid_points",
                    f"{dataset_name}[{frame_idx}]",
                    f"valid xyz point count is too small: {valid_count}",
                )
            )
        if nonfinite_count > 0 and not cfg.allow_nan_padding:
            issues.append(
                ValidationGateIssue(
                    "pointcloud_finite",
                    f"{dataset_name}[{frame_idx}]",
                    f"non-finite values are not allowed: {nonfinite_count}",
                )
            )
    if valid_counts:
        metrics["pointcloud_sample_valid_points_min"] = int(min(valid_counts))
        metrics["pointcloud_sample_valid_points_max"] = int(max(valid_counts))
        metrics["pointcloud_sample_nonfinite_values_max"] = int(max(nonfinite_counts))


def _check_joint_action(
    issues: list[ValidationGateIssue],
    metrics: dict[str, Any],
    h5_obj: Any,
    cfg: ValidationGateConfig,
    frame_count: int | None,
) -> None:
    if "joint_action" not in h5_obj:
        return
    group = h5_obj["joint_action"]
    if cfg.require_joint_action_vector and "vector" not in group:
        issues.append(ValidationGateIssue("joint_action", "joint_action/vector", "required joint_action vector is missing"))
        return
    if "vector" not in group:
        return
    ds = group["vector"]
    shape = tuple(int(v) for v in ds.shape)
    metrics["joint_action_vector_shape"] = shape
    metrics["joint_action_vector_dtype"] = str(ds.dtype)
    if len(shape) != 2:
        issues.append(ValidationGateIssue("joint_action_shape", "joint_action/vector", f"joint_action vector must be 2D, got {shape}"))
    if not np.issubdtype(ds.dtype, np.number):
        issues.append(ValidationGateIssue("joint_action_dtype", "joint_action/vector", f"joint_action vector dtype must be numeric, got {ds.dtype}"))
    _check_frame_count_consistency(issues, "joint_action/vector", int(shape[0]) if shape else None, frame_count)


def _check_object_pos(
    issues: list[ValidationGateIssue],
    metrics: dict[str, Any],
    h5_obj: Any,
    cfg: ValidationGateConfig,
    frame_count: int | None,
) -> None:
    if "object_pos" not in h5_obj:
        return
    group = h5_obj["object_pos"]
    object_keys = sorted(str(key) for key in group.keys())
    metrics["object_pos_keys"] = object_keys
    if cfg.require_object_pos and not object_keys:
        issues.append(ValidationGateIssue("object_pos", "object_pos", "object_pos group is empty"))
    for key in object_keys:
        item = group[key]
        if not hasattr(item, "shape"):
            continue
        shape = tuple(int(v) for v in item.shape)
        if len(shape) < 1:
            issues.append(ValidationGateIssue("object_pos_shape", f"object_pos/{key}", f"object_pos dataset must have frame dimension, got {shape}"))
            continue
        _check_frame_count_consistency(issues, f"object_pos/{key}", int(shape[0]), frame_count)


def _check_observation(
    issues: list[ValidationGateIssue],
    metrics: dict[str, Any],
    h5_obj: Any,
    cfg: ValidationGateConfig,
    frame_count: int | None,
) -> None:
    if "observation" not in h5_obj:
        return
    group = h5_obj["observation"]
    camera_names = sorted(str(key) for key in group.keys())
    metrics["observation_camera_names"] = camera_names
    for camera_name in camera_names:
        cam_group = group[camera_name]
        if "rgb" in cam_group and hasattr(cam_group["rgb"], "shape"):
            rgb_shape = tuple(int(v) for v in cam_group["rgb"].shape)
            if rgb_shape:
                _check_frame_count_consistency(issues, f"observation/{camera_name}/rgb", int(rgb_shape[0]), frame_count, severity="warning")


def _load_meta(h5_obj: Any, issues: list[ValidationGateIssue], cfg: ValidationGateConfig) -> dict[str, Any]:
    for name in META_GROUP_CANDIDATES:
        if name not in h5_obj:
            continue
        group = h5_obj[name]
        raw_json = group.attrs.get("json", "")
        if isinstance(raw_json, bytes):
            raw_json = raw_json.decode("utf-8")
        if not raw_json:
            if cfg.require_meta:
                issues.append(ValidationGateIssue("metadata", name, "metadata json attribute is missing"))
            return {}
        try:
            loaded = json.loads(str(raw_json))
        except Exception as exc:
            issues.append(ValidationGateIssue("metadata", name, f"metadata json is invalid: {exc}"))
            return {}
        if not isinstance(loaded, dict):
            issues.append(ValidationGateIssue("metadata", name, "metadata json must decode to a mapping"))
            return {}
        return loaded
    return {}


def _check_viz_artifacts(
    issues: list[ValidationGateIssue],
    metrics: dict[str, Any],
    viz_artifact_paths: Sequence[str | Path],
) -> None:
    artifact_rows = []
    for raw_path in viz_artifact_paths:
        path = Path(raw_path)
        exists = path.exists()
        size = path.stat().st_size if path.is_file() else None
        artifact_rows.append({"path": str(path), "exists": bool(exists), "size_bytes": size})
        if not exists:
            issues.append(ValidationGateIssue("viz_artifact", str(path), "viz artifact does not exist"))
        elif path.is_file() and size == 0:
            issues.append(ValidationGateIssue("viz_artifact", str(path), "viz artifact is empty"))
    if artifact_rows:
        metrics["viz_artifacts"] = artifact_rows


def _check_frame_count_consistency(
    issues: list[ValidationGateIssue],
    name: str,
    actual: int | None,
    expected: int | None,
    *,
    severity: str = "error",
) -> None:
    if actual is None or expected is None:
        return
    if int(actual) != int(expected):
        issues.append(
            ValidationGateIssue(
                "frame_count_consistency",
                name,
                f"frame count mismatch: got {actual}, expected {expected}",
                severity=severity,
            )
        )


def _sample_frame_indices(frame_count: int, max_frames: int) -> list[int]:
    if frame_count <= 0:
        return []
    max_frames = max(1, int(max_frames))
    if frame_count <= max_frames:
        return list(range(frame_count))
    raw = np.linspace(0, frame_count - 1, num=max_frames)
    return sorted({int(round(v)) for v in raw})


def _fallback_value_detected(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, Mapping):
        return any(_fallback_value_detected(child) for child in value.values())
    if isinstance(value, (list, tuple, set)):
        return any(_fallback_value_detected(child) for child in value) or len(value) > 0
    if value is None:
        return False
    if isinstance(value, str):
        text = value.strip().lower()
        return text not in {"", "none", "false", "0", "no", "not_used"}
    if isinstance(value, (int, float, np.integer, np.floating)):
        return bool(value)
    return False


def _json_ready(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_ready(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(child) for child in value]
    if isinstance(value, np.ndarray):
        return _json_ready(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def _episode_sort_key(path: Path) -> tuple[int, str]:
    match = re.search(r"episode_?(\d+)\.hdf5$", path.name)
    if match:
        return int(match.group(1)), path.name
    return 0, path.name


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run read-only DynamicAug validation gate checks.")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--episode", help="Generated episode HDF5 path.")
    target.add_argument("--dataset-dir", help="Generated dataset directory containing episode*.hdf5 files.")
    parser.add_argument("--latest-n", type=int, default=None, help="Only validate the latest N episodes in --dataset-dir.")
    parser.add_argument("--viz-artifact", action="append", default=[], help="Optional visualization artifact path to check. Can be repeated.")
    parser.add_argument("--route2-fallback-allowed", choices=("true", "false", "unset"), default="unset")
    parser.add_argument("--no-require-meta", action="store_true", help="Do not fail when _dynamicaug_meta is missing.")
    parser.add_argument("--no-require-joint-action", action="store_true", help="Do not require joint_action/vector.")
    parser.add_argument("--no-require-object-pos", action="store_true", help="Do not require object_pos.")
    parser.add_argument("--require-observation", action="store_true", help="Require observation group.")
    parser.add_argument("--min-point-count", type=int, default=1)
    parser.add_argument("--min-frame-count", type=int, default=1)
    parser.add_argument("--json", action="store_true", help="Print JSON report instead of a text summary.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    route2_policy = None
    if args.route2_fallback_allowed == "true":
        route2_policy = True
    elif args.route2_fallback_allowed == "false":
        route2_policy = False

    config = ValidationGateConfig(
        require_meta=not bool(args.no_require_meta),
        require_joint_action=not bool(args.no_require_joint_action),
        require_object_pos=not bool(args.no_require_object_pos),
        require_observation=bool(args.require_observation),
        route2_fallback_allowed=route2_policy,
        min_point_count=int(args.min_point_count),
        min_frame_count=int(args.min_frame_count),
    )
    if args.episode:
        report = validate_episode_file(args.episode, config=config, viz_artifact_paths=args.viz_artifact)
        payload = report.to_dict()
        passed = report.passed
        text = report.format()
    else:
        manifest = validate_dataset_dir(
            args.dataset_dir,
            config=config,
            latest_n=args.latest_n,
            viz_artifact_paths=args.viz_artifact,
        )
        payload = manifest.to_dict()
        passed = manifest.passed
        text = manifest.format()

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2))
    else:
        print(text)
    return 0 if passed else 1


__all__ = [
    "AcceptanceManifest",
    "POINTCLOUD_DATASET_CANDIDATES",
    "ValidationGateConfig",
    "ValidationGateIssue",
    "ValidationGateReport",
    "build_acceptance_manifest",
    "extract_route2_fallback_status",
    "main",
    "validate_dataset_dir",
    "validate_episode_file",
]
