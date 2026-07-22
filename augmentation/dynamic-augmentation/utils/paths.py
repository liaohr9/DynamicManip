"""Shared DynamicAug path resolution helpers.

Rules:
1. Prefer explicit CLI/config path.
2. Else prefer environment variables.
3. Else fall back to repository-relative defaults.

This module intentionally avoids task semantics. It only resolves where DynamicAug
should read/write its own data roots and common subdirectories.
"""

from __future__ import annotations

import os
from pathlib import Path


def repo_root_from_path(path: str | os.PathLike[str]) -> Path:
    """Resolve DynamicAug repository root from a file or directory path."""
    candidate = Path(path).resolve()
    if candidate.is_file():
        candidate = candidate.parent

    for current in (candidate, *candidate.parents):
        if (current / "dynamic-augmentation").is_dir() and (current / "scripts_sh").is_dir():
            return current
    raise FileNotFoundError(f"无法从路径推断 DynamicAug 仓库根目录: {path}")


def repo_root_from_file(file_path: str | os.PathLike[str]) -> Path:
    return repo_root_from_path(Path(file_path).resolve())


def default_data_root(repo_root: str | os.PathLike[str] | None = None) -> Path:
    root = Path(repo_root).resolve() if repo_root is not None else repo_root_from_file(__file__)
    return root / "data"


def resolve_data_root(
    explicit: str | os.PathLike[str] | None = None,
    *,
    repo_root: str | os.PathLike[str] | None = None,
) -> Path:
    """Resolve DynamicAug data root with explicit > env > repo-relative priority."""
    if explicit is not None and str(explicit).strip():
        return Path(explicit).expanduser().resolve()

    env_value = os.getenv("DYNAMICAUG_DATA_ROOT", "").strip()
    if not env_value:
        env_value = os.getenv("DEMOGEN_DATA_ROOT", "").strip()
    if env_value:
        return Path(env_value).expanduser().resolve()

    return default_data_root(repo_root=repo_root)


def resolve_under_data(*parts: str, data_root: str | os.PathLike[str] | None = None) -> Path:
    root = resolve_data_root(data_root)
    return root.joinpath(*parts)


def generated_root(data_root: str | os.PathLike[str] | None = None) -> Path:
    return resolve_under_data("datasets", "generated", data_root=data_root)


def sam_mask_root(data_root: str | os.PathLike[str] | None = None) -> Path:
    return resolve_under_data("sam_mask", data_root=data_root)


def hydra_runs_root(data_root: str | os.PathLike[str] | None = None) -> Path:
    return resolve_under_data("hydra_runs", data_root=data_root)


__all__ = [
    "repo_root_from_file",
    "repo_root_from_path",
    "default_data_root",
    "resolve_data_root",
    "resolve_under_data",
    "generated_root",
    "sam_mask_root",
    "hydra_runs_root",
]
