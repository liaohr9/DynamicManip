#!/usr/bin/env python3
"""Download restricted DynamicManip research resources into checkout paths."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tarfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Iterable


DEFAULT_REPO_ID = "liaohr9/DynamicManip-Resources"
# Replaced with the immutable Hub commit after the first complete upload.
DEFAULT_REVISION = "8e1c7fc29fe4a06394895d018434f3d255a27fbd"

PROCESSED_ARCHIVE = (
    "policy/Dynamic_Aware_DP3/data/mole_whacking-stage-200.zarr.tar"
)
PROCESSED_DIR = Path(
    "policy/Dynamic_Aware_DP3/data/mole_whacking-stage-200.zarr"
)
PROCESSED_MARKER = Path(
    "policy/Dynamic_Aware_DP3/data/.mole_whacking-stage-200.resource.json"
)


@dataclass(frozen=True)
class ResourceSpec:
    manifest: str
    patterns: tuple[str, ...]
    estimated_bytes: int


RESOURCE_SPECS = {
    "assets": ResourceSpec(
        manifest="manifests/assets.sha256",
        patterns=("assets/**",),
        estimated_bytes=1_254_970_126,
    ),
    "augmented": ResourceSpec(
        manifest="manifests/dynamic_augmented.sha256",
        patterns=("data/dynamic_augmented/**",),
        estimated_bytes=8_843_826_569,
    ),
    "processed": ResourceSpec(
        manifest="manifests/dp3_processed.sha256",
        patterns=(
            PROCESSED_ARCHIVE,
            "policy/Dynamic_Aware_DP3/data/mole_whacking-stage-200.split.json",
        ),
        estimated_bytes=2_378_097_926,
    ),
}

COMPONENT_GROUPS = {
    "training": ("augmented", "processed"),
    "all": ("assets", "augmented", "processed"),
}


@dataclass(frozen=True)
class ManifestEntry:
    sha256: str
    size: int
    path: str


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def validate_relative_path(value: str) -> str:
    candidate = PurePosixPath(value)
    if candidate.is_absolute() or not candidate.parts or ".." in candidate.parts:
        raise ValueError(f"Unsafe manifest path: {value!r}")
    return candidate.as_posix()


def parse_manifest(path: Path) -> list[ManifestEntry]:
    entries: list[ManifestEntry] = []
    for line_number, raw_line in enumerate(path.read_text().splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split("\t", 2)
        if len(fields) != 3:
            raise ValueError(f"Invalid manifest line {line_number}: {raw_line!r}")
        checksum, size_text, relative_path = fields
        if len(checksum) != 64 or any(c not in "0123456789abcdef" for c in checksum):
            raise ValueError(f"Invalid SHA-256 on manifest line {line_number}")
        size = int(size_text)
        if size < 0:
            raise ValueError(f"Invalid size on manifest line {line_number}")
        entries.append(
            ManifestEntry(
                sha256=checksum,
                size=size,
                path=validate_relative_path(relative_path),
            )
        )
    if not entries:
        raise ValueError(f"Manifest is empty: {path}")
    return entries


def expand_component(component: str) -> tuple[str, ...]:
    if component in RESOURCE_SPECS:
        return (component,)
    return COMPONENT_GROUPS[component]


def processed_marker_matches(repo_root: Path, archive_sha256: str) -> bool:
    marker_path = repo_root / PROCESSED_MARKER
    processed_path = repo_root / PROCESSED_DIR
    if not marker_path.is_file() or not processed_path.is_dir():
        return False
    try:
        payload = json.loads(marker_path.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    return payload.get("archive_sha256") == archive_sha256


def safe_extract_processed(archive: Path, destination: Path) -> None:
    expected_root = PROCESSED_DIR.name
    with tarfile.open(archive, mode="r:") as bundle:
        members = bundle.getmembers()
        if not members:
            raise ValueError(f"Processed archive is empty: {archive}")
        for member in members:
            relative = PurePosixPath(member.name)
            if (
                relative.is_absolute()
                or not relative.parts
                or relative.parts[0] != expected_root
                or ".." in relative.parts
                or member.issym()
                or member.islnk()
            ):
                raise ValueError(f"Unsafe archive member: {member.name!r}")
        bundle.extractall(destination)


def ensure_augmentation_assets_link(repo_root: Path, force: bool) -> None:
    link_path = repo_root / "augmentation/assets"
    expected_target = "../assets"
    if link_path.is_symlink():
        if os.readlink(link_path) == expected_target:
            return
        if not force:
            raise RuntimeError(
                f"Refusing to replace unexpected symlink {link_path} -> "
                f"{os.readlink(link_path)}; pass --force to replace it."
            )
        link_path.unlink()
    elif link_path.exists():
        if not force:
            raise RuntimeError(
                f"Refusing to replace existing {link_path}; pass --force to replace it."
            )
        if link_path.is_dir():
            shutil.rmtree(link_path)
        else:
            link_path.unlink()
    link_path.parent.mkdir(parents=True, exist_ok=True)
    link_path.symlink_to(expected_target)


def check_free_space(repo_root: Path, required_bytes: int) -> None:
    free_bytes = shutil.disk_usage(repo_root).free
    required_with_margin = int(required_bytes * 1.05)
    if free_bytes < required_with_margin:
        raise RuntimeError(
            f"Insufficient free space: need about {required_with_margin:,} bytes "
            f"including margin, have {free_bytes:,} bytes."
        )


def load_remote_manifest(
    repo_id: str,
    revision: str,
    manifest_name: str,
    token: str | None,
) -> tuple[Path, list[ManifestEntry]]:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError(
            "huggingface_hub is required. Install it with "
            "`python -m pip install huggingface_hub`."
        ) from exc
    downloaded = hf_hub_download(
        repo_id=repo_id,
        filename=manifest_name,
        repo_type="dataset",
        revision=revision,
        token=token,
    )
    path = Path(downloaded)
    return path, parse_manifest(path)


def preflight_entries(
    repo_root: Path,
    entries: Iterable[ManifestEntry],
    force: bool,
) -> tuple[int, list[Path]]:
    missing_bytes = 0
    mismatches: list[Path] = []
    for entry in entries:
        local_path = repo_root / entry.path
        if entry.path == PROCESSED_ARCHIVE and processed_marker_matches(
            repo_root, entry.sha256
        ):
            continue
        if not local_path.exists():
            missing_bytes += entry.size
            continue
        if not local_path.is_file():
            mismatches.append(local_path)
            continue
        if local_path.stat().st_size != entry.size or sha256_file(local_path) != entry.sha256:
            mismatches.append(local_path)
    if mismatches and not force:
        preview = "\n".join(f"  - {path}" for path in mismatches[:10])
        raise RuntimeError(
            "Existing files differ from the resource manifest. Refusing to overwrite:\n"
            f"{preview}\nPass --force only if replacement is intended."
        )
    return missing_bytes, mismatches


def verify_entries(repo_root: Path, entries: Iterable[ManifestEntry]) -> None:
    failures: list[str] = []
    for entry in entries:
        local_path = repo_root / entry.path
        if entry.path == PROCESSED_ARCHIVE and processed_marker_matches(
            repo_root, entry.sha256
        ):
            continue
        if not local_path.is_file():
            failures.append(f"missing: {entry.path}")
            continue
        if local_path.stat().st_size != entry.size:
            failures.append(f"size: {entry.path}")
            continue
        if sha256_file(local_path) != entry.sha256:
            failures.append(f"sha256: {entry.path}")
    if failures:
        raise RuntimeError("Resource verification failed:\n  " + "\n  ".join(failures[:20]))


def download_component(
    component: str,
    repo_root: Path,
    repo_id: str,
    revision: str,
    token: str | None,
    force: bool,
    keep_archive: bool,
) -> None:
    spec = RESOURCE_SPECS[component]
    print(f"RESOURCE_START component={component} repo={repo_id} revision={revision}")
    _, entries = load_remote_manifest(repo_id, revision, spec.manifest, token)
    missing_bytes, mismatches = preflight_entries(repo_root, entries, force)
    check_free_space(repo_root, missing_bytes)

    for path in mismatches:
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()

    archive_entry = next(
        (entry for entry in entries if entry.path == PROCESSED_ARCHIVE), None
    )
    patterns = list(spec.patterns)
    if (
        archive_entry is not None
        and processed_marker_matches(repo_root, archive_entry.sha256)
    ):
        patterns.remove(PROCESSED_ARCHIVE)
    patterns.append(spec.manifest)

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError("huggingface_hub is required for downloads.") from exc
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        revision=revision,
        allow_patterns=patterns,
        local_dir=repo_root,
        token=token,
    )
    verify_entries(repo_root, entries)

    if component == "assets":
        ensure_augmentation_assets_link(repo_root, force=force)

    if component == "processed" and archive_entry is not None:
        archive_path = repo_root / PROCESSED_ARCHIVE
        if archive_path.is_file():
            target = repo_root / PROCESSED_DIR
            if target.exists():
                if not force:
                    raise RuntimeError(
                        f"Refusing to replace existing processed dataset {target}; "
                        "pass --force to replace it."
                    )
                shutil.rmtree(target)
            safe_extract_processed(archive_path, target.parent)
            marker_path = repo_root / PROCESSED_MARKER
            marker_path.write_text(
                json.dumps(
                    {
                        "repo_id": repo_id,
                        "revision": revision,
                        "archive_sha256": archive_entry.sha256,
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n"
            )
            if not keep_archive:
                archive_path.unlink()
        verify_entries(repo_root, entries)

    print(
        f"RESOURCE_OK component={component} files={len(entries)} "
        f"manifest={spec.manifest}"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Download restricted DynamicManip resources into checkout paths. "
            "The source-only public release does not require this command."
        )
    )
    parser.add_argument(
        "component",
        choices=tuple(RESOURCE_SPECS) + tuple(COMPONENT_GROUPS),
        help="Resource component to download.",
    )
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument(
        "--revision",
        default=os.environ.get("DYNAMICMANIP_RESOURCES_REVISION", DEFAULT_REVISION),
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--keep-archive", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    repo_root = args.repo_root.expanduser().resolve()
    if not repo_root.is_dir():
        raise RuntimeError(f"Repository root does not exist: {repo_root}")
    components = expand_component(args.component)
    total_bytes = sum(RESOURCE_SPECS[name].estimated_bytes for name in components)
    print(
        f"RESOURCE_PLAN components={','.join(components)} "
        f"estimated_bytes={total_bytes} repo_root={repo_root}"
    )
    if args.dry_run:
        return 0
    token = os.environ.get("HF_TOKEN") or None
    for component in components:
        download_component(
            component=component,
            repo_root=repo_root,
            repo_id=args.repo_id,
            revision=args.revision,
            token=token,
            force=args.force,
            keep_archive=args.keep_archive,
        )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, ValueError) as exc:
        print(f"RESOURCE_ERROR {exc}", file=sys.stderr)
        raise SystemExit(1)
