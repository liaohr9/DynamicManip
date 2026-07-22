#!/usr/bin/env python3
"""Merge user-supplied environment and DynamicAug assets into this checkout."""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath


KNOWN_ENVIRONMENT_WINS = {
    PurePosixPath("embodiments/ARX-X5/curobo_tmp.yml"),
}
PORTABLE_CUROBO_PATHS = {
    PurePosixPath("embodiments/ARX-X5/curobo.yml"),
    PurePosixPath("embodiments/piper/curobo.yml"),
}
LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/v1"


@dataclass(frozen=True)
class AssetFile:
    source_name: str
    source_path: Path
    relative_path: PurePosixPath
    size: int
    sha256: str
    normalized_payload: bytes | None = None


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def is_lfs_pointer(path: Path) -> bool:
    if path.stat().st_size > 1024:
        return False
    with path.open("rb") as stream:
        return stream.read(len(LFS_POINTER_PREFIX)) == LFS_POINTER_PREFIX


def normalize_curobo_payload(payload: bytes) -> bytes:
    text = payload.decode("utf-8")
    for key in ("urdf_path", "collision_spheres"):
        pattern = re.compile(
            rf"^([ \t]*{key}:[ \t]*)(\S+)([ \t]*)$",
            re.MULTILINE,
        )

        def replace(match: re.Match[str]) -> str:
            value = match.group(2)
            filename = PurePosixPath(value.replace("\\", "/")).name
            return f"{match.group(1)}{filename}{match.group(3)}"

        text, count = pattern.subn(replace, text, count=1)
        if count != 1:
            raise ValueError(f"portable cuRobo config is missing {key}")
    if not text.endswith("\n"):
        text += "\n"
    return text.encode("utf-8")


def scan_source(source_name: str, root: Path) -> tuple[list[AssetFile], list[Path]]:
    if not root.is_dir():
        raise ValueError(f"{source_name} assets directory does not exist: {root}")
    files: list[AssetFile] = []
    symlinks: list[Path] = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            symlinks.append(path.relative_to(root))
            continue
        if not path.is_file():
            continue
        relative = PurePosixPath(path.relative_to(root).as_posix())
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"unsafe asset path in {source_name}: {relative}")
        if is_lfs_pointer(path):
            raise ValueError(
                f"unhydrated Git LFS pointer in {source_name}: {relative}"
            )
        normalized_payload = None
        size = path.stat().st_size
        checksum = sha256_file(path)
        if relative in PORTABLE_CUROBO_PATHS:
            normalized_payload = normalize_curobo_payload(path.read_bytes())
            size = len(normalized_payload)
            checksum = hashlib.sha256(normalized_payload).hexdigest()
        files.append(
            AssetFile(
                source_name=source_name,
                source_path=path,
                relative_path=relative,
                size=size,
                sha256=checksum,
                normalized_payload=normalized_payload,
            )
        )
    return files, symlinks


def merge_inventory(
    environment_files: list[AssetFile],
    augmentation_files: list[AssetFile],
) -> tuple[dict[PurePosixPath, AssetFile], int, int]:
    merged = {item.relative_path: item for item in environment_files}
    identical_overlaps = 0
    environment_wins = 0
    for item in augmentation_files:
        existing = merged.get(item.relative_path)
        if existing is None:
            merged[item.relative_path] = item
            continue
        if existing.sha256 == item.sha256 and existing.size == item.size:
            identical_overlaps += 1
            continue
        if item.relative_path in KNOWN_ENVIRONMENT_WINS:
            environment_wins += 1
            continue
        raise ValueError(
            "conflicting asset without a declared canonical source: "
            f"{item.relative_path} ({existing.source_name} != {item.source_name})"
        )
    return merged, identical_overlaps, environment_wins


def install_inventory(
    inventory: dict[PurePosixPath, AssetFile],
    destination: Path,
    *,
    force: bool,
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        if not force:
            raise RuntimeError(
                f"destination already exists: {destination}; pass --force to replace it"
            )
        if destination.is_symlink() or destination.is_file():
            destination.unlink()
        else:
            shutil.rmtree(destination)

    temporary = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}.tmp-", dir=destination.parent)
    )
    try:
        for relative, item in sorted(inventory.items(), key=lambda pair: pair[0].as_posix()):
            target = temporary.joinpath(*relative.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            if item.normalized_payload is None:
                shutil.copy2(item.source_path, target)
            else:
                target.write_bytes(item.normalized_payload)
        temporary.replace(destination)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def ensure_augmentation_link(repo_root: Path, *, force: bool) -> None:
    link = repo_root / "augmentation/assets"
    expected = "../assets"
    if link.is_symlink() and os.readlink(link) == expected:
        return
    if link.exists() or link.is_symlink():
        if not force:
            raise RuntimeError(
                f"refusing to replace unexpected augmentation asset path: {link}"
            )
        if link.is_dir() and not link.is_symlink():
            shutil.rmtree(link)
        else:
            link.unlink()
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(expected)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Merge assets from user-supplied source checkouts without publishing "
            "the third-party binaries in this Git repository."
        )
    )
    parser.add_argument("--environment-assets", type=Path, required=True)
    parser.add_argument("--augmentation-assets", type=Path, required=True)
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    parser.add_argument("--expect-files", type=int, default=405)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    repo_root = args.repo_root.expanduser().resolve()
    if not repo_root.is_dir():
        raise RuntimeError(f"repository root does not exist: {repo_root}")

    environment_files, environment_symlinks = scan_source(
        "environment", args.environment_assets.expanduser().resolve()
    )
    augmentation_files, augmentation_symlinks = scan_source(
        "augmentation", args.augmentation_assets.expanduser().resolve()
    )
    inventory, identical_overlaps, environment_wins = merge_inventory(
        environment_files, augmentation_files
    )
    if args.expect_files and len(inventory) != args.expect_files:
        raise RuntimeError(
            f"merged inventory has {len(inventory)} files; expected {args.expect_files}"
        )
    total_bytes = sum(item.size for item in inventory.values())
    print(
        "ASSET_PLAN "
        f"environment={len(environment_files)} augmentation={len(augmentation_files)} "
        f"merged={len(inventory)} bytes={total_bytes} "
        f"identical_overlaps={identical_overlaps} "
        f"environment_wins={environment_wins} "
        f"skipped_symlinks={len(environment_symlinks) + len(augmentation_symlinks)}"
    )
    if args.dry_run:
        return 0

    install_inventory(inventory, repo_root / "assets", force=args.force)
    ensure_augmentation_link(repo_root, force=args.force)
    print(
        f"ASSET_PREPARE_OK files={len(inventory)} bytes={total_bytes} "
        f"destination={repo_root / 'assets'}"
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"ASSET_PREPARE_ERROR {exc}", file=os.sys.stderr)
        raise SystemExit(1)
