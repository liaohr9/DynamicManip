from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "scripts/prepare_assets.py"
SPEC = importlib.util.spec_from_file_location("prepare_assets", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def write_file(root: Path, relative: str, payload: bytes) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def test_merge_prefers_environment_for_declared_conflict(tmp_path: Path) -> None:
    env = tmp_path / "env"
    aug = tmp_path / "aug"
    write_file(env, "shared.bin", b"same")
    write_file(aug, "shared.bin", b"same")
    write_file(env, "embodiments/ARX-X5/curobo_tmp.yml", b"portable")
    write_file(aug, "embodiments/ARX-X5/curobo_tmp.yml", b"other")
    write_file(aug, "unique.bin", b"unique")

    env_files, _ = MODULE.scan_source("environment", env)
    aug_files, _ = MODULE.scan_source("augmentation", aug)
    inventory, identical, environment_wins = MODULE.merge_inventory(
        env_files, aug_files
    )

    assert len(inventory) == 3
    assert identical == 1
    assert environment_wins == 1
    assert (
        inventory[MODULE.PurePosixPath("embodiments/ARX-X5/curobo_tmp.yml")].source_name
        == "environment"
    )


def test_merge_rejects_unknown_conflict(tmp_path: Path) -> None:
    env = tmp_path / "env"
    aug = tmp_path / "aug"
    write_file(env, "object.glb", b"one")
    write_file(aug, "object.glb", b"two")
    env_files, _ = MODULE.scan_source("environment", env)
    aug_files, _ = MODULE.scan_source("augmentation", aug)
    with pytest.raises(ValueError, match="conflicting asset"):
        MODULE.merge_inventory(env_files, aug_files)


def test_scan_rejects_lfs_pointer(tmp_path: Path) -> None:
    root = tmp_path / "assets"
    write_file(
        root,
        "pointer.glb",
        b"version https://git-lfs.github.com/spec/v1\n"
        b"oid sha256:0000000000000000000000000000000000000000000000000000000000000000\n"
        b"size 1\n",
    )
    with pytest.raises(ValueError, match="Git LFS pointer"):
        MODULE.scan_source("augmentation", root)


def test_scan_normalizes_curobo_paths(tmp_path: Path) -> None:
    root = tmp_path / "assets"
    write_file(
        root,
        "embodiments/ARX-X5/curobo.yml",
        b"robot_cfg:\n  kinematics:\n"
        b"    urdf_path: /private/checkout/X5A.urdf\n"
        b"    collision_spheres: /private/checkout/collision_X5A.yml\n",
    )
    files, _ = MODULE.scan_source("environment", root)
    assert files[0].normalized_payload is not None
    assert b"urdf_path: X5A.urdf" in files[0].normalized_payload
    assert b"collision_spheres: collision_X5A.yml" in files[0].normalized_payload
    assert files[0].normalized_payload.endswith(b"\n")


def test_cli_installs_assets_and_relative_link(tmp_path: Path) -> None:
    env = tmp_path / "env"
    aug = tmp_path / "aug"
    repo = tmp_path / "repo"
    repo.mkdir()
    write_file(env, "environment.bin", b"environment")
    write_file(aug, "augmentation.bin", b"augmentation")

    status = MODULE.main(
        [
            "--environment-assets",
            str(env),
            "--augmentation-assets",
            str(aug),
            "--repo-root",
            str(repo),
            "--expect-files",
            "2",
        ]
    )

    assert status == 0
    assert (repo / "assets/environment.bin").read_bytes() == b"environment"
    assert (repo / "assets/augmentation.bin").read_bytes() == b"augmentation"
    assert (repo / "augmentation/assets").is_symlink()
    assert (repo / "augmentation/assets").readlink() == Path("../assets")
