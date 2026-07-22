import importlib.util
import io
import json
import sys
import tarfile
from pathlib import Path

import pytest


MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts/download_resources.py"
SPEC = importlib.util.spec_from_file_location("download_resources", MODULE_PATH)
download_resources = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = download_resources
SPEC.loader.exec_module(download_resources)


def test_expand_component_groups():
    assert download_resources.expand_component("assets") == ("assets",)
    assert download_resources.expand_component("training") == (
        "augmented",
        "processed",
    )
    assert download_resources.expand_component("all") == (
        "assets",
        "augmented",
        "processed",
    )


def test_parse_manifest_and_reject_traversal(tmp_path: Path):
    manifest = tmp_path / "ok.sha256"
    manifest.write_text("a" * 64 + "\t12\tassets/example.bin\n")
    entries = download_resources.parse_manifest(manifest)
    assert entries[0].size == 12
    assert entries[0].path == "assets/example.bin"

    manifest.write_text("a" * 64 + "\t12\t../escape.bin\n")
    with pytest.raises(ValueError, match="Unsafe manifest path"):
        download_resources.parse_manifest(manifest)


def test_safe_extract_processed(tmp_path: Path):
    archive = tmp_path / "processed.tar"
    content = b"zarr"
    member = tarfile.TarInfo("mole_whacking-stage-200.zarr/zarr.json")
    member.size = len(content)
    with tarfile.open(archive, "w") as bundle:
        bundle.addfile(member, io.BytesIO(content))

    download_resources.safe_extract_processed(archive, tmp_path)
    assert (
        tmp_path / "mole_whacking-stage-200.zarr/zarr.json"
    ).read_bytes() == content


def test_safe_extract_rejects_escape(tmp_path: Path):
    archive = tmp_path / "escape.tar"
    member = tarfile.TarInfo("../escape")
    member.size = 1
    with tarfile.open(archive, "w") as bundle:
        bundle.addfile(member, io.BytesIO(b"x"))
    with pytest.raises(ValueError, match="Unsafe archive member"):
        download_resources.safe_extract_processed(archive, tmp_path)


def test_augmentation_assets_link(tmp_path: Path):
    (tmp_path / "augmentation").mkdir()
    download_resources.ensure_augmentation_assets_link(tmp_path, force=False)
    link = tmp_path / "augmentation/assets"
    assert link.is_symlink()
    assert link.readlink() == Path("../assets")


def test_processed_marker(tmp_path: Path):
    processed = tmp_path / download_resources.PROCESSED_DIR
    processed.mkdir(parents=True)
    marker = tmp_path / download_resources.PROCESSED_MARKER
    marker.write_text(json.dumps({"archive_sha256": "abc"}))
    assert download_resources.processed_marker_matches(tmp_path, "abc")
    assert not download_resources.processed_marker_matches(tmp_path, "def")
