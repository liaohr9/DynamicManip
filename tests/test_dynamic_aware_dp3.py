import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
import zarr


REPO_ROOT = Path(__file__).resolve().parents[1]
DP3_ROOT = REPO_ROOT / "policy" / "Dynamic_Aware_DP3"
POLICY_ROOT = DP3_ROOT / "3D-Diffusion-Policy"
sys.path.insert(0, str(POLICY_ROOT))
sys.path.insert(0, str(DP3_ROOT / "scripts"))

from process_stage_data import process
from diffusion_policy_3d.common.binary_sampler import BinarySequenceSampler
from diffusion_policy_3d.common.replay_buffer import ReplayBuffer
from diffusion_policy_3d.model.diffusion.cache_init import cache_init
from diffusion_policy_3d.model.diffusion.cal_type import cal_type
from diffusion_policy_3d.model.diffusion.taylor_utils import (
    derivative_approximation,
    taylor_formula,
)


def test_cal_type_has_expected_anchor_steps():
    cache, current = cache_init(
        interval=3,
        max_order=1,
        first_enhance=2,
        num_steps=6,
    )
    modes = []
    for step in range(6):
        current["step"] = step
        modes.append(cal_type(cache, current))

    assert modes == ["full", "full", "Taylor", "Taylor", "full", "Taylor"]
    assert current["activated_steps"] == [0, 1, 4]


def test_taylor_formula_tracks_a_linear_feature():
    cache, current = cache_init(
        interval=3,
        max_order=1,
        first_enhance=2,
        num_steps=4,
    )
    current.update(layer=0, module="resnet1")

    current["step"] = 0
    cal_type(cache, current)
    derivative_approximation(cache, current, torch.tensor([0.0]))

    current["step"] = 1
    cal_type(cache, current)
    derivative_approximation(cache, current, torch.tensor([2.0]))

    current["step"] = 2
    cal_type(cache, current)
    assert current["type"] == "Taylor"
    assert torch.equal(taylor_formula(cache, current), torch.tensor([4.0]))


def test_binary_sampler_returns_scalar_int64_stage():
    replay_buffer = ReplayBuffer.create_empty_numpy()
    length = 12
    replay_buffer.add_episode(
        {
            "state": np.zeros((length, 14), dtype=np.float32),
            "action": np.zeros((length, 14), dtype=np.float32),
            "point_cloud": np.zeros((length, 16, 6), dtype=np.float32),
            "stage_label": np.arange(length, dtype=np.int64) % 4,
        }
    )
    sampler = BinarySequenceSampler(
        replay_buffer=replay_buffer,
        action_horizon=4,
        obs_horizon=3,
        pad_before=1,
        pad_after=3,
        sampler_strategy="past",
    )

    sample = sampler.sample_sequence(0)
    stage = sample["stage_label"]["obs"]
    assert stage.shape == ()
    assert stage.dtype == np.int64
    assert int(stage) in {0, 1, 2, 3}


def _write_episode(path: Path, episode_id: int) -> None:
    frames = 8
    rng = np.random.default_rng(episode_id)
    with h5py.File(path, "w") as episode:
        joint = episode.create_group("joint_action")
        joint.create_dataset(
            "vector",
            data=rng.normal(size=(frames, 14)).astype(np.float32),
        )
        episode.create_dataset(
            "pointcloud",
            data=rng.normal(size=(frames, 16, 6)).astype(np.float32),
        )
        episode.create_dataset(
            "stage_label",
            data=(np.arange(frames, dtype=np.int32) % 4).reshape(-1, 1),
        )


def test_process_stage_data_streams_zarr_and_writes_disjoint_split(tmp_path):
    input_dir = tmp_path / "episodes"
    input_dir.mkdir()
    for episode_id in range(4):
        _write_episode(input_dir / f"episode{episode_id}.hdf5", episode_id)

    output = tmp_path / "stage.zarr"
    manifest_path = tmp_path / "stage.split.json"
    manifest = process(
        input_dir=input_dir,
        output_zarr=output,
        manifest_path=manifest_path,
        num_episodes=4,
        seed=42,
        val_count=1,
        test_count=1,
    )

    root = zarr.open(output, "r")
    assert root["data/state"].shape == (28, 14)
    assert root["data/action"].shape == (28, 14)
    assert root["data/point_cloud"].shape == (28, 16, 6)
    assert root["data/stage_label"].shape == (28,)
    assert root["meta/episode_ends"][:].tolist() == [7, 14, 21, 28]

    saved_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert saved_manifest["num_episodes"] == 4
    assert saved_manifest["total_samples"] == 28
    splits = [set(saved_manifest[name]) for name in ("train", "val", "test")]
    assert not (splits[0] & splits[1] or splits[0] & splits[2] or splits[1] & splits[2])
    assert set.union(*splits) == set(range(4))
    assert manifest["stage_counts"] == {"0": 8, "1": 8, "2": 8, "3": 4}


def test_cache_configuration_rejects_unsafe_values():
    with pytest.raises(ValueError, match="interval"):
        cache_init(interval=0)
    with pytest.raises(ValueError, match="max_order"):
        cache_init(max_order=-1)
    with pytest.raises(ValueError, match="first_enhance"):
        cache_init(first_enhance=0)
