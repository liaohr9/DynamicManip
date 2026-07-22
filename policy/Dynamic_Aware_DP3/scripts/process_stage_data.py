"""Convert stage-labelled DynamicManip HDF5 episodes to a DP3 Zarr replay buffer."""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
import h5py
import numpy as np
import zarr


EPISODE_RE = re.compile(r"episode(\d+)\.hdf5$")
VALID_STAGE_IDS = {0, 1, 2, 3}


def _episode_id(path: Path) -> int:
    match = EPISODE_RE.fullmatch(path.name)
    if match is None:
        raise ValueError(f"Unexpected episode filename: {path.name}")
    return int(match.group(1))


def discover_episodes(input_dir: Path, num_episodes: int | None) -> list[Path]:
    episodes = sorted(input_dir.glob("episode*.hdf5"), key=_episode_id)
    if num_episodes is not None:
        episodes = episodes[:num_episodes]
    if not episodes:
        raise FileNotFoundError(f"No episode*.hdf5 files found in {input_dir}")
    ids = [_episode_id(path) for path in episodes]
    expected = list(range(len(episodes)))
    if ids != expected:
        raise ValueError(
            f"Episodes must be contiguous from 0; expected {expected[:5]}..."
            f"{expected[-5:]}, got {ids[:5]}...{ids[-5:]}"
        )
    return episodes


def _load_pointcloud(node: h5py.Dataset | h5py.Group) -> np.ndarray:
    if isinstance(node, h5py.Dataset):
        pointcloud = node[...]
    elif isinstance(node, h5py.Group):
        keys = sorted(
            node.keys(),
            key=lambda value: int(value) if str(value).isdigit() else str(value),
        )
        pointcloud = np.stack([node[key][...] for key in keys], axis=0)
    else:
        raise TypeError(f"Unsupported pointcloud node: {type(node).__name__}")
    if pointcloud.ndim != 3 or pointcloud.shape[-1] != 6:
        raise ValueError(f"pointcloud must have shape [T, N, 6], got {pointcloud.shape}")
    if pointcloud.shape[1] == 0:
        raise ValueError("pointcloud contains zero points")
    if not np.isfinite(pointcloud).all():
        raise ValueError("pointcloud contains NaN or Inf")
    return pointcloud.astype(np.float32, copy=False)


def load_episode(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with h5py.File(path, "r") as episode:
        if "joint_action/vector" not in episode:
            raise KeyError(f"{path}: missing /joint_action/vector")
        if "pointcloud" not in episode:
            raise KeyError(f"{path}: missing /pointcloud")
        if "stage_label" not in episode:
            raise KeyError(f"{path}: missing /stage_label")

        state = episode["joint_action/vector"][...].astype(np.float32, copy=False)
        pointcloud = _load_pointcloud(episode["pointcloud"])
        stage = np.asarray(episode["stage_label"][...]).reshape(-1).astype(np.int64)

    if state.ndim != 2:
        raise ValueError(f"{path}: joint_action/vector must be 2D, got {state.shape}")
    if not np.isfinite(state).all():
        raise ValueError(f"{path}: joint_action/vector contains NaN or Inf")
    if len(state) < 2:
        raise ValueError(f"{path}: episode needs at least 2 frames")
    if len(state) != len(pointcloud) or len(state) != len(stage):
        raise ValueError(
            f"{path}: frame mismatch state={len(state)} "
            f"pointcloud={len(pointcloud)} stage={len(stage)}"
        )
    invalid = sorted(set(map(int, np.unique(stage))) - VALID_STAGE_IDS)
    if invalid:
        raise ValueError(f"{path}: invalid stage ids {invalid}")

    return state, pointcloud, stage


def _append(array: zarr.Array, values: np.ndarray) -> None:
    start = array.shape[0]
    array.resize((start + len(values), *array.shape[1:]))
    array[start:] = values


def _create_arrays(
    root: zarr.Group,
    state_dim: int,
    point_shape: tuple[int, int],
) -> dict[str, zarr.Array]:
    compressor = zarr.Blosc(cname="zstd", clevel=3, shuffle=1)
    data = root.create_group("data")
    meta = root.create_group("meta")
    return {
        "state": data.empty(
            "state",
            shape=(0, state_dim),
            chunks=(100, state_dim),
            dtype="float32",
            compressor=compressor,
        ),
        "action": data.empty(
            "action",
            shape=(0, state_dim),
            chunks=(100, state_dim),
            dtype="float32",
            compressor=compressor,
        ),
        "point_cloud": data.empty(
            "point_cloud",
            shape=(0, *point_shape),
            chunks=(32, *point_shape),
            dtype="float32",
            compressor=compressor,
        ),
        "stage_label": data.empty(
            "stage_label",
            shape=(0,),
            chunks=(512,),
            dtype="int64",
            compressor=compressor,
        ),
        "episode_ends": meta.empty(
            "episode_ends",
            shape=(0,),
            chunks=(256,),
            dtype="int64",
            compressor=compressor,
        ),
    }


def build_split(num_episodes: int, seed: int, val_count: int, test_count: int) -> dict:
    if val_count < 1 or test_count < 1:
        raise ValueError("val_count and test_count must both be >= 1")
    if val_count + test_count >= num_episodes:
        raise ValueError("val_count + test_count must be smaller than num_episodes")
    permutation = np.random.default_rng(seed).permutation(num_episodes).tolist()
    test = sorted(permutation[:test_count])
    val = sorted(permutation[test_count:test_count + val_count])
    train = sorted(permutation[test_count + val_count:])
    return {"train": train, "val": val, "test": test}


def write_json_atomic(path: Path, payload: dict) -> None:
    temporary = path.with_name(f".{path.name}.partial.{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def process(
    input_dir: Path,
    output_zarr: Path,
    manifest_path: Path,
    num_episodes: int | None,
    seed: int,
    val_count: int,
    test_count: int,
) -> dict:
    episodes = discover_episodes(input_dir, num_episodes)
    if output_zarr.exists():
        raise FileExistsError(
            f"Output already exists: {output_zarr}. Move it aside before rerunning."
        )
    output_zarr.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    temporary_zarr = output_zarr.with_name(
        f".{output_zarr.name}.partial.{os.getpid()}"
    )
    if temporary_zarr.exists():
        raise FileExistsError(f"Temporary output already exists: {temporary_zarr}")

    arrays = None
    total_samples = 0
    label_counts: Counter[int] = Counter()
    episode_records = []

    try:
        root = zarr.group(str(temporary_zarr))
        for index, path in enumerate(episodes):
            state, pointcloud, stage = load_episode(path)
            if arrays is None:
                arrays = _create_arrays(root, state.shape[1], pointcloud.shape[1:])
            if state.shape[1] != arrays["state"].shape[1]:
                raise ValueError(f"{path}: state dimension changed to {state.shape[1]}")
            if pointcloud.shape[1:] != arrays["point_cloud"].shape[1:]:
                raise ValueError(f"{path}: pointcloud shape changed to {pointcloud.shape[1:]}")

            observations = state[:-1]
            actions = state[1:]
            observed_pointcloud = pointcloud[:-1]
            observed_stage = stage[:-1]

            _append(arrays["state"], observations)
            _append(arrays["action"], actions)
            _append(arrays["point_cloud"], observed_pointcloud)
            _append(arrays["stage_label"], observed_stage)

            total_samples += len(observations)
            arrays["episode_ends"].resize((index + 1,))
            arrays["episode_ends"][index] = total_samples
            label_counts.update(map(int, observed_stage.tolist()))
            episode_records.append(
                {
                    "episode_id": _episode_id(path),
                    "file": str(path.resolve()),
                    "frames": int(len(state)),
                    "samples": int(len(observations)),
                    "bytes": path.stat().st_size,
                }
            )
            print(
                f"[{index + 1}/{len(episodes)}] {path.name}: "
                f"frames={len(state)} samples={total_samples}",
                flush=True,
            )

        os.replace(temporary_zarr, output_zarr)
    except Exception:
        print(f"Incomplete output preserved for inspection: {temporary_zarr}")
        raise

    split = build_split(len(episodes), seed, val_count, test_count)
    manifest = {
        "created_at": datetime.now().astimezone().isoformat(),
        "input_dir": str(input_dir.resolve()),
        "output_zarr": str(output_zarr.resolve()),
        "num_episodes": len(episodes),
        "total_samples": total_samples,
        "seed": seed,
        "stage_names": {
            "0": "Grasp",
            "1": "Follow",
            "2": "Interact",
            "3": "Recover",
        },
        "stage_counts": {str(key): label_counts[key] for key in sorted(label_counts)},
        **split,
        "episodes": episode_records,
    }
    write_json_atomic(manifest_path, manifest)
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-zarr", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--num-episodes", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-count", type=int, default=20)
    parser.add_argument("--test-count", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = process(
        input_dir=args.input_dir,
        output_zarr=args.output_zarr,
        manifest_path=args.manifest,
        num_episodes=args.num_episodes,
        seed=args.seed,
        val_count=args.val_count,
        test_count=args.test_count,
    )
    print(
        f"COMPLETE episodes={manifest['num_episodes']} "
        f"samples={manifest['total_samples']} output={manifest['output_zarr']}"
    )


if __name__ == "__main__":
    main()
