#!/usr/bin/env python3
"""Evaluate stage prediction and Taylor inference on the held-out episode split."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader


DP3_DIR = Path(__file__).resolve().parents[1]
POLICY_DIR = DP3_DIR / "3D-Diffusion-Policy"
for import_path in (DP3_DIR, POLICY_DIR):
    if str(import_path) not in sys.path:
        sys.path.insert(0, str(import_path))

from diffusion_policy_3d.common.pytorch_util import dict_apply  # noqa: E402
from dp3_train import TrainDP3Workspace  # noqa: E402


def get_stage_names(policy) -> list[str]:
    if isinstance(policy.stage_names, dict):
        return [str(policy.stage_names[index]) for index in range(policy.n_stages)]
    return [str(name) for name in policy.stage_names]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Measure held-out stage classification and compare standard versus "
            "predicted-stage Taylor action inference."
        )
    )
    parser.add_argument("--exp-dir", required=True, type=Path)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Defaults to <exp-dir>/checkpoints/best_val.ckpt.",
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--stage-batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--action-samples",
        type=int,
        default=100,
        help="Number of deterministic test samples used for standard/Taylor A/B.",
    )
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def load_policy_and_test_dataset(
    exp_dir: Path,
    checkpoint: Path,
    device: torch.device,
):
    config_path = exp_dir / ".hydra" / "config.yaml"
    if not config_path.is_file():
        raise FileNotFoundError(f"Hydra config not found: {config_path}")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    cfg = OmegaConf.load(config_path)
    workspace = TrainDP3Workspace(cfg)
    workspace.load_checkpoint(path=checkpoint)
    policy = workspace.ema_model if cfg.training.use_ema else workspace.model
    policy.to(device)
    policy.eval()

    dataset = hydra.utils.instantiate(cfg.task.dataset)
    test_dataset = dataset.get_test_dataset()
    if len(test_dataset) == 0:
        raise RuntimeError("Held-out test split is empty")
    return cfg, policy, test_dataset


def stage_logits(policy, obs_dict: dict[str, torch.Tensor]) -> torch.Tensor:
    """Run only the trained stage path; unlike action rollout this supports batches."""
    normalizable = {
        key: value
        for key, value in obs_dict.items()
        if key in policy.normalizer.params_dict
    }
    normalized = policy.normalizer.normalize(normalizable)
    for key, value in obs_dict.items():
        if key not in policy.normalizer.params_dict:
            normalized[key] = value
    if not policy.use_pc_color and "point_cloud" in normalized:
        normalized["point_cloud"] = normalized["point_cloud"][..., :3]

    batch_size = len(normalized["agent_pos"])
    encoder_input = {
        key: value.reshape(-1, *value.shape[2:])
        for key, value in normalized.items()
        if "instruction" not in key
    }
    features = policy.obs_encoder(encoder_input).reshape(
        batch_size,
        policy.obs_horizon,
        -1,
    )
    return policy.stage_head(features[:, -1, :])


def classification_summary(
    labels: np.ndarray,
    predictions: np.ndarray,
    n_stages: int,
    stage_names: list[str],
) -> dict[str, Any]:
    confusion = np.zeros((n_stages, n_stages), dtype=np.int64)
    np.add.at(confusion, (labels, predictions), 1)

    per_stage = []
    f1_values = []
    for stage_id in range(n_stages):
        true_positive = int(confusion[stage_id, stage_id])
        support = int(confusion[stage_id].sum())
        predicted = int(confusion[:, stage_id].sum())
        recall = true_positive / support if support else 0.0
        precision = true_positive / predicted if predicted else 0.0
        f1 = (
            2.0 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        f1_values.append(f1)
        per_stage.append(
            {
                "id": stage_id,
                "name": stage_names[stage_id],
                "support": support,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )

    return {
        "samples": int(labels.size),
        "accuracy": float(np.mean(labels == predictions)),
        "macro_f1": float(np.mean(f1_values)),
        "confusion_matrix_true_rows": confusion.tolist(),
        "per_stage": per_stage,
    }


def evaluate_stages(
    policy,
    test_dataset,
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> dict[str, Any]:
    loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
    )
    labels = []
    predictions = []
    with torch.inference_mode():
        for batch_idx, batch in enumerate(loader):
            obs = dict_apply(batch["obs"], lambda value: value.to(device, non_blocking=True))
            logits = stage_logits(policy, obs)
            labels.append(obs["stage_label"].long().reshape(-1).cpu().numpy())
            predictions.append(logits.argmax(dim=-1).cpu().numpy())
            if batch_idx == 0 or (batch_idx + 1) % 25 == 0:
                print(
                    f"STAGE_PROGRESS batches={batch_idx + 1}/{len(loader)}",
                    flush=True,
                )

    all_labels = np.concatenate(labels)
    all_predictions = np.concatenate(predictions)
    return classification_summary(
        all_labels,
        all_predictions,
        policy.n_stages,
        get_stage_names(policy),
    )


def add_batch_dimension(sample: dict[str, Any], device: torch.device) -> dict[str, Any]:
    def convert(value):
        tensor = value if torch.is_tensor(value) else torch.as_tensor(value)
        return tensor.unsqueeze(0).to(device)

    return dict_apply(sample, convert)


def synchronized_predict(policy, obs, device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    with torch.inference_mode():
        result = policy.predict_action(obs)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall_ms = (time.perf_counter() - start) * 1000.0
    return result, wall_ms


def evaluate_action_ab(
    policy,
    test_dataset,
    device: torch.device,
    sample_count: int,
    seed: int,
) -> dict[str, Any]:
    sample_count = min(sample_count, len(test_dataset))
    if sample_count <= 0:
        return {"samples": 0}
    sample_indices = np.linspace(
        0,
        len(test_dataset) - 1,
        num=sample_count,
        dtype=np.int64,
    )

    standard_latencies = []
    taylor_latencies = []
    standard_mae = []
    taylor_mae = []
    approximation_mae = []
    records = []

    original_use_taylor = bool(policy.use_taylor)
    try:
        # Warm both paths once so module loading and CUDA allocator startup do
        # not bias the standard/Taylor timing comparison.
        warmup_batch = add_batch_dimension(
            test_dataset[int(sample_indices[0])],
            device,
        )
        for warmup_use_taylor in (False, True):
            policy.use_taylor = warmup_use_taylor
            torch.manual_seed(seed)
            synchronized_predict(policy, warmup_batch["obs"], device)

        for result_idx, dataset_idx in enumerate(sample_indices):
            dataset_idx = int(dataset_idx)
            batch = add_batch_dimension(test_dataset[dataset_idx], device)
            obs = batch["obs"]
            target = batch["action"]
            sample_seed = seed + dataset_idx

            policy.use_taylor = False
            torch.manual_seed(sample_seed)
            standard, standard_wall_ms = synchronized_predict(policy, obs, device)

            policy.use_taylor = True
            torch.manual_seed(sample_seed)
            taylor, taylor_wall_ms = synchronized_predict(policy, obs, device)

            standard_pred = standard["action_pred"]
            taylor_pred = taylor["action_pred"]
            standard_latencies.append(standard_wall_ms)
            taylor_latencies.append(taylor_wall_ms)
            standard_mae.append(float(torch.mean(torch.abs(standard_pred - target))))
            taylor_mae.append(float(torch.mean(torch.abs(taylor_pred - target))))
            approximation_mae.append(
                float(torch.mean(torch.abs(taylor_pred - standard_pred)))
            )

            true_stage = int(obs["stage_label"].reshape(-1)[0])
            pred_stage = int(taylor["pred_stage"].reshape(-1)[0])
            records.append(
                {
                    "sample": dataset_idx,
                    "true_stage": true_stage,
                    "pred_stage": pred_stage,
                    "stage_name": taylor["stage_name"],
                    "schedule": dict(taylor["schedule"]),
                    "standard_wall_ms": standard_wall_ms,
                    "taylor_wall_ms": taylor_wall_ms,
                    "standard_action_mae": standard_mae[-1],
                    "taylor_action_mae": taylor_mae[-1],
                    "taylor_vs_standard_mae": approximation_mae[-1],
                    "taylor_full_steps": taylor["inference"]["full_steps"],
                }
            )
            if result_idx == 0 or (result_idx + 1) % 10 == 0:
                print(
                    f"ACTION_PROGRESS samples={result_idx + 1}/{sample_count}",
                    flush=True,
                )
    finally:
        policy.use_taylor = original_use_taylor

    standard_mean = float(np.mean(standard_latencies))
    taylor_mean = float(np.mean(taylor_latencies))
    standard_median = float(np.median(standard_latencies))
    taylor_median = float(np.median(taylor_latencies))
    return {
        "samples": sample_count,
        "standard_wall_ms_mean": standard_mean,
        "standard_wall_ms_std": float(np.std(standard_latencies)),
        "standard_wall_ms_median": standard_median,
        "standard_wall_ms_p95": float(np.percentile(standard_latencies, 95)),
        "taylor_wall_ms_mean": taylor_mean,
        "taylor_wall_ms_std": float(np.std(taylor_latencies)),
        "taylor_wall_ms_median": taylor_median,
        "taylor_wall_ms_p95": float(np.percentile(taylor_latencies, 95)),
        "speedup_mean": standard_mean / taylor_mean,
        "speedup_median": standard_median / taylor_median,
        "standard_action_mae_mean": float(np.mean(standard_mae)),
        "taylor_action_mae_mean": float(np.mean(taylor_mae)),
        "taylor_vs_standard_mae_mean": float(np.mean(approximation_mae)),
        "records": records,
    }


def main() -> int:
    args = parse_args()
    exp_dir = args.exp_dir.expanduser().resolve()
    checkpoint = (
        args.checkpoint.expanduser().resolve()
        if args.checkpoint is not None
        else exp_dir / "checkpoints" / "best_val.ckpt"
    )
    output = (
        args.output.expanduser().resolve()
        if args.output is not None
        else exp_dir / "offline_eval" / "dynamic_aware_summary.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    print(f"EXPERIMENT {exp_dir}", flush=True)
    print(f"CHECKPOINT {checkpoint}", flush=True)
    print(f"OUTPUT {output}", flush=True)

    cfg, policy, test_dataset = load_policy_and_test_dataset(
        exp_dir,
        checkpoint,
        device,
    )
    stage_result = evaluate_stages(
        policy,
        test_dataset,
        device,
        args.stage_batch_size,
        args.num_workers,
    )
    action_result = evaluate_action_ab(
        policy,
        test_dataset,
        device,
        args.action_samples,
        args.seed,
    )

    payload = {
        "experiment": str(exp_dir),
        "checkpoint": str(checkpoint.resolve()),
        "test_samples": len(test_dataset),
        "stage": stage_result,
        "action_ab": action_result,
        "config": {
            "seed": int(cfg.training.seed),
            "n_obs_steps": int(cfg.n_obs_steps),
            "action_horizon": int(cfg.action_horizon),
            "stage_names": get_stage_names(policy),
        },
    }
    temporary_output = output.with_suffix(output.suffix + ".tmp")
    temporary_output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary_output.replace(output)

    print("OFFLINE_EVAL_SUMMARY " + json.dumps({
        "stage_accuracy": stage_result["accuracy"],
        "stage_macro_f1": stage_result["macro_f1"],
        "standard_wall_ms": action_result.get("standard_wall_ms_mean"),
        "taylor_wall_ms": action_result.get("taylor_wall_ms_mean"),
        "speedup_mean": action_result.get("speedup_mean"),
        "speedup_median": action_result.get("speedup_median"),
        "output": str(output),
    }, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
