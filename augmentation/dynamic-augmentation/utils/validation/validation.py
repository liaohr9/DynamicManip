"""Validation helpers for DynamicAug task adapters."""

from __future__ import annotations

from utils.demo.task_adapter import ValidationReport


def build_not_run_report(*, reason: str = "not_run", stage: str | None = None) -> ValidationReport:
    """Create a lightweight placeholder report when validation has not run yet."""
    return ValidationReport(passed=True, reason=reason, stage=stage, metrics={})


def build_l2_report(
    *,
    avg_l2: float,
    max_l2: float,
    threshold: float,
    passed: bool,
    stage: str = "l2",
    source_demo_idx: int | None = None,
    episode_path: str | None = None,
    active_arm: str | None = None,
) -> ValidationReport:
    """Create a structured L2 validation report."""
    metrics = {
        "avg_l2": float(avg_l2),
        "max_l2": float(max_l2),
        "threshold": float(threshold),
    }
    if source_demo_idx is not None:
        metrics["source_demo_idx"] = int(source_demo_idx)
    if episode_path is not None:
        metrics["episode_path"] = str(episode_path)
    if active_arm is not None:
        metrics["active_arm"] = str(active_arm)

    return ValidationReport(
        passed=bool(passed),
        reason="passed" if passed else "avg_l2_threshold_exceeded",
        stage=stage,
        metrics=metrics,
    )
