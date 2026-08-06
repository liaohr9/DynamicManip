"""Pure helpers for converting policy latency into simulator time."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any


VALID_LATENCY_MODES = frozenset({"none", "measured_catchup", "fixed_catchup"})
VALID_LATENCY_SOURCES = frozenset({"model_metadata", "wall_clock", "auto"})
DEFAULT_EVAL_LATENCY_MODE = "measured_catchup"


@dataclass(frozen=True)
class LatencyStepPlan:
    """One accumulated-remainder conversion from elapsed time to scene steps."""

    raw_latency_seconds: float
    scaled_latency_seconds: float
    scene_timestep_seconds: float
    exact_steps_with_residual: float
    requested_whole_steps: int
    residual_steps: float


def validate_latency_mode(mode: Any) -> str:
    normalized = str(mode)
    if normalized not in VALID_LATENCY_MODES:
        raise ValueError(
            f"Unsupported eval_latency_mode: {normalized}; "
            f"expected one of {sorted(VALID_LATENCY_MODES)}"
        )
    return normalized


def validate_latency_source(source: Any) -> str:
    normalized = str(source)
    if normalized not in VALID_LATENCY_SOURCES:
        raise ValueError(
            f"Unsupported eval_latency_source: {normalized}; "
            f"expected one of {sorted(VALID_LATENCY_SOURCES)}"
        )
    return normalized


def parse_latency_hold_robot(value: Any) -> bool:
    """Parse the robot-hold option without relying on Python ``eval``."""

    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off"}:
            return False
        raise ValueError(
            "eval_latency_hold_robot must be a boolean value, "
            f"got {value!r}"
        )
    if isinstance(value, (int, float)) and value in {0, 1}:
        return bool(value)
    raise ValueError(
        "eval_latency_hold_robot must be a boolean value, "
        f"got {value!r}"
    )


def build_latency_step_plan(
    latency_seconds: float,
    scene_timestep_seconds: float,
    *,
    residual_steps: float = 0.0,
    scale: float = 1.0,
) -> LatencyStepPlan:
    """Convert latency using floor plus a fractional-step remainder.

    A small near-integer tolerance prevents a float32 representation of a
    nominal 4 ms simulator step from turning 40 ms into 9 rather than 10 steps.
    """

    raw_latency_seconds = float(latency_seconds)
    scene_timestep_seconds = float(scene_timestep_seconds)
    residual_steps = float(residual_steps)
    scale = float(scale)

    if not math.isfinite(raw_latency_seconds) or raw_latency_seconds < 0.0:
        raise ValueError(
            "latency_seconds must be finite and non-negative, "
            f"got {latency_seconds!r}"
        )
    if not math.isfinite(scene_timestep_seconds) or scene_timestep_seconds <= 0.0:
        raise ValueError(
            "scene_timestep_seconds must be finite and positive, "
            f"got {scene_timestep_seconds!r}"
        )
    if not math.isfinite(residual_steps) or not 0.0 <= residual_steps < 1.0:
        raise ValueError(
            f"residual_steps must be finite and in [0, 1), got {residual_steps!r}"
        )
    if not math.isfinite(scale) or scale < 0.0:
        raise ValueError(f"scale must be finite and non-negative, got {scale!r}")

    scaled_latency_seconds = raw_latency_seconds * scale
    exact_steps = scaled_latency_seconds / scene_timestep_seconds + residual_steps
    nearest_whole_steps = int(round(exact_steps))
    if math.isclose(
        exact_steps,
        nearest_whole_steps,
        rel_tol=1e-7,
        abs_tol=1e-9,
    ):
        requested_whole_steps = max(0, nearest_whole_steps)
        next_residual_steps = 0.0
    else:
        requested_whole_steps = max(0, int(math.floor(exact_steps)))
        next_residual_steps = float(exact_steps - requested_whole_steps)

    return LatencyStepPlan(
        raw_latency_seconds=raw_latency_seconds,
        scaled_latency_seconds=scaled_latency_seconds,
        scene_timestep_seconds=scene_timestep_seconds,
        exact_steps_with_residual=float(exact_steps),
        requested_whole_steps=requested_whole_steps,
        residual_steps=next_residual_steps,
    )


def extract_model_inference_latency_ms(model: Any) -> float | None:
    """Read CUDA-synchronized inference latency exposed by supported policies."""

    metadata = getattr(model, "last_action_metadata", None)
    if not isinstance(metadata, dict):
        return None

    inference_metadata = metadata.get("inference")
    if isinstance(inference_metadata, dict):
        latency_ms = inference_metadata.get("latency_ms")
    else:
        latency_ms = metadata.get("latency_ms")

    if latency_ms is None:
        return None
    latency_ms = float(latency_ms)
    if not math.isfinite(latency_ms) or latency_ms < 0.0:
        raise ValueError(f"Invalid model inference latency: {latency_ms!r}")
    return latency_ms


def resolve_policy_latency_ms(
    *,
    mode: Any,
    source: Any,
    fixed_latency_ms: float,
    model: Any,
    wall_clock_ms: float,
) -> tuple[float | None, str, float | None]:
    """Resolve the latency charged for one fresh policy prediction."""

    mode = validate_latency_mode(mode)
    if mode == "none":
        return None, "disabled", None

    if mode == "fixed_catchup":
        fixed_latency_ms = float(fixed_latency_ms)
        if not math.isfinite(fixed_latency_ms) or fixed_latency_ms < 0.0:
            raise ValueError(
                "eval_latency_fixed_ms must be finite and non-negative, "
                f"got {fixed_latency_ms!r}"
            )
        return fixed_latency_ms, "fixed", None

    wall_clock_ms = float(wall_clock_ms)
    if not math.isfinite(wall_clock_ms) or wall_clock_ms < 0.0:
        raise ValueError(
            f"wall_clock_ms must be finite and non-negative, got {wall_clock_ms!r}"
        )

    model_latency_ms = extract_model_inference_latency_ms(model)
    source = validate_latency_source(source)
    if source in {"model_metadata", "auto"} and model_latency_ms is not None:
        return model_latency_ms, "model_metadata", model_latency_ms
    fallback_source = "wall_clock" if source == "wall_clock" else "wall_clock_fallback"
    return wall_clock_ms, fallback_source, model_latency_ms
