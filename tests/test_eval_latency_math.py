from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "envs/eval_latency.py"
SPEC = importlib.util.spec_from_file_location("dynamicmanip_eval_latency", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
eval_latency = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = eval_latency
SPEC.loader.exec_module(eval_latency)


class FakeModel:
    def __init__(self, latency_ms: float | None) -> None:
        self.last_action_metadata = (
            None
            if latency_ms is None
            else {"inference": {"mode": "test", "latency_ms": latency_ms}}
        )


def test_default_eval_latency_mode_is_measured_catchup() -> None:
    assert eval_latency.DEFAULT_EVAL_LATENCY_MODE == "measured_catchup"


def test_nominal_latency_converts_to_expected_scene_steps() -> None:
    plan_40 = eval_latency.build_latency_step_plan(0.040, 1.0 / 250.0)
    plan_100 = eval_latency.build_latency_step_plan(0.100, 1.0 / 250.0)

    assert plan_40.requested_whole_steps == 10
    assert plan_100.requested_whole_steps == 25
    assert plan_40.residual_steps == 0.0
    assert plan_100.residual_steps == 0.0


def test_float32_like_timestep_does_not_lose_nominal_steps() -> None:
    float32_like_timestep = 0.004000000189989805
    plan = eval_latency.build_latency_step_plan(0.040, float32_like_timestep)

    assert plan.requested_whole_steps == 10
    assert plan.residual_steps == 0.0


def test_long_nominal_latency_keeps_float32_timestep_mapping() -> None:
    plan = eval_latency.build_latency_step_plan(600.0, 0.004000000189989805)

    assert plan.requested_whole_steps == 150_000
    assert plan.residual_steps == 0.0


def test_fractional_steps_accumulate_across_predictions() -> None:
    first = eval_latency.build_latency_step_plan(0.003, 1.0 / 250.0)
    second = eval_latency.build_latency_step_plan(
        0.003,
        1.0 / 250.0,
        residual_steps=first.residual_steps,
    )

    assert first.requested_whole_steps == 0
    assert first.residual_steps == pytest.approx(0.75)
    assert second.requested_whole_steps == 1
    assert second.residual_steps == pytest.approx(0.5)


def test_latency_source_prefers_model_metadata_and_falls_back() -> None:
    model = FakeModel(40.0)
    resolved = eval_latency.resolve_policy_latency_ms(
        mode="measured_catchup",
        source="model_metadata",
        fixed_latency_ms=0.0,
        model=model,
        wall_clock_ms=77.0,
    )
    assert resolved == (40.0, "model_metadata", 40.0)

    fallback = eval_latency.resolve_policy_latency_ms(
        mode="measured_catchup",
        source="auto",
        fixed_latency_ms=0.0,
        model=FakeModel(None),
        wall_clock_ms=77.0,
    )
    assert fallback == (77.0, "wall_clock_fallback", None)


def test_disabled_and_fixed_modes_do_not_depend_on_model_metadata() -> None:
    invalid_model = FakeModel(float("nan"))
    disabled = eval_latency.resolve_policy_latency_ms(
        mode="none",
        source="model_metadata",
        fixed_latency_ms=0.0,
        model=invalid_model,
        wall_clock_ms=float("nan"),
    )
    fixed = eval_latency.resolve_policy_latency_ms(
        mode="fixed_catchup",
        source="model_metadata",
        fixed_latency_ms=40.0,
        model=invalid_model,
        wall_clock_ms=float("nan"),
    )

    assert disabled == (None, "disabled", None)
    assert fixed == (40.0, "fixed", None)


def test_invalid_latency_configuration_is_rejected() -> None:
    with pytest.raises(ValueError, match="eval_latency_mode"):
        eval_latency.validate_latency_mode("unknown")
    with pytest.raises(ValueError, match="scene_timestep_seconds"):
        eval_latency.build_latency_step_plan(0.040, 0.0)
    with pytest.raises(ValueError, match="residual_steps"):
        eval_latency.build_latency_step_plan(
            0.040,
            1.0 / 250.0,
            residual_steps=1.0,
        )


def test_robot_hold_boolean_parser_accepts_shell_values() -> None:
    assert eval_latency.parse_latency_hold_robot("true") is True
    assert eval_latency.parse_latency_hold_robot("False") is False
    assert eval_latency.parse_latency_hold_robot(1) is True
    assert eval_latency.parse_latency_hold_robot(0) is False
    with pytest.raises(ValueError, match="eval_latency_hold_robot"):
        eval_latency.parse_latency_hold_robot("sometimes")
