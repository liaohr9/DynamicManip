from __future__ import annotations

import sys
import types

import numpy as np

from envs._base_task import Base_Task
from envs.whack_mole import whack_mole
from script.eval_policy import resolve_eval_latency_mode, run_policy_rollout


class FakeScene:
    def __init__(self, timestep: float = 1.0 / 250.0) -> None:
        self.timestep = float(timestep)
        self.step_count = 0

    def get_timestep(self) -> float:
        return self.timestep

    def step(self) -> None:
        self.step_count += 1


class FakeRobot:
    def __init__(self) -> None:
        self.left = np.array([0.1, 0.2, 0.3], dtype=np.float64)
        self.right = np.array([-0.1, -0.2, 0.4], dtype=np.float64)
        self.arm_hold_calls = 0
        self.gripper_hold_calls = 0

    def get_left_arm_jointState(self) -> list[float]:
        return self.left.tolist()

    def get_right_arm_jointState(self) -> list[float]:
        return self.right.tolist()

    def set_arm_joints(self, qpos, velocity, arm_name: str) -> None:
        del arm_name
        assert np.asarray(qpos).shape == np.asarray(velocity).shape
        self.arm_hold_calls += 1

    def set_gripper(self, value: float, arm_name: str) -> None:
        del value, arm_name
        self.gripper_hold_calls += 1


def make_base_env(*, max_steps: int = 0, hold_robot: bool = True) -> Base_Task:
    env = Base_Task.__new__(Base_Task)
    env.scene = FakeScene()
    env.robot = FakeRobot()
    env.info = {}
    env.eval_save_dir = None
    env.eval_done = False
    env.plan_success = True
    env.scene_step_count = 0
    env.scene_step_counter_enabled = False
    env.take_action_cnt = 0
    env.test_num = 0
    env.eval_latency_mode = "fixed_catchup"
    env.eval_latency_source = "model_metadata"
    env.eval_latency_scale = 1.0
    env.eval_latency_fixed_ms = 0.0
    env.eval_latency_max_steps = int(max_steps)
    env.eval_latency_hold_robot = bool(hold_robot)
    env.eval_latency_catchup_active = False
    env.eval_latency_event_count = 0
    env.eval_latency_total_requested_seconds = 0.0
    env.eval_latency_total_applied_scene_steps = 0
    env.eval_latency_total_dropped_scene_steps = 0
    env.eval_latency_last_event = None
    env._eval_latency_step_residual = 0.0
    env.eval_success_hold_remaining = 0
    return env


def test_existing_evaluator_defaults_to_measured_catchup() -> None:
    assert resolve_eval_latency_mode({}) == "measured_catchup"


def test_base_environment_advances_and_holds_robot() -> None:
    env = make_base_env()
    event_40 = env.advance_eval_latency(0.040, source="fixed")
    event_100 = env.advance_eval_latency(0.100, source="fixed")

    assert event_40["applied_steps"] == 10
    assert event_100["applied_steps"] == 25
    assert env.scene.step_count == 35
    assert env.scene_step_count == 35
    assert env.robot.arm_hold_calls == 4
    assert env.robot.gripper_hold_calls == 4


def test_base_environment_records_step_cap() -> None:
    env = make_base_env(max_steps=5, hold_robot=False)
    event = env.advance_eval_latency(0.040, source="fixed")

    assert event["requested_whole_steps"] == 10
    assert event["applied_steps"] == 5
    assert event["cap_dropped_steps"] == 5


class FakeRolloutEnv:
    def __init__(self, latency_mode: str = "fixed_catchup") -> None:
        self.take_action_cnt = 0
        self.step_lim = 4
        self.eval_done = False
        self.plan_success = True
        self.eval_latency_mode = latency_mode
        self.eval_latency_source = "model_metadata"
        self.eval_latency_fixed_ms = 40.0
        self.latency_events: list[float] = []
        self.actions: list[np.ndarray] = []
        self.observation_count = 0

    def get_policy_eval_dt(self) -> float:
        return 0.1

    def get_obs(self) -> dict[str, int]:
        self.observation_count += 1
        return {"observation": self.observation_count}

    def advance_eval_latency(self, latency_seconds: float, **metadata) -> dict[str, float]:
        del metadata
        self.latency_events.append(float(latency_seconds))
        return {"applied_steps": 10, "residual_steps": 0.0}

    def take_action_fixed_dt(self, action, dt: float) -> None:
        assert dt == 0.1
        self.actions.append(np.asarray(action))
        self.take_action_cnt += 1


def test_action_chunk_latency_is_charged_only_for_fresh_predictions() -> None:
    module_name = "_dynamicmanip_fake_latency_policy"
    policy_module = types.ModuleType(module_name)
    predict_calls: list[int] = []
    update_calls: list[int] = []

    def update_model_obs(model, observation, task_env) -> None:
        del model, task_env
        update_calls.append(int(observation["observation"]))

    def predict_actions(model, observation):
        del model, observation
        predict_calls.append(len(predict_calls))
        return np.array([[1.0], [2.0]], dtype=np.float64)

    policy_module.update_model_obs = update_model_obs
    policy_module.predict_actions = predict_actions
    sys.modules[module_name] = policy_module
    try:
        env = FakeRolloutEnv()
        run_policy_rollout(env, object(), module_name, "fixed_scene_dt")
    finally:
        sys.modules.pop(module_name, None)

    assert len(predict_calls) == 2
    assert len(env.latency_events) == 2
    assert env.latency_events == [0.040, 0.040]
    assert len(env.actions) == 4
    assert len(update_calls) == 4


def test_latency_mode_none_preserves_rollout_without_catchup() -> None:
    module_name = "_dynamicmanip_fake_no_latency_policy"
    policy_module = types.ModuleType(module_name)

    def update_model_obs(model, observation, task_env) -> None:
        del model, observation, task_env

    def predict_actions(model, observation):
        del model, observation
        return np.array([[1.0], [2.0]], dtype=np.float64)

    policy_module.update_model_obs = update_model_obs
    policy_module.predict_actions = predict_actions
    sys.modules[module_name] = policy_module
    try:
        env = FakeRolloutEnv(latency_mode="none")
        run_policy_rollout(env, object(), module_name, "fixed_scene_dt")
    finally:
        sys.modules.pop(module_name, None)

    assert env.latency_events == []
    assert len(env.actions) == 4


def test_whack_mole_supports_fixed_dt_scheduler_path() -> None:
    assert "take_action_fixed_dt" in whack_mole.__dict__
