import sys
import os
import subprocess
import time

sys.path.append("./")
sys.path.append(f"./policy")
sys.path.append("./description/utils")
from envs import CONFIGS_PATH
from envs.eval_latency import (
    DEFAULT_EVAL_LATENCY_MODE,
    resolve_policy_latency_ms,
    validate_latency_mode,
)
from envs.utils.create_actor import UnStableError

import numpy as np
from pathlib import Path
from collections import deque
import traceback

import yaml
import json
from datetime import datetime
import importlib
import argparse
import pdb

from generate_episode_instructions import *

current_file_path = os.path.abspath(__file__)
parent_directory = os.path.dirname(current_file_path)


def _extract_instruction_episode_params(episode_info):
    if not isinstance(episode_info, dict):
        return {}

    info = episode_info.get("info", {})
    if not isinstance(info, dict):
        return {}

    episode_params = {}
    for key, value in info.items():
        if not (isinstance(key, str) and key.startswith("{") and key.endswith("}")):
            continue
        if isinstance(value, (dict, list, tuple, set)):
            continue
        if value is None:
            continue
        episode_params[key] = str(value)

    return episode_params


def _eval_trace(enabled, tag, **kwargs):
    if not enabled:
        return
    timestamp = datetime.now().strftime("%H:%M:%S")
    detail = " ".join(f"{key}={value}" for key, value in kwargs.items())
    if detail:
        print(f"[eval-trace {timestamp}] {tag} {detail}", flush=True)
    else:
        print(f"[eval-trace {timestamp}] {tag}", flush=True)


def class_decorator(task_name):
    envs_module = importlib.import_module(f"envs.{task_name}")
    try:
        env_class = getattr(envs_module, task_name)
        env_instance = env_class()
    except:
        raise SystemExit("No Task")
    return env_instance


def eval_function_decorator(policy_name, model_name):
    try:
        policy_model = importlib.import_module(policy_name)
        return getattr(policy_model, model_name)
    except ImportError as e:
        raise e

def get_camera_config(camera_type):
    camera_config_path = os.path.join(parent_directory, "../task_config/_camera_config.yml")

    assert os.path.isfile(camera_config_path), "task config file is missing"

    with open(camera_config_path, "r", encoding="utf-8") as f:
        args = yaml.load(f.read(), Loader=yaml.FullLoader)

    assert camera_type in args, f"camera {camera_type} is not defined"
    return args[camera_type]


def resolve_eval_timing_mode(task_name, args):
    mode = args.get("eval_timing_mode")
    policy_name = args.get("policy_name", "")

    # 高速动态任务使用高频推理
    # 使用环境变量设置 action chunk大小：export LOOPBREAKER_RDT_CHUNK_SIZE=4
    if mode is None:
        # Dynamic tasks need fixed_scene_dt for correct physics
        dynamic_task_names = {
            "beat_block",
            "block_ball",
            "catch_box",
            "moving_box",
            "whack_mole",
        }
        if task_name in dynamic_task_names:
            return "fixed_scene_dt"
        return "legacy_action_step"
    mode = str(mode)
    if mode not in {"fixed_scene_dt", "legacy_action_step"}:
        raise ValueError(f"Unsupported eval_timing_mode: {mode}")
    return mode


def normalize_action_chunk(actions):
    if actions is None:
        return []
    if isinstance(actions, (list, tuple)):
        if len(actions) == 0:
            return []
        first = np.asarray(actions[0])
        if first.ndim == 0:
            return [np.asarray(actions, dtype=np.float64)]
        return [np.asarray(action, dtype=np.float64) for action in actions]
    action_array = np.asarray(actions, dtype=np.float64)
    if action_array.ndim == 1:
        return [action_array]
    return [np.asarray(action, dtype=np.float64) for action in action_array]


def resolve_eval_latency_mode(args):
    return validate_latency_mode(
        args.get("eval_latency_mode", DEFAULT_EVAL_LATENCY_MODE)
    )


def _synchronize_cuda_for_latency():
    """Synchronize the visible CUDA device for end-to-end wall-clock timing."""
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def run_policy_rollout(TASK_ENV, model, policy_name, timing_mode, trace_enabled=False, trace_context=None):
    trace_context = dict(trace_context or {})
    latency_mode = validate_latency_mode(
        getattr(TASK_ENV, "eval_latency_mode", DEFAULT_EVAL_LATENCY_MODE)
    )
    if latency_mode != "none" and timing_mode != "fixed_scene_dt":
        raise ValueError(
            "Latency-aware evaluation requires eval_timing_mode=fixed_scene_dt, "
            f"got {timing_mode!r}"
        )
    if timing_mode == "fixed_scene_dt":
        policy_module = importlib.import_module(policy_name)
        predict_actions = getattr(policy_module, "predict_actions", None)
        update_model_obs = getattr(policy_module, "update_model_obs", None)
        if not callable(predict_actions) or not callable(update_model_obs):
            raise AttributeError(
                f"Policy {policy_name} does not provide predict_actions/update_model_obs for fixed_scene_dt"
            )

        action_buffer = deque()
        eval_dt = float(TASK_ENV.get_policy_eval_dt())
        while TASK_ENV.take_action_cnt < TASK_ENV.step_lim:
            trace_step = int(TASK_ENV.take_action_cnt)
            if trace_enabled and trace_step < 3:
                _eval_trace(True, "policy_get_obs_begin", step=trace_step, **trace_context)
            observation = TASK_ENV.get_obs()
            if trace_enabled and trace_step < 3:
                _eval_trace(True, "policy_get_obs_done", step=trace_step, **trace_context)
                _eval_trace(True, "policy_update_obs_begin", step=trace_step, **trace_context)
            update_model_obs(model, observation, TASK_ENV)
            if trace_enabled and trace_step < 3:
                _eval_trace(True, "policy_update_obs_done", step=trace_step, **trace_context)
            if not action_buffer:
                if trace_enabled and trace_step < 3:
                    _eval_trace(True, "policy_predict_begin", step=trace_step, dt=round(eval_dt, 6), **trace_context)
                if latency_mode == "measured_catchup":
                    _synchronize_cuda_for_latency()
                predict_start_time = time.perf_counter()
                raw_predicted_actions = predict_actions(model, observation)
                if latency_mode == "measured_catchup":
                    _synchronize_cuda_for_latency()
                wall_clock_ms = (time.perf_counter() - predict_start_time) * 1000.0
                predicted_actions = normalize_action_chunk(raw_predicted_actions)
                if len(predicted_actions) == 0:
                    raise ValueError(f"Policy {policy_name} returned an empty action chunk")
                action_buffer.extend(predicted_actions)
                latency_ms, latency_source, model_latency_ms = resolve_policy_latency_ms(
                    mode=latency_mode,
                    source=getattr(TASK_ENV, "eval_latency_source", "model_metadata"),
                    fixed_latency_ms=getattr(TASK_ENV, "eval_latency_fixed_ms", 0.0),
                    model=model,
                    wall_clock_ms=wall_clock_ms,
                )
                if latency_ms is not None:
                    advance_latency = getattr(TASK_ENV, "advance_eval_latency", None)
                    if not callable(advance_latency):
                        raise AttributeError(
                            f"Environment {type(TASK_ENV).__name__} does not provide "
                            "advance_eval_latency()"
                        )
                    latency_event = advance_latency(
                        latency_ms / 1000.0,
                        source=latency_source,
                        wall_clock_ms=wall_clock_ms,
                        model_latency_ms=model_latency_ms,
                    )
                    if trace_enabled and trace_step < 3:
                        _eval_trace(
                            True,
                            "policy_latency_catchup",
                            step=trace_step,
                            source=latency_source,
                            latency_ms=round(float(latency_ms), 3),
                            applied_steps=latency_event["applied_steps"],
                            residual_steps=round(latency_event["residual_steps"], 6),
                            **trace_context,
                        )
                if trace_enabled and trace_step < 3:
                    _eval_trace(
                        True,
                        "policy_predict_done",
                        step=trace_step,
                        chunk_size=len(predicted_actions),
                        wall_clock_ms=round(wall_clock_ms, 3),
                        model_latency_ms=(
                            None
                            if model_latency_ms is None
                            else round(model_latency_ms, 3)
                        ),
                        **trace_context,
                    )
                if getattr(TASK_ENV, "eval_done", False) or not getattr(TASK_ENV, "plan_success", True):
                    break
            action = action_buffer.popleft()
            if trace_enabled and trace_step < 3:
                _eval_trace(True, "policy_action_begin", step=trace_step, buffer_remaining=len(action_buffer), **trace_context)
            TASK_ENV.take_action_fixed_dt(action, dt=eval_dt)
            if trace_enabled and trace_step < 3:
                _eval_trace(
                    True,
                    "policy_action_done",
                    step=trace_step,
                    buffer_remaining=len(action_buffer),
                    eval_done=getattr(TASK_ENV, "eval_done", False),
                    eval_success=getattr(TASK_ENV, "eval_success", False),
                    **trace_context,
                )
            if getattr(TASK_ENV, "eval_done", False):
                break
        return

    eval_func = eval_function_decorator(policy_name, "eval")
    while TASK_ENV.take_action_cnt < TASK_ENV.step_lim:
        trace_step = int(TASK_ENV.take_action_cnt)
        if trace_enabled and trace_step < 3:
            _eval_trace(True, "policy_get_obs_begin", step=trace_step, **trace_context)
        observation = TASK_ENV.get_obs()
        if trace_enabled and trace_step < 3:
            _eval_trace(True, "policy_get_obs_done", step=trace_step, **trace_context)
            _eval_trace(True, "policy_eval_begin", step=trace_step, **trace_context)
        eval_func(TASK_ENV, model, observation)
        if trace_enabled and trace_step < 3:
            _eval_trace(
                True,
                "policy_eval_done",
                step=trace_step,
                eval_done=getattr(TASK_ENV, "eval_done", False),
                eval_success=getattr(TASK_ENV, "eval_success", False),
                **trace_context,
            )
        if getattr(TASK_ENV, "eval_done", False):
            break


def get_embodiment_config(robot_file):
    robot_config_file = os.path.join(robot_file, "config.yml")
    with open(robot_config_file, "r", encoding="utf-8") as f:
        embodiment_args = yaml.load(f.read(), Loader=yaml.FullLoader)
    return embodiment_args


def main(usr_args):
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    task_name = usr_args["task_name"]
    result_task_name = usr_args.get("result_task_name", task_name)
    task_config = usr_args["task_config"]
    ckpt_setting = usr_args["ckpt_setting"]
    checkpoint_num = usr_args['checkpoint_num']
    policy_name = usr_args["policy_name"]
    instruction_type = usr_args["instruction_type"]
    exp_tag = usr_args.get("exp_tag", "test")


    save_dir = None
    video_save_dir = None
    video_size = None

    get_model = eval_function_decorator(policy_name, "get_model")

    with open(f"./task_config/{task_config}.yml", "r", encoding="utf-8") as f:
        args = yaml.load(f.read(), Loader=yaml.FullLoader)

    args['task_name'] = task_name
    args["task_config"] = task_config
    args["ckpt_setting"] = ckpt_setting
    args["dont_stop"] = usr_args.get("dont_stop", False)  # Pass dont_stop parameter
    args["eval_trace"] = bool(usr_args.get("eval_trace", False))
    args["eval_test_num"] = int(usr_args.get("eval_test_num", 100))
    args["eval_ee_log"] = bool(args.get("eval_ee_log", usr_args.get("eval_ee_log", True)))
    args["eval_ee_log_fps"] = args.get("eval_ee_log_fps", usr_args.get("eval_ee_log_fps", None))
    env_runtime_override_keys = {
        "eval_first_spawn_wait_scene_steps",
        "eval_second_spawn_wait_scene_steps",
        "eval_third_spawn_wait_scene_steps",
        "eval_ee_log",
        "eval_ee_log_fps",
        "eval_video_log",
        "eval_timing_mode",
        "eval_latency_mode",
        "eval_latency_source",
        "eval_latency_scale",
        "eval_latency_fixed_ms",
        "eval_latency_max_steps",
        "eval_latency_hold_robot",
    }
    for key in env_runtime_override_keys:
        if key in usr_args.get("_cli_overrides", {}):
            args[key] = usr_args["_cli_overrides"][key]

    # pi0不需要使用点云，强行关闭
    if usr_args.get("policy_name") == 'pi0':
        args['data_type']['pointcloud'] = False

    embodiment_type = args.get("embodiment")
    embodiment_config_path = os.path.join(CONFIGS_PATH, "_embodiment_config.yml")

    with open(embodiment_config_path, "r", encoding="utf-8") as f:
        _embodiment_types = yaml.load(f.read(), Loader=yaml.FullLoader)

    def get_embodiment_file(embodiment_type):
        robot_file = _embodiment_types[embodiment_type]["file_path"]
        if robot_file is None:
            raise "No embodiment files"
        return robot_file

    with open(CONFIGS_PATH + "_camera_config.yml", "r", encoding="utf-8") as f:
        _camera_config = yaml.load(f.read(), Loader=yaml.FullLoader)

    head_camera_type = args["camera"]["head_camera_type"]
    args["head_camera_h"] = _camera_config[head_camera_type]["h"]
    args["head_camera_w"] = _camera_config[head_camera_type]["w"]

    if len(embodiment_type) == 1:
        args["left_robot_file"] = get_embodiment_file(embodiment_type[0])
        args["right_robot_file"] = get_embodiment_file(embodiment_type[0])
        args["dual_arm_embodied"] = True
    elif len(embodiment_type) == 3:
        args["left_robot_file"] = get_embodiment_file(embodiment_type[0])
        args["right_robot_file"] = get_embodiment_file(embodiment_type[1])
        args["embodiment_dis"] = embodiment_type[2]
        args["dual_arm_embodied"] = False
    else:
        raise "embodiment items should be 1 or 3"

    args["left_embodiment_config"] = get_embodiment_config(args["left_robot_file"])
    args["right_embodiment_config"] = get_embodiment_config(args["right_robot_file"])

    if len(embodiment_type) == 1:
        embodiment_name = str(embodiment_type[0])
    else:
        embodiment_name = str(embodiment_type[0]) + "+" + str(embodiment_type[1])

    save_dir = Path(f"eval_result/{result_task_name}/{policy_name}/{exp_tag}_{str(checkpoint_num)}/{current_time}")
    save_dir.mkdir(parents=True, exist_ok=True)
    args["eval_save_dir"] = str(save_dir)
    usr_args["eval_save_dir"] = str(save_dir)

    if args["eval_video_log"]:
        video_save_dir = save_dir
        camera_config = get_camera_config(args["camera"]["head_camera_type"])
        video_size = str(camera_config["w"]) + "x" + str(camera_config["h"])
        video_save_dir.mkdir(parents=True, exist_ok=True)
        args["eval_video_save_dir"] = video_save_dir

    # output camera config
    print("============= Config =============\n")
    print("\033[95mMessy Table:\033[0m " + str(args["domain_randomization"]["cluttered_table"]))
    print("\033[95mRandom Background:\033[0m " + str(args["domain_randomization"]["random_background"]))
    if args["domain_randomization"]["random_background"]:
        print(" - Clean Background Rate: " + str(args["domain_randomization"]["clean_background_rate"]))
    print("\033[95mRandom Light:\033[0m " + str(args["domain_randomization"]["random_light"]))
    if args["domain_randomization"]["random_light"]:
        print(" - Crazy Random Light Rate: " + str(args["domain_randomization"]["crazy_random_light_rate"]))
    print("\033[95mRandom Table Height:\033[0m " + str(args["domain_randomization"]["random_table_height"]))
    print("\033[95mRandom Head Camera Distance:\033[0m " + str(args["domain_randomization"]["random_head_camera_dis"]))

    print("\033[94mHead Camera Config:\033[0m " + str(args["camera"]["head_camera_type"]) + f", " +
          str(args["camera"]["collect_head_camera"]))
    print("\033[94mWrist Camera Config:\033[0m " + str(args["camera"]["wrist_camera_type"]) + f", " +
          str(args["camera"]["collect_wrist_camera"]))
    print("\033[94mEmbodiment Config:\033[0m " + embodiment_name)
    print("\033[94mDont Stop Mode:\033[0m " + str(args.get("dont_stop", False)))
    timing_mode = resolve_eval_timing_mode(task_name, args)
    latency_mode = resolve_eval_latency_mode(args)
    if latency_mode != "none" and timing_mode != "fixed_scene_dt":
        raise ValueError(
            "Latency-aware evaluation requires eval_timing_mode=fixed_scene_dt, "
            f"got {timing_mode!r}"
        )
    args["eval_timing_mode"] = timing_mode
    args["eval_latency_mode"] = latency_mode
    print("\033[94mEval Timing Mode:\033[0m " + str(timing_mode))
    print("\033[94mEval Latency Mode:\033[0m " + str(latency_mode))
    print("\033[94mEval Latency Source:\033[0m " + str(args.get("eval_latency_source", "model_metadata")))
    print("\033[94mEval Latency Scale:\033[0m " + str(args.get("eval_latency_scale", 1.0)))
    print("\033[94mEval Latency Fixed Ms:\033[0m " + str(args.get("eval_latency_fixed_ms", 0.0)))
    print("\033[94mEval Latency Max Steps:\033[0m " + str(args.get("eval_latency_max_steps", 0)))
    print("\033[94mEval Latency Hold Robot:\033[0m " + str(args.get("eval_latency_hold_robot", True)))
    print("\n==================================")

    TASK_ENV = class_decorator(args["task_name"])
    args["policy_name"] = policy_name
    usr_args["left_arm_dim"] = len(args["left_embodiment_config"]["arm_joints_name"][0])
    usr_args["right_arm_dim"] = len(args["right_embodiment_config"]["arm_joints_name"][1])

    seed = usr_args["seed"]

    st_seed = 100000 * (1 + seed)
    suc_nums = []
    test_num = int(args.get("eval_test_num", 100))
    topk = 1

    model = get_model(usr_args)
    st_seed, suc_num, success_episodes, failure_episodes, loop_info, loop_succ_episode_list, loop_fail_episode_list, history_loop_time, avg_successful_hits, avg_hit_count \
                    = eval_policy(task_name,
                                   TASK_ENV,
                                   args,
                                   model,
                                   st_seed,
                                   test_num=test_num,
                                   video_size=video_size,
                                   instruction_type=instruction_type)
    suc_nums.append(suc_num)

    topk_success_rate = sorted(suc_nums, reverse=True)[:topk]

    file_path = os.path.join(save_dir, f"_result.txt")
    with open(file_path, "w") as file:
        file.write(f"Timestamp: {current_time}\n\n")
        file.write(f"Eval Timing Mode: {timing_mode}\n\n")
        file.write(f"Eval Latency Mode: {latency_mode}\n\n")
        file.write(f"Eval Latency Source: {args.get('eval_latency_source', 'model_metadata')}\n\n")
        file.write(f"Eval Latency Scale: {args.get('eval_latency_scale', 1.0)}\n\n")
        file.write(f"Eval Latency Fixed Ms: {args.get('eval_latency_fixed_ms', 0.0)}\n\n")
        file.write(f"Eval Latency Max Steps: {args.get('eval_latency_max_steps', 0)}\n\n")
        file.write(f"Eval Latency Hold Robot: {args.get('eval_latency_hold_robot', True)}\n\n")
        file.write("Eval Latency Rounding: accumulated_remainder_floor\n\n")
        file.write(f"Instruction Type: {instruction_type}\n\n")
        # file.write(str(task_reward) + '\n')
        file.write("\n".join(map(str, np.array(suc_nums) / test_num)))

        # 添加成功和失败的episode序号记录
        file.write(f"mission metrics\n")
        file.write(f"\n\nSuccess Rate: {suc_num}/{test_num} = {suc_num/test_num*100:.1f}%\n")
        file.write(f"\nSuccessful Episodes ({len(success_episodes)}):\n")
        file.write(", ".join(map(str, success_episodes)))
        file.write(f"\n\nAverage Successful Hits: {avg_successful_hits:.1f}/{avg_hit_count}\n")

        file.write(f"\n\nLoop Mission metrics\n")
        loop_succ_num = len(loop_succ_episode_list)
        file.write(f"\nLoop Success Rate: {loop_succ_num}/{test_num} = {loop_succ_num/test_num*100:.2f}%\n")
        file.write(f"\nLoop Successful Episodes ({len(loop_succ_episode_list)}):\n")
        file.write(", ".join(map(str, loop_succ_episode_list)))
        file.write(f"\n\nLoop Failed Episodes ({len(loop_fail_episode_list)}):\n")
        file.write(", ".join(map(str, loop_fail_episode_list)))
        file.write(f"\n\nHistory Loop Times:\n")
        file.write(", ".join(map(str, history_loop_time)))

        valid_history_loop_time = [
            loop_time for loop_time in history_loop_time
            if loop_time is not None
        ]
        if len(valid_history_loop_time) > 0:
            mean_loop = np.mean(valid_history_loop_time)
            std_loop = np.std(valid_history_loop_time)
            file.write(f"\n\nHistory Loop Times Mean: {mean_loop:.2f}, Std: {std_loop:.2f}\n")
        elif len(history_loop_time) > 0:
            file.write("\n\nHistory Loop Times Mean: N/A, Std: N/A\n")

    print(f"Data has been saved to {file_path}")
    # return task_reward

    # ------------- loop --------------
    if len(loop_info) > 0:
        loop_file_path = os.path.join(save_dir, f"_loop_detail.txt")
        # 打开文件时指定utf-8编码，支持非ASCII字符
        with open(loop_file_path, "w", encoding="utf-8") as file:
            for idx, info in enumerate(loop_info):
                file.write(f"Episode {idx + 1}:\n")
                for key, value in info.items():
                    file.write(f"{key}: {value}\n")
                file.write("\n")
        print(f"Loop metric data has been saved to {loop_file_path}")
    # ------------- loop --------------

def eval_morse_sos_policy(task_name,
                TASK_ENV,
                args,
                model,
                st_seed,
                test_num=100,
                video_size=None,
                instruction_type=None):
    print(f"\033[34mTask Name: {args['task_name']}\033[0m")
    print(f"\033[34mPolicy Name: {args['policy_name']}\033[0m")
    test_num=100
    expert_check = bool(args.get("expert_check", False))
    TASK_ENV.suc = 0
    TASK_ENV.test_num = 0

    now_id = 0
    succ_seed = 0
    eval_success_count = 0
    total_successful_hits = 0
    task_succ_episode_list = []
    task_fail_episode_list = []
    loop_succ_episode_list = []
    loop_fail_episode_list = []
    history_loop_time = []

    # ------------- loop --------------
    print(f"use fixed loop times")
    loop_times = [9] # 为了统一，也用列表存储
    print(f"loop times: {loop_times}")

    # 一个装字典的列表
    loop_info: list[dict] = []
    # ------------- loop --------------

    policy_name = args["policy_name"]
    reset_func = eval_function_decorator(policy_name, "reset_model")
    timing_mode = resolve_eval_timing_mode(args["task_name"], args)
    args["eval_timing_mode"] = timing_mode

    now_seed = st_seed
    task_total_reward = 0
    clear_cache_freq = args["clear_cache_freq"]

    args["eval_mode"] = True
    trace_enabled = bool(args.get("eval_trace", False))

    while succ_seed < test_num:
        render_freq = args["render_freq"]
        args["render_freq"] = 0

        if expert_check:
            try:
                _eval_trace(trace_enabled, "expert_setup_begin", episode=now_id, seed=now_seed)
                t_setup = time.time()
                TASK_ENV.setup_demo(now_ep_num=now_id, seed=now_seed, is_test=True, **args)
                _eval_trace(trace_enabled, "expert_setup_done", episode=now_id, seed=now_seed, seconds=round(time.time() - t_setup, 2), step_lim=getattr(TASK_ENV, "step_lim", None))
                _eval_trace(trace_enabled, "expert_play_begin", episode=now_id, seed=now_seed)
                t_play = time.time()
                episode_info = TASK_ENV.play_once()
                _eval_trace(trace_enabled, "expert_play_done", episode=now_id, seed=now_seed, seconds=round(time.time() - t_play, 2), plan_success=getattr(TASK_ENV, "plan_success", None))
                TASK_ENV.close_env()
                _eval_trace(trace_enabled, "expert_close_done", episode=now_id, seed=now_seed)
            except UnStableError as e:
                # print(" -------------")
                # print("Error: ", e)
                # print(" -------------")
                TASK_ENV.close_env()
                now_seed += 1
                args["render_freq"] = render_freq
                continue
            except Exception as e:
                stack_trace = traceback.format_exc()
                print(" -------------")
                print("Error: ", e)
                print(" -------------")
                TASK_ENV.close_env()
                now_seed += 1
                args["render_freq"] = render_freq
                print("error occurs !")
                continue

        if (not expert_check) or (TASK_ENV.plan_success and TASK_ENV.check_success()):
            succ_seed += 1
        else:
            now_seed += 1
            args["render_freq"] = render_freq
            continue

        args["render_freq"] = render_freq

        _eval_trace(trace_enabled, "policy_setup_begin", episode=now_id, seed=now_seed)
        t_policy_setup = time.time()
        TASK_ENV.setup_demo(now_ep_num=now_id, seed=now_seed, is_test=True, **args)
        _eval_trace(trace_enabled, "policy_setup_done", episode=now_id, seed=now_seed, seconds=round(time.time() - t_policy_setup, 2), step_lim=getattr(TASK_ENV, "step_lim", None))
        if not expert_check and hasattr(TASK_ENV, "_start_motion_if_needed"):
            stage_setter = getattr(TASK_ENV, "_set_stage", None)
            if callable(stage_setter):
                stage_setter("start_object_motion")
            TASK_ENV._start_motion_if_needed()
            TASK_ENV.wait(max(2.0 * TASK_ENV.scene.get_timestep(), 0.01))
        episode_info = getattr(TASK_ENV, "info", {}) if not expert_check else episode_info
        episode_info_list = [_extract_instruction_episode_params(episode_info)]
        results = generate_episode_descriptions(args["task_name"], episode_info_list, test_num)
        instruction = np.random.choice(results[0][instruction_type])

        ############ choose loop times ############
        #     用循环列表来选择本次的loop times      #
        ###########################################
        this_loop_time = 9
        print(f"Episode {now_id} | CMD Loop times: {this_loop_time}")

        instruction = instruction.replace("[num]", str(this_loop_time))

        instruction_dict = {
                            "instruction_sim": instruction,
                            "instruction": instruction}

        TASK_ENV.set_instruction(instruction=instruction_dict)  # set language instruction

        ee_traj_starter = getattr(TASK_ENV, "_start_eval_ee_trajectory_capture", None)
        if callable(ee_traj_starter):
            ee_traj_starter()

        if TASK_ENV.eval_video_path is not None:
            video_result_tag = getattr(TASK_ENV, "eval_video_result_tag", None) or "pending"
            eval_video_fps = int(getattr(TASK_ENV, "EVAL_VIDEO_FPS", 10))
            ffmpeg = subprocess.Popen(
                [
                    "ffmpeg",
                    "-y",
                    "-loglevel",
                    "error",
                    "-f",
                    "rawvideo",
                    "-pixel_format",
                    "rgb24",
                    "-video_size",
                    video_size,
                    "-framerate",
                    str(eval_video_fps),
                    "-i",
                    "-",
                    "-pix_fmt",
                    "yuv420p",
                    "-vcodec",
                    "libx264",
                    "-crf",
                    "23",
                    f"{TASK_ENV.eval_video_path}/episode{TASK_ENV.test_num}-{video_result_tag}.mp4",
                ],
                stdin=subprocess.PIPE,
            )
            TASK_ENV._set_eval_video_ffmpeg(ffmpeg)
            visual_video_starter = getattr(TASK_ENV, "_start_eval_visual_obs_video_capture", None)
            if callable(visual_video_starter):
                visual_video_starter()
            dense_video_starter = getattr(TASK_ENV, "_start_dense_eval_video_capture", None)
            if callable(dense_video_starter):
                dense_video_starter()

        succ = False
        reset_func(model)
        _eval_trace(trace_enabled, "policy_loop_begin", episode=now_id, seed=now_seed, step_lim=getattr(TASK_ENV, "step_lim", None), timing_mode=timing_mode)
        run_policy_rollout(
            TASK_ENV,
            model,
            policy_name,
            timing_mode,
            trace_enabled=trace_enabled,
            trace_context={"episode": now_id, "seed": now_seed},
        )
        # task_total_reward += TASK_ENV.episode_score
        if getattr(TASK_ENV, "eval_terminal_state", None) == "pending":
            finalizer = getattr(TASK_ENV, "_finalize_eval_result", None)
            if callable(finalizer):
                finalizer(False, "eval_loop_exited_without_terminal_state")
            else:
                TASK_ENV.eval_done = True
        if TASK_ENV.eval_video_path is not None:
            tail_writer = getattr(TASK_ENV, "append_eval_video_tail_frames", None)
            if callable(tail_writer):
                tail_writer()
            visual_video_stopper = getattr(TASK_ENV, "_stop_eval_visual_obs_video_capture", None)
            if callable(visual_video_stopper):
                visual_video_stopper()
            TASK_ENV._del_eval_video_ffmpeg()

        final_terminal_state = getattr(TASK_ENV, "eval_terminal_state", None)
        final_video_result_tag = getattr(TASK_ENV, "eval_video_result_tag", None) or ("task_success" if final_terminal_state == "success" else "task_fail" if final_terminal_state == "fail" else "pending")
        if TASK_ENV.eval_video_path is not None:
            pending_video_path = Path(TASK_ENV.eval_video_path) / f"episode{TASK_ENV.test_num}-pending.mp4"
            final_video_path = Path(TASK_ENV.eval_video_path) / f"episode{TASK_ENV.test_num}-{final_video_result_tag}.mp4"
            if pending_video_path.exists() and pending_video_path != final_video_path:
                pending_video_path.rename(final_video_path)
            visual_video_renamer = getattr(TASK_ENV, "_rename_eval_visual_obs_video", None)
            if callable(visual_video_renamer):
                visual_video_renamer()
        if hasattr(TASK_ENV, "export_episode_debug_json"):
            TASK_ENV.export_episode_debug_json()
        ee_traj_finalizer = getattr(TASK_ENV, "_finalize_eval_ee_trajectory_capture", None)
        if callable(ee_traj_finalizer):
            ee_traj_finalizer()

        if final_terminal_state == "success":
            succ = True
        elif final_terminal_state == "fail":
            succ = False
        else:
            succ = bool(TASK_ENV.eval_success)

        total_successful_hits += int(getattr(TASK_ENV, "successful_hits", 0))

        if succ:
            eval_success_count += 1
            task_succ_episode_list.append(now_id)
            print("\033[92mSuccess!\033[0m")
        else:
            task_fail_episode_list.append(now_id)
            print("\033[91mFail!\033[0m")
        TASK_ENV.suc = eval_success_count

        now_id += 1

        # ------------- loop --------------
        _loop_info: dict = TASK_ENV.analyze_loop_metric()
        actual_loop_time = None
        loop_succ = False

        # 用作最后的保存
        if _loop_info is not None:
            loop_info.append(_loop_info)

            # 提取loop信息，以判断本次循环任务是否成功
            actual_loop_time = _loop_info.get("loop_times", None)
            loop_succ = this_loop_time == actual_loop_time

            print(f"\033[93mLoop Metric | Detected Loops: {_loop_info.get('loop_times', None)} | Expected Loops: {this_loop_time} | Result: {'Success' if loop_succ else 'Fail'}\033[0m")
        else:
            print(f"\033[93mLoop Metric | Skipped because analyze_loop_metric() returned None\033[0m")
        # ------------- loop --------------

        # ------------- wavelength --------------

        # 仅当loop任务成功时，才进行波长任务的评估
        wavelen_succ = False
        if loop_succ:
            # 提取wavelength信息
            """
                wave_info = {
                    "wavelengths": List[float],  # 所有检测到的波长
                    "wave_num": int,             # 检测到的波数量
                    "top_3_waves": {              # 波长最大的三个波
                        "order": List[int],      # 这三个波的编号
                        "length": List[float],   # 这三个波的波长
                    },
                    "lower_3_waves": {           # 波长最小的三个波
                        "order": List[int],      # 这三个波的编号
                        "length": List[float],   # 这三个波的波长
                    },
                    "middle_3_waves":          # 中间的三个波
                    {
                        "order": List[int],       # 该波的编号
                        "length": List[float],    # 该波的波长
                    }
            """
            wave_info = _loop_info.get("wave_info", None)
            top_3_waves = wave_info["top_3_waves"]
            lower_3_waves = wave_info["lower_3_waves"]
            middle_3_waves = wave_info["middle_3_waves"]
            morse_code = [] # 长度为9的list，存储每个波的长短信息，1为长波，0为短波

            for i in range(9):
                if i in top_3_waves["order"]:
                    morse_code.append(1)
                elif i in lower_3_waves["order"]:
                    morse_code.append(0)
                else:
                    # 中间的三个波，判断更接近哪个波长
                    middle_orders = middle_3_waves["order"]
                    middle_lengths = middle_3_waves["length"]
                    middle_wave_length = None
                    if i in middle_orders:
                        idx = middle_orders.index(i)
                        if idx < len(middle_lengths):
                            middle_wave_length = middle_lengths[idx]
                    if middle_wave_length is None:
                        # 无法匹配到中间波长度时，默认判为短波
                        morse_code.append(0)
                    else:
                        dis_to_top3 = np.mean([abs(middle_wave_length - l) for l in top_3_waves["length"]])
                        dis_to_lower3 = np.mean([abs(middle_wave_length - l) for l in lower_3_waves["length"]])
                        if dis_to_top3 < dis_to_lower3:
                            morse_code.append(1)
                        else:
                            morse_code.append(0)

            # 对初始假定的三个最大波作NearestNeighbor修正
            # 若发现有波长的NN不是1，则改为0
            for i in range(3):
                wave_idx = top_3_waves["order"][i]
                # 以波长大小为标准，寻找该波的最近邻
                wave_length = top_3_waves["length"][i]
                all_lengths = wave_info["wavelengths"]
                # 计算距离并排除自身索引
                distances = [abs(wave_length - l) for l in all_lengths]
                if 0 <= wave_idx < len(distances):
                    distances[wave_idx] = float("inf")
                nn_idx = int(np.argmin(distances))
                # 保护性检查，避免越界或错误类型
                if 0 <= nn_idx < len(morse_code) and morse_code[nn_idx] != 1:
                    morse_code[wave_idx] = 0

            print(wave_info["wavelengths"])
            wavelen_succ = False

            # 判断波长任务是否成功
            wavelen_succ = (morse_code == [0,0,0,1,1,1,0,0,0])  # SOS的摩斯密码

            # 打印结果
            print(f"\033[93mWavelength Metric | Wave Num: {wave_info['wave_num']} | Detected Wavelengths: {wave_info['wavelengths']} | Detected Morse Code: {morse_code} | Result: {'Success' if wavelen_succ else 'Fail'}\033[0m")

        else:
            print(f"\033[93mWavelength Metric | Skipped due to Loop Mission Failure\033[0m")

        loop_succ = loop_succ and wavelen_succ

        history_loop_time.append(actual_loop_time)
        if loop_succ:
            loop_succ_episode_list.append(now_id - 1)
        else:
            loop_fail_episode_list.append(now_id - 1)

        # ------------- wavelength --------------

        TASK_ENV.close_env(clear_cache=((succ_seed + 1) % clear_cache_freq == 0))

        if TASK_ENV.render_freq:
            TASK_ENV.viewer.close()

        TASK_ENV.test_num += 1
        if succ_seed < test_num:
            TASK_ENV = class_decorator(args["task_name"])
            TASK_ENV.suc = eval_success_count
            TASK_ENV.test_num = now_id

            print(
                f"\033[93m{task_name}\033[0m | \033[94m{args['policy_name']}\033[0m | \033[92m{args['task_config']}\033[0m | \033[91m{args['ckpt_setting']}\033[0m\n"
                f"mossion success rate: \033[96m{TASK_ENV.suc}/{TASK_ENV.test_num}\033[0m => \033[95m{round(TASK_ENV.suc/TASK_ENV.test_num*100, 1)}%\033[0m, current seed: \033[90m{now_seed}\033[0m\n"
            )
        # TASK_ENV._take_picture()
        now_seed += 1

    return now_seed, TASK_ENV.suc, task_succ_episode_list, task_fail_episode_list, loop_info, loop_succ_episode_list, loop_fail_episode_list, history_loop_time, total_successful_hits / max(1, now_id), int(getattr(TASK_ENV, "HIT_COUNT", 0))


def eval_policy(task_name,
                TASK_ENV,
                args,
                model,
                st_seed,
                test_num=100,
                video_size=None,
                instruction_type=None):

    if args['task_name'] == 'morse_sos':
        return eval_morse_sos_policy(task_name,
                TASK_ENV,
                args,
                model,
                st_seed,
                test_num=test_num,
                video_size=video_size,
                instruction_type=instruction_type)

    print(f"\033[34mTask Name: {args['task_name']}\033[0m")
    print(f"\033[34mPolicy Name: {args['policy_name']}\033[0m")

    expert_check = bool(args.get("expert_check", False))
    TASK_ENV.suc = 0
    TASK_ENV.test_num = 0

    now_id = 0
    succ_seed = 0
    eval_success_count = 0
    total_successful_hits = 0
    task_succ_episode_list = []
    task_fail_episode_list = []
    loop_succ_episode_list = []
    loop_fail_episode_list = []
    history_loop_time = []

    # ------------- loop --------------
    if "loop" in args:
        loop_times_min = args["loop"]["random_min"]
        loop_times_max = args["loop"]["random_max"]
        loop_times = []
        for i in range(loop_times_min, loop_times_max + 1):
            loop_times.append(i)
        print(f"loop times: {loop_times}")
    else:
        loop_times = None
        print(f"dont use loop")

    # 一个装字典的列表
    loop_info: list[dict] = []
    # ------------- loop --------------

    policy_name = args["policy_name"]
    reset_func = eval_function_decorator(policy_name, "reset_model")
    timing_mode = resolve_eval_timing_mode(args["task_name"], args)
    args["eval_timing_mode"] = timing_mode

    now_seed = st_seed
    task_total_reward = 0
    clear_cache_freq = args["clear_cache_freq"]

    args["eval_mode"] = True
    trace_enabled = bool(args.get("eval_trace", False))

    while succ_seed < test_num:

        render_freq = args["render_freq"]
        args["render_freq"] = 0

        if expert_check:
            try:
                _eval_trace(trace_enabled, "expert_setup_begin", episode=now_id, seed=now_seed)
                t_setup = time.time()
                TASK_ENV.setup_demo(now_ep_num=now_id, seed=now_seed, is_test=True, **args)
                _eval_trace(trace_enabled, "expert_setup_done", episode=now_id, seed=now_seed, seconds=round(time.time() - t_setup, 2), step_lim=getattr(TASK_ENV, "step_lim", None))
                _eval_trace(trace_enabled, "expert_play_begin", episode=now_id, seed=now_seed)
                t_play = time.time()
                episode_info = TASK_ENV.play_once()
                _eval_trace(trace_enabled, "expert_play_done", episode=now_id, seed=now_seed, seconds=round(time.time() - t_play, 2), plan_success=getattr(TASK_ENV, "plan_success", None))
                TASK_ENV.close_env()
                _eval_trace(trace_enabled, "expert_close_done", episode=now_id, seed=now_seed)
            except UnStableError as e:
                # print(" -------------")
                # print("Error: ", e)
                # print(" -------------")
                TASK_ENV.close_env()
                now_seed += 1
                args["render_freq"] = render_freq
                continue
            except Exception as e:
                stack_trace = traceback.format_exc()
                print(" -------------")
                print("Error: ", e)
                print(" -------------")
                TASK_ENV.close_env()
                now_seed += 1
                args["render_freq"] = render_freq
                print("error occurs !")
                continue

        if (not expert_check) or (TASK_ENV.plan_success and TASK_ENV.check_success()):
            succ_seed += 1
        else:
            now_seed += 1
            args["render_freq"] = render_freq
            continue

        args["render_freq"] = render_freq

        try:
            TASK_ENV.setup_demo(now_ep_num=now_id, seed=now_seed, is_test=True, **args)
        except UnStableError as e:
            print(f"Skipping unstable seed {now_seed}: {e}")
            TASK_ENV.close_env()
            succ_seed = max(0, succ_seed - 1)
            now_seed += 1
            args["render_freq"] = render_freq
            continue
        if not expert_check and hasattr(TASK_ENV, "_start_motion_if_needed"):
            stage_setter = getattr(TASK_ENV, "_set_stage", None)
            if callable(stage_setter):
                stage_setter("start_object_motion")
            TASK_ENV._start_motion_if_needed()
            TASK_ENV.wait(max(2.0 * TASK_ENV.scene.get_timestep(), 0.01))
        episode_info = getattr(TASK_ENV, "info", {}) if not expert_check else episode_info

        # For tasks that need placeholders but didn't run play_once()
        # Set default placeholder values for evaluation
        if not expert_check and "info" not in episode_info:
            task_name_for_placeholder = args.get("task_name", "")
            if task_name_for_placeholder.startswith("whack_a_mole"):
                episode_info["info"] = {
                    "{A}": "020_hammer/base0",
                    "{a}": "right",
                }
            elif task_name_for_placeholder.startswith("wipe_table"):
                episode_info["info"] = {
                    "{A}": "020_hammer/base0",
                    "{a}": "right",
                }
            elif task_name_for_placeholder.startswith("place_moving_object"):
                episode_info["info"] = {
                    "{A}": "moving_block",
                    "{B}": "062_plasticbox/base0",
                    "{a}": "right",
                }

        episode_info_list = [_extract_instruction_episode_params(episode_info)]

        results = generate_episode_descriptions_inference(args["task_name"], episode_info_list, 1)
        instruction = results[0]["unseen"]

        instruction_int = results[0]["instructions_int"] if "instructions_int" in results[0] else None

        if loop_times is not None:
            this_loop_time = loop_times[now_id % len(loop_times)]
            print(f"Episode {now_id} | CMD Loop times: {this_loop_time}")
            instruction = instruction.replace("[num]", str(this_loop_time))
            instruction_int = instruction_int.replace("[num]", str(this_loop_time))
        else:
            instruction_int = None

        instruction_dict = {"instruction_int": instruction_int,
                            "instruction_sim": instruction,
                            "instruction": instruction}

        TASK_ENV.set_instruction(instruction=instruction_dict)  # set language instruction
        print(TASK_ENV.get_instruction())

        ee_traj_starter = getattr(TASK_ENV, "_start_eval_ee_trajectory_capture", None)
        if callable(ee_traj_starter):
            ee_traj_starter()
        # raise Exception("1")

        if TASK_ENV.eval_video_path is not None:
            video_result_tag = getattr(TASK_ENV, "eval_video_result_tag", None) or "pending"
            eval_video_fps = int(getattr(TASK_ENV, "EVAL_VIDEO_FPS", 10))
            ffmpeg = subprocess.Popen(
                [
                    "ffmpeg",
                    "-y",
                    "-loglevel",
                    "error",
                    "-f",
                    "rawvideo",
                    "-pixel_format",
                    "rgb24",
                    "-video_size",
                    video_size,
                    "-framerate",
                    str(eval_video_fps),
                    "-i",
                    "-",
                    "-pix_fmt",
                    "yuv420p",
                    "-vcodec",
                    "libx264",
                    "-crf",
                    "23",
                    f"{TASK_ENV.eval_video_path}/episode{TASK_ENV.test_num}-{video_result_tag}.mp4",
                ],
                stdin=subprocess.PIPE,
            )
            TASK_ENV._set_eval_video_ffmpeg(ffmpeg)
            visual_video_starter = getattr(TASK_ENV, "_start_eval_visual_obs_video_capture", None)
            if callable(visual_video_starter):
                visual_video_starter()
            dense_video_starter = getattr(TASK_ENV, "_start_dense_eval_video_capture", None)
            if callable(dense_video_starter):
                dense_video_starter()

        succ = False
        reset_func(model)
        _eval_trace(trace_enabled, "policy_loop_begin", episode=now_id, seed=now_seed, step_lim=getattr(TASK_ENV, "step_lim", None), timing_mode=timing_mode)
        run_policy_rollout(
            TASK_ENV,
            model,
            policy_name,
            timing_mode,
            trace_enabled=trace_enabled,
            trace_context={"episode": now_id, "seed": now_seed},
        )
        # task_total_reward += TASK_ENV.episode_score
        if getattr(TASK_ENV, "eval_terminal_state", None) == "pending":
            finalizer = getattr(TASK_ENV, "_finalize_eval_result", None)
            if callable(finalizer):
                finalizer(False, "eval_loop_exited_without_terminal_state")
            else:
                TASK_ENV.eval_done = True
        if TASK_ENV.eval_video_path is not None:
            tail_writer = getattr(TASK_ENV, "append_eval_video_tail_frames", None)
            if callable(tail_writer):
                tail_writer()
            visual_video_stopper = getattr(TASK_ENV, "_stop_eval_visual_obs_video_capture", None)
            if callable(visual_video_stopper):
                visual_video_stopper()
            TASK_ENV._del_eval_video_ffmpeg()

        final_terminal_state = getattr(TASK_ENV, "eval_terminal_state", None)
        final_video_result_tag = getattr(TASK_ENV, "eval_video_result_tag", None) or ("task_success" if final_terminal_state == "success" else "task_fail" if final_terminal_state == "fail" else "pending")
        if TASK_ENV.eval_video_path is not None:
            pending_video_path = Path(TASK_ENV.eval_video_path) / f"episode{TASK_ENV.test_num}-pending.mp4"
            final_video_path = Path(TASK_ENV.eval_video_path) / f"episode{TASK_ENV.test_num}-{final_video_result_tag}.mp4"
            if pending_video_path.exists() and pending_video_path != final_video_path:
                pending_video_path.rename(final_video_path)
            visual_video_renamer = getattr(TASK_ENV, "_rename_eval_visual_obs_video", None)
            if callable(visual_video_renamer):
                visual_video_renamer()
        if hasattr(TASK_ENV, "export_episode_debug_json"):
            TASK_ENV.export_episode_debug_json()
        ee_traj_finalizer = getattr(TASK_ENV, "_finalize_eval_ee_trajectory_capture", None)
        if callable(ee_traj_finalizer):
            ee_traj_finalizer()

        if final_terminal_state == "success":
            succ = True
        elif final_terminal_state == "fail":
            succ = False
        else:
            succ = bool(TASK_ENV.eval_success)

        total_successful_hits += int(getattr(TASK_ENV, "successful_hits", 0))

        if succ:
            eval_success_count += 1
            task_succ_episode_list.append(now_id)
            print("\033[92mSuccess!\033[0m")
        else:
            task_fail_episode_list.append(now_id)
            print("\033[91mFail!\033[0m")
        TASK_ENV.suc = eval_success_count

        now_id += 1

        # ------------- loop --------------
        if loop_times is not None:
            _loop_info: dict = TASK_ENV.analyze_loop_metric()
            actual_loop_time = None
            loop_succ = False

            # 用作最后的保存
            if _loop_info is not None:
                loop_info.append(_loop_info)

                # 提取loop信息，以判断本次循环任务是否成功
                actual_loop_time = _loop_info.get("loop_times", None)
                loop_succ = this_loop_time == actual_loop_time
                history_loop_time.append(actual_loop_time)
                if loop_succ:
                    loop_succ_episode_list.append(now_id - 1)
                else:
                    loop_fail_episode_list.append(now_id - 1)

                print(f"\033[93mLoop Metric | Detected Loops: {_loop_info.get('loop_times', None)} | Expected Loops: {this_loop_time} | Result: {'Success' if loop_succ else 'Fail'}\033[0m")
            else:
                loop_fail_episode_list.append(now_id - 1)
                print(f"\033[93mLoop Metric | Skipped because analyze_loop_metric() returned None\033[0m")
        # ------------- loop --------------

        TASK_ENV.close_env(clear_cache=((succ_seed + 1) % clear_cache_freq == 0))

        if TASK_ENV.render_freq:
            TASK_ENV.viewer.close()

        TASK_ENV.test_num += 1
        if succ_seed < test_num:
            TASK_ENV = class_decorator(args["task_name"])
            TASK_ENV.suc = eval_success_count
            TASK_ENV.test_num = now_id

        # print(
        #     f"\033[93m{task_name}\033[0m | \033[94m{args['policy_name']}\033[0m | \033[92m{args['task_config']}\033[0m | \033[91m{args['ckpt_setting']}\033[0m\n"
        #     f"mossion success rate: \033[96m{TASK_ENV.suc}/{TASK_ENV.test_num}\033[0m => \033[95m{round(TASK_ENV.suc/TASK_ENV.test_num*100, 1)}%\033[0m, current seed: \033[90m{now_seed}\033[0m\n"
        # )
        # TASK_ENV._take_picture()
        now_seed += 1

    return now_seed, TASK_ENV.suc, task_succ_episode_list, task_fail_episode_list, loop_info, loop_succ_episode_list, loop_fail_episode_list, history_loop_time, total_successful_hits / max(1, now_id), int(getattr(TASK_ENV, "HIT_COUNT", 0))


def parse_args_and_config():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--dont_stop", type=str, choices=['true', 'false'], default='false',
                        help="Disable early stopping on success (true/false)")
    parser.add_argument("--expert_check", type=str, choices=['true', 'false'], default='false',
                        help="Run expert pre-check before policy evaluation (true/false)")
    parser.add_argument("--eval_trace", type=str, choices=['true', 'false'], default='false',
                        help="Enable verbose evaluation trace logs (true/false)")
    parser.add_argument("--skip_render_test", type=str, choices=['true', 'false'], default='false',
                        help="Skip the preflight Sapien render test (true/false)")
    parser.add_argument("--eval_test_num", type=int, default=None,
                        help="Override evaluation episode count for debugging")
    parser.add_argument("--overrides", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # Add dont_stop to config (convert string to boolean)
    config["dont_stop"] = args.dont_stop.lower() == 'true'
    config["expert_check"] = args.expert_check.lower() == 'true'
    config["eval_trace"] = args.eval_trace.lower() == 'true'
    config["skip_render_test"] = args.skip_render_test.lower() == 'true'
    if args.eval_test_num is not None:
        config["eval_test_num"] = args.eval_test_num

    # Parse overrides
    def parse_override_pairs(pairs):
        override_dict = {}
        for i in range(0, len(pairs), 2):
            key = pairs[i].lstrip("--")
            value = pairs[i + 1]
            try:
                value = eval(value)
            except:
                pass
            override_dict[key] = value
        return override_dict

    if args.overrides:
        overrides = parse_override_pairs(args.overrides)
        config.update(overrides)
        config["_cli_overrides"] = overrides
    else:
        config["_cli_overrides"] = {}
    return config


if __name__ == "__main__":
    print("let's go!!!")
    usr_args = parse_args_and_config()

    if not usr_args.get("skip_render_test", False):
        from test_render import Sapien_TEST
        Sapien_TEST()

    main(usr_args)
