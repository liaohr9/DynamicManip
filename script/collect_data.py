import sys

sys.path.append("./")

import sapien.core as sapien
from sapien.render import clear_cache
from collections import OrderedDict
import pdb
from envs import *
import yaml
import importlib
import json
import traceback
import os
import pickle
import subprocess
import time
import platform
from argparse import ArgumentParser
from copy import deepcopy

current_file_path = os.path.abspath(__file__)
parent_directory = os.path.dirname(current_file_path)

def _next_unused_seed(seed_list, episode_idx, failed_seed, extra_used_seeds=None, seed_frontier=None):
    used_seeds = {int(seed) for idx, seed in enumerate(seed_list) if int(idx) != int(episode_idx)}
    if extra_used_seeds is not None:
        used_seeds.update(int(seed) for seed in extra_used_seeds)
    new_seed = max(int(failed_seed) + 1, int(seed_frontier) + 1 if seed_frontier is not None else 0)
    while new_seed in used_seeds:
        new_seed += 1
    return new_seed


def _next_episode_cursor_after_collect_failure(episode_cursor, regenerated):
    return int(episode_cursor) if regenerated else int(episode_cursor) + 1


def _path_replay_consumed_all(task_env, traj_data):
    left_diff = int(getattr(task_env, "left_cnt", 0)) - len(traj_data.get("left_joint_path", []))
    right_diff = int(getattr(task_env, "right_cnt", 0)) - len(traj_data.get("right_joint_path", []))
    return left_diff in {0, -1} and right_diff in {0, -1}


def _replay_tail_exhaustion_recovered(task_env, traj_data, error, collect_replay_validation):
    if not collect_replay_validation or not isinstance(error, IndexError):
        return False
    if "path exhausted" not in str(error):
        return False
    return bool(_path_replay_consumed_all(task_env, traj_data) and task_env.check_success())


def _build_use_seed_restart_command(task_name, task_config):
    return [sys.executable, os.path.abspath(__file__), task_name, task_config, "--use-seed"]


def class_decorator(task_name):
    """
    根据任务名称导入对应的模块（.py文件）
    """
    envs_module = importlib.import_module(f"envs.{task_name}")
    try:
        env_class = getattr(envs_module, task_name)
        env_instance = env_class()
    except Exception as e:
        print(e)
        raise SystemExit("No such task")
    return env_instance


def get_embodiment_config(robot_file):
    robot_config_file = os.path.join(robot_file, "config.yml")
    with open(robot_config_file, "r", encoding="utf-8") as f:
        embodiment_args = yaml.load(f.read(), Loader=yaml.FullLoader)
    return embodiment_args


def configure_runtime_for_collection():
    if os.environ.get("LOOPBREAKER_PIN_THREADS", "1").lower() in {"0", "false", "no"}:
        return
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    try:
        import torch

        torch.set_num_threads(1)
        if hasattr(torch, "set_num_interop_threads"):
            torch.set_num_interop_threads(1)
        if torch.cuda.is_available():
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except Exception:
        pass


def parse_episode_selection(episode_arg):
    if episode_arg is None:
        return None
    episode_ids = []
    for chunk in str(episode_arg).split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "-" in chunk:
            start_str, end_str = chunk.split("-", 1)
            start = int(start_str)
            end = int(end_str)
            if end < start:
                raise ValueError(f"Invalid episode range: {chunk}")
            episode_ids.extend(range(start, end + 1))
        else:
            episode_ids.append(int(chunk))
    return sorted(set(episode_ids))

# 读取参数，初始化环境
def main(task_name=None, task_config=None, override_args=None):
    configure_runtime_for_collection()

    task = class_decorator(task_name)
    config_path = f"./task_config/{task_config}.yml"

    with open(config_path, "r", encoding="utf-8") as f:
        args = yaml.load(f.read(), Loader=yaml.FullLoader)

    if override_args:
        args.update(override_args)

    args['task_name'] = task_name

    embodiment_type = args.get("embodiment")
    embodiment_config_path = os.path.join(CONFIGS_PATH, "_embodiment_config.yml")

    with open(embodiment_config_path, "r", encoding="utf-8") as f:
        _embodiment_types = yaml.load(f.read(), Loader=yaml.FullLoader)

    def get_embodiment_file(embodiment_type):
        robot_file = _embodiment_types[embodiment_type]["file_path"]
        if robot_file is None:
            raise "missing embodiment files"
        return robot_file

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
        raise "number of embodiment config parameters should be 1 or 3"

    args["left_embodiment_config"] = get_embodiment_config(args["left_robot_file"])
    args["right_embodiment_config"] = get_embodiment_config(args["right_robot_file"])

    if len(embodiment_type) == 1:
        embodiment_name = str(embodiment_type[0])
    else:
        embodiment_name = str(embodiment_type[0]) + "+" + str(embodiment_type[1])

    # show config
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
    print("\n==================================")

    args["embodiment_name"] = embodiment_name
    args['task_config'] = task_config
    args["save_path"] = os.path.join(args["save_path"], str(args["task_name"]), args["task_config"])
    run(task, args)

# 主要运行函数
def run(TASK_ENV, args):
    epid, suc_num, fail_num, seed_list = 0, 0, 0, []

    def _safe_close_single_env(task_env, render_freq=0):
        try:
            task_env.close_env()
        except Exception:
            pass
        if render_freq:
            try:
                task_env.viewer.close()
            except Exception:
                pass

    def _safe_close_env():
        _safe_close_single_env(TASK_ENV, args["render_freq"])

    def _print_debug_info(prefix="Debug", task_env=None):
        task_env = TASK_ENV if task_env is None else task_env
        try:
            debug_info = task_env.info.get("info", {})
        except Exception:
            debug_info = {}
        if debug_info:
            print(f"{prefix}: {json.dumps(debug_info, ensure_ascii=False)}")

    def _export_seed_debug_artifacts(seed, episode_idx, success_flag):
        if not args.get("export_seed_video", False):
            return
        if not success_flag:
            return
        if not getattr(TASK_ENV, "save_data", False):
            return
        folder_path = getattr(TASK_ENV, "folder_path", None)
        if not folder_path or "cache" not in folder_path:
            print("Seed debug export skipped: no cache folder recorded.")
            return
        if not os.path.isdir(folder_path["cache"]):
            print(f"Seed debug export skipped: cache folder missing: {folder_path['cache']}")
            return

        debug_dir = os.path.join(args["save_path"], "_seed_debug")
        os.makedirs(debug_dir, exist_ok=True)
        status = "success" if success_flag else "fail"
        base_name = f"seed{seed}_episode{episode_idx}_{status}"
        target_hdf5_path = os.path.join(debug_dir, f"{base_name}.hdf5")
        target_video_path = os.path.join(debug_dir, f"{base_name}.mp4")

        for target_path in (target_hdf5_path, target_video_path):
            if os.path.exists(target_path):
                os.remove(target_path)

        saved_artifacts = []
        try:
            process_folder_to_hdf5_video(
                folder_path["cache"],
                target_hdf5_path,
                target_video_path,
                strict_pointcloud_validation=bool(args.get("strict_pointcloud_validation", False)),
            )
        except Exception as e:
            print(f"Seed debug export merge failed: {e}")
        else:
            for target_path in (target_hdf5_path, target_video_path):
                if os.path.exists(target_path):
                    saved_artifacts.append(target_path)

        if saved_artifacts:
            print("Seed debug export saved:")
            for path in saved_artifacts:
                print(f" - {path}")
        else:
            print("Seed debug export failed: no artifact copied.")

        try:
            TASK_ENV.remove_data_cache()
        except Exception as e:
            print(f"Seed debug cache cleanup failed: {e}")

    def _traj_data_path(idx):
        return os.path.join(args["save_path"], "_traj_data", f"episode{idx}.pkl")

    def _load_traj_data(idx):
        with open(_traj_data_path(idx), "rb") as f:
            return pickle.load(f)

    def _remove_traj_data(idx):
        file_path = _traj_data_path(idx)
        if os.path.exists(file_path):
            os.remove(file_path)

    def _build_traj_metadata(task_env, seed, episode_idx):
        info = getattr(task_env, "info", {})
        task_metadata = {}
        metadata_getter = getattr(task_env, "get_traj_metadata", None)
        if callable(metadata_getter):
            task_metadata = deepcopy(metadata_getter())
        metadata = {
            "seed": int(seed),
            "episode_idx": int(episode_idx),
            "task_name": args["task_name"],
            "task_config": args["task_config"],
            "planner_profile": os.environ.get("LOOPBREAKER_CUROBO_PROFILE", "default"),
            "planner_threads": {
                "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
                "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
                "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            },
            "machine": {
                "node": platform.node(),
                "platform": platform.platform(),
            },
            "paths": {
                "left_len": len(getattr(task_env, "left_joint_path", [])),
                "right_len": len(getattr(task_env, "right_joint_path", [])),
            },
            "task_debug": {
                "stage": info.get("stage"),
                "selected_arm": None if getattr(task_env, "selected_arm_tag", None) is None else str(task_env.selected_arm_tag),
                "target_slot": getattr(task_env, "target_slot", None),
                "place_debug": deepcopy(info.get("place_debug", {})),
            },
        }
        metadata.update(task_metadata)
        return metadata

    def _base_planning_args():
        planning_args = deepcopy(args)
        planning_args.pop("left_joint_path", None)
        planning_args.pop("right_joint_path", None)
        planning_args.pop("traj_metadata", None)
        planning_args["need_plan"] = True
        planning_args["save_data"] = False
        planning_args["render_freq"] = 0
        planning_args["export_seed_video"] = False
        return planning_args

    def _episode_replay_args(traj_data):
        replay_args = deepcopy(args)
        replay_args["need_plan"] = False
        replay_args["left_joint_path"] = traj_data["left_joint_path"]
        replay_args["right_joint_path"] = traj_data["right_joint_path"]
        replay_args["traj_metadata"] = traj_data.get("metadata", {})
        return replay_args

    def _run_seed_replay_validation(seed, episode_idx):
        traj_data = _load_traj_data(episode_idx)
        replay_args = _episode_replay_args(traj_data)
        replay_args["collect_data"] = False
        replay_args["render_freq"] = 0
        replay_args["save_data"] = False
        replay_args["export_seed_video"] = False

        replay_env = class_decorator(args["task_name"])
        try:
            replay_env.setup_demo(now_ep_num=episode_idx, seed=seed, **replay_args)
            replay_env.set_path_lst(replay_args)
            replay_env.play_once()
            plan_ok = bool(replay_env.plan_success)
            check_ok = bool(replay_env.check_success())
            path_ok = bool(_path_replay_consumed_all(replay_env, traj_data))
            replay_ok = plan_ok and check_ok and path_ok
            if not replay_ok:
                debug_info = getattr(replay_env, "info", {}).get("info", {})
                replay_debug = {
                    "plan_success": plan_ok,
                    "check_success": check_ok,
                    "path_consumed": path_ok,
                    "left_cnt": int(getattr(replay_env, "left_cnt", 0)),
                    "left_expected": len(traj_data.get("left_joint_path", [])),
                    "right_cnt": int(getattr(replay_env, "right_cnt", 0)),
                    "right_expected": len(traj_data.get("right_joint_path", [])),
                    "debug_info": debug_info,
                }
                print(f"Replay validation failed for episode {episode_idx} (seed = {seed}): {json.dumps(replay_debug, ensure_ascii=False)}")
            return replay_ok
        finally:
            _safe_close_single_env(replay_env, replay_args["render_freq"])

    print(f"Task Name: \033[34m{args['task_name']}\033[0m")
    seed_replay_validation = bool(args.get("seed_replay_validation", True))
    target_episode_ids = args.get("target_episode_ids")
    if target_episode_ids is not None:
        target_episode_ids = sorted(set(int(i) for i in target_episode_ids))
        print(f"Target episodes: {target_episode_ids}")

    # =========== Collect Seed ===========
    os.makedirs(args["save_path"], exist_ok=True)

    if not args["use_seed"]:
        print("\033[93m" + "[Start Seed and Pre Motion Data Collection]" + "\033[0m")
        args["need_plan"] = True
        if args.get("export_seed_video", False):
            args["save_data"] = True
        # 检查是否存在seed.txt文件，如果存在就从下一个未使用的seed开始
        if os.path.exists(os.path.join(args["save_path"], "seed.txt")):
            with open(os.path.join(args["save_path"], "seed.txt"), "r") as file:
                seed_list = file.read().split()
                if len(seed_list) != 0:
                    seed_list = [int(i) for i in seed_list]
                    suc_num = len(seed_list)
                    epid = seed_list[-1] + 1
            print(f"Exist seed file, Start from: {epid} / {suc_num}")

        # ============= 收集数据主循环 =============
        while suc_num < args["episode_num"]:
            try:
                # 去到对应任务的py代码中，根据配置初始化环境
                current_episode_idx = suc_num
                TASK_ENV.setup_demo(now_ep_num=suc_num, seed=epid, **args)
                # 去到对应任务的py代码中，执行一次任务
                TASK_ENV.play_once()
                plan_success_flag = TASK_ENV.plan_success and TASK_ENV.check_success()
                success_flag = False

                if plan_success_flag:
                    traj_metadata = _build_traj_metadata(TASK_ENV, epid, current_episode_idx)
                    TASK_ENV.save_traj_data(suc_num, metadata=traj_metadata)
                    if seed_replay_validation:
                        print(f"Seed planning run succeeded for episode {current_episode_idx} (seed = {epid}), starting replay validation.")
                        replay_success = _run_seed_replay_validation(epid, current_episode_idx)
                        success_flag = bool(replay_success)
                    else:
                        print(f"Seed planning run succeeded for episode {current_episode_idx} (seed = {epid}), replay validation skipped by config.")
                        success_flag = True
                else:
                    print(f"Seed planning run failed for episode {current_episode_idx} (seed = {epid}).")

                if success_flag:
                    print(f"simulate data episode {suc_num} success! (seed = {epid})")
                    seed_list.append(epid)
                    suc_num += 1
                else:
                    print(f"simulate data episode {suc_num} fail! (seed = {epid})")
                    if plan_success_flag and seed_replay_validation:
                        print("Seed accepted by planning run but rejected by replay validation.")
                        _remove_traj_data(current_episode_idx)
                    _print_debug_info()
                    fail_num += 1

                _export_seed_debug_artifacts(epid, current_episode_idx, success_flag)
                _safe_close_env()
            except UnStableError as e:
                print(" -------------")
                print(f"simulate data episode {suc_num} fail! (seed = {epid})")
                print("Error: ", e)
                _print_debug_info()
                print(" -------------")
                fail_num += 1
                _export_seed_debug_artifacts(epid, suc_num, False)
                _safe_close_env()
                time.sleep(0.3)
            except Exception as e:
                print(" -------------")
                print(f"simulate data episode {suc_num} fail! (seed = {epid})")
                print("Error: ", e)
                _print_debug_info()
                print(traceback.format_exc())
                print(" -------------")
                fail_num += 1
                _export_seed_debug_artifacts(epid, suc_num, False)
                _safe_close_env()
                time.sleep(1)

            epid += 1

            with open(os.path.join(args["save_path"], "seed.txt"), "w") as file:
                for sed in seed_list:
                    file.write("%s " % sed)

        print(f"\nComplete simulation, failed \033[91m{fail_num}\033[0m times / {epid} tries \n")
        if args.get("collect_data", False) and not args.get("use_seed", False) and not args.get("target_episode_ids"):
            command = _build_use_seed_restart_command(args["task_name"], args["task_config"])
            print("Restarting data collection in a fresh process to avoid seed-probing simulator state carryover.")
            os.execv(command[0], command)
    else:
        print("\033[93m" + "Use Saved Seeds List".center(30, "-") + "\033[0m")
        with open(os.path.join(args["save_path"], "seed.txt"), "r") as file:
            seed_list = file.read().split()
            seed_list = [int(i) for i in seed_list]

    if target_episode_ids is not None:
        if not args["use_seed"]:
            raise ValueError("target_episode_ids requires use_seed=true so existing seeds/traj_data can be reused")
        missing_seed_indices = [idx for idx in target_episode_ids if idx >= len(seed_list)]
        if missing_seed_indices:
            raise ValueError(f"Missing seeds for episodes: {missing_seed_indices}")
        missing_traj = [idx for idx in target_episode_ids if not os.path.exists(_traj_data_path(idx))]
        if missing_traj:
            raise ValueError(f"Missing trajectory data for episodes: {missing_traj}")

    def _regenerate_seed_for_episode(episode_idx, failed_seed):
        """重新生成一个seed和轨迹数据，替换失败的episode"""
        attempted_seeds = {int(failed_seed)}
        seed_frontier = max(int(seed) for seed in seed_list) if seed_list else int(failed_seed)
        new_seed = _next_unused_seed(seed_list, episode_idx, failed_seed, extra_used_seeds=attempted_seeds, seed_frontier=seed_frontier)
        max_attempts = 50
        for attempt in range(max_attempts):
            attempted_seeds.add(int(new_seed))
            try:
                regen_args = _base_planning_args()
                regen_args.pop("left_joint_path", None)
                regen_args.pop("right_joint_path", None)
                regen_args.pop("traj_metadata", None)

                regen_env = class_decorator(args["task_name"])
                regen_env.setup_demo(now_ep_num=episode_idx, seed=new_seed, **regen_args)
                regen_env.play_once()

                if regen_env.plan_success and regen_env.check_success():
                    traj_metadata = _build_traj_metadata(regen_env, new_seed, episode_idx)
                    regen_env.save_traj_data(episode_idx, metadata=traj_metadata)
                    _safe_close_single_env(regen_env, 0)
                    if not _run_seed_replay_validation(new_seed, episode_idx):
                        print(f"Regenerated seed rejected by replay validation (seed = {new_seed})")
                        _remove_traj_data(episode_idx)
                        new_seed = _next_unused_seed(seed_list, episode_idx, new_seed, extra_used_seeds=attempted_seeds, seed_frontier=seed_frontier)
                        continue
                    print(f"Successfully regenerated seed for episode {episode_idx} (new seed = {new_seed})")
                    return new_seed
                else:
                    print(f"Regeneration attempt {attempt+1} failed (seed = {new_seed})")
                    _safe_close_single_env(regen_env, 0)
                    new_seed = _next_unused_seed(seed_list, episode_idx, new_seed, extra_used_seeds=attempted_seeds)
            except Exception as e:
                print(f"Regeneration attempt {attempt+1} error (seed = {new_seed}): {e}")
                new_seed = _next_unused_seed(seed_list, episode_idx, new_seed, extra_used_seeds=attempted_seeds)
        print(f"Failed to regenerate seed after {max_attempts} attempts")
        return None

    def _remove_failed_episode_files(episode_idx):
        """删除失败episode的相关文件"""
        _remove_traj_data(episode_idx)
        hdf5_path = os.path.join(args["save_path"], 'data', f'episode{episode_idx}.hdf5')
        if os.path.exists(hdf5_path):
            os.remove(hdf5_path)
        video_path = os.path.join(args["save_path"], 'data', f'episode{episode_idx}.mp4')
        if os.path.exists(video_path):
            os.remove(video_path)

    # =========== Collect Data ===========

    if args["collect_data"]:
        print("\033[93m" + "[Start Data Collection]" + "\033[0m")

        args["need_plan"] = False
        args["render_freq"] = 0
        args["save_data"] = True

        clear_cache_freq = args["clear_cache_freq"]
        collect_replay_validation = bool(args.get("collect_replay_validation", True))
        collect_skip_failed = bool(args.get("collect_skip_failed", False))

        if target_episode_ids is None:
            st_idx = 0

            def exist_hdf5(idx):
                file_path = os.path.join(args["save_path"], 'data', f'episode{idx}.hdf5')
                return os.path.exists(file_path)

            while exist_hdf5(st_idx):
                st_idx += 1
            episodes_to_collect = list(range(st_idx, args["episode_num"]))
            collected_count = st_idx
        else:
            episodes_to_collect = list(target_episode_ids)
            collected_count = 0

        target_count = args["episode_num"]
        collect_fail_count = 0

        episode_cursor = 0
        while episode_cursor < len(episodes_to_collect):
            current_episode_idx = episodes_to_collect[episode_cursor]
            if current_episode_idx >= len(seed_list):
                print(f"Ran out of seeds (have {len(seed_list)}, need episode {current_episode_idx})")
                break

            print(f"\033[34mTask name: {args['task_name']}\033[0m Episode {current_episode_idx} (collected: {collected_count}/{target_count})")

            collect_env = class_decorator(args["task_name"])
            try:
                traj_data = _load_traj_data(current_episode_idx)
                episode_args = _episode_replay_args(traj_data)
                episode_args["collect_data"] = bool(args.get("collect_data", False))
                episode_args["save_data"] = True
                episode_args["render_freq"] = 0

                collect_env.setup_demo(now_ep_num=current_episode_idx, seed=seed_list[current_episode_idx], **episode_args)
                collect_env.set_path_lst(episode_args)

                info = collect_env.play_once()
                plan_ok = bool(collect_env.plan_success)
                check_ok = bool(collect_env.check_success())
                path_ok = not collect_replay_validation or _path_replay_consumed_all(collect_env, traj_data)
                success_flag = plan_ok and check_ok and path_ok

                if not success_flag:
                    print(f"collect data episode {current_episode_idx} fail! (seed = {seed_list[current_episode_idx]})")
                    print(f"  plan_success={plan_ok}, check_success={check_ok}, path_consumed={path_ok}")
                    if collect_replay_validation and not path_ok:
                        left_cnt = getattr(collect_env, "left_cnt", 0)
                        right_cnt = getattr(collect_env, "right_cnt", 0)
                        left_expected = len(traj_data.get("left_joint_path", []))
                        right_expected = len(traj_data.get("right_joint_path", []))
                        print(f"  left_cnt={left_cnt}/{left_expected}, right_cnt={right_cnt}/{right_expected}")
                    _print_debug_info(prefix="Collect Debug", task_env=collect_env)
                    raise AssertionError("Collect validation failed")

                info_file_path = os.path.join(args["save_path"], "scene_info.json")

                if not os.path.exists(info_file_path):
                    with open(info_file_path, "w", encoding="utf-8") as file:
                        json.dump({}, file, ensure_ascii=False)

                with open(info_file_path, "r", encoding="utf-8") as file:
                    info_db = json.load(file)

                info_db[f"episode_{current_episode_idx}"] = info

                with open(info_file_path, "w", encoding="utf-8") as file:
                    json.dump(info_db, file, ensure_ascii=False, indent=4)

                collect_env.close_env(clear_cache=((current_episode_idx + 1) % clear_cache_freq == 0))
                collect_env.merge_pkl_to_hdf5_video()
                collect_env.remove_data_cache()

                collected_count += 1
                episode_cursor += 1

            except Exception as e:
                if _replay_tail_exhaustion_recovered(collect_env, traj_data, e, collect_replay_validation):
                    info_file_path = os.path.join(args["save_path"], "scene_info.json")

                    if not os.path.exists(info_file_path):
                        with open(info_file_path, "w", encoding="utf-8") as file:
                            json.dump({}, file, ensure_ascii=False)

                    with open(info_file_path, "r", encoding="utf-8") as file:
                        info_db = json.load(file)

                    info_db[f"episode_{current_episode_idx}"] = getattr(collect_env, "info", {})

                    with open(info_file_path, "w", encoding="utf-8") as file:
                        json.dump(info_db, file, ensure_ascii=False, indent=4)

                    collect_env.close_env(clear_cache=((current_episode_idx + 1) % clear_cache_freq == 0))
                    collect_env.merge_pkl_to_hdf5_video()
                    collect_env.remove_data_cache()

                    collected_count += 1
                    episode_cursor += 1
                    continue

                print(f"collect data episode {current_episode_idx} error! (seed = {seed_list[current_episode_idx]})")
                print(f"  Error: {e}")
                _print_debug_info(prefix="Collect Error", task_env=collect_env)
                try:
                    collect_env.close_env(clear_cache=((current_episode_idx + 1) % clear_cache_freq == 0))
                except Exception:
                    pass
                try:
                    collect_env.remove_data_cache()
                except Exception:
                    pass

                if collect_skip_failed:
                    collect_fail_count += 1
                    print(f"Skipping failed episode {current_episode_idx}, attempting regeneration...")

                    # 尝试重新生成seed
                    new_seed = _regenerate_seed_for_episode(current_episode_idx, seed_list[current_episode_idx])
                    if new_seed is not None:
                        # 更新seed_list
                        seed_list[current_episode_idx] = new_seed
                        with open(os.path.join(args["save_path"], "seed.txt"), "w") as file:
                            for sed in seed_list:
                                file.write("%s " % sed)
                        # 继续尝试当前episode
                        episode_cursor = _next_episode_cursor_after_collect_failure(episode_cursor, regenerated=True)
                        continue
                    else:
                        # 无法重新生成，跳过该episode
                        _remove_failed_episode_files(current_episode_idx)
                        episode_cursor = _next_episode_cursor_after_collect_failure(episode_cursor, regenerated=False)
                        continue
                else:
                    raise

        print(f"\nCollection complete: collected {collected_count}/{target_count}, skipped/regenerated {collect_fail_count} failed episodes")

        if target_episode_ids is None and collected_count >= target_count:
            command = f"cd description && bash gen_episode_instructions.sh {args['task_name']} {args['task_config']} {args['language_num']}"
            os.system(command)


if __name__ == "__main__":
    # 检测render情况
    from test_render import Sapien_TEST
    Sapien_TEST()

    import torch.multiprocessing as mp
    mp.set_start_method("spawn", force=True)

    parser = ArgumentParser()
    parser.add_argument("task_name", type=str)
    parser.add_argument("task_config", type=str)
    parser.add_argument("--episodes", type=str, default=None, help="Comma-separated episodes or ranges, e.g. 48 or 48,50-52")
    parser.add_argument("--use-seed", action="store_true", help="Reuse existing seed.txt and _traj_data")
    parser = parser.parse_args()
    task_name = parser.task_name
    task_config = parser.task_config

    main_args = {}
    if parser.episodes is not None:
        main_args["target_episode_ids"] = parse_episode_selection(parser.episodes)
    if parser.use_seed or parser.episodes is not None:
        main_args["use_seed"] = True

    main(task_name=task_name, task_config=task_config, override_args=main_args)
