#!/usr/bin/env python3
"""Summarize DynamicAug collection logs and artifacts."""

import argparse
import json
import re
from pathlib import Path

import yaml

COMPLETE_RE = re.compile(r"Complete simulation, failed\s*(?:\x1b\[[0-9;]*m)?(\d+)(?:\x1b\[[0-9;]*m)?\s*times\s*/\s*(\d+)\s*tries")
COLLECT_RE = re.compile(r"Collection complete:\s*collected\s*(\d+)\s*/\s*(\d+),\s*skipped/regenerated\s*(\d+)\s*failed episodes")

TASKS = {
    "beat_block": "beat_block",
    "block_ball": "block_ball",
    "catch_box": "catch_box",
    "moving_box": "moving_box",
    "whack_mole": "whack_mole",
}

TASK_NAMES = {
    "beat_block": "beat_block",
    "block_ball": "block_ball",
    "catch_box": "catch_box",
    "moving_box": "moving_box",
    "whack_mole": "whack_mole",
}


def count_files(path, pattern):
    if not path.is_dir():
        return 0
    return sum(1 for _ in path.glob(pattern))


def latest_match(pattern, text):
    matches = list(pattern.finditer(text))
    return matches[-1] if matches else None


def load_config(task_config):
    path = Path("task_config") / f"{task_config}.yml"
    if not path.is_file():
        return None
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def summarize_task(task_key, template_config, run_id, logs_dir):
    run_config = f"{template_config}_{run_id}"
    cfg = load_config(run_config) or load_config(template_config) or {}
    task_name = TASK_NAMES.get(task_key, task_key)
    data_dir = Path("data") / task_name / run_config
    log_path = logs_dir / f"{run_id}_{task_key}_collect.log"
    log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""

    complete = latest_match(COMPLETE_RE, log_text)
    collect = latest_match(COLLECT_RE, log_text)
    failed = tries = success_rate = None
    if complete:
        failed = int(complete.group(1))
        tries = int(complete.group(2))
        success_rate = None if tries == 0 else round((tries - failed) / tries * 100, 2)

    collected = target = skipped = None
    if collect:
        collected = int(collect.group(1))
        target = int(collect.group(2))
        skipped = int(collect.group(3))

    camera = cfg.get("camera", {}) if isinstance(cfg, dict) else {}
    return {
        "task_key": task_key,
        "task_name": task_name,
        "task_config": run_config,
        "pcd_crop": cfg.get("pcd_crop"),
        "collect_head_camera": camera.get("collect_head_camera"),
        "collect_wrist_camera": camera.get("collect_wrist_camera"),
        "expert_failed": failed,
        "expert_tries": tries,
        "expert_success_rate_percent": success_rate,
        "expert_success_too_low": None if success_rate is None else success_rate < 33.0,
        "expert_success_warning": None if success_rate is None else success_rate < 50.0,
        "collected": collected,
        "target": target,
        "skipped_or_regenerated": skipped,
        "hdf5_count": count_files(data_dir / "data", "episode*.hdf5"),
        "video_count": count_files(data_dir / "video", "episode*.mp4"),
        "instruction_count": count_files(data_dir / "instructions", "episode*.json"),
        "data_dir": str(data_dir),
        "log_path": str(log_path),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--logs-dir", default="all_in_one/dynamic_benchmark_20260512/logs")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    logs_dir = Path(args.logs_dir)
    rows = [summarize_task(task_key, template, args.run_id, logs_dir) for task_key, template in TASKS.items()]
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return

    for row in rows:
        status = "LOW" if row["expert_success_too_low"] else "WARN" if row["expert_success_warning"] else "OK"
        print(
            f"{row['task_key']}: status={status} expert_success={row['expert_success_rate_percent']}% "
            f"tries={row['expert_tries']} failed={row['expert_failed']} "
            f"collected={row['collected']}/{row['target']} "
            f"files=hdf5:{row['hdf5_count']} video:{row['video_count']} instr:{row['instruction_count']} "
            f"crop={row['pcd_crop']} head={row['collect_head_camera']} wrist={row['collect_wrist_camera']}"
        )


if __name__ == "__main__":
    main()
