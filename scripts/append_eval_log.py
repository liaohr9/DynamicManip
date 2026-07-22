#!/usr/bin/env python3
"""Append DynamicAug eval summaries to one JSONL log."""

import argparse
import json
import re
from datetime import datetime
from pathlib import Path


SUCCESS_RE = re.compile(r"Success Rate:\s*(\d+)\s*/\s*(\d+)\s*=\s*([0-9.]+)%")
LOOP_SUCCESS_RE = re.compile(r"Loop Success Rate:\s*(\d+)\s*/\s*(\d+)\s*=\s*([0-9.]+)%")


def parse_metric(text, pattern):
    match = pattern.search(text)
    if not match:
        return None
    return {
        "success": int(match.group(1)),
        "total": int(match.group(2)),
        "percent": float(match.group(3)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log-file", required=True)
    parser.add_argument("--task-key", required=True)
    parser.add_argument("--task-name", required=True)
    parser.add_argument("--task-config", required=True)
    parser.add_argument("--config-name", required=True)
    parser.add_argument("--exp-tag", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--checkpoint-num", required=True)
    parser.add_argument("--eval-dir", required=True)
    parser.add_argument("--train-log", required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()

    eval_dir = Path(args.eval_dir).resolve()
    result_file = eval_dir / "_result.txt"
    if not result_file.is_file():
        raise FileNotFoundError(f"Missing eval result file: {result_file}")

    result_text = result_file.read_text(encoding="utf-8", errors="replace")
    entry = {
        "logged_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "run_id": args.run_id,
        "task_key": args.task_key,
        "task_name": args.task_name,
        "task_config": args.task_config,
        "dp3_config": args.config_name,
        "exp_tag": args.exp_tag,
        "seed": args.seed,
        "checkpoint_num": args.checkpoint_num,
        "eval_dir": str(eval_dir),
        "result_file": str(result_file),
        "visualization_path": str(eval_dir),
        "train_log": str(Path(args.train_log).resolve()),
        "success_rate": parse_metric(result_text, SUCCESS_RE),
        "loop_success_rate": parse_metric(result_text, LOOP_SUCCESS_RE),
    }

    log_file = Path(args.log_file)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with log_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    success = entry["success_rate"]
    if success is None:
        print(f"logged {args.task_key}: success_rate=unknown eval_dir={eval_dir}")
    else:
        print(
            f"logged {args.task_key}: "
            f"{success['success']}/{success['total']}={success['percent']:.1f}% "
            f"eval_dir={eval_dir}"
        )


if __name__ == "__main__":
    main()
