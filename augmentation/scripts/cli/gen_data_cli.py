#!/usr/bin/env python3
"""Unified Python dispatcher for data generation helpers.

This file is intentionally thin:
- argparse only does command routing
- real logic stays in existing scripts/modules
- legacy single-file entry scripts remain callable for compatibility
"""

from __future__ import annotations

import argparse
import os
import runpy
import sys
from pathlib import Path
from typing import Mapping


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_ROOT = REPO_ROOT / "scripts"
UTILS_ROOT = SCRIPTS_ROOT / "utils"
VISUALIZE_ROOT = SCRIPTS_ROOT / "visualize"
GEN_DEMO_ENTRY = SCRIPTS_ROOT / "run_dynamicaug.py"
DEMO_GENERATION_TOOLS_ROOT = REPO_ROOT / "dynamic-augmentation" / "tools"
# 可视化核心脚本逐步收口到 dynamic-augmentation/visualization；CLI 只保留薄分发职责。
DYNAMICAUG_VISUALIZATION_ROOT = REPO_ROOT / "dynamic-augmentation" / "visualization"


def _run_script(script_path: Path, argv: list[str], env_updates: Mapping[str, str | None] | None = None) -> int:
    old_argv = sys.argv[:]
    old_env: dict[str, str | None] = {}
    if env_updates:
        for key, value in env_updates.items():
            old_env[key] = os.environ.get(key)
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    try:
        sys.argv = [str(script_path), *argv]
        try:
            runpy.run_path(str(script_path), run_name="__main__")
            return 0
        except SystemExit as exc:
            code = exc.code
            if code is None:
                return 0
            if isinstance(code, int):
                return code
            print(code, file=sys.stderr)
            return 1
    finally:
        sys.argv = old_argv
        if env_updates:
            for key, old_value in old_env.items():
                if old_value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = old_value


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Unified CLI for generation helper scripts")
    root = ap.add_subparsers(dest="group", required=True)

    tools = root.add_parser("tools", help="tooling helpers")
    tools_sub = tools.add_subparsers(dest="tool_cmd", required=True)

    cfg_info = tools_sub.add_parser("cfg-info", help="print key config fields")
    cfg_info.add_argument("--config-name", required=True)

    export_rgb = tools_sub.add_parser("export-rgb", help="export RGB frames from source h5")
    export_rgb.add_argument("--h5", required=True)
    export_rgb.add_argument("--out_dir", required=True)
    export_rgb.add_argument("--camera", default="head_camera")
    export_rgb.add_argument("--frame", type=int, default=0)
    export_rgb.add_argument("--all", action="store_true")
    export_rgb.add_argument("--color_order", default=os.getenv("DYNAMICAUG_RGB_ORDER", "rgb"), choices=["rgb", "bgr", "auto"])
    export_rgb.add_argument("--quality", type=int, default=95)
    export_rgb.add_argument("--format", default=os.getenv("DYNAMICAUG_EXPORT_FORMAT", "jpg"), choices=["jpg", "png"])
    export_rgb.add_argument("--prewarm", action="store_true")

    mask = tools_sub.add_parser("mask", help="run LangSAM mask generation")
    mask.add_argument("--image", required=True)
    mask.add_argument("--object_prompt", default="")
    mask.add_argument("--target_prompt", default="")
    mask.add_argument("--out_object", default="")
    mask.add_argument("--out_target", default="")
    mask.add_argument("--device", default=os.getenv("LANGSAM_DEVICE", "cpu"))
    mask.add_argument("--sam_type", default=os.getenv("LANGSAM_SAM_TYPE"))
    mask.add_argument("--sam_ckpt_path", default=os.getenv("LANGSAM_SAM_CKPT_PATH"))
    mask.add_argument("--gdino_model_ckpt_path", default=os.getenv("LANGSAM_GDINO_MODEL_CKPT_PATH"))
    mask.add_argument("--gdino_processor_ckpt_path", default=os.getenv("LANGSAM_GDINO_PROCESSOR_CKPT_PATH"))
    mask.add_argument("--pick", default=os.getenv("LANGSAM_PICK", "largest"), choices=["largest", "rightmost", "leftmost"])
    mask.add_argument("--only", default="both", choices=["both", "object", "target"])

    mask_batch = tools_sub.add_parser("mask-batch", help="run LangSAM mask generation for a TSV image list")
    mask_batch.add_argument("--list", required=True)
    mask_batch.add_argument("--object_prompt", default="")
    mask_batch.add_argument("--target_prompt", default="")
    mask_batch.add_argument("--device", default=os.getenv("LANGSAM_DEVICE", "cpu"))
    mask_batch.add_argument("--sam_type", default=os.getenv("LANGSAM_SAM_TYPE"))
    mask_batch.add_argument("--sam_ckpt_path", default=os.getenv("LANGSAM_SAM_CKPT_PATH"))
    mask_batch.add_argument("--gdino_model_ckpt_path", default=os.getenv("LANGSAM_GDINO_MODEL_CKPT_PATH"))
    mask_batch.add_argument("--gdino_processor_ckpt_path", default=os.getenv("LANGSAM_GDINO_PROCESSOR_CKPT_PATH"))
    mask_batch.add_argument("--pick", default=os.getenv("LANGSAM_PICK", "largest"), choices=["largest", "rightmost", "leftmost"])
    mask_batch.add_argument("--only", default="both", choices=["both", "object", "target"])

    run = root.add_parser("run", help="run generation entrypoints")
    run_sub = run.add_subparsers(dest="run_cmd", required=True)

    run_gen = run_sub.add_parser("gen", help="run hydra generation entry")
    run_gen.add_argument("--config-name", required=True, help="Hydra config name, e.g. beat_block_hammer_loop_1.yaml")
    run_gen.add_argument("overrides", nargs=argparse.REMAINDER, help="Hydra overrides")

    viz = root.add_parser("viz", help="visualization helpers")
    viz_sub = viz.add_subparsers(dest="viz_cmd", required=True)

    viz_dataset = viz_sub.add_parser("dataset", help="visualize generated dataset")
    viz_dataset.add_argument("--dataset_dir", required=True)
    viz_dataset.add_argument("--config", default="")
    viz_dataset.add_argument("--source_h5", default="")
    viz_dataset.add_argument("--source_root", default="")
    viz_dataset.add_argument("--ids_file", default="")
    viz_dataset.add_argument("--n_gen", type=int, default=None)
    viz_dataset.add_argument("--syn_start", type=int, default=None)
    viz_dataset.add_argument("--max_samples", type=int, default=20)
    viz_dataset.add_argument("--episodes", default="")
    viz_dataset.add_argument("--seed", type=int, default=None)
    viz_dataset.add_argument("--clear_mode", default="targeted", choices=["targeted", "all", "none"])

    viz_compare_endpose = viz_sub.add_parser("compare-endpose", help="compare source vs synth endpose visualization")
    viz_compare_endpose.add_argument("--source_h5", default=None)
    viz_compare_endpose.add_argument("--synth_h5", default=None)
    viz_compare_endpose.add_argument("--generated_dir", default=None)
    viz_compare_endpose.add_argument("--source_dir", default=None)
    viz_compare_endpose.add_argument("--ids_file", default=None)
    viz_compare_endpose.add_argument("--n_gen", type=int, default=4)
    viz_compare_endpose.add_argument("--pos_offset", type=int, default=0)
    viz_compare_endpose.add_argument("--idx", action="append", default=None)
    viz_compare_endpose.add_argument("--max", type=int, default=8)
    viz_compare_endpose.add_argument("--out_dir", default=None)
    viz_compare_endpose.add_argument("--cam", default="head_camera")
    viz_compare_endpose.add_argument("--vis", default="endpose", choices=["endpose", "rgb", "both"])
    viz_compare_endpose.add_argument("--fps", type=int, default=6)
    viz_compare_endpose.add_argument("--point_size", type=int, default=5)
    viz_compare_endpose.add_argument("--overlap_l2_thresh", type=float, default=0.001)
    viz_compare_endpose.add_argument("--fade_window", type=int, default=25)
    viz_compare_endpose.add_argument("--min_alpha", type=float, default=0.35)
    viz_compare_endpose.add_argument("--rgb_max_frames", type=int, default=None)

    convert = root.add_parser("convert", help="conversion / export helpers")
    convert_sub = convert.add_subparsers(dest="convert_cmd", required=True)

    export_pcd = convert_sub.add_parser("export-pcd-frames", help="export pointcloud frames to images")
    export_pcd.add_argument("--h5", required=True)
    export_pcd.add_argument("--key", default="pointcloud")
    export_pcd.add_argument("--out_dir", required=True)
    export_pcd.add_argument("--start", type=int, default=0)
    export_pcd.add_argument("--end", type=int, default=-1)
    export_pcd.add_argument("--stride", type=int, default=1)
    export_pcd.add_argument("--point_size", type=float, default=1.0)
    export_pcd.add_argument("--dpi", type=int, default=200)
    export_pcd.add_argument("--global_bounds", action="store_true")

    return ap


def main() -> int:
    ap = _build_parser()
    args = ap.parse_args()

    if args.group == "tools" and args.tool_cmd == "cfg-info":
        return _run_script(
            UTILS_ROOT / "dynamicaug_cfg_info.py",
            ["--config-name", args.config_name],
        )

    if args.group == "tools" and args.tool_cmd == "export-rgb":
        argv = [
            "--h5", args.h5,
            "--out_dir", args.out_dir,
            "--camera", args.camera,
            "--color_order", args.color_order,
            "--quality", str(args.quality),
            "--format", args.format,
        ]
        if args.all:
            argv.append("--all")
        else:
            argv.extend(["--frame", str(args.frame)])
        if args.prewarm:
            argv.append("--prewarm")
        return _run_script(UTILS_ROOT / "h5_export_rgb.py", argv)

    if args.group == "tools" and args.tool_cmd == "mask":
        argv = [
            "--image", args.image,
            "--object_prompt", args.object_prompt,
            "--target_prompt", args.target_prompt,
            "--out_object", args.out_object,
            "--out_target", args.out_target,
            "--device", args.device,
            "--pick", args.pick,
            "--only", args.only,
        ]
        if args.sam_type:
            argv.extend(["--sam_type", args.sam_type])
        if args.sam_ckpt_path:
            argv.extend(["--sam_ckpt_path", args.sam_ckpt_path])
        if args.gdino_model_ckpt_path:
            argv.extend(["--gdino_model_ckpt_path", args.gdino_model_ckpt_path])
        if args.gdino_processor_ckpt_path:
            argv.extend(["--gdino_processor_ckpt_path", args.gdino_processor_ckpt_path])
        return _run_script(UTILS_ROOT / "langsam_mask.py", argv)

    if args.group == "tools" and args.tool_cmd == "mask-batch":
        argv = [
            "--list", args.list,
            "--object_prompt", args.object_prompt,
            "--target_prompt", args.target_prompt,
            "--device", args.device,
            "--pick", args.pick,
            "--only", args.only,
        ]
        if args.sam_type:
            argv.extend(["--sam_type", args.sam_type])
        if args.sam_ckpt_path:
            argv.extend(["--sam_ckpt_path", args.sam_ckpt_path])
        if args.gdino_model_ckpt_path:
            argv.extend(["--gdino_model_ckpt_path", args.gdino_model_ckpt_path])
        if args.gdino_processor_ckpt_path:
            argv.extend(["--gdino_processor_ckpt_path", args.gdino_processor_ckpt_path])
        return _run_script(UTILS_ROOT / "langsam_mask_batch.py", argv)

    if args.group == "run" and args.run_cmd == "gen":
        argv = [f"--config-name={args.config_name}", *args.overrides]
        return _run_script(GEN_DEMO_ENTRY, argv)

    if args.group == "viz" and args.viz_cmd == "dataset":
        env_updates = {
            "AUTO_VIS_DATASET": args.dataset_dir,
            "AUTO_VIS_CONFIG": args.config or None,
            "AUTO_VIS_SOURCE_H5": args.source_h5 or None,
            "AUTO_VIS_SOURCE_ROOT": args.source_root or None,
            "AUTO_VIS_IDS_FILE": args.ids_file or None,
            "AUTO_VIS_N_GEN": str(args.n_gen) if args.n_gen is not None else None,
            "AUTO_VIS_SYN_START": str(args.syn_start) if args.syn_start is not None else None,
            "AUTO_VIS_MAX_SAMPLES": str(args.max_samples),
            "AUTO_VIS_EPISODES": args.episodes or None,
            "AUTO_VIS_SEED": str(args.seed) if args.seed is not None else None,
            "AUTO_VIS_CLEAR_MODE": args.clear_mode,
        }
        return _run_script(DEMO_GENERATION_TOOLS_ROOT / "visualize_dataset_batch.py", [], env_updates=env_updates)

    if args.group == "viz" and args.viz_cmd == "compare-endpose":
        argv = []
        for key in ["source_h5", "synth_h5", "generated_dir", "source_dir", "ids_file", "out_dir"]:
            value = getattr(args, key)
            if value is not None:
                argv.extend([f"--{key}", str(value)])
        argv.extend([
            "--n_gen", str(args.n_gen),
            "--pos_offset", str(args.pos_offset),
            "--max", str(args.max),
            "--cam", args.cam,
            "--vis", args.vis,
            "--fps", str(args.fps),
            "--point_size", str(args.point_size),
            "--overlap_l2_thresh", str(args.overlap_l2_thresh),
            "--fade_window", str(args.fade_window),
            "--min_alpha", str(args.min_alpha),
        ])
        if args.idx:
            for idx in args.idx:
                argv.extend(["--idx", str(idx)])
        if args.rgb_max_frames is not None:
            argv.extend(["--rgb_max_frames", str(args.rgb_max_frames)])
        return _run_script(DYNAMICAUG_VISUALIZATION_ROOT / "compare_endpose.py", argv)

    if args.group == "convert" and args.convert_cmd == "export-pcd-frames":
        argv = [
            "--h5", args.h5,
            "--key", args.key,
            "--out_dir", args.out_dir,
            "--start", str(args.start),
            "--end", str(args.end),
            "--stride", str(args.stride),
            "--point_size", str(args.point_size),
            "--dpi", str(args.dpi),
        ]
        if args.global_bounds:
            argv.append("--global_bounds")
        return _run_script(UTILS_ROOT / "h5_export_pcd_frames.py", argv)

    ap.error("Unsupported command")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
