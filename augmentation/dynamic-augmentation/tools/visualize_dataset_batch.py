#!/usr/bin/env python3
"""一键可视化生成数据集（点云 / endpose）。

使用方法：
    1) 修改下方 DATASET_DIR 为合成数据集的绝对路径，或用环境变量覆盖。
    2) 运行：python tools/visualize_dataset_batch.py

本脚本会：
    - 随机抽取至多 20 条 episode（默认 10，可通过环境变量覆盖）
    - 生成点云视频
    - 生成 endpose 轨迹对比 GIF（源 vs 合成）

输出路径：
    <DATASET_DIR>/visualizations/
        ├── pointcloud/
        └── endpose/
"""

from __future__ import annotations

import json
import os
import sys
import importlib
import time

THIS_DIR = os.path.abspath(os.path.dirname(__file__))
REPO_ROOT = os.path.abspath(os.path.join(THIS_DIR, os.pardir, os.pardir))
SRC_ROOT = os.path.join(REPO_ROOT, "dynamic-augmentation")
if SRC_ROOT not in sys.path:
    sys.path.insert(0, SRC_ROOT)
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from visualization.contracts import EndPoseOverlaySpec
from visualization.dataset_visualizer import build_dataset_jobs
from visualization.endpose_renderer import render_endpose_pair

pointcloud_renderer = importlib.import_module("visualization.pointcloud_renderer")
profile_config = importlib.import_module("visualization.profile_config")


CONFIG = profile_config.load_auto_visualize_config()


def _profiling_enabled() -> bool:
    return str(os.getenv("DYNAMICAUG_PROFILE_VIZ", "")).strip().lower() in {"1", "true", "yes", "on"}


def _write_viz_profile(payload: dict) -> None:
    profile_path = os.getenv("DYNAMICAUG_PROFILE_VIZ_PATH", "").strip()
    if not profile_path:
        return
    parent = os.path.dirname(profile_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(profile_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")


def main() -> int:
    wall_start = time.perf_counter()
    profile_enabled = _profiling_enabled()
    dataset_dir = os.path.expanduser(CONFIG.dataset_request.dataset_dir)
    if not os.path.isdir(dataset_dir):
        raise FileNotFoundError(f"数据集目录不存在: {dataset_dir}")

    cfg_path, source_h5, forced_paths, sample_paths, output_dirs, jobs, ids, syn_start = build_dataset_jobs(
        CONFIG.dataset_request,
        REPO_ROOT,
    )
    print(f"【profile】{CONFIG.profile_name}")
    print(f"【配置】{cfg_path}")
    print(f"【点云相机】camera_view={CONFIG.pointcloud_spec.camera_view.mode} | world_view={CONFIG.pointcloud_spec.world_view.mode}")
    if CONFIG.dataset_request.source_root:
        print(f"【源数据根目录】{CONFIG.dataset_request.source_root}")
    else:
        print(f"【源数据】{source_h5}")
    if CONFIG.dataset_request.ids_file:
        print(f"【映射】ids_file={CONFIG.dataset_request.ids_file} | n_gen={CONFIG.dataset_request.n_gen} | syn_start={syn_start} | ids_len={len(ids)}")
    else:
        print(f"【索引】syn_start={syn_start} (可用 AUTO_VIS_SYN_START 覆盖)")
    if forced_paths:
        print(f"【抽样】指定 {len(forced_paths)} 条 episode：{[os.path.basename(p) for p in forced_paths]}")
    print(f"【抽样】随机选择 {len(sample_paths) - len(forced_paths)} 条 episode")

    profiling_rows = []

    for job in jobs:
        episode_wall_start = time.perf_counter()
        ep_path = job.episode_path
        ep_name = job.episode_name
        print(f"\n【Episode】{ep_name}")

        ep_source_h5 = job.source_h5
        note = job.source_note
        active_arm = job.active_arm
        print(f"  active_arm：{active_arm}")

        row = {
            "episode": ep_name,
            "episode_path": ep_path,
            "source_h5": ep_source_h5,
            "active_arm": active_arm,
        }

        try:
            pc_start = time.perf_counter()
            pc_camera_path = pointcloud_renderer.render_pointcloud_h5(
                ep_path,
                output_dirs.pointcloud_camera_dir,
                CONFIG.pointcloud_spec.camera_view,
                source_h5=ep_source_h5,
            )
            pc_world_path = pointcloud_renderer.render_pointcloud_h5(
                ep_path,
                output_dirs.pointcloud_world_dir,
                CONFIG.pointcloud_spec.world_view,
                source_h5=ep_source_h5,
            )
            pc_end = time.perf_counter()
            row["pointcloud_camera_view_mp4"] = pc_camera_path
            row["pointcloud_world_view_mp4"] = pc_world_path
            row["pointcloud_s"] = pc_end - pc_start
            print(f"  点云视频(camera_view)：{pc_camera_path}")
            print(f"  点云视频(world_view)：{pc_world_path}")
            if profile_enabled:
                print(f"  [PROFILE] pointcloud_s={row['pointcloud_s']:.3f}")
        except Exception as e:
            row["pointcloud_error"] = str(e)
            print(f"  [警告] 点云可视化失败：{e}")

        try:
            print(f"  源数据：{ep_source_h5} ({note})")
            endpose_out = os.path.join(output_dirs.endpose_dir, ep_name.replace(".hdf5", ".gif"))
            endpose_start = time.perf_counter()
            _, gif_path = render_endpose_pair(
                ep_source_h5,
                ep_path,
                endpose_out,
                EndPoseOverlaySpec(
                    active_arm=active_arm,
                    camera_name=CONFIG.camera_name,
                    fps=CONFIG.fps,
                    point_size=CONFIG.point_size,
                    overlap_l2_thresh=CONFIG.overlap_l2_thresh,
                    fade_window=CONFIG.fade_window,
                    min_alpha=CONFIG.min_alpha,
                ),
            )
            endpose_end = time.perf_counter()
            row["endpose_gif"] = gif_path
            row["endpose_s"] = endpose_end - endpose_start
            if gif_path:
                print(f"  endpose GIF：{gif_path}")
            if profile_enabled:
                print(f"  [PROFILE] endpose_s={row['endpose_s']:.3f}")
        except Exception as e:
            row["endpose_error"] = str(e)
            print(f"  [警告] endpose 可视化失败：{e}")

        row["total_episode_viz_s"] = time.perf_counter() - episode_wall_start
        profiling_rows.append(row)

    if profile_enabled:
        payload = {
            "schema_version": "demogen_viz_profile/v1",
            "dataset_dir": dataset_dir,
            "out_root": output_dirs.root_dir,
            "pointcloud_camera_view_mode": CONFIG.pointcloud_spec.camera_view.mode,
            "pointcloud_world_view_mode": CONFIG.pointcloud_spec.world_view.mode,
            "pointcloud_camera_view_point_size": CONFIG.pointcloud_spec.camera_view.point_size,
            "pointcloud_world_view_point_size": CONFIG.pointcloud_spec.world_view.point_size,
            "pointcloud_world_view_show_axes": CONFIG.pointcloud_spec.world_view.world_show_axes,
            "camera_name": CONFIG.camera_name,
            "episode_count": len(profiling_rows),
            "episodes": profiling_rows,
            "total_viz_s": time.perf_counter() - wall_start,
        }
        _write_viz_profile(payload)
        print(f"[PROFILE] viz_total_s={payload['total_viz_s']:.3f}")

    print(f"\n【完成】输出目录：{output_dirs.root_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
