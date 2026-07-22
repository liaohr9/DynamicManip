#!/usr/bin/env python3
"""可视化对比：源数据 vs 合成数据。

支持两种用法：
1) 直接给定一对 HDF5：--source_h5 / --synth_h5
2) 给定 generated episodes 目录 + uniform50 id list + idx 映射：
   - 生成 episodes 按 episode 数字排序后得到序列位置 pos(0-based)
   - 源 episode 由 ids[pos//n_gen] 决定（默认 n_gen=4）
   - 组内编号为 pos%n_gen（即你说的 idx%4）

默认会输出：
- endpose 轨迹在相机视角下的叠加视频（mp4 + gif）
- （可选）RGB 左右拼接对比视频（mp4 + gif）
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import sys

import h5py
import numpy as np

import cv2
import imageio

THIS_DIR = os.path.abspath(os.path.dirname(__file__))
REPO_ROOT = os.path.abspath(os.path.join(THIS_DIR, os.pardir, os.pardir))
DYNAMICAUG_ROOT = os.path.join(REPO_ROOT, "dynamic-augmentation")
if DYNAMICAUG_ROOT not in sys.path:
    sys.path.insert(0, DYNAMICAUG_ROOT)

from visualization.contracts import EndPoseOverlaySpec
from visualization.endpose_renderer import load_endpose_xyz, render_endpose_pair as shared_render_endpose_pair


def _episode_index(path: str) -> int:
    m = re.search(r"episode(?:_)?(\d+)\.hdf5$", os.path.basename(path))
    return int(m.group(1)) if m else -1


def _parse_ids_file(path: str) -> list[int]:
    # allow comma / whitespace / comments
    with open(path, "r", encoding="utf-8") as f:
        txt = f.read()
    # drop comments
    lines = []
    for ln in txt.splitlines():
        ln = ln.split("#", 1)[0].strip()
        if ln:
            lines.append(ln)
    raw = ",".join(lines)
    ids = []
    for t in re.split(r"[\s,]+", raw.strip()):
        if not t:
            continue
        ids.append(int(t))
    return ids


def _read_rgb(h5_path: str, cam_name: str = "head_camera") -> np.ndarray:
    with h5py.File(h5_path, "r") as f:
        g = f["observation"][cam_name]
        rgb = np.asarray(g["rgb"][...])
    if rgb.ndim != 4 or rgb.shape[-1] != 3:
        raise ValueError(f"unexpected rgb shape in {h5_path}: {rgb.shape}")
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    return rgb


def render_rgb_pair(source_hdf5: str, synth_hdf5: str, output_path: str, cam_name: str = "head_camera", fps: int = 6, max_frames: int | None = None):
    src = _read_rgb(source_hdf5, cam_name=cam_name)
    syn = _read_rgb(synth_hdf5, cam_name=cam_name)
    T = min(src.shape[0], syn.shape[0])
    if max_frames is not None:
        T = min(T, int(max_frames))
    if T <= 0:
        raise ValueError("empty rgb")

    H = int(src.shape[1])
    W = int(src.shape[2])
    out_mp4 = output_path if output_path.endswith(".mp4") else (output_path + ".mp4")
    os.makedirs(os.path.dirname(out_mp4) or ".", exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"avc1")
    vw = cv2.VideoWriter(out_mp4, fourcc, int(fps), (W * 2, H))
    if not vw.isOpened():
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        vw = cv2.VideoWriter(out_mp4, fourcc, int(fps), (W * 2, H))

    gif_frames = []
    for t in range(T):
        a = src[t]
        b = syn[t]
        img = np.concatenate([a, b], axis=1)  # RGB
        # OpenCV expects BGR
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        cv2.putText(bgr, f"t={t}", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(bgr, "SRC", (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(bgr, "SYN", (W + 15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
        if vw.isOpened():
            vw.write(bgr)
        gif_frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    if vw.isOpened():
        vw.release()

    gif_path = out_mp4.replace(".mp4", ".gif")
    imageio.mimsave(gif_path, gif_frames, fps=int(fps), loop=0)
    return out_mp4, gif_path


def render_endpose_pair(source_hdf5, synth_hdf5, output_video='endpose_comparison.mp4', cam_name='head_camera', overlap_l2_thresh=0.001, fade_window=25, min_alpha=0.35, fps: int = 6, point_size: int = 5):
    source_endpose = load_endpose_xyz(source_hdf5, active_arm="right")
    synth_endpose = load_endpose_xyz(synth_hdf5, active_arm="right")

    common_frames = min(len(source_endpose), len(synth_endpose))
    total_frames = max(len(source_endpose), len(synth_endpose))
    print(f"源 endpose 帧数: {len(source_endpose)}，合成 endpose 帧数: {len(synth_endpose)}，可视化帧数: {total_frames}")

    # 差异统计只在双方都有对应帧的重叠区间内计算；尾段由 shared renderer 单侧绘制。
    if common_frames > 0:
        diff = np.abs(source_endpose[:common_frames] - synth_endpose[:common_frames])
        max_diff = np.max(diff, axis=0)
        mean_diff = np.mean(diff, axis=0)
        print(f"Endpose 重叠区间: 前 {common_frames} 帧")
        print(f"Endpose 最大位置差异: X={max_diff[0]:.6f}, Y={max_diff[1]:.6f}, Z={max_diff[2]:.6f}")
        print(f"Endpose 平均位置差异: X={mean_diff[0]:.6f}, Y={mean_diff[1]:.6f}, Z={mean_diff[2]:.6f}")
    else:
        print("Endpose 无重叠帧，跳过差异统计，仅做单侧轨迹可视化。")
    print(f"Overlap L2 阈值: {overlap_l2_thresh}")
    print(f"Fade window: {fade_window}, min_alpha: {min_alpha}")

    output_video = os.path.abspath(output_video)
    os.makedirs(os.path.dirname(output_video) or ".", exist_ok=True)
    shared_render_endpose_pair(
        source_hdf5,
        synth_hdf5,
        output_video,
        EndPoseOverlaySpec(
            active_arm="right",
            camera_name=cam_name,
            fps=int(fps),
            point_size=int(point_size),
            overlap_l2_thresh=float(overlap_l2_thresh),
            fade_window=int(fade_window),
            min_alpha=float(min_alpha),
        ),
    )
    print(f"视频保存到: {output_video}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source_h5", type=str, default=None, help="直接指定源 episode hdf5")
    ap.add_argument("--synth_h5", type=str, default=None, help="直接指定合成 episode hdf5")

    ap.add_argument("--generated_dir", type=str, default=None, help="generated/*_episodes 目录")
    ap.add_argument("--source_dir", type=str, default=None, help="源 episode*.hdf5 所在目录")
    ap.add_argument("--ids_file", type=str, default=None, help="uniform50 id list 文件（支持逗号/注释）")
    ap.add_argument("--n_gen", type=int, default=4, help="每个源 episode 生成的数量（默认 4）")
    ap.add_argument("--pos_offset", type=int, default=0, help="对 pos 做偏移：use (pos-pos_offset) 进行映射")

    ap.add_argument("--idx", type=int, action="append", default=None, help="要可视化的 generated 序列位置pos(0-based)，可重复")
    ap.add_argument("--max", type=int, default=8, help="未指定 --idx 时，默认可视化前 max 个")

    ap.add_argument("--out_dir", type=str, default=None, help="输出目录（默认: generated_dir/vis_compare 或当前目录）")
    ap.add_argument("--cam", type=str, default="head_camera")
    ap.add_argument("--vis", type=str, default="endpose", choices=["endpose", "rgb", "both"])

    ap.add_argument("--fps", type=int, default=6)
    ap.add_argument("--point_size", type=int, default=5)
    ap.add_argument("--overlap_l2_thresh", type=float, default=0.001)
    ap.add_argument("--fade_window", type=int, default=25)
    ap.add_argument("--min_alpha", type=float, default=0.35)
    ap.add_argument("--rgb_max_frames", type=int, default=None)

    args = ap.parse_args()

    def _run_pair(src_h5: str, syn_h5: str, tag: str, out_dir: str) -> None:
        base = os.path.join(out_dir, tag)
        if args.vis in ["endpose", "both"]:
            render_endpose_pair(
                src_h5,
                syn_h5,
                output_video=base + "_endpose.mp4",
                cam_name=args.cam,
                overlap_l2_thresh=float(args.overlap_l2_thresh),
                fade_window=int(args.fade_window),
                min_alpha=float(args.min_alpha),
                fps=int(args.fps),
                point_size=int(args.point_size),
            )
        if args.vis in ["rgb", "both"]:
            out_mp4, out_gif = render_rgb_pair(
                src_h5,
                syn_h5,
                output_path=base + "_rgb_pair.mp4",
                cam_name=args.cam,
                fps=int(args.fps),
                max_frames=args.rgb_max_frames,
            )
            print(f"RGB 对比视频保存到: {out_mp4} / {out_gif}")

    # Mode A: explicit pair
    if args.source_h5 and args.synth_h5:
        out_dir = args.out_dir or os.getcwd()
        os.makedirs(out_dir, exist_ok=True)
        _run_pair(os.path.expanduser(args.source_h5), os.path.expanduser(args.synth_h5), "pair", out_dir)
        return 0

    # Mode B: directory + mapping
    if not args.generated_dir:
        raise SystemExit("Need --source_h5/--synth_h5 or --generated_dir")
    if not args.source_dir:
        raise SystemExit("Need --source_dir when using --generated_dir")
    if not args.ids_file:
        raise SystemExit("Need --ids_file when using --generated_dir")

    gen_dir = os.path.expanduser(args.generated_dir)
    src_dir = os.path.expanduser(args.source_dir)
    ids_file = os.path.expanduser(args.ids_file)
    ids = _parse_ids_file(ids_file)
    if not ids:
        raise SystemExit(f"Empty ids list: {ids_file}")

    gen_paths = sorted(glob.glob(os.path.join(gen_dir, "episode*.hdf5")), key=_episode_index)
    if not gen_paths:
        raise SystemExit(f"No episode*.hdf5 under: {gen_dir}")

    out_dir = args.out_dir or os.path.join(gen_dir, "vis_compare")
    os.makedirs(out_dir, exist_ok=True)

    if args.idx:
        positions = [int(x) for x in args.idx]
    else:
        positions = list(range(min(int(args.max), len(gen_paths))))

    for pos in positions:
        if pos < 0 or pos >= len(gen_paths):
            print(f"Skip pos={pos}: out of range (0..{len(gen_paths)-1})")
            continue
        mapped = int(pos) - int(args.pos_offset)
        if mapped < 0:
            print(f"Skip pos={pos}: mapped pos={mapped} < 0 (pos_offset={args.pos_offset})")
            continue

        src_list_i = mapped // int(args.n_gen)
        k = mapped % int(args.n_gen)
        if src_list_i < 0 or src_list_i >= len(ids):
            print(f"Skip pos={pos}: mapped src_list_i={src_list_i} out of ids range (len={len(ids)})")
            continue
        src_ep_id = int(ids[src_list_i])
        src_h5 = os.path.join(src_dir, f"episode{src_ep_id}.hdf5")
        syn_h5 = gen_paths[pos]
        syn_ep_idx = _episode_index(syn_h5)
        if not os.path.exists(src_h5):
            print(f"Skip pos={pos}: source not found: {src_h5}")
            continue

        tag = f"pos{pos:04d}_src{src_ep_id:03d}_k{k}_syn{syn_ep_idx:05d}"
        print(f"\n=== {tag} ===\nSRC: {src_h5}\nSYN: {syn_h5}")
        _run_pair(src_h5, syn_h5, tag, out_dir)

    print(f"\n输出目录: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())