"""点云处理流水线工具。

本模块负责可组合的点云后处理流程，例如可见性裁剪、随机/FPS 重采样、
以及裁剪后统一补采样。它只编排点云处理步骤，不承担具体任务语义、
场景编辑或数据集写入职责。
"""
from __future__ import annotations

import time
from typing import Callable, Iterable, Optional, Sequence, Tuple

import numpy as np

from . import pcd_utils


def _profiler_stage_name(profile_prefix: Optional[str], suffix: str) -> str:
    prefix = str(profile_prefix or 'resample')
    suffix_text = str(suffix or '').strip()
    return f'{prefix}.{suffix_text}' if suffix_text else prefix


def _profiler_record_event(profiler, stage_name: str, **payload) -> None:
    if profiler is None or not hasattr(profiler, 'record_event'):
        return
    try:
        profiler.record_event(stage_name, **payload)
    except Exception:
        return


def _profiler_add_timing(profiler, stage_name: str, duration_s: float) -> None:
    if profiler is None:
        return
    try:
        if hasattr(profiler, 'count'):
            profiler.count(stage_name)
        if hasattr(profiler, 'add_timing'):
            profiler.add_timing(stage_name, duration_s)
    except Exception:
        return


def clip_pcd_by_visibility(
    pcd: np.ndarray,
    frame_idx: int,
    get_visibility_cameras: Callable[[], Sequence[str]],
    get_camera_params: Callable[[str, int], Optional[Tuple[np.ndarray, np.ndarray, int, int]]],
    *,
    mode: str,
) -> np.ndarray:
    if pcd is None:
        return pcd
    if pcd.size == 0:
        return pcd
    cams = get_visibility_cameras()
    masks = None
    for cam_name in cams:
        params = get_camera_params(cam_name, frame_idx)
        if params is None:
            continue
        K, E, w, h = params
        m = pcd_utils.visibility_mask_world_pcd(pcd[:, :3], K, E, w, h, mode=mode)
        masks = m if masks is None else (masks | m)
    if masks is None:
        return pcd
    return pcd[masks]


def resample_pcd_random(pcd: np.ndarray, target_n: int) -> np.ndarray:
    if target_n <= 0:
        return pcd
    if pcd is None:
        return pcd
    if pcd.size == 0 or pcd.shape[0] == 0:
        return np.zeros((target_n, 6), dtype=np.float32)
    n = int(pcd.shape[0])
    if n == target_n:
        return pcd
    replace = n < target_n
    idx = np.random.choice(n, size=target_n, replace=replace)
    return pcd[idx]


def fps_indices_numpy(xyz: np.ndarray, k: int, random_start: bool = True) -> np.ndarray:
    """Torch-free farthest-point sampling for CPU/default paths."""
    if k <= 0:
        return np.zeros((0,), dtype=np.int64)
    if xyz is None or xyz.size == 0:
        return np.zeros((k,), dtype=np.int64)

    pts = np.asarray(xyz, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] < 3:
        raise ValueError(f'xyz 必须是 (N,3+) 数组，当前 shape={pts.shape}')
    if pts.shape[1] != 3:
        pts = pts[:, :3]
    n = int(pts.shape[0])
    if n <= 0:
        return np.zeros((k,), dtype=np.int64)
    if n == 1:
        return np.zeros((k,), dtype=np.int64)

    out = np.empty((k,), dtype=np.int64)
    dist = np.full((n,), np.inf, dtype=np.float32)
    delta = np.empty_like(pts, dtype=np.float32)
    cur_dist = np.empty((n,), dtype=np.float32)
    farthest = int(np.random.randint(0, n)) if random_start else 0

    limit = min(n, k)
    for i in range(limit):
        out[i] = farthest
        centroid = pts[farthest]
        np.subtract(pts, centroid, out=delta)
        np.einsum('ij,ij->i', delta, delta, out=cur_dist, dtype=np.float32)
        np.minimum(dist, cur_dist, out=dist)
        farthest = int(np.argmax(dist))

    if n < k:
        out[n:k] = np.random.randint(0, n, size=(k - n,), dtype=np.int64)
    return out


def fps_indices_torch(
    xyz: np.ndarray,
    k: int,
    use_cuda: bool = True,
    random_start: bool = True,
    *,
    profiler=None,
    profile_prefix: str | None = None,
) -> np.ndarray:
    if k <= 0:
        return np.zeros((0,), dtype=np.int64)
    if xyz is None or xyz.size == 0:
        return np.zeros((k,), dtype=np.int64)
    n = int(xyz.shape[0])
    if n <= 0:
        return np.zeros((k,), dtype=np.int64)

    if not bool(use_cuda):
        cpu_stage = _profiler_stage_name(profile_prefix, 'fps_indices_numpy')
        cpu_start = time.perf_counter()
        out = fps_indices_numpy(xyz, k, random_start=random_start)
        _profiler_add_timing(profiler, cpu_stage, time.perf_counter() - cpu_start)
        return out

    try:
        import torch
    except Exception as exc:
        raise RuntimeError(
            "FPS 采样请求使用 torch/CUDA，但当前环境无法导入 torch。"
            "请修复 torch 环境，或显式设置 pcd_fps_use_cuda=false 以使用 CPU FPS。"
        ) from exc

    if not torch.cuda.is_available():
        raise RuntimeError(
            "FPS 采样请求使用 CUDA，但当前环境没有可用 CUDA。"
            "请修复 CUDA 环境，或显式设置 pcd_fps_use_cuda=false 以使用 CPU FPS。"
        )

    device = torch.device('cuda')
    pts_xyz = xyz[:, :3] if int(np.asarray(xyz).shape[1]) != 3 else xyz
    h2d_stage = _profiler_stage_name(profile_prefix, 'h2d')
    loop_stage = _profiler_stage_name(profile_prefix, 'fps_loop')
    d2h_stage = _profiler_stage_name(profile_prefix, 'd2h')

    h2d_start = time.perf_counter()
    try:
        pts = torch.as_tensor(pts_xyz, dtype=torch.float32, device=device)
        if profiler is not None and device.type == 'cuda':
            torch.cuda.synchronize(device)
    except Exception as exc:
        raise RuntimeError(
            "FPS CUDA 采样执行失败；请修复 torch/CUDA 环境，"
            "或显式设置 pcd_fps_use_cuda=false 以使用 CPU FPS。"
        ) from exc
    _profiler_add_timing(profiler, h2d_stage, time.perf_counter() - h2d_start)

    loop_start = time.perf_counter()
    try:
        if n < k:
            pad = torch.randint(0, n, (k - n,), device=device)
            idx = torch.cat([torch.arange(n, device=device), pad], dim=0)
        else:
            idx = torch.empty((k,), dtype=torch.long, device=device)
            dist = torch.full((n,), 1e10, dtype=torch.float32, device=device)
            farthest = int(torch.randint(0, n, (1,), device=device).item()) if random_start else 0
            for i in range(k):
                idx[i] = farthest
                centroid = pts[farthest].view(1, 3)
                d = torch.sum((pts - centroid) ** 2, dim=1)
                dist = torch.minimum(dist, d)
                farthest = int(torch.argmax(dist).item())
        if profiler is not None and device.type == 'cuda':
            torch.cuda.synchronize(device)
    except Exception as exc:
        raise RuntimeError(
            "FPS CUDA 采样执行失败；请修复 torch/CUDA 环境，"
            "或显式设置 pcd_fps_use_cuda=false 以使用 CPU FPS。"
        ) from exc
    _profiler_add_timing(profiler, loop_stage, time.perf_counter() - loop_start)

    d2h_start = time.perf_counter()
    out = idx.detach().to('cpu').numpy().astype(np.int64)
    _profiler_add_timing(profiler, d2h_stage, time.perf_counter() - d2h_start)
    return out


def resample_pcd(
    pcd: np.ndarray,
    target_n: int,
    *,
    mode: str = 'fps',
    fps_use_cuda: bool = True,
    fps_random_start: bool = True,
    profiler=None,
    profile_prefix: str | None = None,
) -> np.ndarray:
    if target_n <= 0:
        return pcd
    if pcd is None:
        return pcd
    if pcd.size == 0 or pcd.shape[0] == 0:
        return np.zeros((target_n, 6), dtype=np.float32)
    n = int(pcd.shape[0])
    if n == target_n:
        return pcd

    mode_normalized = str(mode).lower()
    _profiler_record_event(
        profiler,
        _profiler_stage_name(profile_prefix, 'input'),
        input_count=int(n),
        target_n=int(target_n),
        mode=mode_normalized,
        fps_use_cuda=bool(fps_use_cuda),
        pcd_dtype=str(getattr(pcd, 'dtype', type(pcd))),
        feature_dim=int(pcd.shape[1]) if getattr(pcd, 'ndim', 0) == 2 else -1,
    )
    if mode_normalized == 'random':
        random_stage = _profiler_stage_name(profile_prefix, 'random')
        random_start_t = time.perf_counter()
        out = resample_pcd_random(pcd, target_n)
        _profiler_add_timing(profiler, random_stage, time.perf_counter() - random_start_t)
        return out

    xyz_stage = _profiler_stage_name(profile_prefix, 'xyz_prep')
    xyz_start_t = time.perf_counter()
    xyz = pcd if (getattr(pcd, 'ndim', 0) == 2 and int(pcd.shape[1]) == 3) else pcd[:, :3]
    _profiler_add_timing(profiler, xyz_stage, time.perf_counter() - xyz_start_t)

    idx = fps_indices_torch(
        xyz,
        target_n,
        use_cuda=fps_use_cuda,
        random_start=fps_random_start,
        profiler=profiler,
        profile_prefix=_profiler_stage_name(profile_prefix, 'fps'),
    )
    gather_stage = _profiler_stage_name(profile_prefix, 'cpu_gather')
    gather_start_t = time.perf_counter()
    try:
        out = pcd[idx]
    except Exception:
        raise RuntimeError("FPS 重采样索引无效，无法安全回退到随机采样。")
    _profiler_add_timing(profiler, gather_stage, time.perf_counter() - gather_start_t)
    return out


def post_clip_and_resample(
    pcd: np.ndarray,
    frame_idx: int,
    *,
    clip_func: Callable[[np.ndarray, int], np.ndarray],
    pcd_crop: bool,
    pcd_crop_bbox: Optional[np.ndarray],
    target_n: int,
    sampling_mode: str,
    fps_use_cuda: bool,
    fps_random_start: bool,
) -> np.ndarray:
    clipped = clip_func(pcd, frame_idx)

    if pcd_crop and clipped is not None and clipped.size != 0:
        try:
            bb = np.asarray(pcd_crop_bbox, dtype=np.float32)
            if bb is not None and bb.shape == (2, 3):
                mn = bb[0].astype(np.float32)
                mx = bb[1].astype(np.float32)
                xyz = clipped[:, :3].astype(np.float32)
                inside = np.all((xyz >= mn) & (xyz <= mx), axis=1)
                clipped = clipped[inside]
        except Exception:
            pass

    return resample_pcd(
        clipped,
        target_n,
        mode=sampling_mode,
        fps_use_cuda=fps_use_cuda,
        fps_random_start=fps_random_start,
    )
