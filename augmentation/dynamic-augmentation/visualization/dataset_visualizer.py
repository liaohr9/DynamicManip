from __future__ import annotations

import glob
import json
import os
import random
import re
import shutil
import time
from typing import Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import yaml

from .contracts import DatasetVizOutputDirs, DatasetVizRequest, EpisodeVizJob


def read_dynamicaug_meta_json(h5_path: str) -> Dict[str, object]:
    try:
        with h5py.File(h5_path, "r") as f:
            meta_group = f.get("_dynamicaug_meta")
            if meta_group is None:
                meta_group = f.get("_demogen_meta")
            if meta_group is None:
                return {}
            meta_json = meta_group.attrs.get("json", "")
            if not meta_json:
                return {}
            if isinstance(meta_json, (bytes, np.bytes_)):
                meta_json = meta_json.decode("utf-8", errors="ignore")
            return dict(json.loads(str(meta_json)))
    except Exception:
        return {}


def read_demogen_meta_json(h5_path: str) -> Dict[str, object]:
    """Legacy alias kept for compatibility during _dynamicaug_meta migration."""
    return read_dynamicaug_meta_json(h5_path)


def _arm_motion_score_from_joint_action(vec: np.ndarray, side: str) -> float:
    arr = np.asarray(vec, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 14:
        return -1.0
    sl = slice(0, 6) if side == "left" else slice(7, 13)
    arm = arr[:, sl]
    ref = arm[0:1]
    return float(np.max(np.linalg.norm(arm - ref, axis=1)))


def _arm_motion_score_from_endpose(ep: np.ndarray, side: str) -> float:
    arr = np.asarray(ep, dtype=np.float64)
    if arr.ndim != 2:
        return -1.0
    if side == "left":
        if arr.shape[1] < 3:
            return -1.0
        xyz = arr[:, 0:3]
    else:
        if arr.shape[1] < 10:
            return -1.0
        xyz = arr[:, 7:10]
    ref = xyz[0:1]
    return float(np.max(np.linalg.norm(xyz - ref, axis=1)))


def infer_active_arm_from_h5(h5_path: str) -> str:
    meta = read_dynamicaug_meta_json(h5_path)
    side = str(meta.get("resolved_active_arm", meta.get("active_arm", "")) or "").strip().lower()
    if side in {"left", "right"}:
        return side
    try:
        with h5py.File(h5_path, "r") as f:
            if "joint_action" in f and isinstance(f["joint_action"], h5py.Group) and "vector" in f["joint_action"]:
                vec = np.asarray(f["joint_action"]["vector"][...], dtype=np.float64)
                left_score = _arm_motion_score_from_joint_action(vec, "left")
                right_score = _arm_motion_score_from_joint_action(vec, "right")
                if max(left_score, right_score) > 1e-8:
                    return "left" if left_score >= right_score else "right"
            if "endpose" in f:
                endpose = np.asarray(f["endpose"][...], dtype=np.float64)
                left_score = _arm_motion_score_from_endpose(endpose, "left")
                right_score = _arm_motion_score_from_endpose(endpose, "right")
                if max(left_score, right_score) > 1e-8:
                    return "left" if left_score >= right_score else "right"
    except Exception:
        pass
    return "right"


def resolve_active_arm_for_episode(ep_path: str, source_h5: Optional[str], override: str = "auto") -> str:
    if override in {"left", "right"}:
        return override
    meta = read_dynamicaug_meta_json(ep_path)
    side = str(meta.get("resolved_active_arm", meta.get("active_arm", "")) or "").strip().lower()
    if side in {"left", "right"}:
        return side
    if source_h5 and os.path.exists(source_h5):
        return infer_active_arm_from_h5(source_h5)
    return infer_active_arm_from_h5(ep_path)


def episode_index(path: str) -> Optional[int]:
    match = re.search(r"episode(\d+)\.hdf5$", os.path.basename(path))
    if not match:
        return None
    try:
        return int(match.group(1))
    except Exception:
        return None


def list_episode_paths(ep_dir: str) -> List[str]:
    paths = sorted(glob.glob(os.path.join(ep_dir, "episode*.hdf5")))
    if not paths:
        raise FileNotFoundError(f"No episode*.hdf5 found under {ep_dir}")
    return paths


def pick_random(paths: Sequence[str], k: int, seed: Optional[int]) -> List[str]:
    if not paths:
        return []
    k = min(int(k), len(paths))
    rng = random.Random(seed if seed is not None else time.time())
    return rng.sample(list(paths), k)


def parse_episode_list(tokens: Sequence[str], all_paths: Sequence[str]) -> List[str]:
    out = []
    by_name = {os.path.basename(path): path for path in all_paths}
    for token in tokens:
        raw = str(token).strip()
        if not raw:
            continue
        if raw.isdigit():
            name = f"episode{int(raw)}.hdf5"
            if name in by_name:
                out.append(by_name[name])
        elif raw in by_name:
            out.append(by_name[raw])
    seen = set()
    uniq = []
    for path in out:
        if path in seen:
            continue
        seen.add(path)
        uniq.append(path)
    return uniq


def remove_if_exists(path: str) -> None:
    try:
        if os.path.exists(path):
            os.remove(path)
    except Exception:
        pass


def prepare_output_dirs(dataset_dir: str, sample_paths: Sequence[str], clear_mode: str) -> DatasetVizOutputDirs:
    out_root = os.path.join(dataset_dir, "visualizations")
    out_pc_root = os.path.join(out_root, "pointcloud")
    out_pc_camera = os.path.join(out_pc_root, "camera_view")
    out_pc_world = os.path.join(out_pc_root, "world_view")
    out_endpose = os.path.join(out_root, "endpose")
    for path in (out_root, out_pc_root, out_pc_camera, out_pc_world, out_endpose):
        os.makedirs(path, exist_ok=True)

    mode = str(clear_mode).strip().lower()
    if mode in {"", "target", "targeted", "partial"}:
        targets = [os.path.basename(path).replace(".hdf5", "") for path in sample_paths]
        if targets:
            print(f"【清理】仅覆盖目标 episode 的旧可视化：{targets}")
        for stem in targets:
            remove_if_exists(os.path.join(out_pc_camera, f"{stem}.mp4"))
            remove_if_exists(os.path.join(out_pc_camera, f"{stem}.gif"))
            remove_if_exists(os.path.join(out_pc_world, f"{stem}.mp4"))
            remove_if_exists(os.path.join(out_pc_world, f"{stem}.gif"))
            remove_if_exists(os.path.join(out_endpose, f"{stem}.gif"))
            remove_if_exists(os.path.join(out_endpose, f"{stem}.mp4"))
        return DatasetVizOutputDirs(out_root, out_pc_root, out_pc_camera, out_pc_world, out_endpose)

    if mode == "none":
        print("【清理】保留已有可视化，直接覆盖同名文件")
        return DatasetVizOutputDirs(out_root, out_pc_root, out_pc_camera, out_pc_world, out_endpose)

    if mode == "all":
        print(f"【清理】删除旧可视化目录：{out_root}")
        shutil.rmtree(out_root, ignore_errors=True)
        for path in (out_root, out_pc_root, out_pc_camera, out_pc_world, out_endpose):
            os.makedirs(path, exist_ok=True)
        return DatasetVizOutputDirs(out_root, out_pc_root, out_pc_camera, out_pc_world, out_endpose)

    raise ValueError(f"AUTO_VIS_CLEAR_MODE 不支持: {clear_mode}，可选 all/targeted/none")


def parse_ids_file(path: str) -> List[int]:
    with open(path, "r", encoding="utf-8") as f:
        lines = []
        for line in f.read().splitlines():
            line = line.split("#", 1)[0].strip()
            if line:
                lines.append(line)
    raw = ",".join(lines)
    out: List[int] = []
    for token in re.split(r"[\s,]+", raw.strip()):
        if not token:
            continue
        out.append(int(token))
    return out


def infer_syn_start(paths: Sequence[str]) -> int:
    idxs = []
    for path in paths:
        idx = episode_index(path)
        if idx is not None:
            idxs.append(idx)
    return int(min(idxs)) if idxs else 0


def _dataset_candidates(dataset_dir: str) -> List[str]:
    name = os.path.basename(dataset_dir.rstrip("/"))
    if name.endswith("_episodes"):
        name = name[: -len("_episodes")]
    candidates = [name]
    for split in ["_test_", "_train_", "_val_", "_valid_", "_eval_"]:
        if split in name:
            candidates.append(name.split(split)[0])
    match = re.match(r"(.*)_\d+$", name)
    if match:
        candidates.append(match.group(1))
    out = []
    for candidate in candidates:
        if candidate and candidate not in out:
            out.append(candidate)
    return out


def auto_find_config(dataset_dir: str, repo_root: str) -> Optional[str]:
    cfg_dir = os.path.join(repo_root, "dynamic-augmentation", "config")
    if not os.path.isdir(cfg_dir):
        return None
    candidates = _dataset_candidates(dataset_dir)
    yaml_paths = sorted(glob.glob(os.path.join(str(cfg_dir), "*.yaml")))
    for yaml_path in yaml_paths:
        try:
            with open(yaml_path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
            source_name = str(cfg.get("source_name", "")).strip()
            if not source_name:
                continue
            if source_name in candidates:
                return yaml_path
            for candidate in candidates:
                if not candidate:
                    continue
                if candidate.startswith(source_name) or source_name.startswith(candidate) or (source_name in candidate) or (candidate in source_name):
                    return yaml_path
        except Exception:
            continue
    return None


def resolve_config_and_source(request: DatasetVizRequest, repo_root: str) -> Tuple[str, str]:
    cfg_path = request.config_path or auto_find_config(request.dataset_dir, repo_root)
    if not cfg_path or not os.path.exists(cfg_path):
        raise FileNotFoundError("无法自动定位 demogen 配置，请手动设置 DYNAMICAUG_CONFIG。")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    source_path = request.source_h5 or cfg.get("source_path", None)
    if not source_path:
        if request.source_root:
            root = os.path.expanduser(request.source_root)
            paths = sorted(glob.glob(os.path.join(root, "episode*.hdf5")))
            if not paths:
                raise KeyError(f"配置中缺少 source_path，且 SOURCE_ROOT 下没有 episode*.hdf5: {root}")
            source_path = paths[0]
        else:
            raise KeyError("配置中缺少 source_path，请手动设置 SOURCE_H5 或 SOURCE_ROOT。")
    return os.path.expanduser(cfg_path), os.path.expanduser(str(source_path))


def resolve_source_for_episode(
    ep_path: str,
    default_source: str,
    source_root: Optional[str],
    ids: Optional[Sequence[int]] = None,
    n_gen: int = 4,
    syn_start: int = 0,
) -> Tuple[str, str]:
    syn_idx = episode_index(ep_path)
    if syn_idx is None:
        return default_source, "no-syn-idx"

    if ids and source_root:
        syn_pos = int(syn_idx) - int(syn_start)
        if syn_pos >= 0:
            src_list_i = syn_pos // max(int(n_gen), 1)
            k = syn_pos % max(int(n_gen), 1)
            if 0 <= src_list_i < len(ids):
                src_id = int(ids[int(src_list_i)])
                cand = os.path.join(source_root, f"episode{src_id}.hdf5")
                if os.path.exists(cand):
                    note = f"mapped: syn_idx={syn_idx}, syn_pos={syn_pos}, src_list_i={src_list_i}, k={k}, src_id={src_id}"
                    return cand, note
                return default_source, f"mapped-but-missing: src_id={src_id} @ {cand}"
            return default_source, f"mapped-out-of-range: syn_pos={syn_pos}, src_list_i={src_list_i}, ids_len={len(ids)}"
        return default_source, f"mapped-negative: syn_idx={syn_idx}, syn_start={syn_start}"

    if source_root:
        cand = os.path.join(source_root, f"episode{syn_idx}.hdf5")
        if os.path.exists(cand):
            return cand, f"same-idx: {syn_idx}"

    return default_source, "default"


def build_dataset_jobs(request: DatasetVizRequest, repo_root: str) -> Tuple[str, str, List[str], List[str], Tuple[str, str, str, str], List[EpisodeVizJob], Optional[List[int]], int]:
    dataset_dir = os.path.expanduser(request.dataset_dir)
    if not os.path.isdir(dataset_dir):
        raise FileNotFoundError(f"数据集目录不存在: {dataset_dir}")

    cfg_path, source_h5 = resolve_config_and_source(request, repo_root)
    all_paths = list_episode_paths(dataset_dir)
    ids: Optional[List[int]] = None
    syn_start = int(request.syn_start) if request.syn_start is not None else infer_syn_start(all_paths)
    if request.ids_file:
        ids = parse_ids_file(os.path.expanduser(request.ids_file))
        if not ids:
            raise SystemExit(f"AUTO_VIS_IDS_FILE 为空: {request.ids_file}")

    forced_paths = parse_episode_list(request.episode_tokens, all_paths)
    remain = max(0, int(request.max_samples) - len(forced_paths))
    pool = [path for path in all_paths if path not in forced_paths]
    sample_paths = forced_paths + pick_random(pool, remain, request.seed)
    out_dirs = prepare_output_dirs(dataset_dir, sample_paths, request.clear_mode)

    jobs: List[EpisodeVizJob] = []
    for ep_path in sample_paths:
        ep_source_h5, note = resolve_source_for_episode(
            ep_path,
            source_h5,
            request.source_root,
            ids=ids,
            n_gen=int(request.n_gen),
            syn_start=int(syn_start),
        )
        active_arm = resolve_active_arm_for_episode(
            ep_path,
            ep_source_h5,
            override=str(request.active_arm_override or "auto").lower(),
        )
        jobs.append(
            EpisodeVizJob(
                episode_path=ep_path,
                episode_name=os.path.basename(ep_path),
                source_h5=ep_source_h5,
                source_note=note,
                active_arm=active_arm,
            )
        )
    return cfg_path, source_h5, forced_paths, sample_paths, out_dirs, jobs, ids, syn_start