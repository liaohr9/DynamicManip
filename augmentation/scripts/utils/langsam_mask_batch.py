#!/usr/bin/env python3
"""Batch generate object/target masks using LangSAM for a list of images."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image
from lang_sam import LangSAM


def _find_hf_snapshot_dir(model_id: str) -> str | None:
    cache_root = Path(os.getenv("HF_HUB_CACHE", Path.home() / ".cache" / "huggingface" / "hub"))
    repo_dir = cache_root / f"models--{model_id.replace('/', '--')}"
    refs_main = repo_dir / "refs" / "main"
    if refs_main.is_file():
        snapshot_id = refs_main.read_text(encoding="utf-8").strip()
        snapshot_dir = repo_dir / "snapshots" / snapshot_id
        if snapshot_dir.is_dir():
            return str(snapshot_dir)
    snapshots_dir = repo_dir / "snapshots"
    if snapshots_dir.is_dir():
        candidates = sorted((p for p in snapshots_dir.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime, reverse=True)
        if candidates:
            return str(candidates[0])
    return None


def _find_sam_checkpoint() -> str | None:
    explicit = os.getenv("LANGSAM_SAM_CKPT_PATH")
    if explicit and Path(explicit).is_file():
        return explicit
    torch_home = Path(os.getenv("TORCH_HOME", Path.home() / ".cache" / "torch"))
    candidates = [
        torch_home / "hub" / "checkpoints" / "sam2.1_hiera_small.pt",
        torch_home / "hub" / "checkpoints" / "sam2_hiera_small.pt",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return None


def _build_model_kwargs(args: argparse.Namespace) -> dict:
    model_kwargs = {}
    if args.sam_type:
        model_kwargs["sam_type"] = args.sam_type
    if args.device:
        model_kwargs["device"] = args.device

    gdino_model_ckpt_path = args.gdino_model_ckpt_path or os.getenv("LANGSAM_GDINO_MODEL_CKPT_PATH")
    gdino_processor_ckpt_path = args.gdino_processor_ckpt_path or os.getenv("LANGSAM_GDINO_PROCESSOR_CKPT_PATH")
    if not gdino_model_ckpt_path or not gdino_processor_ckpt_path:
        snapshot_dir = _find_hf_snapshot_dir("IDEA-Research/grounding-dino-base")
        if snapshot_dir:
            gdino_model_ckpt_path = gdino_model_ckpt_path or snapshot_dir
            gdino_processor_ckpt_path = gdino_processor_ckpt_path or snapshot_dir

    sam_ckpt_path = args.sam_ckpt_path or _find_sam_checkpoint()

    if gdino_model_ckpt_path:
        model_kwargs["gdino_model_ckpt_path"] = gdino_model_ckpt_path
    if gdino_processor_ckpt_path:
        model_kwargs["gdino_processor_ckpt_path"] = gdino_processor_ckpt_path
    if sam_ckpt_path:
        model_kwargs["sam_ckpt_path"] = sam_ckpt_path
    return model_kwargs


def _to_numpy(mask: object) -> np.ndarray:
    if hasattr(mask, "detach"):
        mask = mask.detach().cpu().numpy()
    if isinstance(mask, list):
        mask = np.array(mask)
    return np.asarray(mask)


def _pick_mask(masks: np.ndarray, pick: str) -> np.ndarray:
    if masks.ndim == 2:
        return masks
    if masks.ndim != 3 or masks.shape[0] == 0:
        raise ValueError(f"Unexpected mask shape: {masks.shape}")

    pick = (pick or "largest").lower()
    if pick == "largest":
        areas = masks.reshape(masks.shape[0], -1).sum(axis=1)
        idx = int(np.argmax(areas))
        return masks[idx]

    h, w = masks.shape[1], masks.shape[2]
    xs = np.arange(w, dtype=np.float32)
    centroids = []
    for i in range(masks.shape[0]):
        m = masks[i].astype(np.float32)
        if m.sum() <= 0:
            centroids.append(-1.0)
            continue
        col_sum = (m.sum(axis=0) * xs).sum()
        centroids.append(col_sum / max(m.sum(), 1.0))
    centroids = np.array(centroids, dtype=np.float32)

    if pick == "rightmost":
        idx = int(np.argmax(centroids))
        return masks[idx]
    if pick == "leftmost":
        idx = int(np.argmin(centroids))
        return masks[idx]

    areas = masks.reshape(masks.shape[0], -1).sum(axis=1)
    idx = int(np.argmax(areas))
    return masks[idx]


def _ensure_size(mask: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    if mask.shape[0] == size[1] and mask.shape[1] == size[0]:
        return mask
    mask_img = Image.fromarray((mask > 0).astype(np.uint8) * 255)
    mask_img = mask_img.resize(size, Image.NEAREST)
    return np.array(mask_img) > 0


def _save_mask(mask: np.ndarray, out_path: str, size: Tuple[int, int]) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    mask = _ensure_size(mask, size)
    mask_uint8 = (mask.astype(np.uint8) * 255)
    Image.fromarray(mask_uint8, mode="L").save(out_path)


def _predict_mask(model: LangSAM, image: Image.Image, prompt: str, pick: str) -> np.ndarray:
    results = model.predict([image], [prompt])
    masks = results[0].get("masks")
    if masks is None:
        raise RuntimeError("LangSAM returned no masks")
    masks = _to_numpy(masks)
    return _pick_mask(masks, pick)


def _parse_list(path: str) -> List[Tuple[str, str, str]]:
    rows: List[Tuple[str, str, str]] = []
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) == 1:
                image = parts[0]
                rows.append((image, "", ""))
            elif len(parts) == 2:
                rows.append((parts[0], parts[1], ""))
            else:
                rows.append((parts[0], parts[1], parts[2]))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True, help="TSV list: image\tout_object\tout_target")
    ap.add_argument("--object_prompt", default="", help="Text prompt for object mask")
    ap.add_argument("--target_prompt", default="", help="Text prompt for target mask")
    ap.add_argument("--device", default=os.getenv("LANGSAM_DEVICE", "cpu"))
    ap.add_argument("--sam_type", default=os.getenv("LANGSAM_SAM_TYPE"))
    ap.add_argument("--sam_ckpt_path", default=os.getenv("LANGSAM_SAM_CKPT_PATH"))
    ap.add_argument("--gdino_model_ckpt_path", default=os.getenv("LANGSAM_GDINO_MODEL_CKPT_PATH"))
    ap.add_argument("--gdino_processor_ckpt_path", default=os.getenv("LANGSAM_GDINO_PROCESSOR_CKPT_PATH"))
    ap.add_argument("--pick", default=os.getenv("LANGSAM_PICK", "largest"), choices=["largest", "rightmost", "leftmost"])
    ap.add_argument("--only", default="both", choices=["both", "object", "target"], help="Predict only object/target/both")
    args = ap.parse_args()

    rows = _parse_list(args.list)
    if not rows:
        return

    if args.only in ("both", "object") and not args.object_prompt:
        raise ValueError("object_prompt required when only=object/both")
    if args.only in ("both", "target") and not args.target_prompt:
        raise ValueError("target_prompt required when only=target/both")

    model_kwargs = _build_model_kwargs(args)

    model = LangSAM(**model_kwargs)

    for image_path, out_object, out_target in rows:
        image = Image.open(image_path).convert("RGB")

        if args.only in ("both", "object"):
            if not out_object or out_object == "-":
                raise ValueError(f"out_object missing for {image_path}")
            obj_mask = _predict_mask(model, image, args.object_prompt, args.pick)
            _save_mask(obj_mask, out_object, image.size)

        if args.only in ("both", "target"):
            if not out_target or out_target == "-":
                raise ValueError(f"out_target missing for {image_path}")
            tar_mask = _predict_mask(model, image, args.target_prompt, args.pick)
            _save_mask(tar_mask, out_target, image.size)


if __name__ == "__main__":
    main()
