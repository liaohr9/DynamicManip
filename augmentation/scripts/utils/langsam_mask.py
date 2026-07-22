#!/usr/bin/env python3
"""Generate object/target masks using LangSAM from a single RGB image."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import socket
import time
import traceback
from typing import Any, Tuple

import numpy as np
from PIL import Image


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


def _create_model(model_kwargs: dict):
    from lang_sam import LangSAM

    return LangSAM(**model_kwargs)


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
    mask_uint8 = mask.astype(np.uint8) * 255
    Image.fromarray(mask_uint8, mode="L").save(out_path)


def _predict_mask(model, image: Image.Image, prompt: str, pick: str) -> np.ndarray:
    results = model.predict([image], [prompt])
    masks = results[0].get("masks")
    if masks is None:
        raise RuntimeError("LangSAM returned no masks")
    masks = _to_numpy(masks)
    return _pick_mask(masks, pick)


def _profiling_enabled() -> bool:
    return str(os.getenv("DYNAMICAUG_PROFILE_LANGSAM", "")).strip().lower() in {"1", "true", "yes", "on"}


def _write_profile_if_requested(payload: dict, profile_path: str | None = None) -> None:
    resolved_path = str(profile_path or os.getenv("DYNAMICAUG_PROFILE_LANGSAM_PATH", "")).strip()
    if not resolved_path:
        return
    parent = Path(resolved_path).parent
    if parent:
        parent.mkdir(parents=True, exist_ok=True)
    with open(resolved_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")


def _device_to_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _resolve_effective_device(model, requested_device: str, device_source: str) -> dict:
    info = {
        "source": str(device_source or "unknown"),
        "requested": str(requested_device or ""),
        "effective": str(requested_device or ""),
        "effective_source": "requested_fallback",
        "langsam_device_env": os.getenv("LANGSAM_DEVICE", ""),
    }
    component_devices = {}

    gdino_model = getattr(getattr(model, "gdino", None), "model", None)
    gdino_device = _device_to_text(getattr(gdino_model, "device", None))
    if gdino_device:
        component_devices["gdino_model"] = gdino_device

    sam_model = getattr(getattr(model, "sam", None), "model", None)
    if sam_model is not None:
        try:
            sam_device = _device_to_text(next(sam_model.parameters()).device)
        except Exception:
            sam_device = None
        if sam_device:
            component_devices["sam_model"] = sam_device

    if component_devices:
        info["components"] = component_devices
        unique_devices = sorted(set(component_devices.values()))
        if len(unique_devices) == 1:
            info["effective"] = unique_devices[0]
            info["effective_source"] = "langsam_components"
        else:
            info["effective"] = unique_devices[0]
            info["effective_source"] = "langsam_components_mixed"
            info["effective_candidates"] = unique_devices

    return info


def _merge_device_info(device_info: dict, *, requested_device: str, device_source: str) -> dict:
    merged = dict(device_info or {})
    merged["source"] = str(device_source or merged.get("source") or "unknown")
    merged["requested"] = str(requested_device or merged.get("requested") or "")
    return merged


def _print_device_line(device_info: dict) -> None:
    print(
        "[INFO] LangSAM device_source="
        f"{device_info.get('source', 'unknown')} requested_device={device_info.get('requested', '')} "
        f"effective_device={device_info.get('effective', '')} "
        f"effective_device_source={device_info.get('effective_source', 'unknown')}",
        flush=True,
    )


def _print_profile_summary(payload: dict) -> None:
    timings = dict(payload.get("timings") or {})
    print(f"[PROFILE] LangSAM image_load_s={float(timings.get('image_load_s', 0.0) or 0.0):.3f}")
    print(f"[PROFILE] LangSAM model_init_s={float(timings.get('model_init_s', 0.0) or 0.0):.3f}")
    if timings.get("object_predict_s") is not None:
        print(f"[PROFILE] LangSAM object_predict_s={float(timings.get('object_predict_s') or 0.0):.3f}")
        print(f"[PROFILE] LangSAM object_save_s={float(timings.get('object_save_s') or 0.0):.3f}")
        print(f"[PROFILE] LangSAM object_total_s={float(timings.get('object_total_s') or 0.0):.3f}")
    if timings.get("target_predict_s") is not None:
        print(f"[PROFILE] LangSAM target_predict_s={float(timings.get('target_predict_s') or 0.0):.3f}")
        print(f"[PROFILE] LangSAM target_save_s={float(timings.get('target_save_s') or 0.0):.3f}")
        print(f"[PROFILE] LangSAM target_total_s={float(timings.get('target_total_s') or 0.0):.3f}")
    print(f"[PROFILE] LangSAM save_output_s={float(timings.get('save_output_s', 0.0) or 0.0):.3f}")
    print(f"[PROFILE] LangSAM python_main_total_s={float(timings.get('python_main_total_s', 0.0) or 0.0):.3f}")


def _run_mask_request(
    request: dict,
    *,
    model=None,
    model_kwargs: dict | None = None,
    reused_model: bool,
    device_info: dict | None,
    profile_path: str | None,
) -> dict:
    image_path = str(request.get("image") or "")
    object_prompt = str(request.get("object_prompt") or "")
    target_prompt = str(request.get("target_prompt") or "")
    out_object = str(request.get("out_object") or "")
    out_target = str(request.get("out_target") or "")
    pick = str(request.get("pick") or "largest")
    only = str(request.get("only") or "both")
    requested_device = str(request.get("requested_device") or "")
    device_source = str(request.get("device_source") or "unknown")
    speed_mode = str(request.get("speed_mode") or "standard")

    python_main_start = time.perf_counter()
    image = Image.open(image_path).convert("RGB")
    image_ready_ts = time.perf_counter()

    active_model = model
    active_device_info = device_info
    model_init_s = 0.0
    if active_model is None:
        model_init_start = time.perf_counter()
        active_model = _create_model(model_kwargs or {})
        model_ready_ts = time.perf_counter()
        model_init_s = model_ready_ts - model_init_start
        active_device_info = _resolve_effective_device(active_model, requested_device, device_source)
    else:
        active_device_info = _merge_device_info(active_device_info or {}, requested_device=requested_device, device_source=device_source)

    _print_device_line(active_device_info)

    prompt_timings = {}

    if only in ("both", "object"):
        if not object_prompt or not out_object:
            raise ValueError("object_prompt/out_object required when only=object/both")
        obj_start = time.perf_counter()
        obj_mask = _predict_mask(active_model, image, object_prompt, pick)
        obj_pred_done = time.perf_counter()
        _save_mask(obj_mask, out_object, image.size)
        obj_save_done = time.perf_counter()
        prompt_timings["object"] = {
            "prompt": object_prompt,
            "predict_s": obj_pred_done - obj_start,
            "save_s": obj_save_done - obj_pred_done,
            "total_s": obj_save_done - obj_start,
            "output_path": out_object,
        }

    if only in ("both", "target"):
        if not target_prompt or not out_target:
            raise ValueError("target_prompt/out_target required when only=target/both")
        tar_start = time.perf_counter()
        tar_mask = _predict_mask(active_model, image, target_prompt, pick)
        tar_pred_done = time.perf_counter()
        _save_mask(tar_mask, out_target, image.size)
        tar_save_done = time.perf_counter()
        prompt_timings["target"] = {
            "prompt": target_prompt,
            "predict_s": tar_pred_done - tar_start,
            "save_s": tar_save_done - tar_pred_done,
            "total_s": tar_save_done - tar_start,
            "output_path": out_target,
        }

    python_main_total_s = time.perf_counter() - python_main_start
    object_info = prompt_timings.get("object", {})
    target_info = prompt_timings.get("target", {})
    save_output_s = float(object_info.get("save_s", 0.0) or 0.0) + float(target_info.get("save_s", 0.0) or 0.0)

    payload = {
        "schema_version": "demogen_langsam_profile/v2",
        "image": image_path,
        "sam_type": request.get("sam_type"),
        "only": only,
        "pick": pick,
        "speed_mode": speed_mode,
        "worker_reused_model": bool(reused_model),
        "device": active_device_info,
        "stage": {
            "mask_dir": request.get("mask_dir"),
            "mask_idx": request.get("mask_idx"),
            "frame_idx": request.get("frame_idx"),
        },
        "outputs": {
            "object_path": out_object if only in ("both", "object") else None,
            "target_path": out_target if only in ("both", "target") else None,
        },
        "timings": {
            "image_load_s": image_ready_ts - python_main_start,
            "model_init_s": model_init_s,
            "object_predict_s": object_info.get("predict_s"),
            "object_save_s": object_info.get("save_s"),
            "object_total_s": object_info.get("total_s"),
            "target_predict_s": target_info.get("predict_s"),
            "target_save_s": target_info.get("save_s"),
            "target_total_s": target_info.get("total_s"),
            "save_output_s": save_output_s,
            "predict_and_save": prompt_timings,
            "python_main_total_s": python_main_total_s,
            "total_s": python_main_total_s,
        },
    }

    _write_profile_if_requested(payload, profile_path=profile_path)
    _print_profile_summary(payload)
    return payload


def _recv_all(connection: socket.socket) -> bytes:
    chunks = []
    while True:
        chunk = connection.recv(65536)
        if not chunk:
            break
        chunks.append(chunk)
    return b"".join(chunks)


def _send_worker_request(socket_path: str, request: dict) -> dict:
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.connect(socket_path)
    try:
        sock.sendall(json.dumps(request, ensure_ascii=False).encode("utf-8"))
        sock.shutdown(socket.SHUT_WR)
        raw = _recv_all(sock)
    finally:
        sock.close()
    if not raw:
        raise RuntimeError("LangSAM worker returned no response")
    return json.loads(raw.decode("utf-8"))


def _serve_worker(args: argparse.Namespace) -> int:
    socket_path = str(args.worker_socket or "").strip()
    if not socket_path:
        raise ValueError("--worker_socket is required when --serve is used")

    model_kwargs = _build_model_kwargs(args)
    requested_device = str(args.device or os.getenv("LANGSAM_DEVICE", "cpu") or "cpu")
    device_source = "worker_boot"
    model = _create_model(model_kwargs)
    device_info = _resolve_effective_device(model, requested_device, device_source)

    socket_file = Path(socket_path)
    if socket_file.exists():
        socket_file.unlink()

    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(socket_path)
    server.listen(1)
    print(
        "[INFO] LangSAM worker ready socket="
        f"{socket_path} requested_device={device_info['requested']} effective_device={device_info['effective']}",
        flush=True,
    )

    try:
        while True:
            conn, _ = server.accept()
            with conn:
                try:
                    raw = _recv_all(conn)
                    request = json.loads(raw.decode("utf-8")) if raw else {}
                    action = str(request.get("action") or "predict")
                    if action == "ping":
                        conn.sendall(json.dumps({"ok": True, "action": "ping"}, ensure_ascii=False).encode("utf-8"))
                        continue
                    if action == "shutdown":
                        conn.sendall(json.dumps({"ok": True, "action": "shutdown"}, ensure_ascii=False).encode("utf-8"))
                        break
                    profile_path = str(request.get("profile_path") or "") or None
                    payload = _run_mask_request(
                        request,
                        model=model,
                        model_kwargs=None,
                        reused_model=True,
                        device_info=device_info,
                        profile_path=profile_path,
                    )
                    response = {
                        "ok": True,
                        "device": payload.get("device"),
                        "timings": payload.get("timings"),
                        "outputs": payload.get("outputs"),
                        "profile_path": profile_path,
                    }
                except Exception as exc:
                    response = {
                        "ok": False,
                        "error": str(exc),
                        "traceback": traceback.format_exc(),
                    }
                try:
                    conn.sendall(json.dumps(response, ensure_ascii=False).encode("utf-8"))
                except BrokenPipeError:
                    continue
    finally:
        server.close()
        try:
            socket_file.unlink()
        except FileNotFoundError:
            pass
    return 0


def _build_request(args: argparse.Namespace) -> dict:
    requested_device = str(os.getenv("DYNAMICAUG_LANGSAM_REQUESTED_DEVICE", args.device or "") or "")
    device_source = str(os.getenv("DYNAMICAUG_LANGSAM_DEVICE_SOURCE", "unknown") or "unknown")
    return {
        "image": args.image,
        "object_prompt": args.object_prompt,
        "target_prompt": args.target_prompt,
        "out_object": args.out_object,
        "out_target": args.out_target,
        "pick": args.pick,
        "only": args.only,
        "requested_device": requested_device,
        "device_source": device_source,
        "sam_type": args.sam_type,
        "mask_dir": os.getenv("DYNAMICAUG_LANGSAM_STAGE_MASK_DIR") or None,
        "mask_idx": os.getenv("DYNAMICAUG_LANGSAM_STAGE_MASK_IDX") or None,
        "frame_idx": os.getenv("DYNAMICAUG_LANGSAM_STAGE_FRAME_IDX") or None,
        "speed_mode": os.getenv("DYNAMICAUG_LANGSAM_SPEED_MODE") or "standard",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", help="Input RGB image path")
    ap.add_argument("--object_prompt", default="", help="Text prompt for object mask")
    ap.add_argument("--target_prompt", default="", help="Text prompt for target mask")
    ap.add_argument("--out_object", default="", help="Output path for object mask JPG")
    ap.add_argument("--out_target", default="", help="Output path for target mask JPG")
    ap.add_argument("--device", default=os.getenv("LANGSAM_DEVICE", "cpu"))
    ap.add_argument("--sam_type", default=os.getenv("LANGSAM_SAM_TYPE"))
    ap.add_argument("--sam_ckpt_path", default=os.getenv("LANGSAM_SAM_CKPT_PATH"))
    ap.add_argument("--gdino_model_ckpt_path", default=os.getenv("LANGSAM_GDINO_MODEL_CKPT_PATH"))
    ap.add_argument("--gdino_processor_ckpt_path", default=os.getenv("LANGSAM_GDINO_PROCESSOR_CKPT_PATH"))
    ap.add_argument("--pick", default=os.getenv("LANGSAM_PICK", "largest"), choices=["largest", "rightmost", "leftmost"])
    ap.add_argument("--only", default="both", choices=["both", "object", "target"], help="Predict only object/target/both")
    ap.add_argument("--serve", action="store_true", help="Run a persistent local worker that keeps LangSAM loaded")
    ap.add_argument("--worker_socket", default=os.getenv("DYNAMICAUG_LANGSAM_WORKER_SOCKET", ""), help="Unix socket path for worker mode")
    ap.add_argument("--worker_action", default="predict", choices=["predict", "ping", "shutdown"], help="Action to send to an existing worker socket")
    args = ap.parse_args()

    if args.serve:
        raise SystemExit(_serve_worker(args))

    worker_action = str(args.worker_action or "predict")
    if worker_action in {"ping", "shutdown"}:
        worker_socket = str(os.getenv("DYNAMICAUG_LANGSAM_WORKER_SOCKET", args.worker_socket or "")).strip()
        if not worker_socket:
            raise ValueError(f"worker_action={worker_action} requires DYNAMICAUG_LANGSAM_WORKER_SOCKET or --worker_socket")
        response = _send_worker_request(worker_socket, {"action": worker_action})
        if not bool(response.get("ok", False)):
            trace = str(response.get("traceback") or "").strip()
            if trace:
                print(trace)
            raise RuntimeError(str(response.get("error") or f"LangSAM worker {worker_action} failed"))
        return

    if not args.image:
        raise ValueError("--image is required when not using --serve")

    request = _build_request(args)
    profile_path = os.getenv("DYNAMICAUG_PROFILE_LANGSAM_PATH", "").strip() or None
    speed_mode = str(request.get("speed_mode") or "standard")
    worker_socket = str(os.getenv("DYNAMICAUG_LANGSAM_WORKER_SOCKET", args.worker_socket or "")).strip()

    if speed_mode == "worker_reuse":
        if not worker_socket:
            raise ValueError("speed_mode=worker_reuse requires DYNAMICAUG_LANGSAM_WORKER_SOCKET or --worker_socket")
        response = _send_worker_request(worker_socket, {**request, "profile_path": profile_path})
        if not bool(response.get("ok", False)):
            trace = str(response.get("traceback") or "").strip()
            if trace:
                print(trace)
            raise RuntimeError(str(response.get("error") or "LangSAM worker request failed"))
        payload = None
        if profile_path and Path(profile_path).is_file():
            payload = json.loads(Path(profile_path).read_text(encoding="utf-8"))
        else:
            payload = {
                "device": response.get("device") or {},
                "timings": response.get("timings") or {},
                "outputs": response.get("outputs") or {},
            }
        _print_device_line(payload.get("device") or {})
        _print_profile_summary(payload)
        return

    model_kwargs = _build_model_kwargs(args)
    _run_mask_request(
        request,
        model=None,
        model_kwargs=model_kwargs,
        reused_model=False,
        device_info=None,
        profile_path=profile_path,
    )


if __name__ == "__main__":
    main()
