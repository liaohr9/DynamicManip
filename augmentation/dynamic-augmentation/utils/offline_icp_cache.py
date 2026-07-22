"""Preset-local offline ICP artifact cache helpers."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from utils.demo import geometry_enhancement, role_geometry_edit


OFFLINE_ICP_SCHEMA_VERSION = "movingboal_offline_icp_v1"
BOAT_RUNTIME_SCHEMA_VERSION = "movingboal_boat_runtime_artifact_v1"


@dataclass(frozen=True)
class OfflineIcpRoleArtifact:
    role: str
    result: geometry_enhancement.KeyframeRoleModelResult
    role_manifest: dict[str, Any]


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def _sha1_array(arr: np.ndarray) -> str:
    data = np.ascontiguousarray(np.asarray(arr))
    h = hashlib.sha1()
    h.update(str(data.shape).encode("utf-8"))
    h.update(str(data.dtype).encode("utf-8"))
    h.update(data.tobytes())
    return h.hexdigest()


def _cache_key_json(cache_key: tuple[Any, ...]) -> str:
    return json.dumps(_jsonable(list(cache_key)), ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _cache_key_compatibility_reason(manifest_key: Any, expected_key: tuple[Any, ...]) -> str | None:
    """兼容早期 movingboal artifact：旧 cache key 还没有记录 rotation constraint 字段。"""
    manifest_list = _jsonable(list(manifest_key or [])) if isinstance(manifest_key, (list, tuple)) else []
    expected_list = _jsonable(list(expected_key))
    if manifest_list == expected_list:
        return "exact"
    if len(expected_list) == len(manifest_list) + 1 and expected_list[:7] == manifest_list[:7] and expected_list[8:] == manifest_list[7:]:
        return "legacy_without_rotation_constraint"
    return None


def cache_id_for_roles(ctx, modeling_inputs: Mapping[str, Any], *, sampling_mode_override: str = "full_surface") -> str:
    payload = {
        "schema_version": OFFLINE_ICP_SCHEMA_VERSION,
        "source_name": str(getattr(ctx, "source_name", "") or ""),
        "source_path": str(getattr(ctx, "source_path", "") or ""),
        "data_root": str(getattr(ctx, "data_root", "") or ""),
        "mask_root": str(getattr(ctx, "mask_root", "") or ""),
        "mask_demo_ids": _jsonable(getattr(ctx, "mask_demo_ids", None)),
        "sampling_mode_override": str(sampling_mode_override),
        "roles": {},
    }
    for role, modeling_input in sorted(dict(modeling_inputs).items()):
        keyframe = getattr(modeling_input, "keyframe", None)
        payload["roles"][str(role)] = {
            "cache_key": _jsonable(list(geometry_enhancement.keyframe_model_cache_key(ctx, modeling_input, sampling_mode_override=sampling_mode_override))),
            "observed_sha1": "" if keyframe is None else _sha1_array(np.asarray(getattr(keyframe, "point_cloud"), dtype=np.float32)),
            "selection_scene_sha1": _sha1_array(np.asarray(getattr(modeling_input, "selection_scene_pcd"), dtype=np.float32)),
        }
    digest = hashlib.sha1(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
    return digest[:16]


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(dict(payload)), ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _enhancement_result_arrays(result: geometry_enhancement.KeyframeRoleModelResult) -> dict[str, np.ndarray]:
    arrays: dict[str, np.ndarray] = {
        "modeled_pcd": np.asarray(result.modeled_pcd, dtype=np.float32),
        "anchor_transform": np.asarray(result.anchor_transform if result.anchor_transform is not None else np.eye(4), dtype=np.float32),
    }
    enhancement = result.enhancement_result
    for name in ("enhanced_pcd", "coarse_transform", "icp_transform", "world_transform", "selection_reference_bbox", "reference_bbox_delta", "transformed_reference_bbox_corners"):
        value = None if enhancement is None else getattr(enhancement, name, None)
        if value is not None:
            arrays[name] = np.asarray(value, dtype=np.float32)
    return arrays


def _enhancement_result_manifest(result: geometry_enhancement.KeyframeRoleModelResult) -> dict[str, Any] | None:
    enhancement = result.enhancement_result
    if enhancement is None:
        return None
    return {
        "role": str(enhancement.role),
        "mesh_name": str(enhancement.mesh_name),
        "report": enhancement.report.to_dict(),
        "has_enhanced_pcd": enhancement.enhanced_pcd is not None,
        "has_coarse_transform": enhancement.coarse_transform is not None,
        "has_icp_transform": enhancement.icp_transform is not None,
        "has_world_transform": enhancement.world_transform is not None,
        "has_selection_reference_bbox": enhancement.selection_reference_bbox is not None,
        "has_reference_bbox_delta": enhancement.reference_bbox_delta is not None,
        "has_transformed_reference_bbox_corners": enhancement.transformed_reference_bbox_corners is not None,
    }


def _restore_enhancement_result(role_manifest: Mapping[str, Any], arrays: Mapping[str, np.ndarray]) -> geometry_enhancement.GeometryEnhancementResult | None:
    payload = role_manifest.get("enhancement_result", None)
    if not payload:
        return None
    report_payload = dict(payload.get("report", {}) or {})
    report = geometry_enhancement.GeometryEnhancementReport(
        success=bool(report_payload.get("success", False)),
        stage=str(report_payload.get("stage", "not_run")),
        reason=str(report_payload.get("reason", "")),
        metrics=dict(report_payload.get("metrics", {}) or {}),
    )
    enhanced_pcd = np.asarray(arrays.get("enhanced_pcd", arrays["modeled_pcd"]), dtype=np.float32)
    return geometry_enhancement.GeometryEnhancementResult(
        role=str(payload.get("role", role_manifest.get("role", ""))),
        mesh_name=str(payload.get("mesh_name", role_manifest.get("mesh_name", ""))),
        enhanced_pcd=enhanced_pcd,
        report=report,
        coarse_transform=None if "coarse_transform" not in arrays else np.asarray(arrays["coarse_transform"], dtype=np.float32),
        icp_transform=None if "icp_transform" not in arrays else np.asarray(arrays["icp_transform"], dtype=np.float32),
        world_transform=None if "world_transform" not in arrays else np.asarray(arrays["world_transform"], dtype=np.float32),
        selection_reference_bbox=None if "selection_reference_bbox" not in arrays else np.asarray(arrays["selection_reference_bbox"], dtype=np.float32),
        reference_bbox_delta=None if "reference_bbox_delta" not in arrays else np.asarray(arrays["reference_bbox_delta"], dtype=np.float32),
        transformed_reference_bbox_corners=None if "transformed_reference_bbox_corners" not in arrays else np.asarray(arrays["transformed_reference_bbox_corners"], dtype=np.float32),
    )


def write_role_artifact(
    root: str | Path,
    *,
    role: str,
    result: geometry_enhancement.KeyframeRoleModelResult,
    modeling_input,
    cache_key: tuple[Any, ...],
    sampling_mode_override: str,
) -> dict[str, Any]:
    role_dir = Path(root) / "roles" / str(role)
    role_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(role_dir / "model.npz", **_enhancement_result_arrays(result))
    asset_payload = result.asset.to_dict(include_point_cloud=False, include_mesh=False)
    _write_json(role_dir / "asset.json", asset_payload)
    report_payload = result.to_dict()
    _write_json(role_dir / "report.json", report_payload)

    keyframe = getattr(modeling_input, "keyframe", None)
    role_manifest = {
        "role": str(role),
        "frame_idx": int(result.frame_idx),
        "source_demo_idx": int(getattr(modeling_input, "source_demo_idx", -1)),
        "cache_key": _jsonable(list(cache_key)),
        "cache_key_sha1": hashlib.sha1(_cache_key_json(cache_key).encode("utf-8")).hexdigest(),
        "sampling_mode_override": str(sampling_mode_override),
        "mesh_name": str(getattr(result.enhancement_result, "mesh_name", "") or getattr(result.asset.renderable_mesh, "mesh_name", "")),
        "model_npz": f"roles/{role}/model.npz",
        "asset_json": f"roles/{role}/asset.json",
        "report_json": f"roles/{role}/report.json",
        "modeled_count": int(np.asarray(result.modeled_pcd).shape[0]),
        "observed_count": 0 if keyframe is None else int(np.asarray(getattr(keyframe, "point_cloud")).shape[0]),
        "observed_sha1": "" if keyframe is None else _sha1_array(np.asarray(getattr(keyframe, "point_cloud"), dtype=np.float32)),
        "selection_scene_count": int(result.metrics.get("selection_scene_count", 0) or 0),
        "keyframe_semantic": None if keyframe is None else getattr(keyframe, "meta", {}).get("semantic"),
        "modeling_semantic": getattr(modeling_input, "meta", {}).get("semantic"),
        "asset_meta": result.asset.to_dict(include_point_cloud=False, include_mesh=False).get("meta", {}),
        "enhancement_report": result.enhancement_report.to_dict(),
        "enhancement_result": _enhancement_result_manifest(result),
        "metrics": dict(result.metrics or {}),
    }
    return role_manifest


def write_manifest(root: str | Path, *, ctx, roles: Mapping[str, dict[str, Any]], cache_id: str, sampling_mode_override: str) -> str:
    root_path = Path(root)
    manifest = {
        "schema_version": OFFLINE_ICP_SCHEMA_VERSION,
        "cache_id": str(cache_id),
        "task_entrypoint": "movingboal",
        "source_name": str(getattr(ctx, "source_name", "") or ""),
        "source_path": str(getattr(ctx, "source_path", "") or ""),
        "data_root": str(getattr(ctx, "data_root", "") or ""),
        "mask_root": str(getattr(ctx, "mask_root", "") or ""),
        "mask_demo_ids": _jsonable(getattr(ctx, "mask_demo_ids", None)),
        "frame_idx": int(next(iter(roles.values())).get("frame_idx", 0)) if roles else 0,
        "sampling_mode_override": str(sampling_mode_override),
        "roles": {str(k): dict(v) for k, v in sorted(dict(roles).items())},
    }
    path = root_path / "manifest.json"
    _write_json(path, manifest)
    return str(path)


def load_manifest(path: str | Path) -> dict[str, Any]:
    manifest_path = Path(path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"movingboal 离线 ICP manifest 不存在: {manifest_path}")
    manifest = _read_json(manifest_path)
    if str(manifest.get("schema_version", "")) != OFFLINE_ICP_SCHEMA_VERSION:
        raise ValueError(f"movingboal 离线 ICP manifest schema 不匹配: {manifest.get('schema_version')!r}")
    return manifest


def load_role_artifact(manifest_path: str | Path, role: str) -> OfflineIcpRoleArtifact:
    manifest_path = Path(manifest_path)
    manifest = load_manifest(manifest_path)
    roles = dict(manifest.get("roles", {}) or {})
    role_manifest = dict(roles.get(str(role), {}) or {})
    if not role_manifest:
        raise KeyError(f"movingboal 离线 ICP manifest 缺少 role={role!r}")
    root = manifest_path.parent
    arrays = dict(np.load(root / str(role_manifest["model_npz"])))
    asset_payload = _read_json(root / str(role_manifest["asset_json"]))
    asset = role_geometry_edit.RoleGeometryAsset.from_dict(asset_payload, point_cloud_local=np.asarray(arrays["modeled_pcd"], dtype=np.float32))
    report_payload = dict(role_manifest.get("enhancement_report", {}) or {})
    enhancement_report = geometry_enhancement.GeometryEnhancementReport(
        success=bool(report_payload.get("success", False)),
        stage=str(report_payload.get("stage", "not_run")),
        reason=str(report_payload.get("reason", "")),
        metrics=dict(report_payload.get("metrics", {}) or {}),
    )
    result = geometry_enhancement.KeyframeRoleModelResult(
        role=str(role_manifest.get("role", role)),
        frame_idx=int(role_manifest.get("frame_idx", 0) or 0),
        modeled_pcd=np.asarray(arrays["modeled_pcd"], dtype=np.float32),
        asset=asset,
        enhancement_report=enhancement_report,
        enhancement_result=_restore_enhancement_result(role_manifest, arrays),
        anchor_transform=np.asarray(arrays.get("anchor_transform", np.eye(4)), dtype=np.float32),
        metrics=dict(role_manifest.get("metrics", {}) or {}),
    )
    return OfflineIcpRoleArtifact(role=str(role), result=result, role_manifest=role_manifest)

def load_boat_runtime_artifact(manifest_path: str | Path) -> dict[str, Any]:
    """读取选中 episode 固化的小船 runtime artifact。

    这是 movingboal 的“小船效果固化”边界：只承诺恢复 boat 的 world_from_local
    轨迹和当次 runtime 元数据；不把它伪装成 mask/ICP 资产，也不承载 object/table 的离线 ICP。
    """
    manifest_path = Path(manifest_path).expanduser().resolve()
    if not manifest_path.is_file():
        raise FileNotFoundError(f"movingboal 小船 runtime artifact manifest 不存在: {manifest_path}")
    manifest = _read_json(manifest_path)
    if str(manifest.get("schema_version", "")) != BOAT_RUNTIME_SCHEMA_VERSION:
        raise ValueError(f"movingboal 小船 runtime artifact schema 不匹配: {manifest.get('schema_version')!r}")
    root = manifest_path.parent
    role = str(manifest.get("role", "boat"))
    if role != "boat":
        raise ValueError(f"movingboal 小船 runtime artifact role 非 boat: {role!r}")
    arrays = np.load(root / str(manifest["arrays_npz"]))
    transform_schedule = np.asarray(arrays["boat_transform_schedule"], dtype=np.float32)
    pose7 = np.asarray(arrays["boat_pose7_world_from_local"], dtype=np.float32)
    if transform_schedule.ndim != 3 or transform_schedule.shape[1:] != (4, 4):
        raise ValueError(f"movingboal 小船 artifact transform_schedule shape 非法: {transform_schedule.shape}")
    if pose7.ndim != 2 or pose7.shape[1] != 7 or pose7.shape[0] != transform_schedule.shape[0]:
        raise ValueError(f"movingboal 小船 artifact pose7 shape 非法: {pose7.shape}, transform={transform_schedule.shape}")
    boat_pose_path = manifest.get("boat_pose_xyzyaw_npy")
    boat_pose_xyzyaw = None
    if boat_pose_path:
        boat_pose_xyzyaw = np.asarray(np.load(root / str(boat_pose_path)), dtype=np.float32)
    motion_meta = _read_json(root / str(manifest["boat_motion_meta_json"]))
    role_edit = _read_json(root / str(manifest["boat_role_edit_json"]))
    meta_excerpt = _read_json(root / str(manifest["meta_excerpt_json"]))
    return {
        "manifest_path": str(manifest_path),
        "manifest": manifest,
        "boat_transform_schedule": transform_schedule,
        "boat_pose7_world_from_local": pose7,
        "boat_pose_xyzyaw": boat_pose_xyzyaw,
        "boat_motion_meta": motion_meta,
        "boat_role_edit": role_edit,
        "meta_excerpt": meta_excerpt,
    }


def validate_boat_runtime_artifact(*, artifact: Mapping[str, Any], frame_count: int, strict: bool = True) -> dict[str, Any]:
    manifest = dict(artifact.get("manifest", {}) or {})
    schedule = np.asarray(artifact.get("boat_transform_schedule"), dtype=np.float32)
    errors: list[str] = []
    if schedule.ndim != 3 or schedule.shape[1:] != (4, 4):
        errors.append(f"transform_schedule shape invalid: {schedule.shape}")
    if int(schedule.shape[0]) < int(frame_count):
        errors.append(f"artifact frame_count too short: artifact={int(schedule.shape[0])}, requested={int(frame_count)}")
    if str(manifest.get("role", "")) != "boat":
        errors.append(f"role mismatch: {manifest.get('role')!r}")
    expected_sha1 = _sha1_array(schedule)
    if str(manifest.get("boat_transform_schedule_sha1", "")) != expected_sha1:
        errors.append("boat_transform_schedule_sha1 mismatch")
    pose_xyzyaw = artifact.get("boat_pose_xyzyaw")
    has_pose_xyzyaw = isinstance(pose_xyzyaw, np.ndarray) and pose_xyzyaw.ndim == 2 and pose_xyzyaw.shape[1] == 4 and pose_xyzyaw.shape[0] >= int(frame_count)
    if errors and strict:
        raise ValueError("movingboal 小船 runtime artifact 校验失败: " + "; ".join(errors))
    return {
        "mode": "boat_runtime_artifact",
        "valid": not errors,
        "errors": errors,
        "manifest_path": str(artifact.get("manifest_path", "")),
        "frame_count": int(schedule.shape[0]) if schedule.ndim >= 1 else 0,
        "requested_frame_count": int(frame_count),
        "mesh_name": str(manifest.get("mesh_name", "")),
        "source_episode_h5": str(manifest.get("source_episode_h5", "")),
        "source_episode_name": str(manifest.get("source_episode_name", "")),
        "boat_transform_schedule_sha1": expected_sha1,
        "has_boat_pose_xyzyaw": bool(has_pose_xyzyaw),
    }


def validate_role_artifact(
    ctx,
    modeling_input,
    role_artifact: OfflineIcpRoleArtifact,
    *,
    sampling_mode_override: str = "full_surface",
    strict: bool = True,
) -> dict[str, Any]:
    """校验离线 ICP artifact 与本次 movingboal 建模输入是否匹配。"""
    role_manifest = dict(role_artifact.role_manifest)
    expected_key = geometry_enhancement.keyframe_model_cache_key(ctx, modeling_input, sampling_mode_override=sampling_mode_override)
    expected_sha1 = hashlib.sha1(_cache_key_json(expected_key).encode("utf-8")).hexdigest()
    manifest_key = role_manifest.get("cache_key", [])
    cache_key_compatibility = _cache_key_compatibility_reason(manifest_key, expected_key)
    errors: list[str] = []
    role = str(getattr(modeling_input, "role", role_artifact.role))
    if str(role_manifest.get("role", "")) != role:
        errors.append(f"role mismatch: manifest={role_manifest.get('role')!r}, expected={role!r}")
    keyframe = getattr(modeling_input, "keyframe", None)
    expected_observed_sha1 = "" if keyframe is None else _sha1_array(np.asarray(getattr(keyframe, "point_cloud"), dtype=np.float32))
    if str(role_manifest.get("observed_sha1", "")) != expected_observed_sha1:
        # 早期验收 artifact 允许通过 cache-key/语义/帧号严格匹配来复用；新 artifact 仍记录 observed_sha1 供追踪。
        if cache_key_compatibility is None:
            errors.append("observed point cloud fingerprint mismatch")
    expected_frame_idx = int(getattr(keyframe, "frame_idx", 0)) if keyframe is not None else 0
    if int(role_manifest.get("frame_idx", -1)) != expected_frame_idx:
        errors.append(f"frame_idx mismatch: manifest={role_manifest.get('frame_idx')}, expected={expected_frame_idx}")
    expected_source_demo_idx = int(getattr(modeling_input, "source_demo_idx", -1))
    if int(role_manifest.get("source_demo_idx", -999999)) != expected_source_demo_idx:
        errors.append(f"source_demo_idx mismatch: manifest={role_manifest.get('source_demo_idx')}, expected={expected_source_demo_idx}")
    if str(role_manifest.get("cache_key_sha1", "")) != expected_sha1 and cache_key_compatibility is None:
        errors.append("cache_key mismatch")
    modeled = np.asarray(role_artifact.result.modeled_pcd)
    if modeled.ndim != 2 or modeled.shape[1] < 6 or modeled.shape[0] <= 0:
        errors.append(f"modeled_pcd shape invalid: {modeled.shape}")
    if role_artifact.result.asset is None or role_artifact.result.asset.renderable_mesh is None:
        errors.append("asset/renderable_mesh missing")
    if errors and strict:
        raise ValueError("movingboal 离线 ICP artifact 校验失败: " + "; ".join(errors))
    return {
        "role": role,
        "cache_key_sha1": expected_sha1,
        "manifest_cache_key_sha1": str(role_manifest.get("cache_key_sha1", "")),
        "cache_key_compatibility": str(cache_key_compatibility or "mismatch"),
        "observed_sha1": expected_observed_sha1,
        "manifest_observed_sha1": str(role_manifest.get("observed_sha1", "")),
        "valid": not errors,
        "errors": errors,
        "modeled_count": int(modeled.shape[0]) if modeled.ndim == 2 else 0,
        "manifest_modeled_count": int(role_manifest.get("modeled_count", 0) or 0),
    }
