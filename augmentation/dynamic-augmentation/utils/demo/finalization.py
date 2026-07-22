"""Finalization helpers for DynamicAug episode drafts."""

from __future__ import annotations

from dataclasses import dataclass
import glob
import os
import re
import shutil
from typing import Optional
import uuid

from termcolor import cprint
import numpy as np

from utils.io import hdf5_io

from utils.validation import validation
from .task_adapter import ValidationReport


def _resolve_source_frame_schedule_from_meta(meta: dict | None, *, generated_len: int, source_len: int) -> np.ndarray | None:
    if not isinstance(meta, dict):
        return None
    dynamic_debug = meta.get('dynamic_debug', None)
    if not isinstance(dynamic_debug, dict):
        return None
    schedule = dynamic_debug.get('source_frame_schedule', None)
    if schedule is None:
        return None
    try:
        arr = np.asarray(schedule, dtype=np.int32).reshape(-1)
    except Exception:
        return None
    if arr.size == 0:
        return None
    if generated_len > 0 and arr.size != int(generated_len):
        if arr.size < int(generated_len):
            pad_value = int(arr[-1]) if arr.size > 0 else 0
            arr = np.pad(arr, (0, int(generated_len) - arr.size), constant_values=pad_value)
        else:
            arr = arr[:int(generated_len)]
    if source_len > 0:
        arr = np.clip(arr, 0, int(source_len) - 1)
    return arr.astype(np.int32)


def _align_source_generated_joint_series(
    src_joint: np.ndarray,
    gen_joint: np.ndarray,
    *,
    meta: dict | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    src_arr = np.asarray(src_joint, dtype=np.float32)
    gen_arr = np.asarray(gen_joint, dtype=np.float32)
    if src_arr.ndim != 2 or gen_arr.ndim != 2:
        raise ValueError(f'joint_action 必须是二维数组，当前 src={src_arr.shape} gen={gen_arr.shape}')

    source_frame_schedule = _resolve_source_frame_schedule_from_meta(
        meta,
        generated_len=int(gen_arr.shape[0]),
        source_len=int(src_arr.shape[0]),
    )
    if source_frame_schedule is not None:
        return np.asarray(src_arr[source_frame_schedule], dtype=np.float32), gen_arr

    common_len = min(int(src_arr.shape[0]), int(gen_arr.shape[0]))
    if common_len <= 0:
        raise ValueError(f'joint_action 长度非法，当前 src={src_arr.shape} gen={gen_arr.shape}')
    return np.asarray(src_arr[:common_len], dtype=np.float32), np.asarray(gen_arr[:common_len], dtype=np.float32)


@dataclass
class FinalizationDecision:
    """Structured decision returned by finalization/retry helpers."""

    accepted: bool
    retry: bool = False
    saved: bool = False
    reason: str = ""
    report: Optional[object] = None
    episode_path: Optional[str] = None
    episode_index: Optional[int] = None
    reset_seed: Optional[int] = None


def should_persist_per_episode(ctx, *, l2_threshold: float) -> bool:
    """Whether accepted drafts should be persisted one-by-one during generation."""
    source_h5_path = getattr(ctx, '_source_h5_path', None)
    return bool(source_h5_path) and float(l2_threshold) > 0


def _safe_temp_name(value: object, *, default: str) -> str:
    text = str(value or '').strip()
    if not text:
        text = default
    text = re.sub(r'[^A-Za-z0-9_.-]+', '_', text)
    return text[:160] if len(text) > 160 else text


def resolve_finalization_temp_save_path(ctx, *, kind: str) -> str:
    """Resolve a shard/process-local temp save path under one generated temp root."""
    generated_root = os.path.join(ctx.data_root, "datasets", "generated")
    temp_root = os.path.join(generated_root, "_dynamicaug_episode_temp")

    output_name = _safe_temp_name(getattr(ctx, 'output_name_override', None), default='default_output')
    kind_name = _safe_temp_name(kind, default='episode')
    pid = os.getpid()
    token = uuid.uuid4().hex[:12]
    temp_dir = os.path.join(temp_root, output_name, f"{kind_name}__pid{pid}__{token}")
    os.makedirs(temp_dir, exist_ok=True)

    # hdf5_io.save_episodes 会把 *.hdf5 映射成 *_episodes 目录；这里先把
    # 分片/进程隔离放进统一临时根目录，避免 generated 下铺开一堆 temp 目录。
    return os.path.join(temp_dir, "episode.hdf5")


def cleanup_finalization_temp_save_path(temp_save_path: str) -> None:
    temp_dir = temp_save_path.replace('.hdf5', '_episodes')
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir, ignore_errors=True)
    if os.path.exists(temp_save_path):
        os.remove(temp_save_path)
    parent_dir = os.path.dirname(temp_save_path)
    try:
        os.rmdir(parent_dir)
    except OSError:
        pass


def persist_pending_drafts_batch(ctx, *, generated_drafts: list, n_demos: int, per_episode_persisted: bool) -> FinalizationDecision:
    """Persist pending drafts in batch when per-episode finalize mode is disabled."""
    if per_episode_persisted:
        return FinalizationDecision(
            accepted=True,
            retry=False,
            saved=False,
            reason='batch_save_skipped_per_episode_mode',
        )

    if not generated_drafts:
        return FinalizationDecision(
            accepted=True,
            retry=False,
            saved=False,
            reason='batch_save_skipped_empty',
        )

    # 批量落盘也统一走“临时目录 -> 解析后的最终目录”这条路径，
    # 避免 legacy save_episodes 的 `save_dir.replace('.hdf5', '_episodes')`
    # 约定吞掉 output_name_override，导致并行 shard 仍落回默认 *_episodes 目录。
    temp_save_path = resolve_finalization_temp_save_path(ctx, kind='batch')
    temp_dir = temp_save_path.replace('.hdf5', '_episodes')
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir, ignore_errors=True)
    if os.path.exists(temp_save_path):
        os.remove(temp_save_path)

    ctx.save_episodes([draft.to_episode_dict() for draft in generated_drafts], temp_save_path)

    if not os.path.isdir(temp_dir):
        cleanup_finalization_temp_save_path(temp_save_path)
        return FinalizationDecision(
            accepted=False,
            retry=False,
            saved=False,
            reason='batch_temp_persist_missing',
            episode_path=temp_dir,
        )

    temp_episode_paths = sorted(
        glob.glob(os.path.join(temp_dir, 'episode*.hdf5')),
        key=lambda path: int(re.search(r'episode(?:_)?(\d+)\.hdf5$', os.path.basename(path)).group(1)) if re.search(r'episode(?:_)?(\d+)\.hdf5$', os.path.basename(path)) else 0,
    )
    if not temp_episode_paths:
        shutil.rmtree(temp_dir, ignore_errors=True)
        return FinalizationDecision(
            accepted=False,
            retry=False,
            saved=False,
            reason='batch_temp_episode_missing',
            episode_path=temp_dir,
        )

    last_episode_path = None
    try:
        for draft_count, temp_episode_path in enumerate(temp_episode_paths, start=1):
            final_episode_path, _ = resolve_episode_output_path(
                ctx,
                n_demos=n_demos,
                draft_count=draft_count,
            )
            final_dir = os.path.dirname(final_episode_path)
            os.makedirs(final_dir, exist_ok=True)
            if os.path.exists(final_episode_path):
                os.remove(final_episode_path)
            shutil.move(temp_episode_path, final_episode_path)
            last_episode_path = final_episode_path
    finally:
        cleanup_finalization_temp_save_path(temp_save_path)

    resolved_output_dir = os.path.dirname(last_episode_path) if last_episode_path is not None else temp_dir
    return FinalizationDecision(
        accepted=True,
        retry=False,
        saved=True,
        reason='batch_saved_via_temp',
        episode_path=resolved_output_dir,
    )


def build_finalization_meta(*, decision: FinalizationDecision) -> dict:
    meta = {
        'accepted': bool(decision.accepted),
        'retry': bool(decision.retry),
        'saved': bool(decision.saved),
        'reason': str(decision.reason),
    }
    if decision.episode_path is not None:
        meta['episode_path'] = str(decision.episode_path)
    if decision.episode_index is not None:
        meta['episode_index'] = int(decision.episode_index)
    if decision.reset_seed is not None:
        meta['reset_seed'] = int(decision.reset_seed)
    return meta


def resolve_episode_output_path(ctx, *, n_demos: int, draft_count: int) -> tuple[str, int]:
    """Resolve final per-episode output path and assigned episode index."""
    output_name_override = str(getattr(ctx, 'output_name_override', '') or '').strip()
    resolved_output_name = output_name_override if output_name_override != '' else f"{ctx.source_name}_{ctx.gen_name}_{n_demos}_episodes"
    base_dir = os.path.join(
        ctx.data_root,
        "datasets",
        "generated",
        resolved_output_name,
    )
    os.makedirs(base_dir, exist_ok=True)

    ep_idx = int(draft_count) - 1
    if not bool(getattr(ctx, 'overwrite_episodes', False)):
        try:
            existing = glob.glob(os.path.join(base_dir, 'episode*.hdf5'))
            nums = []
            for p in existing:
                m = re.search(r'episode(?:_)?(\d+)\.hdf5$', os.path.basename(p))
                if m:
                    nums.append(int(m.group(1)))
            if nums:
                ep_idx = max(nums) + 1
        except Exception:
            pass

    return os.path.join(base_dir, f'episode{ep_idx}.hdf5'), ep_idx


def persist_single_episode_via_temp(ctx, episode_dict: dict, *, final_episode_path: str) -> bool:
    """Persist one generated episode through the existing temp-save workflow."""
    temp_save_path = resolve_finalization_temp_save_path(ctx, kind='single')
    temp_dir = temp_save_path.replace('.hdf5', '_episodes')
    try:
        ctx.save_episodes([episode_dict], temp_save_path)

        temp_episode_file = os.path.join(temp_dir, 'episode0.hdf5')
        if not os.path.exists(temp_episode_file):
            return False

        if os.path.exists(final_episode_path):
            os.remove(final_episode_path)
        shutil.move(temp_episode_file, final_episode_path)
        return True
    finally:
        cleanup_finalization_temp_save_path(temp_save_path)


def validate_saved_episode_l2(ctx, *, draft, episode_path: str, l2_threshold: float, active_arm: str):
    """Run final saved-episode L2 validation and return (is_valid, report)."""
    source_h5_path = getattr(ctx, '_source_h5_path', None)
    is_valid, avg_l2, max_l2 = hdf5_io.validate_episode_l2(
        episode_path,
        source_h5_path,
        l2_threshold,
        active_arm,
    )
    report = validation.build_l2_report(
        avg_l2=avg_l2,
        max_l2=max_l2,
        threshold=l2_threshold,
        passed=is_valid,
        stage='l2-finalize',
        source_demo_idx=draft.source_demo_idx,
        episode_path=episode_path,
        active_arm=active_arm,
    )
    return is_valid, report


def run_in_memory_l2_precheck(
    ctx,
    *,
    source_demo: dict,
    generated_episode: dict,
    draft,
    l2_threshold: float,
    active_arm: str,
):
    """Run L2 precheck against in-memory joint_action vectors before final save."""
    if l2_threshold <= 0:
        return True, None, None

    src_joint = getattr(ctx, '_source_joint_action', None)
    if src_joint is None and 'joint_action' in source_demo:
        src_joint = source_demo['joint_action']
        if isinstance(src_joint, dict) and 'vector' in src_joint:
            src_joint = src_joint['vector']

    if src_joint is None:
        raise ValueError("源数据 joint_action 未找到")

    gen_joint = generated_episode['joint_action']
    if isinstance(gen_joint, dict) and 'vector' in gen_joint:
        gen_joint = gen_joint['vector']

    src_joint, gen_joint = _align_source_generated_joint_series(
        src_joint,
        gen_joint,
        meta=getattr(draft, 'meta', None),
    )

    active_arm = str(active_arm or getattr(ctx, 'active_arm', 'auto')).lower()
    if active_arm == 'right':
        src_arm = src_joint[:, 7:13] if src_joint.ndim == 2 else src_joint[7:13]
        gen_arm = gen_joint[:, 7:13] if gen_joint.ndim == 2 else gen_joint[7:13]
    elif active_arm == 'left':
        src_arm = src_joint[:, 0:6] if src_joint.ndim == 2 else src_joint[0:6]
        gen_arm = gen_joint[:, 0:6] if gen_joint.ndim == 2 else gen_joint[0:6]
    else:
        src_arm = src_joint
        gen_arm = gen_joint

    l2_per_frame = np.linalg.norm(src_arm - gen_arm, axis=1 if src_arm.ndim == 2 else 0)
    avg_l2 = float(np.mean(l2_per_frame))
    max_l2 = float(np.max(l2_per_frame))

    if avg_l2 > l2_threshold:
        decision = handle_l2_precheck_failure(
            ctx,
            draft=draft,
            avg_l2=avg_l2,
            max_l2=max_l2,
            threshold=l2_threshold,
            active_arm=active_arm,
        )
        return False, draft.validation, decision

    report = validation.build_l2_report(
        avg_l2=avg_l2,
        max_l2=max_l2,
        threshold=l2_threshold,
        passed=True,
        stage='l2-precheck',
        source_demo_idx=draft.source_demo_idx,
        active_arm=active_arm,
    )
    return True, report, None


def _maybe_reset_retry_seed(ctx) -> int | None:
    """Legacy retry reseed for non-deterministic mode.

    In deterministic mode, request-scoped reseeding is applied by the generation
    orchestrator, so resetting here would only produce misleading logs.
    """
    try:
        if bool(ctx._uses_deterministic_seed_control()):
            return None
    except Exception:
        pass
    return ctx._reset_episode_seed()


def handle_l2_precheck_failure(
    ctx,
    *,
    draft,
    avg_l2: float,
    max_l2: float,
    threshold: float,
    active_arm: str,
) -> FinalizationDecision:
    """Build report + reset seed for failed in-memory L2 precheck."""
    report = validation.build_l2_report(
        avg_l2=avg_l2,
        max_l2=max_l2,
        threshold=threshold,
        passed=False,
        stage='l2-precheck',
        source_demo_idx=draft.source_demo_idx,
        active_arm=active_arm,
    )
    draft.validation = report
    seed = _maybe_reset_retry_seed(ctx)
    if seed is None:
        cprint(
            f"[WARN] Episode L2={avg_l2:.3f} (max={max_l2:.3f}) > {threshold}。将使用 request 级确定性 seed 重新生成。",
            'yellow',
        )
    else:
        cprint(
            f"[WARN] Episode L2={avg_l2:.3f} (max={max_l2:.3f}) > {threshold}。已重置种子={seed}，重新生成。",
            'yellow',
        )
    return FinalizationDecision(
        accepted=False,
        retry=True,
        saved=False,
        reason='l2_precheck_failed',
        report=report,
        reset_seed=seed,
    )


def finalize_episode_candidate(
    ctx,
    *,
    draft,
    episode_dict: dict,
    generated_drafts: list,
    n_demos: int,
    l2_threshold: float,
    active_arm: str,
) -> FinalizationDecision:
    """Persist and validate one draft through the current temp-save workflow."""
    source_h5_path = getattr(ctx, '_source_h5_path', None)
    if not source_h5_path or l2_threshold <= 0:
        return FinalizationDecision(accepted=True, retry=False, saved=False, reason='finalize_skipped')

    ep_path, ep_idx = resolve_episode_output_path(
        ctx,
        n_demos=n_demos,
        draft_count=len(generated_drafts),
    )
    persisted = persist_single_episode_via_temp(
        ctx,
        episode_dict,
        final_episode_path=ep_path,
    )
    if not persisted:
        return FinalizationDecision(
            accepted=False,
            retry=False,
            saved=False,
            reason='temp_persist_missing',
            episode_path=ep_path,
            episode_index=ep_idx,
        )

    is_valid, report = validate_saved_episode_l2(
        ctx,
        draft=draft,
        episode_path=ep_path,
        l2_threshold=l2_threshold,
        active_arm=active_arm,
    )
    draft.validation = report
    avg_l2 = float(report.metrics.get('avg_l2', float('inf')))
    max_l2 = float(report.metrics.get('max_l2', float('inf')))

    if not is_valid:
        if os.path.exists(ep_path):
            os.remove(ep_path)
        if generated_drafts:
            generated_drafts.pop()
        seed = _maybe_reset_retry_seed(ctx)
        cprint(
            f"❌ Episode {ep_idx} L2={avg_l2:.3f} (max={max_l2:.3f}) > {l2_threshold}。删除并重新生成...",
            'yellow',
        )
        if seed is None:
            cprint("    使用 request 级确定性 seed 重新生成...", 'cyan')
        else:
            cprint(f"    重置种子={seed}，重新生成...", 'cyan')
        return FinalizationDecision(
            accepted=False,
            retry=True,
            saved=False,
            reason='l2_finalize_failed',
            report=report,
            episode_path=ep_path,
            episode_index=ep_idx,
            reset_seed=seed,
        )

    cprint(f"✅ Episode {ep_idx}: L2={avg_l2:.3f} (max={max_l2:.3f}) 合格", 'green')
    decision = FinalizationDecision(
        accepted=True,
        retry=False,
        saved=True,
        reason='l2_finalize_passed',
        report=report,
        episode_path=ep_path,
        episode_index=ep_idx,
    )
    draft.meta['finalization'] = build_finalization_meta(decision=decision)
    hdf5_io.update_episode_meta(ep_path, draft.build_meta())
    return decision


def handle_ik_failure(ctx, *, source_demo_idx: int) -> FinalizationDecision:
    """Build a uniform retry decision for IK failure cases."""
    seed = _maybe_reset_retry_seed(ctx)
    if seed is None:
        cprint(
            f"[WARN] 该 episode IK 失败（src={source_demo_idx}）。将使用 request 级确定性 seed 继续重试。",
            'yellow',
        )
    else:
        cprint(
            f"[WARN] 该 episode IK 失败（src={source_demo_idx}）。已重置种子={seed}，继续重试直到成功。",
            'yellow',
        )
    return FinalizationDecision(
        accepted=False,
        retry=True,
        saved=False,
        reason='ik_fail',
        reset_seed=seed,
    )


def handle_pointcloud_failure(ctx, *, source_demo_idx: int, failure_message: str) -> FinalizationDecision:
    """Build a retry decision for fixed-shape pointcloud collection failures."""
    seed = _maybe_reset_retry_seed(ctx)
    detail = str(failure_message).split("POINTCLOUD_FAIL:", 1)[-1].strip()
    if seed is None:
        cprint(
            f"[WARN] 该 episode 点云采集失败（src={source_demo_idx}）。将使用 request 级确定性 seed 重新采样。{detail}",
            'yellow',
        )
    else:
        cprint(
            f"[WARN] 该 episode 点云采集失败（src={source_demo_idx}）。已重置种子={seed}，重新采样。{detail}",
            'yellow',
        )
    return FinalizationDecision(
        accepted=False,
        retry=True,
        saved=False,
        reason='pointcloud_fail',
        reset_seed=seed,
    )


def handle_resample_failure(ctx, *, source_demo_idx: int, failure_message: str) -> FinalizationDecision:
    """Build a retry decision when a sampled task-local candidate is semantically invalid."""
    seed = _maybe_reset_retry_seed(ctx)
    detail = str(failure_message).split("RESAMPLE_FAIL:", 1)[-1].strip()
    if seed is None:
        cprint(
            f"[WARN] 该 episode 采样候选无效（src={source_demo_idx}）。将使用 request 级确定性 seed 重新采样。{detail}",
            'yellow',
        )
    else:
        cprint(
            f"[WARN] 该 episode 采样候选无效（src={source_demo_idx}）。已重置种子={seed}，重新采样。{detail}",
            'yellow',
        )
    return FinalizationDecision(
        accepted=False,
        retry=True,
        saved=False,
        reason='resample_fail',
        reset_seed=seed,
    )


def handle_motion_plan_screening_failure(
    ctx,
    *,
    draft,
    screening: dict,
) -> FinalizationDecision:
    """Build a uniform decision for motion-plan fallback screening."""
    primary_reason = str(screening.get('primary_failure_reason', '') or 'motion_plan fallback rejected')
    primary_stage = str(screening.get('primary_failure_stage', '') or 'motion_plan')
    report = ValidationReport(
        passed=False,
        reason='motion_plan_screening_failed',
        stage='motion-plan-screening',
        metrics={
            'primary_failure_stage': primary_stage,
            'primary_failure_reason': primary_reason,
            'has_fallback_legacy': bool(screening.get('has_fallback_legacy', False)),
            'retryable_failure': bool(screening.get('retryable_failure', False)),
            'fatal_failure': bool(screening.get('fatal_failure', False)),
            'failure_reasons': list(screening.get('failure_reasons', [])),
        },
    )
    draft.validation = report
    if bool(screening.get('retryable_failure', False)):
        seed = _maybe_reset_retry_seed(ctx)
        if seed is None:
            cprint(
                f"[WARN] motion_plan 失败（stage={primary_stage}, reason={primary_reason}）。将使用 request 级确定性 seed 重新采样。",
                'yellow',
            )
        else:
            cprint(
                f"[WARN] motion_plan 失败（stage={primary_stage}, reason={primary_reason}）。已重置种子={seed}，重新采样。",
                'yellow',
            )
        return FinalizationDecision(
            accepted=False,
            retry=True,
            saved=False,
            reason='motion_plan_retry_failed',
            report=report,
            reset_seed=seed,
        )
    raise RuntimeError(f"MOTION_PLAN_FATAL:{primary_stage}:{primary_reason}")


def process_draft_candidate(
    ctx,
    *,
    adapter,
    draft,
    source_demo: dict,
    l2_threshold: float,
) -> FinalizationDecision:
    """只做草稿校验与是否需要重新生成的判断。"""
    report = adapter.validate_episode(draft)
    draft.validation = report
    episode_dict = draft.to_episode_dict()
    resolved_active_arm = str(draft.meta.get('resolved_active_arm', getattr(ctx, '_runtime_active_arm', getattr(ctx, 'active_arm', 'auto'))) or 'auto').lower()
    motion_plan_screening = draft.meta.get('motion_plan_screening', None)
    if bool(getattr(ctx, 'motion_plan_failure_screening_enabled', False)) and isinstance(motion_plan_screening, dict):
        if bool(motion_plan_screening.get('retryable_failure', False)) or bool(motion_plan_screening.get('fatal_failure', False)):
            return handle_motion_plan_screening_failure(
                ctx,
                draft=draft,
                screening=motion_plan_screening,
            )

    if l2_threshold > 0:
        try:
            is_valid, precheck_report, decision = run_in_memory_l2_precheck(
                ctx,
                source_demo=source_demo,
                generated_episode=episode_dict,
                draft=draft,
                l2_threshold=l2_threshold,
                active_arm=resolved_active_arm,
            )
            if precheck_report is not None:
                draft.validation = precheck_report
            if not is_valid and decision is not None and decision.retry:
                return decision
        except Exception as e:
            if getattr(ctx, 'l2_precheck_warn', False):
                cprint(f"[WARN] L2 预检查失败，已跳过：{e}", 'yellow')

    return FinalizationDecision(
        accepted=True,
        retry=False,
        saved=False,
        reason='draft_accepted',
        report=draft.validation,
    )


def accept_draft_candidate(
    ctx,
    *,
    draft,
    handling_state,
    render_callback=None,
) -> FinalizationDecision:
    """处理已经通过校验的草稿：放进列表、生成视频、按需写文件。"""
    episode_dict = draft.to_episode_dict()
    handling_state.generated_drafts.append(draft)

    if render_callback is not None:
        render_callback(draft, episode_dict)

    if handling_state.per_episode_persisted:
        active_arm = str(draft.meta.get('resolved_active_arm', getattr(ctx, '_runtime_active_arm', getattr(ctx, 'active_arm', 'right'))) or 'right').lower()
        decision = finalize_episode_candidate(
            ctx,
            draft=draft,
            episode_dict=episode_dict,
            generated_drafts=handling_state.generated_drafts,
            n_demos=handling_state.n_demos,
            l2_threshold=handling_state.l2_threshold,
            active_arm=active_arm,
        )
        return decision

    return FinalizationDecision(
        accepted=True,
        retry=False,
        saved=False,
        reason='draft_buffered',
        report=draft.validation,
    )