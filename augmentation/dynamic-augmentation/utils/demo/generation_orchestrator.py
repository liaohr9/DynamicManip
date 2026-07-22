"""Shared request orchestration helpers for task adapters.

This module keeps the generic "build draft -> retry -> finalization -> optional
render" shell out of task-specific `augment_*` files so those files can focus on
task semantics and request sampling.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
import time
from typing import Any, Callable, Iterable, Mapping, Optional

from termcolor import cprint
from tqdm import tqdm

from . import demo_helpers, finalization


@dataclass(frozen=True)
class DraftBuildRequest:
    """One task-specific draft build request."""

    args: tuple[Any, ...] = ()
    kwargs: Mapping[str, Any] = field(default_factory=dict)
    render_name: Optional[str] = None


@dataclass(frozen=True)
class SourceRequestBatch:
    """Request batch metadata produced for one parsed source episode."""

    requests: Optional[Iterable[DraftBuildRequest]] = None
    request_factory: Optional[Callable[[int], DraftBuildRequest]] = None
    total: Optional[int] = None
    parse_summary: Optional[str] = None


@dataclass
class DraftHandlingState:
    """共享的草稿处理状态。"""

    generated_drafts: list
    n_demos: int
    l2_threshold: float
    per_episode_persisted: bool


def build_handling_state(ctx, *, n_demos: int) -> DraftHandlingState:
    """Create the shared draft-handling state used by task entry layers."""
    generated_drafts = []
    l2_threshold = float(getattr(ctx, 'ik_l2_threshold', 0.9))
    per_episode_persisted = finalization.should_persist_per_episode(
        ctx,
        l2_threshold=l2_threshold,
    )
    return DraftHandlingState(
        generated_drafts=generated_drafts,
        n_demos=n_demos,
        l2_threshold=l2_threshold,
        per_episode_persisted=per_episode_persisted,
    )


def persist_handling_state(ctx, *, handling_state: DraftHandlingState):
    """Flush pending drafts according to the shared finalization contract."""
    decision = finalization.persist_pending_drafts_batch(
        ctx,
        generated_drafts=handling_state.generated_drafts,
        n_demos=handling_state.n_demos,
        per_episode_persisted=handling_state.per_episode_persisted,
    )
    _write_profile_if_requested(ctx, final_decision=decision)
    return decision


def _normalize_seed_value(value: Any):
    if hasattr(value, 'tolist'):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): _normalize_seed_value(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [_normalize_seed_value(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def _request_seed_scope(parsed_source, request: DraftBuildRequest, phase: str) -> str:
    payload = {
        'phase': str(phase),
        'source_demo_idx': int(parsed_source.source_demo_idx),
        'render_name': request.render_name,
        'args': _normalize_seed_value(request.args),
        'kwargs': _normalize_seed_value(dict(request.kwargs)),
    }
    return json.dumps(payload, sort_keys=True, ensure_ascii=False)


def _apply_request_seed(ctx, *, parsed_source, request: DraftBuildRequest, phase: str, attempt_idx: int):
    apply_seed = getattr(ctx, '_apply_deterministic_scope_seed', None)
    if apply_seed is None:
        return None
    return apply_seed(_request_seed_scope(parsed_source, request, phase), attempt_idx)


def _build_render_callback(ctx, *, request: DraftBuildRequest, render_video: bool):
    if not render_video or not request.render_name:
        return None

    video_path = os.path.join(ctx.data_root, "videos", ctx.source_name, ctx.gen_name, request.render_name)

    def render_callback(draft_obj, _episode_dict):
        demo_helpers.render_point_cloud_video(ctx, draft_obj.point_cloud, video_path)

    return render_callback


def _profiling_enabled(ctx) -> bool:
    value = getattr(ctx, 'profiling_enabled', None)
    if value is not None:
        return bool(value)
    return str(os.getenv('DYNAMICAUG_PROFILE_GEN', '')).strip().lower() in {'1', 'true', 'yes', 'on'}


def _ensure_profile_store(ctx):
    store = getattr(ctx, '_profiling_data', None)
    if store is None:
        store = {'generation_requests': []}
        setattr(ctx, '_profiling_data', store)
    return store


def generation_profiling_enabled(ctx) -> bool:
    return _profiling_enabled(ctx)


def _clear_build_episode_draft_profile(ctx):
    if hasattr(ctx, '_latest_build_episode_draft_profile'):
        delattr(ctx, '_latest_build_episode_draft_profile')


def publish_build_episode_draft_profile(ctx, payload):
    setattr(ctx, '_latest_build_episode_draft_profile', payload)


def _consume_build_episode_draft_profile(ctx):
    payload = getattr(ctx, '_latest_build_episode_draft_profile', None)
    _clear_build_episode_draft_profile(ctx)
    return payload


def _aggregate_build_episode_draft_profiles(attempt_rows):
    profiles = []
    timings_s = {}
    call_counts = {}
    resource_usage_raw = {}
    status_counts = {}
    stage_order = []
    errors = []
    total_s = 0.0

    for attempt in attempt_rows:
        profile = attempt.get('build_episode_draft_profile')
        if not isinstance(profile, dict):
            continue
        profiles.append(profile)
        total_s += float(profile.get('total_s', 0.0) or 0.0)

        status = str(profile.get('status', '') or '')
        if status:
            status_counts[status] = int(status_counts.get(status, 0)) + 1

        error = profile.get('error')
        if error not in (None, ''):
            error_text = str(error)
            if error_text not in errors:
                errors.append(error_text)

        for stage_name, duration in dict(profile.get('timings_s', {}) or {}).items():
            stage_key = str(stage_name)
            if stage_key not in stage_order:
                stage_order.append(stage_key)
            timings_s[stage_key] = float(timings_s.get(stage_key, 0.0)) + float(duration or 0.0)

        for stage_name, count in dict(profile.get('call_counts', {}) or {}).items():
            stage_key = str(stage_name)
            if stage_key not in stage_order:
                stage_order.append(stage_key)
            call_counts[stage_key] = int(call_counts.get(stage_key, 0)) + int(count or 0)

        for stage_name, resource_row in dict(profile.get('resource_usage', {}) or {}).items():
            stage_key = str(stage_name)
            if stage_key not in stage_order:
                stage_order.append(stage_key)
            if not isinstance(resource_row, dict):
                continue
            target_row = resource_usage_raw.setdefault(stage_key, {})
            for key in ('call_count', 'resource_sample_count', 'gpu_resource_sample_count'):
                target_row[key] = int(target_row.get(key, 0) or 0) + int(resource_row.get(key, 0) or 0)
            for key in ('duration_s', 'process_cpu_time_s'):
                target_row[key] = float(target_row.get(key, 0.0) or 0.0) + float(resource_row.get(key, 0.0) or 0.0)
            duration_s = float(resource_row.get('duration_s', 0.0) or 0.0)
            for key in ('process_cpu_percent_avg', 'system_cpu_percent_avg'):
                value = resource_row.get(key, None)
                if value is None:
                    continue
                target_row[f'{key}_weighted_sum'] = float(target_row.get(f'{key}_weighted_sum', 0.0) or 0.0) + float(value) * max(duration_s, 1e-9)
                target_row[f'{key}_weight'] = float(target_row.get(f'{key}_weight', 0.0) or 0.0) + max(duration_s, 1e-9)
            for key in (
                'process_rss_mb_avg',
                'system_memory_used_percent_avg',
                'gpu_util_percent_avg',
                'gpu_memory_used_mb_avg',
                'gpu_memory_total_mb_avg',
            ):
                value = resource_row.get(key, None)
                if value is None:
                    continue
                sample_count = int(resource_row.get('gpu_resource_sample_count' if key.startswith('gpu_') else 'resource_sample_count', 0) or 0)
                sample_weight = max(sample_count, 1)
                target_row[f'{key}_weighted_sum'] = float(target_row.get(f'{key}_weighted_sum', 0.0) or 0.0) + float(value) * float(sample_weight)
                target_row[f'{key}_weight'] = float(target_row.get(f'{key}_weight', 0.0) or 0.0) + float(sample_weight)
            for key in (
                'process_rss_mb_max',
                'system_memory_used_percent_max',
                'gpu_util_percent_max',
                'gpu_memory_used_mb_max',
            ):
                value = resource_row.get(key, None)
                if value is None:
                    continue
                target_row[key] = max(float(target_row.get(key, value) or value), float(value))
            gpu_indices = set(target_row.get('gpu_indices', []) or [])
            gpu_indices.update(str(v) for v in resource_row.get('gpu_indices', []) or [])
            if gpu_indices:
                target_row['gpu_indices'] = sorted(gpu_indices)

    if not profiles:
        return None

    per_call_avg_s = {}
    for stage_name in stage_order:
        call_count = int(call_counts.get(stage_name, 0))
        if call_count > 0:
            per_call_avg_s[stage_name] = float(timings_s.get(stage_name, 0.0)) / float(call_count)

    resource_usage = {}
    for stage_name in stage_order:
        raw = resource_usage_raw.get(stage_name)
        if not raw:
            continue
        row = {
            'call_count': int(raw.get('call_count', 0) or 0),
            'duration_s': float(raw.get('duration_s', 0.0) or 0.0),
            'process_cpu_time_s': float(raw.get('process_cpu_time_s', 0.0) or 0.0),
            'resource_sample_count': int(raw.get('resource_sample_count', 0) or 0),
            'gpu_resource_sample_count': int(raw.get('gpu_resource_sample_count', 0) or 0),
            'gpu_indices': list(raw.get('gpu_indices', []) or []),
        }
        for key in (
            'process_cpu_percent_avg',
            'system_cpu_percent_avg',
            'process_rss_mb_avg',
            'system_memory_used_percent_avg',
            'gpu_util_percent_avg',
            'gpu_memory_used_mb_avg',
            'gpu_memory_total_mb_avg',
        ):
            weight = float(raw.get(f'{key}_weight', 0.0) or 0.0)
            row[key] = None if weight <= 0.0 else float(raw.get(f'{key}_weighted_sum', 0.0) or 0.0) / weight
        for key in (
            'process_rss_mb_max',
            'system_memory_used_percent_max',
            'gpu_util_percent_max',
            'gpu_memory_used_mb_max',
        ):
            row[key] = raw.get(key, None)
        resource_usage[stage_name] = row

    return {
        'schema_version': 'demogen_build_episode_draft_profile_rollup/v1',
        'resource_schema_version': 'demogen_behavior_resource_usage/v1',
        'profile_count': int(len(profiles)),
        'total_s': float(total_s),
        'timings_s': timings_s,
        'call_counts': call_counts,
        'per_call_avg_s': per_call_avg_s,
        'resource_usage': resource_usage,
        'stage_order': stage_order,
        'status_counts': status_counts,
        'errors': errors,
    }


def _write_profile_if_requested(ctx, *, final_decision=None):
    profile_path = str(os.getenv('DYNAMICAUG_PROFILE_GEN_PATH', '')).strip()
    if not profile_path:
        return
    store = dict(_ensure_profile_store(ctx))
    requests = list(store.get('generation_requests', []))
    attempt_rows = [attempt for request in requests for attempt in request.get('attempts', [])]
    payload = {
        'schema_version': 'demogen_generation_profile/v1',
        'source_name': getattr(ctx, 'source_name', None),
        'gen_name': getattr(ctx, 'gen_name', None),
        'request_count': len(requests),
        'attempt_count': len(attempt_rows),
        'retry_count': sum(1 for attempt in attempt_rows if bool(attempt.get('retry', False))),
        'ik_fail_count': sum(1 for attempt in attempt_rows if str(attempt.get('decision_reason', '')) == 'ik_fail'),
        'pointcloud_fail_count': sum(1 for attempt in attempt_rows if str(attempt.get('decision_reason', '')) == 'pointcloud_fail'),
        'l2_precheck_retry_count': sum(1 for attempt in attempt_rows if str(attempt.get('decision_reason', '')) == 'l2_precheck_failed'),
        'l2_finalize_retry_count': sum(1 for attempt in attempt_rows if str(attempt.get('decision_reason', '')) == 'l2_finalize_failed'),
        'totals_s': {
            'request_setup_s': float(sum(float(attempt.get('request_setup_s', 0.0) or 0.0) for attempt in attempt_rows)),
            'build_episode_draft_s': float(sum(float(attempt.get('build_episode_draft_s', 0.0) or 0.0) for attempt in attempt_rows)),
            'process_draft_candidate_s': float(sum(float(attempt.get('process_draft_candidate_s', 0.0) or 0.0) for attempt in attempt_rows)),
            'accept_draft_candidate_s': float(sum(float(attempt.get('accept_draft_candidate_s', 0.0) or 0.0) for attempt in attempt_rows)),
            'ik_failure_handler_s': float(sum(float(attempt.get('ik_failure_handler_s', 0.0) or 0.0) for attempt in attempt_rows)),
            'pointcloud_failure_handler_s': float(sum(float(attempt.get('pointcloud_failure_handler_s', 0.0) or 0.0) for attempt in attempt_rows)),
            'total_request_s': float(sum(float(request.get('total_request_s', 0.0) or 0.0) for request in requests)),
        },
        'requests': requests,
    }
    build_episode_draft_profile = _aggregate_build_episode_draft_profiles(attempt_rows)
    if build_episode_draft_profile is not None:
        payload['build_episode_draft_profile'] = build_episode_draft_profile
    if final_decision is not None:
        payload['final_decision'] = finalization.build_finalization_meta(decision=final_decision)
    profile_dir = os.path.dirname(profile_path)
    if profile_dir:
        os.makedirs(profile_dir, exist_ok=True)
    with open(profile_path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write('\n')


def run_source_episode_requests(
    ctx,
    *,
    adapter,
    handling_state: DraftHandlingState,
    request_batch_factory: Callable[[Any, int], SourceRequestBatch],
    retry_request_factory: Callable[[DraftBuildRequest, int], DraftBuildRequest],
    render_video: bool = False,
):
    """Run the shared parsed-source -> request iteration shell for task entry layers."""
    for source_demo_idx in range(ctx.n_source_episodes):
        cprint(f"正在生成源示例 {source_demo_idx} 的演示", "blue")
        parsed = adapter.parse_source_demo(source_demo_idx)
        if parsed is None:
            continue

        request_batch = request_batch_factory(parsed, source_demo_idx)
        if request_batch.parse_summary:
            print(request_batch.parse_summary)

        target_total = int(request_batch.total or handling_state.n_demos)
        request_iter = iter(request_batch.requests) if request_batch.requests is not None else None
        accepted_count = 0

        with tqdm(total=target_total) as pbar:
            while accepted_count < target_total:
                if request_batch.request_factory is not None:
                    request = request_batch.request_factory(accepted_count)
                else:
                    if request_iter is None:
                        raise RuntimeError("SourceRequestBatch must provide requests or request_factory")
                    try:
                        request = next(request_iter)
                    except StopIteration as exc:
                        raise RuntimeError(
                            f"源示例 {source_demo_idx} 的 request batch 已耗尽，但只收集到 {accepted_count}/{target_total} 条合格样本。"
                        ) from exc

                decision = run_build_request_with_retry(
                    ctx,
                    adapter=adapter,
                    parsed_source=parsed,
                    request=request,
                    retry_request_factory=lambda base_request, _source_demo_idx=source_demo_idx: retry_request_factory(
                        base_request,
                        _source_demo_idx,
                    ),
                    handling_state=handling_state,
                    render_video=render_video,
                    progress_callback=lambda message, _source_demo_idx=source_demo_idx: pbar.set_postfix_str(
                        f"src={int(_source_demo_idx)} {message}"
                    ),
                )
                if decision.accepted:
                    accepted_count += 1
                    pbar.update(1)
                    pbar.set_postfix_str(f"src={int(source_demo_idx)} accepted={accepted_count}/{target_total}")


def run_build_request_with_retry(
    ctx,
    *,
    adapter,
    parsed_source,
    request: DraftBuildRequest,
    retry_request_factory: Callable[[DraftBuildRequest], DraftBuildRequest],
    handling_state: DraftHandlingState,
    render_video: bool = False,
    progress_callback: Optional[Callable[[str], None]] = None,
):
    """Execute one request through the shared retry/finalization shell."""
    current_request = request
    source_demo = parsed_source.source_demo
    attempt_idx = 0
    profile_enabled = _profiling_enabled(ctx)
    request_profile = None
    request_wall_start = None
    if profile_enabled:
        request_wall_start = time.perf_counter()
        request_profile = {
            'source_demo_idx': int(parsed_source.source_demo_idx),
            'render_name': request.render_name,
            'attempts': [],
        }

    while True:
        build_start = None
        process_start = None
        request_setup_start = time.perf_counter() if profile_enabled else None
        request_setup_end = None
        previous_progress_callback = getattr(ctx, '_build_progress_callback', None)
        try:
            setattr(ctx, '_build_progress_callback', progress_callback)
            _apply_request_seed(
                ctx,
                parsed_source=parsed_source,
                request=current_request,
                phase='build',
                attempt_idx=attempt_idx,
            )
            if profile_enabled:
                request_setup_end = time.perf_counter()
                build_start = request_setup_end
            draft = adapter.build_episode_draft(
                parsed_source,
                *current_request.args,
                **dict(current_request.kwargs),
            )
            build_end = time.perf_counter() if profile_enabled else None
            if profile_enabled:
                process_start = time.perf_counter()
            decision = finalization.process_draft_candidate(
                ctx,
                adapter=adapter,
                draft=draft,
                source_demo=source_demo,
                l2_threshold=handling_state.l2_threshold,
            )
            process_end = time.perf_counter() if profile_enabled else None
            if profile_enabled:
                build_profile = _consume_build_episode_draft_profile(ctx)
                request_profile['attempts'].append({
                    'attempt_idx': int(attempt_idx),
                    'request_setup_s': float((request_setup_end or build_start or 0.0) - (request_setup_start or 0.0)),
                    'build_episode_draft_s': float((build_end or 0.0) - (build_start or 0.0)),
                    'build_episode_draft_profile': build_profile,
                    'process_draft_candidate_s': float((process_end or 0.0) - (process_start or 0.0)),
                    'decision_reason': str(decision.reason),
                    'retry': bool(decision.retry),
                    'accepted': bool(decision.accepted),
                })
            if decision.retry:
                next_attempt_idx = attempt_idx + 1
                _apply_request_seed(
                    ctx,
                    parsed_source=parsed_source,
                    request=current_request,
                    phase='resample',
                    attempt_idx=next_attempt_idx,
                )
                current_request = retry_request_factory(current_request)
                attempt_idx = next_attempt_idx
                continue
            accept_start = time.perf_counter() if profile_enabled else None
            decision = finalization.accept_draft_candidate(
                ctx,
                draft=draft,
                handling_state=handling_state,
                render_callback=_build_render_callback(
                    ctx,
                    request=current_request,
                    render_video=render_video,
                ),
            )
            accept_end = time.perf_counter() if profile_enabled else None
            if profile_enabled:
                request_profile['attempts'][-1]['accept_draft_candidate_s'] = float((accept_end or 0.0) - (accept_start or 0.0))
                request_profile['attempts'][-1]['final_reason'] = str(decision.reason)
                request_profile['attempts'][-1]['saved'] = bool(decision.saved)
                request_profile['total_request_s'] = float((accept_end or time.perf_counter()) - (request_wall_start or 0.0))
                _ensure_profile_store(ctx)['generation_requests'].append(request_profile)
            return decision
        except RuntimeError as e:
            error_text = str(e)
            if error_text.startswith("IK_FAIL:") or error_text.startswith("POINTCLOUD_FAIL:") or error_text.startswith("RESAMPLE_FAIL:"):
                failure_start = time.perf_counter() if profile_enabled else None
                if error_text.startswith("IK_FAIL:"):
                    decision = finalization.handle_ik_failure(
                        ctx,
                        source_demo_idx=int(parsed_source.source_demo_idx),
                    )
                    failure_profile_key = 'ik_failure_handler_s'
                elif error_text.startswith("POINTCLOUD_FAIL:"):
                    decision = finalization.handle_pointcloud_failure(
                        ctx,
                        source_demo_idx=int(parsed_source.source_demo_idx),
                        failure_message=error_text,
                    )
                    failure_profile_key = 'pointcloud_failure_handler_s'
                else:
                    decision = finalization.handle_resample_failure(
                        ctx,
                        source_demo_idx=int(parsed_source.source_demo_idx),
                        failure_message=error_text,
                    )
                    failure_profile_key = 'resample_failure_handler_s'
                failure_end = time.perf_counter() if profile_enabled else None
                if profile_enabled:
                    request_profile['attempts'].append({
                        'attempt_idx': int(attempt_idx),
                        'request_setup_s': float((request_setup_end or build_start or 0.0) - (request_setup_start or 0.0)),
                        'build_episode_draft_s': float((time.perf_counter() - build_start) if build_start is not None else 0.0),
                        'build_episode_draft_profile': _consume_build_episode_draft_profile(ctx),
                        'process_draft_candidate_s': 0.0,
                        'accept_draft_candidate_s': 0.0,
                        'decision_reason': str(decision.reason),
                        'retry': bool(decision.retry),
                        'accepted': bool(decision.accepted),
                        failure_profile_key: float((failure_end or 0.0) - (failure_start or 0.0)),
                    })
                if decision.retry:
                    next_attempt_idx = attempt_idx + 1
                    _apply_request_seed(
                        ctx,
                        parsed_source=parsed_source,
                        request=current_request,
                        phase='resample',
                        attempt_idx=next_attempt_idx,
                    )
                    current_request = retry_request_factory(current_request)
                    attempt_idx = next_attempt_idx
                    continue
            raise
        finally:
            setattr(ctx, '_build_progress_callback', previous_progress_callback)
