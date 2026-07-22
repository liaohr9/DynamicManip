"""BBHL motion-plan acceptance screening helpers.

这里只构造 motion-plan fallback 的验收筛查摘要，不做 motion planning，也不改变
任务主循环控制流。保持输出字段与旧 `_dynamicaug_meta.motion_plan_screening` 兼容。
"""

from __future__ import annotations

from typing import Any


def build_motion_plan_screening_summary(ctx, dynamic_runtime_bundle: dict[str, Any] | None) -> dict[str, Any] | None:
    if dynamic_runtime_bundle is None:
        return None

    follow_mode_requested = str(getattr(ctx, 'dynamic_follow_branch_mode', 'legacy') or 'legacy')
    recover_mode_requested = str(getattr(ctx, 'dynamic_recover_mode', follow_mode_requested) or follow_mode_requested)
    screening_enabled = bool(getattr(ctx, 'motion_plan_failure_screening_enabled', False))
    follow_failures = []
    failure_reasons = []
    primary_failure_stage = None
    primary_failure_reason = None
    retryable_failure = False
    fatal_failure = False
    retry_reason_tokens = tuple(str(x) for x in getattr(ctx, 'motion_plan_failure_retry_reasons', []) or [])
    fatal_reason_tokens = tuple(str(x) for x in getattr(ctx, 'motion_plan_failure_fatal_reasons', []) or [])

    def _classify_reason(reason_text: object) -> tuple[bool, bool]:
        reason = str(reason_text or '')
        is_retryable = any(token != '' and token in reason for token in retry_reason_tokens)
        is_fatal = any(token != '' and token in reason for token in fatal_reason_tokens)
        return is_retryable, is_fatal

    for cycle_summary in list(dynamic_runtime_bundle.get('moving_target_cycle_summaries', [])):
        runtime_meta = dict(cycle_summary.get('follow_runtime_meta', {}) or {})
        status = str(runtime_meta.get('motion_plan_status', 'not_requested') or 'not_requested')
        reason = str(runtime_meta.get('motion_plan_fallback_reason', runtime_meta.get('motion_plan_reason', '')) or '')
        if status == 'fallback_legacy':
            is_retryable, is_fatal = _classify_reason(reason)
            retryable_failure = retryable_failure or is_retryable
            fatal_failure = fatal_failure or is_fatal
            if primary_failure_stage is None:
                primary_failure_stage = 'follow'
                primary_failure_reason = reason
            if reason != '':
                failure_reasons.append(reason)
            follow_failures.append({
                'cycle_idx': int(cycle_summary.get('cycle_idx', len(follow_failures))),
                'status': status,
                'reason': reason,
                'retryable': bool(is_retryable),
                'fatal': bool(is_fatal),
            })

    recover_meta = dict(dynamic_runtime_bundle.get('recover_plan_meta', {}) or {})
    recover_status = str(recover_meta.get('planner_status', 'not_requested') or 'not_requested')
    recover_reason = str(recover_meta.get('planner_fallback_reason', recover_meta.get('reason', '')) or '')
    recover_failure = None
    if recover_status == 'fallback_legacy':
        is_retryable, is_fatal = _classify_reason(recover_reason)
        retryable_failure = retryable_failure or is_retryable
        fatal_failure = fatal_failure or is_fatal
        if primary_failure_stage is None:
            primary_failure_stage = 'recover_bridge'
            primary_failure_reason = recover_reason
        if recover_reason != '':
            failure_reasons.append(recover_reason)
        recover_failure = {
            'status': recover_status,
            'reason': recover_reason,
            'retryable': bool(is_retryable),
            'fatal': bool(is_fatal),
        }

    has_fallback_legacy = bool(len(follow_failures) != 0 or recover_failure is not None)
    if has_fallback_legacy and bool(getattr(ctx, 'motion_plan_failure_reject_all_fallback', True)) and (not retryable_failure) and (not fatal_failure):
        fatal_failure = True
        if primary_failure_reason in (None, ''):
            primary_failure_reason = 'motion_plan fallback_legacy rejected'

    return {
        'schema_version': 'motion_plan_screening/v1',
        'enabled': screening_enabled,
        'follow_mode_requested': follow_mode_requested,
        'recover_mode_requested': recover_mode_requested,
        'has_fallback_legacy': has_fallback_legacy,
        'retryable_failure': bool(screening_enabled and retryable_failure),
        'fatal_failure': bool(screening_enabled and fatal_failure),
        'primary_failure_stage': primary_failure_stage,
        'primary_failure_reason': primary_failure_reason,
        'failure_reasons': list(dict.fromkeys(str(x) for x in failure_reasons if str(x).strip() != '')),
        'follow_failures': follow_failures,
        'recover_failure': recover_failure,
    }


__all__ = ['build_motion_plan_screening_summary']
