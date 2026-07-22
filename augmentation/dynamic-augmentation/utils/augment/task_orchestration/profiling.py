"""Two-stage build profiling helpers.

profiling 只负责记录构建耗时、负载与事件，不承载任务语义、对象语义或 scene 语义。
"""

from __future__ import annotations

import os
import subprocess
import time
from typing import Any

from utils.demo import generation_orchestrator


_GPU_SAMPLE_CACHE: dict[str, Any] = {
    'timestamp': -1.0,
    'snapshot': None,
}


def normalize_profile_value(value):
    if isinstance(value, dict):
        return {str(k): normalize_profile_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [normalize_profile_value(v) for v in value]
    if hasattr(value, 'tolist'):
        return value.tolist()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def _read_process_rss_mb() -> float | None:
    try:
        with open('/proc/self/status', 'r', encoding='utf-8') as f:
            for line in f:
                if line.startswith('VmRSS:'):
                    parts = line.split()
                    if len(parts) >= 2:
                        return float(parts[1]) / 1024.0
    except Exception:
        return None
    return None


def _read_system_memory_used_percent() -> float | None:
    values: dict[str, float] = {}
    try:
        with open('/proc/meminfo', 'r', encoding='utf-8') as f:
            for line in f:
                key, _, rest = line.partition(':')
                if key in {'MemTotal', 'MemAvailable'}:
                    parts = rest.split()
                    if parts:
                        values[key] = float(parts[0])
    except Exception:
        return None
    total = values.get('MemTotal')
    available = values.get('MemAvailable')
    if not total or available is None or total <= 0:
        return None
    return max(0.0, min(100.0, (1.0 - (available / total)) * 100.0))


def _read_system_cpu_times() -> tuple[float, float] | None:
    try:
        with open('/proc/stat', 'r', encoding='utf-8') as f:
            line = f.readline()
    except Exception:
        return None
    parts = line.split()
    if not parts or parts[0] != 'cpu':
        return None
    try:
        values = [float(v) for v in parts[1:]]
    except Exception:
        return None
    if len(values) < 5:
        return None
    idle = values[3] + values[4]
    total = sum(values)
    return total, idle


def _system_cpu_percent_between(start: tuple[float, float] | None, end: tuple[float, float] | None) -> float | None:
    if start is None or end is None:
        return None
    total_delta = float(end[0] - start[0])
    idle_delta = float(end[1] - start[1])
    if total_delta <= 0:
        return None
    return max(0.0, min(100.0, (1.0 - (idle_delta / total_delta)) * 100.0))


def _visible_gpu_ids() -> list[str] | None:
    raw = str(os.getenv('CUDA_VISIBLE_DEVICES', '') or '').strip()
    if raw in {'', 'all', 'ALL'}:
        return None
    ids = [part.strip() for part in raw.split(',') if part.strip() and part.strip() != '-1']
    return ids or None


def _gpu_sample_interval_s() -> float:
    raw = str(os.getenv('DYNAMICAUG_PROFILE_RESOURCE_GPU_INTERVAL_S', '0.5') or '0.5').strip()
    try:
        return max(float(raw), 0.0)
    except Exception:
        return 0.5


def _query_gpu_snapshot() -> dict[str, Any]:
    now = time.monotonic()
    interval_s = _gpu_sample_interval_s()
    cached_snapshot = _GPU_SAMPLE_CACHE.get('snapshot')
    cached_ts = float(_GPU_SAMPLE_CACHE.get('timestamp', -1.0) or -1.0)
    if cached_snapshot is not None and interval_s > 0.0 and now - cached_ts < interval_s:
        return dict(cached_snapshot)

    cmd = [
        'nvidia-smi',
        '--query-gpu=index,utilization.gpu,memory.used,memory.total',
        '--format=csv,noheader,nounits',
    ]
    visible_ids = _visible_gpu_ids()
    if visible_ids is not None:
        cmd.insert(1, f"--id={','.join(visible_ids)}")

    snapshot: dict[str, Any]
    try:
        proc = subprocess.run(
            cmd,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=0.5,
        )
        if proc.returncode != 0:
            raise RuntimeError((proc.stderr or proc.stdout or '').strip() or f'nvidia-smi exited {proc.returncode}')
        rows = []
        for line in proc.stdout.splitlines():
            parts = [part.strip() for part in line.split(',')]
            if len(parts) < 4:
                continue
            try:
                rows.append({
                    'index': str(parts[0]),
                    'util_percent': float(parts[1]),
                    'memory_used_mb': float(parts[2]),
                    'memory_total_mb': float(parts[3]),
                })
            except Exception:
                continue
        if rows:
            util_values = [float(row['util_percent']) for row in rows]
            memory_used_values = [float(row['memory_used_mb']) for row in rows]
            memory_total_values = [float(row['memory_total_mb']) for row in rows]
            snapshot = {
                'available': True,
                'indices': [str(row['index']) for row in rows],
                'util_percent_avg': float(sum(util_values) / len(util_values)),
                'util_percent_max': float(max(util_values)),
                'memory_used_mb_total': float(sum(memory_used_values)),
                'memory_used_mb_max': float(max(memory_used_values)),
                'memory_total_mb_total': float(sum(memory_total_values)),
                'raw': rows,
            }
        else:
            snapshot = {'available': False, 'error': 'nvidia-smi returned no gpu rows'}
    except Exception as exc:
        snapshot = {'available': False, 'error': str(exc)}

    _GPU_SAMPLE_CACHE['timestamp'] = now
    _GPU_SAMPLE_CACHE['snapshot'] = dict(snapshot)
    return snapshot


def _resource_snapshot() -> dict[str, Any]:
    return {
        'process_cpu_time_s': float(time.process_time()),
        'system_cpu_times': _read_system_cpu_times(),
        'process_rss_mb': _read_process_rss_mb(),
        'system_memory_used_percent': _read_system_memory_used_percent(),
        'gpu': _query_gpu_snapshot(),
    }


def _add_optional_sum(entry: dict[str, Any], key: str, value: float | None, *, weight: float = 1.0):
    if value is None:
        return
    entry[f'{key}_weighted_sum'] = float(entry.get(f'{key}_weighted_sum', 0.0)) + float(value) * float(weight)
    entry[f'{key}_weight'] = float(entry.get(f'{key}_weight', 0.0)) + float(weight)


def _add_optional_samples(entry: dict[str, Any], key: str, values: list[float | None]):
    for value in values:
        if value is None:
            continue
        value_f = float(value)
        entry[f'{key}_sum'] = float(entry.get(f'{key}_sum', 0.0)) + value_f
        entry[f'{key}_samples'] = int(entry.get(f'{key}_samples', 0)) + 1
        max_key = f'{key}_max'
        if max_key not in entry or entry[max_key] is None:
            entry[max_key] = value_f
        else:
            entry[max_key] = max(float(entry[max_key]), value_f)


def _finalize_optional_avg(entry: dict[str, Any], key: str) -> float | None:
    samples = int(entry.get(f'{key}_samples', 0) or 0)
    if samples <= 0:
        return None
    return float(entry.get(f'{key}_sum', 0.0)) / float(samples)


def _finalize_optional_weighted_avg(entry: dict[str, Any], key: str) -> float | None:
    weight = float(entry.get(f'{key}_weight', 0.0) or 0.0)
    if weight <= 0.0:
        return None
    return float(entry.get(f'{key}_weighted_sum', 0.0)) / weight


class BuildEpisodeDraftProfiler:
    def __init__(self, ctx):
        self.ctx = ctx
        self.enabled = generation_orchestrator.generation_profiling_enabled(ctx)
        self.stage_timings: dict[str, float] = {}
        self.call_counts: dict[str, int] = {}
        self.stage_order: list[str] = []
        self.events: list[dict[str, Any]] = []
        self.resource_usage: dict[str, dict[str, Any]] = {}
        self.status = 'not_run'
        self.error = None
        self._wall_start = None
        self._published = False

    def start(self):
        if self.enabled:
            self._wall_start = time.perf_counter()
            self.status = 'running'

    def count(self, stage_name: str, amount: int = 1):
        if not self.enabled:
            return
        stage_key = str(stage_name)
        if stage_key not in self.call_counts and stage_key not in self.stage_order:
            self.stage_order.append(stage_key)
        self.call_counts[stage_key] = int(self.call_counts.get(stage_key, 0)) + int(amount)

    def add_timing(self, stage_name: str, duration_s: float):
        if not self.enabled:
            return
        stage_key = str(stage_name)
        if stage_key not in self.stage_timings and stage_key not in self.stage_order:
            self.stage_order.append(stage_key)
        self.stage_timings[stage_key] = float(self.stage_timings.get(stage_key, 0.0)) + float(duration_s)

    def _add_resource_usage(self, stage_name: str, *, duration_s: float, start_snapshot: dict[str, Any], end_snapshot: dict[str, Any]):
        if not self.enabled:
            return
        stage_key = str(stage_name)
        entry = self.resource_usage.setdefault(stage_key, {})
        entry['call_count'] = int(entry.get('call_count', 0)) + 1
        entry['duration_s'] = float(entry.get('duration_s', 0.0)) + float(duration_s)
        process_cpu_time_s = max(
            float(end_snapshot.get('process_cpu_time_s', 0.0) or 0.0) - float(start_snapshot.get('process_cpu_time_s', 0.0) or 0.0),
            0.0,
        )
        entry['process_cpu_time_s'] = float(entry.get('process_cpu_time_s', 0.0)) + float(process_cpu_time_s)
        system_cpu_percent = _system_cpu_percent_between(
            start_snapshot.get('system_cpu_times'),
            end_snapshot.get('system_cpu_times'),
        )
        _add_optional_sum(entry, 'system_cpu_percent', system_cpu_percent, weight=max(float(duration_s), 1e-9))
        _add_optional_samples(
            entry,
            'process_rss_mb',
            [start_snapshot.get('process_rss_mb'), end_snapshot.get('process_rss_mb')],
        )
        _add_optional_samples(
            entry,
            'system_memory_used_percent',
            [start_snapshot.get('system_memory_used_percent'), end_snapshot.get('system_memory_used_percent')],
        )

        gpu_snapshots = [start_snapshot.get('gpu'), end_snapshot.get('gpu')]
        gpu_indices = set(entry.get('gpu_indices', []) or [])
        gpu_util_avg_samples: list[float | None] = []
        gpu_util_max_samples: list[float | None] = []
        gpu_memory_total_samples: list[float | None] = []
        gpu_memory_used_samples: list[float | None] = []
        for gpu_snapshot in gpu_snapshots:
            if not isinstance(gpu_snapshot, dict) or not bool(gpu_snapshot.get('available', False)):
                continue
            gpu_indices.update(str(idx) for idx in gpu_snapshot.get('indices', []) or [])
            gpu_util_avg_samples.append(gpu_snapshot.get('util_percent_avg'))
            gpu_util_max_samples.append(gpu_snapshot.get('util_percent_max'))
            gpu_memory_used_samples.append(gpu_snapshot.get('memory_used_mb_total'))
            gpu_memory_total_samples.append(gpu_snapshot.get('memory_total_mb_total'))
        if gpu_indices:
            entry['gpu_indices'] = sorted(gpu_indices)
        _add_optional_samples(entry, 'gpu_util_percent_avg', gpu_util_avg_samples)
        _add_optional_samples(entry, 'gpu_util_percent_max', gpu_util_max_samples)
        _add_optional_samples(entry, 'gpu_memory_used_mb', gpu_memory_used_samples)
        _add_optional_samples(entry, 'gpu_memory_total_mb', gpu_memory_total_samples)

    def time_block(self, stage_name: str):
        profiler = self

        class _Timer:
            def __enter__(self_inner):
                if profiler.enabled:
                    profiler.count(stage_name)
                    self_inner._start = time.perf_counter()
                    self_inner._start_snapshot = _resource_snapshot()
                else:
                    self_inner._start = None
                    self_inner._start_snapshot = None
                return self_inner

            def __exit__(self_inner, exc_type, exc, tb):
                if profiler.enabled and self_inner._start is not None:
                    duration_s = time.perf_counter() - self_inner._start
                    end_snapshot = _resource_snapshot()
                    profiler.add_timing(stage_name, duration_s)
                    profiler._add_resource_usage(
                        stage_name,
                        duration_s=duration_s,
                        start_snapshot=self_inner._start_snapshot or {},
                        end_snapshot=end_snapshot,
                    )
                return False

        return _Timer()

    def record_event(self, stage_name: str, **payload):
        if not self.enabled:
            return
        self.events.append({
            'stage': str(stage_name),
            **{str(k): normalize_profile_value(v) for k, v in payload.items()},
        })

    def _finalized_resource_usage(self) -> dict[str, dict[str, Any]]:
        finalized: dict[str, dict[str, Any]] = {}
        for stage_name in self.stage_order:
            raw = self.resource_usage.get(stage_name)
            if not raw:
                continue
            duration_s = float(raw.get('duration_s', 0.0) or 0.0)
            process_cpu_time_s = float(raw.get('process_cpu_time_s', 0.0) or 0.0)
            row: dict[str, Any] = {
                'call_count': int(raw.get('call_count', 0) or 0),
                'duration_s': duration_s,
                'process_cpu_time_s': process_cpu_time_s,
                'process_cpu_percent_avg': None if duration_s <= 0.0 else float(process_cpu_time_s / duration_s * 100.0),
                'system_cpu_percent_avg': _finalize_optional_weighted_avg(raw, 'system_cpu_percent'),
                'process_rss_mb_avg': _finalize_optional_avg(raw, 'process_rss_mb'),
                'process_rss_mb_max': raw.get('process_rss_mb_max'),
                'system_memory_used_percent_avg': _finalize_optional_avg(raw, 'system_memory_used_percent'),
                'system_memory_used_percent_max': raw.get('system_memory_used_percent_max'),
                'gpu_indices': list(raw.get('gpu_indices', []) or []),
                'gpu_util_percent_avg': _finalize_optional_avg(raw, 'gpu_util_percent_avg'),
                'gpu_util_percent_max': raw.get('gpu_util_percent_max_max'),
                'gpu_memory_used_mb_avg': _finalize_optional_avg(raw, 'gpu_memory_used_mb'),
                'gpu_memory_used_mb_max': raw.get('gpu_memory_used_mb_max'),
                'gpu_memory_total_mb_avg': _finalize_optional_avg(raw, 'gpu_memory_total_mb'),
                'resource_sample_count': int(raw.get('process_rss_mb_samples', 0) or 0),
                'gpu_resource_sample_count': int(raw.get('gpu_memory_used_mb_samples', 0) or 0),
            }
            finalized[stage_name] = {key: normalize_profile_value(value) for key, value in row.items()}
        return finalized

    def _publish(self, *, status: str, error=None):
        if not self.enabled or self._published:
            return
        self.status = str(status)
        self.error = None if error in (None, '') else str(error)
        total_s = 0.0 if self._wall_start is None else float(time.perf_counter() - self._wall_start)
        per_call_avg_s = {}
        for stage_name in self.stage_order:
            count = int(self.call_counts.get(stage_name, 0))
            if count > 0:
                per_call_avg_s[stage_name] = float(self.stage_timings.get(stage_name, 0.0)) / float(count)
        generation_orchestrator.publish_build_episode_draft_profile(self.ctx, {
            'schema_version': 'demogen_build_episode_draft_profile/v1',
            'resource_schema_version': 'demogen_behavior_resource_usage/v1',
            'status': self.status,
            'error': self.error,
            'total_s': float(total_s),
            'timings_s': dict(self.stage_timings),
            'call_counts': dict(self.call_counts),
            'per_call_avg_s': per_call_avg_s,
            'resource_usage': self._finalized_resource_usage(),
            'stage_order': list(self.stage_order),
            'events': list(self.events),
        })
        self._published = True

    def finish(self, *, status: str = 'completed', error=None):
        if not self.enabled:
            generation_orchestrator._clear_build_episode_draft_profile(self.ctx)
            return
        self._publish(status=status, error=error)

    def __del__(self):
        try:
            self._publish(status='failed', error='build_episode_draft_exited_without_finish')
        except Exception:
            return


__all__ = ['BuildEpisodeDraftProfiler', 'normalize_profile_value']
