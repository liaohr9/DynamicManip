"""Optional dependency helpers for DynamicAug."""
from __future__ import annotations

import os
from typing import Type

from .replay_buffer_lite import ReplayBufferLite


def _try_import_replay_buffer() -> Type:
    if str(os.getenv("DYNAMICAUG_FORCE_REPLAY_BUFFER_LITE", "")).strip().lower() in {"1", "true", "yes", "on"}:
        return ReplayBufferLite
    try:
        from diffusion_policies.common.replay_buffer import ReplayBuffer  # type: ignore
        return ReplayBuffer
    except BaseException:
        pass
    try:
        from diffusion_policy_3d.common.replay_buffer import ReplayBuffer  # type: ignore
        return ReplayBuffer
    except BaseException:
        pass
    return ReplayBufferLite


def get_replay_buffer_ctor() -> Type:
    """Return a ReplayBuffer class; falls back to ReplayBufferLite if optional deps missing."""
    return _try_import_replay_buffer()


def require_replay_buffer() -> Type:
    """Require external ReplayBuffer; raise if missing (for legacy scripts)."""
    rb = _try_import_replay_buffer()
    if rb is ReplayBufferLite:
        raise ImportError(
            "ReplayBuffer optional dependency is missing. "
            "Please restore 'diffusion_policies' or 'diffusion_policy_3d' "
            "if you need zarr-based legacy scripts."
        )
    return rb
