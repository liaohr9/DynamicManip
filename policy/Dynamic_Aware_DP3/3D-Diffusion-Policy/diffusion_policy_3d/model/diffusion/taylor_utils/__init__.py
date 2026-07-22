import math
from typing import Dict, Tuple

import torch


def _cache_key(current: Dict) -> Tuple[int, str]:
    return int(current["layer"]), str(current["module"])


def derivative_approximation(
    cache_dic: Dict,
    current: Dict,
    feature: torch.Tensor,
) -> None:
    """Update backward finite-difference coefficients at a full step."""
    key = _cache_key(current)
    previous = cache_dic["features"].get(key, {})
    updated = {0: feature}

    if len(current["activated_steps"]) >= 2 and previous:
        distance = (
            int(current["activated_steps"][-1])
            - int(current["activated_steps"][-2])
        )
        if distance <= 0:
            raise RuntimeError(f"Taylor anchor distance must be positive, got {distance}")
        for order in range(int(cache_dic["max_order"])):
            if order not in previous:
                break
            updated[order + 1] = (updated[order] - previous[order]) / distance

    cache_dic["features"][key] = updated


def taylor_formula(cache_dic: Dict, current: Dict) -> torch.Tensor:
    """Evaluate the cached Taylor polynomial for one residual block."""
    key = _cache_key(current)
    coefficients = cache_dic["features"].get(key)
    if not coefficients:
        raise RuntimeError(
            f"Empty Taylor cache for layer={key[0]} module={key[1]} at "
            f"step={current['step']} anchors={current['activated_steps']}"
        )

    delta = int(current["step"]) - int(current["activated_steps"][-1])
    first = next(iter(coefficients.values()))
    output = torch.zeros_like(first)
    for order, coefficient in coefficients.items():
        output = output + coefficient * (delta ** order) / math.factorial(order)
    return output
