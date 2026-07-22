from typing import Optional, Tuple


def cache_init(
    num_resblocks: Optional[int] = None,
    interval: int = 5,
    max_order: int = 1,
    first_enhance: int = 3,
    num_steps: int = 10,
) -> Tuple[dict, dict]:
    """Create a per-query Taylor cache for DP3 diffusion inference."""
    interval = int(interval)
    max_order = int(max_order)
    first_enhance = int(first_enhance)
    num_steps = int(num_steps)

    if interval < 1:
        raise ValueError(f"Taylor interval must be >= 1, got {interval}")
    if max_order < 0:
        raise ValueError(f"Taylor max_order must be >= 0, got {max_order}")
    if first_enhance < 1:
        raise ValueError(
            f"Taylor first_enhance must be >= 1 so the cache is initialized, "
            f"got {first_enhance}"
        )
    if num_steps < 1:
        raise ValueError(f"num_steps must be >= 1, got {num_steps}")

    cache_dic = {
        "features": {},
        "interval": interval,
        "max_order": max_order,
        "first_enhance": min(first_enhance, num_steps),
        "cache_counter": 0,
        "num_resblocks": num_resblocks,
    }
    current = {
        "num_steps": num_steps,
        "activated_steps": [],
        "layer": 0,
        "module": "resnet1",
        "step": 0,
        "type": "full",
    }
    return cache_dic, current
