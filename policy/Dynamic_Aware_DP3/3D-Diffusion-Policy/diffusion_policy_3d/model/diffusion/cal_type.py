def cal_type(cache_dic: dict, current: dict) -> str:
    """Select a full residual-block computation or a Taylor approximation."""
    step = int(current["step"])
    interval = int(cache_dic["interval"])
    first_enhance = int(cache_dic["first_enhance"])

    if not current["activated_steps"]:
        current["type"] = "full"
        current["activated_steps"].append(step)
        cache_dic["cache_counter"] = 0
        return current["type"]

    if step < first_enhance or cache_dic["cache_counter"] >= interval - 1:
        current["type"] = "full"
        current["activated_steps"].append(step)
        cache_dic["cache_counter"] = 0
    else:
        current["type"] = "Taylor"
        cache_dic["cache_counter"] += 1

    return current["type"]
