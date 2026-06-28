import random

from utils import config


def is_control_info_unavailable(simulator, src_id, dst_id):
    ratio = min(max(config.CONTROL_INFO_UNAVAILABLE_RATIO, 0.0), 1.0)
    if ratio <= 0.0:
        return False
    if ratio >= 1.0:
        return True
    now_us = getattr(getattr(simulator, "env", None), "now", 0)
    slot = int(now_us // max(config.DYNAMIC_OBSTRUCTION_INTERVAL, 1))
    lo, hi = sorted((int(src_id), int(dst_id)))
    seed = getattr(simulator, "seed", config.URBAN_RANDOM_SEED)
    rng = random.Random(seed + lo * 100003 + hi * 1009 + slot * 7919 + 37)
    return rng.random() < ratio
