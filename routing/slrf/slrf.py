from utils import config
from utils.util_function import euclidean_distance_3d


def line_intersects_cube(p1, p2, obstacle):
    cx, cy, cz = obstacle.center
    half = [obstacle.length / 2, obstacle.width / 2, obstacle.height / 2]
    bounds = [
        (cx - half[0], cx + half[0]),
        (cy - half[1], cy + half[1]),
        (cz - half[2], cz + half[2]),
    ]
    t_min, t_max = 0.0, 1.0
    for axis in range(3):
        delta = p2[axis] - p1[axis]
        if abs(delta) < 1e-9:
            if p1[axis] < bounds[axis][0] or p1[axis] > bounds[axis][1]:
                return False
        else:
            inv = 1.0 / delta
            t1 = (bounds[axis][0] - p1[axis]) * inv
            t2 = (bounds[axis][1] - p1[axis]) * inv
            low, high = min(t1, t2), max(t1, t2)
            t_min = max(t_min, low)
            t_max = min(t_max, high)
            if t_min > t_max:
                return False
    return True


def is_obstructed(p1, p2, obstacles):
    return any(line_intersects_cube(p1, p2, obstacle) for obstacle in obstacles)


def destination_progress(current, candidate, destination):
    before = euclidean_distance_3d(current.coords, destination.coords)
    after = euclidean_distance_3d(candidate.coords, destination.coords)
    if before <= 1e-9:
        return 1.0
    return max(min((before - after) / before, 1.0), -1.0)


def normalized_queue(drone):
    return min(drone.transmitting_queue.qsize() / max(drone.max_queue_size, 1), 1.0)


def compute_slrf(simulator, current, candidate, destination):
    obstacles = getattr(simulator, "obstacles", [])
    obstructed = is_obstructed(current.coords, candidate.coords, obstacles)
    los_score = 0.0 if obstructed else 1.0
    distance = euclidean_distance_3d(current.coords, candidate.coords)
    lifetime_score = max(0.0, 1.0 - distance / max(config.COMMUNICATION_RANGE, 1))
    queue_score = 1.0 - normalized_queue(candidate)
    load_score = queue_score
    progress_score = max(destination_progress(current, candidate, destination), 0.0)
    link_quality_score = simulator.metrics.get_link_success_rate(
        current.identifier,
        candidate.identifier,
    )
    return (
        config.SLRF_WEIGHT_LIFETIME * lifetime_score
        + config.SLRF_WEIGHT_LOS * los_score
        + config.SLRF_WEIGHT_QUEUE * queue_score
        + config.SLRF_WEIGHT_LOAD * load_score
        + config.SLRF_WEIGHT_PROGRESS * progress_score
        + config.SLRF_WEIGHT_LINK_QUALITY * link_quality_score
    )


def compute_oracle_slrf(simulator, current, candidate, destination):
    static_score = compute_slrf(simulator, current, candidate, destination)
    dynamic_obstruction = getattr(simulator, "dynamic_link_obstruction", None)
    dynamic_los_score = 1.0
    if dynamic_obstruction is not None:
        extra_loss = dynamic_obstruction.extra_loss_db(
            current.identifier,
            candidate.identifier,
            simulator.env.now,
        )
        if extra_loss:
            dynamic_los_score = 0.0

    progress_score = max(destination_progress(current, candidate, destination), 0.0)
    queue_score = 1.0 - normalized_queue(candidate)
    link_quality_score = simulator.metrics.get_link_success_rate(
        current.identifier,
        candidate.identifier,
        default=0.6,
    )
    return (
        0.35 * static_score
        + 0.25 * dynamic_los_score
        + 0.20 * progress_score
        + 0.10 * queue_score
        + 0.10 * link_quality_score
    )
