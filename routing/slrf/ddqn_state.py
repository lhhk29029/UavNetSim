import numpy as np

from routing.slrf.slrf import destination_progress, is_obstructed, normalized_queue
from routing.slrf.control_info import is_control_info_unavailable
from utils import config
from utils.util_function import euclidean_distance_3d


FEATURES_PER_CANDIDATE = 6
DEFAULT_TOP_K = 6


def _candidate_neighbors(simulator, current, packet):
    candidates = []
    visited = set(getattr(packet, "intermediate_drones", []))
    for drone in simulator.drones:
        if drone.identifier == current.identifier:
            continue
        if drone.identifier in visited and drone.identifier != packet.dst_drone.identifier:
            continue
        distance = euclidean_distance_3d(current.coords, drone.coords)
        if distance <= config.COMMUNICATION_RANGE:
            candidates.append(drone)
    candidates.sort(key=lambda drone: euclidean_distance_3d(drone.coords, packet.dst_drone.coords))
    return candidates


def _dynamic_los_score(simulator, current, candidate):
    dynamic_obstruction = getattr(simulator, "dynamic_link_obstruction", None)
    if dynamic_obstruction is None:
        return 1.0
    extra_loss = dynamic_obstruction.extra_loss_db(
        current.identifier,
        candidate.identifier,
        simulator.env.now,
    )
    return 0.0 if extra_loss else 1.0


def build_ddqn_state(simulator, current, packet, top_k=DEFAULT_TOP_K):
    raw_candidates = _candidate_neighbors(simulator, current, packet)[:top_k]
    candidates = list(raw_candidates)
    mask = [True] * len(candidates)
    while len(candidates) < top_k:
        candidates.append(None)
        mask.append(False)

    current_distance = euclidean_distance_3d(current.coords, packet.dst_drone.coords) / max(config.MAP_LENGTH, 1)
    obstacles = getattr(simulator, "obstacles", [])
    features = []
    for candidate in candidates:
        if candidate is None:
            features.extend([0.0, 1.0, 0.0, 0.0, 1.0, 0.0])
            continue
        distance = euclidean_distance_3d(current.coords, candidate.coords)
        los_score = 0.0 if is_obstructed(current.coords, candidate.coords, obstacles) else 1.0
        control_unavailable = is_control_info_unavailable(
            simulator,
            current.identifier,
            candidate.identifier,
        )
        dynamic_los_score = 1.0 if control_unavailable else _dynamic_los_score(simulator, current, candidate)
        queue_score = 0.0 if control_unavailable else normalized_queue(candidate)
        link_success_rate = (
            0.6 if control_unavailable
            else simulator.metrics.get_link_success_rate(current.identifier, candidate.identifier, default=0.6)
        )
        features.extend([
            destination_progress(current, candidate, packet.dst_drone),
            min(distance / max(config.COMMUNICATION_RANGE, 1), 1.0),
            los_score,
            dynamic_los_score,
            queue_score,
            link_success_rate,
        ])

    features.append(current_distance)
    return np.asarray(features, dtype=np.float32), candidates, mask
