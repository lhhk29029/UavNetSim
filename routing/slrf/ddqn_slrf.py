from pathlib import Path

from routing.slrf.ddqn_agent import DdqnSlrfAgent
from routing.slrf.ddqn_state import DEFAULT_TOP_K, FEATURES_PER_CANDIDATE, build_ddqn_state
from routing.slrf.control_info import is_control_info_unavailable
from routing.slrf.slrf import compute_slrf, destination_progress, is_obstructed
from routing.slrf.slrf_greedy import SlrfGreedy
from utils.util_function import euclidean_distance_3d


MIN_SAFE_PROGRESS = -0.02


def _is_dynamically_blocked(simulator, current, candidate):
    dynamic_obstruction = getattr(simulator, "dynamic_link_obstruction", None)
    if dynamic_obstruction is None:
        return False
    return bool(dynamic_obstruction.extra_loss_db(
        current.identifier,
        candidate.identifier,
        simulator.env.now,
    ))


def build_safety_mask(simulator, current, candidates, mask, destination):
    # The mask only removes *invalid* and *fatal* candidates (out of range / no
    # forward progress / on a dynamically blacked-out link). Queue load and
    # historical link success are deliberately NOT hard-filtered here -- they are
    # provided to the agent as state features so the Q-network learns the
    # congestion / reliability trade-off itself. Hard-filtering them previously
    # collapsed the action set down to "nearest safe node", which is exactly the
    # distance-greedy baseline and left the RL policy nothing to decide.
    base_safe_mask = []
    for candidate, enabled in zip(candidates, mask):
        if not enabled or candidate is None:
            base_safe_mask.append(False)
            continue

        if candidate.identifier == destination.identifier:
            base_safe_mask.append(True)
            continue

        candidate_safe = (
            destination_progress(current, candidate, destination) >= MIN_SAFE_PROGRESS
            and not _is_dynamically_blocked(simulator, current, candidate)
        )
        base_safe_mask.append(candidate_safe)

    if not any(base_safe_mask):
        return list(mask)

    return base_safe_mask


class DdqnSlrf(SlrfGreedy):
    _shared_agent = None

    def __init__(self, simulator, my_drone):
        super().__init__(simulator, my_drone)
        self.top_k = DEFAULT_TOP_K
        self.state_dim = self.top_k * FEATURES_PER_CANDIDATE + 1
        if DdqnSlrf._shared_agent is None:
            model_path = Path(__file__).resolve().parents[2] / "minimal_ddqn_model.pt"
            DdqnSlrf._shared_agent = DdqnSlrfAgent(
                state_dim=self.state_dim,
                action_dim=self.top_k,
                model_path=model_path,
            )
        self.agent = DdqnSlrf._shared_agent

    def _control_info_unavailable_for_hop(self, candidates, mask):
        valid_candidates = [candidate for candidate, enabled in zip(candidates, mask) if enabled]
        if not valid_candidates:
            return False
        unavailable = [
            is_control_info_unavailable(self.simulator, self.my_drone.identifier, candidate.identifier)
            for candidate in valid_candidates
        ]
        return any(unavailable)

    def _local_autonomous_next_hop(self, packet, candidates, mask):
        valid_candidates = [candidate for candidate, enabled in zip(candidates, mask) if enabled]
        if not valid_candidates:
            return False, packet, False
        obstacles = getattr(self.simulator, "obstacles", [])
        best = max(
            valid_candidates,
            key=lambda drone: (
                1.2 * destination_progress(self.my_drone, drone, packet.dst_drone)
                + 0.25 * (0.0 if is_obstructed(self.my_drone.coords, drone.coords, obstacles) else 1.0)
                + 0.15 * self.simulator.metrics.get_link_success_rate(
                    self.my_drone.identifier,
                    drone.identifier,
                    default=0.6,
                )
                - 0.10 * min(euclidean_distance_3d(self.my_drone.coords, drone.coords) / 300.0, 1.0)
            ),
        )
        packet.next_hop_id = best.identifier
        return True, packet, False

    def next_hop_selection(self, packet):
        if self.my_drone.identifier not in packet.intermediate_drones:
            packet.intermediate_drones.append(self.my_drone.identifier)

        state, candidates, mask = build_ddqn_state(
            self.simulator,
            self.my_drone,
            packet,
            top_k=self.top_k,
        )
        if not any(mask):
            return False, packet, False

        for candidate, enabled in zip(candidates, mask):
            if enabled and candidate.identifier == packet.dst_drone.identifier:
                packet.next_hop_id = candidate.identifier
                return True, packet, False

        if self._control_info_unavailable_for_hop(candidates, mask):
            return self._local_autonomous_next_hop(packet, candidates, mask)

        safe_mask = build_safety_mask(
            self.simulator,
            self.my_drone,
            candidates,
            mask,
            packet.dst_drone,
        )

        action = self.agent.select_action(state, safe_mask) if self.agent.loaded else None
        if action is not None and candidates[action] is not None:
            packet.next_hop_id = candidates[action].identifier
            return True, packet, False

        valid_candidates = [candidate for candidate, enabled in zip(candidates, safe_mask) if enabled]
        best = max(
            valid_candidates,
            key=lambda drone: compute_slrf(self.simulator, self.my_drone, drone, packet.dst_drone),
        )
        packet.next_hop_id = best.identifier
        return True, packet, False
