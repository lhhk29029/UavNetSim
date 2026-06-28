from pathlib import Path

import numpy as np

from routing.slrf.ddqn_agent import DdqnSlrfAgent
from routing.slrf.ddqn_state import DEFAULT_TOP_K, FEATURES_PER_CANDIDATE, build_ddqn_state
from routing.slrf.slrf import compute_slrf
from routing.slrf.slrf_greedy import SlrfGreedy


def neutralize_slrf_features(state, top_k=DEFAULT_TOP_K):
    transformed = np.asarray(state, dtype=np.float32).copy()
    for idx in range(top_k):
        base = idx * FEATURES_PER_CANDIDATE
        transformed[base + 2] = 1.0
        transformed[base + 3] = 1.0
        transformed[base + 4] = 0.0
        transformed[base + 5] = 0.6
    return transformed


class _DdqnAblationBase(SlrfGreedy):
    _shared_agents = {}
    model_filename = "minimal_ddqn_model.pt"
    neutralize_state = False

    def __init__(self, simulator, my_drone):
        super().__init__(simulator, my_drone)
        self.top_k = DEFAULT_TOP_K
        self.state_dim = self.top_k * FEATURES_PER_CANDIDATE + 1
        key = (self.__class__.__name__, self.model_filename)
        if key not in _DdqnAblationBase._shared_agents:
            model_path = Path(__file__).resolve().parents[2] / self.model_filename
            _DdqnAblationBase._shared_agents[key] = DdqnSlrfAgent(
                state_dim=self.state_dim,
                action_dim=self.top_k,
                model_path=model_path,
            )
        self.agent = _DdqnAblationBase._shared_agents[key]

    def _agent_state(self, state):
        if self.neutralize_state:
            return neutralize_slrf_features(state, top_k=self.top_k)
        return state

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

        action = self.agent.select_action(self._agent_state(state), mask) if self.agent.loaded else None
        if action is not None and candidates[action] is not None:
            packet.next_hop_id = candidates[action].identifier
            return True, packet, False

        valid_candidates = [candidate for candidate, enabled in zip(candidates, mask) if enabled]
        best = max(
            valid_candidates,
            key=lambda drone: compute_slrf(self.simulator, self.my_drone, drone, packet.dst_drone),
        )
        packet.next_hop_id = best.identifier
        return True, packet, False


class DdqnSlrfNoGate(_DdqnAblationBase):
    model_filename = "minimal_ddqn_model.pt"
    neutralize_state = False


class DdqnNoSlrf(_DdqnAblationBase):
    model_filename = "minimal_ddqn_plain_model.pt"
    neutralize_state = True


class DdqnSlrfNoDual(_DdqnAblationBase):
    model_filename = "minimal_ddqn_model.pt"
    neutralize_state = False
