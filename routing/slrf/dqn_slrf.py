from pathlib import Path

from routing.slrf.ddqn_agent import DdqnSlrfAgent
from routing.slrf.ddqn_slrf import build_safety_mask
from routing.slrf.ddqn_state import DEFAULT_TOP_K, FEATURES_PER_CANDIDATE, build_ddqn_state
from routing.slrf.slrf import compute_slrf
from routing.slrf.slrf_greedy import SlrfGreedy


class DqnSlrf(SlrfGreedy):
    _shared_agent = None

    def __init__(self, simulator, my_drone):
        super().__init__(simulator, my_drone)
        self.top_k = DEFAULT_TOP_K
        self.state_dim = self.top_k * FEATURES_PER_CANDIDATE + 1
        if DqnSlrf._shared_agent is None:
            model_path = Path(__file__).resolve().parents[2] / "minimal_dqn_slrf_model.pt"
            DqnSlrf._shared_agent = DdqnSlrfAgent(
                state_dim=self.state_dim,
                action_dim=self.top_k,
                model_path=model_path,
            )
        self.agent = DqnSlrf._shared_agent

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
