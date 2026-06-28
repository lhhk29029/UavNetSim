from routing.slrf.slrf import compute_oracle_slrf
from routing.slrf.slrf_greedy import SlrfGreedy


class OracleSlrf(SlrfGreedy):
    def next_hop_selection(self, packet):
        if self.my_drone.identifier not in packet.intermediate_drones:
            packet.intermediate_drones.append(self.my_drone.identifier)

        candidates = self._candidate_neighbors(packet)
        if not candidates:
            return False, packet, False

        for candidate in candidates:
            if candidate.identifier == packet.dst_drone.identifier:
                packet.next_hop_id = candidate.identifier
                return True, packet, False

        best = max(
            candidates,
            key=lambda drone: compute_oracle_slrf(
                self.simulator,
                self.my_drone,
                drone,
                packet.dst_drone,
            ),
        )
        packet.next_hop_id = best.identifier
        return True, packet, False
