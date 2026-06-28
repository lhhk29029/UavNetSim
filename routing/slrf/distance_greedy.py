from routing.slrf.slrf_greedy import SlrfGreedy
from utils.util_function import euclidean_distance_3d


class DistanceGreedy(SlrfGreedy):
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

        best = min(
            candidates,
            key=lambda drone: euclidean_distance_3d(drone.coords, packet.dst_drone.coords),
        )
        packet.next_hop_id = best.identifier
        return True, packet, False
