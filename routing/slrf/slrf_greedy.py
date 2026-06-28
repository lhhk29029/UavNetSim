import copy
from simulator.log import logger
from entities.packet import DataPacket, AckPacket
from routing.slrf.slrf import compute_slrf, destination_progress
from utils import config
from utils.util_function import euclidean_distance_3d


class SlrfGreedy:
    def __init__(self, simulator, my_drone):
        self.simulator = simulator
        self.my_drone = my_drone

    def _candidate_neighbors(self, packet=None):
        candidates = []
        visited = set(getattr(packet, "intermediate_drones", [])) if packet is not None else set()
        for drone in self.simulator.drones:
            if drone.identifier == self.my_drone.identifier:
                continue
            if drone.identifier in visited and drone.identifier != getattr(packet.dst_drone, "identifier", None):
                continue
            distance = euclidean_distance_3d(self.my_drone.coords, drone.coords)
            if distance <= config.COMMUNICATION_RANGE:
                candidates.append(drone)
        return candidates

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

        progressive_candidates = [
            candidate for candidate in candidates
            if destination_progress(self.my_drone, candidate, packet.dst_drone) > 0
        ]
        if progressive_candidates:
            candidates = progressive_candidates

        best = max(
            candidates,
            key=lambda drone: compute_slrf(self.simulator, self.my_drone, drone, packet.dst_drone),
        )
        packet.next_hop_id = best.identifier
        return True, packet, False

    def packet_reception(self, packet, src_drone_id):
        if isinstance(packet, DataPacket):
            packet_copy = copy.copy(packet)
            if packet_copy.dst_drone.identifier == self.my_drone.identifier:
                if packet_copy.packet_id not in self.simulator.metrics.datapacket_arrived:
                    self.simulator.metrics.calculate_metrics(packet_copy)

                    logger.info('At time: %s (us) ---- Data packet: %s is received by destination UAV: %s',
                                self.simulator.env.now, packet_copy.packet_id, self.my_drone.identifier)

                yield self.simulator.env.process(self._send_ack(packet_copy, src_drone_id))
            else:
                if self.my_drone.transmitting_queue.qsize() < self.my_drone.max_queue_size:
                    logger.info('At time: %s (us) ---- Data packet: %s is received by next hop UAV: %s',
                                self.simulator.env.now, packet_copy.packet_id, self.my_drone.identifier)

                    self.my_drone.transmitting_queue.put(packet_copy)
                    yield self.simulator.env.process(self._send_ack(packet_copy, src_drone_id))
                else:
                    self.simulator.metrics.packet_drop_num += 1

        elif isinstance(packet, AckPacket):
            data_packet_acked = packet.ack_packet
            mac_delay_ms = None

            if data_packet_acked.first_attempt_time is not None:
                mac_delay_ms = (self.simulator.env.now - data_packet_acked.first_attempt_time) / 1e3
                self.simulator.metrics.mac_delay.append(mac_delay_ms)

            self.simulator.metrics.record_link_success(
                self.my_drone.identifier,
                src_drone_id,
                mac_delay_ms,
            )

            self.my_drone.remove_from_queue(data_packet_acked)

            key = ''.join(['wait_ack', str(self.my_drone.identifier), '_', str(data_packet_acked.packet_id)])
            wait_finish = self.my_drone.mac_protocol.wait_ack_process_finish
            wait_process = self.my_drone.mac_protocol.wait_ack_process_dict

            if key in wait_finish and key in wait_process:
                if wait_finish[key] == 0 and not wait_process[key].triggered:
                    logger.info('At time: %s (us) ---- wait_ack process (id: %s) of UAV: %s is interrupted by UAV: %s',
                                self.simulator.env.now, key, self.my_drone.identifier, src_drone_id)

                    wait_finish[key] = 1
                    wait_process[key].interrupt()

    def _send_ack(self, packet, src_drone_id):
        config.GL_ID_ACK_PACKET += 1
        src_drone = self.simulator.drones[src_drone_id]
        ack_packet = AckPacket(src_drone=self.my_drone,
                               dst_drone=src_drone,
                               ack_packet_id=config.GL_ID_ACK_PACKET,
                               ack_packet_length=config.ACK_PACKET_LENGTH,
                               ack_packet=packet,
                               simulator=self.simulator,
                               channel_id=packet.channel_id)

        yield self.simulator.env.timeout(config.SIFS_DURATION)

        if not self.my_drone.sleep:
            ack_packet.increase_ttl()
            self.my_drone.mac_protocol.phy.unicast(ack_packet, src_drone_id)
            yield self.simulator.env.timeout(ack_packet.packet_length / config.BIT_RATE * 1e6)
            self.simulator.drones[src_drone_id].receive()

    def check_waiting_list(self):
        while True:
            yield self.simulator.env.timeout(0.6 * 1e6)

    def penalize(self, packet):
        pass
