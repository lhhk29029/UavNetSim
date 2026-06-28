import numpy as np
from collections import defaultdict
from openpyxl import load_workbook
from utils import config


class Metrics:
    """
    Tools for statistics of network performance

    1. Packet Delivery Ratio (PDR): is the ratio of number of packets received at the destinations to the number
       of packets sent from the sources
    2. Average end-to-end (E2E) delay: is the time a packet takes to route from a source to its destination through
       the network. It is the time the data packet reaches the destination minus the time the data packet was generated
       in the source node
    3. Routing Load: is calculated as the ratio between the numbers of control Packets transmitted
       to the number of packets actually received. NRL can reflect the average number of control packets required to
       successfully transmit a data packet and reflect the efficiency of the routing protocol
    4. Throughput: it can be defined as a measure of how fast the data is sent from its source to its intended
       destination without loss. In our simulation, each time the destination receives a data packet, the throughput is
       calculated and finally averaged
    5. Hop count: used to record the number of router output ports through which the packet should pass.

    References:
        [1] Rani. N, Sharma. P, Sharma. P., "Performance Comparison of Various Routing Protocols in Different Mobility
            Models," in arXiv preprint arXiv:1209.5507, 2012.
        [2] Gulati M K, Kumar K. "Performance Comparison of Mobile Ad Hoc Network Routing Protocols," International
            Journal of Computer Networks & Communications. vol. 6, no. 2, pp. 127, 2014.

    Author: Zihao Zhou, eezihaozhou@gmail.com
    Created at: 2024/1/11
    Updated at: 2025/4/22
    """

    @staticmethod
    def _safe_mean(values, default=0.0):
        values = list(values)
        if not values:
            return default
        return float(np.mean(values))

    def __init__(self, simulator):
        self.simulator = simulator

        self.control_packet_num = 0
        self.control_packet_suppressed_num = 0
        self.control_packet_window_start = 0
        self.control_packet_window_count = 0

        self.datapacket_generated = set()  # all data packets generated
        self.datapacket_arrived = set()  # all data packets that arrives the destination
        self.datapacket_generated_num = 0

        self.delivery_time = []
        self.deliver_time_dict = defaultdict()

        self.throughput = []
        self.throughput_dict = defaultdict()

        self.hop_cnt = []
        self.hop_cnt_dict = defaultdict()

        self.mac_delay = []

        self.collision_num = 0

        self.queue_length_samples = []
        self.max_queue_length_observed = 0
        self.packet_drop_num = 0
        self.ack_timeout_num = 0
        self.link_break_num = 0
        self.link_quality = defaultdict(
            lambda: {"attempts": 0, "successes": 0, "failures": 0, "mac_delays": []}
        )

    def record_queue_length(self, queue_length):
        self.queue_length_samples.append(queue_length)
        self.max_queue_length_observed = max(self.max_queue_length_observed, queue_length)

    def try_record_control_packet(self):
        if not config.ENABLE_CONTROL_OVERHEAD_LIMIT:
            self.control_packet_num += 1
            return True

        now = self.simulator.env.now
        if now - self.control_packet_window_start >= config.CONTROL_PACKET_BUDGET_WINDOW:
            self.control_packet_window_start = now
            self.control_packet_window_count = 0

        if self.control_packet_window_count >= config.CONTROL_PACKET_BUDGET_PER_WINDOW:
            self.control_packet_suppressed_num += 1
            return False

        self.control_packet_window_count += 1
        self.control_packet_num += 1
        return True

    def record_link_attempt(self, src_id, dst_id):
        if dst_id is None:
            return
        self.link_quality[(src_id, dst_id)]["attempts"] += 1

    def record_link_success(self, src_id, dst_id, mac_delay_ms=None):
        if dst_id is None:
            return
        record = self.link_quality[(src_id, dst_id)]
        record["successes"] += 1
        if mac_delay_ms is not None:
            record["mac_delays"].append(mac_delay_ms)

    def record_link_failure(self, src_id, dst_id):
        if dst_id is None:
            return
        self.link_quality[(src_id, dst_id)]["failures"] += 1

    def get_link_success_rate(self, src_id, dst_id, default=0.6):
        record = self.link_quality.get((src_id, dst_id))
        if not record:
            return default
        total = record["successes"] + record["failures"]
        if total <= 0:
            return default
        return record["successes"] / total

    def calculate_metrics(self, received_packet):
        """Calculate the corresponding metrics when the destination receives a data packet successfully"""
        latency = self.simulator.env.now - received_packet.creation_time  # in us

        self.deliver_time_dict[received_packet.packet_id] = latency
        self.throughput_dict[received_packet.packet_id] = received_packet.packet_length / (latency / 1e6)
        self.hop_cnt_dict[received_packet.packet_id] = received_packet.get_current_ttl()
        self.datapacket_arrived.add(received_packet.packet_id)

    def print_metrics(self):
        # calculate the average end-to-end delay
        e2e_delay = self._safe_mean(self.deliver_time_dict.values()) / 1e3

        # calculate the packet delivery ratio
        generated = max(self.datapacket_generated_num, 1)
        arrived = len(self.datapacket_arrived)
        pdr = arrived / generated * 100  # in %

        # calculate the throughput
        throughput = self._safe_mean(self.throughput_dict.values()) / 1e3

        # calculate the hop count
        hop_cnt = self._safe_mean(self.hop_cnt_dict.values())

        # calculate the routing load
        rl = self.control_packet_num / arrived if arrived else 0

        # channel access delay
        average_mac_delay = self._safe_mean(self.mac_delay)

        # queue statistics
        average_queue_length = self._safe_mean(self.queue_length_samples)

        print('Totally send: ', self.datapacket_generated_num, ' data packets')
        print('Packet delivery ratio is: ', pdr, '%')
        print('Average end-to-end delay is: ', e2e_delay, 'ms')
        print('Routing load is: ', rl)
        print('Average throughput is: ', throughput, 'Kbps')
        print('Average hop count is: ', hop_cnt)
        print('Collision num is: ', self.collision_num)
        print('Average mac delay is: ', average_mac_delay, 'ms')
        print('Average queue length is: ', average_queue_length)
        print('Max queue length observed is: ', self.max_queue_length_observed)
        print('Packet drop num is: ', self.packet_drop_num)
        print('ACK timeout num is: ', self.ack_timeout_num)
        print('Link break num is: ', self.link_break_num)
