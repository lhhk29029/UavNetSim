import csv

from utils import config


def summarize_metrics(simulator):
    metrics = simulator.metrics
    arrived = len(metrics.datapacket_arrived)
    generated = max(metrics.datapacket_generated_num, 1)
    mean = metrics._safe_mean
    link_attempts = sum(record["attempts"] for record in metrics.link_quality.values())
    link_successes = sum(record["successes"] for record in metrics.link_quality.values())
    link_failures = sum(record["failures"] for record in metrics.link_quality.values())
    observed_links = sum(
        1 for record in metrics.link_quality.values()
        if record["successes"] + record["failures"] > 0
    )
    link_success_rate = (
        link_successes / (link_successes + link_failures)
        if link_successes + link_failures > 0 else 0
    )
    control_overhead_bits = metrics.control_packet_num * config.HELLO_PACKET_LENGTH
    control_packets_per_delivered = metrics.control_packet_num / arrived if arrived else 0
    control_bits_per_delivered = control_overhead_bits / arrived if arrived else 0
    return {
        "generated": metrics.datapacket_generated_num,
        "arrived": arrived,
        "pdr": arrived / generated * 100,
        "e2e_delay_ms": mean(metrics.deliver_time_dict.values()) / 1e3,
        "throughput_kbps": mean(metrics.throughput_dict.values()) / 1e3,
        "hop_count": mean(metrics.hop_cnt_dict.values()),
        "mac_delay_ms": mean(metrics.mac_delay),
        "avg_queue_length": mean(metrics.queue_length_samples),
        "max_queue_length": metrics.max_queue_length_observed,
        "collision_num": metrics.collision_num,
        "control_packet_num": metrics.control_packet_num,
        "control_packet_suppressed_num": metrics.control_packet_suppressed_num,
        "control_overhead_bits": control_overhead_bits,
        "control_packets_per_delivered": control_packets_per_delivered,
        "control_bits_per_delivered": control_bits_per_delivered,
        "ack_timeout_num": metrics.ack_timeout_num,
        "packet_drop_num": metrics.packet_drop_num,
        "link_break_num": metrics.link_break_num,
        "link_attempts": link_attempts,
        "link_successes": link_successes,
        "link_failures": link_failures,
        "observed_links": observed_links,
        "link_success_rate": link_success_rate,
    }


def export_summary(path, rows):
    rows = list(rows)
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
