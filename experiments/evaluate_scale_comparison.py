import os
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from experiments.result_exporter import export_summary
from experiments.run_baseline_once import run_once
from utils import config


def apply_network_size(number_of_drones):
    if number_of_drones < 2:
        raise ValueError("number_of_drones must be at least 2")
    config.NUMBER_OF_DRONES = int(number_of_drones)
    config.MAX_TTL = config.NUMBER_OF_DRONES + 1


def run_scale_comparison(
        seeds=(2025, 2026, 2027),
        network_sizes=(20, 30, 40, 50),
        protocols=("dsdv", "distance_greedy", "slrf_greedy", "ddqn_slrf"),
        density="medium",
        traffic_load_factor=1.25,
        sim_time=1.5 * 1e6):
    previous_flags = (
        config.NUMBER_OF_DRONES,
        config.MAX_TTL,
        config.BUILDING_OBSTACLE_DENSITY,
        config.ENABLE_HOTSPOT_TRAFFIC,
        config.ENABLE_DYNAMIC_OBSTRUCTION,
        config.ENABLE_DSDV_STALE_TABLE,
        config.ENABLE_CONTROL_OVERHEAD_LIMIT,
        config.TRAFFIC_LOAD_FACTOR,
    )
    rows = []
    try:
        config.BUILDING_OBSTACLE_DENSITY = density
        config.TRAFFIC_LOAD_FACTOR = traffic_load_factor
        config.ENABLE_HOTSPOT_TRAFFIC = True
        config.ENABLE_DYNAMIC_OBSTRUCTION = True
        config.ENABLE_DSDV_STALE_TABLE = True
        config.ENABLE_CONTROL_OVERHEAD_LIMIT = True
        for network_size in network_sizes:
            apply_network_size(network_size)
            for seed in seeds:
                for protocol in protocols:
                    row = run_once(
                        seed=seed,
                        routing_protocol=protocol,
                        urban=True,
                        sim_time=sim_time,
                    )
                    row["network_size"] = network_size
                    row["traffic_load_factor"] = traffic_load_factor
                    row["obstruction_density"] = density
                    row["scenario"] = "scale_dynamic_hotspot_stale_control_budget"
                    rows.append(row)
                    print(
                        "n={n} seed={seed} protocol={protocol} "
                        "pdr={pdr:.2f} e2e_ms={e2e:.3f} hop={hop:.3f} ctrl_bits={ctrl:.1f} max_q={max_q}".format(
                            n=network_size,
                            seed=seed,
                            protocol=protocol,
                            pdr=row["pdr"],
                            e2e=row["e2e_delay_ms"],
                            hop=row["hop_count"],
                            ctrl=row["control_overhead_bits"],
                            max_q=row["max_queue_length"],
                        )
                    )
    finally:
        (
            config.NUMBER_OF_DRONES,
            config.MAX_TTL,
            config.BUILDING_OBSTACLE_DENSITY,
            config.ENABLE_HOTSPOT_TRAFFIC,
            config.ENABLE_DYNAMIC_OBSTRUCTION,
            config.ENABLE_DSDV_STALE_TABLE,
            config.ENABLE_CONTROL_OVERHEAD_LIMIT,
            config.TRAFFIC_LOAD_FACTOR,
        ) = previous_flags
    return rows


def summarize_by_size_and_protocol(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["network_size"], row["routing_protocol"])].append(row)

    summary = []
    for (network_size, protocol), group in sorted(grouped.items()):
        count = len(group)
        summary.append({
            "network_size": network_size,
            "routing_protocol": protocol,
            "scenario": group[0]["scenario"],
            "runs": count,
            "pdr": sum(row["pdr"] for row in group) / count,
            "e2e_delay_ms": sum(row["e2e_delay_ms"] for row in group) / count,
            "hop_count": sum(row["hop_count"] for row in group) / count,
            "control_overhead_bits": sum(row["control_overhead_bits"] for row in group) / count,
            "control_packets_per_delivered": sum(row["control_packets_per_delivered"] for row in group) / count,
            "avg_queue_length": sum(row["avg_queue_length"] for row in group) / count,
            "max_queue_length": max(row["max_queue_length"] for row in group),
            "ack_timeout_num": sum(row["ack_timeout_num"] for row in group) / count,
            "packet_drop_num": sum(row["packet_drop_num"] for row in group) / count,
            "link_success_rate": sum(row["link_success_rate"] for row in group) / count,
            "link_attempts": sum(row["link_attempts"] for row in group) / count,
            "link_failures": sum(row["link_failures"] for row in group) / count,
        })
    return summary


if __name__ == "__main__":
    rows = run_scale_comparison()
    export_summary("scale_comparison_raw.csv", rows)
    summary_rows = summarize_by_size_and_protocol(rows)
    export_summary("scale_comparison_summary.csv", summary_rows)
    print("\nSummary")
    for row in summary_rows:
        print(row)
