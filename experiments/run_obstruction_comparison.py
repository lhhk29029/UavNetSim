import os
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from experiments.result_exporter import export_summary
from experiments.run_baseline_once import run_once
from utils import config


def run_obstruction_comparison(
        seeds=(2025, 2026, 2027),
        densities=("low", "medium", "high"),
        protocols=("dsdv", "distance_greedy", "slrf_greedy"),
        sim_time=1.0 * 1e6):
    original_density = config.BUILDING_OBSTACLE_DENSITY
    rows = []
    try:
        for density in densities:
            config.BUILDING_OBSTACLE_DENSITY = density
            for seed in seeds:
                for protocol in protocols:
                    row = run_once(
                        seed=seed,
                        routing_protocol=protocol,
                        urban=True,
                        sim_time=sim_time,
                    )
                    row["obstruction_density"] = density
                    rows.append(row)
                    print(
                        "density={density} seed={seed} protocol={protocol} "
                        "pdr={pdr:.2f} e2e_ms={e2e:.3f} ack_timeout={ack}".format(
                            density=density,
                            seed=seed,
                            protocol=protocol,
                            pdr=row["pdr"],
                            e2e=row["e2e_delay_ms"],
                            ack=row["ack_timeout_num"],
                        )
                    )
    finally:
        config.BUILDING_OBSTACLE_DENSITY = original_density
    return rows


def summarize_by_density_and_protocol(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["obstruction_density"], row["routing_protocol"])].append(row)

    summary = []
    for (density, protocol), group in sorted(grouped.items()):
        count = len(group)
        summary.append({
            "obstruction_density": density,
            "routing_protocol": protocol,
            "runs": count,
            "pdr": sum(row["pdr"] for row in group) / count,
            "e2e_delay_ms": sum(row["e2e_delay_ms"] for row in group) / count,
            "hop_count": sum(row["hop_count"] for row in group) / count,
            "mac_delay_ms": sum(row["mac_delay_ms"] for row in group) / count,
            "avg_queue_length": sum(row["avg_queue_length"] for row in group) / count,
            "max_queue_length": max(row["max_queue_length"] for row in group),
            "control_packet_num": sum(row["control_packet_num"] for row in group) / count,
            "control_overhead_bits": sum(row["control_overhead_bits"] for row in group) / count,
            "control_packets_per_delivered": sum(row["control_packets_per_delivered"] for row in group) / count,
            "control_bits_per_delivered": sum(row["control_bits_per_delivered"] for row in group) / count,
            "ack_timeout_num": sum(row["ack_timeout_num"] for row in group) / count,
            "packet_drop_num": sum(row["packet_drop_num"] for row in group) / count,
            "link_success_rate": sum(row["link_success_rate"] for row in group) / count,
            "link_attempts": sum(row["link_attempts"] for row in group) / count,
            "link_failures": sum(row["link_failures"] for row in group) / count,
        })
    return summary


if __name__ == "__main__":
    rows = run_obstruction_comparison()
    export_summary("obstruction_comparison_raw.csv", rows)
    summary_rows = summarize_by_density_and_protocol(rows)
    export_summary("obstruction_comparison_summary.csv", summary_rows)
    print("\nSummary")
    for row in summary_rows:
        print(row)
