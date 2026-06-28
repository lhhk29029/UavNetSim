import os
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from experiments.result_exporter import export_summary
from experiments.run_baseline_once import run_once
from utils import config


def run_dynamic_challenge_comparison(
        seeds=(2025, 2026, 2027),
        densities=("low", "medium", "high"),
        protocols=("dsdv", "distance_greedy", "slrf_greedy", "oracle_slrf"),
        sim_time=1.5 * 1e6):
    previous_flags = (
        config.BUILDING_OBSTACLE_DENSITY,
        config.ENABLE_HOTSPOT_TRAFFIC,
        config.ENABLE_DYNAMIC_OBSTRUCTION,
        config.ENABLE_DSDV_STALE_TABLE,
        config.ENABLE_CONTROL_OVERHEAD_LIMIT,
    )
    rows = []
    try:
        config.ENABLE_HOTSPOT_TRAFFIC = True
        config.ENABLE_DYNAMIC_OBSTRUCTION = True
        config.ENABLE_DSDV_STALE_TABLE = True
        config.ENABLE_CONTROL_OVERHEAD_LIMIT = True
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
                    row["scenario"] = "dynamic_hotspot_stale"
                    rows.append(row)
                    print(
                        "density={density} seed={seed} protocol={protocol} "
                        "pdr={pdr:.2f} e2e_ms={e2e:.3f} ack_timeout={ack} link_sr={link_sr:.3f}".format(
                            density=density,
                            seed=seed,
                            protocol=protocol,
                            pdr=row["pdr"],
                            e2e=row["e2e_delay_ms"],
                            ack=row["ack_timeout_num"],
                            link_sr=row["link_success_rate"],
                        )
                    )
    finally:
        (
            config.BUILDING_OBSTACLE_DENSITY,
            config.ENABLE_HOTSPOT_TRAFFIC,
            config.ENABLE_DYNAMIC_OBSTRUCTION,
            config.ENABLE_DSDV_STALE_TABLE,
            config.ENABLE_CONTROL_OVERHEAD_LIMIT,
        ) = previous_flags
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
            "scenario": group[0]["scenario"],
            "runs": count,
            "pdr": sum(row["pdr"] for row in group) / count,
            "e2e_delay_ms": sum(row["e2e_delay_ms"] for row in group) / count,
            "hop_count": sum(row["hop_count"] for row in group) / count,
            "mac_delay_ms": sum(row["mac_delay_ms"] for row in group) / count,
            "avg_queue_length": sum(row["avg_queue_length"] for row in group) / count,
            "max_queue_length": max(row["max_queue_length"] for row in group),
            "control_packet_num": sum(row["control_packet_num"] for row in group) / count,
            "control_packet_suppressed_num": sum(row["control_packet_suppressed_num"] for row in group) / count,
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
    rows = run_dynamic_challenge_comparison()
    export_summary("dynamic_challenge_raw.csv", rows)
    summary_rows = summarize_by_density_and_protocol(rows)
    export_summary("dynamic_challenge_summary.csv", summary_rows)
    print("\nSummary")
    for row in summary_rows:
        print(row)
