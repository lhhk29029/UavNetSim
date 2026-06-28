import os
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from experiments.result_exporter import export_summary
from experiments.run_baseline_once import run_once
from utils import config


def run_load_comparison(
        seeds=(2025, 2026, 2027),
        load_factors=(0.5, 0.75, 1.0, 1.25, 1.5, 2.0),
        protocols=("dsdv", "distance_greedy", "slrf_greedy", "ddqn_slrf"),
        density="medium",
        sim_time=1.5 * 1e6):
    previous_flags = (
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
        config.ENABLE_HOTSPOT_TRAFFIC = True
        config.ENABLE_DYNAMIC_OBSTRUCTION = True
        config.ENABLE_DSDV_STALE_TABLE = True
        config.ENABLE_CONTROL_OVERHEAD_LIMIT = True
        for load_factor in load_factors:
            config.TRAFFIC_LOAD_FACTOR = load_factor
            for seed in seeds:
                for protocol in protocols:
                    row = run_once(
                        seed=seed,
                        routing_protocol=protocol,
                        urban=True,
                        sim_time=sim_time,
                    )
                    row["traffic_load_factor"] = load_factor
                    row["packet_rate_per_uav"] = config.BASE_PACKET_RATE * load_factor
                    row["obstruction_density"] = density
                    row["scenario"] = "traffic_load_dynamic_hotspot_stale_control_budget"
                    rows.append(row)
                    print(
                        "load={load:.2f} seed={seed} protocol={protocol} "
                        "pdr={pdr:.2f} e2e_ms={e2e:.3f} hop_delay_ms={hop_delay:.3f} max_q={max_q}".format(
                            load=load_factor,
                            seed=seed,
                            protocol=protocol,
                            pdr=row["pdr"],
                            e2e=row["e2e_delay_ms"],
                            hop_delay=row["e2e_delay_ms"] / max(row["hop_count"], 1e-9),
                            max_q=row["max_queue_length"],
                        )
                    )
    finally:
        (
            config.BUILDING_OBSTACLE_DENSITY,
            config.ENABLE_HOTSPOT_TRAFFIC,
            config.ENABLE_DYNAMIC_OBSTRUCTION,
            config.ENABLE_DSDV_STALE_TABLE,
            config.ENABLE_CONTROL_OVERHEAD_LIMIT,
            config.TRAFFIC_LOAD_FACTOR,
        ) = previous_flags
    return rows


def summarize_by_load_and_protocol(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["traffic_load_factor"], row["routing_protocol"])].append(row)

    summary = []
    for (load_factor, protocol), group in sorted(grouped.items()):
        count = len(group)
        hop_delays = [row["e2e_delay_ms"] / max(row["hop_count"], 1e-9) for row in group]
        summary.append({
            "traffic_load_factor": load_factor,
            "packet_rate_per_uav": group[0]["packet_rate_per_uav"],
            "routing_protocol": protocol,
            "scenario": group[0]["scenario"],
            "runs": count,
            "pdr": sum(row["pdr"] for row in group) / count,
            "e2e_delay_ms": sum(row["e2e_delay_ms"] for row in group) / count,
            "avg_hop_delay_ms": sum(hop_delays) / count,
            "hop_count": sum(row["hop_count"] for row in group) / count,
            "mac_delay_ms": sum(row["mac_delay_ms"] for row in group) / count,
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
    rows = run_load_comparison()
    export_summary("load_comparison_raw.csv", rows)
    summary_rows = summarize_by_load_and_protocol(rows)
    export_summary("load_comparison_summary.csv", summary_rows)
    print("\nSummary")
    for row in summary_rows:
        print(row)
