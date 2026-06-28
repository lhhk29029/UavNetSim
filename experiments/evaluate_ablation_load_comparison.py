import os
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from experiments.result_exporter import export_summary
from experiments.run_baseline_once import run_once
from utils import config


METHOD_LABELS = {
    "slrf_greedy": "SLRF-Greedy",
    "ddqn_noslrf": "DDQN-无SLRF特征",
    "ddqn_slrf_nogate": "DDQN-SLRF-无门控",
    "ddqn_slrf": "DDQN-SLRF",
}


def run_ablation_load_comparison(
        seeds=(2025, 2026, 2027, 2028, 2029),
        load_factors=(0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0),
        protocols=("slrf_greedy", "ddqn_noslrf", "ddqn_slrf_nogate", "ddqn_slrf"),
        sim_time=1.2 * 1e6):
    previous_flags = (
        config.BUILDING_OBSTACLE_DENSITY,
        config.ENABLE_HOTSPOT_TRAFFIC,
        config.HOTSPOT_TRAFFIC_PROBABILITY,
        config.ENABLE_DYNAMIC_OBSTRUCTION,
        config.DYNAMIC_OBSTRUCTION_LINK_PROBABILITY,
        config.ENABLE_DSDV_STALE_TABLE,
        config.ENABLE_CONTROL_OVERHEAD_LIMIT,
        config.TRAFFIC_LOAD_FACTOR,
        config.CONTROL_INFO_UNAVAILABLE_RATIO,
    )
    rows = []
    try:
        config.BUILDING_OBSTACLE_DENSITY = "high"
        config.ENABLE_HOTSPOT_TRAFFIC = True
        config.HOTSPOT_TRAFFIC_PROBABILITY = 0.8
        config.ENABLE_DYNAMIC_OBSTRUCTION = True
        config.DYNAMIC_OBSTRUCTION_LINK_PROBABILITY = 0.30
        config.ENABLE_DSDV_STALE_TABLE = True
        config.ENABLE_CONTROL_OVERHEAD_LIMIT = True
        config.CONTROL_INFO_UNAVAILABLE_RATIO = 0.0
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
                    row["scenario"] = "ablation_load_high_obstruction"
                    row["method_label"] = METHOD_LABELS[protocol]
                    row["traffic_load_factor"] = load_factor
                    row["obstruction_density"] = config.BUILDING_OBSTACLE_DENSITY
                    row["dynamic_obstruction_probability"] = config.DYNAMIC_OBSTRUCTION_LINK_PROBABILITY
                    rows.append(row)
                    print(
                        "load={load:.2f} seed={seed} protocol={protocol} "
                        "pdr={pdr:.2f} ack_timeout={ack} link_sr={link_sr:.3f}".format(
                            load=load_factor,
                            seed=seed,
                            protocol=protocol,
                            pdr=row["pdr"],
                            ack=row["ack_timeout_num"],
                            link_sr=row["link_success_rate"],
                        )
                    )
    finally:
        (
            config.BUILDING_OBSTACLE_DENSITY,
            config.ENABLE_HOTSPOT_TRAFFIC,
            config.HOTSPOT_TRAFFIC_PROBABILITY,
            config.ENABLE_DYNAMIC_OBSTRUCTION,
            config.DYNAMIC_OBSTRUCTION_LINK_PROBABILITY,
            config.ENABLE_DSDV_STALE_TABLE,
            config.ENABLE_CONTROL_OVERHEAD_LIMIT,
            config.TRAFFIC_LOAD_FACTOR,
            config.CONTROL_INFO_UNAVAILABLE_RATIO,
        ) = previous_flags
    return rows


def summarize_by_load_and_protocol(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["traffic_load_factor"], row["routing_protocol"])].append(row)

    summary = []
    for (load_factor, protocol), group in sorted(grouped.items()):
        count = len(group)
        link_attempts = sum(row["link_attempts"] for row in group)
        link_failures = sum(row["link_failures"] for row in group)
        summary.append({
            "traffic_load_factor": load_factor,
            "routing_protocol": protocol,
            "method_label": METHOD_LABELS[protocol],
            "scenario": group[0]["scenario"],
            "runs": count,
            "pdr": sum(row["pdr"] for row in group) / count,
            "e2e_delay_ms": sum(row["e2e_delay_ms"] for row in group) / count,
            "ack_timeout_rate": link_failures / max(link_attempts, 1) * 100,
            "ack_timeout_num": sum(row["ack_timeout_num"] for row in group) / count,
            "link_success_rate": sum(row["link_success_rate"] for row in group) / count,
            "avg_queue_length": sum(row["avg_queue_length"] for row in group) / count,
            "max_queue_length": max(row["max_queue_length"] for row in group),
            "link_attempts": link_attempts / count,
            "link_failures": link_failures / count,
        })
    return summary


if __name__ == "__main__":
    rows = run_ablation_load_comparison()
    export_summary("ablation_load_raw.csv", rows)
    summary_rows = summarize_by_load_and_protocol(rows)
    export_summary("ablation_load_summary.csv", summary_rows)
    print("\nSummary")
    for row in summary_rows:
        print(row)
