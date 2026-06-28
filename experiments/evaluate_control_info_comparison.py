import os
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from experiments.result_exporter import export_summary
from experiments.run_baseline_once import run_once
from utils import config


PROTOCOL_LABELS = {
    "distance_greedy": "SDN-Dijkstra",
    "ddqn_noslrf": "Local-DDQN",
    "ddqn_slrf_nodual": "DDQN-SLRF-无双模式",
    "ddqn_slrf": "DDQN-SLRF",
}


def run_control_info_comparison(
        seeds=(2025, 2026, 2027),
        unavailable_ratios=(0.0, 0.1, 0.2, 0.3, 0.4),
        protocols=("distance_greedy", "ddqn_noslrf", "ddqn_slrf_nodual", "ddqn_slrf"),
        density="medium",
        traffic_load_factor=1.25,
        sim_time=1.0 * 1e6):
    previous_flags = (
        config.BUILDING_OBSTACLE_DENSITY,
        config.ENABLE_HOTSPOT_TRAFFIC,
        config.ENABLE_DYNAMIC_OBSTRUCTION,
        config.ENABLE_DSDV_STALE_TABLE,
        config.ENABLE_CONTROL_OVERHEAD_LIMIT,
        config.TRAFFIC_LOAD_FACTOR,
        config.CONTROL_INFO_UNAVAILABLE_RATIO,
    )
    rows = []
    try:
        config.BUILDING_OBSTACLE_DENSITY = density
        config.TRAFFIC_LOAD_FACTOR = traffic_load_factor
        config.ENABLE_HOTSPOT_TRAFFIC = True
        config.ENABLE_DYNAMIC_OBSTRUCTION = True
        config.ENABLE_DSDV_STALE_TABLE = True
        config.ENABLE_CONTROL_OVERHEAD_LIMIT = True
        for ratio in unavailable_ratios:
            config.CONTROL_INFO_UNAVAILABLE_RATIO = ratio
            for seed in seeds:
                for protocol in protocols:
                    row = run_once(
                        seed=seed,
                        routing_protocol=protocol,
                        urban=True,
                        sim_time=sim_time,
                    )
                    row["control_info_unavailable_ratio"] = ratio
                    row["method_label"] = PROTOCOL_LABELS.get(protocol, protocol)
                    row["traffic_load_factor"] = traffic_load_factor
                    row["obstruction_density"] = density
                    row["scenario"] = "control_info_unavailable_dynamic_hotspot"
                    rows.append(row)
                    print(
                        "ratio={ratio:.2f} seed={seed} protocol={protocol} "
                        "pdr={pdr:.2f} e2e_ms={e2e:.3f} max_q={max_q} drop={drop}".format(
                            ratio=ratio,
                            seed=seed,
                            protocol=protocol,
                            pdr=row["pdr"],
                            e2e=row["e2e_delay_ms"],
                            max_q=row["max_queue_length"],
                            drop=row["packet_drop_num"],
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
            config.CONTROL_INFO_UNAVAILABLE_RATIO,
        ) = previous_flags
    return rows


def summarize_by_ratio_and_protocol(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["control_info_unavailable_ratio"], row["routing_protocol"])].append(row)

    summary = []
    for (ratio, protocol), group in sorted(grouped.items()):
        count = len(group)
        generated = sum(row["generated"] for row in group)
        drops = sum(row["packet_drop_num"] for row in group)
        summary.append({
            "control_info_unavailable_ratio": ratio,
            "routing_protocol": protocol,
            "method_label": PROTOCOL_LABELS.get(protocol, protocol),
            "scenario": group[0]["scenario"],
            "runs": count,
            "pdr": sum(row["pdr"] for row in group) / count,
            "e2e_delay_ms": sum(row["e2e_delay_ms"] for row in group) / count,
            "avg_queue_length": sum(row["avg_queue_length"] for row in group) / count,
            "max_queue_length": max(row["max_queue_length"] for row in group),
            "packet_drop_num": sum(row["packet_drop_num"] for row in group) / count,
            "packet_drop_rate": drops / max(generated, 1) * 100,
            "ack_timeout_num": sum(row["ack_timeout_num"] for row in group) / count,
            "link_success_rate": sum(row["link_success_rate"] for row in group) / count,
            "link_attempts": sum(row["link_attempts"] for row in group) / count,
            "link_failures": sum(row["link_failures"] for row in group) / count,
        })
    return summary


if __name__ == "__main__":
    rows = run_control_info_comparison()
    export_summary("control_info_comparison_raw.csv", rows)
    summary_rows = summarize_by_ratio_and_protocol(rows)
    export_summary("control_info_comparison_summary.csv", summary_rows)
    print("\nSummary")
    for row in summary_rows:
        print(row)
