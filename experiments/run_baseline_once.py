import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import simpy

from experiments.result_exporter import export_summary, summarize_metrics
from simulator.simulator import Simulator
from utils import config


def run_once(seed=2025, routing_protocol="dsdv", urban=False, sim_time=5 * 1e6):
    previous_runtime_flags = (
        config.ROUTING_PROTOCOL,
        config.ENABLE_URBAN_SCENARIO,
        config.ENABLE_STATIC_PLOTS,
        config.ENABLE_PROGRESS_PRINT,
        config.ENABLE_INIT_PRINT,
        config.ENABLE_FINAL_METRICS_PRINT,
        config.ENABLE_HOTSPOT_TRAFFIC,
        config.ENABLE_DYNAMIC_OBSTRUCTION,
        config.ENABLE_DSDV_STALE_TABLE,
        config.ENABLE_CONTROL_OVERHEAD_LIMIT,
        config.TRAFFIC_LOAD_FACTOR,
        config.CONTROL_INFO_UNAVAILABLE_RATIO,
    )
    config.ROUTING_PROTOCOL = routing_protocol
    config.ENABLE_URBAN_SCENARIO = urban
    config.ENABLE_STATIC_PLOTS = False
    config.ENABLE_PROGRESS_PRINT = False
    config.ENABLE_INIT_PRINT = False
    config.ENABLE_FINAL_METRICS_PRINT = False
    try:
        env = simpy.Environment()
        channel_states = {i: simpy.Resource(env, capacity=1) for i in range(config.NUMBER_OF_DRONES)}
        sim = Simulator(
            seed=seed,
            env=env,
            channel_states=channel_states,
            n_drones=config.NUMBER_OF_DRONES,
            total_simulation_time=sim_time,
        )
        env.run(until=sim_time)
        row = summarize_metrics(sim)
        row["seed"] = seed
        row["routing_protocol"] = routing_protocol
        row["urban"] = urban
        return row
    finally:
        (
            config.ROUTING_PROTOCOL,
            config.ENABLE_URBAN_SCENARIO,
            config.ENABLE_STATIC_PLOTS,
            config.ENABLE_PROGRESS_PRINT,
            config.ENABLE_INIT_PRINT,
            config.ENABLE_FINAL_METRICS_PRINT,
            config.ENABLE_HOTSPOT_TRAFFIC,
            config.ENABLE_DYNAMIC_OBSTRUCTION,
            config.ENABLE_DSDV_STALE_TABLE,
            config.ENABLE_CONTROL_OVERHEAD_LIMIT,
            config.TRAFFIC_LOAD_FACTOR,
            config.CONTROL_INFO_UNAVAILABLE_RATIO,
        ) = previous_runtime_flags


if __name__ == "__main__":
    smoke_sim_time = 0.5 * 1e6
    rows = [
        run_once(seed=2025, routing_protocol="dsdv", urban=False, sim_time=smoke_sim_time),
        run_once(seed=2025, routing_protocol="slrf_greedy", urban=True, sim_time=smoke_sim_time),
    ]
    export_summary("baseline_smoke_results.csv", rows)
    for row in rows:
        print(row)
