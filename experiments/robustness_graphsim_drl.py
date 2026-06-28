"""Robustness appendix: does the graphsim-trained DRL policy still help inside
the FULL-STACK UavNetSim simulator (CSMA/SINR/ACK), with no retraining?

Compares graphsim_drl vs slrf_greedy vs distance_greedy under the locked urban
config, paired by seed. Reports PDR / delay / link-success-rate, the paired
gap (DRL - slrf_greedy) with t-stat and Win/Tie/Loss.
"""
import os
import sys
import math
import statistics as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from experiments.run_baseline_once import run_once
from utils import config

SEEDS = [2025, 2026, 2027, 2028, 2029, 2030, 2031, 2032]
PROTOCOLS = ["graphsim_drl", "slrf_greedy", "distance_greedy"]
SIM_TIME = 1.5e6


def lock_urban():
    config.NUMBER_OF_DRONES = 20
    config.MAX_TTL = 21
    config.ENABLE_HOTSPOT_TRAFFIC = True
    config.ENABLE_DYNAMIC_OBSTRUCTION = True
    config.ENABLE_DSDV_STALE_TABLE = True
    config.ENABLE_CONTROL_OVERHEAD_LIMIT = True
    config.ENABLE_MULTI_CHANNEL_MAC = True
    config.BUILDING_OBSTACLE_DENSITY = "high"
    config.BASE_PACKET_RATE = 2.5
    config.COMMUNICATION_RANGE = 220
    config.DYNAMIC_OBSTRUCTION_LINK_PROBABILITY = 0.25
    config.DYNAMIC_OBSTRUCTION_P_B2G = 0.15


def paired(a, b):
    d = [x - y for x, y in zip(a, b)]
    mean = st.mean(d)
    sd = st.pstdev(d) if len(d) > 1 else 0.0
    t = mean / (sd / math.sqrt(len(d))) if sd > 1e-9 else float("inf")
    w = sum(1 for x in d if x > 0.5)
    l = sum(1 for x in d if x < -0.5)
    return mean, t, w, len(d) - w - l, l


def main():
    pdr = {p: [] for p in PROTOCOLS}
    delay = {p: [] for p in PROTOCOLS}
    lsr = {p: [] for p in PROTOCOLS}
    for p in PROTOCOLS:
        for s in SEEDS:
            lock_urban()
            row = run_once(seed=s, routing_protocol=p, urban=True, sim_time=SIM_TIME)
            pdr[p].append(row["pdr"])
            delay[p].append(row.get("e2e_delay_ms", 0.0))
            lsr[p].append(row["link_success_rate"])

    lines = [f"ROBUSTNESS: graphsim DRL policy in full-stack UavNetSim  ({len(SEEDS)} seeds, locked urban)",
             "protocol         |  PDR    e2e_delay_ms  link_sr",
             "-" * 56]
    for p in PROTOCOLS:
        lines.append("%-16s | %5.2f   %8.2f   %.3f" % (
            p, st.mean(pdr[p]), st.mean(delay[p]), st.mean(lsr[p])))
    lines.append("-" * 56)
    m, t, w, tie, l = paired(pdr["graphsim_drl"], pdr["slrf_greedy"])
    lines.append("DRL - slrf_greedy   PDR: %+.2f (t=%.2f, W/T/L=%d/%d/%d)" % (m, t, w, tie, l))
    m2, t2, w2, tie2, l2 = paired(pdr["graphsim_drl"], pdr["distance_greedy"])
    lines.append("DRL - distance_greedy PDR: %+.2f (t=%.2f, W/T/L=%d/%d/%d)" % (m2, t2, w2, tie2, l2))
    txt = "\n".join(lines)
    print(txt)
    with open("graphsim/_robustness_out.txt", "w", encoding="utf-8") as f:
        f.write(txt + "\n")


if __name__ == "__main__":
    main()
