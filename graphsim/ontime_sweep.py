"""On-time delivery ratio vs deadline — a combined reliability+timeliness metric.

on_time(D) = (# packets delivered within D seconds) / (# generated).
A method that delivers MORE packets (high PDR) tends to win for realistic
deadlines even if its average delay is higher; a fast-but-low-PDR baseline may
only win at very tight deadlines. Output: long CSV (deadline,method,ontime).
"""
import statistics as st

import torch

from graphsim.env import GraphEnv
from graphsim.drl import PolicyNet, DrlRouter
from graphsim.baselines import GPSRRouter, OLSRRouter, AODVRouter

RATE = 0.4
PG2B = 0.08
SEEDS = list(range(7001, 7011))
BASE = dict(sim_time=150.0, break_loss_prob=0.35)
DEADLINES = [2, 3, 4, 5, 6, 8, 10, 12, 15, 20]
ORDER = ["drl", "gpsr", "olsr", "aodv"]


def _policy(path):
    p = PolicyNet(); p.load_state_dict(torch.load(path, map_location="cpu")); p.eval(); return p


def main():
    plat = _policy("graphsim/drl_policy_latency.pt")
    makers = {
        "drl": lambda: DrlRouter(plat, training=False),
        "gpsr": lambda: GPSRRouter(),
        "olsr": lambda: OLSRRouter(),
        "aodv": lambda: AODVRouter(),
    }
    # per method: list over seeds of (generated, [delays])
    runs = {m: [] for m in ORDER}
    for m in ORDER:
        for s in SEEDS:
            env = GraphEnv(60, seed=s, packet_rate=RATE, topo_kwargs={"ge_p_g2b": PG2B}, **BASE)
            env.run(makers[m]())
            runs[m].append((env.generated, list(env.delivered_delay.values())))

    rows = []
    for D in DEADLINES:
        res = {}
        for m in ORDER:
            ratios = [100.0 * sum(1 for d in delays if d <= D) / gen for gen, delays in runs[m]]
            res[m] = st.mean(ratios)
        rows.append((D, res))
        print("D=%2ds -> %s" % (D, {m: round(res[m], 1) for m in ORDER}), flush=True)
    with open("graphsim/_ontime.csv", "w", encoding="utf-8") as f:
        f.write("deadline," + ",".join(ORDER) + "\n")
        for D, res in rows:
            f.write("%d," % D + ",".join("%.3f" % res[m] for m in ORDER) + "\n")
    print("wrote graphsim/_ontime.csv")


if __name__ == "__main__":
    main()
