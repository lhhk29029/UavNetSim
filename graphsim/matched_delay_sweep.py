"""Matched (fair) delay across the traffic-load axis.

For each load point, every method faces the IDENTICAL packet stream (independent
traffic RNG); we report each method's mean delay over the packets delivered by
ALL methods (the common set), removing the survivorship confound that inflates
the raw-delay panel. Also reports PDR. Output: long CSV (load,method,pdr,matched_delay).
"""
import statistics as st

import torch

from graphsim.env import GraphEnv
from graphsim.drl import PolicyNet, DrlRouter
from graphsim.baselines import GPSRRouter, OLSRRouter, AODVRouter

SEEDS = list(range(7001, 7011))
LOAD_POINTS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
PG2B = 0.08
BASE = dict(sim_time=150.0, break_loss_prob=0.35, independent_traffic=True)
ORDER = ["ddqn", "gpsr", "olsr", "aodv"]


def _policy(path):
    p = PolicyNet(); p.load_state_dict(torch.load(path, map_location="cpu")); p.eval(); return p


def main():
    net = _policy("graphsim/ddqn_policy_latency.pt")
    makers = {
        "ddqn": lambda: DrlRouter(net, training=False),
        "gpsr": lambda: GPSRRouter(),
        "olsr": lambda: OLSRRouter(),
        "aodv": lambda: AODVRouter(),
    }
    rows = []
    for rate in LOAD_POINTS:
        pdr = {m: [] for m in ORDER}
        matched = {m: [] for m in ORDER}
        for s in SEEDS:
            deliv = {}
            for m in ORDER:
                env = GraphEnv(60, seed=s, packet_rate=rate, topo_kwargs={"ge_p_g2b": PG2B}, **BASE)
                env.run(makers[m]())
                deliv[m] = env.delivered_delay
                pdr[m].append(100.0 * env.delivered / env.generated)
            common = set.intersection(*[set(deliv[m]) for m in ORDER])
            if common:
                for m in ORDER:
                    matched[m].append(st.mean(deliv[m][pid] for pid in common))
        res = {m: (st.mean(pdr[m]), st.mean(matched[m])) for m in ORDER}
        rows.append((rate, res))
        print("load=%.2f -> %s" % (rate, {m: (round(res[m][0], 1), round(res[m][1], 2)) for m in ORDER}), flush=True)
    with open("graphsim/_matched_sweep.csv", "w", encoding="utf-8") as f:
        f.write("load,method,pdr,matched_delay\n")
        for rate, res in rows:
            for m in ORDER:
                f.write("%.3f,%s,%.3f,%.4f\n" % (rate, m, res[m][0], res[m][1]))
    print("wrote graphsim/_matched_sweep.csv")


if __name__ == "__main__":
    main()
