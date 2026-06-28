"""PDR-vs-delay trade-off (Pareto) data — direction 1.

Evaluates all methods plus BOTH DRL operating points (PDR-max and latency-aware)
at a representative load, so a PDR-vs-delay scatter shows the tunable frontier:
the two DRL points reach a higher-PDR region unreachable by the baselines, and
the reward weight slides between them.
"""
import statistics as st

import torch

from graphsim.env import GraphEnv
from graphsim.drl import PolicyNet, DrlRouter
from graphsim.baselines import GPSRRouter, OLSRRouter, AODVRouter, QRoutingRouter

RATE = 0.4
PG2B = 0.08
SEEDS = list(range(7001, 7011))
BASE = dict(sim_time=150.0, break_loss_prob=0.35)
Q_WARMUP = 3


def _policy(path):
    p = PolicyNet()
    p.load_state_dict(torch.load(path, map_location="cpu"))
    p.eval()
    return p


def _env(s):
    return GraphEnv(60, seed=s, packet_rate=RATE, topo_kwargs={"ge_p_g2b": PG2B}, **BASE)


def evalr(maker, q=False):
    pdrs, delays = [], []
    for s in SEEDS:
        r = maker()
        if q:
            for _ in range(Q_WARMUP):
                _env(s).run(r)
        m = _env(s).run(r)
        pdrs.append(m["pdr"]); delays.append(m["delay"])
    return st.mean(pdrs), st.mean(delays)


def main():
    pmax = _policy("graphsim/ddqn_policy.pt")
    plat = _policy("graphsim/ddqn_policy_latency.pt")
    rows = [
        ("DDQN(PDR优先)", *evalr(lambda: DrlRouter(pmax, training=False))),
        ("DDQN(时延感知)", *evalr(lambda: DrlRouter(plat, training=False))),
        ("GPSR", *evalr(lambda: GPSRRouter())),
        ("OLSR", *evalr(lambda: OLSRRouter())),
        ("AODV", *evalr(lambda: AODVRouter())),
        ("Q-Routing", *evalr(lambda: QRoutingRouter(rng_seed=7001), q=True)),
    ]
    with open("graphsim/_pareto.csv", "w", encoding="utf-8") as f:
        f.write("method,pdr,delay\n")
        for name, pdr, delay in rows:
            f.write("%s,%.3f,%.3f\n" % (name, pdr, delay))
            print("%-15s pdr=%.1f delay=%.2f" % (name, pdr, delay), flush=True)
    print("wrote graphsim/_pareto.csv")


if __name__ == "__main__":
    main()
