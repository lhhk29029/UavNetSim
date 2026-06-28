"""Shared multi-metric evaluation for the parameter sweeps.

Each method is evaluated over held-out seeds and we record several metrics
(not just PDR): PDR, average end-to-end delay, mean hops, max & average queue
length. Sweeps write a long-format CSV consumed by make_figures.
"""
import statistics as st

import torch

from graphsim.env import GraphEnv
from graphsim.drl import PolicyNet, DrlRouter
from graphsim.baselines import GPSRRouter, OLSRRouter, AODVRouter, QRoutingRouter

BASE = dict(sim_time=150.0, break_loss_prob=0.35)
METRICS = ["pdr", "delay", "hops", "max_queue", "avg_queue"]
ORDER = ["drl", "gpsr", "olsr", "aodv", "qrouting"]
Q_WARMUP = 3


def load_policy(path="graphsim/ddqn_policy_latency.pt"):   # main = balanced (latency-aware) DDQN; eval = argmax Q
    p = PolicyNet()
    p.load_state_dict(torch.load(path, map_location="cpu"))
    p.eval()
    return p


def _env(n, seed, rate, pg2b):
    return GraphEnv(n, seed=seed, packet_rate=rate,
                    topo_kwargs={"ge_p_g2b": pg2b}, **BASE)


def eval_methods(policy, n, rate, pg2b, seeds):
    """Return {method: {metric: mean}} for all four methods."""
    def agg(maker, q=False):
        runs = []
        for s in seeds:
            r = maker(s)
            if q:
                for _ in range(Q_WARMUP):
                    _env(n, s, rate, pg2b).run(r)
            runs.append(_env(n, s, rate, pg2b).run(r))
        return {m: st.mean([x[m] for x in runs]) for m in METRICS}

    return {
        "drl": agg(lambda s: DrlRouter(policy, training=False)),
        "gpsr": agg(lambda s: GPSRRouter()),
        "olsr": agg(lambda s: OLSRRouter()),
        "aodv": agg(lambda s: AODVRouter()),
        "qrouting": agg(lambda s: QRoutingRouter(rng_seed=s), q=True),
    }


def write_long(path, xname, rows):
    """rows: list of (x, res) with res[method][metric]."""
    with open(path, "w", encoding="utf-8") as f:
        f.write(xname + ",method," + ",".join(METRICS) + "\n")
        for x, res in rows:
            for m in ORDER:
                f.write("%s,%s," % (x, m) + ",".join("%.4f" % res[m][k] for k in METRICS) + "\n")
    print("wrote", path)
