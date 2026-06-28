"""Does the latency-aware reward keep the PDR lead while cutting delay?

Compares across traffic load:
  DRL(PDR-max)     - graphsim/drl_policy.pt          (original reward)
  DRL(时延感知)     - graphsim/drl_policy_latency.pt  (hop+queue penalised)
  DSDV             - strongest classical baseline (lowest delay)
on PDR / mean delay / mean hops, so we can read the PDR-vs-delay trade-off.
"""
import statistics as st

import torch

from graphsim.env import GraphEnv
from graphsim.drl import PolicyNet, DrlRouter
from graphsim.baselines import OLSRRouter

BASE = dict(sim_time=150.0, break_loss_prob=0.35)
SEEDS = list(range(7001, 7011))
LOAD_POINTS = [0.2, 0.4, 0.6, 0.8]
PG2B = 0.08


def _policy(path):
    p = PolicyNet()
    p.load_state_dict(torch.load(path, map_location="cpu"))
    p.eval()
    return p


def _env(s, rate):
    return GraphEnv(60, seed=s, packet_rate=rate, topo_kwargs={"ge_p_g2b": PG2B}, **BASE)


def evalr(maker, rate):
    runs = [_env(s, rate).run(maker()) for s in SEEDS]
    return (st.mean(r["pdr"] for r in runs),
            st.mean(r["delay"] for r in runs),
            st.mean(r["hops"] for r in runs))


def main():
    pmax = _policy("graphsim/drl_policy.pt")
    plat = _policy("graphsim/drl_policy_latency.pt")
    methods = {
        "DRL(PDR-max)": lambda: DrlRouter(pmax, training=False),
        "DRL(时延感知)": lambda: DrlRouter(plat, training=False),
        "OLSR": lambda: OLSRRouter(),
    }
    lines = ["LATENCY-AWARE vs PDR-MAX vs DSDV  (pg2b=0.08, 10 seeds)",
             "load | method          |  PDR   delay(s) hops"]
    for rate in LOAD_POINTS:
        for name, mk in methods.items():
            pdr, delay, hops = evalr(mk, rate)
            lines.append("%.1f  | %-15s | %5.1f  %6.2f  %5.2f" % (rate, name, pdr, delay, hops))
        lines.append("-" * 44)
    txt = "\n".join(lines)
    print(txt)
    with open("graphsim/_latency_compare_out.txt", "w", encoding="utf-8") as f:
        f.write(txt + "\n")


if __name__ == "__main__":
    main()
