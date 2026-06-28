"""Fair (matched) delay analysis — direction 2.

With an independent traffic RNG, every router faces the IDENTICAL packet stream
per seed. We then compare mean end-to-end delay over the set of packets that
ALL methods deliver (the intersection), removing the survivorship confound
(DRL's raw delay is inflated because it also delivers the hard, long-path
packets that baselines drop).

Reports, per method: overall PDR, raw mean delay (all delivered), and matched
mean delay (common packets only).
"""
import statistics as st

import torch

from graphsim.env import GraphEnv
from graphsim.drl import PolicyNet, DrlRouter
from graphsim.baselines import OLSRRouter, AODVRouter, GPSRRouter

RATE = 0.4
PG2B = 0.08
SEEDS = list(range(7001, 7011))
BASE = dict(sim_time=150.0, break_loss_prob=0.35, independent_traffic=True)


def _policy(path):
    p = PolicyNet()
    p.load_state_dict(torch.load(path, map_location="cpu"))
    p.eval()
    return p


def _env(seed):
    return GraphEnv(60, seed=seed, packet_rate=RATE, topo_kwargs={"ge_p_g2b": PG2B}, **BASE)


def main():
    pmax = _policy("graphsim/drl_policy.pt")
    plat = _policy("graphsim/drl_policy_latency.pt")
    makers = {
        "DRL(PDR-max)": lambda: DrlRouter(pmax, training=False),
        "DRL(时延感知)": lambda: DrlRouter(plat, training=False),
        "GPSR": lambda: GPSRRouter(),
        "OLSR": lambda: OLSRRouter(),
        "AODV": lambda: AODVRouter(),
    }
    names = list(makers)
    raw_delay = {m: [] for m in names}
    matched_delay = {m: [] for m in names}
    pdr = {m: [] for m in names}

    for s in SEEDS:
        deliv = {}
        for m in names:
            env = _env(s)
            env.run(makers[m]())
            deliv[m] = env.delivered_delay
            pdr[m].append(100.0 * env.delivered / env.generated)
            if env.delivered_delay:
                raw_delay[m].append(st.mean(env.delivered_delay.values()))
        common = set.intersection(*[set(deliv[m]) for m in names])
        if common:
            for m in names:
                matched_delay[m].append(st.mean(deliv[m][pid] for pid in common))

    lines = ["MATCHED (fair) DELAY  load=0.4 pg2b=0.08, 10 seeds, identical packet streams",
             "(matched = mean delay over the %s packets delivered by ALL methods)" % "≈common",
             "method          |  PDR   raw_delay(s)  matched_delay(s)",
             "-" * 58]
    for m in names:
        lines.append("%-15s | %5.1f   %8.2f      %8.2f" % (
            m, st.mean(pdr[m]), st.mean(raw_delay[m]), st.mean(matched_delay[m])))
    txt = "\n".join(lines)
    print(txt)
    with open("graphsim/_matched_delay_out.txt", "w", encoding="utf-8") as f:
        f.write(txt + "\n")


if __name__ == "__main__":
    main()
