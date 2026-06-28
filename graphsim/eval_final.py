"""Paper-grade paired evaluation of the trained DRL router vs named baselines
(GPSR, DSDV, Q-Routing). Reports per-method mean PDR and the paired (same-seed)
gap DRL-vs-baseline with paired-t statistic and Win/Tie/Loss.
"""
import math
import statistics as st

import torch

from graphsim.env import GraphEnv
from graphsim.drl import PolicyNet, DrlRouter
from graphsim.baselines import GPSRRouter, OLSRRouter, AODVRouter, QRoutingRouter

N = 60
BASE = dict(sim_time=150.0, break_loss_prob=0.35)
REGIMES = [(0.3, 0.05), (0.4, 0.05), (0.5, 0.05), (0.4, 0.12), (0.5, 0.12)]
SEEDS = list(range(7001, 7013))      # 12 held-out seeds
Q_WARMUP = 4


def _env(seed, rate, pg2b):
    return GraphEnv(N, seed=seed, packet_rate=rate,
                    topo_kwargs={"ge_p_g2b": pg2b}, **BASE)


def pdr_series(maker, rate, pg2b, q_routing=False):
    vals = []
    for s in SEEDS:
        if q_routing:
            r = maker(s)
            for _ in range(Q_WARMUP):
                _env(s, rate, pg2b).run(r)
        else:
            r = maker(s)
        vals.append(_env(s, rate, pg2b).run(r)["pdr"])
    return vals


def paired(a, b):
    d = [x - y for x, y in zip(a, b)]
    mean = st.mean(d)
    sd = st.pstdev(d) if len(d) > 1 else 0.0
    t = mean / (sd / math.sqrt(len(d))) if sd > 1e-9 else float("inf")
    w = sum(1 for x in d if x > 0.5)
    l = sum(1 for x in d if x < -0.5)
    return mean, t, w, len(d) - w - l, l


def main():
    policy = PolicyNet()
    policy.load_state_dict(torch.load("graphsim/ddqn_policy_latency.pt", map_location="cpu"))
    policy.eval()

    lines = [f"FINAL EVAL  n={N}, break_loss=0.35, sim=150s, {len(SEEDS)} held-out seeds",
             "regime      |  DRL  GPSR  OLSR  AODV  Q-Rt | DRL-GPSR (t,W/T/L) | DRL-OLSR (t) | DRL-AODV (t) | DRL-QRt (t)",
             "-" * 110]
    for (rate, pg2b) in REGIMES:
        drl = pdr_series(lambda s: DrlRouter(policy, training=False), rate, pg2b)
        gpsr = pdr_series(lambda s: GPSRRouter(), rate, pg2b)
        olsr = pdr_series(lambda s: OLSRRouter(), rate, pg2b)
        aodv = pdr_series(lambda s: AODVRouter(), rate, pg2b)
        qrt = pdr_series(lambda s: QRoutingRouter(rng_seed=s), rate, pg2b, q_routing=True)
        gm, gt, gw, gtie, gl = paired(drl, gpsr)
        om, ot, *_ = paired(drl, olsr)
        am, at, *_ = paired(drl, aodv)
        qm, qt, *_ = paired(drl, qrt)
        lines.append("(%.1f,%.2f) | %5.1f %5.1f %5.1f %5.1f %5.1f | %+5.1f (t=%4.1f,%d/%d/%d) | %+5.1f (t=%4.1f) | %+5.1f (t=%4.1f) | %+5.1f (t=%4.1f)" % (
            rate, pg2b, st.mean(drl), st.mean(gpsr), st.mean(olsr), st.mean(aodv), st.mean(qrt),
            gm, gt, gw, gtie, gl, om, ot, am, at, qm, qt))
    txt = "\n".join(lines)
    print(txt)
    with open("graphsim/_eval_final_out.txt", "w", encoding="utf-8") as f:
        f.write(txt + "\n")


if __name__ == "__main__":
    main()
