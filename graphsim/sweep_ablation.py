"""Ablation as a function of traffic load (for a line-chart ablation figure).

Sweeps composite traffic load and evaluates, per load point:
  完整特征(本文)        - drl_ablate_full.pt   (all features)
  去相对速度            - drl_ablate_no_velocity.pt (rvel+fragile zeroed)
  本文·无学习(固定权重) - ForesightGreedyRouter (same signals, hand-tuned weights)
  GPSR(参照)            - GPSRRouter

Shows across load that (a) removing relative-velocity collapses DRL to GPSR and
(b) learning beats fixed weights everywhere.
"""
import statistics as st

import torch

from graphsim.env import GraphEnv
from graphsim.drl import PolicyNet, DrlRouter
from graphsim.routers import ForesightGreedyRouter
from graphsim.baselines import GPSRRouter
from graphsim.ablation import VARIANTS

N = 60
BASE = dict(sim_time=150.0, break_loss_prob=0.35)
SEEDS = list(range(7001, 7011))
LOAD_POINTS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
FIXED_PG2B = 0.08
ORDER = ["full", "no_velocity", "nolearn", "gpsr"]


def _model(name):
    p = PolicyNet()
    p.load_state_dict(torch.load(f"graphsim/drl_ablate_{name}.pt", map_location="cpu"))
    p.eval()
    return p


def _env(seed, rate):
    return GraphEnv(N, seed=seed, packet_rate=rate,
                    topo_kwargs={"ge_p_g2b": FIXED_PG2B}, **BASE)


def main():
    full = DrlRouter(_model("full"), training=False, feat_mask=VARIANTS["full"])
    novel = DrlRouter(_model("no_velocity"), training=False, feat_mask=VARIANTS["no_velocity"])
    makers = {
        "full": lambda: full,
        "no_velocity": lambda: novel,
        "nolearn": ForesightGreedyRouter,
        "gpsr": GPSRRouter,
    }
    rows = []
    for rate in LOAD_POINTS:
        res = {}
        for key in ORDER:
            mk = makers[key]
            res[key] = st.mean([_env(s, rate).run(mk())["pdr"] for s in SEEDS])
        rows.append((rate, res))
        print("load=%.2f -> %s" % (rate, {k: round(res[k], 1) for k in ORDER}), flush=True)
    with open("graphsim/_sweep_ablation.csv", "w", encoding="utf-8") as f:
        f.write("load," + ",".join(ORDER) + "\n")
        for rate, res in rows:
            f.write("%.3f," % rate + ",".join("%.3f" % res[k] for k in ORDER) + "\n")
    print("wrote graphsim/_sweep_ablation.csv")


if __name__ == "__main__":
    main()
