"""Control-aux unavailability experiment (dual-mode study).

Sweeps the control-plane unavailability ratio (0/10/20/30%) at a fixed regime and
compares:
  本文(双模式)   - dual-mode DDQN: global features when control is available,
                    local-only when not.
  本文-仅本地    - the same model forced to local-autonomous mode always.
  SDN-Dijkstra   - centralized shortest path; stale routes when control is lost.
  GPSR           - geographic, control-insensitive (reference).

Writes graphsim/_ctrlaux.csv (long: ratio,method,pdr,delay).
"""
import statistics as st

import torch

from graphsim.env import GraphEnv
from graphsim.drl import PolicyNet
from graphsim.ddqn import DDQNAgent
from graphsim.dualmode import candidate_features_dual, F_DUAL, GLOBAL_IDX
from graphsim.baselines import SDNDijkstraRouter, GPSRRouter

N = 60
RATE, PG2B = 0.4, 0.08
SEEDS = list(range(7001, 7011))
BASE = dict(sim_time=150.0, break_loss_prob=0.35)
RATIOS = [0.0, 0.1, 0.2, 0.3]
ORDER = ["dual", "local", "sdn_dijkstra", "gpsr"]


def _load():
    net = PolicyNet(f=F_DUAL)
    net.load_state_dict(torch.load("graphsim/dualmode_ddqn.pt", map_location="cpu"))
    net.eval()
    return net


def _env(seed, ctrl):
    return GraphEnv(N, seed=seed, packet_rate=RATE, topo_kwargs={"ge_p_g2b": PG2B},
                    ctrl_unavail_prob=ctrl, **BASE)


def main():
    net = _load()

    def dual():
        return DDQNAgent(net, net, training=False, eps=0.0,
                         feat_fn=candidate_features_dual, n_feat=F_DUAL, global_idx=GLOBAL_IDX)

    def local():
        a = dual(); a.force_local = True; return a

    makers = {"dual": dual, "local": local,
              "sdn_dijkstra": SDNDijkstraRouter, "gpsr": GPSRRouter}

    rows = []
    for ratio in RATIOS:
        res = {}
        for m in ORDER:
            pdrs, dels = [], []
            for s in SEEDS:
                row = _env(s, ratio).run(makers[m]())
                pdrs.append(row["pdr"]); dels.append(row["delay"])
            res[m] = (st.mean(pdrs), st.mean(dels))
        rows.append((ratio, res))
        print("ctrl_unavail=%.0f%% -> %s" % (ratio * 100,
              {m: round(res[m][0], 1) for m in ORDER}), flush=True)

    with open("graphsim/_ctrlaux.csv", "w", encoding="utf-8") as f:
        f.write("ratio,method,pdr,delay\n")
        for ratio, res in rows:
            for m in ORDER:
                f.write("%.2f,%s,%.3f,%.3f\n" % (ratio, m, res[m][0], res[m][1]))
    print("wrote graphsim/_ctrlaux.csv")


if __name__ == "__main__":
    main()
