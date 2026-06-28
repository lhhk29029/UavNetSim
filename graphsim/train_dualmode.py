"""Train the dual-mode DDQN router with control-aux dropout.

During training a fraction of decisions are made without control assistance
(global features zeroed), so the single network learns to route in BOTH the
global-assisted and local-autonomous modes. Saved as graphsim/dualmode_ddqn.pt.
"""
import argparse
import random
import statistics as st

import numpy as np
import torch

from graphsim.env import GraphEnv
from graphsim.drl import PolicyNet
from graphsim.ddqn import DDQNAgent
from graphsim.dualmode import candidate_features_dual, F_DUAL, GLOBAL_IDX
from graphsim.baselines import SDNDijkstraRouter, GPSRRouter

N = 60
BASE = dict(sim_time=120.0, break_loss_prob=0.35)
TRAIN_RATES = [0.3, 0.4, 0.5, 0.6]
TRAIN_PG2B = [0.05, 0.08, 0.12, 0.18]
TRAIN_CTRL_UNAVAIL = [0.0, 0.1, 0.2, 0.3]      # sample control-aux dropout while training
EVAL_SEEDS = [9001, 9002, 9003]


def env_for(rate, pg2b, seed, ctrl=0.0):
    return GraphEnv(N, seed=seed, packet_rate=rate, topo_kwargs={"ge_p_g2b": pg2b},
                    ctrl_unavail_prob=ctrl, **BASE)


def make_agent(online, target, training=True, eps=0.0):
    return DDQNAgent(online, target, training=training, eps=eps,
                     feat_fn=candidate_features_dual, n_feat=F_DUAL, global_idx=GLOBAL_IDX)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--updates", type=int, default=30)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="graphsim/dualmode_ddqn.pt")
    args = ap.parse_args()
    random.seed(args.seed); torch.manual_seed(args.seed); np.random.seed(args.seed)

    online, target = PolicyNet(f=F_DUAL), PolicyNet(f=F_DUAL)
    target.load_state_dict(online.state_dict())
    opt = torch.optim.Adam(online.parameters(), lr=args.lr)
    agent = make_agent(online, target, training=True, eps=0.3)

    eps0, eps1 = 0.3, 0.05
    for ep in range(1, args.episodes + 1):
        agent.eps = eps1 + (eps0 - eps1) * max(0.0, 1 - ep / (0.7 * args.episodes))
        rate = random.choice(TRAIN_RATES); pg2b = random.choice(TRAIN_PG2B)
        ctrl = random.choice(TRAIN_CTRL_UNAVAIL)
        seed = random.randint(1, 10_000_000)
        agent.training = True; agent.pending.clear()
        env = env_for(rate, pg2b, seed, ctrl); env.hook = agent
        env.run(agent); agent.flush_pending()
        loss = 0.0
        for _ in range(args.updates):
            loss = agent.train_step(opt, args.batch)
        if ep % 8 == 0:
            agent.sync_target()
        if ep % 50 == 0 or ep == 1:
            # quick eval: global mode (ctrl=0) and heavy-unavail (ctrl=0.3)
            ev = make_agent(online, target, training=False, eps=0.0)
            g0 = st.mean([env_for(0.4, 0.08, s, 0.0).run(ev)["pdr"] for s in EVAL_SEEDS])
            ev2 = make_agent(online, target, training=False, eps=0.0)
            g3 = st.mean([env_for(0.4, 0.08, s, 0.3).run(ev2)["pdr"] for s in EVAL_SEEDS])
            print("[ep %4d] eps=%.2f loss=%.3f | dual@0%%=%.1f dual@30%%=%.1f"
                  % (ep, agent.eps, loss, g0, g3), flush=True)

    torch.save(online.state_dict(), args.out)
    print("saved ->", args.out)


if __name__ == "__main__":
    main()
