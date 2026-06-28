"""Train the DRL router by REINFORCE and evaluate it against the heuristics.

Episodes are drawn from a spread of load/obstruction regimes so the policy must
learn a state-dependent (adaptive) weighting rather than a single fixed rule --
the argument for learning over hand-tuned heuristics. Periodically evaluates
(argmax, no exploration) against greedy and foresight_greedy on fixed seeds.
"""
import argparse
import random
import statistics as st

import numpy as np
import torch
import torch.nn as nn

from graphsim.env import GraphEnv
from graphsim.drl import PolicyNet, DrlRouter
from graphsim.routers import GreedyRouter, ForesightGreedyRouter, GreedyInRangeRouter

N = 60
BASE = dict(sim_time=120.0, break_loss_prob=0.35)
# wide coverage so the parameter-sweep figures stay in-distribution
TRAIN_RATES = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
TRAIN_PG2B = [0.03, 0.05, 0.08, 0.12, 0.18, 0.25]
EVAL_REGIMES = [(0.4, 0.05), (0.5, 0.15)]
EVAL_SEEDS = [9001, 9002, 9003]
# dense convergence logging (for a real learning-curve shape, not interpolation)
CONV_REGIME = (0.4, 0.08)
CONV_EVERY = 5
CONV_SEEDS = [9001, 9002, 9003]


def env_for(rate, pg2b, seed, sim_time=None):
    kw = dict(BASE)
    if sim_time:
        kw["sim_time"] = sim_time
    return GraphEnv(N, seed=seed, packet_rate=rate,
                    topo_kwargs={"ge_p_g2b": pg2b}, **kw)


def run_episode(router, rate, pg2b, seed, train=True):
    env = env_for(rate, pg2b, seed)
    env.hook = router if train else None
    m = env.run(router)
    if train:
        router.flush_pending()
    return m


def update(policy, opt, buffer, entropy_coef=0.01):
    if not buffer:
        return 0.0
    feats = torch.tensor(np.stack([b[0] for b in buffer]))           # B,K,F
    mask = torch.tensor(np.stack([b[1] for b in buffer]))            # B,K
    actions = torch.tensor([b[2] for b in buffer], dtype=torch.long)  # B
    returns = torch.tensor([b[3] for b in buffer], dtype=torch.float32)
    adv = returns - returns.mean()
    if returns.std() > 1e-6:
        adv = adv / (returns.std() + 1e-6)

    scores = policy(feats) + mask                                    # B,K
    logp_all = torch.log_softmax(scores, dim=1)
    logp = logp_all.gather(1, actions.unsqueeze(1)).squeeze(1)
    p = torch.softmax(scores, dim=1)
    entropy = -(p * logp_all).sum(1).mean()
    loss = -(logp * adv).mean() - entropy_coef * entropy
    opt.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
    opt.step()
    return float(loss.item())


def evaluate(policy):
    out = {}
    drl = DrlRouter(policy, training=False)
    heur = {"greedy": GreedyRouter(), "foresight": ForesightGreedyRouter(),
            "inrange": GreedyInRangeRouter()}
    for (rate, pg2b) in EVAL_REGIMES:
        row = {}
        for name, r in {"drl": drl, **heur}.items():
            vals = [run_episode(r, rate, pg2b, s, train=False)["pdr"] for s in EVAL_SEEDS]
            row[name] = st.mean(vals)
        out[(rate, pg2b)] = row
    return out


def fmt_eval(ev):
    lines = []
    for (rate, pg2b), row in ev.items():
        lines.append("  regime(%.1f,%.2f): drl=%.1f greedy=%.1f foresight=%.1f inrange=%.1f"
                     " | drl-greedy=%+.1f drl-foresight=%+.1f" % (
                         rate, pg2b, row["drl"], row["greedy"], row["foresight"],
                         row["inrange"], row["drl"] - row["greedy"],
                         row["drl"] - row["foresight"]))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=400)
    ap.add_argument("--eval-every", type=int, default=40)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hop-cost", type=float, default=0.05)
    ap.add_argument("--w-queue", type=float, default=0.0)
    ap.add_argument("--out", default="graphsim/drl_policy.pt")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    policy = PolicyNet()
    opt = torch.optim.Adam(policy.parameters(), lr=args.lr)
    router = DrlRouter(policy, training=True)
    router.hop_cost = args.hop_cost      # latency-aware reward knobs
    router.w_queue = args.w_queue
    print(f"reward: hop_cost={router.hop_cost} w_queue={router.w_queue}", flush=True)

    # baseline references on the convergence regime (constant lines)
    cr, cp = CONV_REGIME
    drl_eval = DrlRouter(policy, training=False)
    conv = []   # (ep, drl_pdr) sampled densely
    log = []
    for ep in range(1, args.episodes + 1):
        rate = random.choice(TRAIN_RATES)
        pg2b = random.choice(TRAIN_PG2B)
        seed = random.randint(1, 10_000_000)
        router.buffer.clear()
        router.traj.clear()
        m = run_episode(router, rate, pg2b, seed, train=True)
        loss = update(policy, opt, router.buffer)
        if ep == 1 or ep % CONV_EVERY == 0:
            pdr = st.mean([run_episode(drl_eval, cr, cp, s, train=False)["pdr"]
                           for s in CONV_SEEDS])
            conv.append((ep, pdr))
        if ep % args.eval_every == 0 or ep == 1:
            ev = evaluate(policy)
            line = f"[ep {ep:4d}] train_pdr={m['pdr']:.1f} loss={loss:.3f}\n" + fmt_eval(ev)
            print(line, flush=True)
            log.append(line)

    torch.save(policy.state_dict(), args.out)
    print("saved ->", args.out)

    g_pdr = st.mean([run_episode(GreedyRouter(), cr, cp, s, train=False)["pdr"] for s in CONV_SEEDS])
    f_pdr = st.mean([run_episode(ForesightGreedyRouter(), cr, cp, s, train=False)["pdr"] for s in CONV_SEEDS])
    with open("graphsim/_convergence.csv", "w", encoding="utf-8") as f:
        f.write("ep,drl_pdr\n")
        for ep, p in conv:
            f.write(f"{ep},{p:.3f}\n")
        f.write(f"# greedy={g_pdr:.3f} foresight={f_pdr:.3f} regime={cr}/{cp}\n")
    with open("graphsim/_train_out.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(log) + f"\nsaved -> {args.out}\n")


if __name__ == "__main__":
    main()
