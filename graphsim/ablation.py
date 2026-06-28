"""Feature ablation: which signal makes the DRL win?

Trains the DRL policy with different feature subsets *zeroed out* (identical RNG
across variants, so any difference is the features, not luck), then evaluates
each on held-out seeds. The headline: removing the relative-velocity / link-
durability features (rvel, fragile) should collapse the DRL back toward greedy,
proving that prediction-of-link-breakage is the winning signal.

Feature indices: 0 progress | 1 margin | 2 rvel | 3 fragile | 4 ge_bad | 5 cong | 6 is_dst
"""
import random
import statistics as st

import numpy as np
import torch

from graphsim.drl import PolicyNet, DrlRouter, F
from graphsim.routers import GreedyRouter, ForesightGreedyRouter
from graphsim.train_drl import env_for, run_episode, update, TRAIN_RATES, TRAIN_PG2B

EPISODES = 250
LR = 3e-4
SEED = 0
EVAL_REGIMES = [(0.3, 0.05), (0.4, 0.05), (0.5, 0.05)]
EVAL_SEEDS = list(range(7001, 7011))     # 10 held-out seeds

VARIANTS = {
    "full":        [1, 1, 1, 1, 1, 1, 1],
    "no_velocity": [1, 1, 0, 0, 1, 1, 1],   # remove rvel + fragile  <-- key
    "no_ge":       [1, 1, 1, 1, 0, 1, 1],   # remove GE history
    "no_cong":     [1, 1, 1, 1, 1, 0, 1],   # remove congestion
    "only_core":   [1, 0, 0, 0, 0, 0, 1],   # progress + is_dst only (~greedy)
}


def train_variant(mask):
    random.seed(SEED)            # identical episode stream across variants
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    policy = PolicyNet()
    opt = torch.optim.Adam(policy.parameters(), lr=LR)
    router = DrlRouter(policy, training=True, feat_mask=mask)
    for _ in range(EPISODES):
        rate = random.choice(TRAIN_RATES)
        pg2b = random.choice(TRAIN_PG2B)
        seed = random.randint(1, 10_000_000)
        router.buffer.clear(); router.traj.clear()
        run_episode(router, rate, pg2b, seed, train=True)
        update(policy, opt, router.buffer)
    return policy


def eval_policy(policy, mask):
    r = DrlRouter(policy, training=False, feat_mask=mask)
    per_regime = {}
    for (rate, pg2b) in EVAL_REGIMES:
        vals = [run_episode(r, rate, pg2b, s, train=False)["pdr"] for s in EVAL_SEEDS]
        per_regime[(rate, pg2b)] = st.mean(vals)
    return per_regime


def eval_heuristic(router):
    per = {}
    for (rate, pg2b) in EVAL_REGIMES:
        vals = [run_episode(router, rate, pg2b, s, train=False)["pdr"] for s in EVAL_SEEDS]
        per[(rate, pg2b)] = st.mean(vals)
    return per


def main():
    results = {}
    for name, mask in VARIANTS.items():
        policy = train_variant(mask)
        results[name] = eval_policy(policy, mask)
        torch.save(policy.state_dict(), f"graphsim/drl_ablate_{name}.pt")
        print(f"trained+evaluated: {name}", flush=True)
    results["greedy"] = eval_heuristic(GreedyRouter())
    results["foresight"] = eval_heuristic(ForesightGreedyRouter())

    cols = EVAL_REGIMES
    header = "variant      | " + "  ".join("(%.1f,%.2f)" % c for c in cols) + " |  mean   vs_greedy"
    lines = [f"FEATURE ABLATION  ({EPISODES} eps, {len(EVAL_SEEDS)} held-out seeds)", header,
             "-" * len(header)]
    gmean = st.mean([results["greedy"][c] for c in cols])
    order = ["full", "no_ge", "no_cong", "no_velocity", "only_core", "foresight", "greedy"]
    for name in order:
        r = results[name]
        m = st.mean([r[c] for c in cols])
        lines.append("%-12s | " % name + "  ".join("%9.1f" % r[c] for c in cols)
                     + " | %5.1f   %+5.1f" % (m, m - gmean))
    txt = "\n".join(lines)
    print(txt)
    with open("graphsim/_ablation_out.txt", "w", encoding="utf-8") as f:
        f.write(txt + "\n")


if __name__ == "__main__":
    main()
