"""Eval-only regeneration of the ablation table from already-trained variant
models (graphsim/drl_ablate_*.pt). Avoids re-training when only the summary
table / figure needs rebuilding."""
import statistics as st

import torch

from graphsim.drl import PolicyNet, DrlRouter
from graphsim.routers import GreedyRouter, ForesightGreedyRouter
from graphsim.ablation import VARIANTS, EVAL_REGIMES, EVAL_SEEDS, eval_policy, eval_heuristic


def main():
    results = {}
    for name, mask in VARIANTS.items():
        policy = PolicyNet()
        policy.load_state_dict(torch.load(f"graphsim/drl_ablate_{name}.pt", map_location="cpu"))
        policy.eval()
        results[name] = eval_policy(policy, mask)
        print("evaluated", name, flush=True)
    results["greedy"] = eval_heuristic(GreedyRouter())
    results["foresight"] = eval_heuristic(ForesightGreedyRouter())

    cols = EVAL_REGIMES
    header = "variant      | " + "  ".join("(%.1f,%.2f)" % c for c in cols) + " |  mean   vs_greedy"
    lines = [f"FEATURE ABLATION  (250 eps, {len(EVAL_SEEDS)} held-out seeds)", header,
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
