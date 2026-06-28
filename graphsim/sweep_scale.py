"""Multi-metric network-scale sweep: PDR / delay / queue vs number of UAVs
(constant node density; map grows with sqrt(N)). The DRL policy is trained only
at N=60, so this also tests scale generalisation.

Methods: 本文DRL / GPSR / DSDV / Q-Routing.
"""
from graphsim.sweep_common import load_policy, eval_methods, write_long, ORDER

SEEDS = list(range(7001, 7009))          # 8 held-out seeds
N_POINTS = [20, 40, 60, 80, 100, 120]
FIXED_RATE = 0.4
FIXED_PG2B = 0.08


def main():
    policy = load_policy()
    rows = []
    for n in N_POINTS:
        res = eval_methods(policy, n, FIXED_RATE, FIXED_PG2B, SEEDS)
        rows.append((n, res))
        print("N=%3d -> %s" % (n, {k: round(res[k]["pdr"], 1) for k in ORDER}), flush=True)
    write_long("graphsim/_sweep_scale.csv", "n", rows)


if __name__ == "__main__":
    main()
