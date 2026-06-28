"""Multi-metric parameter sweeps over traffic load and obstruction probability.
Writes long-format CSVs (PDR / delay / hops / max & avg queue) for line charts.

Methods: 本文DRL / GPSR / DSDV / Q-Routing.
"""
from graphsim.sweep_common import load_policy, eval_methods, write_long, ORDER

SEEDS = list(range(7001, 7011))          # 10 held-out seeds
LOAD_POINTS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
LOAD_FIXED_PG2B = 0.08
OBS_POINTS = [0.03, 0.05, 0.08, 0.12, 0.18]   # realistic range (<=36% links blocked)
OBS_FIXED_RATE = 0.4


def sweep(policy, xs, kind):
    rows = []
    for x in xs:
        res = eval_methods(policy, 60, x, LOAD_FIXED_PG2B, SEEDS) if kind == "load" \
            else eval_methods(policy, 60, OBS_FIXED_RATE, x, SEEDS)
        rows.append((x, res))
        print("%s=%.2f -> %s" % (kind, x, {k: round(res[k]["pdr"], 1) for k in ORDER}), flush=True)
    return rows


def main():
    policy = load_policy()
    write_long("graphsim/_sweep_load.csv", "load", sweep(policy, LOAD_POINTS, "load"))
    write_long("graphsim/_sweep_obs.csv", "pg2b", sweep(policy, OBS_POINTS, "obs"))


if __name__ == "__main__":
    main()
