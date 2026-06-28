"""Find the operating regime where routing intelligence has maximum leverage.

Sweeps load (packet_rate) x obstruction (GE p_g2b) at fixed scale, comparing:
  greedy_inrange  (link-blind reactive)
  greedy          (link-aware reactive, current state only)
  foresight_greedy(local: progress + GE-history stability + congestion)
  smart_oracle    (global congestion+reliability-aware Dijkstra -- the ceiling)

We want a regime where smart_oracle and foresight_greedy clearly beat plain
greedy (target gap > ~10 pts) while PDR stays in a healthy band (not collapsed).
That regime is where a DRL policy has room to win and is worth training.
"""
import statistics as st

from graphsim.env import GraphEnv
from graphsim.routers import (GreedyRouter, GreedyInRangeRouter,
                              ForesightGreedyRouter, SmartOracleRouter)

N = 60
SEEDS = [2025, 2026, 2027]
RATES = [0.3, 0.5, 0.8]
P_G2B = [0.05, 0.15, 0.30]
ROUTERS = [GreedyInRangeRouter(), GreedyRouter(),
           ForesightGreedyRouter(), SmartOracleRouter()]


def one(router, rate, pg2b, seed):
    env = GraphEnv(N, seed=seed, sim_time=150.0, packet_rate=rate,
                   topo_kwargs={"ge_p_g2b": pg2b})
    return env.run(router)["pdr"]


def main():
    lines = [f"regime sweep @ n={N}, 3 seeds, sim=150s",
             "rate  pg2b | inrange greedy foresight oracle | fore-greedy oracle-greedy", ""]
    best = None
    for rate in RATES:
        for pg2b in P_G2B:
            pdr = {}
            for r in ROUTERS:
                vals = [one(r, rate, pg2b, s) for s in SEEDS]
                pdr[r.name] = st.mean(vals)
            fg = pdr["foresight_greedy"] - pdr["greedy"]
            og = pdr["smart_oracle"] - pdr["greedy"]
            lines.append("%.1f   %.2f | %6.1f %6.1f %8.1f %6.1f | %+8.1f %+9.1f" % (
                rate, pg2b, pdr["greedy_inrange"], pdr["greedy"],
                pdr["foresight_greedy"], pdr["smart_oracle"], fg, og))
            score = max(fg, og)
            if best is None or score > best[0]:
                best = (score, rate, pg2b, dict(pdr))
    lines.append("")
    lines.append("best leverage: rate=%.1f pg2b=%.2f  max_gap=%+.1f  pdr=%s" % (
        best[1], best[2], best[0], {k: round(v, 1) for k, v in best[3].items()}))
    txt = "\n".join(lines)
    print(txt)
    with open("graphsim/_regime_out.txt", "w", encoding="utf-8") as f:
        f.write(txt + "\n")


if __name__ == "__main__":
    main()
