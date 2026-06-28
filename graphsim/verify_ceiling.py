"""Ceiling check: is there enough routing room in the graph sim for a DRL
policy to beat greedy? Compares the global-shortest oracle, greedy (GE-aware),
and greedy-in-range (GE-blind) on PDR/delay across seeds and scales.

Decision rule: if oracle - greedy PDR gap is consistently > ~10 points, the
environment is routing-dominant enough to be worth training a DRL on.
"""
import statistics as st

from graphsim.env import GraphEnv
from graphsim.routers import GreedyRouter, GlobalShortestRouter, GreedyInRangeRouter

SEEDS = [2025, 2026, 2027]
SCALES = [20, 50, 100]
ROUTERS = [GlobalShortestRouter(), GreedyRouter(), GreedyInRangeRouter()]


def run_grid():
    lines = ["graphsim ceiling: oracle vs greedy vs greedy_inrange",
             "(packet_rate=0.6/node/s, service=4, deadline=20s, hotspot=0.6)",
             ""]
    for n in SCALES:
        lines.append(f"=== n={n} ===")
        agg = {r.name: {"pdr": [], "delay": [], "hops": [], "stuck": []} for r in ROUTERS}
        for r in ROUTERS:
            for s in SEEDS:
                env = GraphEnv(n, seed=s, sim_time=200.0)
                m = env.run(r)
                agg[r.name]["pdr"].append(m["pdr"])
                agg[r.name]["delay"].append(m["delay"])
                agg[r.name]["hops"].append(m["hops"])
                agg[r.name]["stuck"].append(m["stuck_events"])
        for r in ROUTERS:
            a = agg[r.name]
            lines.append("  %-16s PDR=%5.1f  delay=%5.2fs  hops=%4.2f  stuck=%d" % (
                r.name, st.mean(a["pdr"]), st.mean(a["delay"]),
                st.mean(a["hops"]), int(st.mean(a["stuck"]))))
        gap = st.mean(agg["global_shortest"]["pdr"]) - st.mean(agg["greedy"]["pdr"])
        gap2 = st.mean(agg["global_shortest"]["pdr"]) - st.mean(agg["greedy_inrange"]["pdr"])
        lines.append("  -> oracle-greedy gap = %+.1f pts ; oracle-greedy_inrange = %+.1f pts" % (gap, gap2))
        lines.append("")
    txt = "\n".join(lines)
    print(txt)
    with open("graphsim/_ceiling_out.txt", "w", encoding="utf-8") as f:
        f.write(txt + "\n")


if __name__ == "__main__":
    run_grid()
