"""Dual-mode (global-assisted / local-autonomous) routing support.

The proposed router uses control-plane-provided global features when control
assistance is available, and falls back to local-only features when it is not.
We add one genuinely global feature (region load = mean queue of the candidate's
own neighbours, i.e. 2-hop / controller-provided) on top of the 7 local features;
obstruction history (ge_bad) is also treated as control-provided.

Global feature indices (zeroed in local-autonomous mode): 4 (ge_bad), 7 (region_load).
"""
from graphsim.drl import candidate_features

F_DUAL = 8
GLOBAL_IDX = [4, 7]   # ge_bad, region_load


def candidate_features_dual(node, dst, cand, topo, env):
    base = list(candidate_features(node, dst, cand, topo, env))   # 7 features
    nbrs = env.adj[cand]
    if nbrs:
        region = sum(len(env.queues[k]) for k in nbrs) / (len(nbrs) * env.max_queue)
    else:
        region = len(env.queues[cand]) / env.max_queue
    base.append(min(1.0, region))
    return base
