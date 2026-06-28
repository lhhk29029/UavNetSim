"""DRL routing for the graph sim: a candidate-scoring policy trained by
REINFORCE.

Formulation: at each forwarding decision the agent observes a feature vector
for every up-link candidate neighbour, scores each with a shared MLP, and forms
a softmax policy over candidates (pointer-style -- naturally handles a variable
number of neighbours). It learns to trade off progress, link durability
(relative velocity / range margin), GE link-state history, and next-hop
congestion -- the same signals the hand heuristics use, but with a learned,
state-dependent weighting that adapts across load/obstruction regimes.

Credit assignment: each packet's decision trajectory gets discounted returns
from per-step shaped rewards (progress, hop cost) plus a terminal reward
(+delivery / -loss), delivered via the env's on_event hook.
"""
import math
import random

import numpy as np
import torch
import torch.nn as nn

F = 7          # features per candidate
KMAX = 10      # max candidates considered per decision


def candidate_features(node, dst, cand, topo, env):
    cr = topo.comm_range
    d_self = topo.distance(node, dst)
    d_cand = topo.distance(cand, dst)
    progress = (d_self - d_cand) / cr if d_self > 0 else 0.0
    margin = (cr - topo.distance(node, cand)) / cr           # 1 close, 0 edge
    rvel = topo.radial_velocity(node, cand) / max(1e-6, topo.speed_cap)
    fragile = 1.0 if topo.link_fragile(node, cand) else 0.0
    hist = topo.link_state_history(node, cand)
    ge_bad = (sum(hist[-3:]) / 3.0) if hist else 0.0
    cong = len(env.queues[cand]) / env.max_queue
    is_dst = 1.0 if cand == dst else 0.0
    return [progress, margin, rvel, fragile, ge_bad, cong, is_dst]


class PolicyNet(nn.Module):
    def __init__(self, f=F, h=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(f, h), nn.ReLU(),
            nn.Linear(h, h), nn.ReLU(),
            nn.Linear(h, 1),
        )

    def forward(self, x):               # x: (..., f) -> (...,) score
        return self.net(x).squeeze(-1)


class DrlRouter:
    """Routes via the policy AND (when training) records trajectories + assigns
    credit through env.on_event. Use training=False for evaluation (argmax)."""
    name = "drl"

    # reward shaping
    w_prog = 1.0
    hop_cost = 0.05      # per-hop penalty (raise to discourage long detours)
    w_queue = 0.0        # penalty on chosen next-hop queue occupancy (cuts delay)
    r_deliver = 2.0
    r_fail = 1.0
    gamma = 0.95

    # feature index names (for ablation): see candidate_features()
    FEATURE_NAMES = ["progress", "margin", "rvel", "fragile", "ge_bad", "cong", "is_dst"]

    def __init__(self, policy, training=True, device="cpu", explore=True,
                 feat_mask=None):
        self.policy = policy
        self.training = training
        self.explore = explore
        self.device = device
        # feat_mask: length-F 0/1 vector; zeroed features are hidden from the
        # policy (ablation). None = all features visible.
        self.feat_mask = feat_mask
        self.traj = {}          # pid -> list of (feat_list, action_idx, r_imm)
        self.buffer = []        # finalized (feat_padded, mask, action_idx, G)

    # ---- routing --------------------------------------------------------
    def select(self, node, pkt, topo, env):
        cands = env.adj[node]
        if not cands:
            return None
        if len(cands) > KMAX:
            d = pkt.dst
            cands = sorted(cands, key=lambda c: topo.distance(c, d))[:KMAX]
        feats = [candidate_features(node, pkt.dst, c, topo, env) for c in cands]
        if self.feat_mask is not None:
            fm = self.feat_mask
            feats = [[v * m for v, m in zip(fv, fm)] for fv in feats]
        x = torch.tensor(feats, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            scores = self.policy(x)
            probs = torch.softmax(scores, dim=0)
        if self.training and self.explore:
            a = int(torch.multinomial(probs, 1).item())
        else:
            a = int(torch.argmax(probs).item())
        chosen = cands[a]

        if self.training:
            d_self = topo.distance(node, pkt.dst)
            d_cand = topo.distance(chosen, pkt.dst)
            prog = (d_self - d_cand) / topo.comm_range if d_self > 0 else 0.0
            cong = len(env.queues[chosen]) / env.max_queue   # next-hop occupancy
            r_imm = self.w_prog * prog - self.hop_cost - self.w_queue * cong
            self.traj.setdefault(pkt.pid, []).append((feats, a, r_imm))
        return chosen

    # ---- credit assignment ---------------------------------------------
    def on_event(self, pid, kind):
        decs = self.traj.pop(pid, None)
        if not decs:
            return
        terminal = self.r_deliver if kind == "deliver" else -self.r_fail
        rewards = [r for (_, _, r) in decs]
        rewards[-1] += terminal
        # discounted returns
        G, returns = 0.0, [0.0] * len(rewards)
        for t in range(len(rewards) - 1, -1, -1):
            G = rewards[t] + self.gamma * G
            returns[t] = G
        for (feats, a, _), Gt in zip(decs, returns):
            mat = np.zeros((KMAX, F), dtype=np.float32)
            mask = np.full((KMAX,), -1e9, dtype=np.float32)
            for j, fv in enumerate(feats):
                mat[j] = fv
                mask[j] = 0.0
            self.buffer.append((mat, mask, a, Gt))

    def flush_pending(self):
        # any packets still in flight at episode end: treat as mild failure
        for pid in list(self.traj.keys()):
            self.on_event(pid, "timeout")
