"""Double Deep Q-Network (DDQN) routing for the graph sim.

Same candidate-scoring formulation as the policy-gradient version, but learned by
DDQN: the Q-network scores each candidate (Q(s, a=that candidate) = MLP on the
candidate's feature vector); action = argmax over candidates (epsilon-greedy when
training). Double-Q target + target network + experience replay.

Per-hop credit assignment: each packet's decision becomes a transition
(chosen_feat, r, next_candidate_matrix, done). The next state is the candidate
feature matrix when the SAME packet is next forwarded; transitions are completed
lazily (on the packet's next decision) or terminally via env.on_event.
"""
import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn

from graphsim.drl import PolicyNet, candidate_features, F, KMAX


def bootstrap_values(online_values, target_values, double_q=True):
    """Return next-state values using DQN or Double-DQN action selection."""
    if double_q:
        actions = torch.argmax(online_values, dim=1)
        return target_values.gather(1, actions.unsqueeze(1)).squeeze(1)
    return torch.max(target_values, dim=1).values


class DDQNAgent:
    name = "ddqn"
    w_prog = 1.0
    hop_cost = 0.05
    w_queue = 0.0        # latency-aware penalty on next-hop queue occupancy
    r_deliver = 2.0
    r_fail = 1.0
    gamma = 0.95

    def __init__(self, online, target, training=True, eps=0.1, device="cpu",
                 replay_cap=50000, feat_mask=None, feat_fn=None, n_feat=F,
                 global_idx=None, double_q=True, grad_clip=5.0):
        self.online = online
        self.target = target
        self.training = training
        self.eps = eps
        self.device = device
        self.feat_mask = feat_mask
        self.feat_fn = feat_fn or candidate_features
        self.n_feat = n_feat
        # indices of control-plane-provided (global) features; zeroed when the
        # deciding node currently lacks control assistance (local-autonomous mode)
        self.global_idx = global_idx
        self.double_q = double_q
        self.grad_clip = grad_clip
        self.force_local = False              # if True, always hide global features
        self.pending = {}                     # pid -> (chosen_feat list, r_imm)
        self.replay = deque(maxlen=replay_cap)
        self._episode_reward_sum = 0.0
        self._episode_transition_count = 0

    # ---- routing -------------------------------------------------------
    def _feats(self, node, pkt, topo, env, cands):
        feats = [list(self.feat_fn(node, pkt.dst, c, topo, env)) for c in cands]
        if self.feat_mask is not None:
            fm = self.feat_mask
            feats = [[v * m for v, m in zip(fv, fm)] for fv in feats]
        # local-autonomous mode: hide control-provided (global) features
        if self.global_idx is not None and (self.force_local or not env.ctrl_avail[node]):
            for fv in feats:
                for gi in self.global_idx:
                    fv[gi] = 0.0
        return feats

    def select(self, node, pkt, topo, env):
        cands = env.adj[node]
        if not cands:
            return None
        if len(cands) > KMAX:
            cands = sorted(cands, key=lambda c: topo.distance(c, pkt.dst))[:KMAX]
        feats = self._feats(node, pkt, topo, env, cands)
        x = torch.tensor(feats, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            q = self.online(x)
        if self.training and random.random() < self.eps:
            a = random.randrange(len(cands))
        else:
            a = int(torch.argmax(q).item())
        chosen = cands[a]

        if self.training:
            if pkt.pid in self.pending:               # complete previous (non-terminal)
                pf, pr = self.pending[pkt.pid]
                self._push(pf, pr, feats, done=False)
            d_self = topo.distance(node, pkt.dst)
            d_cand = topo.distance(chosen, pkt.dst)
            prog = (d_self - d_cand) / topo.comm_range if d_self > 0 else 0.0
            cong = len(env.queues[chosen]) / env.max_queue
            r = self.w_prog * prog - self.hop_cost - self.w_queue * cong
            self.pending[pkt.pid] = (feats[a], r)
        return chosen

    def on_event(self, pid, kind):
        rec = self.pending.pop(pid, None)
        if rec is None:
            return
        pf, pr = rec
        term = self.r_deliver if kind == "deliver" else -self.r_fail
        self._push(pf, pr + term, None, done=True)

    def flush_pending(self):
        for pid in list(self.pending.keys()):
            self.on_event(pid, "timeout")

    def _push(self, chosen_feat, r, next_feats, done):
        nm = np.zeros((KMAX, self.n_feat), dtype=np.float32)
        mask = np.full((KMAX,), -1e9, dtype=np.float32)
        if next_feats is not None:
            for j, fv in enumerate(next_feats[:KMAX]):
                nm[j] = fv
                mask[j] = 0.0
        self.replay.append((np.asarray(chosen_feat, dtype=np.float32), float(r), nm, mask, float(done)))
        self._episode_reward_sum += float(r)
        self._episode_transition_count += 1

    def drain_episode_stats(self):
        stats = {
            "reward_sum": self._episode_reward_sum,
            "transition_count": self._episode_transition_count,
        }
        self._episode_reward_sum = 0.0
        self._episode_transition_count = 0
        return stats

    # ---- learning ------------------------------------------------------
    def train_step(self, opt, batch_size=128):
        if len(self.replay) < batch_size:
            return 0.0
        batch = random.sample(self.replay, batch_size)
        sa = torch.tensor(np.stack([b[0] for b in batch]))          # B,F
        r = torch.tensor([b[1] for b in batch], dtype=torch.float32)  # B
        nm = torch.tensor(np.stack([b[2] for b in batch]))          # B,K,F
        mask = torch.tensor(np.stack([b[3] for b in batch]))        # B,K
        done = torch.tensor([b[4] for b in batch], dtype=torch.float32)  # B

        q_sa = self.online(sa)                                       # B
        with torch.no_grad():
            q_next_online = self.online(nm) + mask                  # B,K
            q_next_target = self.target(nm) + mask                  # B,K
            q_next = bootstrap_values(q_next_online, q_next_target, self.double_q)
            y = r + self.gamma * (1.0 - done) * q_next
        loss = nn.functional.smooth_l1_loss(q_sa, y)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), self.grad_clip)
        opt.step()
        return float(loss.item())

    def sync_target(self):
        self.target.load_state_dict(self.online.state_dict())
