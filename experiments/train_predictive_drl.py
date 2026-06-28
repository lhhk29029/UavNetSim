"""Predictive DRL (PR-DRL) training prototype for #4.

Key difference vs the existing minimal trainer: the link-blockage process is a
Gilbert-Elliott Markov chain (temporally correlated), the STATE includes each
candidate link's recent k-step blockage HISTORY, and the REWARD penalises picking
a link that will go BAD within the next H slots. The agent must learn to read the
history and anticipate near-future blockage -- something a memoryless greedy cannot.

This is a standalone prototype: it does NOT touch run_minimal_ddqn_training.py.
First goal: verify the agent can actually LEARN to avoid soon-to-be-bad links
(reward rises, and a held-out "future-bad pick rate" falls). Only then do we
scale up and wire a routing class into the real simulator.

Run:  python -m experiments.train_predictive_drl --episodes 1500
"""
import argparse
import math
import random
from collections import deque, defaultdict

import numpy as np
import torch
from torch import nn

from utils import config

K_HISTORY = 4          # link-state history window in the state
H_HORIZON = 4          # reward looks this many slots ahead for "will go bad"
TOP_K = 6
FEATURES_PER_CAND = 6 + K_HISTORY   # base SLRF-ish features + history
N_NODES = 20
COMM_RANGE = 220.0
MAP_LEN = 600.0
P_B2G = 0.15
BAD_FRACTION = 0.25


class GELink:
    """Per-link Gilbert-Elliott chain with queryable history and future."""
    def __init__(self, rng, p_g2b, p_b2g):
        self.p_g2b = p_g2b
        self.p_b2g = p_b2g
        pb = p_g2b / (p_g2b + p_b2g)
        self.states = [1 if rng.random() < pb else 0]
        self.rng = rng

    def _extend(self, slot):
        while len(self.states) <= slot:
            cur = self.states[-1]
            r = self.rng.random()
            if cur == 0:
                self.states.append(1 if r < self.p_g2b else 0)
            else:
                self.states.append(0 if r < self.p_b2g else 1)

    def state(self, slot):
        if slot < 0:
            return 0
        self._extend(slot)
        return self.states[slot]


class PredictiveEnv:
    def __init__(self, seed=2025, max_steps=10):
        self.rng = random.Random(seed)
        self.max_steps = max_steps
        self.n = N_NODES
        self.coords = []
        for i in range(self.n):
            r = random.Random(seed + i)
            self.coords.append([r.uniform(1, MAP_LEN), r.uniform(1, MAP_LEN), r.uniform(1, 300)])
        p_g2b = (BAD_FRACTION * P_B2G) / max(1 - BAD_FRACTION, 1e-6)
        self.links = {}
        for a in range(self.n):
            for b in range(self.n):
                if a < b:
                    self.links[(a, b)] = GELink(random.Random(seed * 7919 + a * 101 + b), p_g2b, P_B2G)
        self.top_k = TOP_K
        # --- reduce sim-to-real gap: these were previously fixed placeholders,
        # now they VARY like the real simulator so the policy sees real dynamics ---
        srng = random.Random(seed * 13 + 1)
        # per-link static (building) blockage propensity: some links are often blocked
        self.static_block = {k: (0.0 if srng.random() > 0.35 else srng.uniform(0.3, 0.9))
                             for k in self.links}
        # per-node queue load, evolves over the episode
        self.queue = [0.0] * self.n
        # observed link success rate (EMA), like metrics.get_link_success_rate
        self.link_success = defaultdict(lambda: 0.6)

    @property
    def state_dim(self):
        return self.top_k * FEATURES_PER_CAND + 1

    @property
    def action_dim(self):
        return self.top_k

    def _dist(self, a, b):
        return math.dist(self.coords[a], self.coords[b])

    def link_state(self, a, b, slot):
        lo, hi = (a, b) if a < b else (b, a)
        return self.links[(lo, hi)].state(slot)

    def _static_los(self, a, b):
        lo, hi = (a, b) if a < b else (b, a)
        # 1.0 = clear, lower = building-blocked (deterministic per link)
        return 1.0 - self.static_block.get((lo, hi), 0.0)

    def reset(self):
        self.slot = self.rng.randint(K_HISTORY, 50)
        self.current = self.rng.randrange(self.n)
        self.destination = self.rng.choice([i for i in range(self.n) if i != self.current])
        self.steps = 0
        self.visited = {self.current}
        # randomise queue loads each episode (hotspot-like: a few nodes congested)
        self.queue = [self.rng.random() * 0.25 for _ in range(self.n)]
        for h in self.rng.sample(range(self.n), max(1, self.n // 5)):
            self.queue[h] = 0.35 + self.rng.random() * 0.4
        # drift node positions slightly (mobility) each episode
        for c in self.coords:
            c[0] = min(max(c[0] + self.rng.uniform(-20, 20), 1), MAP_LEN)
            c[1] = min(max(c[1] + self.rng.uniform(-20, 20), 1), MAP_LEN)
        return self._state()

    def _candidates(self):
        c = [i for i in range(self.n)
             if i != self.current and i not in self.visited and self._dist(self.current, i) <= COMM_RANGE]
        c.sort(key=lambda i: self._dist(i, self.destination))
        c = c[:self.top_k]
        while len(c) < self.top_k:
            c.append(-1)
        return c

    def _progress(self, cand):
        before = self._dist(self.current, self.destination)
        after = self._dist(cand, self.destination)
        return max(min((before - after) / before, 1.0), -1.0) if before > 1e-9 else 1.0

    def _state(self):
        self.candidates = self._candidates()
        cur_d = self._dist(self.current, self.destination) / MAP_LEN
        feats = []
        for c in self.candidates:
            if c < 0:
                feats.extend([0, 1, 0, 0, 1, 0] + [0] * K_HISTORY)
                continue
            now_bad = self.link_state(self.current, c, self.slot)
            feats.extend([
                self._progress(c),
                min(self._dist(self.current, c) / COMM_RANGE, 1.0),
                self._static_los(self.current, c),    # static (building) LoS, now VARIES
                0.0 if now_bad else 1.0,              # current dynamic LoS
                self.queue[c],                        # candidate queue load, now VARIES
                self.link_success[(self.current, c)], # observed link success, now VARIES
            ])
            # k-step history of this link's blockage state (most recent last)
            hist = [float(self.link_state(self.current, c, self.slot - j)) for j in range(K_HISTORY, 0, -1)]
            feats.extend(hist)
        feats.append(cur_d)
        return np.asarray(feats, dtype=np.float32)

    def valid_mask(self):
        return [c >= 0 for c in self.candidates]

    def future_bad(self, cand):
        return any(self.link_state(self.current, cand, self.slot + h) for h in range(1, H_HORIZON + 1))

    def step(self, action):
        self.steps += 1
        self.slot += 1
        if action >= len(self.candidates) or self.candidates[action] < 0:
            return self._state(), -2.0, True, {"future_bad_pick": False}
        cand = self.candidates[action]
        progress = self._progress(cand)
        now_bad = self.link_state(self.current, cand, self.slot - 1)
        fut_bad = self.future_bad(cand)
        static_los = self._static_los(self.current, cand)
        qload = self.queue[cand]
        # success now depends on dynamic block AND static (building) LoS AND queue
        # load -- matching the real simulator's reliability drivers, so the learned
        # policy must weigh all of them (not just the GE history).
        success_prob = 0.92 - 0.5 * now_bad - 0.3 * (1.0 - static_los) - 0.4 * qload
        success_prob = min(max(success_prob, 0.05), 0.95)
        success = self.rng.random() < success_prob
        # update observed link-success EMA (like metrics.record_link_*)
        key = (self.current, cand)
        self.link_success[key] = 0.8 * self.link_success[key] + 0.2 * float(success)
        reward = (
            1.0 * progress
            - 0.9 * now_bad
            - 0.6 * fut_bad          # predictive penalty (uses oracle future at TRAIN time)
            - 0.3 * (1.0 - static_los)
            - 0.4 * qload
            - 0.08
        )
        done = False
        if success:
            self.current = cand
            self.visited.add(cand)
            if cand == self.destination:
                reward += 4.0
                done = True
        else:
            reward -= 1.5
        if self.steps >= self.max_steps:
            done = True
        return self._state(), reward, done, {"future_bad_pick": fut_bad}


class QNet(nn.Module):
    def __init__(self, sd, ad):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(sd, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, ad))

    def forward(self, x):
        return self.net(x)


def train(episodes=1500, seed=2025):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    env = PredictiveEnv(seed=seed)
    policy = QNet(env.state_dim, env.action_dim)
    target = QNet(env.state_dim, env.action_dim)
    target.load_state_dict(policy.state_dict())
    opt = torch.optim.Adam(policy.parameters(), lr=1e-3)
    replay = deque(maxlen=20000)
    gamma = 0.92
    rewards_hist, futbad_hist = [], []
    for ep in range(episodes):
        s = env.reset()
        eps = max(0.05, 0.95 - ep / (episodes * 0.8))
        tot = 0; futbad = 0; nsteps = 0; done = False
        while not done:
            mask = env.valid_mask()
            valid = [i for i, m in enumerate(mask) if m]
            if not valid:
                break
            if random.random() < eps:
                a = random.choice(valid)
            else:
                with torch.no_grad():
                    q = policy(torch.tensor(s).unsqueeze(0)).squeeze(0)
                    qm = torch.full_like(q, -1e9)
                    for i in valid:
                        qm[i] = q[i]
                    a = int(torch.argmax(qm))
            ns, r, done, info = env.step(a)
            replay.append((s, a, r, ns, done))
            s = ns; tot += r; nsteps += 1
            futbad += int(info["future_bad_pick"])
            if len(replay) >= 128:
                batch = random.sample(replay, 128)
                bs = torch.tensor(np.stack([b[0] for b in batch]), dtype=torch.float32)
                ba = torch.tensor([b[1] for b in batch]).unsqueeze(1)
                br = torch.tensor([b[2] for b in batch], dtype=torch.float32)
                bns = torch.tensor(np.stack([b[3] for b in batch]), dtype=torch.float32)
                bd = torch.tensor([b[4] for b in batch], dtype=torch.float32)
                q = policy(bs).gather(1, ba).squeeze(1)
                with torch.no_grad():
                    na = policy(bns).argmax(1, keepdim=True)
                    nq = target(bns).gather(1, na).squeeze(1)
                    tgt = br + gamma * nq * (1 - bd)
                loss = nn.functional.smooth_l1_loss(q, tgt)
                opt.zero_grad(); loss.backward(); opt.step()
        if ep % 50 == 0:
            target.load_state_dict(policy.state_dict())
        rewards_hist.append(tot)
        futbad_hist.append(futbad / max(nsteps, 1))
    # report: did reward rise and future-bad-pick rate fall?
    def avg(x, a, b): return sum(x[a:b]) / max(len(x[a:b]), 1)
    out = [
        f"episodes={episodes}",
        f"reward   first100={avg(rewards_hist,0,100):+.2f}  last100={avg(rewards_hist,-100,len(rewards_hist)):+.2f}",
        f"futbadpick first100={avg(futbad_hist,0,100):.3f}  last100={avg(futbad_hist,-100,len(futbad_hist)):.3f}",
        "=> " + ("LEARNS prediction: future-bad-pick rate DROPPED"
                 if avg(futbad_hist,-100,len(futbad_hist)) < avg(futbad_hist,0,100) - 0.02
                 else "NO clear predictive learning (future-bad-pick flat)"),
    ]
    txt = "\n".join(out)
    with open("experiments/_train_pred_out.txt", "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print(txt)

    # save model so the routing class can reuse it in the real simulator
    from pathlib import Path
    model_path = Path(__file__).resolve().parents[1] / "predictive_drl_model.pt"
    torch.save({
        "state_dict": policy.state_dict(),
        "state_dim": env.state_dim,
        "action_dim": env.action_dim,
        "k_history": K_HISTORY,
        "top_k": TOP_K,
    }, model_path)
    print(f"saved_model={model_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=1500)
    args = ap.parse_args()
    train(episodes=args.episodes)
