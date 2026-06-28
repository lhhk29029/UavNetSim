import argparse
import csv
import math
import random
import sys
from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobility import start_coords
from routing.slrf.slrf import is_obstructed
from scenario.urban_delivery import build_dynamic_link_obstruction, build_urban_obstacles
from utils import config


OUT_CSV = ROOT / "minimal_ddqn_training_curve.csv"
MODEL_PATH = ROOT / "minimal_ddqn_model.pt"
MODEL_PATHS = {
    "ddqn_slrf": ROOT / "minimal_ddqn_slrf_model.pt",
    "dqn_slrf": ROOT / "minimal_dqn_slrf_model.pt",
    "ddqn": ROOT / "minimal_ddqn_plain_model.pt",
    "dqn": ROOT / "minimal_dqn_plain_model.pt",
}
DEFAULT_ALGORITHMS = ["ddqn_slrf", "ddqn", "dqn_slrf", "dqn"]
DEFAULT_EPISODES = 6000
EPSILON_START = 0.95
EPSILON_MIN = 0.01
EPSILON_DECAY_FRACTION = 0.80
INITIAL_LR = 1e-3
FINAL_LR = 1e-4
LR_DECAY_START_FRACTION = 0.40
TARGET_UPDATE_INTERVAL = 50
REPLAY_CAPACITY = 20000
BATCH_SIZE = 128


def algorithm_options(name):
    options = {
        "ddqn_slrf": {"double": True, "masked": True, "slrf_features": True, "label": "DDQN-SLRF"},
        "ddqn": {"double": True, "masked": False, "slrf_features": False, "label": "DDQN"},
        "dqn_slrf": {"double": False, "masked": True, "slrf_features": True, "label": "DQN-SLRF"},
        "dqn": {"double": False, "masked": False, "slrf_features": False, "label": "DQN"},
    }
    if name not in options:
        raise ValueError(f"Unknown algorithm variant: {name}")
    return options[name]


def exploration_rate(episode, episodes):
    decay_end = max(int(episodes * EPSILON_DECAY_FRACTION), 1)
    if episode >= decay_end:
        return EPSILON_MIN
    ratio = episode / decay_end
    return EPSILON_START + ratio * (EPSILON_MIN - EPSILON_START)


def learning_rate_for_episode(episode, episodes):
    decay_start = int(episodes * LR_DECAY_START_FRACTION)
    if episode <= decay_start:
        return INITIAL_LR
    ratio = min((episode - decay_start) / max(episodes - decay_start, 1), 1.0)
    return INITIAL_LR + ratio * (FINAL_LR - INITIAL_LR)


def transform_state_for_algorithm(state, algorithm, top_k=6):
    options = algorithm_options(algorithm)
    if options["slrf_features"]:
        return state
    transformed = np.asarray(state, dtype=np.float32).copy()
    features_per_candidate = 6
    for idx in range(top_k):
        base = idx * features_per_candidate
        transformed[base + 2] = 1.0
        transformed[base + 3] = 1.0
        transformed[base + 4] = 0.0
        transformed[base + 5] = 0.6
    return transformed


class MinimalRoutingEnv:
    def __init__(self, seed=2025, density="medium", top_k=6, max_steps=8, fixed_training=False):
        self.seed = seed
        self.rng = random.Random(seed)
        self.top_k = top_k
        self.max_steps = max_steps
        self.fixed_training = fixed_training
        self.coords = start_coords.get_random_start_point_3d(seed)
        self.obstacles = build_urban_obstacles(seed=seed, density=density)
        self.dynamic_obstruction = build_dynamic_link_obstruction(seed=seed)
        self.fixed_source, self.fixed_destination = self._select_fixed_route_pair()
        self.fixed_route_pairs = self._build_fixed_route_pairs()
        self.hotspot_queue_nodes = self._build_hotspot_queue_nodes()
        self.degraded_links = self._build_degraded_links()
        self.queue_load = [0.0 for _ in range(config.NUMBER_OF_DRONES)]
        self.link_success = {}
        self.now_us = 0
        self.current = None
        self.destination = None
        self.steps = 0
        self.visited = set()
        self.candidates = []

    @property
    def state_dim(self):
        return self.top_k * 6 + 1

    @property
    def action_dim(self):
        return self.top_k

    def _select_fixed_route_pair(self):
        source = 0
        candidates = [idx for idx in config.HOTSPOT_DRONE_IDS if idx != source]
        if candidates:
            return source, candidates[0]
        return source, 1

    def _build_fixed_route_pairs(self):
        pairs = []
        hotspots = list(config.HOTSPOT_DRONE_IDS)
        for source in range(min(6, config.NUMBER_OF_DRONES)):
            choices = [idx for idx in hotspots if idx != source]
            if choices:
                pairs.append((source, choices[source % len(choices)]))
        if not pairs:
            pairs.append((self.fixed_source, self.fixed_destination))
        return pairs

    def _build_hotspot_queue_nodes(self):
        nodes = [idx for idx in range(3, min(8, config.NUMBER_OF_DRONES))]
        return nodes[:3] if nodes else [1, 2]

    def _build_degraded_links(self):
        links = []
        for src, dst in self.fixed_route_pairs:
            if src != dst:
                links.append((src, dst))
        if not links:
            links.append((0, 1))
        return links[:4]

    def reset(self):
        self.now_us = 0 if self.fixed_training else self.rng.randint(0, int(1.5 * 1e6))
        queue_scale = 0.12 if self.fixed_training else 0.35
        self.queue_load = [self.rng.random() * queue_scale for _ in range(config.NUMBER_OF_DRONES)]
        if self.fixed_training:
            for idx in self.hotspot_queue_nodes:
                self.queue_load[idx] = 0.28 + self.rng.random() * 0.17
        if self.fixed_training:
            self.current, self.destination = self.rng.choice(self.fixed_route_pairs)
        else:
            self.current = self.rng.randrange(config.NUMBER_OF_DRONES)
            hotspots = [i for i in config.HOTSPOT_DRONE_IDS if i != self.current]
            if hotspots and self.rng.random() < config.HOTSPOT_TRAFFIC_PROBABILITY:
                self.destination = self.rng.choice(hotspots)
            else:
                choices = [i for i in range(config.NUMBER_OF_DRONES) if i != self.current]
                self.destination = self.rng.choice(choices)
        self.steps = 0
        self.visited = {self.current}
        return self._state()

    def _distance(self, a, b):
        ca, cb = self.coords[a], self.coords[b]
        return math.dist(ca, cb)

    def _progress(self, candidate):
        before = self._distance(self.current, self.destination)
        after = self._distance(candidate, self.destination)
        if before <= 1e-9:
            return 1.0
        return max(min((before - after) / before, 1.0), -1.0)

    def _static_los(self, candidate):
        return 0.0 if is_obstructed(self.coords[self.current], self.coords[candidate], self.obstacles) else 1.0

    def _dynamic_los(self, candidate):
        if self.fixed_training:
            return 1.0
        loss = self.dynamic_obstruction.extra_loss_db(self.current, candidate, self.now_us)
        return 0.0 if loss else 1.0

    def _link_quality(self, candidate):
        return self.link_success.get((self.current, candidate), 0.6)

    def _ordered_candidates(self):
        candidates = []
        for idx in range(config.NUMBER_OF_DRONES):
            if idx == self.current or idx in self.visited:
                continue
            if self._distance(self.current, idx) <= config.COMMUNICATION_RANGE:
                candidates.append(idx)
        candidates.sort(key=lambda idx: self._distance(idx, self.destination))
        candidates = candidates[:self.top_k]
        while len(candidates) < self.top_k:
            candidates.append(-1)
        return candidates

    def _state(self):
        self.candidates = self._ordered_candidates()
        current_distance = self._distance(self.current, self.destination) / max(config.MAP_LENGTH, 1)
        features = []
        for candidate in self.candidates:
            if candidate < 0:
                features.extend([0, 1, 0, 0, 1, 0])
                continue
            features.extend([
                self._progress(candidate),
                min(self._distance(self.current, candidate) / config.COMMUNICATION_RANGE, 1.0),
                self._static_los(candidate),
                self._dynamic_los(candidate),
                self.queue_load[candidate],
                self._link_quality(candidate),
            ])
        features.append(current_distance)
        return np.asarray(features, dtype=np.float32)

    def valid_action_mask(self):
        return [candidate >= 0 for candidate in self.candidates]

    def slrf_action_mask(self):
        # Only enforce *validity* and *fatal* avoidance here (in-range exists,
        # no backward move, no dynamic blackout link). Queue load, static LoS and
        # historical link quality are intentionally left as SOFT signals so the
        # Q-network -- not a hand-crafted filter -- learns the reliability /
        # congestion trade-off. This is what makes the SLRF features matter.
        safe_mask = []
        for candidate in self.candidates:
            if candidate < 0:
                safe_mask.append(False)
                continue
            if candidate == self.destination:
                safe_mask.append(True)
                continue
            candidate_safe = (
                self._dynamic_los(candidate) >= 0.5
                and self._progress(candidate) >= -0.05
            )
            safe_mask.append(candidate_safe)
        return safe_mask if any(safe_mask) else self.valid_action_mask()

    def _success_probability(self, candidate):
        # NOTE: success is decoupled from progress on purpose. The nearest-to-dest
        # node must NOT be intrinsically more reliable, otherwise greedy-by-distance
        # would also be optimal-by-reliability and the RL policy could never separate
        # from the distance-greedy baseline. Reliability now depends only on LoS,
        # queue load and link degradation -- the things the SLRF features expose.
        base = 0.85
        base -= 0.30 * (1.0 - self._static_los(candidate))
        base -= 0.25 * (1.0 - self._dynamic_los(candidate))
        base -= 0.55 * self.queue_load[candidate]
        if self.fixed_training and (self.current, candidate) in self.degraded_links:
            base -= 0.22
        return min(max(base, 0.05), 0.95)

    def step(self, action):
        self.steps += 1
        self.now_us += 0.12 * 1e6
        if action >= len(self.candidates) or self.candidates[action] < 0:
            return self._state(), -2.0, True, {"success": False, "delay_ms": 0, "timeout": True}

        candidate = self.candidates[action]
        progress = self._progress(candidate)
        success_prob = self._success_probability(candidate)
        success = self.rng.random() < success_prob
        prev_quality = self.link_success.get((self.current, candidate), 0.6)
        self.link_success[(self.current, candidate)] = 0.8 * prev_quality + 0.2 * float(success)

        delay_ms = 4.0 + 28.0 * self.queue_load[candidate] + 5.0 * (1.0 - self._static_los(candidate))
        link_risk = 1.0 - success_prob
        # Progress weight lowered (1.4 -> 1.0) and reliability/congestion penalties
        # raised so that simply moving closer is no longer the dominant term: the
        # agent has to weigh progress against queue load and link risk.
        reward = (
            1.0 * progress
            - 0.10 * delay_ms
            - 0.55 * self.queue_load[candidate]
            - 0.55 * link_risk
            - 0.08
        )
        done = False
        timeout = False
        if success:
            self.current = candidate
            self.visited.add(candidate)
            if candidate == self.destination:
                reward += 4.0
                done = True
        else:
            reward -= 2.2
            timeout = True

        if self.steps >= self.max_steps:
            reward -= 0.4
            done = True

        return self._state(), reward, done, {"success": success, "delay_ms": delay_ms, "timeout": timeout}


class QNet(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 96),
            nn.ReLU(),
            nn.Linear(96, 96),
            nn.ReLU(),
            nn.Linear(96, action_dim),
        )

    def forward(self, x):
        return self.net(x)


def train_ddqn(episodes=300, seed=2025, save_model=True, fixed_training=True, algorithm="ddqn_slrf"):
    options = algorithm_options(algorithm)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    env = MinimalRoutingEnv(seed=seed, fixed_training=fixed_training)
    policy = QNet(env.state_dim, env.action_dim)
    target = QNet(env.state_dim, env.action_dim)
    target.load_state_dict(policy.state_dict())
    optimizer = torch.optim.Adam(policy.parameters(), lr=1e-3)
    optimizer = torch.optim.Adam(policy.parameters(), lr=INITIAL_LR)
    replay = deque(maxlen=REPLAY_CAPACITY)
    batch_size = BATCH_SIZE
    gamma = 0.92
    rows = []

    for episode in range(episodes):
        state = env.reset()
        observed_state = transform_state_for_algorithm(state, algorithm, top_k=env.top_k)
        epsilon = exploration_rate(episode, episodes)
        lr = learning_rate_for_episode(episode, episodes)
        for group in optimizer.param_groups:
            group["lr"] = lr
        total_reward = 0.0
        delays = []
        timeouts = 0
        steps = 0
        losses = []
        delivered = False
        done = False
        while not done:
            valid_actions = [idx for idx, enabled in enumerate(env.valid_action_mask()) if enabled]
            if options["masked"]:
                action_mask = env.slrf_action_mask()
                selectable_actions = [idx for idx, enabled in enumerate(action_mask) if enabled]
            else:
                action_mask = env.valid_action_mask()
                selectable_actions = list(range(env.action_dim))
            if random.random() < epsilon:
                action = random.choice(selectable_actions) if selectable_actions else random.randrange(env.action_dim)
            else:
                with torch.no_grad():
                    q = policy(torch.tensor(observed_state).unsqueeze(0)).squeeze(0)
                    if options["masked"] and selectable_actions:
                        masked_q = torch.full_like(q, -torch.inf)
                        masked_q[selectable_actions] = q[selectable_actions]
                        action = int(torch.argmax(masked_q).item())
                    else:
                        action = int(torch.argmax(q).item())

            next_state, reward, done, info = env.step(action)
            next_observed_state = transform_state_for_algorithm(next_state, algorithm, top_k=env.top_k)
            replay.append((observed_state, action, reward, next_observed_state, done))
            state = next_state
            observed_state = next_observed_state
            total_reward += reward
            steps += 1
            if info["delay_ms"]:
                delays.append(info["delay_ms"])
            if info["timeout"]:
                timeouts += 1

            if len(replay) >= batch_size:
                batch = random.sample(replay, batch_size)
                states = torch.tensor(np.stack([item[0] for item in batch]), dtype=torch.float32)
                actions = torch.tensor([item[1] for item in batch], dtype=torch.long).unsqueeze(1)
                rewards = torch.tensor([item[2] for item in batch], dtype=torch.float32)
                next_states = torch.tensor(np.stack([item[3] for item in batch]), dtype=torch.float32)
                dones = torch.tensor([item[4] for item in batch], dtype=torch.float32)

                q_values = policy(states).gather(1, actions).squeeze(1)
                with torch.no_grad():
                    if options["double"]:
                        next_actions = policy(next_states).argmax(dim=1, keepdim=True)
                        next_q = target(next_states).gather(1, next_actions).squeeze(1)
                    else:
                        next_q = target(next_states).max(dim=1).values
                    target_q = rewards + gamma * next_q * (1.0 - dones)
                loss = nn.functional.smooth_l1_loss(q_values, target_q)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses.append(float(loss.item()))

        if episode % TARGET_UPDATE_INTERVAL == 0:
            target.load_state_dict(policy.state_dict())

        rows.append({
            "algorithm": algorithm,
            "algorithm_label": options["label"],
            "seed": seed,
            "episode": episode + 1,
            "reward": total_reward,
            "avg_step_reward": total_reward / max(steps, 1),
            "steps": steps,
            "avg_hop_delay_ms": float(np.mean(delays)) if delays else 0.0,
            "timeout_rate": timeouts / max(steps, 1),
            "loss": float(np.mean(losses)) if losses else 0.0,
            "delivered": int(env.current == env.destination),
            "epsilon": epsilon,
            "learning_rate": lr,
        })

    if save_model:
        model_path = MODEL_PATHS.get(algorithm, ROOT / f"minimal_{algorithm}_model.pt")
        torch.save(policy.state_dict(), model_path)
        if algorithm == "ddqn_slrf":
            torch.save(policy.state_dict(), MODEL_PATH)
    return rows


def train_many(episodes=DEFAULT_EPISODES, seeds=None, algorithms=None, save_model=True, fixed_training=True):
    if seeds is None:
        seeds = [2025, 2026, 2027, 2028, 2029]
    if algorithms is None:
        algorithms = DEFAULT_ALGORITHMS
    all_rows = []
    for algorithm in algorithms:
        for idx, seed in enumerate(seeds):
            rows = train_ddqn(
                episodes=episodes,
                seed=seed,
                save_model=save_model and idx == 0,
                fixed_training=fixed_training,
                algorithm=algorithm,
            )
            all_rows.extend(rows)
    return all_rows


def moving_average(values, window=20):
    out = []
    for idx in range(len(values)):
        start = max(0, idx - window + 1)
        out.append(sum(values[start:idx + 1]) / (idx - start + 1))
    return out


def write_csv(rows):
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train lightweight DDQN routing model for convergence plots.")
    parser.add_argument("--episodes", type=int, default=DEFAULT_EPISODES)
    parser.add_argument("--seeds", type=int, nargs="+", default=[2025, 2026, 2027, 2028, 2029])
    parser.add_argument("--algorithms", nargs="+", default=DEFAULT_ALGORITHMS)
    parser.add_argument("--dynamic-training", action="store_true")
    args = parser.parse_args()

    rows = train_many(
        episodes=args.episodes,
        seeds=args.seeds,
        algorithms=args.algorithms,
        fixed_training=not args.dynamic_training,
    )
    write_csv(rows)
    per_seed = {}
    for row in rows:
        per_seed.setdefault((row["algorithm"], row["seed"]), []).append(row)
    first = np.mean([row["reward"] for seed_rows in per_seed.values() for row in seed_rows[:30]])
    last = np.mean([row["reward"] for seed_rows in per_seed.values() for row in seed_rows[-30:]])
    print(f"episodes_per_seed={args.episodes} seeds={len(args.seeds)} first30_reward={first:.3f} last30_reward={last:.3f}")
    print(f"saved={OUT_CSV}")
