"""Utilities for reproducible DDQN convergence experiments."""

import math

import numpy as np


def epsilon_at(episode, episodes, start=0.9, end=0.05, decay_ratio=0.7):
    """Return the linear epsilon schedule value for a zero-based episode."""
    if episodes <= 0:
        raise ValueError("episodes must be positive")
    if not 0 < decay_ratio <= 1:
        raise ValueError("decay_ratio must be in (0, 1]")
    decay_episodes = max(1.0, float(episodes) * decay_ratio)
    progress = min(max(float(episode), 0.0) / decay_episodes, 1.0)
    return float(start + (end - start) * progress)


def smooth(values, window=50):
    """Trailing moving average with a shorter window at the curve start."""
    values = np.asarray(values, dtype=float)
    if window <= 0:
        raise ValueError("window must be positive")
    if values.size == 0:
        return values.copy()
    cumsum = np.cumsum(np.insert(values, 0, 0.0))
    result = np.empty_like(values)
    for index in range(values.size):
        start = max(0, index - window + 1)
        total = cumsum[index + 1] - cumsum[start]
        result[index] = total / (index - start + 1)
    return result


def convergence_metrics(
    episodes,
    rewards,
    stable_tail=200,
    e90_hold=20,
    stable_window=50,
    tolerance_ratio=0.03,
    min_tolerance=0.05,
    slope_tolerance=1e-3,
):
    """Calculate E90 and the first sustained stable training episode."""
    episodes = np.asarray(episodes, dtype=float)
    rewards = np.asarray(rewards, dtype=float)
    if episodes.size != rewards.size or episodes.size == 0:
        raise ValueError("episodes and rewards must be non-empty and aligned")

    tail_size = min(int(stable_tail), rewards.size)
    initial_size = min(20, rewards.size)
    initial_reward = float(np.mean(rewards[:initial_size]))
    stable_reward = float(np.mean(rewards[-tail_size:]))
    target = initial_reward + 0.9 * (stable_reward - initial_reward)

    e90_episode = math.nan
    hold = min(max(1, int(e90_hold)), rewards.size)
    comparison = np.greater_equal if stable_reward >= initial_reward else np.less_equal
    for index in range(rewards.size - hold + 1):
        if np.all(comparison(rewards[index:index + hold], target)):
            e90_episode = float(episodes[index])
            break

    tolerance = max(abs(stable_reward) * tolerance_ratio, min_tolerance)
    estable_episode = math.nan
    width = min(max(2, int(stable_window)), rewards.size)
    x = np.arange(width, dtype=float)
    for index in range(rewards.size - width + 1):
        values = rewards[index:index + width]
        slope = float(np.polyfit(x, values, 1)[0])
        if (
            np.all(np.abs(values - stable_reward) <= tolerance)
            and abs(slope) <= slope_tolerance
        ):
            estable_episode = float(episodes[index])
            break

    return {
        "initial_reward": initial_reward,
        "stable_reward": stable_reward,
        "e90_target": float(target),
        "e90_episode": e90_episode,
        "estable_episode": estable_episode,
        "stable_tolerance": float(tolerance),
    }
