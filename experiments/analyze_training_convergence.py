import csv
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
IN_CSV = ROOT / "minimal_ddqn_training_curve.csv"
OUT_CSV = ROOT / "ddqn_training_convergence_summary.csv"
SMOOTH_WINDOW = 400
RAPID_RATIO = 0.90
STABLE_TOL_RATIO = 0.03
STABLE_MIN_TOL = 0.05
STABLE_WINDOW = 250


def smoothed_mean_curves(df, window=SMOOTH_WINDOW):
    curves = {}
    if "avg_step_reward" not in df.columns:
        df = df.copy()
        df["avg_step_reward"] = df["reward"] / df["steps"].clip(lower=1)

    for algorithm, part in df.groupby("algorithm"):
        smoothed = []
        for _, one in part.groupby("seed"):
            one = one.sort_values("episode").copy()
            one["smooth_reward"] = one["avg_step_reward"].rolling(window=window, min_periods=1).mean()
            smoothed.append(one[["episode", "smooth_reward"]])
        merged = pd.concat(smoothed, ignore_index=True)
        curve = merged.groupby("episode")["smooth_reward"].mean().reset_index()
        curves[algorithm] = curve
    return curves


def convergence_metrics(curve):
    initial_reward = float(curve.head(100)["smooth_reward"].mean())
    stable_reward = float(curve.tail(600)["smooth_reward"].mean())
    rapid_target = initial_reward + RAPID_RATIO * (stable_reward - initial_reward)
    rapid_rows = curve[curve["smooth_reward"] >= rapid_target]
    rapid_episode = float(rapid_rows.iloc[0]["episode"]) if not rapid_rows.empty else np.nan

    tolerance = max(abs(stable_reward) * STABLE_TOL_RATIO, STABLE_MIN_TOL)
    values = curve["smooth_reward"].to_numpy()
    episodes = curve["episode"].to_numpy()
    stable_episode = np.nan
    for idx in range(0, len(values) - STABLE_WINDOW + 1):
        window_values = values[idx:idx + STABLE_WINDOW]
        if np.all(np.abs(window_values - stable_reward) <= tolerance):
            stable_episode = float(episodes[idx])
            break

    return {
        "initial_reward": initial_reward,
        "stable_reward": stable_reward,
        "rapid_target_reward": rapid_target,
        "e90_episode": rapid_episode,
        "estable_episode": stable_episode,
        "stable_tolerance": tolerance,
    }


def build_summary(df):
    curves = smoothed_mean_curves(df)
    rows = []
    for algorithm, curve in curves.items():
        row = {"algorithm": algorithm}
        row.update(convergence_metrics(curve))
        rows.append(row)
    return sorted(rows, key=lambda row: row["e90_episode"])


def write_summary(rows, path=OUT_CSV):
    fieldnames = [
        "algorithm",
        "initial_reward",
        "stable_reward",
        "rapid_target_reward",
        "e90_episode",
        "estable_episode",
        "stable_tolerance",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    df = pd.read_csv(IN_CSV)
    rows = build_summary(df)
    write_summary(rows)
    for row in rows:
        print(row)
    print(f"saved={OUT_CSV}")


if __name__ == "__main__":
    main()
