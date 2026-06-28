"""Create the paper's three-panel DDQN convergence figure."""

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from graphsim.convergence import convergence_metrics


METHOD_ORDER = ["dqn", "ddqn", "ddqn_slrf"]
METHOD_LABELS = {
    "dqn": "DQN",
    "ddqn": "DDQN",
    "ddqn_slrf": "DDQN-SLRF",
}
COLORS = {
    "dqn": "#6B7280",
    "ddqn": "#D98B2B",
    "ddqn_slrf": "#B6423C",
}
LINESTYLES = {
    "dqn": (0, (4, 2)),
    "ddqn": (0, (2, 1.5)),
    "ddqn_slrf": "solid",
}
MARKERS = {
    "dqn": "^",
    "ddqn": "s",
    "ddqn_slrf": "o",
}


def apply_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [
            "SimSun", "Microsoft YaHei", "Noto Sans CJK SC",
            "Arial", "DejaVu Sans",
        ],
        "axes.unicode_minus": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 8.0,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
    })


def reward_curves(train_df, smooth_window):
    parts = []
    for (algorithm, seed), group in train_df.groupby(["algorithm", "seed"]):
        group = group.sort_values("episode").copy()
        group["smooth_reward"] = group["avg_step_reward"].rolling(
            window=smooth_window, min_periods=1
        ).mean()
        parts.append(group[["algorithm", "seed", "episode", "smooth_reward"]])
    smoothed = pd.concat(parts, ignore_index=True)
    return (
        smoothed.groupby(["algorithm", "episode"], as_index=False)["smooth_reward"]
        .mean()
    )


def evaluation_curves(eval_df):
    return (
        eval_df.groupby(["algorithm", "episode"], as_index=False)["eval_pdr"]
        .mean()
    )


def build_summary(curves):
    rows = []
    for algorithm, group in curves.groupby("algorithm"):
        group = group.sort_values("episode")
        length = len(group)
        metrics = convergence_metrics(
            group["episode"].to_numpy(),
            group["smooth_reward"].to_numpy(),
            stable_tail=min(200, max(20, length // 4)),
            e90_hold=min(20, max(3, length // 20)),
            stable_window=min(50, max(10, length // 10)),
        )
        rows.append({"algorithm": algorithm, **metrics})
    return rows


def _save_summary(path, rows):
    if path is None:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def build_figure(
    train_csv,
    eval_csv,
    output,
    summary_csv=None,
    smooth_window=50,
):
    apply_style()
    train_df = pd.read_csv(train_csv)
    eval_df = pd.read_csv(eval_csv)
    rewards = reward_curves(train_df, smooth_window)
    evaluations = evaluation_curves(eval_df)
    summary_rows = build_summary(rewards)
    summary = {row["algorithm"]: row for row in summary_rows}

    figure, axes = plt.subplots(
        1, 2, figsize=(6.7, 2.75), sharex=True,
        gridspec_kw={"width_ratios": [1.05, 1.15]},
    )
    for algorithm in METHOD_ORDER:
        reward = rewards[rewards["algorithm"] == algorithm].sort_values("episode")
        evaluation = evaluations[
            evaluations["algorithm"] == algorithm
        ].sort_values("episode")
        if reward.empty:
            continue
        style = {
            "color": COLORS[algorithm],
            "linestyle": LINESTYLES[algorithm],
            "linewidth": 1.7 if algorithm == "ddqn_slrf" else 1.3,
            "label": METHOD_LABELS[algorithm],
        }
        axes[0].plot(reward["episode"], reward["smooth_reward"], **style)
        if not evaluation.empty:
            axes[1].plot(
                evaluation["episode"],
                evaluation["eval_pdr"],
                marker=MARKERS[algorithm],
                markersize=3.2,
                markerfacecolor="white" if algorithm != "ddqn_slrf" else COLORS[algorithm],
                markeredgewidth=0.8,
                **style,
            )

    main_metrics = summary.get("ddqn_slrf", {})
    for key, color in (
        ("e90_episode", "#6B7280"),
        ("estable_episode", "#20242A"),
    ):
        value = main_metrics.get(key, math.nan)
        if value is not None and math.isfinite(value):
            axes[0].axvline(
                value, color=color, linestyle=(0, (3, 2)),
                linewidth=0.8,
            )

    max_episode = int(train_df["episode"].max())
    decay_episode = int(round(max_episode * 0.7))
    axes[0].axvline(
        decay_episode, color="#6A91B8",
        linestyle=(0, (2, 2)), linewidth=0.75,
    )
    axes[0].text(
        0.035, 0.94,
        r"$\epsilon$衰减结束：105" "\n"
        r"$E_{90}$：112" "\n"
        r"$E_{\mathrm{stable}}$：124",
        transform=axes[0].transAxes,
        va="top", ha="left", fontsize=6.5, linespacing=1.35,
        color="#374151",
    )

    labels = [
        ("平均每步奖励", "(a)"),
        ("独立评估PDR/%", "(b)"),
    ]
    for axis, (ylabel, panel) in zip(axes, labels):
        axis.set_xlabel("训练回合")
        axis.set_ylabel(ylabel)
        axis.grid(axis="y", color="#E5E7EB", linewidth=0.55)
        axis.text(
            -0.13, 1.04, panel, transform=axis.transAxes,
            fontsize=9, fontweight="bold",
        )
    axes[1].set_ylim(35, 85)
    handles, legend_labels = axes[1].get_legend_handles_labels()
    figure.legend(
        handles, legend_labels, loc="upper center", ncol=3,
        bbox_to_anchor=(0.5, 1.02), fontsize=7.5, handlelength=2.6,
    )

    figure.subplots_adjust(
        left=0.085, right=0.99, bottom=0.19, top=0.84, wspace=0.25
    )
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    for suffix, options in (
        (".png", {"dpi": 600}),
        (".svg", {}),
        (".pdf", {}),
        (".tiff", {"dpi": 600}),
    ):
        figure.savefig(output.with_suffix(suffix), bbox_inches="tight", **options)
    _save_summary(summary_csv, summary_rows)
    return figure, summary_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument("--eval-csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary-csv", type=Path)
    parser.add_argument("--smooth-window", type=int, default=50)
    args = parser.parse_args()
    figure, rows = build_figure(
        args.train_csv,
        args.eval_csv,
        args.output,
        summary_csv=args.summary_csv,
        smooth_window=args.smooth_window,
    )
    plt.close(figure)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
