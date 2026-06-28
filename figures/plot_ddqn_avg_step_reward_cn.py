from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "minimal_ddqn_training_curve.csv"
OUT = ROOT / "figures" / "ddqn_avg_step_reward_cn"


def apply_style():
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Noto Sans SC", "Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"]
    plt.rcParams["svg.fonttype"] = "none"
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["font.size"] = 7.5
    plt.rcParams["axes.linewidth"] = 0.75
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False
    plt.rcParams["legend.frameon"] = False
    plt.rcParams["axes.unicode_minus"] = False


def aggregate(df, metric, window=30):
    smoothed = []
    for _, part in df.groupby("seed"):
        part = part.sort_values("episode").copy()
        part[metric] = part[metric].rolling(window=window, min_periods=1).mean()
        smoothed.append(part[["episode", metric]])
    merged = pd.concat(smoothed, ignore_index=True)
    grouped = merged.groupby("episode")[metric]
    return grouped.mean(), grouped.std().fillna(0.0)


def main():
    apply_style()
    df = pd.read_csv(CSV)
    if "avg_step_reward" not in df.columns:
        df["avg_step_reward"] = df["reward"] / df["steps"].clip(lower=1)

    mean, std = aggregate(df, "avg_step_reward")
    x = mean.index.to_numpy()
    y = mean.to_numpy()

    fig, ax = plt.subplots(figsize=(4.8, 3.0), constrained_layout=True)
    ax.plot(x, y, color="#0F4D92", linewidth=1.8, label="DDQN-SLRF")
    ax.grid(axis="y", color="#E6E6E6", linewidth=0.6)
    ax.set_xlabel("训练轮次")
    ax.set_ylabel("平均每步奖励")
    ax.legend(loc="lower right")
    fig.text(
        0.5,
        -0.04,
        "注：曲线为30轮滑动平均；曲线为5个随机种子平均值。平均每步奖励为无量纲指标。",
        ha="center",
        va="top",
        fontsize=6.6,
        color="#4D4D4D",
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    for suffix, kwargs in {".svg": {}, ".pdf": {}, ".png": {"dpi": 300}}.items():
        fig.savefig(OUT.with_suffix(suffix), bbox_inches="tight", **kwargs)
    plt.close(fig)


if __name__ == "__main__":
    main()
