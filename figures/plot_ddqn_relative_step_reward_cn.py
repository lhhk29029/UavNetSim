from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "minimal_ddqn_training_curve.csv"
OUT = ROOT / "figures" / "ddqn_relative_step_reward_cn"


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


def add_relative_step_reward(df, window=50, reference_tail=100):
    df = df.copy()
    if "avg_step_reward" not in df.columns:
        df["avg_step_reward"] = df["reward"] / df["steps"].clip(lower=1)

    parts = []
    for seed, part in df.groupby("seed"):
        part = part.sort_values("episode").copy()
        smooth = part["avg_step_reward"].rolling(window=window, min_periods=1).mean()
        reference = smooth.tail(reference_tail).mean()
        part["seed"] = seed
        part["relative_step_reward"] = smooth - reference
        parts.append(part[["seed", "episode", "relative_step_reward"]])
    return pd.concat(parts, ignore_index=True)


def aggregate(df):
    grouped = df.groupby("episode")["relative_step_reward"]
    return grouped.mean(), grouped.std().fillna(0.0)


def main():
    apply_style()
    df = pd.read_csv(CSV)
    rel = add_relative_step_reward(df)
    mean, std = aggregate(rel)
    x = mean.index.to_numpy()
    y = mean.to_numpy()
    band = std.to_numpy()

    fig, ax = plt.subplots(figsize=(4.8, 3.0), constrained_layout=True)
    ax.plot(x, y, color="#0F4D92", linewidth=1.8, label="DDQN-SLRF")
    ax.fill_between(x, y - band, y + band, color="#0F4D92", alpha=0.16, linewidth=0)
    ax.axhline(0, color="#666666", linewidth=0.8)
    ax.grid(axis="y", color="#E6E6E6", linewidth=0.6)
    ax.set_xlabel("训练轮次")
    ax.set_ylabel("相对平均每步奖励")
    ax.legend(loc="lower right")
    fig.text(
        0.5,
        -0.04,
        "注：曲线为50轮滑动平均；相对平均每步奖励为原始平均每步奖励减去后100轮收敛阶段均值，故收敛阶段趋近于0。",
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
