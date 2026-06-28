from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.analyze_training_convergence import build_summary

CSV = ROOT / "minimal_ddqn_training_curve.csv"
OUT = ROOT / "figures" / "ddqn_paper_style_reward_compare_cn"

METHOD_ORDER = ["dqn", "dqn_slrf", "ddqn", "ddqn_slrf"]
METHOD_LABELS = {
    "dqn": "DQN",
    "dqn_slrf": "DQN-SLRF",
    "ddqn": "DDQN",
    "ddqn_slrf": "DDQN-SLRF",
}
COLORS = {
    "dqn": "#2CA02C",
    "dqn_slrf": "#D62728",
    "ddqn": "#FF7F0E",
    "ddqn_slrf": "#1F77B4",
}


def apply_style():
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Noto Sans SC", "Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"]
    plt.rcParams["svg.fonttype"] = "none"
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["font.size"] = 7.6
    plt.rcParams["axes.linewidth"] = 0.75
    plt.rcParams["axes.spines.top"] = True
    plt.rcParams["axes.spines.right"] = True
    plt.rcParams["legend.frameon"] = True
    plt.rcParams["axes.unicode_minus"] = False


def add_smoothed_reward(df, window=400):
    df = df.copy()
    if "avg_step_reward" not in df.columns:
        df["avg_step_reward"] = df["reward"] / df["steps"].clip(lower=1)

    parts = []
    for (algorithm, seed), part in df.groupby(["algorithm", "seed"]):
        part = part.sort_values("episode").copy()
        smooth = part["avg_step_reward"].rolling(window=window, min_periods=1).mean()
        part["smoothed_reward"] = smooth
        parts.append(part[["algorithm", "episode", "smoothed_reward"]])
    return pd.concat(parts, ignore_index=True)


def aggregate(df):
    grouped = df.groupby(["algorithm", "episode"])["smoothed_reward"]
    out = grouped.mean().reset_index()
    return out


def main():
    apply_style()
    df = pd.read_csv(CSV)
    summary = {row["algorithm"]: row for row in build_summary(df)}
    rel = add_smoothed_reward(df)
    agg = aggregate(rel)
    warmup_episode = 100

    fig, ax = plt.subplots(figsize=(5.6, 3.7), constrained_layout=True)
    for method in METHOD_ORDER:
        part = agg[agg["algorithm"] == method].sort_values("episode")
        if part.empty:
            continue
        x = part["episode"].to_numpy()
        y = part["smoothed_reward"].to_numpy()
        keep = x >= warmup_episode
        x = x[keep]
        y = y[keep]
        ax.plot(x, y, color=COLORS[method], linewidth=1.45, label=METHOD_LABELS[method])

    main_metrics = summary.get("ddqn_slrf")
    if main_metrics is not None:
        for key, label, color in [
            ("e90_episode", r"$E_{90}$", "#4D4D4D"),
            ("estable_episode", r"$E_{stable}$", "#000000"),
        ]:
            episode = main_metrics.get(key)
            if pd.notna(episode):
                ax.axvline(episode, color=color, linestyle="--", linewidth=0.9, alpha=0.85)
                ax.text(
                    episode,
                    ax.get_ylim()[1],
                    label,
                    ha="right",
                    va="top",
                    fontsize=7.2,
                    color=color,
                    rotation=90,
                )

    ax.grid(True, color="#BFBFBF", linewidth=0.55, alpha=0.8)
    ax.set_xlabel("训练轮数")
    ax.set_ylabel("平均奖励")
    ax.set_title("平均每步奖励", fontsize=10.5)
    ax.set_xlim(warmup_episode, agg["episode"].max())
    ax.legend(loc="lower right", fontsize=6.6)
    fig.text(
        0.5,
        -0.04,
        "注：横轴为训练轮数；图中略去经验池预热阶段，曲线为400轮滑动平均后的多随机种子均值。虚线标注DDQN-SLRF达到90%稳定奖励和进入稳定区间的位置。",
        ha="center",
        va="top",
        fontsize=6.4,
        color="#4D4D4D",
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    for suffix, kwargs in {".svg": {}, ".pdf": {}, ".png": {"dpi": 300}}.items():
        fig.savefig(OUT.with_suffix(suffix), bbox_inches="tight", **kwargs)
    plt.close(fig)


if __name__ == "__main__":
    main()
