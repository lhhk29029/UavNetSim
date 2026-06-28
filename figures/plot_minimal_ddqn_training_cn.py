from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "minimal_ddqn_training_curve.csv"
OUT = ROOT / "figures" / "minimal_ddqn_training_cn"


def apply_style():
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Noto Sans SC", "Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"]
    plt.rcParams["svg.fonttype"] = "none"
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["font.size"] = 7.2
    plt.rcParams["axes.linewidth"] = 0.75
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False
    plt.rcParams["legend.frameon"] = False
    plt.rcParams["axes.unicode_minus"] = False


def aggregate(df, metric, window=30):
    smoothed = []
    for seed, part in df.groupby("seed"):
        part = part.sort_values("episode").copy()
        part[metric] = part[metric].rolling(window=window, min_periods=1).mean()
        smoothed.append(part[["episode", metric]])
    merged = pd.concat(smoothed, ignore_index=True)
    grouped = merged.groupby("episode")[metric]
    return grouped.mean(), grouped.std().fillna(0.0)


def draw_panel(ax, df, metric, ylabel, label, scale=1.0):
    mean, std = aggregate(df, metric)
    x = mean.index.to_numpy()
    y = mean.to_numpy() * scale
    ax.plot(x, y, color="#0F4D92", linewidth=1.6)
    ax.grid(axis="y", color="#E6E6E6", linewidth=0.6)
    ax.set_xlabel("训练轮次")
    ax.set_ylabel(ylabel)
    ax.text(-0.12, 1.05, label, transform=ax.transAxes, fontsize=8.5, fontweight="bold")


def main():
    apply_style()
    df = pd.read_csv(CSV)
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.8), constrained_layout=True)
    axes = axes.ravel()
    draw_panel(axes[0], df, "reward", "平均回报", "a")
    draw_panel(axes[1], df, "avg_hop_delay_ms", "平均每跳时延/ms", "b")
    draw_panel(axes[2], df, "timeout_rate", "ACK 超时率/%", "c", scale=100.0)
    draw_panel(axes[3], df, "loss", "训练损失", "d")
    fig.text(
        0.5,
        -0.03,
        "注：曲线为30轮滑动平均；曲线为不同随机种子平均值。该图用于DDQN路由决策模块预训练收敛性验证。",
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
