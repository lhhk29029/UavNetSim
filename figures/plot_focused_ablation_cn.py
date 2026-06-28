from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "ablation_comparison_raw.csv"
OUT_DIR = ROOT / "figures"
OUT_BASENAME = OUT_DIR / "focused_ablation_cn"

METHOD_ORDER = ["slrf_greedy", "ddqn_noslrf", "ddqn_slrf_nogate", "ddqn_slrf"]
METHOD_LABELS = {
    "slrf_greedy": "SLRF-Greedy",
    "ddqn_noslrf": "DDQN-无SLRF特征",
    "ddqn_slrf_nogate": "DDQN-SLRF-无门控",
    "ddqn_slrf": "DDQN-SLRF",
}
COLORS = {
    "slrf_greedy": "#7A7A7A",
    "ddqn_noslrf": "#9AA3AD",
    "ddqn_slrf_nogate": "#D88427",
    "ddqn_slrf": "#B64342",
}


def apply_style():
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "Noto Sans SC",
        "Arial",
        "DejaVu Sans",
    ]
    plt.rcParams["svg.fonttype"] = "none"
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["font.size"] = 7.8
    plt.rcParams["axes.linewidth"] = 0.75
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False
    plt.rcParams["legend.frameon"] = False
    plt.rcParams["axes.unicode_minus"] = False


def aggregate(df, metric):
    return (
        df.groupby("routing_protocol", as_index=False, observed=False)[metric]
        .agg(["mean", "std"])
        .reset_index()
    )


def draw_bar(ax, df, metric, ylabel, panel_label, ylim=None, lower_is_better=False):
    summary = aggregate(df, metric).set_index("routing_protocol")
    x = np.arange(len(METHOD_ORDER))
    means = [summary.loc[method, "mean"] for method in METHOD_ORDER]
    stds = [summary.loc[method, "std"] for method in METHOD_ORDER]
    bars = ax.bar(
        x,
        means,
        color=[COLORS[method] for method in METHOD_ORDER],
        edgecolor="#333333",
        linewidth=0.45,
    )
    best_idx = int(np.argmin(means) if lower_is_better else np.argmax(means))
    bars[best_idx].set_edgecolor("#000000")
    bars[best_idx].set_linewidth(1.3)
    ax.set_xticks(x)
    ax.set_xticklabels([METHOD_LABELS[method] for method in METHOD_ORDER], rotation=18, ha="right")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color="#E3E3E3", linewidth=0.6)
    ax.text(-0.14, 1.05, panel_label, transform=ax.transAxes, fontsize=8.8, fontweight="bold")
    if ylim:
        ax.set_ylim(*ylim)


def main():
    apply_style()
    df = pd.read_csv(RAW_CSV)
    df = df[df["obstruction_density"] == "high"].copy()
    df["ack_timeout_rate"] = np.where(
        df["link_attempts"] > 0,
        df["link_failures"] / df["link_attempts"] * 100,
        0,
    )

    fig, axes = plt.subplots(1, 3, figsize=(9.0, 3.2), constrained_layout=True)
    draw_bar(axes[0], df, "pdr", "分组投递率 PDR/%", "a", ylim=(38, 64))
    draw_bar(axes[1], df, "ack_timeout_rate", "ACK超时率/%", "b", ylim=(64, 84), lower_is_better=True)
    draw_bar(axes[2], df, "link_success_rate", "观测链路成功率", "c", ylim=(0.17, 0.37))
    fig.text(
        0.5,
        -0.08,
        "注：消融实验截取高遮挡城市场景；柱为3个随机种子均值。",
        ha="center",
        va="top",
        fontsize=6.8,
        color="#4D4D4D",
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for suffix, kwargs in {".svg": {}, ".pdf": {}, ".png": {"dpi": 300}, ".tiff": {"dpi": 600}}.items():
        fig.savefig(OUT_BASENAME.with_suffix(suffix), bbox_inches="tight", **kwargs)
    plt.close(fig)
    print(f"saved={OUT_BASENAME.with_suffix('.png')}")


if __name__ == "__main__":
    main()
