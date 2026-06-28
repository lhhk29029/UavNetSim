from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "load_comparison_raw.csv"
OUT_DIR = ROOT / "figures"
OUT_BASENAME = OUT_DIR / "load_comparison_cn"

METHOD_ORDER = ["dsdv", "distance_greedy", "slrf_greedy", "ddqn_slrf"]
METHOD_LABELS = {
    "dsdv": "DSDV",
    "distance_greedy": "距离贪心",
    "slrf_greedy": "SLRF-Greedy",
    "ddqn_slrf": "RL-SLRF",
}
COLORS = {
    "dsdv": "#4D4D4D",
    "distance_greedy": "#9AA3AD",
    "slrf_greedy": "#0F4D92",
    "ddqn_slrf": "#B64342",
}
MARKERS = {"dsdv": "o", "distance_greedy": "s", "slrf_greedy": "^", "ddqn_slrf": "D"}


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
        df.groupby(["routing_protocol", "traffic_load_factor"], as_index=False, observed=False)[metric]
        .agg(["mean", "std"])
        .reset_index()
    )


def draw_metric(ax, df, metric, ylabel, panel_label, ylim=None):
    summary = aggregate(df, metric)
    load_ticks = sorted(df["traffic_load_factor"].unique())
    for method in METHOD_ORDER:
        rows = summary[summary["routing_protocol"] == method].sort_values("traffic_load_factor")
        ax.plot(
            rows["traffic_load_factor"],
            rows["mean"],
            color=COLORS[method],
            marker=MARKERS[method],
            markersize=3.8,
            linewidth=1.45,
            label=METHOD_LABELS[method],
        )
    ax.set_xlabel("业务负载倍率")
    ax.set_xticks(load_ticks)
    ax.set_xticklabels([f"{value:g}" for value in load_ticks])
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color="#E3E3E3", linewidth=0.6)
    ax.text(-0.15, 1.05, panel_label, transform=ax.transAxes, fontsize=8.8, fontweight="bold")
    if ylim:
        ax.set_ylim(*ylim)


def main():
    apply_style()
    df = pd.read_csv(RAW_CSV)
    df["avg_hop_delay_ms"] = df["e2e_delay_ms"] / np.maximum(df["hop_count"], 1e-9)

    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.1), constrained_layout=True)
    draw_metric(axes[0, 0], df, "pdr", "分组投递率 PDR/%", "a")
    draw_metric(axes[0, 1], df, "e2e_delay_ms", "平均端到端时延/ms", "b")
    draw_metric(axes[1, 0], df, "avg_hop_delay_ms", "平均每跳时延/ms", "c")
    draw_metric(axes[1, 1], df, "max_queue_length", "最大队列长度", "d")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.06))
    fig.text(
        0.5,
        -0.02,
        "注：业务负载倍率表示相对于默认泊松发包率的比例；曲线为3个随机种子下的均值。",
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
