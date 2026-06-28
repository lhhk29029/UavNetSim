from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "scale_comparison_raw.csv"
OUT_DIR = ROOT / "figures"
OUT_BASENAME = OUT_DIR / "scale_comparison_cn"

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
    plt.rcParams["font.size"] = 7.6
    plt.rcParams["axes.linewidth"] = 0.75
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False
    plt.rcParams["legend.frameon"] = False
    plt.rcParams["axes.unicode_minus"] = False


def aggregate(df, metric):
    return (
        df.groupby(["routing_protocol", "network_size"], as_index=False, observed=False)[metric]
        .agg(["mean", "std"])
        .reset_index()
    )


def draw_metric(ax, df, metric, ylabel, panel_label, ylim=None):
    summary = aggregate(df, metric)
    size_ticks = sorted(df["network_size"].unique())
    for method in METHOD_ORDER:
        rows = summary[summary["routing_protocol"] == method].sort_values("network_size")
        ax.plot(
            rows["network_size"],
            rows["mean"],
            color=COLORS[method],
            marker=MARKERS[method],
            markersize=3.8,
            linewidth=1.45,
            label=METHOD_LABELS[method],
        )
    ax.set_xlabel("UAV节点数")
    ax.set_xticks(size_ticks)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color="#E3E3E3", linewidth=0.6)
    ax.text(-0.15, 1.05, panel_label, transform=ax.transAxes, fontsize=8.8, fontweight="bold")
    if ylim:
        ax.set_ylim(*ylim)


def main():
    apply_style()
    df = pd.read_csv(RAW_CSV)

    fig, axes = plt.subplots(2, 3, figsize=(9.4, 5.0), constrained_layout=True)
    draw_metric(axes[0, 0], df, "pdr", "分组投递率 PDR/%", "a")
    draw_metric(axes[0, 1], df, "e2e_delay_ms", "平均端到端时延/ms", "b")
    draw_metric(axes[0, 2], df, "hop_count", "平均跳数", "c")
    draw_metric(axes[1, 0], df, "control_overhead_bits", "控制开销/bit", "d")
    draw_metric(axes[1, 1], df, "control_packets_per_delivered", "单位投递控制包数", "e")
    draw_metric(axes[1, 2], df, "max_queue_length", "最大队列长度", "f")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.055))
    fig.text(
        0.5,
        -0.018,
        "注：实验在中等遮挡和1.25倍业务负载下进行；曲线为3个随机种子下的均值。",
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
