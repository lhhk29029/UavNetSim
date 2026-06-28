from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "ddqn_slrf_comparison_raw.csv"
OUT_DIR = ROOT / "figures"
OUT_BASENAME = OUT_DIR / "ddqn_slrf_comparison_cn"

DENSITY_ORDER = ["low", "medium", "high"]
DENSITY_LABELS = {"low": "低遮挡", "medium": "中遮挡", "high": "高遮挡"}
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
MARKERS = {
    "dsdv": "o",
    "distance_greedy": "s",
    "slrf_greedy": "^",
    "ddqn_slrf": "D",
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
    plt.rcParams["font.size"] = 7.6
    plt.rcParams["axes.linewidth"] = 0.75
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False
    plt.rcParams["legend.frameon"] = False
    plt.rcParams["axes.unicode_minus"] = False


def aggregate(df, metric):
    return (
        df.groupby(["routing_protocol", "obstruction_density"], as_index=False, observed=False)[metric]
        .agg(["mean", "std"])
        .reset_index()
    )


def draw_metric(ax, df, metric, ylabel, panel_label, ylim=None):
    summary = aggregate(df, metric)
    x = np.arange(len(DENSITY_ORDER))
    for method in METHOD_ORDER:
        rows = summary[summary["routing_protocol"] == method].set_index("obstruction_density")
        if rows.empty:
            continue
        means = [rows.loc[d, "mean"] if d in rows.index else np.nan for d in DENSITY_ORDER]
        ax.plot(
            x,
            means,
            color=COLORS[method],
            marker=MARKERS[method],
            markersize=4.0,
            linewidth=1.45,
            label=METHOD_LABELS[method],
        )
    ax.set_xticks(x)
    ax.set_xticklabels([DENSITY_LABELS[d] for d in DENSITY_ORDER])
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color="#E3E3E3", linewidth=0.6)
    ax.text(-0.16, 1.05, panel_label, transform=ax.transAxes, fontsize=8.8, fontweight="bold")
    if ylim:
        ax.set_ylim(*ylim)


def main():
    apply_style()
    df = pd.read_csv(RAW_CSV)
    df["obstruction_density"] = pd.Categorical(
        df["obstruction_density"],
        categories=DENSITY_ORDER,
        ordered=True,
    )
    df["ack_timeout_rate"] = np.where(
        df["link_attempts"] > 0,
        df["link_failures"] / df["link_attempts"] * 100,
        0,
    )

    fig, axes = plt.subplots(2, 3, figsize=(9.4, 5.0), constrained_layout=True)
    draw_metric(axes[0, 0], df, "pdr", "分组投递率 PDR/%", "a", ylim=(20, 75))
    draw_metric(axes[0, 1], df, "e2e_delay_ms", "平均端到端时延/ms", "b")
    draw_metric(axes[0, 2], df, "ack_timeout_rate", "ACK超时率/%", "c", ylim=(0, 100))
    draw_metric(axes[1, 0], df, "link_success_rate", "观测链路成功率", "d", ylim=(0, 0.9))
    draw_metric(axes[1, 1], df, "avg_queue_length", "平均队列长度", "e")
    draw_metric(axes[1, 2], df, "max_queue_length", "最大队列长度", "f", ylim=(0, 6))

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.055))
    fig.text(
        0.5,
        -0.018,
        "注：曲线为3个随机种子下的均值；遮挡等级由城市建筑遮挡、动态链路中断、热点拥塞与DSDV路由表陈旧共同构成。",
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
