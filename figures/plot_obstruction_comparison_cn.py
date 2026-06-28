from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "obstruction_comparison_raw.csv"
OUT_DIR = ROOT / "figures"
OUT_BASENAME = OUT_DIR / "obstruction_comparison_cn"

DENSITY_ORDER = ["low", "medium", "high"]
DENSITY_LABELS = {"low": "低遮挡", "medium": "中遮挡", "high": "高遮挡"}
METHOD_ORDER = ["dsdv", "distance_greedy", "slrf_greedy"]
METHOD_LABELS = {
    "dsdv": "DSDV",
    "distance_greedy": "距离贪心",
    "slrf_greedy": "SLRF-Greedy",
}
COLORS = {
    "dsdv": "#4D4D4D",
    "distance_greedy": "#9AA3AD",
    "slrf_greedy": "#0F4D92",
}
MARKERS = {"dsdv": "o", "distance_greedy": "s", "slrf_greedy": "^"}


def apply_cn_journal_style():
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = [
        "Noto Sans SC",
        "Microsoft YaHei",
        "SimHei",
        "Arial",
        "DejaVu Sans",
    ]
    plt.rcParams["svg.fonttype"] = "none"
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["font.size"] = 7.2
    plt.rcParams["axes.linewidth"] = 0.75
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False
    plt.rcParams["xtick.major.width"] = 0.7
    plt.rcParams["ytick.major.width"] = 0.7
    plt.rcParams["xtick.major.size"] = 3
    plt.rcParams["ytick.major.size"] = 3
    plt.rcParams["legend.frameon"] = False
    plt.rcParams["axes.unicode_minus"] = False


def aggregate(df, metric):
    grouped = (
        df.groupby(
            ["routing_protocol", "obstruction_density"],
            as_index=False,
            observed=False,
        )[metric]
        .agg(["mean", "std"])
        .reset_index()
    )
    return grouped


def metric_series(summary, method, metric):
    rows = summary[summary["routing_protocol"] == method].set_index("obstruction_density")
    means = [rows.loc[d, "mean"] for d in DENSITY_ORDER]
    stds = [rows.loc[d, "std"] for d in DENSITY_ORDER]
    return np.asarray(means, dtype=float), np.asarray(stds, dtype=float)


def draw_metric(ax, df, metric, ylabel, panel_label, ylim=None):
    summary = aggregate(df, metric)
    x = np.arange(len(DENSITY_ORDER))
    for method in METHOD_ORDER:
        means, stds = metric_series(summary, method, metric)
        ax.plot(
            x,
            means,
            color=COLORS[method],
            marker=MARKERS[method],
            markersize=4.2,
            linewidth=1.5,
            label=METHOD_LABELS[method],
        )
    ax.set_xticks(x)
    ax.set_xticklabels([DENSITY_LABELS[d] for d in DENSITY_ORDER])
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color="#E6E6E6", linewidth=0.6)
    ax.text(
        -0.16,
        1.05,
        panel_label,
        transform=ax.transAxes,
        fontsize=8.5,
        fontweight="bold",
        ha="left",
        va="bottom",
    )
    if ylim:
        ax.set_ylim(*ylim)


def main():
    if not RAW_CSV.exists():
        raise FileNotFoundError(f"Missing source data: {RAW_CSV}")

    apply_cn_journal_style()
    df = pd.read_csv(RAW_CSV)
    df["obstruction_density"] = pd.Categorical(
        df["obstruction_density"],
        categories=DENSITY_ORDER,
        ordered=True,
    )

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.9), constrained_layout=True)
    draw_metric(axes[0, 0], df, "pdr", "分组投递率 PDR/%", "a", ylim=(35, 92))
    draw_metric(axes[0, 1], df, "e2e_delay_ms", "平均端到端时延/ms", "b")
    draw_metric(axes[1, 0], df, "link_success_rate", "观测链路成功率", "c", ylim=(0, 1.08))
    draw_metric(axes[1, 1], df, "ack_timeout_num", "ACK 超时次数", "d")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.5, 1.04),
        handlelength=2.0,
        columnspacing=1.8,
    )
    fig.text(
        0.5,
        -0.02,
        "注：点为3个随机种子的均值；当前结果用于仿真环境修正阶段的小规模验证。",
        ha="center",
        va="top",
        fontsize=6.6,
        color="#4D4D4D",
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for suffix, kwargs in {
        ".svg": {},
        ".pdf": {},
        ".png": {"dpi": 300},
        ".tiff": {"dpi": 600},
    }.items():
        fig.savefig(OUT_BASENAME.with_suffix(suffix), bbox_inches="tight", **kwargs)
    plt.close(fig)


if __name__ == "__main__":
    main()
