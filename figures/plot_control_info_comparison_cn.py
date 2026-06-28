from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "control_info_comparison_raw.csv"
OUT_DIR = ROOT / "figures"
OUT_BASENAME = OUT_DIR / "control_info_comparison_cn"

METHOD_ORDER = ["distance_greedy", "ddqn_noslrf", "ddqn_slrf_nodual", "ddqn_slrf"]
METHOD_LABELS = {
    "distance_greedy": "SDN-Dijkstra",
    "ddqn_noslrf": "Local-DDQN",
    "ddqn_slrf_nodual": "DDQN-SLRF-无双模式",
    "ddqn_slrf": "DDQN-SLRF",
}
COLORS = {
    "distance_greedy": "#9AA3AD",
    "ddqn_noslrf": "#7A7A7A",
    "ddqn_slrf_nodual": "#D88427",
    "ddqn_slrf": "#B64342",
}
MARKERS = {"distance_greedy": "s", "ddqn_noslrf": "o", "ddqn_slrf_nodual": "v", "ddqn_slrf": "D"}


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
        df.groupby(["routing_protocol", "control_info_unavailable_ratio"], as_index=False, observed=False)[metric]
        .agg(["mean", "std"])
        .reset_index()
    )


def draw_metric(ax, df, metric, ylabel, panel_label, ylim=None):
    summary = aggregate(df, metric)
    ticks = sorted(df["control_info_unavailable_ratio"].unique())
    for method in METHOD_ORDER:
        rows = summary[summary["routing_protocol"] == method].sort_values("control_info_unavailable_ratio")
        ax.plot(
            rows["control_info_unavailable_ratio"] * 100,
            rows["mean"],
            color=COLORS[method],
            marker=MARKERS[method],
            markersize=4.0,
            linewidth=1.5,
            label=METHOD_LABELS[method],
        )
    ax.set_xlabel("控制辅助不可用比例/%")
    ax.set_xticks([value * 100 for value in ticks])
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color="#E3E3E3", linewidth=0.6)
    ax.text(-0.15, 1.05, panel_label, transform=ax.transAxes, fontsize=8.8, fontweight="bold")
    if ylim:
        ax.set_ylim(*ylim)


def main():
    apply_style()
    df = pd.read_csv(RAW_CSV)
    df["packet_drop_rate"] = np.where(df["generated"] > 0, df["packet_drop_num"] / df["generated"] * 100, 0)

    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.1), constrained_layout=True)
    draw_metric(axes[0, 0], df, "pdr", "分组投递率 PDR/%", "a")
    draw_metric(axes[0, 1], df, "e2e_delay_ms", "平均端到端时延/ms", "b")
    draw_metric(axes[1, 0], df, "max_queue_length", "最大队列长度", "c")
    draw_metric(axes[1, 1], df, "packet_drop_rate", "数据包丢弃率/%", "d")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.06))
    fig.text(
        0.5,
        -0.02,
        "注：控制辅助不可用表示部分SDN全局链路状态被遮蔽；曲线为3个随机种子下的均值。",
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
