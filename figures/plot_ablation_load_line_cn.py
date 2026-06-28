from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "ablation_load_raw.csv"
OUT_DIR = ROOT / "figures"
OUT_BASENAME = OUT_DIR / "ablation_load_line_cn"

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
MARKERS = {"slrf_greedy": "^", "ddqn_noslrf": "s", "ddqn_slrf_nogate": "v", "ddqn_slrf": "D"}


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


def draw_metric(ax, df, metric, ylabel, panel_label, ylim=None, lower_is_better=False):
    summary = aggregate(df, metric)
    load_ticks = sorted(df["traffic_load_factor"].unique())
    for method in METHOD_ORDER:
        rows = summary[summary["routing_protocol"] == method].sort_values("traffic_load_factor")
        means = rows["mean"].to_numpy()
        best_idx = int(np.argmin(means) if lower_is_better else np.argmax(means))
        ax.plot(
            rows["traffic_load_factor"],
            means,
            color=COLORS[method],
            marker=MARKERS[method],
            markersize=4.4,
            linewidth=1.55,
            label=METHOD_LABELS[method],
        )
        ax.scatter(
            [rows["traffic_load_factor"].iloc[best_idx]],
            [means[best_idx]],
            color=COLORS[method],
            edgecolor="#000000",
            linewidth=0.55,
            s=24,
            zorder=4,
        )
    ax.set_xlabel("综合负载倍率")
    ax.set_xticks(load_ticks)
    ax.set_xticklabels([f"{value:g}" for value in load_ticks])
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color="#E3E3E3", linewidth=0.6)
    ax.text(-0.15, 1.05, panel_label, transform=ax.transAxes, fontsize=8.8, fontweight="bold")
    if ylim:
        ax.set_ylim(*ylim)


def build_figure():
    apply_style()
    df = pd.read_csv(RAW_CSV)
    df["ack_timeout_rate"] = np.where(
        df["link_attempts"] > 0,
        df["link_failures"] / df["link_attempts"] * 100,
        0,
    )

    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.35), constrained_layout=True)
    draw_metric(axes[0], df, "pdr", "分组投递率 PDR/%", "a")
    draw_metric(
        axes[1],
        df,
        "ack_timeout_rate",
        "ACK超时率/%",
        "b",
        lower_is_better=True,
    )
    draw_metric(axes[2], df, "link_success_rate", "观测链路成功率", "c")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.08))
    fig.text(
        0.5,
        -0.07,
        "注：综合负载倍率由泊松业务强度变化表示，实验固定为高遮挡城市场景；曲线为5个随机种子均值。",
        ha="center",
        va="top",
        fontsize=6.8,
        color="#4D4D4D",
    )
    return fig


def save_figure(fig, basename):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for suffix, kwargs in {".svg": {}, ".pdf": {}, ".png": {"dpi": 300}, ".tiff": {"dpi": 600}}.items():
        fig.savefig(basename.with_suffix(suffix), bbox_inches="tight", **kwargs)
    plt.close(fig)
    print(f"saved={basename.with_suffix('.png')}")


def main():
    save_figure(build_figure(), OUT_BASENAME)


if __name__ == "__main__":
    main()
