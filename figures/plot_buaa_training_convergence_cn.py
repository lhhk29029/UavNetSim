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
OUT = ROOT / "figures" / "buaa_training_convergence_cn"

METHOD_ORDER = ["dqn", "ddqn", "dqn_slrf", "ddqn_slrf"]
METHOD_LABELS = {
    "dqn": "DQN",
    "ddqn": "DDQN",
    "dqn_slrf": "DQN-SLRF",
    "ddqn_slrf": "DDQN-SLRF",
}
COLORS = {
    "dqn": "#6B7280",
    "ddqn": "#9CA3AF",
    "dqn_slrf": "#C56A1A",
    "ddqn_slrf": "#0F4D92",
}
LINESTYLES = {
    "dqn": (0, (4, 2)),
    "ddqn": (0, (1.4, 1.4)),
    "dqn_slrf": (0, (6, 2)),
    "ddqn_slrf": "solid",
}


def apply_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["SimSun", "Microsoft YaHei", "Noto Sans CJK SC", "Arial", "DejaVu Sans"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 6.4,
        "axes.linewidth": 0.75,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.unicode_minus": False,
        "legend.frameon": False,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
    })


def smoothed_curves(df, window=400):
    if "avg_step_reward" not in df.columns:
        df = df.copy()
        df["avg_step_reward"] = df["reward"] / df["steps"].clip(lower=1)

    out = []
    for (algorithm, seed), part in df.groupby(["algorithm", "seed"]):
        part = part.sort_values("episode").copy()
        part["smooth_reward"] = part["avg_step_reward"].rolling(window=window, min_periods=1).mean()
        out.append(part[["algorithm", "episode", "smooth_reward"]])
    merged = pd.concat(out, ignore_index=True)
    return merged.groupby(["algorithm", "episode"])["smooth_reward"].mean().reset_index()


def main():
    apply_style()
    df = pd.read_csv(CSV)
    curves = smoothed_curves(df)
    summary = {row["algorithm"]: row for row in build_summary(df)}

    fig, ax = plt.subplots(figsize=(4.9, 3.0))
    for method in METHOD_ORDER:
        part = curves[curves["algorithm"] == method].sort_values("episode")
        if part.empty:
            continue
        part = part[part["episode"] >= 100]
        ax.plot(
            part["episode"],
            part["smooth_reward"],
            color=COLORS[method],
            linestyle=LINESTYLES[method],
            linewidth=1.55 if method == "ddqn_slrf" else 1.25,
            label=METHOD_LABELS[method],
        )

    main_metrics = summary.get("ddqn_slrf")
    if main_metrics:
        for key, label, color in [
            ("e90_episode", r"$E_{90}$", "#555555"),
            ("estable_episode", r"$E_{\mathrm{stable}}$", "#222222"),
        ]:
            x = main_metrics.get(key)
            if pd.notna(x):
                ax.axvline(x, color=color, linestyle=(0, (3, 2)), linewidth=0.8, alpha=0.75)
                ax.text(x + 35, 3.26, label, rotation=90, ha="left", va="top", fontsize=6.2, color=color)

    ax.set_xlim(100, int(curves["episode"].max()))
    ax.set_xlabel("训练轮数", labelpad=2)
    ax.set_ylabel("平均每步奖励", labelpad=2)
    ax.grid(axis="y", color="#E5E7EB", linewidth=0.55)
    ax.legend(loc="lower right", ncol=1, handlelength=2.2, fontsize=6.2, borderaxespad=0.4)
    fig.subplots_adjust(left=0.13, right=0.98, bottom=0.17, top=0.96)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(OUT.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(OUT.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(OUT.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
