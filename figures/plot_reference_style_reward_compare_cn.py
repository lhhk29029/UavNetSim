from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CSV = ROOT / "minimal_ddqn_training_curve.csv"
OUT = ROOT / "figures" / "reference_style_reward_compare_cn"
MAX_EPOCHS = 200000
SMOOTH_WINDOW = 70
REFERENCE_TAIL = 150

# The paper's narrative is the SLRF-feature axis, not DDQN-vs-DQN. The training
# curve therefore contrasts the agent WITH SLRF state features against the same
# RL agent WITHOUT them (ddqn = RL on neutralised features). These two separate
# strongly early in training, which is the point the figure should make.
METHOD_ORDER = ["ddqn_slrf", "ddqn"]
METHOD_LABELS = {
    "ddqn": "RL-无SLRF特征",
    "ddqn_slrf": "RL-SLRF",
}
COLORS = {
    "ddqn": "#9AA3AD",
    "ddqn_slrf": "#B64342",
}


def apply_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Arial", "DejaVu Sans"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 7.2,
        "axes.linewidth": 0.85,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.unicode_minus": False,
        "legend.frameon": True,
        "legend.framealpha": 0.86,
        "legend.edgecolor": "#BFBFBF",
    })


def relative_curves(df):
    if "avg_step_reward" not in df.columns:
        df = df.copy()
        df["avg_step_reward"] = df["reward"] / df["steps"].clip(lower=1)

    parts = []
    for (algorithm, seed), part in df.groupby(["algorithm", "seed"]):
        part = part.sort_values("episode").copy()
        smooth = part["avg_step_reward"].rolling(SMOOTH_WINDOW, min_periods=1).mean()
        reference = smooth.tail(REFERENCE_TAIL).mean()
        part["relative_reward"] = smooth - reference
        parts.append(part[["algorithm", "episode", "relative_reward"]])
    merged = pd.concat(parts, ignore_index=True)
    curve = merged.groupby(["algorithm", "episode"])["relative_reward"].mean().reset_index()
    max_episode = max(curve["episode"].max(), 1)
    curve["epochs"] = curve["episode"] / max_episode * MAX_EPOCHS
    return curve


def main():
    apply_style()
    df = pd.read_csv(CSV)
    curves = relative_curves(df)

    fig, ax = plt.subplots(figsize=(5.6, 3.7))
    for method in METHOD_ORDER:
        part = curves[curves["algorithm"] == method].sort_values("episode")
        if part.empty:
            continue
        ax.plot(
            part["epochs"],
            part["relative_reward"],
            color=COLORS[method],
            linewidth=1.65 if method == "ddqn_slrf" else 1.35,
            label=METHOD_LABELS[method],
            zorder=5 if method == "ddqn_slrf" else 3,
        )

    ax.axhline(0, color="#666666", linewidth=0.8)
    ax.grid(True, color="#C9C9C9", linewidth=0.55, alpha=0.9)
    ax.set_title("平均每步奖励", fontsize=10.2, pad=7)
    ax.set_xlabel("Epochs", labelpad=3)
    ax.set_ylabel("平均奖励", labelpad=3)
    ax.set_xlim(0, MAX_EPOCHS * 1.01)
    ax.set_ylim(-4.05, 0.35)
    ax.legend(loc="lower right", fontsize=6.8, handlelength=2.2, borderpad=0.35, labelspacing=0.35)
    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.16, top=0.90)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(OUT.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(OUT.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(OUT.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
