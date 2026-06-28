"""Generate the paper figures for the graphsim DRL-routing result.

  fig_drl_convergence_cn - learning curve: DRL eval PDR vs episode (densely
                           sampled, real shape) + greedy/foresight references
  fig_drl_load_line_cn   - PDR vs traffic load (7 pts), all named methods
  fig_drl_obs_line_cn    - PDR vs obstruction prob (6 pts), all named methods
  fig_drl_ablation_cn    - feature ablation (removing rvel collapses DRL)
"""
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GS = ROOT / "graphsim"
OUT = ROOT / "figures"

# named methods: key -> (label, color, marker)
METHODS = {
    "drl":      ("本文方法 (DDQN)", "#B64342", "o"),
    "gpsr":     ("GPSR",          "#4C72B0", "^"),
    "olsr":     ("OLSR",          "#6B4C9A", "D"),
    "aodv":     ("AODV",          "#E0A030", "s"),
    "qrouting": ("Q-Routing",     "#5DA271", "v"),
}
LINE_ORDER = ["drl", "gpsr", "olsr", "aodv", "qrouting"]


def style():
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei",
                                       "Noto Sans CJK SC", "Arial", "DejaVu Sans"]
    plt.rcParams["svg.fonttype"] = "none"
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["font.size"] = 8.0
    plt.rcParams["axes.linewidth"] = 0.75
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False
    plt.rcParams["legend.frameon"] = False
    plt.rcParams["axes.unicode_minus"] = False


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    base = OUT / name
    # PNG first (the one we inspect); skip any format locked by an open viewer
    for suf, kw in {".png": {"dpi": 300}, ".svg": {}, ".pdf": {}}.items():
        try:
            fig.savefig(base.with_suffix(suf), bbox_inches="tight", **kw)
        except PermissionError:
            print("  WARN: %s locked (open in a viewer?), skipped" % base.with_suffix(suf).name)
    plt.close(fig)
    print("saved", base.with_suffix(".png"))


# ---- convergence -------------------------------------------------------
def _baseline_refs(rate=0.4, pg2b=0.08, seeds=range(7001, 7006)):
    """Live-compute GPSR / AODV reference PDR at the convergence regime so the
    reference lines carry the same named-algorithm labels as the comparison."""
    import statistics as st
    from graphsim.env import GraphEnv
    from graphsim.baselines import GPSRRouter, AODVRouter
    base = dict(sim_time=150.0, break_loss_prob=0.35)
    def run(maker):
        return st.mean([GraphEnv(60, seed=s, packet_rate=rate,
                                 topo_kwargs={"ge_p_g2b": pg2b}, **base).run(maker())["pdr"]
                        for s in seeds])
    return run(GPSRRouter), run(AODVRouter)


def fig_convergence():
    train_csv = GS / "ddqn_convergence_train.csv"
    eval_csv = GS / "ddqn_convergence_eval.csv"
    if train_csv.exists() and eval_csv.exists():
        from graphsim.plot_convergence import build_figure
        figure, _ = build_figure(
            train_csv,
            eval_csv,
            OUT / "fig_drl_convergence_three_panel",
            summary_csv=GS / "ddqn_convergence_summary.csv",
        )
        plt.close(figure)
        return
    txt = (GS / "_ddqn_convergence.csv").read_text(encoding="utf-8").splitlines()
    eps, pdr = [], []
    for line in txt:
        if line.startswith("#") or line.startswith("ep") or not line:
            continue
        a, b = line.split(",")
        eps.append(int(a)); pdr.append(float(b))
    gpsr, aodv = _baseline_refs()
    fig, ax = plt.subplots(figsize=(4.6, 3.2), constrained_layout=True)
    ax.plot(eps, pdr, color=METHODS["drl"][1], linewidth=1.7, label="本文方法 (DDQN)")
    ax.axhline(aodv, color=METHODS["aodv"][1], linestyle="--", linewidth=1.2, label="AODV")
    ax.axhline(gpsr, color=METHODS["gpsr"][1], linestyle=":", linewidth=1.2, label="GPSR")
    ax.set_xlabel("训练回合 (episode)")
    ax.set_ylabel("分组投递率 PDR/%")
    ax.set_title("DDQN 训练收敛曲线（评测场景 0.4/0.08）", fontsize=9)
    ax.grid(axis="y", color="#E6E6E6", linewidth=0.6)
    ax.legend(loc="lower right")
    save(fig, "fig_drl_convergence_cn")


# ---- comparison line charts -------------------------------------------
def _read_sweep(path):
    lines = (GS / path).read_text(encoding="utf-8").splitlines()
    header = lines[0].split(",")
    xs, data = [], {k: [] for k in header[1:]}
    for line in lines[1:]:
        parts = line.split(",")
        xs.append(float(parts[0]))
        for k, v in zip(header[1:], parts[1:]):
            data[k].append(float(v))
    return xs, data


def _read_long(path):
    """Long-format sweep: x,method,pdr,delay,hops,max_queue,avg_queue.
    Returns (xs sorted, metrics list, data[method][metric] aligned to xs)."""
    lines = (GS / path).read_text(encoding="utf-8").splitlines()
    header = lines[0].split(",")
    metrics = header[2:]
    xs = []
    data = {}
    for line in lines[1:]:
        if not line:
            continue
        parts = line.split(",")
        x = float(parts[0]); method = parts[1]
        if x not in xs:
            xs.append(x)
        data.setdefault(method, {m: {} for m in metrics})
        for m, v in zip(metrics, parts[2:]):
            data[method][m][x] = float(v)
    xs = sorted(xs)
    out = {meth: {m: [data[meth][m][x] for x in xs] for m in metrics} for meth in data}
    return xs, metrics, out


# (metric key, panel title/ylabel, panel tag)
PANELS = [
    ("pdr", "分组投递率 PDR/%", "a"),
    ("delay", "平均端到端时延 / s", "b"),
    ("max_queue", "最大队列长度 / 包", "c"),
]


def _panel_figure(path, xlabel, suptitle, name, xfmt="%g", xmax=None, note=None):
    xs, _, data = _read_long(path)
    if xmax is not None:
        keep = [i for i, x in enumerate(xs) if x <= xmax + 1e-9]
        sel = set(keep)
        xs2 = [xs[i] for i in keep]
        data = {m: {k: [v[i] for i in range(len(xs)) if i in sel] for k, v in mv.items()}
                for m, mv in data.items()}
        xs = xs2
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 3.2), constrained_layout=True)
    for ax, (mkey, ylab, tag) in zip(axes, PANELS):
        for key in LINE_ORDER:
            if key not in data:
                continue
            label, color, marker = METHODS[key]
            ax.plot(xs, data[key][mkey], color=color, marker=marker,
                    markersize=4.2, linewidth=1.5, label=label)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylab)
        ax.set_xticks(xs)
        ax.set_xticklabels([xfmt % x for x in xs], fontsize=6.6)
        ax.grid(axis="y", color="#E6E6E6", linewidth=0.6)
        ax.text(-0.16, 1.04, "(%s)" % tag, transform=ax.transAxes,
                fontsize=9, fontweight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.09))
    fig.suptitle(suptitle, y=1.16, fontsize=10)
    if note:
        fig.text(0.5, -0.04, note, ha="center", va="top", fontsize=6.6, color="#4D4D4D")
    save(fig, name)


def fig_load_line():
    _panel_figure("_sweep_load.csv", "业务负载（包/节点/秒）",
                  "不同业务负载下的多指标对比（遮挡概率 0.08）", "fig_drl_load_cn")


def fig_obs_line():
    _panel_figure("_sweep_obs.csv", "链路遮挡概率 (Gilbert-Elliott)",
                  "不同遮挡强度下的多指标对比（业务负载 0.4）", "fig_drl_obs_cn", xmax=0.18,
                  note="注：遮挡概率上限取 0.18（对应约 36% 链路瞬时阻断），超出此值为非现实极端工况。")


def fig_scale_line():
    _panel_figure("_sweep_scale.csv", "网络规模（无人机节点数，密度恒定）",
                  "不同网络规模下的多指标对比（负载 0.4 / 遮挡 0.08）",
                  "fig_drl_scale_cn", xfmt="%d")


# ---- ablation (line chart over traffic load) --------------------------
ABLATION_METHODS = {
    "full":        ("完整特征 (本文)",        "#B64342", "o", "-"),
    "nolearn":     ("本文·无学习 (固定权重)",  "#D88427", "s", "--"),
    "no_velocity": ("去相对速度特征",          "#7A1F1E", "X", "-"),
    "gpsr":        ("GPSR (参照)",            "#4C72B0", "^", ":"),
}
ABLATION_ORDER = ["full", "nolearn", "no_velocity", "gpsr"]


def fig_ablation():
    xs, data = _read_sweep("_sweep_ablation.csv")
    fig, ax = plt.subplots(figsize=(4.8, 3.4), constrained_layout=True)
    for key in ABLATION_ORDER:
        label, color, marker, ls = ABLATION_METHODS[key]
        ax.plot(xs, data[key], color=color, marker=marker, markersize=4.6,
                linewidth=1.6, linestyle=ls, label=label)
    ax.set_xlabel("综合业务负载（包/节点/秒）")
    ax.set_ylabel("分组投递率 PDR/%")
    ax.set_title("消融：相对速度特征 + 学习二者缺一不可", fontsize=9)
    ax.set_xticks(xs)
    ax.set_xticklabels(["%g" % x for x in xs])
    ax.grid(axis="y", color="#E6E6E6", linewidth=0.6)
    ax.legend(loc="best", fontsize=7.0)
    save(fig, "fig_drl_ablation_cn")


def fig_pareto():
    lines = (GS / "_pareto.csv").read_text(encoding="utf-8").splitlines()[1:]
    pts = {}
    for line in lines:
        if not line:
            continue
        name, pdr, delay = line.split(",")
        pts[name] = (float(delay), float(pdr))
    styles = {
        "DDQN(PDR优先)": ("#B64342", "o"),
        "DDQN(时延感知)": ("#D88427", "s"),
        "GPSR": ("#4C72B0", "^"),
        "OLSR": ("#6B4C9A", "D"),
        "AODV": ("#E0A030", "s"),
        "Q-Routing": ("#5DA271", "v"),
    }
    fig, ax = plt.subplots(figsize=(5.0, 3.8), constrained_layout=True)
    # tunable frontier between the two DDQN operating points
    if "DDQN(PDR优先)" in pts and "DDQN(时延感知)" in pts:
        xa, ya = pts["DDQN(时延感知)"]; xb, yb = pts["DDQN(PDR优先)"]
        ax.plot([xa, xb], [ya, yb], color="#B64342", linestyle="--", linewidth=1.2,
                zorder=1, label="本文可调前沿")
    for name, (dx, py) in pts.items():
        color, marker = styles.get(name, ("#333", "o"))
        ax.scatter([dx], [py], color=color, marker=marker, s=70, zorder=3,
                   edgecolor="white", linewidth=0.6)
        ax.annotate(name, (dx, py), textcoords="offset points", xytext=(7, 5),
                    fontsize=7.4, color=color)
    ax.annotate("理想方向", xy=(0.06, 0.93), xycoords="axes fraction", fontsize=7.2,
                color="#4D4D4D")
    ax.annotate("", xy=(0.02, 0.99), xytext=(0.14, 0.86), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="->", color="#4D4D4D", lw=1.0))
    ax.set_xlabel("平均端到端时延 / s（越左越好）")
    ax.set_ylabel("分组投递率 PDR/%（越高越好）")
    ax.set_title("PDR–时延权衡与可调前沿（负载 0.4 / 遮挡 0.08）", fontsize=9)
    ax.grid(color="#E6E6E6", linewidth=0.6)
    ax.legend(loc="lower right", fontsize=7.0)
    fig.text(0.5, -0.03, "注：所有方法时延均远小于 20 s 时限；两个 DDQN 运行点由奖励权重调节。",
             ha="center", va="top", fontsize=6.6, color="#4D4D4D")
    save(fig, "fig_drl_pareto_cn")


def fig_fairdelay():
    """PDR + matched (fair) delay vs load, from _matched_sweep.csv.
    Shows DRL keeps the PDR lead while its fair delay is competitive (beats OLSR,
    near GPSR/AODV) -- the raw-delay disadvantage was a survivorship artefact."""
    lines = (GS / "_matched_sweep.csv").read_text(encoding="utf-8").splitlines()[1:]
    xs, pdr, mdelay = [], {}, {}
    for line in lines:
        if not line:
            continue
        load, method, p, d = line.split(",")
        load = float(load)
        if load not in xs:
            xs.append(load)
        pdr.setdefault(method, {})[load] = float(p)
        mdelay.setdefault(method, {})[load] = float(d)
    xs = sorted(xs)
    sty = {  # csv key -> (label, color, marker)
        "ddqn": ("本文方法 (DDQN)", "#B64342", "o"),
        "gpsr": ("GPSR", "#4C72B0", "^"),
        "olsr": ("OLSR", "#6B4C9A", "D"),
        "aodv": ("AODV", "#5DA271", "v"),
    }
    order = ["ddqn", "gpsr", "olsr", "aodv"]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3), constrained_layout=True)
    for ax, (key_metric, ylab, tag) in zip(
            axes, [("pdr", "分组投递率 PDR/%", "a"), ("md", "公平时延（共投分组）/ s", "b")]):
        src = pdr if key_metric == "pdr" else mdelay
        for k in order:
            label, color, marker = sty[k]
            ax.plot(xs, [src[k][x] for x in xs], color=color, marker=marker,
                    markersize=4.4, linewidth=1.55, label=label)
        ax.set_xlabel("业务负载（包/节点/秒）")
        ax.set_ylabel(ylab)
        ax.set_xticks(xs); ax.set_xticklabels(["%g" % x for x in xs], fontsize=6.8)
        ax.grid(axis="y", color="#E6E6E6", linewidth=0.6)
        ax.text(-0.16, 1.04, "(%s)" % tag, transform=ax.transAxes, fontsize=9, fontweight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.10))
    fig.suptitle("投递率与公平时延（同一批共投分组，剔除幸存者偏差）", y=1.17, fontsize=10)
    save(fig, "fig_drl_fairdelay_cn")


def fig_ontime():
    """On-time delivery ratio vs deadline. DRL leads for realistic deadlines
    (>= ~5 s) -- a combined reliability+timeliness metric where DRL wins."""
    xs, data = _read_sweep("_ontime.csv")   # wide: deadline,drl,gpsr,olsr,aodv
    sty = {"drl": ("本文方法 (DRL)", "#B64342", "o"), "gpsr": ("GPSR", "#4C72B0", "^"),
           "olsr": ("OLSR", "#6B4C9A", "D"), "aodv": ("AODV", "#5DA271", "v")}
    fig, ax = plt.subplots(figsize=(5.0, 3.4), constrained_layout=True)
    ax.axvspan(5, max(xs), color="#F2F7F2", zorder=0)
    for k in ["drl", "aodv", "gpsr", "olsr"]:
        label, color, marker = sty[k]
        ax.plot(xs, data[k], color=color, marker=marker, markersize=4.2,
                linewidth=1.55, label=label)
    ax.set_xlabel("时限 D / s")
    ax.set_ylabel("按时投递率 / %（D 内送达÷总生成）")
    ax.set_title("按时投递率 vs 时限（负载 0.4 / 遮挡 0.08）", fontsize=9)
    ax.set_xticks(xs); ax.set_xticklabels(["%g" % x for x in xs], fontsize=6.8)
    ax.grid(axis="y", color="#E6E6E6", linewidth=0.6)
    ax.text(0.97, 0.05, "现实时限区（D≥5 s）\nDRL 领先全部基线", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=6.6, color="#3a6b3a")
    ax.legend(loc="upper left", fontsize=7.0)
    save(fig, "fig_drl_ontime_cn")


def fig_ctrlaux():
    """PDR vs control-plane unavailability ratio. Dual-mode stays robust while
    the centralized SDN-Dijkstra degrades as stale routes accumulate."""
    lines = (GS / "_ctrlaux.csv").read_text(encoding="utf-8").splitlines()[1:]
    xs, pdr = [], {}
    for line in lines:
        if not line:
            continue
        ratio, method, p, d = line.split(",")
        r = float(ratio) * 100
        if r not in xs:
            xs.append(r)
        pdr.setdefault(method, {})[r] = float(p)
    xs = sorted(xs)
    sty = {"dual": ("本文方法 (双模式)", "#B64342", "o"),
           "local": ("本文方法 (仅本地)", "#D88427", "s"),
           "sdn_dijkstra": ("SDN-Dijkstra", "#4C72B0", "^"),
           "gpsr": ("GPSR", "#5DA271", "v")}
    fig, ax = plt.subplots(figsize=(4.8, 3.4), constrained_layout=True)
    for k in ["dual", "local", "sdn_dijkstra", "gpsr"]:
        if k not in pdr:
            continue
        label, color, marker = sty[k]
        ax.plot(xs, [pdr[k][x] for x in xs], color=color, marker=marker,
                markersize=4.6, linewidth=1.6, label=label)
    ax.set_xlabel("控制辅助不可用比例 / %")
    ax.set_ylabel("分组投递率 PDR/%")
    ax.set_title("控制辅助短时不可用下的鲁棒性（负载 0.4 / 遮挡 0.08）", fontsize=9)
    ax.set_xticks(xs); ax.set_xticklabels(["%g" % x for x in xs])
    ax.grid(axis="y", color="#E6E6E6", linewidth=0.6)
    ax.legend(loc="best", fontsize=7.0)
    save(fig, "fig_drl_ctrlaux_cn")


def main():
    style()
    fig_convergence()
    fig_load_line()
    fig_obs_line()
    fig_scale_line()
    fig_fairdelay()
    fig_ctrlaux()
    fig_ablation()
    # fig_pareto()/fig_ontime() retained in code but excluded: the two DDQN
    # operating points are near-equal in PDR (no real tradeoff); on-time ratio is
    # deadline-dependent.


if __name__ == "__main__":
    main()
