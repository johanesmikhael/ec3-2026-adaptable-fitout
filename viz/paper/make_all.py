"""Rebuild Table 3, Figure 4 and Figure 5 from results/paper into outputs/paper."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

from load_results import RUNS, load_layouts, load_run
from metric.paper_metrics import layout_metrics, pareto_metrics

OUT = ROOT / "outputs" / "paper"
COLORS = {
    "phi4_14b": "#1f77b4",
    "deepseek-r1_32b": "#d62728",
    "gpt-oss_120b": "#ff8800",
    "cpsat": "#000000",
}


def plot_pareto_fronts(runs):
    fig, ax = plt.subplots(figsize=(6, 5))
    for r in runs:
        ax.scatter(r.history["f2"], r.history["f1"], s=25, color=COLORS[r.name],
                   alpha=0.1, marker="+", linewidth=1)
    for r in runs:
        front = r.pareto.sort_values("f2")
        ax.scatter(front["f2"], front["f1"], s=30, color=COLORS[r.name],
                   edgecolor="white", linewidth=0.4, zorder=3)
        ax.step(front["f2"], front["f1"], where="post", color=COLORS[r.name], lw=1.2, alpha=0.9)
    ax.set(xlim=(0, 0.15), ylim=(-100, -50),
           xlabel="area ratio fit", ylabel="adjacency rules score")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{abs(y):g}"))
    ax.legend(handles=[Line2D([0], [0], color=COLORS[r.name], lw=2, label=r.name) for r in runs],
              title="Model", loc="upper right")
    ax.text(0.01, 1.01, "+ population   ○ Pareto points   — Pareto front",
            transform=ax.transAxes, fontsize=10, va="bottom")
    return fig


def plot_layout_metrics(df):
    fig, axes = plt.subplots(2, 1, figsize=(6, 4.5), sharex=True)
    for ax, column in zip(axes, ["shape_complexity", "cyclomatic_number"]):
        sns.boxplot(data=df, x="run", y=column, order=RUNS, ax=ax)
        ax.set(xlabel="", ylabel=column.replace("_", " "))
    counts = df["run"].value_counts()
    axes[1].set_xticks(range(len(RUNS)), [f"{r}\nn={counts[r]}" for r in RUNS])
    return fig


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="pastel")
    runs = [load_run(name) for name in RUNS]

    table = pareto_metrics(runs)
    table.to_csv(OUT / "table3_pareto_metrics.csv", index_label="run")
    print(table.round(3).to_string())

    plot_pareto_fronts(runs).savefig(OUT / "fig4_pareto_fronts.png", dpi=200, bbox_inches="tight")

    layouts = pd.concat([layout_metrics(n, load_layouts(n)) for n in RUNS], ignore_index=True)
    layouts.to_csv(OUT / "fig5_layout_metrics.csv", index=False)
    plot_layout_metrics(layouts).savefig(OUT / "fig5_layout_metrics.png", dpi=200, bbox_inches="tight")
    print(f"\nSaved to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
