"""Animated comparison: Pareto fronts (right) and the matching floor plans of two methods (left).

Run: python viz/extra/pareto_gif/pareto_gif.py
Output: outputs/extra/pareto_gif/
"""
import io
import json
import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "src" / "load_results.py").exists())
sys.path.insert(0, str(ROOT / "src"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shapely as sh
from matplotlib.lines import Line2D
from PIL import Image

from load_results import load_layouts, load_run

METHODS = [("deepseek-r1_32b", "DeepSeek-R1 32B", "#d62728"), ("gpt-oss_120b", "OpenAI gpt-oss 120B", "#ff8800"),
           ("cpsat", "Baseline: CP-SAT", "#000000")]
SCENARIOS = ["General", "Meeting", "Work"]
ZONES = {"WORK": "#f7e58b", "MEETING": "#8fb4de", "SUPPORT": "#9bd3ae", "SERVICE": "#f0a497", "CIRCULATION": "#d2d2d2"}
PAIRS = {"deepseek_vs_openai": ("deepseek-r1_32b", "gpt-oss_120b")}
STOPS, HOLD_MS = 5, 1600

plt.rcParams.update({"font.family": ["Arial", "sans-serif"], "font.size": 10})
structure = [sh.from_wkb(g) for g in json.loads((ROOT / "data/geom.json").read_text())["structure"]]


def sweep(front):
    """STOPS layouts evenly spaced along the front, from best area ratio fit to best rules score."""
    f = front.sort_values(["f2", "f1"])
    f = f[f.f1 < f.f1.cummin().shift(fill_value=np.inf)]  # keep strict improvements only
    return [f.index[i] for i in np.linspace(0, len(f) - 1, STOPS).round().astype(int)]


def draw_plan(ax, G):
    for _, d in G.nodes(data=True):
        room = sh.unary_union([p.buffer(0.06, join_style="mitre") for p in d["geom"]]).buffer(-0.06, join_style="mitre")
        for p in getattr(room, "geoms", [room]):
            ax.fill(*p.exterior.xy, fc=ZONES.get(d["cell_type"].name, "white"), ec="#444444", lw=0.9)
    for g in structure:
        for p in getattr(g, "geoms", [g]):
            ax.fill(*p.exterior.xy, fc="black", ec="black", lw=0.3, zorder=3)
    for u, v in G.edges():
        (x0, y0), (x1, y1) = G.nodes[u]["pos"][:2], G.nodes[v]["pos"][:2]
        ax.plot([x0, x1], [y0, y1], color="white", lw=1.1, zorder=4)
    for _, d in G.nodes(data=True):
        ax.add_patch(plt.Circle(d["pos"][:2], 0.16 * np.sqrt(d["area"]), fc=(1, 1, 1, 0.45), ec="white", lw=1.2, zorder=5))
    ax.set_aspect("equal")
    ax.axis("off")


runs = {m: load_run(m) for m, _, _ in METHODS}
layouts = {m: load_layouts(m) for m, _, _ in METHODS}
stops = {m: sweep(runs[m].pareto) for m, _, _ in METHODS}


def point(m, stop):
    row = runs[m].pareto.loc[stops[m][stop]]
    return np.array([row.f2, row.f1])


def frame(pair, stop, t=1.0):
    """Plans of one stop; t < 1 places the dots on the way from the previous stop (stop 0 follows the last one)."""
    fig = plt.figure(figsize=(12, 9), dpi=100, facecolor="white")
    ax = fig.add_axes([0.61, 0.24, 0.375, 0.5])
    shown = [x for x in METHODS if x[0] in pair or x[0] == "cpsat"]  # CP-SAT front always stays as reference
    for m, _, c in shown:
        h, f = runs[m].history, runs[m].pareto.sort_values("f2")
        ax.scatter(h.f2, h.f1, s=7, color="#c4c4c4", alpha=0.25, lw=0)
        ax.step(f.f2, f.f1, where="post", color=c, lw=1.1, alpha=0.7, zorder=3)
        ax.scatter(f.f2, f.f1, s=18, color=c, ec="white", lw=0.5, zorder=4)
    ax.set(xlim=(0, 0.15), ylim=(-100.8, -50), xticks=[0, 0.15], yticks=[-100, -50])
    ax.set_ylabel("rules score", fontsize=14, labelpad=-12)
    ax.yaxis.set_major_formatter(lambda y, _: f"{abs(y):.0f}")
    ax.set_xlabel("area ratio fit", fontsize=14, labelpad=-8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(handles=[Line2D([], [], color=c, marker="o", ms=5, label=n) for _, n, c in shown]
              + [Line2D([], [], color="#c4c4c4", marker="o", ls="", ms=4, label="All explored layouts")],
              loc="upper center", bbox_to_anchor=(0.48, -0.1), ncol=2, frameon=False, fontsize=12, columnspacing=1.2)
    for k, (m, name, c) in enumerate(x for x in METHODS if x[0] in pair):
        x0, target = 0.04 + 0.262 * k, point(m, stop)
        for s in range(3):
            y0 = 0.64 - 0.245 * s
            draw_plan(fig.add_axes([x0, y0, 0.25, 0.18]), layouts[m][stops[m][stop]][s])
            if k == 0:
                fig.text(0.022, y0 + 0.09, SCENARIOS[s], rotation=90, ha="center", va="center", fontsize=14, color="#333333")
        fig.text(x0 + 0.012, 0.85, name, fontsize=17, fontweight="bold", color="#222222")
        dot = target if t >= 1 else (1 - t) * point(m, stop - 1) + t * target
        ax.scatter(*dot, s=190, fc="white", ec=c, lw=2.6, zorder=6, clip_on=False)
        ax.scatter(*dot, s=50, color=c, zorder=7, clip_on=False)
    buf = io.BytesIO()
    fig.savefig(buf)
    plt.close(fig)
    return Image.open(buf).convert("RGB")


if __name__ == "__main__":
    out = ROOT / "outputs/extra/pareto_gif"
    out.mkdir(parents=True, exist_ok=True)
    for label, pair in PAIRS.items():
        frames, durations = [], []
        for r in range(STOPS):
            frames.append(frame(pair, r))
            durations.append(HOLD_MS)
            for t in (0.15, 0.5, 0.85):
                frames.append(frame(pair, (r + 1) % STOPS, t))
                durations.append(70)
        frames[8].save(out / f"preview_{label}.png")
        palette = frames[0].quantize(128, dither=0)
        frames = [f.quantize(palette=palette, dither=0) for f in frames]
        frames[0].save(out / f"{label}.gif", save_all=True, append_images=frames[1:], duration=durations, loop=0)
        print(label, frames[0].size, len(frames), sum(durations))
