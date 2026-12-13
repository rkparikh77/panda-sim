"""Figure and table from the results of learn.py: python -m panda_sim.report [results.json] [out_dir]."""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .learn import DATA, PHASES  # noqa: E402

SERIES = [("model", "learned model", "#257de0", "o"), ("classical", "classical: arm follows command exactly", "#f47230", "s"),
          ("persist", "nothing moves", "#00b894", "^"), ("lag", "classical with servo lag", "#6a4ce2", "D")]
# palette checked for colour-blind separation; marker shapes differ too
FLOOR = 0.01  # mm; smaller errors are drawn at the floor of the log axis


def summary(results, split, H, metric):
    """{series: (median, p90) arrays over phases}; the learned model is averaged over its training seeds."""
    out = {}
    for key, *_ in SERIES:
        names = [f"model{k}" for k in range(3)] if key == "model" else [key]
        get = lambda stat: np.mean([[results[f"{split}/H{H}/{n}/{p}"][f"{metric}_{stat}"] for p in PHASES] for n in names], 0)
        out[key] = (get("median"), get("p90"))
    return out


def figure(results, path, H=10, metric="block_mm"):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, (split, title) in zip(axes, (("test", "Held-out scenes, nominal physics"),
                                         ("shift", "Same scenes, shifted mass, friction and grip"))):
        data = summary(results, split, H, metric)
        for k, (key, label, color, marker) in enumerate(SERIES):
            x = np.arange(len(PHASES)) + (k - 1.5) * 0.18
            med, p90 = (np.maximum(v, FLOOR) for v in data[key])
            ax.vlines(x, med, p90, color=color, lw=2, alpha=0.45)
            ax.plot(x, med, marker, color=color, ms=7, mec="white", mew=1.5, label=label)
        ax.set_yscale("log")
        ax.set_xticks(range(len(PHASES)), PHASES)
        ax.set_title(title, fontsize=11, color="#191919", loc="left")
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors="#666666", length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#cccccc")
    axes[0].set_ylabel(f"block position error after {H / 50:.1f} s (mm)", color="#666666")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=9, loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, 0.05))
    fig.text(0.01, 0.01, f"Marker: median over rollouts. Line: up to the 90th percentile. Values under {FLOOR} mm are drawn "
             f"at {FLOOR}. Simulation only.", fontsize=8, color="#666666")
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def table(results, H=10):
    lines = ["| phase | rollouts | learned | classical with lag | classical, no lag | nothing moves | learned, shifted | "
             "lag, shifted | grasp point, learned | grasp point, lag |", "|---|---|---|---|---|---|---|---|---|---|"]
    nom, shift = summary(results, "test", H, "block_mm"), summary(results, "shift", H, "block_mm")
    ee = summary(results, "test", H, "ee_mm")
    for i, p in enumerate(PHASES):
        cell = lambda d, k: f"{d[k][0][i]:.2f} ({d[k][1][i]:.2f})"
        lines.append(f"| {p} | {results[f'test/H{H}/persist/{p}']['n']} | {cell(nom, 'model')} | {cell(nom, 'lag')} | "
                     f"{cell(nom, 'classical')} | {cell(nom, 'persist')} | {cell(shift, 'model')} | {cell(shift, 'lag')} | "
                     f"{cell(ee, 'model')} | {cell(ee, 'lag')} |")
    return "\n".join(lines)


if __name__ == "__main__":
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA / "results.json"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("docs")
    res = json.loads(src.read_text())
    for H in (10, 25):
        figure(res, out / f"contact_phase_error_H{H}.png", H)
        print(f"\nH = {H} steps. Median (90th percentile) block position error, mm; last two columns grasp-point error\n")
        print(table(res, H))
