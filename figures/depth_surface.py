"""Rebuild Figures 1–4 of Depth and Surface from the depth-registration tables.

Run python3 -I -B figures/depth_surface.py OUTPUT_DIR
Use --tables DIR to plot a new run with roll/ and fragment/ subdirectories.
"""
import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

DEFAULT_TABLES = Path(__file__).resolve().parents[1] / "depth-registration" / "expected"
FIELDS = [("nu", "ν"), ("nu2", "ν₂")]


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def values(rows, key):
    return np.array([float(row[key]) for row in rows])


def save(fig, target, dpi, **kwargs):
    fig.savefig(target, dpi=dpi, facecolor="white", **kwargs)
    plt.close(fig)


def roll(tables, output):
    ink, soft, pale = "#172F42", "#486477", "#D3E1E9"
    blue, red, green = "#225F9D", "#B74619", "#03786F"
    plt.rcParams.update({
        "text.color": ink, "axes.labelcolor": ink, "xtick.color": soft,
        "ytick.color": soft, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": pale, "font.size": 10.8, "axes.titlesize": 12.5,
        "axes.titleweight": "bold", "axes.titlepad": 11, "axes.axisbelow": True,
        "figure.facecolor": "white", "legend.frameon": False,
    })
    rows = [r for r in read(tables / "table2.csv") if r["window"] != "roll_mean"]
    windows = [r["window"] for r in rows]
    labels = ["343P" if w == "343" else w for w in windows]
    y = np.arange(len(rows) - 1, -1, -1)
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.2))
    for ax, target, title in zip(axes, "FL", ["A    Fixed target", "B    Local target"]):
        ax.set_title(title, loc="left")
        ax.axhspan(-.48, .48, color="#F0F5F7")
        ax.set_yticks(y, labels)
        ax.set_xlim(0, 1.02)
        ax.set_ylim(-.48, len(rows) - .48)
        ax.grid(axis="x", color=pale, alpha=.72)
        fixed, local = [values(rows, "r" + source + target) for source in "FL"]
        ax.hlines(y, fixed, local, color="#95ACBA", lw=2)
        ax.plot(fixed, y, "o", color=blue, ms=8, label="Fixed source")
        ax.plot(local, y, "s", color=red, ms=7, label="Local source")
        ax.set_xlabel("Pearson correlation")
    fig.subplots_adjust(wspace=.31, bottom=.18)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center",
               bbox_to_anchor=(.5, -.145), ncol=2)
    save(fig, output / "figure1.png", 330, bbox_inches="tight", pad_inches=.05)

    shuffle = {r["window"]: r for r in read(tables / "figure2a.csv")}
    gaps = values([shuffle[w] for w in windows], "gap")
    storage = read(tables / "figure2b.csv")
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.95, 2.52))
    left.set_title("A    Shuffled target sites", loc="left")
    left.barh(y, gaps, color=[green if t >= .1 else "#A6B6BF" for t in gaps], height=.56)
    left.set_yticks(y, labels)
    left.set_xlim(0, .3)
    left.set_xticks([0, .1, .2, .3])
    left.axvline(.10, color=red, ls="--", lw=1.5)
    left.set_xlabel("Gain in r from sharing offsets")
    for step, colour, marker in [(5, blue, "o"), (10, red, "s"), (20, green, "^")]:
        rows = [r for r in storage if int(r["step"]) == step]
        widths = values(rows, "width")
        right.plot(widths, 100 * values(rows, "max_NRMSE"), color=colour,
                   marker=marker, label=f"{step} µm", ms=5)
    right.set_xlabel("Retained half-width (µm)")
    right.set_ylabel("Worst error (%)")
    right.set_yticks([0, 20, 40, 60])
    right.set_xticks(widths[::2])
    right.axhline(10, color=soft, ls="--", lw=1.3)
    right.legend(ncol=3, loc="lower left", bbox_to_anchor=(-.05, .989),
                 fontsize=9.6, handlelength=1.4, columnspacing=1.0)
    right.set_title("B    Recovering the original band", loc="left", pad=30)
    fig.subplots_adjust(wspace=.36)
    save(fig, output / "figure2.png", 330, bbox_inches="tight", pad_inches=.05)


def strips(tables, output):
    navy, grey, pale = "#102c43", "#42596a", "#dbe4ea"
    teal, orange = "#007c7e", "#b64923"
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "axes.titlesize": 12, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.titlepad": 9, "text.color": navy,
        "axes.labelcolor": navy, "axes.edgecolor": pale, "xtick.color": grey,
        "ytick.color": grey, "font.size": 11,
    })
    rows = read(tables / "figure3.csv")
    fig = plt.figure(figsize=(12.7, 7.15))
    fig.text(.025, .985, "Re-estimating the boundary reversed the measured response",
             fontsize=18, weight="bold", va="top")
    fig.text(.025, .920, "PHerc. 500P2, 9.362 µm. A positive Gaussian signal was added "
             "along the original CT boundary on unmarked papyrus.",
             fontsize=11.2, color=grey, va="top")
    for j, (field, label) in enumerate(FIELDS):
        ax = fig.add_axes([.081 + j*.48, .245, .403, .49])
        items = [r for r in rows if r["field"] == field]
        x, y = values(items, "fixed"), values(items, "refit")
        ax.set_title(f"Field {label}   ·   {(y < 0).sum()} of {len(y)} responses turned negative",
                     pad=12, fontsize=11.6)
        for u, v in zip(x, y):
            ax.plot([0, 1], [u, v], color="#9aaeb9", alpha=.65, lw=.86)
        ax.scatter(np.zeros_like(x), x, s=25, color=teal, edgecolors="white", lw=.55, zorder=3)
        ax.scatter(np.ones_like(y), y, s=28, color=np.where(y < 0, orange, teal),
                   edgecolors="white", lw=.55, zorder=3)
        for i, series in enumerate([x, y]):
            val = np.median(series)
            colour = orange if val < 0 else teal
            ax.plot([i-.066, i+.066], [val, val], color=colour, lw=2.5, zorder=4)
            ax.text(i+.09 if i else i-.09, val, f"{val:+.2f}".replace("-", "−"),
                    va="center", ha="left" if i else "right", color=colour,
                    weight="bold", fontsize=12)
        ax.set_xlim(-.35, 1.35)
        ax.set_ylim(-6.3, 7.7)
        ax.set_xticks([0, 1], ["Fixed boundary", "Re-estimated"])
        if not j:
            ax.set_ylabel("Change in U (CT units)")
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.grid(axis="y", color=pale, linewidth=.7)
        ax.axhline(0, color="#537080", lw=1)
        ax.set_axisbelow(True)
    notes = [
        "Each line links measurements on one unmarked strip. Colored numbers are medians. Added amplitude 10 intensity units, σ = 8 µm.",
        "U is the central intensity minus the mean of two flanking depth intervals. Values show U after the addition minus U before it.",
        "The imposed signal is an estimator check. No ink chemistry is assumed. Vesuvius Challenge, Biblioteca Nazionale di Napoli, ESRF.",
    ]
    for i, note in enumerate(reversed(notes)):
        fig.text(.025, .012 + i*.038, note, fontsize=10, color=grey)
    save(fig, output / "figure3.png", 180, bbox_inches="tight", pad_inches=.16)


def stripes(tables, output):
    dark, sub, grey = "#102d41", "#446074", "#d4e0e6"
    colours = ["#007880", "#bd4117"]
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "axes.titlesize": 13, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.titlepad": 9, "text.color": dark,
        "axes.labelcolor": dark, "axes.edgecolor": grey, "xtick.color": sub,
        "ytick.color": sub, "font.size": 11, "axes.spines.right": False,
        "axes.spines.top": False,
    })
    rows = read(tables / "figure4.csv")
    fig = plt.figure(figsize=(12.7, 6.35))
    fig.text(.024, .935, "Dependence of the measurement error on stripe width",
             size=18, weight="bold")
    fig.text(.024, .872, "PHerc. 500P2, 9.362 µm CT. The first three rows add a bright layer. "
             "The last row shifts the CT profile alone.", size=11.6, color=sub)
    markers = [Line2D([0], [0], marker="D", ms=7, lw=0, c=c) for c in colours]
    fig.legend(markers, ["Original boundary", "Refitted boundary"], ncol=2,
               frameon=False, bbox_to_anchor=(.5, .844), loc="upper center", fontsize=11.2)
    for k, (field, label) in enumerate(FIELDS):
        ax = fig.add_axes([.155 + k*.432, .248, .369, .441])
        ax.set_ylim(3.54, -.58)
        ax.set_xlim(-7, 17)
        ax.axhspan(2.5, 3.54, color="#edf2f5")
        ax.axvline(0, color="#688094", lw=1.1)
        ax.set_xticks([-6, -3, 0, 3, 6, 9, 12, 15])
        ax.grid(axis="x", lw=.6, color=grey)
        ax.set_axisbelow(True)
        ax.set_yticks(range(4))
        ax.tick_params(length=0, pad=6)
        labels = ["144 µm", "72 µm", "36 µm", "2 µm shift"]
        ax.set_yticklabels([" "]*4 if k else labels, fontsize=11.75, color=dark)
        ax.spines[["left", "bottom"]].set_visible(False)
        for j, width in enumerate(["144", "72", "36", "shift"]):
            items = [r for r in rows if r["field"] == field and r["width"] == width]
            for i, key in enumerate(["fixed", "refit"]):
                x = values(items, key)
                y = j + [-.148, .148][i]
                jitter = .045 * np.sin(np.arange(len(x)) * 2.4)
                ax.scatter(x, y + jitter, color=colours[i], s=22, alpha=.52, lw=0, zorder=3)
                ax.scatter(np.median(x), y, marker="D", color=colours[i], s=80,
                           edgecolor="white", linewidth=1, zorder=4)
        ax.set_title(f"Field {label}   ·   {len(items)} pairs", pad=9)
        ax.set_xlabel("Change in contrast, a.u.", labelpad=7)
    fig.text(.024, .098, "Dots represent pairs of unlabelled strips. Diamonds show medians. "
             "Contrast is relative to adjacent depths and the other strip.", size=10.6, color=sub)
    wide = [r for r in rows if r["width"] == "144"]
    flips = sum(int(r["flip"]) for r in wide)
    fig.text(.024, .048, f"At 144 µm, refitting reversed the response in {flips} of {len(wide)} pairs. "
             "A shift alone also raised the response at the original boundary.",
             size=10.6, color=dark, weight="bold")
    save(fig, output / "figure4.png", 204)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tables", type=Path, default=DEFAULT_TABLES)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for draw in (roll, strips, stripes):
        with plt.rc_context():
            plt.rcdefaults()
            draw(args.tables / ("roll" if draw is roll else "fragment"), args.output)
