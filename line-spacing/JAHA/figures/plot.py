"""Reproduce Figures 1–3 from the archived images, coordinates and bin counts."""
import argparse
import csv
import hashlib
from pathlib import Path
import runpy
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import extract
import spacing as sp

BLUE, RUST, GREEN = "#2a78d6", "#c2571a", "#1d8a5a"
STYLE = {"axes.spines.top": False, "axes.spines.right": False,
         "axes.edgecolor": "#888", "axes.linewidth": .7,
         "xtick.color": "#444", "ytick.color": "#444"}


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def strips(folder):
    """The third accepted window on w018 starts 135 mm from the left edge."""
    row, = [r for r in extract.read("maps.csv") if r["key"].startswith("PHerc1667/")
            and "-w018_" in r["key"] and "2.399um" in r["key"]]
    photo = folder / row["key"].replace("/", "__")
    if hashlib.sha256(photo.read_bytes()).hexdigest() != row["sha256"]:
        raise ValueError(f"Unexpected image: {photo}")
    image, covered = extract.load(folder, row["key"])
    field = np.s_[:300, 675:900]
    a = image[field]
    profiles, centres = sp.strips(a, covered[field])
    spectra = sp.cross_spectrum(profiles, centres)
    i = np.unravel_index(spectra.argmax(), spectra.shape)[0]
    pitch = sp.peak(spectra[i])
    if len(centres) != 8 or round(pitch, 1) != 6.9:
        raise ValueError("Check the position and scale of the w018 window")
    y = np.arange(a.shape[0])
    mm = y * sp.PX
    height = len(y) * sp.PX
    window = np.hanning(len(y))
    tapered = profiles * window
    fig, (left, mid, right) = plt.subplots(
        1, 3, figsize=(7.2, 3.9), gridspec_kw={"width_ratios": [45, 30, 30]},
        constrained_layout=True)
    left.imshow(255 - np.clip((a - 25) * 2.2, 0, 255), cmap="gray",
                extent=[0, 45, height, 0], aspect="equal")
    for j in range(1, 8):
        left.axvline(j * 45 / 8, color=BLUE, lw=.6, alpha=.8)
    left.set(xlabel="mm along the line", ylabel="mm down the sheet", title="A  Ink map, eight strips")
    aligned = []
    for j, (q, centre) in enumerate(zip(tapered, centres)):
        v = q / np.maximum(window, .05)
        mid.plot(j + v / np.abs(tapered).max() * .28, mm, color="#333", lw=.6)
        aligned.append(np.interp(y - sp.SLOPES[i] * centre, y, v, left=0, right=0))
    mid.set(ylim=(height, 0), xlim=(-.7, 7.7), xticks=range(8), xlabel="strip",
            title="B  One profile per strip")
    mid.set_xticklabels(range(1, 9))
    mid.set_yticks([])
    v = np.mean(aligned, axis=0)
    right.plot(v / np.abs(v).max(), mm, color=BLUE, lw=1.3)
    phase = np.angle((v * window * np.exp(-2j * np.pi * mm / pitch)).sum())
    for y0 in np.arange((-phase / (2 * np.pi) * pitch) % pitch, height, pitch):
        right.axhline(y0, color=RUST, lw=.8, ls=(0, (4, 3)))
    right.set(ylim=(height, 0), xticks=[], yticks=[], title=f"C  Aligned mean, spacing {pitch:.1f} mm")
    right.spines["bottom"].set_visible(False)
    for axis in (left, mid, right):
        axis.title.set(fontsize=9, ha="left", x=0)
    return fig


def fragments():
    """The plotted photographic scales retain the precision of the original image key."""
    source = HERE / "fragments"
    marks = extract.read("row_marks.csv")
    fig, axes = plt.subplots(1, 5, figsize=(7.2, 3.2), constrained_layout=True,
                             gridspec_kw={"width_ratios": [30.8, 30.8, 33.2, 33.2, 20]})
    for j, tag, title, name, scale in (
            (0, "Fr143", "A  Paris 2 Fr. 143, photo", "PHerc. Paris 2 Fr. 143", 15.413858126015638),
            (2, "500P2", "C  500 P2, photo", "PHerc. 500 P2", 12.657448992986179),
            (4, "1667", "E  1667 Cr1 Fr3", "PHerc. 1667 Cr1 Fr3", 15.262287623143196)):
        ax = axes[j]
        with Image.open(source / f"photo_{tag}.png") as im:
            ax.imshow(im, cmap="gray", extent=[0, im.width / scale, im.height / scale, 0])
        for r in marks:
            if r["kind"] == "photo" and r["object"] == name and r["x1"]:
                if abs(float(r["px_per_mm"]) - scale) > 1e-6:
                    raise ValueError(f"Check photographic scale for {name}")
                ax.plot([float(r[k]) / scale for k in ("x1", "x2")],
                        [float(r[k]) / scale for k in ("y1", "y2")],
                        color=(BLUE, RUST, GREEN)["ABC".index(r["counter"])], lw=.8)
        ax.set_title(title, loc="left", fontsize=8)
    for j, tag, panel in [(1, "Fr143", "B"), (3, "500P2", "D")]:
        with Image.open(source / f"map_{tag}.png") as im:
            v = np.asarray(im, dtype=float)
        m = v > 0
        lo, hi = np.percentile(v[m], [20, 99])
        axes[j].imshow(255 * (1 - np.where(m, (v-lo)/(hi-lo), 0).clip(0, 1)), cmap="gray",
                       vmin=0, vmax=255, extent=[0, v.shape[1] * .2, v.shape[0] * .2, 0])
        axes[j].set_title(f"{panel}  Same, map from CT", loc="left", fontsize=8)
    for ax in axes:
        ax.set(xticks=[], yticks=[])
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_ylim(65, -1)
        ax.set_anchor("N")
        ax.plot([0, 10], [63.5, 63.5], color="#222", lw=1.5)
        ax.text(0, 62.7, "10 mm", fontsize=7)
    return fig


def histogram(page):
    table = rows(HERE / "bookrolls.csv")
    edges = np.array([float(r["left_mm"]) for r in table] + [float(table[-1]["right_mm"])])
    counts = np.array([int(r["rolls"]) for r in table])
    if counts.sum() != 233 or not np.array_equal(edges[1:], [float(r["right_mm"]) for r in table]):
        raise ValueError("Check bin limits or total number of rolls")
    if page:
        previous = sys.argv
        try:
            sys.argv = ["opened_rolls.py", str(page)]
            data = runpy.run_path(str(ROOT / "opened_rolls.py"))
        finally:
            sys.argv = previous
        values = [data["typical"](r["Line spacing"]) for r in data["rows"]
                  if "prose" in r["Type"].lower()]
        samples = [v for v in values if v]
        if len(samples) != 233 or not np.array_equal(np.histogram(samples, edges)[0], counts):
            raise ValueError("The saved web table differs from the archived counts")
    medians = {r["name"]: float(r["value"]) for r in rows(ROOT / "expected/summary.csv")}
    fig, ax = plt.subplots(figsize=(5.6, 2.9), constrained_layout=True)
    ax.hist(edges[:-1], bins=edges, weights=counts, color="#c9d3df", edgecolor="white")
    ax.set_ylim(0, counts.max() * 1.22)
    for scroll, label, color, side in (("0139", "PHerc. 139", BLUE, "right"),
                                       ("1667", "PHerc. 1667", RUST, "left")):
        x = medians[f"PHerc{scroll}: median mm"]
        ax.axvline(x, color=color, lw=1.8)
        ax.text(x + (-.1 if side == "right" else .1), counts.max() * 1.12,
                f"{label}\n{x:.1f} mm", ha=side, va="center", color="#222")
    ax.set(xlabel="Line spacing (mm)", ylabel="Opened prose rolls")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="A new folder for the plots")
    parser.add_argument("--maps", type=Path, default=HERE / "maps")
    parser.add_argument("--page", type=Path, help="Check all bin counts against a saved HTML table")
    parser.add_argument("--font", default="Arial", help="Installed font family")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    for i, (function, parameters) in enumerate(((strips, [args.maps]), (fragments, []),
                                                (histogram, [args.page])), 1):
        with plt.rc_context({"font.family": args.font, "font.size": 9, "savefig.dpi": 300,
                             **({} if i == 2 else STYLE)}):
            fig = function(*parameters)
            fig.savefig(args.out / f"Fig_{i}.png")
            plt.close(fig)


if __name__ == "__main__":
    main()
