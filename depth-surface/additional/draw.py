"""Check the numbers in Table S5 or draw Figure 7 in a new directory."""
import argparse
import csv
from pathlib import Path
import re


HERE = Path(__file__).resolve().parent
CASES = [
    ("S1 − S0", "Change padding rule", "Separate scales"),
    ("J1 − S1", "Share the scale", "Measured samples only"),
    ("J1 − S0", "Combined change", "From first to last setting"),
]


def read_contrasts(folder):
    """Match the printed intervals to all 12 paired contrasts before plotting."""
    supplement = (folder / "Supplement.md").read_text(encoding="utf-8")
    headings = list(re.finditer(r"(?m)^Table S5\.[ \t]+.*$", supplement))
    if len(headings) != 1:
        raise ValueError("Expected one Table S5 caption")
    table = supplement[headings[0].end():].lstrip()
    block = re.match(r"(?:\|[^\n]*\|[ \t]*(?:\n|$))+", table)
    if not block:
        raise ValueError("Table S5 is missing")
    lines = [[s.strip() for s in r.strip().strip("|").split("|")]
             for r in block.group().splitlines()]
    if len(lines) != 8 or lines[0] != ["Difference", "PHerc. 841", "PHerc. 1447"]:
        raise ValueError("Unexpected columns or number of rows in Table S5")

    path = folder / "normalisation/statistics/contrasts.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        contrasts = list(csv.DictReader(stream))
    reference = {}
    for row in contrasts:
        key = (row["contrast"].replace("-", " − "), row["scroll"])
        values = [float(row[k]) for k in ("estimate", "lower", "upper")]
        reference[key] = "{:+.4f} [{:+.4f}, {:+.4f}]".format(*values).replace("-", "−")
    if len(reference) != 12 or len(contrasts) != 12:
        raise ValueError("Expected 12 unique contrasts")

    rows = {}
    for name, first, second in lines[2:]:
        if name in rows:
            raise ValueError(f"Duplicate row in Table S5: {name}")
        rows[name] = []
        for sc, cell in zip(("0841", "1447"), (first, second)):
            if cell != reference.get((name, sc)):
                raise ValueError(f"Table S5 differs from contrasts.csv for {name}, {sc}")
            values = tuple(map(float, re.findall(r"[-+]\d+\.\d+", cell.replace("−", "-"))))
            mean, low, high = values
            if not low < mean < high:
                raise ValueError(f"Invalid interval in Table S5 for {name}, {sc}")
            rows[name].append(values)
    if any(key not in rows for key, _, _ in CASES):
        raise ValueError("One of the three plotted contrasts is missing")
    return rows


def plot(rows, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator

    output.mkdir(parents=True, exist_ok=False)
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none",
                         "svg.hashsalt": "paired", "axes.unicode_minus": True})
    fig = plt.figure(figsize=(7.1, 3.55), facecolor="white")
    ax = fig.add_axes([.338, .175, .525, .653])
    ink, gray = "#152f43", "#445b69"
    colors = ["#006f70", "#b33e14"]
    ax.set(xlim=(-.035, .025), ylim=(-.5, 2.5), yticks=[])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.xaxis.set_major_locator(FixedLocator([-.03, -.02, -.01, 0, .01, .02]))
    ax.set_xticklabels(["−0.03", "−0.02", "−0.01", "0", "+0.01", "+0.02"])
    ax.tick_params(axis="x", labelsize=9.7, colors=gray, length=0, pad=4)
    ax.grid(axis="x", color="#dfE6EB", linewidth=.7, zorder=0)
    ax.axvline(0, color="#354e60", lw=1, zorder=2.5)
    for y in (.5, 1.5):
        ax.axhline(y, xmin=-.6, xmax=1.22, color="#dde4e8", lw=.8, zorder=3, clip_on=False)

    for i, (key, name, detail) in enumerate(CASES):
        y = 2 - i
        ax.text(-.601, y + .135, name, transform=ax.get_yaxis_transform(), ha="left",
                va="center", fontsize=10.4, fontweight="bold", color=ink)
        ax.text(-.601, y - .150, detail, transform=ax.get_yaxis_transform(), ha="left",
                va="center", fontsize=9.6, color=gray)
        for j, (mean, lo, hi) in enumerate(rows[key]):
            yy = y + .154 - j * .308
            ax.errorbar(mean, yy, xerr=[[mean - lo], [hi - mean]], fmt="os"[j], mfc=colors[j],
                        mec="white", mew=.7, markersize=7.6, elinewidth=1.65,
                        capsize=3.0, ecolor=colors[j], zorder=4)
            ax.text(1.217, yy, f"{mean:+.4f}".replace("-", "−"), transform=ax.get_yaxis_transform(),
                    ha="right", va="center", color=colors[j], fontsize=10.5, fontweight="bold")
    fig.text(.021, .915, "Change in the AUC gain", fontsize=13.0, fontweight="bold", color=ink)
    for j, (loc, sc) in enumerate(zip([.571, .780], ["841", "1447"])):
        ax.plot(loc, .93, marker="os"[j], transform=fig.transFigure, ms=6.7,
                color=colors[j], clip_on=False)
        fig.text(loc + .019, .915, "PHerc. " + sc, fontsize=10.3, fontweight="bold", color=colors[j])
    fig.text(.025, .034, "Gain = sheet AUC − tangent AUC. Lines give paired 95% intervals.",
             fontsize=10.1, color=ink)
    for ext in ("svg", "png"):
        fig.savefig(output / ("figure7." + ext), dpi=300, metadata={"Date": None} if ext == "svg" else {})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=HERE.parents[1],
                        help="Directory containing depth-surface")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-only", action="store_true", help="Check numbers without Matplotlib")
    mode.add_argument("--out", type=Path, help="New directory for figure7.png and figure7.svg")
    args = parser.parse_args()
    rows = read_contrasts(args.archive / "depth-surface")
    print("PASS. All 12 contrasts in Table S5 match contrasts.csv, including the six in Figure 7.")
    if args.out:
        plot(rows, args.out)
        print("Wrote figure7.png and figure7.svg.")


if __name__ == "__main__":
    main()
