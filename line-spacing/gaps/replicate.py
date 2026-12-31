"""Reproduce the masked gaps from original display images and manual coordinates."""

from pathlib import Path
import argparse, math, csv, sys, hashlib, collections, tempfile, shutil
import numpy as np
from PIL import Image

BASE = Path(__file__).resolve().parent
D = BASE.parent
sys.path.insert(0, str(D))
import spacing as sp


def read(f):
    with (D / f).open(newline="", encoding="utf-8") as h:
        return list(csv.DictReader(h))


def save(f, rows):
    with f.open("w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def runs(marks, tolerance):
    # A triple is admissible only if no other admissible triple uses any of its marks.
    points = sorted((y, label) for label, seq in marks.items() for y in seq)
    triples = []
    for i in range(len(points) - 2):
        chunk = points[i : i + 3]
        if len({v for y, v in chunk}) == 3 and chunk[-1][0] - chunk[0][0] <= tolerance:
            triples.append(i)
    used = collections.Counter(j for i in triples for j in range(i, i + 3))
    answer = []
    prev = -5
    for i in triples:
        if any(used[j] != 1 for j in range(i, i + 3)):
            continue
        if i != prev + 3:
            answer.append([])
        answer[-1].append(points[i + 1][0])
        prev = i
    return answer


def spectrum(crop, scale):
    if len(crop) / scale < 12:
        return None
    factor = 1 / (scale * sp.PX)
    size = tuple(round(n * factor) for n in crop.shape[::-1])
    a = np.array(
        Image.fromarray(crop.astype("f")).resize(size, Image.Resampling.BOX), float
    )
    p, c = sp.strips(a, np.ones_like(a, dtype=bool))
    if len(c) < 6:
        return None
    return sp.cross_spectrum(p, c)


def from_pixels(image, upper, lower, scale):
    # Split before resizing, filtering or normalisation. Never join the two crops.
    values = [
        spectrum(crop, scale) for crop in (image[: upper + 1, :], image[lower:, :])
    ]
    valid = [x for x in values if x is not None]
    if not valid:
        return None, 0
    q = np.mean(valid, axis=0)
    peak = sp.peak(q[np.unravel_index(q.argmax(), q.shape)[0]])
    return (peak if np.isfinite(peak) else None), len(valid)


def predict(distance, pitch):
    if pitch is None:
        return ""
    return max(0, math.floor(distance / pitch + 0.5) - 1)


def summary(rows, group):
    out = []
    for k in (1, 2, 3, "all"):
        data = [r for r in rows if k == "all" or r["hidden"] == k]
        if not data:
            continue
        for method in ("image", "neighbours", "constant"):
            a = collections.defaultdict(list)
            errors = []
            for r in data:
                value = r[method]
                a[r["area"]].append(int(value == r["hidden"]))
                if value != "":
                    errors.append(value - r["hidden"])
            out.append(
                dict(
                    **group,
                    hidden=k,
                    method=method,
                    areas=len(a),
                    gaps=len(data),
                    returned=len(errors),
                    exact=errors.count(0),
                    under=sum(e < 0 for e in errors),
                    over=sum(e > 0 for e in errors),
                    within_one=sum(abs(e) <= 1 for e in errors),
                    mean_area_fraction=np.mean([np.mean(v) for v in a.values()]),
                )
            )
    return out


def calculate(out):
    labels = "KMR"
    answers = {
        r: {
            int(v["id"]): list(map(int, v["marks_px"].split()))
            for v in read("audit/" + r + ".csv")
        }
        for r in labels
    }
    keys = {
        (int(r["test"]), int(r["sheet"]), r["reader"]): r for r in read("audit/key.csv")
    }
    info = {(1, int(r["sheet"])): r for r in read("data/test1_program.csv")}
    info.update(
        {(2, int(r["sheet"])): r for r in read("data/areas.csv") if r["set"] == "test2"}
    )
    areas = [
        (int(r["test"]), int(r["sheet"]))
        for r in read("expected/blind_tests.csv")
        if r["turned"] == "0"
    ]
    assert len(set(areas)) == len(areas) == 56
    trials = []
    ledger = []
    totals = []
    by_roll = []
    by_area = []
    for tol in (1.5, 1.0):
        for test in (2, 1):
            group = dict(tolerance_mm=tol, test=test)
            current = []
            for t, i in areas:
                if t != test:
                    continue
                fn = (
                    D
                    / "audit/stimuli"
                    / ("t%d_%02d.%s" % (t, i, "png" if t == 2 else "jpg"))
                )
                image = np.asarray(Image.open(fn).convert("L"))
                marks = {}
                for c in labels:
                    key = keys[t, i, c]
                    assert hashlib.sha256(fn.read_bytes()).hexdigest() == key["sha256"]
                    assert image.shape == (int(key["height"]), int(key["width"]))
                    scale = float(key["scale"])
                    assert scale == float(keys[t, i, "K"]["scale"])
                    marks[c] = answers[c][int(key["id"])]
                origin = info[t, i]
                meta = dict(
                    **group, area=i, roll=origin["scroll"], segment=origin["segment"]
                )
                sequences = runs(marks, tol * scale)
                counts = []
                for run_no, Y in enumerate(sequences, 1):
                    for n in (1, 2, 3):
                        for j in range(1, len(Y) - n - 2):
                            u, l = Y[j], Y[j + n + 1]
                            assert l > u and Y[j - 1] < u and l < Y[j + n + 2]
                            dist = (l - u) / scale
                            local = ((u - Y[j - 1]) + (Y[j + n + 2] - l)) / (2 * scale)
                            # Only two boundary ordinates are passed to the image routine.
                            masked = image.copy()
                            masked[u + 1 : l] = 0
                            pitch, flanks = from_pixels(masked, u, l, scale)
                            masked[u + 1 : l] = 255
                            assert (pitch, flanks) == from_pixels(masked, u, l, scale)
                            counts.append(
                                dict(
                                    **meta,
                                    run=run_no,
                                    upper_px=u,
                                    lower_px=l,
                                    hidden_px=" ".join(map(str, Y[j + 1 : j + n + 1])),
                                    hidden=n,
                                    scale=scale,
                                    distance_mm=dist,
                                    usable_crops=flanks,
                                    image_mm=pitch,
                                    neighbours_mm=local,
                                    image=predict(dist, pitch),
                                    neighbours=predict(dist, local),
                                    constant=predict(dist, 5.60),
                                )
                            )
                current.extend(counts)
                ledger.append(
                    dict(
                        **meta,
                        run_lengths=" ".join(str(len(s)) for s in sequences),
                        positions=" | ".join(" ".join(map(str, v)) for v in sequences),
                        gaps=len(counts),
                    )
                )
                by_area.extend(summary(counts, meta))
            trials.extend(current)
            totals.extend(summary(current, group))
            for name in sorted(set(r["roll"] for r in current)):
                by_roll.extend(
                    summary(
                        [r for r in current if r["roll"] == name],
                        dict(**group, roll=name),
                    )
                )
    for file, data in [
        ("trials", trials),
        ("areas", ledger),
        ("summary", totals),
        ("by_roll", by_roll),
        ("by_area", by_area),
    ]:
        save(out / (file + ".csv"), data)


def match(x, y):
    if x == y:
        return True
    try:
        return math.isclose(float(x), float(y), abs_tol=1e-7, rel_tol=1e-7)
    except ValueError:
        return False


def manuscript_table(totals):
    cells = {
        (str(r["hidden"]), r["method"]): r
        for r in totals
        if str(r["tolerance_mm"]) == "1.5" and str(r["test"]) == "2"
    }
    for size in ("1", "2", "3", "all"):
        row = cells[size, "image"]
        yield {
            "Lines hidden": "All" if size == "all" else size,
            "Areas": row["areas"],
            "Gaps": row["gaps"],
            "Image": row["exact"],
            "Adjacent intervals": cells[size, "neighbours"]["exact"],
            "Fixed spacing": cells[size, "constant"]["exact"],
        }


def verify(output=None):
    if not __debug__:
        raise RuntimeError(
            "Run without -O so the masking and comparison checks are active."
        )

    for line in (BASE / "checksums.txt").read_text().splitlines():
        sha, path = line.split("  ", 1)
        if hashlib.sha256((BASE / path).read_bytes()).hexdigest() != sha:
            raise ValueError(path)
    with tempfile.TemporaryDirectory() as tmp:
        calculate(Path(tmp))
        save(
            Path(tmp) / "table5.csv",
            list(manuscript_table(read(Path(tmp) / "summary.csv"))),
        )
        files = list((BASE / "expected").glob("*.csv"))
        assert len(files) == 6
        for ref in sorted(files):
            with ref.open() as a, (Path(tmp) / ref.name).open() as b:
                rows = list(csv.reader(a))
                values = list(csv.reader(b))
            assert len(rows) == len(values)
            for i, (r, v) in enumerate(zip(rows, values)):
                assert len(r) == len(v) and all(match(x, y) for x, y in zip(r, v)), (
                    ref.name,
                    i,
                )
            print("Verified", ref.name, len(rows) - 1)
        if output is not None:
            shutil.copytree(tmp, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, help="Save the verified tables in a new directory."
    )
    verify(parser.parse_args().out)
