"""CT search and a separate, unlabelled analysis of the entire IR/CT field."""

import csv
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_erosion, gaussian_filter

sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
import search
import spacing as sp


def write(name, rows):
    with open(name, "w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def amplitudes(a, m, sigma):
    m = binary_erosion(m, iterations=5)
    if m.sum() == 0:
        raise ValueError("Empty field")
    blur = lambda x: gaussian_filter(x.astype(float), sigma / 0.2, mode="constant")
    r = a - blur(a * m) / np.maximum(blur(m), 1e-8)
    y, x = np.nonzero(m)
    y = y - y.mean()
    x = x - x.mean()
    strength = []
    for ang in range(-15, 16):
        t = np.deg2rad(ang)
        # Linear binning of point masses projected onto the normal, at 0.2 mm.
        v = y * np.cos(t) - x * np.sin(t)
        v -= v.min()
        k = v.astype(int)
        b = v - k
        sig = np.bincount(k, weights=r[m] * (1 - b), minlength=sp.NF) + np.bincount(
            k + 1, weights=r[m] * b, minlength=sp.NF
        )
        strength.append(np.abs(np.fft.rfft(sig)[sp.BAND]))
    return np.array(strength)


def peak(st):
    i, j = np.unravel_index(np.argmax(st), st.shape)
    return sp.peak(st[i]), i - 15, st[i, j]


TAGS = ["Fr143", "500P2", "Fr47", "51", "1667", "alt", "343"]
SIGMAS = [1.5, 1.0, 2.0]


def prepare(grids):
    """Save band amplitudes and the profile inputs of every eligible CT window."""
    data = {}
    for tag in TAGS:
        for turned in [0, 1]:
            key = f"{tag}_{turned}"
            for src in ["ct", "ir"]:
                if tag == "alt" and src == "ir":
                    continue
                a, m = grids[tag + "_" + src], grids[tag + "_" + src[0] + "m"]
                if turned:
                    a, m = a.T, m.T
                for sigma in SIGMAS:
                    data[f"{key}_{src}_{sigma}"] = amplitudes(a, m, sigma)
                if src == "ir":
                    if not turned:
                        for side, cols in [
                            ("left", slice(None, a.shape[1] // 2)),
                            ("right", slice(a.shape[1] // 2, None)),
                        ]:
                            data[f"{tag}_{side}"] = amplitudes(
                                a[:, cols], m[:, cols], 1.5
                            )
                    continue
                windows = []
                old = sp.measure

                def observe(*args):
                    windows.append(args[:4])
                    return old(*args)

                try:
                    sp.measure = observe
                    result = search.search(a, m, 0)
                finally:
                    sp.measure = old
                if len(windows) != result["windows"]:
                    raise ValueError("More than eight eligible windows")
                data[key + "_count"] = len(windows)
                for i, window in enumerate(windows):
                    for letter, values in zip("pcqd", window):
                        data[f"{key}_{i}_{letter}"] = values
    return data


def evaluate(data):
    allres = []
    summary = []
    checks = []
    answers = []
    for tag in TAGS:
        for turned in [0, 1]:
            key = f"{tag}_{turned}"
            n = int(data[key + "_count"])
            tested = []
            for i in range(n):
                p, c, q, d = [data[f"{key}_{i}_{letter}"] for letter in "pcqd"]
                power = sp.best(p, c)[0]
                r = sp.measure(p, c, q, d, 0)
                tested.append((power, r))
            tested.sort(key=lambda t: -t[0])
            ranked = []
            for rank, (power, r) in enumerate(tested, 1):
                ratio = power / r["null"]
                checks.append(
                    dict(
                        fragment=tag,
                        transposed=turned,
                        power_rank=rank,
                        spacing=r["spacing"],
                        ratio=ratio,
                        halves=int(r["halves"]),
                        shifts=int(r["chance"]),
                        direction=int(r["turn"]),
                        passed=int(r["answer"]),
                    )
                )
                ranked.append((ratio if np.isfinite(ratio) else 0, r))
            ranked.sort(key=lambda p: -p[0])
            first = ranked[0][1] if ranked else dict(spacing=np.nan, answer=False)
            candidate = first["spacing"]
            accepted = first["answer"] and any(
                r["answer"] and abs(r["spacing"] / candidate - 1) <= 0.05
                for _, r in ranked[1:]
            )
            summary.append(
                dict(
                    fragment=tag,
                    transposed=turned,
                    windows=n,
                    tested=len(tested),
                    passed=sum(int(r["answer"]) for _, r in ranked),
                    candidate=candidate,
                    accepted=int(accepted),
                )
            )
            for src in ["ct", "ir"]:
                if tag == "alt" and src == "ir":
                    continue
                for sigma in SIGMAS:
                    s, t, u = peak(data[f"{key}_{src}_{sigma}"])
                    allres.append(
                        dict(
                            fragment=tag,
                            transposed=turned,
                            source=src,
                            sigma_mm=sigma,
                            estimate=s,
                            angle=t,
                            strength=u,
                        )
                    )
        if tag != "alt":
            for side in ["left", "right"]:
                pitch, angle, _ = peak(data[f"{tag}_{side}"])
                answers.append(
                    dict(fragment=tag, side=side, estimate=pitch, angle=angle)
                )
    write("infrared_halves.csv", answers)
    write("window_checks.csv", checks)
    write("ct_search.csv", summary)
    write("whole_field.csv", allres)
    paired = []
    for x in summary:
        tag = x["fragment"]
        j = x["transposed"]
        if j:
            continue
        for sigma in [1.5, 1.0, 2.0]:

            def get(src):
                id_ = "500P2" if tag == "alt" and src == "ir" else tag
                return next(
                    v["estimate"]
                    for v in allres
                    if v["fragment"] == id_
                    and v["source"] == src
                    and v["sigma_mm"] == sigma
                    and v["transposed"] == j
                )

            ir = get("ir")
            ct = get("ct")
            paired.append(
                dict(
                    fragment=tag,
                    sigma=sigma,
                    IR_mm=ir,
                    CT_full_mm=ct,
                    CT_window_mm=x["candidate"],
                    window_diff_pct=100 * abs(x["candidate"] / ir - 1),
                    full_diff_pct=100 * abs(ct / ir - 1),
                    CT_window_accepted=x["accepted"],
                )
            )
    write("paired.csv", paired)

    # The archived summary used CT spacings rounded to 0.001 mm.
    source = Path(sys.argv[1]) / "expected/row_marks.csv"
    with source.open() as file:
        marked = {
            v["object"]: float(v["spacing"])
            for v in csv.DictReader(file)
            if v["kind"] == "photo"
        }
    comparisons = []
    for tag, name in [("Fr143", "PHerc. Paris 2 Fr. 143"), ("500P2", "PHerc. 500 P2")]:
        mm = next(v["CT_window_mm"] for v in paired if v["fragment"] == tag)
        ref = marked[name]
        comparisons.append(
            dict(
                fragment=tag,
                IR_marked_mm=ref,
                CT_window_mm=mm,
                diff_pct=100 * abs(mm / ref - 1),
                legacy_pct=100 * abs(round(mm, 3) / ref - 1),
            )
        )
    write("marked_vs_window.csv", comparisons)


if __name__ == "__main__":
    source = Path(sys.argv[2])
    with np.load(source) as z:
        if "Fr143_ct" in z:
            data = prepare(z)
            if len(sys.argv) > 3:
                np.savez_compressed(sys.argv[3], **data)
            evaluate(data)
        else:
            evaluate(z)
