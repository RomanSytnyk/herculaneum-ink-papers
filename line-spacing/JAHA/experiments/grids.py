"""Build the working arrays from the author's local research archive, read only."""

import csv
import hashlib
import sys
from pathlib import Path

import extract
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion

R = Path(sys.argv[1])
D = R / "ideas_research/data"
C = R / "ideas_research/READING_NEXT/first_letters"
Image.MAX_IMAGE_PIXELS = 500000000
sources = []


def record(f):
    with f.open("rb") as h:
        sources.append(
            (str(f.relative_to(R)), hashlib.file_digest(h, "sha256").hexdigest())
        )
    return f


def grid(x, k):
    return np.asarray(
        Image.fromarray(x.astype("f")).resize(
            (round(x.shape[1] * k), round(x.shape[0] * k)), Image.Resampling.BOX
        )
    )


def fromtiles(tag):
    N = E = 0
    for f in sorted((D / "c80_photos").glob(tag + "_*of*.npz")):
        with np.load(record(f)) as z:
            N = N + z["N"]
            E = E + z["E"]
            M = z["M"]
    ok = (E > 0) & M
    s = grid(ok, 0.00972 / 0.2)
    a = grid(
        np.where(ok, N / np.maximum(E, 1e-9), 0) * 255, 0.00972 / 0.2
    ) / np.maximum(s, 1e-3)
    m = binary_erosion(s > 0.95, iterations=2)
    return np.where(m, a, 0), m


def optical(p, px):
    with Image.open(record(p)) as im:
        size = tuple(round(q * px / 0.2) for q in im.size)
        v = np.asarray(im.convert("L").resize(size, Image.Resampling.BOX), float)
    with Image.open(record(p.with_name(p.name.replace("ir.png", "mask.png")))) as im:
        m = np.asarray(im.convert("L").resize(size, Image.Resampling.BOX)) > 252
    return 255 - v, m


files = {
    "Fr143": C / "cycle42/fr143/raw/ir.png",
    "Fr47": C / "cycle39/frag1/ir.png",
    "500P2": D / "p24/500P2_ir.png",
}
for k, s in [("51", 6), ("1667", 5)]:
    (files[k],) = (C / "cycle46/catalogue/raw").glob("Frag%d*__ir.png" % s)
out = {}
for tag, f in files.items():
    ir, mask = optical(f, 0.002215 if tag == "500P2" else 0.00324)
    out[tag + "_ir"] = ir
    out[tag + "_im"] = mask
    if tag != "500P2":
        a, m = fromtiles(tag)
    else:
        for detector in ("mrg20736", "new_canon"):
            (path,) = (D / "c67_maps").glob("*500P2_front*" + detector + "*.jpg")
            record(path)
            a, m = extract.load(path.parent, path.name.replace("__", "/", 4))
            if detector == "mrg20736":
                out["alt_ct"] = a
                out["alt_cm"] = m
    out[tag + "_ct"] = a
    out[tag + "_cm"] = m
    old = np.asarray(Image.open(C / "cycle80" / ("map_" + tag + ".png")))
    print(
        tag,
        ir.shape,
        int(mask.sum()),
        a.shape,
        int(m.sum()),
        "matches archived 8-bit view",
        np.array_equal(old, np.clip(a, 0, 255).astype("u1")),
        flush=True,
    )
    assert np.array_equal(old, np.clip(a, 0, 255).astype("u1"))
for k, f in [
    ("ct", "maps/reader-v3.png"),
    ("ir", "data/ir_photo_on_8.64um.png"),
    ("mask", "data/valid.png"),
]:
    with Image.open(record(R / "ir-truth" / f)) as im:
        a = grid(np.asarray(im.convert("L")), 0.00864 / 0.2)
        if k == "mask":
            out["343_cm"] = out["343_im"] = a > 252
        else:
            out["343_" + k] = a if k == "ct" else 255 - a
print("343", a.shape)
np.savez_compressed("grids.npz", **out)
with open("sources.csv", "w") as f:
    csv.writer(f).writerows([("relative_file", "sha256"), *sources])
