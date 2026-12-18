"""Optional rerun from registered S3 surface volumes held locally by the reader."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy import ndimage as nd
from scipy.interpolate import RBFInterpolator
from scipy.signal import fftconvolve

BASE = Path(__file__).resolve().parent / "data"
ORDER = ("w029", "w033", "w047", "w051", "343")
LEVELS = np.arange(-85, 86, 5)
RATIO = 9.362 / (8 * 2.399)


def checked_block(key, digest, roots):
    if not key.startswith(("PHerc0139/segments/", "PHerc0343P/segments/")) or ".." in key:
        raise ValueError(key)
    for root in roots:
        for name in (key, key.replace("/", "__")):
            path = root / name
            if path.is_file():
                block = path.read_bytes()
                if hashlib.sha256(block).hexdigest() != digest:
                    raise ValueError("Block checksum mismatch for " + key)
                return np.frombuffer(block, np.uint8).reshape(-1, 128, 128)
    raise FileNotFoundError("Missing surface block " + key)


def assemble(name, info, chunks, roots):
    if name == "343":
        fine = np.zeros((118, 1678, 1003), np.uint8)
        coarse = np.zeros((31, 3440, 2060), np.uint8)
    else:
        size = (np.array(info["end"]) - info["fine"]) * 128
        fine = np.zeros((109, *size), np.uint8)
        coarse = np.zeros((28, 2048, 2048), np.uint8)
    seen = set()
    for r in chunks:
        if r["window"] != name:
            continue
        key, scan = r["key"], r["scan"]
        volume = fine if scan == "fine" else coarse
        piece = checked_block(key, r["sha256"], roots)
        j, k = map(int, key.split("/")[-2:])
        y, x = 128 * (np.array([j, k]) - info[scan])
        if min(y, x) < 0 or (scan, y, x) in seen:
            raise ValueError(key)
        seen.add((scan, y, x))
        dest = volume[:, y:y+128, x:x+128]
        if dest.size == 0 or piece.nbytes != int(r["bytes"]):
            raise ValueError(key)
        dest[:] = piece[:, :dest.shape[1], :dest.shape[2]]
    return fine, coarse[::-1] if name == "343" else coarse


def origin(vol, d, fragment):
    valid = vol.min(0) > 0
    mean = np.array([layer[valid].mean() for layer in vol])
    derivative = np.diff(nd.gaussian_filter1d(mean, 1))
    layers = np.arange(len(mean))
    if fragment:
        skip = len(mean) // 6
        j = skip + abs(derivative[skip:-skip]).argmax()
        n = round(len(mean) * .15)
        rise = abs(mean[-n:].mean() - mean[:n].mean())
    else:
        near = abs((layers[:-1] + .5 - (len(mean)-1)/2) * d) <= 40
        j = np.argmax(np.where(near, abs(derivative), -1))
        rise = abs(np.diff(np.interp(j + .5 + np.array([-20, 20])/d, layers, mean))[0])
    sign = 1 if derivative[j] >= 0 else -1
    z = j + .5 + sign * LEVELS / d
    if rise < 5 or z.min() < 0 or z.max() >= len(mean)-1:
        raise ValueError("Insufficient depth support or contrast")
    return z, dict(peak=j+.5, sign=sign, rise=rise, step=d)


def sample(plane, q):
    return nd.map_coordinates(plane, np.moveaxis(q, -1, 0), order=1, output="f",
                              mode="constant", prefilter=False)


def lattice(shape):
    return np.moveaxis(np.indices(shape, dtype="f"), 0, -1)


def fine_coords(g, info):
    return ((g + .5) * 2 + np.asarray(info["coarse"]) * 128) * RATIO - .5 - np.asarray(info["fine"]) * 128


def projection(volume, q):
    avg = volume.mean(0, dtype="f")
    seen = volume.min(0) > 0
    if q is not None:
        avg = sample(avg, q)
        seen = sample(seen.astype("f"), q) >= .999
    return nd.gaussian_filter(avg, 1) - nd.gaussian_filter(avg, 8), seen


def patch(array, y, x, r):
    return array[y-r:y+r, x-r:x+r]


def peak(a, b):
    # Normalised correlation of the fixed 96-square against each shifted copy.
    a = a.astype(float) - a.mean(dtype=float)
    b = b.astype(float)
    def sums(image):
        g = np.pad(image, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        return g[96:, 96:] + g[:-96, :-96] - g[96:, :-96] - g[:-96, 96:]
    var = sums(b**2) - sums(b)**2 / a.size
    cross = fftconvolve(b, a[::-1, ::-1], mode="valid")
    r = np.where((var / a.size >= .0625) & (a.std() >= .25),
                 cross / np.sqrt(np.maximum(1e-8, (a**2).sum() * var)), 0)
    return np.unravel_index(r.argmax(), r.shape) - np.array([30, 30])


def translation(name, fine, coarse, info):
    if name == "343":
        a, va = projection(fine, None)
        q = (lattice(a.shape) + .5) * (17.72/8.64) - .5
        b, vb = projection(coarse, q)
    else:
        g = lattice((1024, 1024))
        a, va = projection(coarse, g*2 + .5)
        b, vb = projection(fine, fine_coords(g, info))
    rows = []
    for i, y in enumerate(range(100, a.shape[0]-89, 112)):
        for j, x in enumerate(range(100, a.shape[1]-89, 112)):
            if (patch(va, y, x, 88) & patch(vb, y, x, 88)).mean() < .99:
                continue
            dy, dx = peak(patch(a, y, x, 48), patch(b, y, x, 78))
            rows.append(dict(window=name, y=y, x=x, group=(i+j)%2, dy=dy, dx=dx))
    tr = [(r["dy"], r["dx"]) for r in rows if r["group"] == 0]
    shift = np.rint(np.median(tr, axis=0)).astype(int)
    for r in rows:
        y, x = r["y"], r["x"]
        fixed = patch(a, y, x, 48).ravel()
        def corr(dy, dx):
            moved = patch(b, y + shift[0] + dy, x + shift[1] + dx, 48)
            return np.corrcoef(fixed, moved.ravel())[0, 1]
        r["score"] = corr(0, 0)
        r["wrong"] = max(corr(24, 0), corr(-24, 0), corr(0, 24), corr(0, -24))
    return shift, rows


def disk_sum(plane):
    # Nine horizontal runs give the 49 sites in a four-step radius.
    h, w = plane.shape
    x = np.pad(plane.astype(float), 4)
    total = np.zeros(((h+3)//4, (w+3)//4))
    for j in range(9):
        r = int(np.sqrt(16 - (j-4)**2))
        s = np.pad(x[j:j+h:4], ((0, 0), (1, 0))).cumsum(1)
        total += s[:, 5+r:5+r+w:4] - s[:, 4-r:4-r+w:4]
    return total


def profiles(vol, q, z):
    valid = sample((vol.min(0) > 0).astype("f"), q) >= .999
    counts = disk_sum(valid)
    out = np.empty((*counts.shape, len(z)), np.float32)
    cache = {}
    for i, depth in enumerate(z):
        k = int(depth)
        u = depth - k
        for layer in (k, k+1):
            if layer not in cache:
                cache[layer] = disk_sum(sample(vol[layer], q)*valid)/np.maximum(1, counts)
        out[..., i] = cache[k] * (1-u) + cache[k+1] * u
        cache = {k:cache[k], k+1:cache[k+1]}
    return out, counts >= 45


def collect(name, roots, chunks, windows):
    fragment = name == "343"
    info = windows.get(name, dict(fine=[0, 0], coarse=[0, 0]))
    fine, coarse = assemble(name, info, chunks, roots)
    shift, patches = translation(name, fine, coarse, info)
    z1, a = origin(fine, 2.215 if fragment else 2.399, fragment)
    z2, b = origin(coarse, 8.64 if fragment else 9.362, fragment)
    if fragment:
        # The 73 fixed ties relate the archive frame to the fine surface volume.
        ties = np.loadtxt(BASE/"points343.csv", delimiter=",", skiprows=1)
        fit = RBFInterpolator(ties[:, :2]/88, ties[:, 2:], smoothing=.03)
        field = fit(lattice((112, 69)).reshape(-1, 2)*16/88).reshape(112, 69, 2)
        g = lattice((1740, 1052)).astype(float)
        q = g + np.stack([sample(field[:, :, i], g/16) for i in range(2)], -1)
        t = (q + shift + .5) * (17.72/8.64) - .5
    else:
        g = lattice((1024, 1024)).astype(float)
        q = fine_coords(g + shift, info)
        t = 2*g + .5
    s, m = profiles(fine, q, z1)
    y, v = profiles(coarse, t, z2)
    return s, y, m & v, patches, [dict(window=name, role="fine", **a), dict(window=name, role="coarse", **b)]


def read(name):
    with (BASE/name).open(encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src))

def triples(mask):
    # All three members must be supported at all five translated positions.
    def shifted(a, y, x):
        padded = np.pad(a, 16)
        return padded[16+y:16+y+a.shape[0], 16+x:16+x+a.shape[1]]
    valid = mask.copy()
    for y, x in [(16, 0), (-16, 0), (0, 16), (0, -16)]:
        valid &= shifted(mask, y, x)
    axis_triples = []
    for y, x in [(0, 10), (10, 0)]:
        c = np.argwhere(valid & shifted(valid, y, x) & shifted(valid, -y, -x))
        axis_triples.append(np.stack([c, c + [y, x], c - [y, x]], axis=1))
    tri = np.concatenate(axis_triples)
    sites, ids = np.unique(tri.reshape(-1, 2), axis=0, return_inverse=True)
    cell = tri[:, 0] // 64
    keys, group = np.unique(cell[:, 0]*100 + cell[:, 1], return_inverse=True)
    return tuple(sites.T), ids.reshape(-1, 3), keys, group


def bands(profiles):
    derivative = np.gradient(nd.gaussian_filter1d(profiles, 2, axis=1), axis=1)
    h = derivative[:, 9:26].argmax(axis=1)
    choices = np.lib.stride_tricks.sliding_window_view(profiles, 7, axis=1)
    return choices[:, 6:23].mean(axis=-1).astype(float), h


def moment_rows(name, fine, coarse, mask):
    sites, tri, keys, group = triples(mask)
    fine = fine[sites]
    xbands, h = bands(fine)
    ybands, k = bands(coarse[sites])
    idx = np.arange(len(h))
    n = np.bincount(group)

    def contrast(value):
        return value[tri[:, 0]] - .5*(value[tri[:, 1]] + value[tri[:, 2]])

    def reduce(x, y, mode, draw=-1, step=0, width=0, matched=0, clipped=0, baseline=None):
        items = [x, y, x*x, y*y, x*y]
        if baseline is not None:
            items.append((x-baseline)**2)
        totals = [np.bincount(group, weights=item) for item in items]
        for j, key in enumerate(keys):
            yield dict(window=name, mode=mode, draw=draw, step=step, width=width,
                       sites=len(idx), matched=matched, clipped=clipped, cell=key, n=n[j],
                       sx=totals[0][j], sy=totals[1][j], sxx=totals[2][j],
                       syy=totals[3][j], sxy=totals[4][j],
                       reconstruction_sse=0 if baseline is None else totals[5][j])

    x0 = contrast(xbands[:, 8])
    y0 = contrast(ybands[:, 8])
    x1 = contrast(xbands[idx, h])
    y1 = contrast(ybands[idx, k])
    for label, x, y in (("FF", x0, y0), ("LF", x1, y0), ("FL", x0, y1), ("LL", x1, y1)):
        yield from reduce(x, y, label)

    seed = 2602 + (343 if name == "343" else int(name[1:]))
    rng = np.random.Generator(np.random.PCG64(seed))
    for j in range(32):
        order = rng.permutation(idx)
        shared = rng.permutation(h)
        separate = rng.permutation(h)
        matched = np.count_nonzero(idx == order)
        # Repeated occurrences of a site share one assignment.
        for mode, i, dx, dy in (
            ("coupled", order, shared, shared),
            ("independent", order, shared, separate),
            ("zero", order, 8, 8),
            ("own", order, h, k[order]),
            ("intact_coupled", idx, shared, shared),
            ("intact_independent", idx, shared, separate)
        ):
            u = contrast(xbands[idx, dx])
            v = contrast(ybands[i, dy])
            yield from reduce(u, v, mode, draw=j, matched=matched if i is order else 0)

    offset = h[:, None] - 8
    for step in (1, 2, 4):
        fetch = np.arange(-3, 4) - np.rint(offset/step).astype(int)*step
        for width in range(3, 12):
            take = 17 + offset + fetch.clip(-width, width)
            limited = fine[idx[:, None], take].mean(axis=1).astype(float)
            z = contrast(limited)
            yield from reduce(z, y0, "storage", step=5*step, width=5*width,
                              clipped=np.count_nonzero(abs(fetch) > width), baseline=x0)


def write(target, entries):
    with target.open("w", encoding="utf-8", newline="") as dst:
        iterator = iter(entries)
        first = next(iterator)
        wr = csv.DictWriter(dst, fieldnames=first.keys(), lineterminator="\n")
        wr.writeheader()
        wr.writerow(first)
        wr.writerows(iterator)


def rebuild(roots, out):
    if out.resolve() in (BASE, BASE.parent):
        raise ValueError("Choose a new results directory outside the supplied data")
    for item in (BASE.parent/"inputs.sha256").read_text(encoding="utf-8").splitlines():
        digest, filename = item.split("  ")
        if hashlib.sha256((BASE/filename).read_bytes()).hexdigest() != digest:
            raise ValueError("Checksum mismatch for " + filename)
    out.mkdir(parents=True, exist_ok=True)
    chunks = read("chunks.csv")
    windows = json.loads((BASE/"windows.json").read_text(encoding="utf-8"))
    if len(set(r["key"] for r in chunks)) != 1801 or len(chunks) != 1801:
        raise ValueError("Invalid input manifest")
    patches, origins = [], []
    def all_rows():
        for name in ORDER:
            s, t, mask, reg, origin_rows = collect(name, roots, chunks, windows)
            patches.extend(reg)
            origins.extend(origin_rows)
            print("Rebuilt", name, "from", sum(r["window"] == name for r in chunks), "blocks", flush=True)
            yield from moment_rows(name, s, t, mask)
    write(out/"cells.csv", all_rows())
    write(out/"patches.csv", patches)
    write(out/"origins.csv", origins)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="new directory for numerical inputs")
    parser.add_argument("roots", nargs="+", type=Path, help="local directories containing the surface blocks")
    args = parser.parse_args()
    rebuild(args.roots, args.out)

