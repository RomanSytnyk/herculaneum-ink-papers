"""Project local PVOL scores and write flags onto the reference mesh for Figure 3."""
import argparse
import hashlib
from collections import defaultdict
from functools import lru_cache
import importlib.util
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import tifffile
import zarr


# Zero-based mesh canvas coordinates, with exclusive upper bounds.
BOUNDS = (478, 3372, 878, 3792)
LIMITS = (89, 213)
GAP = (189, 211, 228)
PANORAMAS = {"w00": (1656, 1616), "w058": (2928, 1440), "w060": (2960, 1512)}
SEGMENTS = {
    "w00": ("0841", 0, "20260220213127"),
    "w058": ("1447", 0, "20260928183143"),
    "w060": ("1447", 1, "20260928183144"),
}


def read_json(path):
    return json.loads(path.read_text())


def local_module(name):
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_mesh(folder, pattern, common):
    paths = [next(folder.glob(pattern.format(axis=axis))) for axis in "xyz"]
    return common.Tifxyz(np.stack([tifffile.imread(path) for path in paths]).astype(float))


def geometry(mesh, yy, xx):
    grid = (np.stack([yy.ravel(), xx.ravel()]) + 0.5) * 0.05
    valid = mesh.ok_with_normal(grid)
    points = mesh.pos(grid[:, valid])[:, ::-1]
    normal = mesh.normal(grid[:, valid])[:, ::-1]
    finite = np.isfinite(normal).all(axis=1)
    valid[np.flatnonzero(valid)[~finite]] = False
    return valid, points[finite], normal[finite]


class Volume:
    """Read score bytes from the assembled array and write flags from individual cubes."""

    def __init__(self, base):
        self.z = zarr.open(str(base / "out.zarr"), mode="r")
        self.roi = np.array(self.z.attrs["roi"]).T
        self.side = self.z.attrs["crop_side"]
        self.chunk = np.array(self.z.chunks)
        self.nchunks = (np.array(self.z.shape) + self.chunk - 1) // self.chunk
        self.work = base / "work"
        self.origins = []
        self.chunk_crops = defaultdict(list)

        origins = read_json(base / "origins.json")["origins"]
        if len(set(map(tuple, origins))) != len(origins):
            raise ValueError("Duplicate crop origins")
        for origin in origins:
            origin = tuple(origin)
            if not self.crop_path(origin).is_file():
                log = self.crop_path(origin).with_suffix(".json")
                if not log.is_file() or not read_json(log).get("skipped"):
                    raise FileNotFoundError(f"No prediction or skip record for {origin}")
                continue
            self.origins.append(origin)
            low = np.maximum(origin, self.roi[0])
            high = np.minimum(np.array(origin) + self.side, self.roi[1])
            if np.any(high <= low):
                continue
            first, last = low // self.chunk, (high - 1) // self.chunk
            for index in np.ndindex(*(last - first + 1)):
                self.chunk_crops[tuple(first + index)].append(np.array(origin))

    def crop_path(self, origin):
        return self.work / ("crop_%d_%d_%d.npz" % origin)

    @lru_cache(maxsize=64)
    def packed(self, origin):
        with np.load(self.crop_path(origin), allow_pickle=False) as data:
            return data["t"]

    @lru_cache(maxsize=48)
    def output_chunk(self, index):
        start = np.array(index) * self.chunk
        return self.z[tuple(slice(a, a + n) for a, n in zip(start, self.chunk))]

    def read_points(self, voxels, *, boxes_only=False):
        inside = ((voxels >= self.roi[0]) & (voxels < self.roi[1])).all(axis=1)
        rows = np.flatnonzero(inside)
        box = np.zeros(len(voxels), dtype=bool)
        visited = np.zeros_like(box)
        values = np.zeros(len(voxels), dtype=np.uint8)
        if not len(rows):
            return values, visited, box

        indices = voxels[rows] // self.chunk
        code = np.ravel_multi_index(indices.T, self.nchunks)
        order = np.argsort(code, kind="stable")
        rows = rows[order]
        breaks = np.flatnonzero(np.diff(code[order])) + 1
        for group in np.split(rows, breaks):
            v = voxels[group]
            index = tuple(v[0] // self.chunk)
            crops = self.chunk_crops.get(index, ())
            if not boxes_only:
                b = self.output_chunk(index)
                values[group] = b[tuple((v - np.array(index) * self.chunk).T)]
            for origin in crops:
                relative = v - origin
                hits = ((relative >= 0) & (relative < self.side)).all(axis=1)
                if not hits.any():
                    continue
                ids = group[hits]
                box[ids] = True
                if not boxes_only:
                    p = relative[hits]
                    flat = np.ravel_multi_index(p.T, (self.side,) * 3)
                    packed = self.packed(tuple(origin))
                    visited[ids] |= (packed[flat // 8] >> (7 - flat % 8)) & 1 != 0
        return values, visited, box

    def project(self, points, normals):
        values = np.zeros(len(points), dtype=np.uint8)
        written = np.zeros(len(points), dtype=bool)
        boxes = np.zeros_like(written)
        for t in range(-2, 3):
            voxels = np.rint(points + t * normals).astype(np.int32)
            sample, support, box = self.read_points(voxels)
            values = np.maximum(values, sample)
            written |= support
            boxes |= box
        return values, written, boxes


def canvas_grid(bounds, step):
    y0, x0, y1, x1 = bounds
    return np.meshgrid(np.arange(y0, y1, step), np.arange(x0, x1, step), indexing="ij")


def project_window(mesh, volume, bounds):
    yy, xx = canvas_grid(bounds, 1)
    valid, points, normals = geometry(mesh, yy, xx)
    values, written, boxes = volume.project(points, normals)
    if np.any((values > 0) & ~written) or np.any(written & ~boxes):
        raise ValueError(f"Inconsistent support in window {bounds}")

    def scatter(samples):
        array = np.zeros(yy.size, dtype=samples.dtype)
        array[valid] = samples
        return array.reshape(yy.shape)

    return dict(pvol=scatter(values), written=scatter(written),
                boxes=scatter(boxes), valid=valid.reshape(yy.shape))


def inputs(root, segment):
    scroll, _, sid = SEGMENTS[segment]
    folder = root / "data" / ("p1_mesh" if scroll == "0841" else "p1447_bucket")
    native = "20250821151531-9.366um" if scroll == "0841" else "20250521151220-8.64um"
    stem = f"PHerc{scroll}__segments__{sid}-{segment}__mesh__{sid}-on-{native}.tifxyz"
    mesh = load_mesh(folder, stem + "__{axis}.tif", local_module("p3s4_common"))
    return mesh, Volume(root / "results" / "infer_full" / scroll)


def check_contrast(root):
    """Repeat the pooled percentile calculation on three wider views."""
    values = []
    for segment, (y, x) in PANORAMAS.items():
        mesh, volume = inputs(root, segment)
        for start in range(y, y + 1280, 128):
            strip = project_window(mesh, volume, (start, x, start + 128, x + 2560))
            values.append(strip["pvol"][strip["written"]])
        volume.packed.cache_clear()
        volume.output_chunk.cache_clear()
    limits = tuple(map(int, np.percentile(np.concatenate(values), [65, 99.5], method="nearest")))
    if limits != LIMITS:
        raise ValueError(f"Display limits differ from the study: {limits}")
    print(f"Verified pooled display limits {limits}")


def panels(window):
    """Render a clipped linear scale and a separate binary mask."""
    lo, hi = LIMITS
    lut = np.rint(255 * np.clip((hi - np.arange(256)) / (hi - lo), 0, 1)).astype(np.uint8)
    scores = np.repeat(lut[window["pvol"]][..., None], 3, axis=2)
    mask = np.full_like(scores, 255)
    for panel in (scores, mask):
        panel[~window["written"]] = GAP
    return scores, mask


def draw(window, output, merged=False):
    scores, mask = panels(window)
    h, w = mask.shape[:2]
    written = int(window["written"].sum())
    pct = written / (h * w)
    plate = Image.new("RGB", (2 * w + 48, h + 90), "white")
    pen = ImageDraw.Draw(plate)
    score_title = "Volume score" if merged else "PVOL score"
    score_detail = "PHerc. 841   /   w00" if merged else "PHerc0841   /   w00"
    for index, (tag, panel, title, detail) in enumerate([
            ("score", scores, score_title, score_detail),
            ("mask", mask, "Coverage mask", f"{pct:.1%} recorded")]):
        x = 16 + index * (w + 16)
        pen.rectangle((x, 10, x+w-1, 46), fill="#173c4d")
        pen.text((x+w/2, 27), title, font=ImageFont.load_default(size=22), anchor="mm", fill="white")
        pen.rectangle((x, 47, x+w-1, 74), fill="#ecf3f4")
        pen.text((x+w/2, 60), detail, font=ImageFont.load_default(size=17), anchor="mm", fill="#145465")
        pen.rectangle((x-1, 74, x+w, 75+h), outline="#afbec6")
        picture = Image.fromarray(panel)
        plate.paste(picture, (x, 75))
        with (output / f"w00_{tag}.png").open("xb") as file:
            picture.save(file, format="PNG")
    with (output / ("figure7.png" if merged else "figure3.png")).open("xb") as file:
        plate.save(file, format="PNG")


def render(root, output, keep_window=False, merged=False):
    mesh, volume = inputs(root, "w00")
    window = project_window(mesh, volume, BOUNDS)
    if keep_window:
        np.savez_compressed(output / "window.npz", **window)
    draw(window, output, merged)
    flags = window["written"]
    report = dict(scroll="PHerc0841", segment="w00", bounds_y0_x0_y1_x1=BOUNDS,
                  pixels=flags.size, written=int(flags.sum()), display_limits=LIMITS,
                  score_sha256=hashlib.sha256(window["pvol"].tobytes()).hexdigest(),
                  mask_sha256=hashlib.sha256(flags.astype(np.uint8).tobytes()).hexdigest())
    (output / "coverage.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"PHerc0841 w00: {flags.sum()}/{flags.size} pixels recorded ({flags.mean():.1%})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for Figure 3 and the pixel counts")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1],
                        help="Directory containing data/ and results/")
    parser.add_argument("--keep-window", action="store_true", help="Save numerical arrays for local checks")
    parser.add_argument("--check-contrast", action="store_true", help="Recompute display limits using both scrolls")
    parser.add_argument("--merged", action="store_true", help="Rebuild the coverage example from the earlier Depth_Surface draft")
    args = parser.parse_args()
    if args.check_contrast:
        check_contrast(args.root)
    args.output.mkdir(parents=True, exist_ok=False)
    render(args.root, args.output, args.keep_window, args.merged)
