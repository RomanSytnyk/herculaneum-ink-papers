"""Compare paired renders of the sheet and tangent plane at matched points.

Usage:
    python -I scripts/80_ptan_surface_tangent.py preflight . results/ptan
    python -I scripts/80_ptan_surface_tangent.py run . results/ptan --device cpu --budget-minutes 20
"""
import argparse
import os
import importlib.util
import json
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.ndimage import map_coordinates



TILE = 384
MID = TILE // 2
OFFSETS = np.arange(8, -9, -1, dtype=float)
STEP = 0.05
YY, XX = np.meshgrid(np.arange(TILE) - MID, np.arange(TILE) - MID, indexing="ij")
PIXELS = np.stack((YY.ravel(), XX.ravel()))
CENTER = MID * TILE + MID
MIN_PIXELS = 1024
CHECK_POINTS = 8
SEGMENTS = {
    "0841": (("w00", "20260220213127"),),
    "1447": (("w058", "20260928183143"), ("w060", "20260928183144")),
}


def local_module(name):
    path = Path(__file__).with_name(name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_json(path):
    return json.loads(path.read_text())


def save_json(path, payload):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(path)


def load_mesh(folder, prefix, common):
    import tifffile
    xyz = np.stack([tifffile.imread(folder / f"{prefix}__{axis}.tif") for axis in "xyz"])
    return common.Tifxyz(xyz.astype(float))


class Scroll:
    def __init__(self, root, scroll, common):
        self.scroll = scroll
        self.common = common
        self.points_file = root / "data" / ("p3s4_eval_points.npz" if scroll == "0841" else "p1447_points.npz")
        self.tiles = root / "results" / ("p1v2_stage1" if scroll == "0841" else "p1447_partA") / "crop.npz"
        with np.load(root / "data" / f"{scroll}_probes.npz", allow_pickle=False) as data:
            self.ids = data["subset_ids"]

        data_dir = Path(os.environ.get("INK_DATA", root / "data"))
        self.meshes = []
        self.surface_roots = []
        self.surface_dir = data_dir / ("p1v2_sv" if scroll == "0841" else "p1447_sv")
        self.surface_manifest = common.manifest([f"{self.surface_dir}:{data_dir / (self.surface_dir.name + '_manifest.json')}"])
        if scroll == "0841":
            self.side, self.depth, self.layer_center = 266, 28, 13.5
            v_id, pitch, ct_pitch = "20250821151531", "9.366um", "9.366um"
            scan = "9.366um-1.2m-113keV"
            folder = data_dir / "p1_mesh"
            ct_dir = data_dir / "p1v2_ct"
            crop_json = data_dir / "p1v2_crops.json"
            with np.load(data_dir / "p1v2_canvas_fix.npz", allow_pickle=False) as data:
                self.canvas = data["cprime"]
            self.segment = np.zeros(len(self.canvas), dtype=int)
        else:
            self.side, self.depth, self.layer_center = 289, 31, 15.0
            v_id, pitch, ct_pitch = "20250521151220", "8.64um", "8.640um"
            scan = "8.64um-1.2m-116keV"
            folder = data_dir / "p1447_bucket"
            ct_dir = data_dir / "p1447_ct"
            crop_json = data_dir / "p1447_crops.json"
            with np.load(data_dir / "p1447_points.npz", allow_pickle=False) as data:
                self.canvas, self.segment = data["cp"], data["seg"]

        for segment, sid in SEGMENTS[scroll]:
            stem = f"PHerc{scroll}__segments__{sid}-{segment}__mesh__{sid}-on-{v_id}-{pitch}.tifxyz"
            self.meshes.append(load_mesh(folder, stem, common))
            self.surface_roots.append(f"PHerc{scroll}/segments/{sid}-{segment}/surface-volumes/{scan}-volume-{v_id}.zarr/0")
        all_crops = load_json(crop_json)
        self.origins = np.array(all_crops["crops"])
        self.assigned = np.array(all_crops["point_crop"])
        needed = {tuple(self.origins[self.assigned[i]]) for i in self.ids}
        old = load_json(root / "results" / "infer_full" / scroll / "origins.json")
        if needed != {tuple(origin) for origin in old["origins"]}:
            raise RuntimeError(f"{scroll}: assigned crops differ from PVOL")
        expected = 3000 if scroll == "0841" else 861
        if len(self.ids) != expected or len(np.unique(self.ids)) != expected:
            raise RuntimeError(f"{scroll}: point IDs differ from the expected PVOL cohort")
        ct_scan = scan.replace(pitch, ct_pitch, 1)
        self.ct_root = f"PHerc{scroll}/volumes/{v_id}-{ct_scan}-masked.zarr/0"
        ct_specs = [f"{ct_dir}:{data_dir / (ct_dir.name + '_manifest.json')}"]
        if scroll == "0841":
            ct_specs.insert(0, f"{data_dir / 'p9_eval_ct'}:{data_dir / 'p3s4_eval_ct_manifest.json'},{data_dir / 'p9_evalx_manifest.json'}")
        self.ct_manifest = common.manifest(ct_specs)
        self.reader = common.ChunkReader(self.ct_root, self.ct_manifest, cache=96)

    def verify_crop_inventory(self):
        for crop in sorted(set(self.assigned[self.ids])):
            origin = self.origins[crop]
            for z, y, x in self.common.chunks_of_box(origin, origin + self.side):
                key = f"{self.ct_root}/{z}/{y}/{x}"
                entry = self.ct_manifest.get(key)
                if entry is None or "error" in entry[1]:
                    raise RuntimeError(f"Unusable CT chunk in a registered crop: {key}")
                path = Path(entry[0]) / key.replace("/", "__")
                if not path.is_file() or path.stat().st_size != entry[1]["bytes"]:
                    raise RuntimeError(f"Missing or incomplete CT file: {path}")

    def crop(self, crop_id):
        origin = self.origins[crop_id]
        block = self.reader.block(origin, origin + self.side).astype(np.float32)
        if self.reader.missing:
            raise RuntimeError(f"Missing CT chunk(s): {sorted(self.reader.missing)}")
        return origin, block

    def anchor_ids(self):
        crop_ids = np.unique(self.assigned[self.ids])
        indices = np.rint(np.linspace(0, len(crop_ids) - 1, CHECK_POINTS)).astype(int)
        return [int(np.min(self.ids[self.assigned[self.ids] == crop_ids[k]])) for k in indices]

    @lru_cache(maxsize=24)
    def surface_chunk(self, segment, y, x):
        key = f"{self.surface_roots[segment]}/0/{y}/{x}"
        entry = self.surface_manifest.get(key)
        if entry is None or "error" in entry[1]:
            return None
        return np.frombuffer(self.common.read_bytes(self.surface_manifest, key), np.uint8).reshape(self.depth, 128, 128)

    def published_profile(self, i):
        s = int(self.segment[i])
        y, x = self.canvas[i]
        base_y, base_x = np.floor([y, x]).astype(int)
        stack = np.empty((self.depth, 2, 2), dtype=np.float32)
        for dy in range(2):
            for dx in range(2):
                cy, py = divmod(base_y + dy, 128)
                cx, px = divmod(base_x + dx, 128)
                chunk = self.surface_chunk(s, cy, cx)
                if chunk is None:
                    return None
                stack[:, dy, dx] = chunk[:, py, px]
        kk = self.layer_center - OFFSETS
        return map_coordinates(stack, [kk, np.full(len(kk), y - base_y), np.full(len(kk), x - base_x)], order=1)


def center_frame(mesh, canvas):
    g = (np.array(canvas, dtype=float)[:, None] + 0.5) * STEP
    if not mesh.ok_with_normal(g)[0]:
        return None
    center = mesh.pos(g)[0]
    dy = (mesh.pos(g + [[0.5], [0.0]]) - mesh.pos(g - [[0.5], [0.0]]))[0]
    dx = (mesh.pos(g + [[0.0], [0.5]]) - mesh.pos(g - [[0.0], [0.5]]))[0]
    normal = np.cross(dx, dy)
    length = np.linalg.norm(normal)
    if not np.isfinite(length) or length <= 1e-10:
        return None
    return g, center[::-1], np.stack([dy[::-1], dx[::-1]]) * STEP, (normal / length)[::-1]


def inside_stack(points, normals, size):
    left = points + OFFSETS[0] * normals
    right = points + OFFSETS[-1] * normals
    return ((left >= 0) & (left <= size - 1) & (right >= 0) & (right <= size - 1)).all(axis=1)


def render_pair(raw, origin, mesh, canvas):
    frame = center_frame(mesh, canvas)
    if frame is None:
        return None, 0
    g, center, basis, normal = frame
    grid = g + PIXELS * STEP
    indices = np.flatnonzero(mesh.ok_with_normal(grid))
    curved = mesh.pos(grid[:, indices])[:, ::-1] - origin
    curved_normals = mesh.normal(grid[:, indices])[:, ::-1]
    plane = center - origin + PIXELS[:, indices].T @ basis
    valid = inside_stack(curved, curved_normals, raw.shape[0]) & inside_stack(plane, normal, raw.shape[0])
    indices = indices[valid]
    if len(indices) < MIN_PIXELS or CENTER not in indices:
        return None, len(indices)
    curved, curved_normals, plane = curved[valid], curved_normals[valid], plane[valid]
    center_index = np.searchsorted(indices, CENTER)
    q_s = curved[center_index] + OFFSETS[:, None] * curved_normals[center_index]
    q_t = plane[center_index] + OFFSETS[:, None] * normal
    if not np.allclose(q_s, q_t, atol=1e-8, rtol=0):
        raise RuntimeError("The pair's two center profiles do not coincide")
    pair = np.zeros((2, len(OFFSETS), TILE * TILE), dtype=np.float32)
    for k, offset in enumerate(OFFSETS):
        pair[0, k, indices] = map_coordinates(raw, (curved + offset * curved_normals).T, order=1)
        pair[1, k, indices] = map_coordinates(raw, (plane + offset * normal).T, order=1)
    return pair.reshape(2, len(OFFSETS), TILE, TILE), len(indices)


def synthetic_anchor(common):
    y, x = np.indices((28, 28), dtype=float)
    raw = np.broadcast_to(np.arange(96, dtype=np.float32)[:, None, None], (96,) * 3).copy()
    center = np.array([13 / STEP - 0.5, 13 / STEP - 0.5])
    z = x * 0.0 + 48.0
    xyz = np.stack((13.0 + 2.5 * x, 13.0 + 2.5 * y, z))
    flat, flat_count = render_pair(raw, np.zeros(3), common.Tifxyz(xyz), center)
    if flat is None or not np.array_equal(flat[0], flat[1]):
        raise RuntimeError("Flat synthetic pair is not pixel-identical")
    xyz[2] += 0.025 * ((x - 13) ** 2 + (y - 13) ** 2)
    curved, curved_count = render_pair(raw, np.zeros(3), common.Tifxyz(xyz), center)
    if curved is None or np.array_equal(curved[0], curved[1]) or not np.array_equal(curved[0, :, MID, MID], curved[1, :, MID, MID]):
        raise RuntimeError("Curved synthetic pair fails the expected centre/periphery check")
    return {"flat_equal": True, "curved_center_equal": True, "curved_periphery_differs": True,
            "flat_columns": flat_count, "curved_columns": curved_count}


def profile_anchor(case, i, origin, raw):
    frame = center_frame(case.meshes[case.segment[i]], case.canvas[i])
    published = case.published_profile(i)
    if frame is None or published is None:
        return None
    _, center, _, normal = frame
    coord = center - origin + OFFSETS[:, None] * normal
    if np.any(coord < 0) or np.any(coord > case.side - 1):
        return None
    native = map_coordinates(raw, coord.T, order=1)
    if np.std(native) == 0 or np.std(published) == 0:
        return None
    return float(np.corrcoef(native, published)[0, 1])


def preflight(case, reader, bench):
    profiles, renders, timings, queue = [], [], [], []
    def time_reader():
        started = perf_counter()
        reader(queue)
        timings.append(perf_counter() - started)
        queue.clear()

    for i in case.anchor_ids():
        origin, raw = case.crop(case.assigned[i])
        profiles.append(profile_anchor(case, i, origin, raw))
        if bench:
            started = perf_counter()
            pair, _ = render_pair(raw, origin, case.meshes[case.segment[i]], case.canvas[i])
            renders.append(perf_counter() - started)
            if pair is not None:
                queue.extend(pair)
            if len(queue) == 4:
                time_reader()
    if queue:
        time_reader()
    r = [x for x in profiles if x is not None and np.isfinite(x)]
    result = {"point_ids": case.anchor_ids(), "n_profiles": len(r), "median_r": float(np.median(r)) if r else None,
              "profile_r": profiles, "passed": len(r) >= 6 and float(np.median(r)) >= 0.90}
    if bench:
        result.update(render_seconds_per_pair=renders, cpu_reader_seconds_per_batch=timings)
    return result


def estimate_stats(case, scores, common_pixels):
    with np.load(case.points_file, allow_pickle=False) as group:
        cls_all = group["cls"][case.ids].astype(bool)
        blocks_all = group["block"][case.ids]
    with np.load(case.tiles, allow_pickle=False) as tiles:
        m = tiles["M"][case.ids]
    valid = np.isfinite(scores).all(axis=1)
    y, blocks, pred = cls_all[valid], blocks_all[valid], scores[valid]
    groups = [np.flatnonzero(blocks == k) for k in np.unique(blocks)]
    if not groups or not y.any() or y.all():
        raise RuntimeError("No mixed-class subset after paired geometry checks")
    def aucs(ids):
        selected, labels = pred[ids], y[ids]
        s, t = [case.common.auc(selected[labels, j], selected[~labels, j]) for j in (0, 1)]
        return s, t, s - t

    rng = np.random.default_rng(20261244)
    boot = []
    for _ in range(2000):
        sample = np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))])
        if y[sample].any() and not y[sample].all():
            boot.append(aucs(sample))
    s, t, delta = aucs(np.arange(len(y)))
    intervals = np.percentile(boot, (2.5, 97.5), axis=0).T.tolist()
    return {"points": len(case.ids), "paired": int(valid.sum()), "coverage": float(valid.mean()),
            "excluded_ink": int((~valid & cls_all).sum()), "excluded_no_ink": int((~valid & ~cls_all).sum()),
            "blocks": len(groups), "median_shared_fraction": float(np.median(common_pixels[valid]) / TILE**2),
            "auc_surface": s, "auc_surface_ci95": intervals[0], "auc_tangent": t, "auc_tangent_ci95": intervals[1],
            "delta_auc": delta, "delta_ci95": intervals[2], "n_bootstrap": len(boot),
            "earlier_M_auc_on_matched_ids": case.common.auc(m[valid][y], m[valid][~y])}


def run_case(case, reader, output, device, deadline):
    path = output / f"pairs_{case.scroll}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if not np.array_equal(saved["ids"], case.ids) or saved["device"].item() != device:
                raise RuntimeError("Saved scores use another device or another cohort")
            scores, mask_counts, done = saved["scores"], saved["mask_counts"], saved["done"]
    else:
        scores = np.full((len(case.ids), 2), np.nan)
        mask_counts = np.zeros(len(case.ids), dtype=int)
        done = np.zeros(len(case.ids), dtype=bool)

    def save():
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, ids=case.ids, scores=scores, mask_counts=mask_counts, done=done, device=device)
        tmp.replace(path)

    def flush(positions, pairs):
        predictions = reader(pairs)
        scores[positions] = np.array([image[MID, MID] for image in predictions]).reshape(len(positions), 2)
        done[positions] = True
        pairs.clear()
        positions.clear()

    for crop in np.unique(case.assigned[case.ids]):
        indices = np.flatnonzero((case.assigned[case.ids] == crop) & ~done)
        if not len(indices):
            continue
        origin, raw = case.crop(crop)
        positions, pairs = [], []
        for j in indices:
            if perf_counter() + 10 >= deadline:
                if pairs:
                    flush(positions, pairs)
                save()
                return None
            i = case.ids[j]
            pair, mask_counts[j] = render_pair(raw, origin, case.meshes[case.segment[i]], case.canvas[i])
            if pair is None:
                done[j] = True
                continue
            positions.append(j)
            pairs.extend(pair)
            if len(pairs) == 4:
                flush(positions, pairs)
        if pairs:
            flush(positions, pairs)
        save()
        print(case.scroll, "processed", int(done.sum()), "of", len(done), flush=True)
    return estimate_stats(case, scores, mask_counts)


def verdict(rows):
    passes = [row["delta_auc"] >= 0.03 and row["delta_ci95"][0] > 0.0 for row in rows]
    if all(passes):
        return "practical gain reproduced"
    if any(passes):
        return "support on one scroll"
    if all(row["delta_ci95"][1] < 0.03 for row in rows):
        return "no support for a gain of this size on either scroll"
    return "inconclusive for the specified effect size"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["preflight", "run"])
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=["cpu", "mps"])
    parser.add_argument("--budget-minutes", type=float)
    args = parser.parse_args()
    if args.mode == "run" and (args.device is None or not args.budget_minutes or args.budget_minutes < 1):
        parser.error("run requires an explicit --device and --budget-minutes")
    if args.mode == "preflight" and (args.device not in (None, "cpu") or args.budget_minutes is not None):
        parser.error("preflight is a fixed short CPU benchmark")
    root, output = args.root.resolve(), args.output.resolve()
    if root != Path(__file__).resolve().parents[1]:
        parser.error("root must be the project containing this driver and the registered reader")
    output.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    inference = local_module("73_infer_volume")
    common = inference.C
    payload = {"synthetic": synthetic_anchor(common), "anchors": {}}
    cases = [Scroll(root, scroll, common) for scroll in SEGMENTS]
    for case in cases:
        case.verify_crop_inventory()

    import torch

    torch.set_num_threads(6)
    if args.mode == "preflight":
        reader = inference.reader_fn("cpu")
        for case in cases:
            payload["anchors"][case.scroll] = preflight(case, reader, bench=True)
            print(case.scroll, payload["anchors"][case.scroll], flush=True)
        payload["elapsed_seconds"] = perf_counter() - start
        save_json(output / "preflight.json", payload)
    else:
        for case in cases:
            payload["anchors"][case.scroll] = preflight(case, None, bench=False)
        save_json(output / "run_anchors.json", payload)

    for name, anchor in payload["anchors"].items():
        if not anchor["passed"]:
            raise RuntimeError(f"{name}: published layer profile anchor failed: {anchor}")
    if args.mode == "preflight":
        return

    reader = inference.reader_fn(args.device)
    deadline = start + 60 * args.budget_minutes
    payload.update(device=args.device, results={})
    for case in cases:
        row = run_case(case, reader, output, args.device, deadline)
        if row is None:
            payload["status"] = "budget reached; partial scores saved"
            break
        payload["results"][case.scroll] = row
        save_json(output / "result.json", payload)
    if len(payload["results"]) == len(cases):
        payload["status"] = "complete"
        payload["verdict"] = verdict(list(payload["results"].values()))
    payload["elapsed_seconds"] = perf_counter() - start
    save_json(output / "result.json", payload)


if __name__ == "__main__":
    main()
