"""Build the study geometry locally from the selected points and external meshes."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(obj, stream, indent=2)


def calibration(index):
    """Use the original inter-scan transforms and the study's median corrections."""
    records = read(index)["samples"]
    for scroll, src, dst in [("0841", "20260319124803", "20250821151531"),
                             ("0139", "20260102150214", "20250728140407")]:
        name = "PHerc" + scroll
        if name not in records and scroll == "0139":
            continue
        transforms = records[name]["sample"]["properties"]["volume_transforms"]
        matches = [t for row in transforms if row["from_volume_id"] == src
                   for t in row["transforms"] if t["to_volume_id"] == dst
                   and t["revision"] == 2]
        if len(matches) != 1:
            raise ValueError(f"Expected one study transform for {name}")
        if scroll == "0139":
            write(DATA / "uf_transform.json", {"transforms": {name: {"A": matches[0]["matrix"]}}})
            write(DATA / "uf_shift.json", {"summary": {"median_shift_zyx": {name: [0.75, -0.25, -0.5]}}})
    write(RESULTS / "p3s4_anchor_a3.json", {"corr_xyz": [0., 0., 1.5], "median_shift_zyx": [1.5, 0., 0.]})


def normals(folder, sc, segment, grid):
    import tifffile
    xyz = []
    for axis in "xyz":
        path, = (DATA / folder).glob(f"PHerc{sc}*{segment}__mesh*__{axis}.tif")
        xyz.append(tifffile.imread(path).astype(float))

    def field(q):
        return np.stack([map_coordinates(c, q.T, order=1) for c in xyz], axis=1)

    dy, dx = np.eye(2) / 2
    cross = np.cross(field(grid + dx) - field(grid - dx), field(grid + dy) - field(grid - dy))
    length = np.linalg.norm(cross, axis=1)
    if not np.all(np.isfinite(length) & (length > 0)):
        raise ValueError("Invalid normal")
    return (cross / length[:, None])[:, ::-1]


def geometry(sc):
    first = sc == "0841"
    crops = read(DATA / ("p1v2_crops.json" if first else "p1447_crops.json"))
    n = len(crops["crops"])
    if n != (156 if first else 394):
        raise ValueError(f"Unexpected crop count for PHerc{sc}")
    selected = np.arange(n) if first else np.random.default_rng(20261229).permutation(n)[:120]
    ids = np.flatnonzero(np.isin(crops["point_crop"], selected))
    if len(ids) != (3000 if first else 861):
        raise ValueError("Unexpected local sample size")
    if first:
        matrix = np.array(read(DATA / "p3s4_eval_plan.json")["A"])
        corr = read(RESULTS / "p3s4_anchor_a3.json")["corr_xyz"]
        with np.load(DATA / "p3s4_eval_points.npz") as points:
            pos = (points["thin_zyx"][ids, ::-1] @ matrix[:, :3].T + matrix[:, 3] + corr)[:, ::-1]
        with np.load(DATA / "p1v2_canvas_fix.npz") as canvas:
            cp = canvas["cprime"][ids]
        seg = np.zeros(len(ids), int)
        folder, segments = "p1_mesh", ["w00"]
    else:
        with np.load(DATA / "p1447_points.npz") as points:
            pos, cp, seg = (points[k][ids] for k in ("zyx", "cp", "seg"))
        folder, segments = "p1447_bucket", ["w058", "w060"]
    normal = np.empty_like(pos)
    for i, segment in enumerate(segments):
        normal[seg == i] = normals(folder, sc, segment, (cp[seg == i] + .5) * .05)
    with (DATA / f"{sc}_probes.npz").open("xb") as f:
        np.savez_compressed(f, subset_ids=ids, zyx=pos, normal_zyx=normal, canvas=cp, segment=seg)
    if not first:
        write(DATA / "p1447_subset.json", {"subset_seed": 20261229, "subset_crops": selected.tolist()})
    origins = sorted(crops["crops"][i] for i in selected)
    write(RESULTS / "infer_full" / sc / "origins.json", {"origins": origins})
    print(f"PHerc{sc}: {len(ids)} points, {len(origins)} cubes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["calibration", "0841", "1447"])
    parser.add_argument("--index", type=Path)
    args = parser.parse_args()
    if args.step == "calibration":
        if not args.index:
            parser.error("Supply the volume index with --index")
        calibration(args.index)
    else:
        geometry(args.step)
