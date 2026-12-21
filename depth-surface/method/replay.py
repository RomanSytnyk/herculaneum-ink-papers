"""Optional CPU replay of the four paired inputs from a prepared PTAN study."""

import argparse
import hashlib
import os
from pathlib import Path
import runpy
import sys
from types import ModuleType, SimpleNamespace

import numpy as np


WEIGHTS = "ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a"
SCROLLS = {"0841": (3000, 1500, 125), "1447": (861, 429, 105)}


def load(path):
    return SimpleNamespace(**runpy.run_path(str(path)))


def reader(root):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    assets = Path(os.environ.get("INK_ASSETS", root)) / "thirdparty_p1v2"
    weights = assets / "reader_v3_hf" / "reader-v3.pth"
    with weights.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != WEIGHTS:
            raise ValueError("Unexpected reader-v3 checkpoint")
    villa = assets / "src" / "villa_47a9c37"
    sys.path[:0] = [str(villa / "ink-detection"), str(villa / "vesuvius" / "src")]
    # As in the pipeline, load local model modules without the package installer.
    package = ModuleType("vesuvius")
    package.__path__ = [str(villa / "vesuvius" / "src" / "vesuvius")]
    sys.modules["vesuvius"] = package
    import torch
    from koine_machines.inference import infer

    state = torch.load(str(weights), map_location="cpu", weights_only=True)
    model = infer.build_repo_training_model_bundle(state, str(weights)).model.cpu().eval()

    @torch.inference_mode()
    def predict(batch):
        x = torch.from_numpy(batch[:, None])
        p, _ = infer.logits_to_probabilities(model(x), image_hw=(384, 384), logged_resize=True)
        return p[:, 0, 192, 192].float().numpy()

    return predict


def initialise(root, case, modes):
    sc = case.scroll
    ids = case.ids
    with np.load(case.points_file, allow_pickle=False) as table:
        y = table["cls"][ids].astype(bool)
        blk = table["block"][ids]
    n = len(ids)
    if (n, int(y.sum()), len(np.unique(blk))) != SCROLLS[sc]:
        raise ValueError(f"Unexpected cohort for {sc}")
    path = root / "results" / "ptan" / f"pairs_{sc}.npz"
    with np.load(path, allow_pickle=False) as archive:
        if (not np.array_equal(ids, archive["ids"]) or archive["done"].shape != (n,)
                or not archive["done"].all()):
            raise ValueError(f"PTAN point order or completion check failed for {sc}")
        ref = archive["scores"]
        counts = archive["mask_counts"]
    if (ref.shape != (n, 2) or not np.isfinite(ref).all() or
            ref.min() < 0 or ref.max() > 1 or counts.shape != (n,)):
        raise ValueError(f"Missing or invalid PTAN references for {sc}")
    return dict(ids=ids, y=y, blk=blk, reference=ref, valid=counts, modes=np.array(modes),
                crop=case.assigned[ids], segment=case.segment[ids], done=np.zeros(n, bool),
                score=np.full((n, 4, 2), np.nan), fallback=np.zeros((n, 4, 2), bool),
                centre_error=np.full((n, 4), np.nan))


def reference_matches(arrays, digest):
    """Check the same fields as normalisation/encode.py before a long replay."""
    h = hashlib.sha256()
    for key in ("ids", "blk", "y", "valid", "reference"):
        dtype = "<f8" if key == "reference" else "<i8"
        h.update(arrays[key].astype(dtype).tobytes())
    return h.hexdigest() == digest


def score_batch(items, predict):
    """Keep the original order of views within each point and modes within a batch."""
    scores = np.empty((len(items), 4, 2))
    for k in range(4):
        batch = np.concatenate([item.tiles[k] for item in items])
        values = predict(batch)
        if values.shape != (len(batch),) or not np.isfinite(values).all() or (
                values.min() < 0 or values.max() > 1):
            raise ValueError("Invalid centre scores")
        scores[:, k] = values.reshape(-1, 2)
    return scores


def replay(case, arrays, render, method, predict):
    for crop in np.unique(arrays["crop"]):
        origin, cube = case.crop(crop)
        positions = np.flatnonzero(arrays["crop"] == crop)
        for start in range(0, len(positions), 2):
            slots = positions[start:start + 2]
            items = []
            for j in slots:
                i = case.ids[j]
                mesh = case.meshes[case.segment[i]]

                def checked(*args, expected=arrays["valid"][j]):
                    pair, count = render(*args)
                    if count != expected:
                        raise ValueError("Mask count differs from PTAN")
                    return pair, count

                item = method.render_inputs(checked, cube, origin, mesh, case.canvas[i])
                if item.centre_error[[1, 3]].any():
                    raise ValueError("Central profiles differ after joint scaling")
                arrays["fallback"][j] = item.fallback
                arrays["centre_error"][j] = item.centre_error
                items.append(item)
            arrays["score"][slots] = score_batch(items, predict)
            arrays["done"][slots] = True
        print(case.scroll, int(arrays["done"].sum()), "points complete", flush=True)


def summarise_local(folder):
    """Report a new run separately. The published counts and verifier stay fixed."""
    import csv
    src = Path(__file__).resolve().parents[1] / "normalisation"
    encoder, analysis = load(src / "encode.py"), load(src / "verify.py")
    estimates, contrasts = [], []
    for sc, (n, ink, blocks) in SCROLLS.items():
        with np.load(folder / f"results_{sc}.npz", allow_pickle=False) as data:
            y = data["y"].astype(bool)
            names, index = np.unique(data["blk"], return_inverse=True)
            a, ref = data["score"], data["reference"]
            if not (len(names) == blocks and y.shape == index.shape == (n,) and y.sum() == ink
                    and a.shape == (n, 4, 2) and ref.shape == (n, 2)
                    and np.array_equal(data["modes"], encoder.MODES)
                    and data["done"].shape == (n,) and data["done"].all()):
                raise ValueError(f"{sc}: incomplete or inconsistent local scores")
            joined = np.concatenate((a, ref[:, None, :]), axis=1)
            if not (np.isfinite(joined).all() and joined.min() >= 0 and joined.max() <= 1):
                raise ValueError(f"{sc}: invalid probabilities")
            sizes, wins = encoder.count_pairs(y, index, joined, blocks)
        result = analysis.resample(sizes.astype(np.int64), wins.astype(np.float64))
        analysis.summarise(sc, result, estimates, contrasts)
    for name, rows in [("estimates", estimates), ("contrasts", contrasts)]:
        with (folder / f"local_{name}.csv").open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print("Local estimates and contrasts calculated. See the separate test against the paper's counts.")



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pipeline", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--run", action="store_true", help="Run the full CPU model after checks")
    args = parser.parse_args()
    root = args.pipeline.resolve()
    method = load(Path(__file__).with_name("paired_inputs.py"))
    encoder = load(Path(__file__).resolve().parents[1] / "normalisation" / "encode.py")
    scripts = root / "scripts"
    pt = load(scripts / "80_ptan_surface_tangent.py")
    common = load(scripts / "p3s4_common.py")
    cases = []
    for sc in SCROLLS:
        case = pt.Scroll(root, sc, common)
        arrays = initialise(root, case, method.MODES)
        if not reference_matches(arrays, encoder.COHORT[sc][-1]):
            print(sc, "Local PTAN reference differs. The paper encoder will reject this replay.")
        else:
            print(sc, "Cohort and PTAN reference match the paper.")
        case.verify_crop_inventory()
        cases.append((case, arrays))
        print(sc, len(case.ids), "PTAN references and CT inventory checked")
    if not args.run:
        return
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError("Choose a new or empty output directory")
    predict = reader(root)
    out.mkdir(parents=True, exist_ok=True)
    for case, arrays in cases:
        replay(case, arrays, pt.render_pair, method, predict)
        if not arrays["done"].all():
            raise RuntimeError("Incomplete scores")
        with (out / f"results_{case.scroll}.npz").open("xb") as f:
            np.savez_compressed(f, **arrays)
        error = np.abs(arrays["score"][:, 0] - arrays["reference"])
        print(case.scroll, "maximum absolute S0 score difference", float(error.max()))

    summarise_local(out)


if __name__ == "__main__":
    main()
