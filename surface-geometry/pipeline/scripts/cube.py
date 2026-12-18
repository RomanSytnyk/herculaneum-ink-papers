"""Predict ink in one native uint8 CT cube in Z,Y,X order."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np


def load_pipeline():
    path = Path(__file__).with_name('73_infer_volume.py')
    spec = importlib.util.spec_from_file_location('pipeline', path)
    pipeline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pipeline)
    return pipeline


def predict(raw, pitch, model, reader, surface):
    if raw.ndim != 3 or len(set(raw.shape)) != 1 or raw.dtype != np.uint8:
        raise ValueError('Input must be a cubic uint8 array')
    if not np.isfinite(pitch) or pitch <= 0 or raw.shape[0] * pitch > 2500 or raw.shape[0] < 128:
        raise ValueError('Expected at least 128 samples per axis and a width of at most 2500 micrometres')
    if np.count_nonzero(raw) < 0.01 * raw.size:
        return np.zeros_like(raw), np.zeros_like(raw, dtype=bool), {'skipped': 'outside scan'}
    prob = model.decode(model.quantize(surface(raw)), raw.shape)
    score, mask, info = model.process_crop(raw, prob, reader, 2, skip=0.05, bsz=4)
    if score is None:
        score = np.zeros_like(raw)
        mask = np.zeros_like(raw, dtype=bool)
    return score, mask, info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='CT cube (.npy)')
    parser.add_argument('output', type=Path, help='New .npz file with score and written fields')
    parser.add_argument('--voxel-um', type=float, required=True)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    if args.output.exists() or args.threads < 1:
        parser.error('Choose a new output file and a positive thread count')
    raw = np.load(args.input, allow_pickle=False)
    pipeline = load_pipeline()
    import torch
    torch.set_num_threads(args.threads)
    score, written, info = predict(raw, args.voxel_um, pipeline,
                                   lambda tiles: pipeline.reader_fn('cpu')(tiles),
                                   lambda cube: pipeline.m7_fn('cpu')(cube))
    with args.output.open('xb') as f:
        np.savez_compressed(f, score=score, written=written, voxel_um=args.voxel_um)
    print(json.dumps(info))


if __name__ == '__main__':
    main()
