"""List required objects, verify a local mirror or read one complete study crop. No network access."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
FOLDER = {'p1447_vol': 'p1447_bucket', 'p3s4_meta2': 'p3s4_meta', 'p3s4_eval_ct': 'p9_eval_ct',
          'p9_evalx': 'p9_eval_ct', 'p9b_s1b': 'p9b_s1'}
GROUPS = {
    '0841': 'p3s4_eval_ct p9_evalx p1v2_ct p1_mesh p1v2_sv p1v2_meta p1t p3s4_meta p3s4_meta2',
    '1447': 'p1447_ct p1447_bucket p1447_hf p1447_sv p1447_vol',
    'training': 'p3_ct p3s4_ct p9_ct p9_s1 p9b_ct p9b_s1 p9b_s1b',
}


def objects(group):
    for stem in GROUPS[group].split():
        manifest = json.loads((ROOT / 'data' / f'{stem}_manifest.json').read_text())
        for entry in manifest['objects']:
            if 'error' in entry:
                continue
            key = entry['key']
            local = Path(FOLDER.get(stem, stem)) / key.replace('/', '__')
            url = manifest['bucket'].rstrip('/') + '/' + quote(key, safe='/')
            yield key, local, url, entry


def check(file, entry):
    if file.stat().st_size != entry['bytes']:
        raise ValueError(f'Unexpected file size: {file}')
    with file.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != entry['sha256']:
            raise ValueError(f'Unexpected digest: {file}')


def crop_spec(scroll, index):
    import numpy as np
    if scroll == '0841':
        size, key = 266, 'PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr/0/'
    else:
        size, key = 289, 'PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr/0/'
    if scroll == "0841" and index == 0:
        origins = [json.loads((ROOT / "summary/mps_0841.json").read_text())["origin"]]
    else:
        origins = json.loads((ROOT / 'results/infer_full' / scroll / 'origins.json').read_text())['origins']
    if not 0 <= index < len(origins):
        raise ValueError('Crop index out of range')
    origin = np.array(sorted(origins)[index])
    chunks = itertools.product(*(range(v // 128, (v + size - 1) // 128 + 1) for v in origin))
    return size, origin, {key + '%d/%d/%d' % c: np.array(c) * 128 for c in chunks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['list', 'verify', 'extract'])
    parser.add_argument('group', choices=GROUPS)
    parser.add_argument('--data', type=Path, default=ROOT / 'data')
    parser.add_argument('--crop', type=int, help='Zero-based index in sorted origins')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.action == 'extract' and (args.crop is None or not args.output):
        parser.error('extract needs --crop and --output')
    if args.crop is not None:
        if args.group == 'training':
            parser.error('Choose an evaluation scroll for --crop')
        import numpy as np
        side, lo, needed = crop_spec(args.group, args.crop)
        if args.action == 'extract':
            cube = np.empty((side,) * 3, np.uint8)
    total = count = 0
    for key, local, url, entry in objects(args.group):
        if args.crop is not None and key not in needed:
            continue
        if args.crop is not None:
            start = needed.pop(key)
        total += entry['bytes']
        count += 1
        if args.action == 'list':
            print(url, local, entry['bytes'], entry['sha256'], sep='\t')
            continue
        file = args.data / local
        check(file, entry)
        if args.action == 'extract':
            chunk = np.fromfile(file, np.uint8).reshape((128,) * 3)
            a, b = np.maximum(start, lo), np.minimum(start + 128, lo + side)
            def region(base):
                return tuple(slice(x, y) for x, y in zip(a - base, b - base))
            cube[region(lo)] = chunk[region(start)]
    if args.crop is not None and needed:
        raise ValueError(f'Incomplete chunk inventory: {sorted(needed)[:3]}')
    if args.action == 'extract':
        with args.output.open('xb') as f:
            np.save(f, cube, allow_pickle=False)
        print('Origin Z,Y,X', *lo)
    if args.action != 'list':
        print(f'{count} files verified ({total} bytes)')


if __name__ == '__main__':
    main()
