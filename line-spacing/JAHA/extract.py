"""Optional: rebuild data/areas.npz and data/two_scans.npz from the public ink maps.

    python3 -I -B extract.py get MAPS          download the maps listed in data/maps.csv
    python3 -I -B extract.py build MAPS OUT    make the two files again and compare them
"""
import csv
import hashlib
from pathlib import Path
import sys
import urllib.request

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import spacing as sp

BUCKET = 'https://vesuvius-challenge-open-data.s3.amazonaws.com/'


def read(name):
    with (HERE / 'data' / name).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def get(folder):
    folder.mkdir(parents=True, exist_ok=True)
    rows = read('maps.csv')
    for i, r in enumerate(rows, 1):
        path = folder / r['key'].replace('/', '__')
        if not path.exists():
            with urllib.request.urlopen(BUCKET + r['key'], timeout=60) as f:
                path.write_bytes(f.read())
        if hashlib.sha256(path.read_bytes()).hexdigest() != r['sha256']:
            raise SystemExit('Checksum mismatch: ' + r['key'])
        if i % 25 == 0 or i == len(rows):
            print(i, 'of', len(rows), flush=True)


def load(folder, key):
    """Ink map at 0.2 mm per pixel and the covered area. The outer 1 mm is removed."""
    from PIL import Image
    from scipy.ndimage import binary_erosion
    Image.MAX_IMAGE_PIXELS = None
    name = key.rsplit('/', 1)[1]
    micron = float(name.split('um-')[0].rsplit('-', 1)[1]) * 8 * (2 if '-L1-' in name else 1)
    a = np.asarray(Image.open(folder / key.replace('/', '__')).convert('L'), np.float32)
    v = (a > 8).astype(np.float32)
    k = micron / 1000 / sp.PX
    size = max(1, round(a.shape[1] * k)), max(1, round(a.shape[0] * k))
    image = np.asarray(Image.fromarray(a * v).resize(size, Image.BOX))
    share = np.asarray(Image.fromarray(v).resize(size, Image.BOX))
    covered = binary_erosion(share > .99, iterations=5, border_value=0)
    return np.where(covered, image / np.maximum(share, 1e-3), 0), covered


def build(folder, out):
    from PIL import Image
    out.mkdir(parents=True, exist_ok=False)
    cache, width, new = {}, int(45 / sp.PX), {}
    for i, r in enumerate(read('areas.csv')):
        if r['key'] not in cache:
            cache = {r['key']: load(folder, r['key'])}
        a, m = cache[r['key']]
        if int(r['turned']):
            a, m = a.T, m.T
        cut = np.s_[int(r['y']):int(r['y']) + int(r['height']), int(r['x']):int(r['x']) + width]
        a, m = a[cut], m[cut]
        p, c = sp.strips(a, m)
        q, d = sp.strips(a.T, m.T)
        new.update({f'p{i}': p.astype('f4'), f'c{i}': c, f'q{i}': q.astype('f4'), f'd{i}': d})
    np.savez_compressed(out / 'areas.npz', **new)
    new, w, h, step = {}, int(40 / sp.PX), int(22 / sp.PX), int(8 / sp.PX)
    for r in read('two_scans.csv'):
        a, m = load(folder, r['key_a'])
        b, n = load(folder, r['key_b'])
        fit = lambda x: np.asarray(Image.fromarray(x.astype(np.float32)).resize(a.shape[::-1], Image.BILINEAR))
        both = m & (fit(n) > .5)
        for k, x in (('a', np.where(both, a, 0)), ('b', np.where(both, fit(b), 0))):
            found = []
            for y in range(0, a.shape[0] - h + 1, step):
                for z in range(0, a.shape[1] - w + 1, step):
                    cut = np.s_[y:y + h, z:z + w]
                    if both[cut].mean() >= .7:
                        p, c = sp.strips(x[cut], both[cut])
                        if len(c) >= 5:
                            found.append((p, c))
            if found:
                p, c = np.zeros((len(found), 8, h), 'f4'), np.full((len(found), 8), np.nan)
                for j, (u, v) in enumerate(found):
                    p[j, :len(v)], c[j, :len(v)] = u, v
                new[f"p{r['id']}{k}"], new[f"c{r['id']}{k}"] = p, c
    np.savez_compressed(out / 'two_scans.npz', **new)
    for name in ('areas.npz', 'two_scans.npz'):
        with np.load(out / name) as x, np.load(HERE / 'data' / name) as y:
            if sorted(x) != sorted(y):
                raise SystemExit(name + ' has different entries')
            worst = max((np.nanmax(np.abs(x[k].astype(float) - y[k])) for k in y if y[k].size), default=0)
        if worst > 1e-5:
            raise SystemExit(f'{name} differs by {worst}')
        print(f'{name} agrees. Largest difference {worst:.1e}.')


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == 'get':
        get(Path(sys.argv[2]))
    elif len(sys.argv) == 4 and sys.argv[1] == 'build':
        build(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        raise SystemExit(__doc__)
