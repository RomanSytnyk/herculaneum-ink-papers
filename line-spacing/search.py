"""The rule for small or tilted pieces: many windows and rotations, then the checks of spacing.measure.

A window is 28 mm wide and up to 60 mm tall. The image is also turned by -12, -6, 6 and 12 degrees.
The best window must pass all three checks, and another window or rotation that passes them
must give the same spacing within 5%. Used in Sections 4.4 and 4.6. The input is a map at 0.2 mm per
pixel and the covered area, as extract.load returns them.
"""
import numpy as np
import spacing as sp

ANGLES = (-12, -6, 0, 6, 12)
WIDTH, STEP, TALL = int(28 / sp.PX), int(6 / sp.PX), int(60 / sp.PX)


def turn(image, covered, angle):
    if not angle:
        return image, covered
    from scipy.ndimage import rotate
    a = rotate(np.where(covered, image, 0).astype(np.float32), angle, order=1, reshape=True)
    return a, rotate(covered.astype(np.float32), angle, order=1, reshape=True) > .99


def search(image, covered, seed=0):
    turned = {a: turn(image, covered, a) for a in ANGLES}
    found = []
    for angle, (a, m) in turned.items():
        columns = np.flatnonzero(m.any(0))
        if not len(columns):
            continue
        for x in range(columns[0], max(columns[0] + 1, columns[-1] + 2 - WIDTH), STEP):
            part = m[:, x:x + WIDTH]
            rows = np.flatnonzero(part.sum(1) >= .5 * WIDTH)
            if part.shape[1] < WIDTH or not len(rows):
                continue
            top, end = rows[0], rows[-1] + 1
            for y in ([top] if end - top <= TALL else range(top, end - TALL + 1, TALL // 2)):
                z = min(end, y + TALL)
                if (z - y) * sp.PX < 30 or part[y:z].mean() < .7:
                    continue
                p, c = sp.strips(a[y:z, x:x + WIDTH], part[y:z])
                if len(c) >= 6:
                    found.append((sp.best(p, c)[0], angle, x, y, z))
    if not found:
        return dict(spacing=np.nan, answer=False, windows=0)
    found.sort(key=lambda q: -q[0])
    checked = []
    for power, angle, x, y, z in found[:8]:
        a, m = (q[y:z, x:x + WIDTH] for q in turned[angle])
        p, c = sp.strips(a, m)
        r = sp.measure(p, c, *sp.strips(a.T, m.T), seed)
        checked.append((power / r['null'] if r['null'] == r['null'] else 0, r))
    checked.sort(key=lambda q: -q[0])
    first = checked[0][1]
    same = [r for _, r in checked[1:] if r['answer'] and abs(r['spacing'] / first['spacing'] - 1) <= .05]
    return dict(spacing=first['spacing'], answer=bool(first['answer'] and same), windows=len(found))
