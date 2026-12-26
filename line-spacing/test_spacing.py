"""Synthetic checks. Run: python3 -I -B test_spacing.py"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from scipy.ndimage import zoom
import spacing as sp

rng = np.random.default_rng(5)
H, W = int(55 / sp.PX), int(45 / sp.PX)
covered = np.ones((H, W), bool)
depth = np.arange(H) * sp.PX


def run(strength, sheets=60):
    answers, errors = 0, []
    for i in range(sheets):
        true = rng.uniform(4, 7)
        noise = zoom(rng.normal(size=(H // 3 + 2, W // 3 + 2)), 3, order=1)[:H, :W]
        image = noise + strength * (np.cos(2 * np.pi * (depth / true + rng.random()))[:, None] > .3)
        r = sp.measure(*sp.strips(image, covered), *sp.strips(image.T, covered.T), i)
        answers += r['answer']
        if r['answer'] and strength:
            errors.append(abs(r['spacing'] / true - 1))
    return answers, max(errors, default=0)


empty, weak, clear = run(0), run(.25), run(.6)
print('no rows: answered', empty[0], 'of 60')
print('weak rows: answered', weak[0], 'of 60, largest error %.1f%%' % (100 * weak[1]))
print('clear rows: answered', clear[0], 'of 60, largest error %.1f%%' % (100 * clear[1]))
assert empty[0] <= 3 and weak[0] >= 45 and weak[1] < .05 and clear[0] >= 57 and clear[1] < .03
grid = [sp.fit_grid(2 + 5.3 * np.array(k)) for k in ([0, 1, 2, 3, 5, 6], [0, 2, 3, 4, 7], [0, 1, 2])]
assert abs(grid[0] - 5.3) < 1e-6 and abs(grid[1] - 5.3) < 1e-6 and grid[2] is None
print('PASS')
