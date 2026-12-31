"""Line spacing from an ink map: the rhythm that eight strips of a sheet have in common.

All lengths are in millimetres. Maps are resampled to PX = 0.2 mm before anything else.
"""
import numpy as np

PX = .2                                       # mm per pixel after resampling
NF = 4096                                     # length of the Fourier transform
SLOPES = np.tan(np.radians(np.arange(-3, 4)))  # rows may slope by -3 to +3 degrees
FREQ = np.fft.rfftfreq(NF)
BAND = np.flatnonzero((FREQ >= PX / 9) & (FREQ <= PX / 3.5))  # spacings of 3.5 to 9 mm


def bandpass(profile, weight):
    """Keep sizes between about 2.5 and 15 mm. weight is the covered share of each pixel row."""
    from scipy.ndimage import gaussian_filter1d
    def smooth(sigma):
        return (gaussian_filter1d(profile * weight, sigma, mode='constant')
                / np.maximum(gaussian_filter1d(weight, sigma, mode='constant'), 1e-3))
    out = (smooth(2.5 / 2.355 / 2 / PX) - smooth(15 / 2.355 / PX)) * (weight > .3)
    return out - out.mean()


def strips(image, covered, count=8):
    """Return the filtered profiles of the strips (one per row) and their centres in pixels."""
    width = image.shape[1] // count
    profiles, centres = [], []
    for j in range(count):
        part = np.s_[:, j * width:(j + 1) * width]
        n = covered[part].sum(1)
        share = n / width
        if (share > .3).mean() < .6:
            continue
        p = bandpass(image[part].sum(1) / np.maximum(n, 1), share)
        size = np.sqrt((p * p).sum())
        if size > 1e-6:
            profiles.append(p / size)
            centres.append((j - (count - 1) / 2) * width)
    return np.array(profiles).reshape(len(profiles), image.shape[0]), np.array(centres)


def cross_spectrum(profiles, centres):
    """Power that the strips share, for each slope (rows) and frequency (columns)."""
    j = len(centres)
    f = np.fft.rfft(profiles * np.hanning(profiles.shape[1]), NF, axis=1)[:, BAND]
    turn = np.exp(2j * np.pi * FREQ[BAND][None, None] * (SLOPES[:, None, None] * centres[None, :, None]))
    return (np.abs((f[None] * turn).sum(1)) ** 2 - (np.abs(f) ** 2).sum(0)[None]) / (j * (j - 1))


def peak(spectrum):
    """Spacing at the highest point, refined with a parabola. NaN at the edge of the band."""
    k = int(np.argmax(spectrum))
    if k in (0, len(spectrum) - 1):
        return np.nan
    a, b, c = spectrum[k - 1:k + 2]
    bend = 2 * (a - 2 * b + c)
    return float(PX / (FREQ[BAND[k]] + (FREQ[1] * (a - c) / bend if bend else 0)))


def best(profiles, centres):
    s = cross_spectrum(profiles, centres)
    row = np.unravel_index(s.argmax(), s.shape)[0]
    return float(s.max()), peak(s[row])


def measure(profiles, centres, turned, turned_centres, seed):
    """Spacing of one area and the three checks. The program answers only if all three hold."""
    out = dict(spacing=np.nan, halves=False, chance=False, turn=False, answer=False, null=np.nan)
    if len(centres) < 6:
        return out
    top, spacing = best(profiles, centres)
    out['spacing'] = spacing
    left, right = centres < 0, centres > 0
    if left.sum() < 3 or right.sum() < 3 or np.isnan(spacing):
        return out
    a, b = best(profiles[left], centres[left])[1], best(profiles[right], centres[right])[1]
    out['halves'] = bool(abs(a / b - 1) <= .05 and abs((a + b) / 2 / spacing - 1) <= .05)
    rng = np.random.default_rng(seed)
    height = profiles.shape[1]
    inside = np.hanning(height) > 1e-3
    null = [cross_spectrum(np.array([np.roll(p * inside, int(rng.integers(height))) for p in profiles]),
                           centres).max() for _ in range(200)]
    out['null'] = float(np.quantile(null, .99))
    out['chance'] = bool(top > out['null'])
    if len(turned_centres) >= 6:
        out['turn'] = bool(top >= 1.5 * best(turned, turned_centres)[0])
    out['answer'] = out['halves'] and out['chance'] and out['turn']
    return out


def sheet_spacing(windows):
    """First, weaker rule: mean spectrum of all windows, and the share of windows that agree."""
    spectra = []
    for profiles, centres in windows:
        if len(centres) < 5:
            continue
        s = cross_spectrum(profiles, centres)
        spectra.append(s[np.argmax(s.max(1))])
    if not spectra:
        return np.nan, 0.
    spacing = peak(np.mean(spectra, 0))
    single = np.array([peak(s) for s in spectra])
    return spacing, float((np.abs(single / spacing - 1) < .1).mean()) if spacing == spacing else 0.


def fit_grid(marks):
    """Spacing of an even grid through hand marks (mm). None if there are too few or they do not fit."""
    y = np.sort(np.asarray(marks, float))
    if len(y) < 5:
        return None
    guess, found = np.median(np.diff(y)), None
    for b in np.linspace(max(3, .6 * guess), min(9, 1.4 * guess), 801):
        a = np.angle(np.exp(2j * np.pi * y / b).mean()) / (2 * np.pi) * b
        k = np.round((y - a) / b)
        if len(set(k)) < len(k):
            continue
        line = np.polyfit(k, y, 1)
        if not 3 <= line[0] <= 9:
            continue
        error = np.sqrt(np.mean((y - np.polyval(line, k)) ** 2)) / line[0]
        if found is None or error < found[0] - 1e-9:
            found = error, float(line[0])
    return None if found is None or found[0] > .15 else found[1]
