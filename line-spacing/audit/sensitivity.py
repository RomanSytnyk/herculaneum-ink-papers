"""Additional checks of test 2. Run with Python 3.11 and NumPy from any folder."""
from pathlib import Path
import numpy as np
from collections import Counter
import csv

def read(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def chance_check(profiles, centres, seeds):
    """Recalculate the random-shift check from spacing.py without importing the project.
    Apply it only where the other (deterministic) gates have already passed.
    """
    m, h = profiles.shape
    win = np.hanning(h)
    slopes = np.tan(np.deg2rad(np.arange(-3,4)))
    fr = np.fft.rfftfreq(4096)
    band = np.flatnonzero((fr>=.2/9)&(fr<=.2/3.5))
    phase = np.exp(2j*np.pi*fr[band]*(slopes[:,None,None]*centres[None,:,None]))
    def peak(arr):
        x = np.fft.rfft(arr*win,4096,axis=-1)[:,:,band]
        # Coherent power minus sum of powers, maximised over slopes and frequencies.
        score = abs(np.einsum("bmf,smf->bsf", x, phase))**2
        score -= (abs(x)**2).sum(axis=1)[:,None,:]
        return score.max(axis=(1,2))/(m*(m-1))
    observed = peak(profiles[None,:,:])[0]
    series = profiles*(win>1e-3)
    def trial(seed):
        rng = np.random.default_rng(seed)
        shifts = rng.integers(h, size=(200,m))
        idx = (np.arange(h)-shifts[:,:,None]) % h
        shifted = series[np.arange(m)[:,None],idx]
        random_peaks = np.concatenate([peak(q) for q in np.split(shifted,10)])
        return bool(observed > np.quantile(random_peaks,.99))
    return [trial(s) for s in seeds]

def spacing(root):
    print("Line spacing. Analysis of supplied reference tables and raw marks.")
    marks=read(root/"data/counts.csv")
    areas={r["sheet"]: r for r in read(root/"data/areas.csv") if r["set"]=="test2" and r["turned"]=="0"}
    trials=[r for r in read(root/"expected/blind_tests.csv") if r["test"]=="2" and r["turned"]=="0"]
    assert len(areas)==len(trials)==27
    first={r["segment"] for r in read(root/"data/test1_program.csv")}
    second={r["segment"] for r in areas.values()}
    print("Original areas, segments, segments also in test 1:",len(trials),len(second),len(first & second))
    print("Original areas with answer, with grid, with both:",sum(int(r["answer"]) for r in trials),sum(bool(r["eye"]) for r in trials),sum(int(r["answer"]) and bool(r["eye"]) for r in trials))
    comp=[r for r in trials if r["eye"] and int(r["answer"])]
    print("Comparisons by roll:",Counter(areas[r["sheet"]]["scroll"] for r in comp))
    new = [r for r in comp if areas[r["sheet"]]["segment"] not in first]
    print("Comparisons restricted to previously unseen segment IDs:",len(new))
    new = [r for r in new if (areas[r["sheet"]]["scroll"],areas[r["sheet"]]["winding"]) != ("PHerc0139","46")]
    print("After also dropping PHerc0139 w046:", len(new),"within 5%:", sum(abs(float(r["program"])/float(r["eye"])-1)<=.05 for r in new))
    print("Largest relative difference (%)",max(100*abs(float(r["program"])/float(r["eye"])-1) for r in comp))
    for r in trials:
        if not r["eye"]:
            counts=[len(q["marks_px"].split()) for q in marks if q["test"]=="2" and q["sheet"]==r["sheet"] and not q["repeat_of"]]
            assert len(counts)==3
            print("No grid:",r["sheet"],"marks:",counts,"answer:",r["answer"])
    for sc in ("PHerc0139","PHerc1667"):
        rows=[r for r in read(root/"expected/two_scans.csv") if r["scroll"]==sc and not (sc=="PHerc0139" and r["winding"] in ("42","46"))]
        both=[r for r in rows if min(float(r["agreement_a"]),float(r["agreement_b"]))>=.5]
        print(sc,"scan pairs selected/available records:",len(both),len(rows),"within 5%:",sum(abs(float(r["spacing_b"])/float(r["spacing_a"])-1)<=.05 for r in both))
    results=read(root/"expected/areas.csv")
    with np.load(root/"data/areas.npz") as z:
        print("Number of strips for accepted areas (all sets):",Counter(len(z[f"c{i}"]) for i,r in enumerate(results) if r["answer"]=="1"))
        print("Checking the random-shift gate at 20 extra seeds (1001 to 1020).")
        for i,r in enumerate(results):
            if r["set"]!="test2" or r["turned"]!="0" or r["halves"]!="1" or r["turn"]!="1":
                continue
            sheet=r["sheet"]
            original=int(areas[sheet]["seed"])
            base,*more=chance_check(z[f"p{i}"].astype(float),z[f"c{i}"],[original,*range(1001,1021)])
            assert base == bool(int(r["answer"]))
            if any(answer!=base for answer in more):
                print("Variable decision: area",sheet, "original",base,"accepted",sum(more),"/ 20")

if __name__=="__main__":
    spacing(Path(__file__).resolve().parent.parent)
