"""Check the PTAN geometry and reference depth profiles on local CT, without model weights."""
import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    file = ROOT / 'scripts/80_ptan_surface_tangent.py'
    spec = importlib.util.spec_from_file_location('ptan', file)
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    common = driver.local_module('p3s4_common')
    for sc in driver.SEGMENTS:
        case = driver.Scroll(ROOT, sc, common)
        case.verify_crop_inventory()
        profile = driver.preflight(case, None, False)
        if not profile['passed']:
            raise ValueError(profile)
        saved = ROOT / "results" / "ptan" / f"pairs_{sc}.npz"
        pixels = None
        if saved.is_file():
            with np.load(saved, allow_pickle=False) as table:
                np.testing.assert_array_equal(case.ids, table["ids"])
                if table["done"].all():
                    pixels = table["mask_counts"]
        for point in (case.anchor_ids()[0], case.anchor_ids()[-1]):
            origin, raw = case.crop(case.assigned[point])
            pair, count = driver.render_pair(raw, origin, case.meshes[case.segment[point]], case.canvas[point])
            np.testing.assert_array_equal(pair[0, :, driver.MID, driver.MID], pair[1, :, driver.MID, driver.MID])
            if pixels is not None:
                np.testing.assert_equal(count, pixels[np.searchsorted(case.ids, point)])
        print(f"PHerc{sc}: {profile['n_profiles']} profiles, median r = {profile['median_r']:.6f}")


if __name__ == '__main__':
    main()
