# Line spacing on 23 areas and five opened fragments

Run these commands from the directory containing verify_all.py. The first checks the original results, the second checks the manual marks and the third repeats the additional analyses. Python 3.12 with NumPy 2.3.5 and SciPy 1.17.1 was used for the last step. No network connection or GPU is needed after installation.

    python3 -B reproduce.py
    python3 -B audit/check_tables.py
    python3 -B experiments/replicate.py

The last command checks the files against checksums.txt and writes to a temporary directory. It compares all 11 CSV files with [expected](expected) using absolute and relative tolerances of 1e-7. The earlier expected directory one level up is preserved. Its test results use preliminary model marks.

## Manual comparison and selection

[areas.py](areas.py) fits a grid to each of the manual sets K, M and R. The reference is the median of at least two valid fits. All three sets refer to the same images. No additional manual readings were collected. The relative difference is 100 times the absolute difference divided by the reference.

| Estimate | Within 5% | Median difference | Largest |
|---|---:|---:|---:|
| Single profile | 20/23 | 1.24% | 27.57% |
| Cross spectrum | 20/23 | 1.40% | 21.41% |
| Single profile on areas selected by rule 2 | 16/16 | 0.62% | 3.66% |
| Cross spectrum on the same areas | 16/16 | 1.03% | 3.67% |

Both estimates missed the 5% threshold on areas 18, 21 and 27. Rule 2 also excluded areas 2, 4, 5 and 26, where both estimates were within 5%. The last two rows use the same selection by the cross-spectrum procedure. The 1.03% describes the retained cases only.

- [areas_all.csv](expected/areas_all.csv) includes all 27 original areas and seven transposed controls in test 2. The single profile yielded a value for all seven controls. No control had a manual estimate or passed rule 2.
- [areas_23.csv](expected/areas_23.csv) gives the 23 pairs of measurements compared before selection in the second experiment (see the text following Table 2). [summary.csv](expected/summary.csv) separates accepted and rejected areas, groups by papyrus and omits each set of marks in turn. Raw values on rejected areas are diagnostic.
- [seeds.csv](expected/seeds.csv) repeats the shift test with seeds 1001–1020. Only areas 1 and 6 changed decisions. Area 1 lacked a manual reference. [prior_overlap.csv](expected/prior_overlap.csv) records three repeated segment identifiers and the exclusion of w046. Of 19 remaining areas with a manual estimate, 13 passed and all 13 agreed within 5%. Both unscreened methods agreed on 17 of 19. Some unidentified overlap may remain.

## Opened fragments

[fragments.py](fragments.py) uses two separate measurements on the photographs. [paired.csv](expected/paired.csv) compares CT with the dominant period of infrared intensity, without marks. [marked_vs_window.csv](expected/marked_vs_window.csv) uses the baselines marked by a vision model, reproduced in [row_marks.csv](../expected/row_marks.csv). In both comparisons the optical value is the denominator.

| Fragment | Passing CT windows | CT candidate | Infrared period | Difference | Difference from marked baselines |
|---|---:|---:|---:|---:|---:|
| PHerc. Paris 2 Fr. 143 | 1/4 | 3.85 mm | 3.87 mm | 0.59% | 0.98% |
| PHerc. 500 P2 | 1/5 | 6.40 mm | 6.47 mm | 1.09% | 1.07% |

The percentages use unrounded estimates. The older 1.08% for the marked baselines used 6.400 mm instead of 6.3997197 mm. The column legacy_pct reproduces that rounding. The traced-letter column in Table 3 uses the earlier [saved measurements](../data/fragments_program.csv).

No CT result passed the two-window rule. The other three fragments had no eligible window. [ct_search.csv](expected/ct_search.csv) gives counts and decisions. [window_checks.csv](expected/window_checks.csv) gives the checks in order of raw power. A missing ratio means that the shift test could not be calculated. The best window is ranked by its peak divided by the 99th percentile under shifts, with seed 0. It needs a second passing window within 5%.

[whole_field.csv](expected/whole_field.csv) covers angles from −15° to 15° in 1° steps, with Gaussian standard deviations of 1.5, 1 and 2 mm. The maximum amplitude in the 3.5–9 mm band is interpolated in frequency. Edge frequencies are discarded and edge angles retained. A spectral peak need not be line spacing. Even the transposed 500 P2 images give similar periods. [infrared_halves.csv](expected/infrared_halves.csv) gives results for the two halves of each photograph. A blank or nan denotes a missing value.

Fr143 and Fr47 are Paris 2 fragments 143 and 47. 51 is PHerc. 51 Cr4 Fr8 and 1667 is PHerc. 1667 Cr1 Fr3. The alt map uses mrg20736 on the same PHerc. 500 P2 scan as new_canon. The 89 × 149 pixel field of PHerc. 343 P is a size control outside the five fragments. Neither extra map adds a validation case.

## What can be repeated

The public file spectra_and_profiles.npz contains the amplitudes for each direction and frequency, counts of eligible windows, and filtered strip profiles and positions in both orientations for all 14 windows, including the alternative detector. The default run recomputes peaks, screening and comparisons. It starts after image preparation and window extraction. It contains no photographs, CT volumes or model weights.

The [working arrays](grids.npz) are included. Run **python3 -B experiments/replicate.py --grids experiments/grids.npz** to repeat the window search and compute amplitudes from the images. [grids.py](grids.py) records how the author prepared these arrays from the local archive listed in [sources.csv](sources.csv). Reconstruction of grids.npz from the earlier local archive needs Pillow, the directory containing extract.py on PYTHONPATH, the archived tile outputs and the five cycle80 reference views. It does not retrain detectors or run inference. Four maps use saved Reader V3 tile outputs. The two PHerc. 500 P2 maps use published JPEGs. Optical and CT fields can have different edges. The comparison uses physical periods.

The [analysis plan](analysis_plan.md) records local decisions made with the original findings already known. There was no public preregistration. The restricted sample and split photographs are exploratory. Registration links the physical scales and some fragments may have contributed to detector training. The photographs cannot establish the accuracy of accepted CT estimates here.

Source images and maps from the [Vesuvius Challenge and EduceLab-Scrolls](https://scrollprize.org/data#how-to-cite), University of Kentucky. See the [data notice](../LICENSE-DATA.md) and [code licence](../LICENSE).
