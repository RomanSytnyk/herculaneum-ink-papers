# Measuring Line Spacing in Herculaneum Papyri Using X-ray Computed Tomography

Roman Sytnyk · [ORCID](https://orcid.org/0000-0001-7820-9128)

This directory contains the data, programs and illustrations for the manuscript prepared for the *Journal of Ancient History and Archaeology*. The files in the [earlier archive](https://github.com/RomanSytnyk/herculaneum-ink-papers/tree/c22ec0e12f540a914dcf1fae2ead72a77fe98040/line-spacing) retain the previous numbering. Use the files in this directory together.

**[Six figures and source images](figures/README.md) · [Six tables](tables/README.md) · [Measurements](measurements.md) · [Verification program](verify_all.py)**

## Results

The median spacing was 4.9 mm for PHerc. 139 and 6.7 mm for PHerc. 1667. When part of an image was masked, the estimate from the remaining image agreed with the number of hidden marks in 226 of 289 overlapping trials. The adjacent intervals and the spacing on other segments of the same roll each gave 238 matches. Of these, 212 were common to both methods.

In columns 16–18 of PHerc. 1667, three lines were masked in each column. The spacing measured in the upper and lower parts of other segments gave three lines in each case. For the lacuna in column 6 the corresponding estimates were three and four. The position and inclination of the two proposed boundary lines were kept constant. The identification of the traces remains tentative.

## How to read the files

* [Tables 1–6](tables/README.md) give the results in the order used in the paper. The [numerical details](measurements.md) include the additional comparisons mentioned in the text and Appendix.
* [Manual measurements](audit/README.md) include the 68 display images, the key to their order and the three files [K](audit/K.csv), [M](audit/M.csv) and [R](audit/R.csv).
* [The two estimators and the opened fragments](experiments/README.md) can be checked from the saved spectra or from the [image arrays](experiments/grids.npz).
* [Masking](gaps/README.md) gives the procedure. The [predictions](additional/predictions.csv) include the comparison with other segments. Choose test 2 and a tolerance of 1.5 mm for Table 4. The [paired results](placement/paired_matches.csv) identify how often two methods agreed with the same marked count.
* [PHerc. 172](reassessment/README.md) includes the analysis of areas 1 and 23. The [alternative position in Fig. 5B](placement/area_23.csv) was considered separately. The original marks and the 289 trials are unchanged.
* [PHerc. 1667](placement/README.md) includes the six pairs of windows, the possible traces on w036 and their [coordinates](reassessment/centroids.csv). See the [control columns](controls/README.md) for all 27 placements in columns 16–18 and the [additional sensitivity check](controls/paired_sensitivity.csv) for column 6.

## Attribution of the marks

The author marked the same images by hand in three series, K, M and R. Their order was changed for each series. The preliminary results were already known to the author. The three series characterize the repeatability of measurements made by one person. In the archived tables `reader` designates a series. Where at least two grids could be fitted, `second_panel_mm` gives the median of the corresponding estimates. An earlier account attributed the marks incorrectly. A subsequent correction left the number of observers unclear. The coordinates and keys have been retained.

The preliminary marks on the maps in [counts.csv](data/counts.csv) and on the infrared photographs in [row_marks.csv](data/row_marks.csv) are separate from K, M and R. Their origin is described in the Acknowledgments of the paper. The field `eye` in [blind_tests.csv](expected/blind_tests.csv) refers to the preliminary tests. The additional examples in columns 6 and 16–18 were selected with the preliminary transcription available. See [Angelotti et al., version 2](https://arxiv.org/abs/2606.29085v2), pp. 9, 28 and 31–32.

## Repeating the calculations

Use a Python 3.12 environment. The calculations were checked with NumPy 2.3.5, SciPy 1.17.1 and Pillow 13.0.0. Run the following in the directory containing this file.

```sh
python3 -m pip install -r requirements.txt
python3 -B verify_all.py
```

After installation the checks run offline. The program first verifies [SHA256SUMS](SHA256SUMS), then repeats the calculations and compares the six tables. Use `python3 -B verify_all.py --integrity-only` for a file check alone. Run Python without `-O`.

<details>
<summary>Individual checks</summary>

```sh
python3 -B test_spacing.py
python3 -B reproduce.py
python3 -B audit/check_tables.py
python3 -B experiments/replicate.py
python3 -B experiments/replicate.py --grids experiments/grids.npz
python3 -B gaps/replicate.py
python3 -B checks.py
python3 -B columns.py
python3 -B reassess.py
python3 -B window_positions.py
python3 -B control_columns.py
python3 -B paper_tables.py
python3 -B paired_sensitivity.py
```

</details>

The early filenames `gaps/expected/table5.csv` and `gaps/figure6.png` refer to the first three methods in Table 4 and the examples in Fig. 4. The plot in `audit/figure4.py` concerns the preliminary tests. The optional text checks in `reproduce.py` and `audit/check_tables.py` refer to earlier drafts. No draft is needed for the calculations.

## Source images and other inputs

The [map inventory](data/maps.csv) lists 162 public JPEGs by object key, file size and SHA-256 digest. The following commands download them to MAPS, check the hashes and recalculate all 1,444 arrays of profiles and strip positions. The second command uses only local files.

```sh
python3 -B extract.py get MAPS
python3 -B verify_all.py --maps MAPS
```

The check starts from ink maps and saved images. It does not repeat the reconstruction of CT volumes or the detection of ink. Previously calculated data are used for the first spacing test and the additional papyri. The local plans in [experiments](experiments/analysis_plan.md) and [gaps](gaps/plan.md) describe the earlier experiments. The subsequent comparisons and the examples in PHerc. 1667 are exploratory.

For Fig. 3 save the [table of opened rolls](https://ancientbooks.papyrology.org/bookrolls-physical-features/) as PAGE.html and run `python3 -B opened_rolls.py PAGE.html`. The table belongs to W. A. Johnson and N. Wagner and is not redistributed.

The maps of w018, w023 and w036 are included in [figures/maps](figures/maps). The default run also verifies the six TIFF files against the figures embedded in the manuscript and repeats the measurements for columns 6 and 16–18 on the three maps. See the [figure guide](figures/README.md) to reproduce the illustrations or inspect the two interactive examples offline.

## Sources

The Vesuvius Challenge and EduceLab-Scrolls, EduceLab, University of Kentucky, provided the underlying images. See the [data credits and terms](LICENSE-DATA.md) and the [notice for the programs](LICENSE).
