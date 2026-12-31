# Measuring Line Spacing in Herculaneum Papyri Using X-ray Computed Tomography

Roman Sytnyk · [ORCID](https://orcid.org/0000-0001-7820-9128)

The program measures the distance between lines of writing on an ink map without reading the letters. It refuses to answer when the rows are not clear enough.

## Results in the current manuscript

- **Two scans.** Of 54 segments, 34 gave paired estimates. All 34 pairs agreed within 5%. See [the scan data](expected/two_scans.csv) and the exclusions in reproduce.py.
- **Table 2.** [The manual readings](audit/README.md) give 22 pairs in test 1 and 16 in test 2. The test summaries in expected/summary.csv refer to earlier model marks.
- **Table 3.** [The paired comparison](experiments/expected/areas_23.csv) includes all 23 areas with manual estimates. Each method agreed within 5% on 20. Rule 2 kept 16, including none of the three large discrepancies. The single profile had the smaller median difference on those 16 areas.
- **Table 4.** [The fragment search](experiments/expected/ct_search.csv) found one passing window on each of two fragments. Neither had a second passing window. No fragment met the rule. Use [the direct infrared measurements](experiments/expected/paired.csv) for the comparison without baseline marks.
- **Table 5 and Figure 6.** In [289 overlapping gaps](gaps/README.md), the image gave 226 exact counts, the two nearest intact intervals gave 238 and a fixed spacing of 5.60 mm gave 180. The gap borders came from the manual readings. The two sets of 23 areas in Tables 3 and 5 share 21 areas.

Run the following checks from this directory after installing the dependencies in [gaps/requirements.txt](gaps/requirements.txt) with Python 3.12.

    python3 -B audit/check_tables.py
    python3 -B experiments/replicate.py
    python3 -B gaps/replicate.py

The [additional analyses](experiments/README.md) cover Tables 3 and 4. The [masking test](gaps/README.md) starts from the original display images and includes both tests and both matching tolerances. The [Figure 6 script](gaps/figure6.py) is optional.

## Which marks are used in Table 2?

The author has clarified that [K](audit/K.csv), [M](audit/M.csv) and [R](audit/R.csv) are manual readings. The previous description of these files as model output was incorrect. The preliminary marks made by a vision model are in [data/counts.csv](data/counts.csv). The [audit note](audit/README.md) explains how to reproduce the manual comparison. No marks or measurements have changed.

## Check the results

You need Python 3.11 or later with NumPy and SciPy. I used Python 3.11.18, NumPy 2.4.6 and SciPy 1.17.1. The check works offline and takes about 15 seconds.

```sh
python3 -I -B reproduce.py
```

It checks the files, repeats the measurements and compares six tables with `expected`. Add `--out results` to keep the tables. The optional `--paper` check refers to the first draft. Run `python3 -I -B audit/check_tables.py` without a manuscript argument to check the saved comparisons.

```sh
python3 -I -B test_spacing.py
```

This runs the program on synthetic images with no rows, weak rows and clear rows.

## Files

| File | Contents |
|---|---|
| `spacing.py` | The method. `measure` gives the spacing and the three checks. |
| `reproduce.py` | Original calculations, including the preliminary comparisons |
| `extract.py` | Makes the profiles again from the public ink maps |
| `opened_rolls.py` | Summary of the opened rolls. You have to save the table from the website yourself. |
| `data/areas.csv`, `areas.npz` | Position and filtered strip profiles of 318 areas. Letters p and c are the original direction, q and d the area turned by 90 degrees. |
| `data/two_scans.csv`, `two_scans.npz` | The same for the windows that two scans cover |
| `data/counts.csv` | Three preliminary readings by a vision model, in pixels, and the scale of each image |
| `data/test1_program.csv` | Results of the first, weaker rule in the first blind test |
| `data/mesh_ratio.csv` | Real distance between mesh points along the height, divided by the distance on the flat map |
| `data/gutters.csv`, `presence.csv` | Results of the two exploratory trials. The code for these trials is not included. |
| `search.py` | The rule for small or tilted pieces |
| `data/row_marks.csv` | Both ends of every row that the counters marked on the photographs, on sheets of six other papyri and on turned areas |
| `data/fragments_program.csv`, `other_rolls.csv` | Saved results of the program on the fragments and on the six papyri. `reproduce.py` does not calculate them again. |
| `data/maps.csv` | Names, sizes and SHA-256 digests of the 162 ink maps |

A winding of −1 means that the file name has no winding number. I leave such sheets out of any comparison with the winding number.

## Start from the ink maps

The full maps are not included. The [display crops](audit/stimuli) suffice for the masking test. The first command downloads 142 MB from the open data of the Vesuvius Challenge. The second makes the profiles again and compares them with `data`. It also needs Pillow.

```sh
python3 -I -B extract.py get MAPS
python3 -I -B extract.py build MAPS NEW_DIR
```

## What to know before you use it

- The manual check followed the preliminary tests. Its three readings of the same image give one estimate if at least two grids can be fitted.
- The first blind test failed. The rule in `measure` was written after it and was tested on new areas.
- On two opened fragments the candidate CT periods differed from the direct infrared estimates by 0.59% and 1.09%. Neither counts as an accepted measurement.
- In the second preliminary test, nine areas lacked two valid grid fits. The program accepted three of these nine areas.
- An area has to be about 45 by 45 mm. The program was tested on PHerc. 139, 172 and 1667. Six other papyri did not pass my conditions. For PHerc. 172 I consider the results exploratory.

## Terms

My code is under the [MIT licence](LICENSE). The measurements in `data`, `expected`, `experiments` and `gaps` are under [CC BY-NC 4.0](LICENSE-DATA.md), because they come from Vesuvius Challenge data with these terms.
