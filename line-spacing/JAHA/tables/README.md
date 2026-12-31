# Tables in the article

Run `python3 -B paper_tables.py` in the parent directory to check the six files. To write a second set, use `python3 -B paper_tables.py --out NEW_FOLDER`. The program uses the saved measurements and rounds only the displayed values. The scripts listed in the [main guide](../README.md) repeat the underlying calculations.

| Table | Contents | Source |
|---|---|---|
| [1](Table_1.csv) | Voxel size and energy for each scan | [Map identifiers](../data/maps.csv) |
| [2](Table_2.csv) | Comparison with manual measurements | [Grid fits](../audit/results.csv) |
| [3](Table_3.csv) | Five opened fragments | [Marks](../expected/row_marks.csv), [spectral estimates](../experiments/expected/paired.csv), [letter outlines](../data/fragments_program.csv) |
| [4](Table_4.csv) | Exact counts at 289 mask positions | [Predictions](../additional/predictions.csv), [areas with a fit](../reassessment/mark_summary.csv) |
| [5](Table_5.csv) | Masking of lines 6–8 in columns 16–18 | [Measurements](../columns/examples.csv) at zero displacement |
| [6](Table_6.csv) | Estimates for column 6 at the same inclination and distance | [Reference spacings](../placement/counts.csv) |

Table 2 gives the number of cases within each tolerance. Divide by the column `both` for the proportions. In Table 3 blank cells correspond to dashes. An estimate from one window was rejected if no second window confirmed it. In Table 4 `grid` denotes a subset of the preceding trials. In Table 6 `common_strip_a` and `common_strip_b` refer to the 2.399 and 1.129 µm scans respectively.
