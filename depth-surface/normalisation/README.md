# Table 7B. Sharing a scale between the sheet and the tangent plane

I tested how sharing one scale per pair of views changed the surface advantage on the same 3,861 points as in Table 7A.

Run these commands here with Python 3.11 or later and NumPy. Choose a new directory for the results.

```sh
python3 -I -B verify.py counts statistics --out NEW_DIR
python3 -I -B panel.py NEW_DIR
```

The verifier checks the 62 rows in the four CSV files to within 10⁻¹² and writes the recalculated `estimates.csv` and `contrasts.csv`. Omit `--out NEW_DIR` to skip writing files. The second command prints Table 7B in Markdown.

## Reading the counts

S means separate scales and J means a shared scale. In setting 0 I included padding zeros in the fit. In setting 1 I used valid samples, including measured zeros, then filled gaps with zero.

Each NPZ file gives ink and background counts per block in `sizes`. In `wins2` the order is S0, J0, S1, J1 and the Table 7A reference, with surface first and tangent second. Rows index ink blocks and columns index background blocks. A win counts twice and a tie counts once. The verifier checks the reference by SHA-256 and compares S0 with it cell by cell.

For each scroll the script draws 2,000 samples of whole blocks with replacement, starting with seed 20261244. It uses the same draws across settings and views.

## Scope

`counts/diagnostics.json` groups pairs by padding, up to half the tile first and over half second. The normaliser used a fallback scale when 1.4826 times the median absolute deviation fell below 10⁻⁶. The centre check counts pairs whose normalised profiles differed at any of 17 depths.

I used `encode.py` to make these counts. Small blocks can still reveal pairwise order. The verifier checks the recorded score and profile summaries. Repeating the model run or checking individual profiles requires data outside this folder.
