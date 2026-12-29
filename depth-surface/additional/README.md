# Table 9 and Figure 7

Run these commands from the archive root. The numerical checks use Python and NumPy. I used Python 3.11.18 and NumPy 2.4.6.

```sh
python3 -I -B depth-surface/additional/table9.py
python3 -I -B depth-surface/additional/draw.py --check-only
```

## Table 9

I checked how the choice of spatial groups affected the interval for the AUC gain. I used the same reader scores throughout. The input setting was J1 in [Table S4](../Supplement.md). The sheet and its tangent plane shared an intensity scale fitted to measured samples.

[table9.py](table9.py) reads the [paired counts](../normalisation/counts) and the [spatial groups](../../surface-geometry/data). For each row I drew groups with replacement 2,000 times, starting with seed 20261244. The two views share each draw. Each ink and background pair contributes according to the product of its two block weights. A tie counts as half a win. The gain is the sheet AUC minus the tangent AUC. I took the 2.5th and 97.5th percentiles of the paired differences by linear interpolation.

Grouping changes the intervals. The point estimate changes when the set of points changes. In the pooled analysis of PHerc. 1447 I included pairs across segments. I kept groups within each segment. One check omitted the 18 blocks that contained centres from an earlier study. The last two rows use each segment on its own. I added these checks after seeing the original results.

The script compares all 11 rows with [table9.csv](table9.csv) to 12 decimal places. To check the printed values in a local copy of the manuscript and save the recalculated table, give the Markdown path and a new CSV name.

```sh
python3 -I -B depth-surface/additional/table9.py --paper Depth_Surface.md --out results/table9.csv
```

## Figure 7

[draw.py](draw.py) reads [Table S5](../Supplement.md) and checks its 12 estimates and intervals against [contrasts.csv](../normalisation/statistics/contrasts.csv) at the printed precision. The main archive check recalculates those contrasts from the block counts. The figure uses six of them.

I first changed how I treated padding, keeping separate scales (S1 minus S0). I then shared the scale, still using measured samples (J1 minus S1). The last row compares the final and initial settings directly (J1 minus S0). Each interval comes from the paired draws for that comparison.

To write figure7.png and figure7.svg, choose a new directory. This step uses Matplotlib. I used version 3.11.2.

```sh
python3 -I -B depth-surface/additional/draw.py --out results/figure7
```
