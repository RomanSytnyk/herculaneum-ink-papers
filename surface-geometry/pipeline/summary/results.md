# Reported estimates

Intervals use the spatial units in the [analysis plan](../protocols/README.md). Local comparisons use 3,000 points on PHerc0841 and 861 on PHerc1447. Differences and ratios use unrounded AUCs. A dash indicates a configuration I did not evaluate.

## Full cohorts, 3,000 points per scroll

| Detector or reader | PHerc0841 [95% CI] | PHerc1447 [95% CI] |
|---|---:|---:|
| U0, released stos on interpolated fine grid | 0.476 [0.442, 0.511] | — |
| UF, PHerc0139 scribbles, fine grid | 0.509 [0.468, 0.552] | — |
| U0nat, released stos on native grid | 0.520 [0.467, 0.567] | 0.498 [0.463, 0.535] |
| S9, native grid, reader-v3 pseudo-labels | 0.500 [0.443, 0.556] | 0.526 [0.492, 0.560] |
| S9b, native grid, native-resolution masks | 0.531 [0.477, 0.584] | 0.498 [0.466, 0.535] |
| reader-v3, reference surface, overlapping tiles | 0.916 [0.884, 0.942] | 0.819 [0.787, 0.847] |

## Single tiles, 3,000 points per scroll

| Scroll | F, AUC [95% CI] | M, AUC [95% CI] | R_tile [95% CI] |
|---|---:|---:|---:|
| PHerc0841 | 0.917 [0.883, 0.944] | 0.881 [0.843, 0.917] | 0.915 [0.858, 0.965] |
| PHerc1447 | 0.822 [0.791, 0.849] | 0.809 [0.777, 0.837] | 0.961 [0.915, 1.010] |

## Sheet and tangent on the local samples

| Metric | PHerc0841 | PHerc1447 |
|---|---:|---:|
| Eligible points | 3,000 / 3,000 | 861 / 861 |
| Spatial blocks | 125 | 105 |
| Surface AUC [95% CI] | 0.882 [0.842, 0.921] | 0.784 [0.732, 0.833] |
| Tangent AUC [95% CI] | 0.857 [0.817, 0.898] | 0.735 [0.680, 0.788] |
| Paired ΔAUC, surface − tangent [95% CI] | +0.025 [+0.007, +0.045] | +0.050 [+0.023, +0.074] |

## Tracing and orientation on the local samples

| Metric | PHerc0841 | PHerc1447 |
|---|---:|---:|
| m7 ridge within 4 voxels [95% CI] | 62.5% [57.2%, 67.2%] | 83.2% [76.7%, 88.3%] |
| m7 ridge within 8 voxels [95% CI] | 86.5% [82.1%, 90.2%] | 94.0% [89.0%, 97.5%] |
| Masked tile (M), AUC on matched points | 0.881 | 0.796 |
| Point-seeded tracing (Vb), AUC [95% CI] | 0.801 [0.748, 0.852] | 0.730 [0.663, 0.792] |
| R_geom [95% CI] | 0.790 [0.691, 0.883] | 0.779 [0.563, 0.972] |
| PVOL vote, point-weighted sign agreement with mesh normals [95% CI] | 99.9% [99.8%, 100.0%] | 98.7% [96.6%, 100.0%] |

## Volume scores on the local samples

| Metric on processed crops | PHerc0841 w00 | PHerc1447 w058/w060 |
|---|---:|---:|
| Evaluated points | 3,000 | 861 |
| PVOL AUC [95% CI] | 0.717 [0.654, 0.776] | 0.692 [0.625, 0.756] |
| ΔAUC, PVOL − Vb on all points [95% CI] | −0.084 [−0.140, −0.031] | −0.038 [−0.073, −0.003] |
| R_vol [95% CI] | 0.720 [0.542, 0.896] | 0.835 [0.685, 0.987] |
| R_vol_M, relative to masked reference geometry [95% CI] | 0.569 [0.417, 0.713] | 0.651 [0.444, 0.858] |
| Points with a written score | 2,464/3,000 (82.1%) | 769/861 (89.3%) |
| ΔAUC, PVOL − Vb on written points [95% CI], exploratory reanalysis | +0.008 [−0.017, +0.033] | −0.013 [−0.033, +0.009] |

## Pixel coverage in Figure 3

PVOL recorded a score at 148,213 of the 168,000 pixels in the selected PHerc0841 detail (88.2%). The [pixel count](coverage.json) includes background. The 82.1% in the table refers to the 3,000 sampled evaluation points across w00. I chose the detail after viewing the projections.
