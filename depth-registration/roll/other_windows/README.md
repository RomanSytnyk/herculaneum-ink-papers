# Five further windows of PHerc. 139

I planned the shuffle and storage checks in Section 3.2 for ten windows. [Table 2 and Figure 2](../README.md) cover four windings that I chose without labels and the development window on PHerc. 343P. I chose that subset for the figures after I had seen the results for all ten windows.

This folder gives the results for the other five windings of PHerc. 139. I selected these windings because they had published label masks. On each winding I placed the window where the supervision mask covered the most pixels, subject to at least 85% block coverage in each scan. The field `supervised` in [windows.json](data/windows.json) gives the pixel count. I calculated the contrasts without ink labels.

## Check the six tables

From this folder, run the following command with Python 3.11 or later.

~~~sh
python3 -I -B run.py
~~~

The script uses the standard library and the equations in [the parent script](../run.py). Keep the two folders together. It checks the SHA-256 digests of the five files in `data`, recalculates the six tables and compares them with the copies in `expected`. To keep the tables, run `python3 -I -B run.py results` with a new directory name.

| File | Contents |
|---|---|
| `registration.csv` | Alignment on patches held out of the fit |
| `direct.csv` | Correlation r and agreement Q for the four pairs of depth origins |
| `draws.csv` | The 32 shuffles in each window |
| `shuffle.csv` | Mean difference in r between shared and separate offsets |
| `storage.csv` | Reconstruction error for each window, rounding step and half-width |
| `storage_limits.csv` | Largest error and largest absolute change in Q across these five windows |

## Results

A positive gain means that, after shuffling the coarser profiles, the mean correlation was higher with shared offsets. The last column gives the root mean square error as a percentage of the root mean square of the original contrast. I kept a half-width of 45 µm and rounded the offsets to 5 µm.

| Window | Overlapping triples | Gain in r | Gain ≥ 0.10 | Error |
|---|---:|---:|---|---:|
| w035 | 73,106 | 0.060 | no | 5.84% |
| w039 | 72,586 | 0.084 | no | 6.67% |
| w040 | 78,683 | 0.208 | yes | 4.43% |
| w041 | 80,930 | 0.134 | yes | 5.30% |
| w044 | 83,824 | 0.150 | yes | 5.51% |

I required a gain of at least 0.10 in every window. Four fell short, w035 and w039 here and w033 and w047 in Figure 2A. With separate offsets, mean r was within ±0.05 in all ten windows. The five windows here met the storage limits of 10% for error and 0.02 for the absolute change in Q. In the direct comparison, r and Q were higher on each winding when the scans used the same type of depth origin.

## Optional calculation from CT blocks

The default check starts from cell sums, alignment patches and depth origins. For a calculation from the scans, [chunks.csv](data/chunks.csv) lists 1,703 CT blocks with SHA-256 digests, totalling 1,342,619,648 bytes. The blocks are held separately. With local copies in `CT_BLOCKS`, NumPy and SciPy installed, run the following command from this folder. Choose a new output directory.

~~~sh
python3 -I -B rebuild.py regenerated CT_BLOCKS
~~~

The script uses [the same CT sampling code](../rebuild.py) as the main windows. See the [parent guide](../README.md) for the block layout. It compares the new `cells.csv`, `patches.csv` and `origins.csv` with the archived measurements. I repeated this step on 23 December 2026 with Python 3.11.18, NumPy 2.4.6 and SciPy 1.17.1. The three tables agreed for all five windows.

I derived the measurements from the [Vesuvius Challenge CT scans](https://scrollprize.org/data#how-to-cite). The repository licences cover [the measurements and results](../../../LICENSE-DATA.md) under CC BY-NC 4.0 and [the scripts and documentation](../../../LICENSE) under MIT.
