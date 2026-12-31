# Illustrations

The TIFF files are the six print illustrations, in RGB at 300 dpi. The PNG files are the images embedded in the manuscript. Figures 5 and 6 are displayed at half the pixel dimensions of their TIFF files.

| Figure | Print file | Measurement |
|---|---|---|
| [1. Eight strips on w018](Fig_1.png) | [TIFF](Fig_1.tif) | PHerc. 1667. The window starts at 135 mm from the left edge and extends from the top of the map to 60 mm. The dashed lines on the mean profile are 6.9 mm apart. |
| [2. Infrared photographs and CT ink maps](Fig_2.png) | [TIFF](Fig_2.tif) | A and B show PHerc. Paris 2 Fr. 143, C and D PHerc. 500 P2, and E PHerc. 1667 Cr1 Fr3. The colored lines give the three sets of [baseline positions](../data/row_marks.csv). Scale bars, 10 mm. |
| [3. Opened prose bookrolls](Fig_3.png) | [TIFF](Fig_3.tif) | [Numbers of rolls by interval](bookrolls.csv) for 233 rolls in the table of Johnson and Wagner. The two vertical lines give the [medians](../expected/summary.csv) for PHerc. 139 and 1667. |
| [4. Two masked areas](Fig_4.png) | [TIFF](Fig_4.tif) | A. PHerc. 139, area 8. B. PHerc. 1667, area 10, column 20. The marks in blue indicate the boundaries. The marks in red indicate the lines hidden in the adjoining image. See [the two trials](../gaps/README.md). |
| [5. Position of the marks on PHerc. 172](Fig_5.png) | [TIFF](Fig_5.tif) | Areas 1 and 23. The open circle in panel B indicates a possible [alternative position](../placement/area_23.csv). No mark was added to the original series. |
| [6. PHerc. 1667, column 6](Fig_6.png) | [TIFF](Fig_6.tif) | [Positions of the strokes](../reassessment/centroids.csv) on w036 and [estimates for different inclinations](../reassessment/inclination.csv). The attribution of the traces U and L remains tentative. |

## Inspecting the examples

Download the HTML files and open them locally in a browser. Each file contains its own images. The links to the CSV files work when the directory structure is preserved.

* [Columns 16–18](columns_16_18.html). Show or hide lines 6–8 and compare the distances in Table 5. The two display images are [w023](w023_preview.png) and [w018](w018_preview.png).
* [Column 6](column_6.html). Show or hide the marks on [w036](../reassessment/w036.png). Select an inclination to see its effect on the estimate. The second table keeps the inclination constant and changes the reference spacing.

For columns 16–18 the rectangles are 45 mm wide and extend from 5 to 80 mm below the top of the original map. Their left edges are at 152, 4 and 70 mm. The vertical positions of lines 5 and 9 were selected on previews at approximately 6 pixels/mm. The calculations use the original pixels. See [columns.py](../columns.py) and [the maps](maps).

## Reproducing the figures

Run the commands from the parent directory. Use new output folders. Font files are not distributed. The figures were checked with Arial and Arial Bold. A different font or rendering library can change the appearance of the lettering.

### Figures 1–3

Install Matplotlib in addition to the packages in [requirements.txt](../requirements.txt). The original plots used Matplotlib 3.11.2. The program reads w018 from the map directory. The [fragment views](fragments) include the five photographs used for the marks and the corresponding CT ink maps. The codes Fr143 and Fr47 stand for PHerc. Paris 2 Fr. 143 and 47. The remaining codes are 500P2, 51 for PHerc. 51 Cr4 Fr8 and 1667 for PHerc. 1667 Cr1 Fr3.

```sh
python3 -m pip install matplotlib
python3 -B figures/plot.py NEW_PLOTS
```

To check the histogram against the original data, save the [table of opened rolls](https://ancientbooks.papyrology.org/bookrolls-physical-features/) as PAGE.html and add `--page PAGE.html` to the second command. The source table is not distributed.

### Figure 4

The earlier script [gaps/figure6.py](../gaps/figure6.py) retains its original filename. It uses Tectonic, Arial and pdftocairo. Run it in a working copy as it writes to `gaps/figures-out`. Tectonic may need to download packages on its first run.

```sh
python3 -B gaps/figure6.py
```

Compare the pixels of the resulting `gaps/figures-out/figure6.png` with [Fig_4.png](Fig_4.png). The date in the intermediate PDF can differ.

### Figures 5 and 6

Supply the paths to the two TrueType files on your system.

```sh
python3 -B reassessment_figures.py --font Arial.ttf --bold "Arial Bold.ttf" --out NEW_FIGURES
```

See the [source credits and terms of use](../LICENSE-DATA.md). The maps are from the Vesuvius Challenge. The opened fragments use data from the Vesuvius Challenge and EduceLab-Scrolls, EduceLab, University of Kentucky.
