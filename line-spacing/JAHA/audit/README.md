# Manual line positions

K, M and R are repeated readings by the author. The 68 images include five repeats from test 1 and seven transposed controls from test 2. The order differs between readings. Each file uses its own image numbers. Match them to the area and test with key.csv. Vertical coordinates in pixels start at zero at the top. The author marked the center of each visible line and omitted doubtful lines. A blank entry means no line was marked.

The archived columns “reader” and “second_panel_mm” refer to readings and their median fitted spacing. The measurements in “original_mm” were calculated from the preliminary marks in data/counts.csv. The same images were used in both comparisons. The earlier label “panel” does not signify multiple observers. See the parent README for the history of the files.

The JPEGs from test 1 reproduce the counting form. The test 2 images use the areas in data/areas.csv. In make_packets.py each map is cropped, its contrast adjusted using the 1st and 99.5th percentiles and its display scale set from the key. Image dimensions and hashes are checked during replication. Source images from the Vesuvius Challenge, credited in ../LICENSE-DATA.md.
