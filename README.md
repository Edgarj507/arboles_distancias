# arboles_distancias

Tree heights from public USGS lidar point clouds.

`tree_heights.py` reads the USGS 3DEP point cloud over an area from its public copy on AWS
(Entwine Point Tiles, `s3://usgs-lidar-public`), and makes a 1 m map of how tall the trees are: the highest
vegetation return in each square metre minus the ground under it. The newest survey covering the area is used first,
and older ones fill what it missed.

Try it on any box (west, south, east, north in degrees):

```
pip install -r requirements.txt
python tree_heights.py --box -96.01 41.00 -96.00 41.01 --out trees.tif
```

The output is a GeoTIFF in Web Mercator, one byte per pixel: height in quarter metres, 255 where nothing was measured.

The point clouds are public-domain data from the U.S. Geological Survey 3D Elevation Program.

## Course copy

It normally runs as a GitHub Actions workflow, which signs in with the run's own identity. It can also run on any
computer: `python tree_heights.py --new-key NAME.pem` makes that computer's signing key and prints the public half,
which the receiving service has to list first. Keep the `.pem` file private and never commit it. Then:

```
pip install -r requirements.txt
SCANNER_KEY=NAME.pem TREE_INGEST_URL=<service address> python tree_heights.py --minutes 600
```

`course_copy/` builds a copy of OpenStreetMap's golf data from the Geofabrik country extracts
(`.github/workflows/osm-course-copy.yml`). OpenStreetMap data is © OpenStreetMap contributors, ODbL.
