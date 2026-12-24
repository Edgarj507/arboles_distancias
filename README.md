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

Where USGS has no point cloud, surveys from 2010 on in NOAA's Digital Coast (`s3://noaa-nos-coastal-lidar-pds`) are read instead.
`noaa_surveys.geojson` lists them; refresh it with `python noaa_surveys.py > noaa_surveys.geojson`.

## Course copy

`course_copy/` builds a copy of OpenStreetMap's golf data from the Geofabrik country extracts
(`.github/workflows/osm-course-copy.yml`). OpenStreetMap data is © OpenStreetMap contributors, ODbL.
