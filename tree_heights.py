"""Tree heights from USGS lidar point clouds, one golf course at a time.

For each course it is given, this reads the USGS 3DEP point cloud over the course from the public AWS copy
(Entwine Point Tiles, s3://usgs-lidar-public), keeps only the part over the course, and makes a 1 m map of how tall
the trees are: the highest vegetation return in each square metre minus the ground under it. The map is sent back as
a small GeoTIFF (Web Mercator, one byte a pixel: height / 0.25 m, 255 = nothing measured).

It runs on GitHub Actions (.github/workflows/tree-heights.yml) and signs in to the receiving service with the run's own
GitHub identity token, so there are no keys in this repository.

Usage (inside a workflow run):  python tree_heights.py --minutes 50
Local test on one box, no upload: python tree_heights.py --box W S E N --out trees.tif
"""
import argparse, io, json, math, os, re, sys, time, urllib.parse
from concurrent.futures import ThreadPoolExecutor

import laspy
import numpy as np
import rasterio
import requests
from rasterio.transform import from_origin
from scipy import ndimage
from shapely.geometry import box as shape_box, shape

BUCKET = 'https://s3-us-west-2.amazonaws.com/usgs-lidar-public/'
PROJECT_LIST = 'https://raw.githubusercontent.com/hobu/usgs-lidar/master/boundaries/resources.geojson'
AUDIENCE = 'exclusive-golf-tree-ingest'
R = 6378137.0
PAD_M = 60            # read this far past the course's outline
FILL_M = 40           # ground under trees is taken from the nearest bare ground up to this far away
MAX_CELLS = 16_000_000
GROUND, WATER = 2, 9
VEGETATION = (1, 3, 4, 5)  # never classified, low, medium and high vegetation; not buildings (6) or noise (7, 18)
SCALE, NODATA, TOP = 4, 255, 63.5
session = requests.Session()
session.headers['User-Agent'] = 'arboles-distancias/1.0 (tree heights from public USGS lidar)'


def get(url, timeout=90):
    for i in range(4):
        try:
            r = session.get(url, timeout=timeout)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r.content
        except requests.RequestException:
            if i == 3:
                raise
            time.sleep(2 * (i + 1))


def merc(lng, lat):
    return lng * math.pi / 180 * R, math.log(math.tan((90 + lat) * math.pi / 360)) * R


def year_of(name):
    years = re.findall(r'(?:19|20)\d\d', name)
    return int(max(years)) if years else 0


class Ept:
    """One survey's Entwine Point Tiles: an octree of LAZ files, read only where it meets a box."""

    def __init__(self, name):
        self.base = BUCKET + name + '/'
        info = get(self.base + 'ept.json')
        if not info:
            raise LookupError('no index')
        self.info = json.loads(info)
        self.hier = {}
        self.load('0-0-0-0')

    def load(self, key):
        self.hier.update(json.loads(get(self.base + f'ept-hierarchy/{key}.json')))

    def nodes(self, bx):
        b0 = self.info['bounds']
        todo, out = ['0-0-0-0'], []
        while todo:
            key = todo.pop()
            if key not in self.hier:
                continue
            if self.hier[key] == -1:
                self.load(key)
            d, x, y, z = map(int, key.split('-'))
            s = (b0[3] - b0[0]) / 2 ** d
            nb = (b0[0] + x * s, b0[1] + y * s, b0[0] + (x + 1) * s, b0[1] + (y + 1) * s)
            if nb[2] < bx[0] or nb[0] > bx[2] or nb[3] < bx[1] or nb[1] > bx[3]:
                continue
            if self.hier[key] > 0:
                out.append(key)
            todo += [f'{d + 1}-{2 * x + a}-{2 * y + c}-{2 * z + e}' for a in (0, 1) for c in (0, 1) for e in (0, 1)]
        return out

    def chunks(self, bx):
        keys = self.nodes(bx)
        with ThreadPoolExecutor(8) as pool:
            for raw in pool.map(lambda k: get(self.base + f'ept-data/{k}.laz'), keys):
                if raw:
                    las = laspy.read(io.BytesIO(raw))
                    yield np.asarray(las.x), np.asarray(las.y), np.asarray(las.z), np.asarray(las.classification)


def measure(ept, bx, cell, shape_):
    """Highest vegetation and lowest ground in each cell, and whether any point fell in it."""
    ny, nx = shape_
    ground = np.full(nx * ny, np.inf)
    top = np.full(nx * ny, -np.inf)
    seen = np.zeros(nx * ny, bool)
    for x, y, z, c in ept.chunks(bx):
        col = ((x - bx[0]) // cell).astype(np.int64)
        row = ((bx[3] - y) // cell).astype(np.int64)
        ok = (col >= 0) & (col < nx) & (row >= 0) & (row < ny) & ~np.isin(c, (7, 18))
        idx, z, c = row[ok] * nx + col[ok], z[ok], c[ok]
        seen[idx] = True
        g = c == GROUND
        np.minimum.at(ground, idx[g], z[g])
        v = np.isin(c, VEGETATION)
        np.maximum.at(top, idx[v], z[v])
    return ground.reshape(ny, nx), top.reshape(ny, nx), seen.reshape(ny, nx)


def heights(ground, top, seen):
    """Tree height per cell in metres; NaN where nothing was measured."""
    g = np.where(np.isfinite(ground), ground, np.nan)
    if np.isnan(g).all():
        return np.full(g.shape, np.nan)
    dist, (iy, ix) = ndimage.distance_transform_edt(np.isnan(g), return_indices=True)
    filled = g[iy, ix]
    filled[dist > FILL_M] = np.nan
    h = np.where(np.isfinite(top), top - filled, 0.0)
    h = np.clip(h, 0, TOP)
    h[~seen | np.isnan(filled)] = np.nan
    return h


def course_map(w, s, e, n, projects):
    """The course's tree-height map, newest survey first, older ones filling what it missed."""
    lat = (s + n) / 2
    k = 1 / math.cos(math.radians(lat))      # Web Mercator units per ground metre here
    pad = PAD_M / 111_320
    x0, y0 = merc(w - pad / math.cos(math.radians(lat)), s - pad)
    x1, y1 = merc(e + pad / math.cos(math.radians(lat)), n + pad)
    cell = k
    nx, ny = int(math.ceil((x1 - x0) / cell)), int(math.ceil((y1 - y0) / cell))
    if nx * ny > MAX_CELLS:
        raise ValueError('course area too large')
    bx = (x0, y0, x0 + nx * cell, y0 + ny * cell)
    area = shape_box(w, s, e, n)
    found = sorted((p for p in projects if p[1].intersects(area)), key=lambda p: -year_of(p[0]))[:3]
    out, used = np.full((ny, nx), np.nan), []
    for name, _ in found:
        try:
            ept = Ept(name)
        except Exception:
            continue
        h = heights(*measure(ept, bx, cell, (ny, nx)))
        new = np.isnan(out) & ~np.isnan(h)
        if new.any():
            out[new] = h[new]
            used.append(name)
        if np.isnan(out).mean() < 0.05:
            break
    cover = float((~np.isnan(out)).mean())
    return out, bx, cell, used, cover


def tiff_bytes(h, bx, cell):
    data = np.where(np.isnan(h), NODATA, np.round(h * SCALE)).astype(np.uint8)
    mem = io.BytesIO()
    profile = dict(driver='GTiff', width=data.shape[1], height=data.shape[0], count=1, dtype='uint8', nodata=NODATA,
                   crs='EPSG:3857', transform=from_origin(bx[0], bx[3], cell, cell),
                   tiled=True, blockxsize=256, blockysize=256, compress='deflate', predictor=2)
    with rasterio.MemoryFile() as f:
        with f.open(**profile) as ds:
            ds.write(data, 1)
        mem.write(f.read())
    return mem.getvalue()


class Service:
    def __init__(self, url):
        self.url = url

    def token(self):
        q = os.environ['ACTIONS_ID_TOKEN_REQUEST_URL'] + '&audience=' + AUDIENCE
        r = session.get(q, headers={'Authorization': 'Bearer ' + os.environ['ACTIONS_ID_TOKEN_REQUEST_TOKEN']}, timeout=30)
        r.raise_for_status()
        return r.json()['value']

    def call(self, body=None, params=None, data=None):
        headers = {'Authorization': 'Bearer ' + self.token()}
        if data is not None:
            headers['Content-Type'] = 'image/tiff'
            r = session.post(self.url + '?' + urllib.parse.urlencode(params), data=data, headers=headers, timeout=120)
        else:
            r = session.post(self.url, json=body, headers=headers, timeout=60)
        r.raise_for_status()
        return r.json()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--minutes', type=float, default=50)
    ap.add_argument('--box', type=float, nargs=4, metavar=('W', 'S', 'E', 'N'))
    ap.add_argument('--out')
    ap.add_argument('--left', action='store_true', help='print how many courses are still waiting')
    a = ap.parse_args()
    if a.left:
        print(Service(os.environ['TREE_INGEST_URL']).call({'action': 'left'})['left'])
        return
    projects = [(f['properties']['name'], shape(f['geometry'])) for f in json.loads(get(PROJECT_LIST))['features']]
    if a.box:
        t = time.time()
        h, bx, cell, used, cover = course_map(*a.box, projects)
        if a.out:
            open(a.out, 'wb').write(tiff_bytes(h, bx, cell))
        print(f'{h.shape[1]} x {h.shape[0]} m, measured {cover:.0%}, surveys {used}, {time.time() - t:.0f} s')
        return
    svc = Service(os.environ['TREE_INGEST_URL'])
    stop, done, none, failed = time.time() + a.minutes * 60, 0, 0, 0
    while time.time() < stop:
        jobs = svc.call({'action': 'next', 'n': 1})['jobs']
        if not jobs:
            break
        j = jobs[0]
        try:
            h, bx, cell, used, cover = course_map(j['w'], j['s'], j['e'], j['n'], projects)
            if cover < 0.05:
                svc.call({'action': 'finish', 'course_id': j['course_id'], 'state': 'none', 'note': 'no point cloud here'})
                none += 1
                continue
            svc.call(params={'course': j['course_id'], 'project': used[0], 'year': year_of(used[0]), 'cover': round(cover, 3)},
                     data=tiff_bytes(h, bx, cell))
            done += 1
        except Exception as err:  # the course goes back in line; after three tries it is left as failed
            failed += 1
            try:
                svc.call({'action': 'finish', 'course_id': j['course_id'], 'state': 'waiting', 'note': type(err).__name__ + ': ' + str(err)[:200]})
            except Exception:
                pass
    # Counts only: course names stay out of this public log.
    print(f'measured {done}, no point cloud {none}, failed {failed}')


if __name__ == '__main__':
    sys.exit(main())
