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
from pyproj import Transformer
from rasterio.transform import from_origin
from scipy import ndimage
from shapely.geometry import box as shape_box, shape

BUCKET = 'https://s3-us-west-2.amazonaws.com/usgs-lidar-public/'
PROJECT_LIST = 'https://raw.githubusercontent.com/hobu/usgs-lidar/master/boundaries/resources.geojson'
NOAA_BUCKET = 'https://noaa-nos-coastal-lidar-pds.s3.amazonaws.com/'
NOAA_SINCE = 2010
AUDIENCE = 'exclusive-golf-tree-ingest'
R = 6378137.0
PAD_M = 60            # read this far past the course's outline
FILL_M = 40           # ground under trees is taken from the nearest bare ground up to this far away
MAX_CELLS = 48_000_000   # at 0.5 m: about 12 km2, far more than any course
DENSE = 8                # ground returns per m2 for 0.5 m ground everywhere
GREEN_PAD_M = 10         # 0.5 m ground this far around each green
WATER_REACH_M = 40       # a cell with no return is known (water) only this close to some return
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
    if name.startswith('NOAA_'):   # NOAA_<survey number>_<year>: the number can look like a year
        return int(name[-4:])
    years = re.findall(r'(?:19|20)\d\d', name)
    return int(max(years)) if years else 0


def noaa_surveys():
    """NOAA's surveys (noaa_surveys.py makes the list). Older ones are left out: trees grow and greens get rebuilt."""
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'noaa_surveys.geojson')) as f:
        found = [(q['properties'], q['geometry']) for q in json.load(f)['features']]
    return [(p['name'], shape(g), NOAA_BUCKET + p['path'], p['epsg']) for p, g in found if year_of(p['name']) >= NOAA_SINCE]


class Ept:
    """One survey's Entwine Point Tiles: an octree of LAZ files, read only where it meets a box."""

    def __init__(self, name, base=None, epsg=None):
        self.base = base or BUCKET + name + '/'
        # USGS tiles are already in Web Mercator; NOAA's are in metres in the survey's own projection.
        self.to_mercator = Transformer.from_crs(epsg, 3857, always_xy=True) if epsg else None
        info = get(self.base + 'ept.json')
        if not info:
            raise LookupError('no index')
        self.info = json.loads(info)
        self.hier = {}
        self.load('0-0-0-0')

    def load(self, key):
        self.hier.update(json.loads(get(self.base + f'ept-hierarchy/{key}.json')))

    def nodes(self, bx):
        if self.to_mercator:
            bx = self.to_mercator.transform_bounds(*bx, direction='INVERSE')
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
                if not raw:
                    raise RuntimeError('survey unavailable')
                las = laspy.read(io.BytesIO(raw))
                x, y = np.asarray(las.x), np.asarray(las.y)
                if self.to_mercator:
                    x, y = self.to_mercator.transform(x, y)
                yield x, y, np.asarray(las.z), np.asarray(las.classification)


def measure(ept, bx, cell, shape_):
    """Per cell: highest vegetation return, lowest ground return, ground returns counted, and whether any point fell in it."""
    ny, nx = shape_
    ground = np.full(nx * ny, np.inf)
    top = np.full(nx * ny, -np.inf)
    seen = np.zeros(nx * ny, bool)
    hits = 0
    for x, y, z, c in ept.chunks(bx):
        col = ((x - bx[0]) // cell).astype(np.int64)
        row = ((bx[3] - y) // cell).astype(np.int64)
        ok = (col >= 0) & (col < nx) & (row >= 0) & (row < ny) & ~np.isin(c, (7, 18))
        idx, z, c = row[ok] * nx + col[ok], z[ok], c[ok]
        seen[idx] = True
        g = c == GROUND
        hits += int(g.sum())
        np.minimum.at(ground, idx[g], z[g])
        v = np.isin(c, VEGETATION)
        np.maximum.at(top, idx[v], z[v])
    return ground.reshape(ny, nx), top.reshape(ny, nx), seen.reshape(ny, nx), hits


def fill_ground(ground, cells):
    """Bare ground everywhere it can be trusted: under trees, the nearest bare ground up to `cells` cells away."""
    g = np.where(np.isfinite(ground), ground, np.nan)
    if np.isnan(g).all():
        return g
    dist, (iy, ix) = ndimage.distance_transform_edt(np.isnan(g), return_indices=True)
    filled = g[iy, ix]
    filled[dist > cells] = np.nan
    return filled


def halve(a, how):
    """Two-by-two blocks of a fine grid into one cell (the grid is trimmed to even sizes)."""
    ny, nx = (a.shape[0] // 2) * 2, (a.shape[1] // 2) * 2
    b = a[:ny, :nx].reshape(ny // 2, 2, nx // 2, 2)
    with np.errstate(all='ignore'):
        return how(how(b, axis=3), axis=1)


def course_map(w, s, e, n, projects, greens=(), *, grid_only=False):
    """The course's maps, newest survey first, older ones filling what it missed:
    tree heights at 1 m; ground at 0.5 m where the survey is dense enough (DENSE ground returns per m2), else 1 m;
    and ground at 0.5 m on the greens whatever the survey."""
    lat = (s + n) / 2
    k = 1 / math.cos(math.radians(lat))      # Web Mercator units per ground metre here
    pad = PAD_M / 111_320
    x0, y0 = merc(w - pad / math.cos(math.radians(lat)), s - pad)
    x1, y1 = merc(e + pad / math.cos(math.radians(lat)), n + pad)
    cell = k / 2                             # read at 0.5 m
    nx, ny = int(math.ceil((x1 - x0) / cell)), int(math.ceil((y1 - y0) / cell))
    nx, ny = nx + nx % 2, ny + ny % 2
    if nx * ny > MAX_CELLS:
        raise ValueError('course area too large')
    bx = (x0, y0, x0 + nx * cell, y0 + ny * cell)
    area = shape_box(w, s, e, n)
    # Every USGS survey comes before any NOAA one: NOAA only fills what USGS doesn't cover.
    order = lambda p: (len(p) > 2, -year_of(p[0]))
    near = sorted((p for p in projects if p[1].intersects(area)), key=order)
    found = [p for p in near if len(p) == 2][:3] + [p for p in near if len(p) > 2][:3]
    trees = np.full((ny // 2, nx // 2), np.nan)
    fine = np.full((ny, nx), np.nan)
    got_ground = np.zeros((ny, nx), bool)   # a ground return fell in the 0.5 m cell, before any filling
    got_any = np.zeros((ny, nx), bool)      # any return at all fell in it
    used, hits, seen_cells = [], 0, 0
    survey_errors = 0
    for name, _, *where in found:
        try:
            ept = Ept(name, *where)
        except Exception:
            survey_errors += 1
            continue
        ground, top, seen, h = measure(ept, bx, cell, (ny, nx))
        got_ground |= np.isfinite(ground)
        got_any |= seen
        g05 = fill_ground(ground, FILL_M * 2)
        g1 = fill_ground(halve(ground, np.min), FILL_M)
        top1, seen1 = halve(top, np.max), halve(seen, np.max)
        t = np.clip(np.where(np.isfinite(top1), top1 - g1, 0.0), 0, TOP)
        t[~seen1 | np.isnan(g1)] = np.nan
        new = np.isnan(trees) & ~np.isnan(t)
        if new.any():
            trees[new] = t[new]
            used.append(name)
            hits += h
            seen_cells += int(seen.sum())
        g05[~seen] = np.nan
        newg = np.isnan(fine) & ~np.isnan(g05)
        fine[newg] = g05[newg]
        if np.isnan(trees).mean() < 0.05:
            break
    cover = float((~np.isnan(trees)).mean())
    if cover < 0.05 and survey_errors:
        raise RuntimeError('survey unavailable')
    density = hits / max(seen_cells * 0.25, 1)          # ground returns per square metre where we have points
    out = {'trees': (trees, bx, k), 'used': used, 'cover': cover, 'density': round(density, 1),
           'water': (water_map(got_ground, got_any), bx, k)}
    if grid_only:
        # The dataset has both resolutions throughout. Selection happens downstream.
        out['ground'] = (halve(fine, np.nanmean), bx, k)
        out['greens'] = (fine, bx, cell)
    elif density >= DENSE:
        out['ground'] = (fine, bx, cell)
    else:
        out['ground'] = (halve(fine, np.nanmean), bx, k)
        if greens:
            mask = green_mask(greens, bx, cell, fine.shape)
            if mask.any():
                out['greens'] = (np.where(mask, fine, np.nan), bx, cell)
    return out


def water_map(got_ground, got_any):
    """1 m: 2 where a ground return came back, 1 where none did (water sends almost none back), 0 = unknown (more than
    WATER_REACH_M from any return, outside the survey). From 0.5 m cells: a 1 m cell has ground when any of its four does."""
    ny, nx = got_ground.shape
    g1 = got_ground.reshape(ny // 2, 2, nx // 2, 2).any(axis=(1, 3))
    a1 = got_any.reshape(ny // 2, 2, nx // 2, 2).any(axis=(1, 3))
    known = ndimage.distance_transform_edt(~a1) <= WATER_REACH_M
    return np.where(~known, 0, np.where(g1, 2, 1)).astype(np.uint8)


def green_mask(greens, bx, cell, shape_):
    """Cells inside a green or within GREEN_PAD_M of it."""
    from shapely.geometry import Polygon
    from shapely import contains_xy
    ny, nx = shape_
    mask = np.zeros(shape_, bool)
    cy, cx = np.mgrid[0:ny, 0:nx]
    xs, ys = bx[0] + (cx + 0.5) * cell, bx[3] - (cy + 0.5) * cell
    for ring in greens:
        if len(ring) < 3:
            continue
        lat = ring[0][0]
        poly = Polygon([merc(lng, la) for la, lng in ring]).buffer(GREEN_PAD_M / math.cos(math.radians(lat)))
        a, b, c, d = poly.bounds
        win = (xs >= a) & (xs <= c) & (ys >= b) & (ys <= d)
        if win.any():
            mask[win] |= contains_xy(poly, xs[win], ys[win])
    return mask


def tiff_bytes(h, bx, cell):
    """Tree heights: one byte a pixel, quarter metres, 255 = not measured."""
    data = np.where(np.isnan(h), NODATA, np.round(h * SCALE)).astype(np.uint8)
    return write_tiff(data, bx, cell, NODATA, 2)


def ground_bytes(g, bx, cell):
    """Ground heights: centimetres above BASE_M (in the file's metadata), plus one; 0 = not measured."""
    base = float(np.floor(np.nanmin(g))) if np.isfinite(g).any() else 0.0
    data = np.where(np.isnan(g), 0, np.clip(np.round((g - base) * 100) + 1, 1, 65535)).astype(np.uint16)
    return write_tiff(data, bx, cell, 0, 2, {'BASE_M': f'{base:.2f}', 'SCALE_M': '0.01'})


def water_bytes(w, bx, cell):
    """No-ground-return map: one byte a pixel, 2 = ground return, 1 = none, 0 = unknown."""
    return write_tiff(w, bx, cell, 0, 2)


def write_tiff(data, bx, cell, nodata, predictor, tags=None):
    mem = io.BytesIO()
    profile = dict(driver='GTiff', width=data.shape[1], height=data.shape[0], count=1, dtype=data.dtype.name, nodata=nodata,
                   crs='EPSG:3857', transform=from_origin(bx[0], bx[3], cell, cell),
                   tiled=True, blockxsize=256, blockysize=256, compress='deflate', predictor=predictor)
    with rasterio.MemoryFile() as f:
        with f.open(**profile) as ds:
            ds.write(data, 1)
            if tags:
                ds.update_tags(**tags)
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

    def call(self, body=None, params=None, data=None, ticket=None):
        # A dropped connection or a busy server is tried again (four tries) rather than ending the worker.
        for attempt in range(4):
            try:
                headers = {'Authorization': 'Bearer ' + self.token(), 'X-Grid-Version': '1'}
                if ticket:
                    headers['X-Grid-Ticket'] = ticket
                if data is not None:
                    headers['Content-Type'] = 'image/tiff'
                    r = session.post(self.url + '?' + urllib.parse.urlencode(params), data=data, headers=headers, timeout=120)
                else:
                    r = session.post(self.url, json=body, headers=headers, timeout=60)
                if (r.status_code == 429 or r.status_code >= 500) and attempt < 3:
                    raise requests.ConnectionError(f'server {r.status_code}')
                if not r.ok:
                    raise RuntimeError(f'dataset service status {r.status_code}')
                result = r.json()
                if result.get('ok') is False:
                    raise RuntimeError('dataset service status 409')
                return result
            except (requests.ConnectionError, requests.Timeout):
                if attempt == 3:
                    raise
                time.sleep(5 * 2 ** attempt)


def failure_category(err):
    """Only fixed categories are safe in public logs. Never print URLs or ticket details."""
    if isinstance(err, requests.Timeout):
        return 'timeout'
    if isinstance(err, requests.ConnectionError):
        return 'network_or_busy'
    if isinstance(err, ValueError):
        if str(err) == 'course area too large':
            return 'cell_limit'
        if str(err) == 'grid too large':
            return 'file_limit'
    if isinstance(err, RuntimeError):
        if str(err) == 'survey unavailable':
            return 'survey'
        for status in (400, 401, 403, 409, 413, 429):
            if str(err) == f'dataset service status {status}':
                return f'http_{status}'
    return 'other'


def main():
    failures = {}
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
    projects += noaa_surveys()
    if a.box:
        t = time.time()
        m = course_map(*a.box, projects)
        sizes = {}
        if a.out:
            files = {'': tiff_bytes(*m['trees'])}
            files['.ground'] = ground_bytes(*m['ground'])
            if 'greens' in m:
                files['.greens'] = ground_bytes(*m['greens'])
            for suffix, b in files.items():
                open(a.out.replace('.tif', suffix + '.tif'), 'wb').write(b)
                sizes[suffix or 'trees'] = round(len(b) / 1e6, 2)
        h = m['trees'][0]
        print(f"{h.shape[1]} x {h.shape[0]} m, measured {m['cover']:.0%}, {m['density']} ground pts/m2, "
              f"ground at {'0.5' if m['ground'][2] < m['trees'][2] else '1'} m, surveys {m['used']}, MB {sizes}, {time.time() - t:.0f} s")
        return
    svc = Service(os.environ['TREE_INGEST_URL'])
    stop, done, none, failed = time.time() + a.minutes * 60, 0, 0, 0
    while time.time() < stop:
        try:
            jobs = svc.call({'action': 'next', 'n': 1})['jobs']
        except (requests.ConnectionError, requests.Timeout):
            time.sleep(30)
            continue
        if not jobs:
            break
        j = jobs[0]
        if set(j) != {'w', 's', 'e', 'n', 'ticket'} or not j['ticket']:
            raise ValueError('unexpected grid format')
        ticket = j['ticket']
        try:
            m = course_map(j['w'], j['s'], j['e'], j['n'], projects, grid_only=True)
            used, cover = m['used'], m['cover']
            if cover < 0.05:
                svc.call({'action': 'finish', 'state': 'none'}, ticket=ticket)
                none += 1
                continue
            # Ground first: the tree file finishes the course.
            fine = ground_bytes(*m['greens'])
            coarse = ground_bytes(*m['ground'])
            if max(len(fine), len(coarse)) > 20_000_000:
                raise ValueError('grid too large')
            svc.call(params={'kind': 'ground'}, data=coarse, ticket=ticket)
            svc.call(params={'kind': 'greens'}, data=fine, ticket=ticket)
            try:  # the water map is extra: a refusal never fails the course
                svc.call(params={'kind': 'water'}, data=water_bytes(*m['water']), ticket=ticket)
            except Exception:
                pass
            svc.call(params={'kind': 'tree', 'project': used[0], 'year': year_of(used[0]), 'cover': round(cover, 3)}, ticket=ticket,
                     data=tiff_bytes(*m['trees']))
            done += 1
        except Exception as err:  # the course goes back in line; after three tries it is left as failed
            failed += 1
            category = failure_category(err)
            failures[category] = failures.get(category, 0) + 1
            try:
                svc.call({'action': 'finish', 'state': 'waiting', 'reason': category}, ticket=ticket)
            except Exception:
                pass
    # Counts only: course names stay out of this public log.
    print(f'measured {done}, no point cloud {none}, failed {failed}')
    if failures:
        print('Failure counts:', sorted(failures.items()))
    return int(failed > 0)


if __name__ == '__main__':
    sys.exit(main())

