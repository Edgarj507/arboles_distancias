#!/usr/bin/env python3
"""Samples public-domain USGS NAIP 0.5 m RGB+NIR chips around OpenStreetMap golf features.

Reads a state course-copy file produced by course_copy/build_course_copy.py and fetches
96x96 m (1 m/px, box-averaged from 192x192 0.5 m NAIP pixels) natural-color and infrared
imagery for a diverse sample of OpenStreetMap `golf=green` polygons plus verified non-green
negative locations (fairway midpoints, tee boxes, and rough/woods).

Writes an anonymous compressed .npz dataset (no course names, no OSM IDs, rounded latitude)
for offline imagery quality analysis. OpenStreetMap data is © OpenStreetMap contributors
(ODbL); USGS NAIP imagery is public domain.

  python3 tools/naip_green_sample.py <courses.ndjson.gz> <out.npz> --state ohio --greens 200 --negatives 40
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import io
import json
import math
import random
import threading
import time
import urllib.parse
import zlib
from dataclasses import dataclass

import numpy as np
import requests
from PIL import Image, ImageDraw
from shapely.geometry import Point, Polygon

NAIP_SERVICE = 'https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPImagery/ImageServer/exportImage'
M_PER_DEG = 111_320.0
R_EARTH = 6_378_137.0
OUT_PX = 96
FETCH_PX = 192
HALF_M = OUT_PX / 2.0  # 48.0 m radius -> 96x96 m box at 1 m/px

_tls = threading.local()


def get_session() -> requests.Session:
    s = getattr(_tls, 'session', None)
    if s is None:
        s = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=16, pool_maxsize=16)
        s.mount('https://', adapter)
        s.headers['User-Agent'] = 'naip-green-sample/1.0 (public OSM + USGS NAIP)'
        _tls.session = s
    return s


def merc_x(lng: float) -> float:
    return R_EARTH * math.radians(lng)


def merc_y(lat: float) -> float:
    return R_EARTH * math.log(math.tan(math.pi / 4.0 + math.radians(lat) / 2.0))


def naip_url(lat: float, lng: float, infrared: bool) -> str:
    cos_lat = math.cos(math.radians(lat))
    dlat = HALF_M / M_PER_DEG
    dlng = HALF_M / (M_PER_DEG * cos_lat)
    bbox = f'{merc_x(lng - dlng):.2f},{merc_y(lat - dlat):.2f},{merc_x(lng + dlng):.2f},{merc_y(lat + dlat):.2f}'
    params = {
        'bbox': bbox,
        'bboxSR': '3857',
        'imageSR': '3857',
        'size': f'{FETCH_PX},{FETCH_PX}',
        'format': 'png',
        'f': 'image',
    }
    if infrared:
        params['bandIds'] = '3,1,0'
    return f'{NAIP_SERVICE}?{urllib.parse.urlencode(params)}'


def fetch_png(url: str) -> np.ndarray | None:
    session = get_session()
    for attempt in range(4):
        try:
            r = session.get(url, timeout=25)
            ct = r.headers.get('content-type', '')
            if r.status_code == 200 and ct.startswith('image/'):
                img = Image.open(io.BytesIO(r.content)).convert('RGB')
                if img.size == (FETCH_PX, FETCH_PX):
                    return np.asarray(img, dtype=np.uint8)
                return None
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.0 * (2 ** attempt) + random.uniform(0.0, 0.5))
                continue
            return None
        except Exception:
            time.sleep(1.0 * (2 ** attempt) + random.uniform(0.0, 0.5))
    return None


def fetch_chip(lat: float, lng: float) -> np.ndarray | None:
    """Returns (4, 96, 96) uint8 array [R, G, B, NIR] or None if unavailable/blank."""
    rgb_hi = fetch_png(naip_url(lat, lng, infrared=False))
    if rgb_hi is None:
        return None
    nir_hi = fetch_png(naip_url(lat, lng, infrared=True))
    if nir_hi is None:
        return None
    # Exact 2x2 box average from 0.5 m/px -> 1.0 m/px
    rgb = rgb_hi.reshape(OUT_PX, 2, OUT_PX, 2, 3).mean(axis=(1, 3))
    nir = nir_hi[:, :, 0].reshape(OUT_PX, 2, OUT_PX, 2).mean(axis=(1, 3))
    if float(rgb.std()) < 4.0 or float(nir.std()) < 2.5:
        return None
    if float(rgb.max() - rgb.min()) < 20.0:
        return None
    if float((rgb > 250).mean()) > 0.5:
        return None
    out = np.empty((4, OUT_PX, OUT_PX), dtype=np.uint8)
    out[0] = np.clip(np.rint(rgb[:, :, 0]), 0, 255).astype(np.uint8)
    out[1] = np.clip(np.rint(rgb[:, :, 1]), 0, 255).astype(np.uint8)
    out[2] = np.clip(np.rint(rgb[:, :, 2]), 0, 255).astype(np.uint8)
    out[3] = np.clip(np.rint(nir), 0, 255).astype(np.uint8)
    return out


def rasterize_polygon(poly_xy: list[tuple[float, float]]) -> np.ndarray:
    """Rasterize local-meter polygon (+x East, +y South) onto 96x96 uint8 mask via 4x supersampling."""
    if len(poly_xy) < 3:
        return np.zeros((OUT_PX, OUT_PX), dtype=np.uint8)
    ss = 4
    img = Image.new('L', (OUT_PX * ss, OUT_PX * ss), 0)
    draw = ImageDraw.Draw(img)
    pts = [((x + HALF_M) * ss, (y + HALF_M) * ss) for x, y in poly_xy]
    draw.polygon(pts, fill=255)
    hi = np.asarray(img, dtype=np.uint16).reshape(OUT_PX, ss, OUT_PX, ss).mean(axis=(1, 3))
    return (hi >= 128).astype(np.uint8)


@dataclass
class Candidate:
    lat: float
    lng: float
    is_green: int
    sample_kind: int  # 1=green@hole_end, 2=green@jitter, 11=fairway, 12=tee, 13=rough
    course_group: int
    area_m2: float
    offset_m: float
    poly_xy: list[tuple[float, float]]


def dist_m(la1: float, lo1: float, la2: float, lo2: float, cos_lat: float) -> float:
    return math.hypot((lo1 - lo2) * M_PER_DEG * cos_lat, (la1 - la2) * M_PER_DEG)


def polyline_midpoint(pts: list[tuple[float, float]], cos_lat: float) -> tuple[float, float, float, float, float] | None:
    """Returns (mid_lat, mid_lng, total_len_m, ux_east, uy_north) or None."""
    if len(pts) < 2:
        return None
    segs = []
    total = 0.0
    for i in range(len(pts) - 1):
        d = dist_m(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1], cos_lat)
        segs.append(d)
        total += d
    if total < 1.0:
        return None
    half = total * 0.5
    acc = 0.0
    for i, d in enumerate(segs):
        if acc + d >= half and d > 0:
            f = (half - acc) / d
            la = pts[i][0] + f * (pts[i + 1][0] - pts[i][0])
            lo = pts[i][1] + f * (pts[i + 1][1] - pts[i][1])
            dx = (pts[i + 1][1] - pts[i][1]) * M_PER_DEG * cos_lat
            dy = (pts[i + 1][0] - pts[i][0]) * M_PER_DEG
            return (la, lo, total, dx / d, dy / d)
        acc += d
    return None


def extract_candidates(ndjson_gz: str, max_per_course: int, max_neg_per_course: int, rng: random.Random):
    green_by_course: list[list[Candidate]] = []
    neg_by_kind: dict[int, list[list[Candidate]]] = {11: [], 12: [], 13: []}
    courses_seen = 0
    greens_valid_total = 0

    with gzip.open(ndjson_gz, 'rt', encoding='utf-8') as f:
        for line in f:
            c = json.loads(line)
            clat = c.get('lat')
            clng = c.get('lng')
            if clat is None or clng is None:
                continue
            if not (24.5 <= clat <= 49.5 and -124.8 <= clng <= -66.5):
                continue
            cos_c = math.cos(math.radians(clat))
            feats = c.get('features') or []
            courses_seen += 1
            course_group = courses_seen

            # Parse holes, greens, tees
            holes: list[list[tuple[float, float]]] = []
            green_polys: list[tuple[Polygon, list[tuple[float, float]], float, float, float]] = []
            tee_centers: list[tuple[float, float]] = []

            for feat in feats:
                if feat.get('type') != 'way':
                    continue
                g_tag = (feat.get('tags') or {}).get('golf')
                geom = feat.get('geometry') or []
                if len(geom) < 2:
                    continue
                pts = [(float(p['lat']), float(p['lon'])) for p in geom]
                if g_tag == 'hole':
                    holes.append(pts)
                elif g_tag == 'green' and len(pts) >= 4:
                    # Convert to local meters around course center for metric area/validation
                    m_pts = [((lo - clng) * M_PER_DEG * cos_c, (clat - la) * M_PER_DEG) for la, lo in pts]
                    poly = Polygon(m_pts)
                    if not poly.is_valid:
                        poly = poly.buffer(0)
                    if poly.geom_type != 'Polygon' or poly.is_empty:
                        continue
                    area = float(poly.area)
                    perim = float(poly.length)
                    if not (120.0 <= area <= 2200.0) or perim <= 0:
                        continue
                    compact = 4.0 * math.pi * area / (perim * perim)
                    if compact < 0.25:
                        continue
                    minx, miny, maxx, maxy = poly.bounds
                    if (maxx - minx) > 58.0 or (maxy - miny) > 58.0:
                        continue
                    cent = poly.centroid
                    g_lat = clat - cent.y / M_PER_DEG
                    g_lng = clng + cent.x / (M_PER_DEG * cos_c)
                    green_polys.append((poly, pts, area, g_lat, g_lng))
                elif g_tag == 'tee' and len(pts) >= 4 and pts[0] == pts[-1]:
                    poly = Polygon(pts)
                    if not poly.is_valid or not poly.contains(poly.centroid):
                        continue
                    if not 12 <= poly.area * M_PER_DEG**2 * cos_c <= 1200:
                        continue
                    la, lo = poly.centroid.coords[0]
                    tee_centers.append((la, lo))

            greens_valid_total += len(green_polys)

            # Build green candidates for this course
            if green_polys:
                course_greens: list[Candidate] = []
                # Collect hole endpoints (both ends checked: true green end is near green & far from opposite end)
                hole_ends: list[tuple[float, float]] = []
                for h in holes:
                    if dist_m(h[0][0], h[0][1], h[-1][0], h[-1][1], cos_c) >= 60.0:
                        hole_ends.append(h[-1])
                        hole_ends.append(h[0])

                order = list(range(len(green_polys)))
                rng.shuffle(order)
                for idx in order:
                    if len(course_greens) >= max_per_course:
                        break
                    poly, pts, area, g_lat, g_lng = green_polys[idx]
                    # Check for a matching real hole endpoint within 14 m of centroid
                    best_end = None
                    best_d = 14.0
                    for ela, elo in hole_ends:
                        d = dist_m(ela, elo, g_lat, g_lng, cos_c)
                        if d < best_d:
                            best_d = d
                            best_end = (ela, elo)
                    if best_end is not None:
                        c_lat, c_lng = best_end
                        sample_kind = 1
                        off_m = best_d
                    else:
                        # Realistic offset: 50% near-center (0-3m), 50% edge/front offset (4-10m)
                        r = rng.uniform(0.0, 3.0) if rng.random() < 0.5 else rng.uniform(4.0, 10.0)
                        ang = rng.uniform(0.0, 2.0 * math.pi)
                        c_lat = g_lat + (r * math.sin(ang)) / M_PER_DEG
                        c_lng = g_lng + (r * math.cos(ang)) / (M_PER_DEG * cos_c)
                        sample_kind = 2
                        off_m = r

                    cos_l = math.cos(math.radians(c_lat))
                    rel_xy = [((lo - c_lng) * M_PER_DEG * cos_l, (c_lat - la) * M_PER_DEG) for la, lo in pts]
                    if any(abs(x) > 45.0 or abs(y) > 45.0 for x, y in rel_xy):
                        continue
                    course_greens.append(
                        Candidate(
                            lat=c_lat,
                            lng=c_lng,
                            is_green=1,
                            sample_kind=sample_kind,
                            course_group=course_group,
                            area_m2=area,
                            offset_m=off_m,
                            poly_xy=rel_xy,
                        )
                    )
                if course_greens:
                    green_by_course.append(course_greens)

            # Build verified negative candidates ONLY on well-mapped courses (>= 9 greens & nearly every hole has a green)
            if len(green_polys) >= 9 and len(holes) >= 9 and len(green_polys) >= len(holes) - 1:
                # Forbidden points: every green polygon (45 m buffer) + every hole endpoint (45 m)
                green_shapes = [gp[0] for gp in green_polys]
                hole_end_pts = [h[-1] for h in holes] + [h[0] for h in holes]

                def is_clear(la: float, lo: float, allow_tee_ends: bool = False) -> bool:
                    px = (lo - clng) * M_PER_DEG * cos_c
                    py = (clat - la) * M_PER_DEG
                    pt = Point(px, py)
                    for gp in green_shapes:
                        if gp.distance(pt) < 45.0:
                            return False
                    check_ends = [h[-1] for h in holes] if allow_tee_ends else hole_end_pts
                    for ela, elo in check_ends:
                        if dist_m(la, lo, ela, elo, cos_c) < 45.0:
                            return False
                    return True

                c_neg = {11: [], 12: [], 13: []}
                holes_shuf = list(holes)
                rng.shuffle(holes_shuf)
                for h in holes_shuf:
                    mp = polyline_midpoint(h, cos_c)
                    if mp is None:
                        continue
                    mla, mlo, total_m, ux, uy = mp
                    if total_m >= 180.0 and len(c_neg[11]) < max_neg_per_course and is_clear(mla, mlo):
                        c_neg[11].append(Candidate(mla, mlo, 0, 11, course_group, 0.0, 0.0, []))
                    # Rough / woods / bunker side point: perpendicular 38-55 m from hole midpoint
                    if total_m >= 160.0 and len(c_neg[13]) < max_neg_per_course:
                        side = 1.0 if rng.random() < 0.5 else -1.0
                        off = rng.uniform(38.0, 55.0) * side
                        rla = mla + (-ux * off) / M_PER_DEG
                        rlo = mlo + (uy * off) / (M_PER_DEG * cos_c)
                        if (
                            c.get('south', -90) <= rla <= c.get('north', 90)
                            and c.get('west', -180) <= rlo <= c.get('east', 180)
                            and is_clear(rla, rlo)
                        ):
                            c_neg[13].append(Candidate(rla, rlo, 0, 13, course_group, 0.0, 0.0, []))

                tees_shuf = list(tee_centers)
                rng.shuffle(tees_shuf)
                for tla, tlo in tees_shuf:
                    if len(c_neg[12]) >= max_neg_per_course:
                        break
                    if is_clear(tla, tlo, allow_tee_ends=True):
                        c_neg[12].append(Candidate(tla, tlo, 0, 12, course_group, 0.0, 0.0, []))

                for k in (11, 12, 13):
                    if c_neg[k]:
                        neg_by_kind[k].append(c_neg[k])

    def interleave(groups: list[list[Candidate]]) -> list[Candidate]:
        rng.shuffle(groups)
        out: list[Candidate] = []
        depth = max((len(g) for g in groups), default=0)
        for d in range(depth):
            for g in groups:
                if d < len(g):
                    out.append(g[d])
        return out

    green_queue = interleave(green_by_course)
    neg_queues = {k: interleave(v) for k, v in neg_by_kind.items()}
    return green_queue, neg_queues, courses_seen, greens_valid_total


def collect_samples(queue: list[Candidate], target: int, workers: int) -> tuple[list[tuple[Candidate, np.ndarray]], int]:
    """Fetches NAIP chips in parallel batches until `target` valid samples are collected."""
    collected: list[tuple[Candidate, np.ndarray]] = []
    attempted = 0
    idx = 0
    batch_size = max(workers * 2, 16)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        while len(collected) < target and idx < len(queue):
            need = target - len(collected)
            take = min(len(queue) - idx, max(need + workers, batch_size))
            batch = queue[idx : idx + take]
            idx += take
            attempted += len(batch)
            futs = [ex.submit(fetch_chip, cand.lat, cand.lng) for cand in batch]
            for cand, fut in zip(batch, futs):
                chip = fut.result()
                if chip is not None:
                    collected.append((cand, chip))
                    if len(collected) >= target:
                        break
    return collected, attempted


def main() -> None:
    ap = argparse.ArgumentParser(description='Sample public USGS NAIP chips around OSM golf features.')
    ap.add_argument('input_ndjson_gz', help='Path to courses.ndjson.gz from build_course_copy.py')
    ap.add_argument('output_npz', help='Path to write compressed .npz dataset')
    ap.add_argument('--state', default='unknown', help='US state slug')
    ap.add_argument('--greens', type=int, default=200, help='Target number of real green chips')
    ap.add_argument('--negatives', type=int, default=40, help='Target number of verified non-green chips')
    ap.add_argument('--max-per-course', type=int, default=4, help='Max green candidates per course')
    ap.add_argument('--max-neg-per-course', type=int, default=2, help='Max negative candidates per course per type')
    ap.add_argument('--workers', type=int, default=8, help='Concurrent NAIP download workers')
    ap.add_argument('--seed', type=int, default=42, help='Base RNG seed')
    args = ap.parse_args()

    t0 = time.time()
    rng = random.Random(args.seed + zlib.crc32(args.state.encode('utf-8')))
    green_q, neg_qs, courses_seen, greens_valid = extract_candidates(
        args.input_ndjson_gz, args.max_per_course, args.max_neg_per_course, rng
    )
    print(
        f'[{args.state}] courses={courses_seen} valid_greens={greens_valid} '
        f'green_queue={len(green_q)} neg_queues={{11:{len(neg_qs[11])}, 12:{len(neg_qs[12])}, 13:{len(neg_qs[13])}}}',
        flush=True,
    )

    greens_got, greens_att = collect_samples(green_q, args.greens, args.workers)

    # Negatives mix: 50% mid-fairway (11), 25% tee box (12), 25% rough/woods (13)
    t11 = args.negatives // 2
    t12 = args.negatives // 4
    t13 = args.negatives - t11 - t12
    neg_got: list[tuple[Candidate, np.ndarray]] = []
    neg_att = 0
    for kind, tgt in ((11, t11), (12, t12), (13, t13)):
        got, att = collect_samples(neg_qs[kind], tgt, args.workers)
        neg_got.extend(got)
        neg_att += att

    # Top up negatives from remaining fairway/rough queues if any type came up short
    if len(neg_got) < args.negatives:
        used_keys = {(c.lat, c.lng) for c, _ in neg_got}
        rem = [c for k in (11, 13, 12) for c in neg_qs[k] if (c.lat, c.lng) not in used_keys]
        got, att = collect_samples(rem, args.negatives - len(neg_got), args.workers)
        neg_got.extend(got)
        neg_att += att

    all_items = greens_got + neg_got
    n = len(all_items)
    if n == 0:
        raise SystemExit(f'[{args.state}] ERROR: collected 0 valid NAIP samples')

    x = np.stack([chip for _, chip in all_items], axis=0)  # (N, 4, 96, 96) uint8
    masks = np.stack([rasterize_polygon(cand.poly_xy) for cand, _ in all_items], axis=0)  # (N, 96, 96) uint8
    poly_chunks: list[np.ndarray] = []
    offsets = np.zeros(n + 1, dtype=np.int32)
    for i, (cand, _) in enumerate(all_items):
        if cand.poly_xy:
            arr = np.asarray(cand.poly_xy, dtype=np.float32)
            poly_chunks.append(arr)
            offsets[i + 1] = offsets[i] + len(arr)
        else:
            offsets[i + 1] = offsets[i]
    poly_xy = np.concatenate(poly_chunks, axis=0) if poly_chunks else np.zeros((0, 2), dtype=np.float32)

    is_green = np.asarray([c.is_green for c, _ in all_items], dtype=np.uint8)
    sample_kind = np.asarray([c.sample_kind for c, _ in all_items], dtype=np.uint8)
    course_group = np.asarray([c.course_group for c, _ in all_items], dtype=np.int32)
    lat = np.asarray([round(c.lat, 1) for c, _ in all_items], dtype=np.float32)
    area_m2 = np.asarray([c.area_m2 for c, _ in all_items], dtype=np.float32)
    offset_m = np.asarray([c.offset_m for c, _ in all_items], dtype=np.float32)

    np.savez_compressed(
        args.output_npz,
        x=x,
        mask=masks,
        poly_xy=poly_xy,
        poly_offsets=offsets,
        is_green=is_green,
        sample_kind=sample_kind,
        course_group=course_group,
        lat=lat,
        area_m2=area_m2,
        offset_m=offset_m,
        state=np.asarray(args.state),
    )

    dt = time.time() - t0
    uniq_courses = len({c.course_group for c, _ in greens_got})
    hole_end_n = sum(1 for c, _ in greens_got if c.sample_kind == 1)
    print(
        f'[{args.state}] DONE in {dt:.1f}s: greens={len(greens_got)}/{greens_att} '
        f'(hole_end={hole_end_n}, courses={uniq_courses}), '
        f'negatives={len(neg_got)}/{neg_att}, out={args.output_npz}',
        flush=True,
    )


if __name__ == '__main__':
    main()
