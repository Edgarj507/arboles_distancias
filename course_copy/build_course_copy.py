#!/usr/bin/env python3
"""Our own copy of OpenStreetMap's golf data, one line per golf course.

Reads an OpenStreetMap extract (.osm.pbf, e.g. one US state) and writes gzipped NDJSON: for every golf course, the
course's own outline, every golf feature and water body inside it (holes, greens, tee boxes, fairways, bunkers, ...)
and the buildings, roads, parking and cart paths on and just around it, in the same element format the public Overpass
servers answer with (`out geom tags`). The osm-ingest function stores the lines in public.osm_courses, and the map relay
and the auto-map worker answer from there, so playing a new course never depends on a public server being up.

  python3 build_course_copy.py <extract.osm.pbf> <out.ndjson.gz> [--state OH]

OpenStreetMap data is © OpenStreetMap contributors, ODbL.
"""
import gzip, json, math, sys
import osmium
from shapely.geometry import LineString, MultiLineString, Point, Polygon
from shapely.ops import polygonize, unary_union
from shapely.validation import make_valid
from shapely.strtree import STRtree

GOLF = {'hole', 'green', 'tee', 'fairway', 'rough', 'bunker', 'fescue', 'water_hazard', 'lateral_water_hazard', 'cartpath', 'driving_range', 'pin'}
STREET_MARGIN_M = 60
STREET_TAGS = ('building', 'highway', 'amenity', 'golf_cart', 'service', 'access')


def is_course(t): return t.get('leisure') == 'golf_course'
def is_feature(t): return t.get('golf') in GOLF or t.get('natural') == 'water'
def is_street(t): return 'building' in t or 'highway' in t or t.get('amenity') == 'parking'
def r7(v): return round(v, 7)


class Relations(osmium.SimpleHandler):
    """Pass 0: the relations we need, and which ways they are made of."""
    def __init__(self):
        super().__init__(); self.courses = {}; self.features = {}; self.members = set()
    def relation(self, r):
        t = dict(r.tags)
        if not (is_course(t) or is_feature(t)): return
        mem = [(m.ref, m.role) for m in r.members if m.type == 'w']
        if not mem: return
        (self.courses if is_course(t) else self.features)[r.id] = (t, mem)
        self.members.update(ref for ref, _ in mem)


class Ways(osmium.SimpleHandler):
    """Pass 1: course outlines. Pass 2 (with `near`): features and street features on and around the courses."""
    def __init__(self, members, near=None):
        super().__init__(); self.members = members; self.near = near
        self.courses = {}; self.features = {}; self.street = {}; self.member_geom = {}; self.nodes = []
    def node(self, n):
        if self.near is None or 'golf' not in n.tags: return
        t = dict(n.tags)
        if t.get('golf') in GOLF and n.location.valid(): self.nodes.append((n.id, t, n.location.lat, n.location.lon))
    def way(self, w):
        tags = w.tags
        member = w.id in self.members
        course = self.near is None and tags.get('leisure') == 'golf_course'
        wanted = self.near is not None and ('golf' in tags or 'building' in tags or 'highway' in tags or tags.get('natural') == 'water' or tags.get('amenity') == 'parking')
        if not (member or course or wanted): return
        try: geom = [(r7(n.lat), r7(n.lon)) for n in w.nodes if n.location.valid()]
        except osmium.InvalidLocationError: return
        if len(geom) < 2: return
        if member: self.member_geom[w.id] = geom
        t = dict(tags)
        if course: self.courses[w.id] = (t, geom)
        elif wanted and (is_feature(t) or is_street(t)):
            la = [p[0] for p in geom]; lo = [p[1] for p in geom]
            if self.near(min(lo), min(la), max(lo), max(la)): (self.features if is_feature(t) else self.street)[w.id] = (t, geom)


def polygon(rings):
    lines = [LineString([(lo, la) for la, lo in g]) for g in rings if len(g) >= 2]
    try:
        # Repair each badly drawn outline the faithful way (make_valid); keep only its area, not stray lines.
        polys = []
        # Split the lines where they cross first, so a self-crossing or overlapping outline still closes into areas.
        for p in polygonize(unary_union(lines)):
            if p.area <= 0: continue
            fixed = p if p.is_valid else make_valid(p)
            area = fixed if fixed.geom_type in ('Polygon', 'MultiPolygon') else unary_union([g for g in getattr(fixed, 'geoms', []) if g.area > 0])
            if not area.is_empty and area.area > 0: polys.append(area)
        return unary_union(polys) if polys else None
    except Exception:
        # One badly drawn outline must not stop a whole state: fall back to the area its lines span.
        try:
            hull = MultiLineString(lines).convex_hull
            return hull if hull.area > 0 else None
        except Exception:
            return None


def way_el(i, t, g): return {'type': 'way', 'id': i, 'tags': t, 'geometry': [{'lat': la, 'lon': lo} for la, lo in g]}
def rel_el(i, t, mem, geoms):
    return {'type': 'relation', 'id': i, 'tags': t, 'members': [{'type': 'way', 'ref': ref, 'role': role, 'geometry': [{'lat': la, 'lon': lo} for la, lo in geoms[ref]]} for ref, role in mem if ref in geoms]}


def build(pbf, out_path, state=None):
    rel = Relations(); rel.apply_file(pbf)
    p1 = Ways(rel.members); p1.apply_file(pbf, locations=True, idx='flex_mem')
    courses = []  # (kind, id, tags, element, shape)
    for i, (t, g) in p1.courses.items():
        if len(g) >= 4 and g[0] == g[-1]:
            shape = Polygon([(lo, la) for la, lo in g])
            if not shape.is_valid: shape = shape.buffer(0)
            if not shape.is_empty: courses.append(('way', i, t, way_el(i, t, g), shape))
    for i, (t, mem) in rel.courses.items():
        shape = polygon([p1.member_geom[ref] for ref, role in mem if role != 'inner' and ref in p1.member_geom])
        if shape is not None and not shape.is_empty: courses.append(('relation', i, t, rel_el(i, t, mem, p1.member_geom), shape))
    if not courses:
        gzip.open(out_path, 'wt').close(); return 0
    # Street features are kept out to STREET_MARGIN_M around each course.
    def margin(shape):
        c = shape.centroid; dy = STREET_MARGIN_M / 111_320; dx = dy / max(0.2, math.cos(math.radians(c.y)))
        b = shape.bounds; return Polygon([(b[0] - dx, b[1] - dy), (b[2] + dx, b[1] - dy), (b[2] + dx, b[3] + dy), (b[0] - dx, b[3] + dy)])
    boxes = [margin(c[4]) for c in courses]
    tree = STRtree(boxes)
    def near(w, s, e, n): return len(tree.query(Polygon([(w, s), (e, s), (e, n), (w, n)]))) > 0
    p2 = Ways(rel.members, near); p2.apply_file(pbf, locations=True, idx='flex_mem')
    geoms = {**p1.member_geom, **p2.member_geom}

    feats = [[] for _ in courses]; street = [[] for _ in courses]
    def place(shape, el, into, by_box):
        for k in tree.query(shape):
            if by_box or courses[k][4].intersects(shape): into[k].append(el)
    for i, t, la, lo in p2.nodes: place(Point(lo, la), {'type': 'node', 'id': i, 'lat': r7(la), 'lon': r7(lo), 'tags': t}, feats, False)
    for i, (t, g) in p2.features.items(): place(LineString([(lo, la) for la, lo in g]), way_el(i, t, g), feats, False)
    for i, (t, mem) in rel.features.items():
        rings = [geoms[ref] for ref, _ in mem if ref in geoms]
        if rings: place(unary_union([LineString([(lo, la) for la, lo in g]) for g in rings]), rel_el(i, t, mem, geoms), feats, False)
    # Street features only say what is there (a building, a road, a car park): their other tags aren't kept.
    for i, (t, g) in p2.street.items():
        place(LineString([(lo, la) for la, lo in g]), way_el(i, {k: t[k] for k in STREET_TAGS if k in t}, [(round(la, 6), round(lo, 6)) for la, lo in g]), street, True)

    with gzip.open(out_path, 'wt', encoding='utf-8') as out:
        for k, (kind, i, t, el, shape) in enumerate(courses):
            c = shape.representative_point() if not shape.contains(shape.centroid) else shape.centroid
            b = shape.bounds
            out.write(json.dumps({
                'kind': kind, 'id': i, 'name': t.get('name'), 'state': state, 'lat': r7(c.y), 'lng': r7(c.x),
                'south': r7(b[1]), 'west': r7(b[0]), 'north': r7(b[3]), 'east': r7(b[2]),
                'holes': sum(1 for f in feats[k] if f.get('tags', {}).get('golf') == 'hole'),
                'course': el, 'features': feats[k], 'street': street[k],
            }, separators=(',', ':'), ensure_ascii=False) + '\n')
    return len(courses)


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    state = sys.argv[sys.argv.index('--state') + 1] if '--state' in sys.argv else None
    print(f'{build(args[0], args[1], state)} courses')
