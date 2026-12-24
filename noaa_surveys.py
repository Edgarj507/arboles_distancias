"""Lists NOAA's public lidar surveys for tree_heights.py: python noaa_surveys.py > noaa_surveys.geojson

NOAA's Digital Coast keeps its own Entwine Point Tiles (s3://noaa-nos-coastal-lidar-pds), with surveys the USGS copy lacks. Kept here:
heights in metres above NAVD88, in a projection with a plain EPSG number. Outlines are simplified; the scanner reads the real points.
"""
import json, re, sys, time
from concurrent.futures import ThreadPoolExecutor

import requests
from shapely.geometry import mapping, shape

BUCKET = 'https://noaa-nos-coastal-lidar-pds.s3.amazonaws.com/'


def get(path):
    for i in range(4):
        try:
            r = requests.get(BUCKET + path, timeout=30)
            return r if r.ok else None
        except requests.RequestException:
            time.sleep(1 + i)
    return None


def survey(path):
    number = path.split('/')[2]
    ept, stac = get(path + 'ept.json'), get(f'entwine/stac/DigitalCoast_mission_{number}.json')
    if not ept or not stac:
        return None
    ept, stac = ept.json(), stac.json()
    srs, p = ept.get('srs') or {}, stac['properties']
    if srs.get('vertical') != '5703' or not str(srs.get('horizontal', '')).isdigit() or ept.get('dataType') != 'laszip':
        return None
    when = [str(p.get(k) or '')[:4] for k in ('end_datetime', 'datetime', 'start_datetime')]
    year = next((w for w in when if re.fullmatch(r'(19|20)\d\d', w)), None)
    area = shape(stac['geometry']).simplify(0.002).buffer(0)
    if area.is_empty or not year:
        return None
    return {'type': 'Feature', 'geometry': json.loads(json.dumps(mapping(area)), parse_float=lambda v: round(float(v), 3)),
            'properties': {'name': f'NOAA_{number}_{year}', 'path': path, 'epsg': int(srs['horizontal'])}}


if __name__ == '__main__':
    paths = []
    for geoid in ('geoid18', 'geoid12b'):
        paths += re.findall(r'<Prefix>(entwine/\w+/\d+/)<', get(f'?list-type=2&prefix=entwine/{geoid}/&delimiter=/').text)
    with ThreadPoolExecutor(32) as pool:
        found = [f for f in pool.map(survey, paths) if f]
    print(f'{len(found)} of {len(paths)} surveys', file=sys.stderr)
    print('{"type":"FeatureCollection","features":[\n' + ',\n'.join(json.dumps(f, separators=(',', ':')) for f in found) + '\n]}')
