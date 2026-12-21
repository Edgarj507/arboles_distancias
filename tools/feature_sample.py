"""Counts greens, tees and fairways drawn in OpenStreetMap inside a sample of golf courses (one query at a time).

  python3 feature_sample.py <ids file: w123,r456,...> <out.ndjson>
"""
import sys, json, time, urllib.request, urllib.parse
ids = open(sys.argv[1]).read().strip().split(',')
out = open(sys.argv[2], 'a')
ep = 'https://overpass-api.de/api/interpreter'
for i, cid in enumerate(ids):
    kind = 'way' if cid[0] == 'w' else 'rel'
    q = f'[out:json][timeout:60];{kind}({cid[1:]});map_to_area->.a;nwr(area.a)[golf~"^(green|tee|fairway|hole|pin)$"];out tags;'
    for attempt in range(3):
        try:
            req = urllib.request.Request(ep, data=urllib.parse.urlencode({'data': q}).encode(), headers={'User-Agent': 'course-coverage-sample/1.0 (one query at a time)'})
            d = json.load(urllib.request.urlopen(req, timeout=90))
            c = {}
            for e in d.get('elements', []):
                g = e.get('tags', {}).get('golf'); c[g] = c.get(g, 0) + 1
            out.write(json.dumps({'id': cid, **c}) + '\n'); out.flush(); break
        except Exception as ex:
            time.sleep(10 * (attempt + 1))
    else:
        out.write(json.dumps({'id': cid, 'error': True}) + '\n'); out.flush()
    time.sleep(2)

import collections
rows = [json.loads(l) for l in open(sys.argv[2])]
ok = [r for r in rows if not r.get('error')]
b = collections.Counter()
for r in ok:
    G, T, F = r.get('green', 0), r.get('tee', 0), r.get('fairway', 0)
    b['9+ greens and 9+ tees' if G >= 9 and T >= 9 else '9+ greens only' if G >= 9 else '1-8 greens' if G else 'fairways only' if F else 'nothing drawn'] += 1
print(f'answered {len(ok)} of {len(rows)}')
for k, v in b.most_common(): print(f'{k}: {v} ({100 * v / max(1, len(ok)):.0f}%)')
