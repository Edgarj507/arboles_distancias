#!/usr/bin/env python3
"""Sends build_course_copy.py's output to our osm-ingest function, in small gzipped batches.

Runs inside GitHub Actions: it asks GitHub for the run's own signed identity token (no stored password) and the function
accepts only our course-copy workflow on main.

  python3 upload_course_copy.py <out.ndjson.gz> <https://<project>.supabase.co/functions/v1/osm-ingest>
"""
import gzip, json, os, sys, time, urllib.request

AUDIENCE = 'exclusive-golf-osm-ingest'
BATCH_BYTES, BATCH_ROWS = 6_000_000, 40


def identity_token():
    url = f"{os.environ['ACTIONS_ID_TOKEN_REQUEST_URL']}&audience={AUDIENCE}"
    req = urllib.request.Request(url, headers={'Authorization': f"Bearer {os.environ['ACTIONS_ID_TOKEN_REQUEST_TOKEN']}"})
    return json.load(urllib.request.urlopen(req, timeout=30))['value']


def send(endpoint, lines):
    body = gzip.compress(''.join(lines).encode('utf-8'))
    for attempt in range(5):
        try:
            req = urllib.request.Request(endpoint, data=body, method='POST', headers={'Authorization': f'Bearer {identity_token()}', 'Content-Type': 'application/x-ndjson'})
            return json.load(urllib.request.urlopen(req, timeout=180))
        except Exception as e:  # noqa: BLE001 - retried, then reported
            if attempt == 4: raise
            print(f'retrying after: {str(e)[:120]}', flush=True); time.sleep(5 * (attempt + 1))


def main(path, endpoint):
    stored = skipped = 0; batch = []; size = 0
    def flush():
        nonlocal stored, skipped, batch, size
        if not batch: return
        r = send(endpoint, batch); stored += r.get('stored', 0); skipped += r.get('skipped', 0); batch = []; size = 0
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        for line in f:
            if size + len(line) > BATCH_BYTES or len(batch) >= BATCH_ROWS: flush()
            batch.append(line); size += len(line)
    flush()
    print(f'stored {stored}, skipped {skipped}')
    if skipped > max(5, stored // 20): sys.exit('too many courses were refused')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
