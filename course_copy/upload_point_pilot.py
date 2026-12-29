"""Upload a small batch of named Minnesota OSM point-only listings."""
import gzip
import json
import sys
import urllib.request

from upload_course_copy import identity_token


def main(path, endpoint):
    points = []
    with gzip.open(path, "rt", encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if row["kind"] != "node" or not (row.get("name") or "").strip() or "lat" not in row:
                continue
            points.append(json.dumps(dict(row, state="minnesota")) + "\n")
            if len(points) == 40:
                break
    if not points:
        print("No named point-only courses in the pilot extract")
        return
    request = urllib.request.Request(endpoint, data=gzip.compress("".join(points).encode()), headers={
        "Authorization": "Bearer " + identity_token(),
        "Content-Type": "application/x-ndjson",
        "X-OSM-Import": "point-listings",
    }, method="POST")
    with urllib.request.urlopen(request, timeout=90) as response:
        result = json.load(response)
    print(json.dumps({"candidates":len(points), **result}))


if __name__ == "__main__":
    main(*sys.argv[1:])
