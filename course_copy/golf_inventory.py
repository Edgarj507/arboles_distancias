"""Inventory public OSM golf identities independently of the map builder."""
import argparse
import gzip
import json
import osmium


class GolfInventory(osmium.SimpleHandler):
    def __init__(self, output):
        super().__init__()
        self.output = output

    def record(self, kind, obj):
        tags = obj.tags
        if tags.get("leisure") != "golf_course" or tags.get("sport") == "disc_golf":
            return
        row = {"kind": kind, "osm_id": obj.id, "name": tags.get("name")}
        if kind == "node" and obj.location.valid():
            row.update(lat=obj.location.lat, lng=obj.location.lon)
        self.output.write(json.dumps(row, ensure_ascii=False) + "\n")

    def node(self, obj):
        self.record("node", obj)

    def way(self, obj):
        self.record("way", obj)

    def relation(self, obj):
        self.record("relation", obj)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("extract")
    parser.add_argument("output")
    args = parser.parse_args()
    with gzip.open(args.output, "wt", encoding="utf-8") as output:
        GolfInventory(output).apply_file(args.extract)
