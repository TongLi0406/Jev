"""Fetch real drivable road geometry around Anting (Jiading, Shanghai) from OSM Overpass.

Usage:
    python fetch_osm.py [--out data/osm/anting.json]

Uses Overpass POST + explicit User-Agent (GET without UA is rejected with 406).
Data (c) OpenStreetMap contributors, ODbL.
"""
import argparse
import json
import os
import time
import urllib.parse
import urllib.request

# Central Anting / Jiading bbox (south, west, north, east)
BBOX = (31.265, 121.125, 31.325, 121.205)
HIGHWAY_RE = "motorway|trunk|primary|secondary|tertiary|unclassified|residential"
DEFAULT_OUT = "data/osm/anting.json"
ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
]


def query_overpass(bbox, timeout=120):
    s, w, n, e = bbox
    q = (
        f"[out:json][timeout:{timeout}];"
        f'way["highway"~"{HIGHWAY_RE}"]({s},{w},{n},{e});'
        "out body geom;"
    )
    body = urllib.parse.urlencode({"data": q}).encode("utf-8")
    last_err = None
    for url in ENDPOINTS:
        for attempt in range(2):
            try:
                req = urllib.request.Request(
                    url,
                    data=body,
                    headers={
                        "User-Agent": "jev-drive-research/1.0 (OSM data for local simulation experiment)",
                        "Content-Type": "application/x-www-form-urlencoded",
                    },
                )
                with urllib.request.urlopen(req, timeout=timeout + 30) as r:
                    raw = r.read().decode("utf-8")
                return json.loads(raw), url
            except Exception as ex:  # noqa: BLE001
                last_err = ex
                time.sleep(2)
    raise RuntimeError(f"Overpass failed: {last_err}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    t0 = time.time()
    data, url = query_overpass(BBOX)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    ways = data.get("elements", [])
    names = sorted({w.get("tags", {}).get("name", "") for w in ways if w.get("tags", {}).get("name")})
    print(
        f"fetched {len(ways)} ways from {url} in {time.time()-t0:.1f}s -> {args.out} "
        f"({os.path.getsize(args.out)/1e6:.1f} MB)"
    )
    print("named roads sample:", " ".join(names[:25]))


if __name__ == "__main__":
    main()
