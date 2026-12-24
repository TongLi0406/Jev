"""Build a real road route from OSM data around Anting and summarize its turns.

Usage:
    python osm_route.py --osm data/osm/anting.json \
        --waypoints "31.2875,121.150;31.2865,121.160;..." --out data/osm/anting_route.json

The route is the shortest-path chain through the given waypoints on the OSM
drivable-way graph (undirected, length weighted). Output includes the polyline,
length per leg and detected significant turns.
"""
import argparse
import heapq
import json
import math
from collections import defaultdict

R = 6371000.0


def hav(a, b):
    p1, p2 = math.radians(a[0]), math.radians(b[0])
    dp = p2 - p1
    dl = math.radians(b[1] - a[1])
    x = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(math.sqrt(x))


def load_graph(osm_path, exclude_highway=("motorway", "motorway_link")):
    data = json.load(open(osm_path, encoding="utf-8"))
    coords = {}
    adj = defaultdict(list)
    way_names = defaultdict(set)
    for w in data.get("elements", []):
        if w.get("type") != "way":
            continue
        tags = w.get("tags", {})
        hw = tags.get("highway")
        if not hw or hw in exclude_highway:
            continue
        if tags.get("access") in ("no", "private"):
            continue
        nodes = w.get("nodes") or []
        geom = w.get("geometry") or []
        if len(nodes) != len(geom):
            continue
        for nid, g in zip(nodes, geom):
            coords[nid] = (g["lat"], g["lon"])
        name = tags.get("name", "")
        for i in range(len(nodes) - 1):
            a, b = nodes[i], nodes[i + 1]
            if a == b:
                continue
            d = hav(coords[a], coords[b])
            adj[a].append((b, d))
            adj[b].append((a, d))
            way_names[a].add(name)
            way_names[b].add(name)
    return coords, adj, way_names


def nearest_node(coords, pt):
    best, bd = None, 1e18
    for nid, c in coords.items():
        d = hav(c, pt)
        if d < bd:
            best, bd = nid, d
    return best, bd


def dijkstra(adj, src, dst):
    dist = {src: 0.0}
    prev = {}
    pq = [(0.0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist.get(u, 1e18):
            continue
        if u == dst:
            break
        for v, w in adj[u]:
            nd = d + w
            if nd < dist.get(v, 1e18):
                dist[v] = nd
                prev[v] = u
                heapq.heappush(pq, (nd, v))
    if dst not in dist:
        return None
    path = [dst]
    while path[-1] != src:
        path.append(prev[path[-1]])
    path.reverse()
    return path


def detect_turns(points, angle_thresh_deg=25.0, min_seg_m=12.0):
    """Detect turns on a decimated polyline (merge tiny segments)."""
    # decimate: keep point only if moved >= min_seg_m from last kept
    dec = [points[0]]
    for p in points[1:]:
        if hav(dec[-1], p) >= min_seg_m:
            dec.append(p)
    if dec[-1] != points[-1]:
        dec.append(points[-1])
    turns = []
    for i in range(1, len(dec) - 1):
        a, b, c = dec[i - 1], dec[i], dec[i + 1]
        # bearing vectors in local planar approx
        v1 = ((b[1] - a[1]) * math.cos(math.radians(b[0])), b[0] - a[0])
        v2 = ((c[1] - b[1]) * math.cos(math.radians(b[0])), c[0] - b[0])
        a1 = math.atan2(v1[1], v1[0])
        a2 = math.atan2(v2[1], v2[0])
        d = (a2 - a1 + math.pi) % (2 * math.pi) - math.pi
        if abs(math.degrees(d)) >= angle_thresh_deg:
            turns.append({"idx": i, "at": dec[i], "deg": round(math.degrees(d), 1), "dist_along_m": None})
    return dec, turns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--osm", default="data/osm/anting.json")
    ap.add_argument("--waypoints", required=True, help="lat,lon;lat,lon;...")
    ap.add_argument("--out", default="data/osm/anting_route.json")
    ap.add_argument("--exclude-motorway", action="store_true", default=True)
    args = ap.parse_args()

    coords, adj, way_names = load_graph(args.osm)
    wps = [tuple(float(x) for x in p.split(",")) for p in args.waypoints.split(";") if p.strip()]
    snapped = []
    for p in wps:
        nid, d = nearest_node(coords, p)
        snapped.append((nid, d))
        print(f"waypoint {p} -> node {nid} snap={d:.0f}m")
    path = []
    legs = []
    for i in range(len(snapped) - 1):
        seg = dijkstra(adj, snapped[i][0], snapped[i + 1][0])
        if seg is None:
            raise SystemExit(f"no route leg {i}->{i+1}")
        if path and seg[0] == path[-1]:
            seg = seg[1:]
        legs.append(seg)
        path.extend(seg)
    pts = [coords[n] for n in path]
    total = sum(hav(pts[i], pts[i + 1]) for i in range(len(pts) - 1))
    dec, turns = detect_turns(pts)
    # annotate distance along for turns
    cum = 0.0
    j = 0
    for i in range(1, len(dec)):
        pass
    # simple dist along using nearest match of turn point in dec
    d_along = [0.0]
    for i in range(1, len(dec)):
        d_along.append(d_along[-1] + hav(dec[i - 1], dec[i]))
    for t in turns:
        t["dist_along_m"] = round(d_along[t["idx"]], 1)
    names = []
    for n in path:
        for nm in sorted(way_names.get(n, [])):
            if nm and (not names or names[-1] != nm):
                names.append(nm)
    summary = {
        "waypoints": wps,
        "total_m": round(total, 1),
        "n_nodes": len(path),
        "n_turns": len(turns),
        "n_left": sum(1 for t in turns if t["deg"] > 0),
        "n_right": sum(1 for t in turns if t["deg"] < 0),
        "road_names_sequence": names[:120],
        "turns": turns[:200],
        "points": [[round(p[0], 6), round(p[1], 6)] for p in pts],
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False)
    print(f"route total={total/1000:.2f}km nodes={len(path)} turns={len(turns)} "
          f"(L={summary['n_left']} R={summary['n_right']}) legacy={len(names)} -> {args.out}")
    print("turn degs:", [t["deg"] for t in turns[:40]])
    print("road names sample:", names[:20])


if __name__ == "__main__":
    main()
