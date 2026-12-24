"""Convert a real OSM route (from osm_route.py) into an approximate MetaDrive block sequence.

Real turns (left/right at intersections) and straight distances are preserved in order:
each significant real turn becomes a Curve block ('C'), each ~block_m of straight becomes 'S'.
MetaDrive PG blocks are generic orthogonal pieces, so exact geometry/directions are approximate.

Usage:
    python osm_to_blocks.py --route data/osm/anting_route_loop.json \
        --prefix-m 1500 --out data/osm/blocks_smoke.json
"""
import argparse
import json


def pick_turns(turns, prefix_m, deg_min, deg_max, merge_m):
    kept = []
    for t in turns:
        d = t["dist_along_m"]
        if d > prefix_m:
            break
        deg = abs(t["deg"])
        if deg < deg_min or deg > deg_max:
            continue
        if kept and d - kept[-1]["dist_along_m"] < merge_m:
            if deg > abs(kept[-1]["deg"]):
                kept[-1] = t
            continue
        kept.append(t)
    return kept


def build_blocks(turns, prefix_m, block_m):
    s = []
    last = 0.0
    for t in turns:
        gap = t["dist_along_m"] - last
        n_s = max(1, int(round(gap / block_m)) - 1)
        s.append("S" * n_s + "C")
        last = t["dist_along_m"]
    tail = prefix_m - last
    s.append("S" * max(1, int(round(tail / block_m))))
    return "".join(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--route", default="data/osm/anting_route_loop.json")
    ap.add_argument("--prefix-m", type=float, default=1500.0)
    ap.add_argument("--deg-min", type=float, default=50.0)
    ap.add_argument("--deg-max", type=float, default=140.0)
    ap.add_argument("--merge-m", type=float, default=120.0)
    ap.add_argument("--min-spacing-m", type=float, default=0.0,
                    help="if >0 keep only turns at least this far apart (largest turn in each window)")
    ap.add_argument("--block-m", type=float, default=60.0)
    ap.add_argument("--out", default="data/osm/blocks.json")
    args = ap.parse_args()
    route = json.load(open(args.route, encoding="utf-8"))
    turns = pick_turns(route["turns"], args.prefix_m, args.deg_min, args.deg_max, args.merge_m)
    if args.min_spacing_m > 0 and turns:
        spaced = []
        for t in turns:
            if spaced and t["dist_along_m"] - spaced[-1]["dist_along_m"] < args.min_spacing_m:
                if abs(t["deg"]) > abs(spaced[-1]["deg"]):
                    spaced[-1] = t
            else:
                spaced.append(t)
        turns = spaced
    seq = build_blocks(turns, args.prefix_m, args.block_m)
    out = {
        "source": args.route,
        "source_total_m": route["total_m"],
        "prefix_m": args.prefix_m,
        "kept_turns": [{"dist_km": round(t["dist_along_m"] / 1000, 2), "deg": t["deg"]} for t in turns],
        "n_blocks": len(seq),
        "n_curve": seq.count("C"),
        "block_seq": seq,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"prefix={args.prefix_m/1000:.2f}km kept_turns={len(turns)} blocks={len(seq)} curves={seq.count('C')} -> {args.out}")
    print("seq[:80]:", seq[:80])


if __name__ == "__main__":
    main()
