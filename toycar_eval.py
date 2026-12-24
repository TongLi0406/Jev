"""Run the toycar MuJoCo scenarios and store summaries/frames/traces.

Run with the system Python 3.14 (mujoco), NOT the .venv:
    C:\\Python314\\python.exe toycar_eval.py --scenes all --policy expert --tag expert_v1 --frames
"""
import argparse
import json
import os
import time

import toycar_env as T

OUT_DEFAULT = "results/toycar"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", default="all", help="comma separated scene names or 'all'")
    ap.add_argument("--policy", default="expert")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--frames", action="store_true")
    ap.add_argument("--record-every", type=int, default=2, help="save every Nth step when --frames")
    ap.add_argument("--max-time", type=float, default=None)
    ap.add_argument("--out", default=OUT_DEFAULT)
    args = ap.parse_args()

    names = list(T.SCENES) if args.scenes == "all" else [s.strip() for s in args.scenes.split(",")]
    tag = args.tag or f"{args.policy}_v1"
    os.makedirs(args.out, exist_ok=True)
    rows = []
    t0 = time.time()
    for sc in names:
        ep_tag = f"{tag}_{sc}"
        frames_dir = os.path.join(args.out, "_frames_" + ep_tag) if args.frames else None
        r = T.run_episode(
            sc, policy=args.policy, frames_dir=frames_dir, record_every=args.record_every,
            max_time=args.max_time,
        )
        trace = r.pop("trace", [])
        with open(os.path.join(args.out, ep_tag + ".jsonl"), "w", encoding="utf-8") as f:
            for row in trace:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        with open(os.path.join(args.out, ep_tag + ".json"), "w", encoding="utf-8") as f:
            json.dump(r, f, ensure_ascii=False, indent=2)
        rows.append(r)
        print(
            f"{sc:16s} {r['end_reason']:24s} safe={r['safe']} t={r['time_s']:6.2f}s "
            f"dist={r['dist_s_m']:5.2f}m maxlat={r['max_abs_lat_m']:.3f} "
            f"gap={r['min_obstacle_gap_m']} coll={r['collisions']} Imax={r['max_peak_current_A']}A "
            f"servo={r['max_servo_force_Nm']}Nm",
            flush=True,
        )
    summary = {
        "tag": tag, "policy": args.policy, "scenes": names,
        "n": len(rows), "safe": sum(1 for r in rows if r["safe"]),
        "total_sim_s": round(sum(r["time_s"] for r in rows), 1),
        "total_dist_m": round(sum(r["dist_s_m"] for r in rows), 2),
        "elapsed_s": round(time.time() - t0, 1),
        "rows": [{k: v for k, v in r.items()} for r in rows],
    }
    with open(os.path.join(args.out, tag + ".summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("SUMMARY", json.dumps({k: v for k, v in summary.items() if k != "rows"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
