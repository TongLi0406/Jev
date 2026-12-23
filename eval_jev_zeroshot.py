"""Run zero-shot JevAny 4B on collected MetaDrive frames and save decisions."""
import argparse
import json
import os
import time
from collections import Counter

from jev_local import build_request, load_model
from md_common import OPTIONS

OPTION_PAIRS = [(k, d) for k, d, _, _ in OPTIONS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/zeroshot_v0")
    ap.add_argument("--out", default="results/zeroshot_v0.jsonl")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    with open(os.path.join(args.data, "samples.jsonl"), encoding="utf-8") as f:
        samples = [json.loads(line) for line in f if line.strip()]
    if args.limit:
        samples = samples[: args.limit]

    model = load_model()
    print("model loaded, samples:", len(samples), flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    latencies = []
    choices = Counter()
    with open(args.out, "w", encoding="utf-8") as out:
        for i, s in enumerate(samples):
            req = build_request(s["state_text"], s["frame"], OPTION_PAIRS)
            t = time.time()
            try:
                res = model(req)
                ans = res["answers"]["action"]
                rec = {
                    "id": s["id"],
                    "seed": s["seed"],
                    "step": s["step"],
                    "state_text": s["state_text"],
                    "choice": ans["choice"],
                    "confidence": ans["confidence"],
                    "probabilities": ans["probabilities"],
                    "latency_ms": res.get("latency_ms"),
                    "wall_s": round(time.time() - t, 3),
                }
                choices[ans["choice"]] += 1
                if i > 0:
                    latencies.append(res.get("latency_ms") or (time.time() - t) * 1000)
            except Exception as e:  # noqa: BLE001
                rec = {"id": s["id"], "error": repr(e)}
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            if (i + 1) % 10 == 0 or i == 0:
                msg = f"{i+1}/{len(samples)} {rec.get('choice', rec.get('error'))} {rec.get('latency_ms')}"
                print(msg, flush=True)

    print("choice distribution:", dict(choices))
    if latencies:
        lat_sorted = sorted(latencies)
        n = len(lat_sorted)
        print(
            f"latency ms: median={lat_sorted[n//2]:.0f} p90={lat_sorted[int(n*0.9)]:.0f} "
            f"mean={sum(lat_sorted)/n:.0f} max={lat_sorted[-1]:.0f} over {n} calls"
        )
    print("saved", args.out)


if __name__ == "__main__":
    main()
