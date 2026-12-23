"""Evaluate a JevAny checkpoint on a labeled JSONL dataset with per-class metrics."""
import argparse
import json
import os
import time
from collections import Counter, defaultdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=r"d:\models\jev-drive\models\JevAny-Qwen3.5-4B-LoRA")
    ap.add_argument("--data", default="data/drive_sft_v1/val.jsonl")
    ap.add_argument("--out", default="results/eval_checkpoint.jsonl")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    from jev_local import load_model

    rows = []
    with open(args.data, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    if args.limit:
        rows = rows[: args.limit]

    model = load_model(adapter=args.checkpoint)
    base_dir = os.path.dirname(os.path.abspath(args.data))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    lat = []
    pred_counter = Counter()
    golden = Counter()
    per_class = defaultdict(lambda: [0, 0])  # label -> [correct, total]
    per_class_pred = defaultdict(Counter)
    correct = 0
    with open(args.out, "w", encoding="utf-8") as out:
        for i, row in enumerate(rows):
            req = {
                "state": row["state"],
                "media": [{"type": m["type"], "uri": os.path.join(base_dir, m["uri"])} for m in row["media"]],
                "questions": {
                    k: {kk: vv for kk, vv in q.items() if kk != "label"}
                    for k, q in row["questions"].items()
                },
            }
            t = time.time()
            res = model(req)
            ans = res["answers"]["action"]
            gold = row["questions"]["action"]["label"]
            pred = ans["choice"]
            pred_counter[pred] += 1
            golden[gold] += 1
            per_class[gold][1] += 1
            per_class_pred[gold][pred] += 1
            ok = pred == gold
            correct += int(ok)
            if ok:
                per_class[gold][0] += 1
            lat.append((time.time() - t) * 1000)
            out.write(json.dumps({
                "idx": i, "gold": gold, "pred": pred, "correct": ok,
                "confidence": ans["confidence"], "probs": ans["probabilities"],
            }, ensure_ascii=False) + "\n")
            if (i + 1) % 50 == 0:
                print(f"{i+1}/{len(rows)} acc={correct/(i+1):.3f}", flush=True)

    n = len(rows)
    print(f"n={n} accuracy={correct/n:.3f}")
    print("gold dist:", dict(golden))
    print("pred dist:", dict(pred_counter))
    print("per-class:")
    for k in sorted(per_class):
        c, t = per_class[k]
        top_preds = per_class_pred[k].most_common(3)
        print(f"  {k:12s} acc={c}/{t} ({c/t:.2f}) top_preds={top_preds}")
    lat_sorted = sorted(lat)
    if lat_sorted:
        print(f"latency ms median={lat_sorted[len(lat_sorted)//2]:.0f} p90={lat_sorted[int(len(lat_sorted)*0.9)]:.0f}")


if __name__ == "__main__":
    main()
