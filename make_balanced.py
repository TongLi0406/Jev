"""Build a class-balanced training JSONL from collected split records by resampling.

Usage: python make_balanced.py --out-dir data/drive_sft_v2
Writes train_bal.jsonl (JevAny format, media in frames/).
"""
import argparse
import json
import os
import random
from collections import Counter, defaultdict

from md_common import INSTRUCTION, OPTIONS


def jevany_record(frame_rel, state_text, label):
    return {
        "state": INSTRUCTION + "\n车辆状态：" + state_text,
        "media": [{"type": "image", "uri": frame_rel}],
        "questions": {
            "action": {
                "type": "choice",
                "instructions": "此刻最合适的操作是？",
                "criteria": {k: d for k, d, _, _ in OPTIONS},
                "label": label,
            }
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data/drive_sft_v3")
    ap.add_argument("--records", default="records_train.jsonl", help="comma-separated record files under out-dir")
    ap.add_argument("--out-name", default="train_bal.jsonl")
    ap.add_argument("--caps", default="keep_lane:500,accelerate:400,brake:400,coast:300,nudge:220,change:160")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--fix-low-speed-change", action="store_true",
        help="relabel crawl-speed dodge labels (change/nudge under 8 km/h) to brake for label consistency",
    )
    args = ap.parse_args()
    rng = random.Random(args.seed)

    records = []
    for rec_file in args.records.split(","):
        with open(os.path.join(args.out_dir, rec_file.strip()), encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
    if args.fix_low_speed_change:
        fixed = 0
        for r in records:
            if (r["label"].startswith(("change", "nudge"))
                    and float(r["state"].get("speed_kmh", 99.0)) < 8.0):
                r["label"] = "brake"
                fixed += 1
        print("relabeled crawl-speed lane-change/nudge records to brake:", fixed)

    groups = defaultdict(list)
    for r in records:
        lab = r["label"]
        if lab in ("keep_lane", "accelerate", "brake", "coast"):
            g = lab
        elif lab.startswith("nudge"):
            g = "nudge"
        else:
            g = "change"
        groups[g].append(r)

    caps = {}
    for item in args.caps.split(","):
        k, v = item.split(":")
        caps[k] = int(v)

    out = []
    for g, cap in caps.items():
        pool = groups.get(g, [])
        if not pool:
            print(f"group {g}: no records, skipped")
            continue
        if len(pool) >= cap:
            chosen = rng.sample(pool, cap)
        else:
            chosen = [rng.choice(pool) for _ in range(cap)]
        out.extend(chosen)
    rng.shuffle(out)

    path = os.path.join(args.out_dir, args.out_name)
    with open(path, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(jevany_record(r["frame"], r["state_text"], r["label"]), ensure_ascii=False) + "\n")
    print("raw label dist:", dict(Counter(r["label"] for r in records)))
    print("balanced train records:", len(out), dict(Counter(r["label"] for r in out)))
    print("wrote", path)


if __name__ == "__main__":
    main()
