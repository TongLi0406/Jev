"""Build the toy v3 DAgger dataset: v2 balanced subset + expert corrections on the
closed-loop failure frames of toy_v2 (offset obstacle -> nudge to the free side).

Runs with the system Python 3.14 (no mujoco needed, only json/shutil):
    C:\\Python314\\python.exe toycar_dagger.py --out data/toy_sft_v3
The source frames/traces come from `results/toycar/toy_v2_eval_*` (produced by toycar_jev.py).
"""
import argparse
import json
import os
import random
import shutil
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
SRC_DATA = os.path.join(HERE, "data", "toy_sft_v2")
RES = os.path.join(HERE, "results", "toycar")

# closed-loop failures of toy_v2 on offset obstacles: (trace jsonl, frames dir, corrective label)
DAGGER_EPISODES = [
    ("toy_v2_eval_obstacle_pass.jsonl", "_frames_toy_v2_eval_obstacle_pass", "nudge_left"),
    ("toy_v2_eval_ho_pass_off.jsonl", "_frames_toy_v2_eval_ho_pass_off", "nudge_left"),
]
GAP_MAX = 1.10
OLD_N = 800
DAGGER_N = 480


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "data", "toy_sft_v3"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = args.out
    frames_dir = os.path.join(out, "frames")
    os.makedirs(frames_dir, exist_ok=True)
    rng = random.Random(args.seed)

    with open(os.path.join(SRC_DATA, "train_bal.jsonl"), encoding="utf-8") as f:
        old_pool = [l for l in f if l.strip()]
    old_pick = rng.sample(old_pool, min(OLD_N, len(old_pool)))
    records = []
    for line in old_pick:
        rec = json.loads(line)
        uri = rec["media"][0]["uri"]
        src = os.path.join(SRC_DATA, uri)
        shutil.copyfile(src, os.path.join(frames_dir, os.path.basename(uri)))
        records.append(rec)

    dagger_pool = []
    for trace_name, frames_name, label in DAGGER_EPISODES:
        rows = [json.loads(l) for l in open(os.path.join(RES, trace_name), encoding="utf-8")]
        fdir = os.path.join(RES, frames_name)
        kept = 0
        for r in rows:
            gap = r.get("gap")
            if gap is None or gap > GAP_MAX:
                continue
            if abs(float(r.get("lat", 0.0))) > 0.06:
                continue
            dec = int(r["decision"])
            src = os.path.join(fdir, f"d{dec:05d}.png")
            if not os.path.exists(src):
                continue
            ep = frames_name.replace("_frames_toy_v2_eval_", "")
            new_base = f"dg_{ep}_{dec:05d}.png"
            dst = os.path.join(frames_dir, new_base)
            if not os.path.exists(dst):
                shutil.copyfile(src, dst)
            rec = {
                "state": "你正在驾驶一辆汽车。请根据前视路况图像和车辆状态，选择此刻最安全、最合适的操作。\n车辆状态："
                + r["state_text"],
                "media": [{"type": "image", "uri": f"frames/{new_base}"}],
                "questions": {
                    "action": {
                        "type": "choice",
                        "instructions": "此刻最合适的操作是？",
                        "criteria": {
                            "keep_lane": "保持当前车道，维持车速",
                            "accelerate": "保持当前车道，踩油门加速",
                            "coast": "保持当前车道，松开油门滑行减速",
                            "brake": "保持当前车道，踩刹车减速",
                            "nudge_left": "向左小幅转动方向盘，保持车速（轻微左偏）",
                            "nudge_right": "向右小幅转动方向盘，保持车速（轻微右偏）",
                        },
                        "label": label,
                    }
                },
            }
            dagger_pool.append(rec)
            kept += 1
        print(f"{trace_name}: kept {kept} corrective states (gap<={GAP_MAX}, |lat|<=0.06) -> {label}")

    if len(dagger_pool) < DAGGER_N:
        extra = [rng.choice(dagger_pool) for _ in range(DAGGER_N - len(dagger_pool))]
        dagger_pick = dagger_pool + extra
    else:
        dagger_pick = rng.sample(dagger_pool, DAGGER_N)
    records.extend(dagger_pick)
    rng.shuffle(records)
    with open(os.path.join(out, "train_bal.jsonl"), "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    stats = {
        "n": len(records),
        "old_n": len(old_pick),
        "dagger_unique": len(dagger_pool),
        "dagger_n": len(dagger_pick),
        "labels": dict(Counter(r["questions"]["action"]["label"] for r in records)),
        "steps_per_epoch": len(records) // 8,
    }
    with open(os.path.join(out, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
