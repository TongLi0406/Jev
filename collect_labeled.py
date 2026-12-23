"""Collect expert-labeled driving decisions from MetaDrive in JevAny training format.

Outputs:
  <out>/frames/<id>.jpg
  <out>/records_{split}.jsonl   full metadata (diagnostics, sim outcome)
  <out>/train.jsonl / val.jsonl JevAny SFT data with media URIs relative to <out>
"""
import argparse
import json
import os
import time
from collections import Counter

import numpy as np
from PIL import Image

from driver import LaneDriver
from expert_policy import expert_choose
from md_common import HOLD_STEPS, INSTRUCTION, OPTIONS, extract_state, frame_from_obs, make_env, state_to_text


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


def collect_split(out_dir, split, seeds, max_steps, traffic_levels, img_quality=90):
    frames_dir = os.path.join(out_dir, "frames")
    os.makedirs(frames_dir, exist_ok=True)
    records = []
    jev_records = []
    label_counter = Counter()
    outcomes = []
    for traffic in traffic_levels:
        for seed in seeds:
            env = make_env(seed=seed, traffic=traffic, with_idm=False)
            obs, _ = env.reset()
            driver = LaneDriver(env)
            p0 = np.asarray(env.vehicle.position, dtype=float).copy()
            n = 0
            done = False
            info = {}
            try:
                step = 0
                while step < max_steps:
                    st = extract_state(env, driver)
                    state_text = state_to_text(st)
                    choice, diag = expert_choose(env, st)
                    frame = frame_from_obs(obs) if obs is not None and "image" in obs else None
                    if frame is None:
                        break
                    sid = f"{split}_s{seed}_v{int(round(traffic * 10))}_t{step:04d}"
                    fpath = os.path.join(frames_dir, sid + ".jpg")
                    Image.fromarray(frame).save(fpath, quality=img_quality)
                    frame_rel = f"frames/{sid}.jpg"
                    rec = {
                        "id": sid,
                        "split": split,
                        "seed": seed,
                        "traffic": traffic,
                        "step": step,
                        "sim_time_s": round(step * 0.1, 1),
                        "frame": frame_rel,
                        "state": st,
                        "state_text": state_text,
                        "label": choice,
                        "diag": diag,
                    }
                    records.append(rec)
                    jev_records.append(jevany_record(frame_rel, state_text, choice))
                    label_counter[choice] += 1
                    n += 1
                    obs, terminated, truncated, info = driver.step_option(choice)
                    step += HOLD_STEPS
                    if terminated or truncated:
                        done = True
                        break
                dist = float(np.linalg.norm(np.asarray(env.vehicle.position) - p0))
                outcome = {
                    "seed": seed, "traffic": traffic, "decisions": n, "dist_m": round(dist, 1), "done": done,
                    "crash": bool(info.get("crash")), "out_of_road": bool(info.get("out_of_road")),
                    "last_action": choice,
                }
                outcomes.append(outcome)
                print(
                    f"[{split}] seed {seed} traffic {traffic}: decisions={n} dist={dist:.1f}m done={done} "
                    f"crash={info.get('crash')} out_of_road={info.get('out_of_road')} label={choice}",
                    flush=True,
                )
            finally:
                env.close()
    with open(os.path.join(out_dir, f"records_{split}.jsonl"), "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(out_dir, f"{split}.jsonl"), "w", encoding="utf-8") as f:
        for r in jev_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(records), label_counter, outcomes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-seeds", default="100-119")
    ap.add_argument("--val-seeds", default="140-145")
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--traffic", default="0.3,0.5")
    ap.add_argument("--out", default="data/drive_sft_v3")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    stats = {}

    def parse_seeds(spec):
        seeds = []
        for part in str(spec).split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                lo, hi = part.split("-")
                seeds.extend(range(int(lo), int(hi) + 1))
            else:
                seeds.append(int(part))
        return seeds

    traffic_levels = [float(t) for t in str(args.traffic).split(",") if t.strip()]
    for split, seed_str in (("val", args.val_seeds), ("train", args.train_seeds)):
        seeds = parse_seeds(seed_str)
        n, counter, outcomes = collect_split(args.out, split, seeds, args.max_steps, traffic_levels)
        stats[split] = {"n": n, "labels": dict(counter), "outcomes": outcomes}
        print(f"[{split}] total={n} labels={dict(counter)}", flush=True)
    with open(os.path.join(args.out, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print("elapsed", round(time.time() - t0, 1), "stats:", json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
