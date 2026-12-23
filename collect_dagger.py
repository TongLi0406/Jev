"""DAgger-style collection: run a Jev checkpoint closed-loop and let the expert label the
visited states (corrections), so the next round fixes the states the model actually reaches.

Writes frames into <out>/frames and <out>/records_<tag>.jsonl + <out>/<tag>.jsonl.
"""
import argparse
import json
import os
import time
from collections import Counter

import numpy as np
from PIL import Image

# Import torch-backed jev_local before Panda3D/MetaDrive on Windows.
from jev_local import build_request, load_model
from collect_labeled import jevany_record
from driver import LaneDriver
from expert_policy import expert_choose
from md_common import HOLD_STEPS, OPTIONS, extract_state, frame_from_obs, make_env, state_to_text

OPTION_PAIRS = [(k, d) for k, d, _, _ in OPTIONS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="runs/drive_sft_v3")
    ap.add_argument("--seeds", default="200-211")
    ap.add_argument("--traffic", default="0.3,0.5")
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--out", default="data/drive_sft_v3")
    ap.add_argument("--tag", default="dagger_r1")
    ap.add_argument("--img-quality", type=int, default=90)
    args = ap.parse_args()

    seeds = []
    for part in str(args.seeds).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-")
            seeds.extend(range(int(lo), int(hi) + 1))
        else:
            seeds.append(int(part))
    traffic_levels = [float(t) for t in str(args.traffic).split(",") if t.strip()]

    os.makedirs(os.path.join(args.out, "frames"), exist_ok=True)
    model = load_model(adapter=args.checkpoint)
    print("model loaded", flush=True)

    records = []
    jev_records = []
    outcomes = []
    label_counter = Counter()
    agree = total = 0
    t0 = time.time()
    for traffic in traffic_levels:
        for seed in seeds:
            env = make_env(seed=seed, traffic=traffic, with_idm=False)
            obs, _ = env.reset()
            drv = LaneDriver(env)
            p0 = np.asarray(env.vehicle.position, dtype=float).copy()
            step = 0
            done = False
            info = {}
            n = 0
            try:
                while step < args.max_steps:
                    st = extract_state(env, drv)
                    state_text = state_to_text(st)
                    frame = frame_from_obs(obs)
                    sid = f"{args.tag}_s{seed}_v{int(round(traffic * 10))}_t{step:04d}"
                    fpath = os.path.join(args.out, "frames", sid + ".jpg")
                    Image.fromarray(frame).save(fpath, quality=args.img_quality)
                    frame_rel = f"frames/{sid}.jpg"
                    req = build_request(state_text, fpath, OPTION_PAIRS)
                    res = model(req)
                    ans = res["answers"]["action"]
                    model_choice = ans["choice"]
                    exp_choice, exp_diag = expert_choose(env, st)
                    rec = {
                        "id": sid, "split": "train", "source": args.tag, "seed": seed, "traffic": traffic,
                        "step": step, "sim_time_s": round(step * 0.1, 1), "frame": frame_rel,
                        "state": st, "state_text": state_text, "label": exp_choice,
                        "model_choice": model_choice, "model_conf": round(float(ans["confidence"]), 3),
                        "diag": exp_diag,
                    }
                    records.append(rec)
                    jev_records.append(jevany_record(frame_rel, state_text, exp_choice))
                    label_counter[exp_choice] += 1
                    total += 1
                    agree += int(model_choice == exp_choice)
                    n += 1
                    obs, terminated, truncated, info = drv.step_option(model_choice)
                    step += HOLD_STEPS
                    if terminated or truncated:
                        done = True
                        break
                dist = float(np.linalg.norm(np.asarray(env.vehicle.position) - p0))
                outcome = {
                    "seed": seed, "traffic": traffic, "decisions": n, "dist_m": round(dist, 1), "done": done,
                    "crash": bool(info.get("crash")), "out_of_road": bool(info.get("out_of_road")),
                }
                outcomes.append(outcome)
                print(
                    f"[{args.tag}] seed {seed} traffic {traffic}: decisions={n} dist={dist:.1f}m done={done} "
                    f"crash={info.get('crash')} out_of_road={info.get('out_of_road')}",
                    flush=True,
                )
            finally:
                env.close()

    with open(os.path.join(args.out, f"records_{args.tag}.jsonl"), "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(args.out, f"{args.tag}.jsonl"), "w", encoding="utf-8") as f:
        for r in jev_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats = {
        "tag": args.tag, "checkpoint": args.checkpoint, "n": len(records),
        "labels": dict(label_counter), "model_agreement": round(agree / max(total, 1), 3),
        "outcomes": outcomes, "elapsed_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(args.out, f"{args.tag}_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print("STATS", json.dumps({k: v for k, v in stats.items() if k != "outcomes"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
