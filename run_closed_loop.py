"""Closed-loop driving evaluation: rule expert or Jev policy decides options in MetaDrive."""
import argparse
import json
import os
import time
from collections import Counter

import numpy as np

# Import torch-backed jev_local before Panda3D/MetaDrive: loading ROCm DLLs after Panda3D fails on Windows.
from jev_local import build_request, load_model
from driver import LaneDriver
from expert_policy import expert_choose
from md_common import HOLD_STEPS, OPTIONS, extract_state, frame_from_obs, make_env, state_to_text

OPTION_PAIRS = [(k, d) for k, d, _, _ in OPTIONS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=["expert", "jev"], required=True)
    ap.add_argument("--checkpoint", default=r"d:\models\jev-drive\models\JevAny-Qwen3.5-4B-LoRA")
    ap.add_argument("--seeds", default="200,201,202,203")
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--traffic", type=float, default=0.3)
    ap.add_argument("--out", default="results/closed_loop.jsonl")
    args = ap.parse_args()

    model = None
    if args.policy == "jev":
        model = load_model(adapter=args.checkpoint)
        print("model loaded", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    summary = []
    rows = []
    for seed in [int(s) for s in args.seeds.split(",")]:
        env = make_env(seed=seed, traffic=args.traffic, with_idm=False)
        obs, _ = env.reset()
        drv = LaneDriver(env)
        p0 = np.asarray(env.vehicle.position, dtype=float).copy()
        choices = Counter()
        done = False
        info = {}
        step = 0
        lat = []
        try:
            while step < args.max_steps:
                st = extract_state(env, drv)
                text = state_to_text(st)
                if args.policy == "expert":
                    choice, diag = expert_choose(env, st)
                    conf = None
                    probs = None
                else:
                    frame = frame_from_obs(obs)
                    tmp_path = os.path.join(os.path.dirname(os.path.abspath(args.out)), "_frame_tmp.jpg")
                    from PIL import Image
                    Image.fromarray(frame).save(tmp_path, quality=92)
                    req = build_request(text, tmp_path, OPTION_PAIRS)
                    t = time.time()
                    res = model(req)
                    ans = res["answers"]["action"]
                    choice = ans["choice"]
                    conf = ans["confidence"]
                    probs = ans["probabilities"]
                    lat.append((time.time() - t) * 1000)
                    diag = {"reason": "jev"}
                choices[choice] += 1
                rows.append({
                    "seed": seed, "step": step, "choice": choice, "conf": conf,
                    "state_text": text, "diag": diag,
                })
                obs, terminated, truncated, info = drv.step_option(choice)
                step += HOLD_STEPS
                if terminated or truncated:
                    done = True
                    break
            dist = float(np.linalg.norm(np.asarray(env.vehicle.position) - p0))
            rec = {
                "seed": seed, "policy": args.policy, "checkpoint": args.checkpoint if args.policy == "jev" else None,
                "decisions": sum(choices.values()), "steps": step, "done": done,
                "dist_m": round(dist, 1), "info": {k: info.get(k) for k in ("crash", "out_of_road", "arrive_dest")},
                "choices": dict(choices),
                "latency_ms_median": round(float(np.median(lat)), 1) if lat else None,
            }
            summary.append(rec)
            print(json.dumps(rec, ensure_ascii=False), flush=True)
        finally:
            env.close()
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(args.out + ".summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
