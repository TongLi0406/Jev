"""Unified closed-loop evaluator for the iterative 0-collision loop.

Usage:
  python loop_eval.py --policy expert --scenario dev --tag expert_v3
  python loop_eval.py --policy jev --checkpoint runs/drive_sft_v3 --scenario dev --tag jev_v3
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
from driver import LaneDriver
from expert_policy import expert_choose, percieve
from md_common import HOLD_STEPS, OPTIONS, extract_state, frame_from_obs, make_env, state_to_text
from safety import apply_shield
from scenarios import resolve

OPTION_PAIRS = [(k, d) for k, d, _, _ in OPTIONS]
CRASH_KEYS = ("crash", "crash_vehicle", "crash_object", "crash_building", "crash_sidewalk", "out_of_road", "arrive_dest")


def _near_objects(env, k=5):
    objs = sorted(percieve(env), key=lambda o: abs(o["fwd"]) + abs(o["lat"]))[:k]
    return [
        {key: (round(o[key], 2) if isinstance(o[key], float) else o[key]) for key in ("type", "fwd", "lat", "speed")}
        for o in objs
    ]


def run_seed(policy, seed, traffic, max_steps, model=None, checkpoint=None, frames_dir=None, shield=False):
    env = make_env(seed=seed, traffic=traffic, with_idm=False)
    obs, _ = env.reset()
    drv = LaneDriver(env)
    p0 = np.asarray(env.vehicle.position, dtype=float).copy()
    choices = Counter()
    lat = []
    done = False
    info = {}
    history = []
    shield_overrides = 0
    step = 0
    try:
        while step < max_steps:
            st = extract_state(env, drv)
            text = state_to_text(st)
            if policy == "expert":
                choice, diag = expert_choose(env, st)
                conf = None
            else:
                frame = frame_from_obs(obs)
                fpath = os.path.join(frames_dir, f"s{seed}_t{step:04d}.jpg")
                Image.fromarray(frame).save(fpath, quality=92)
                req = build_request(text, fpath, OPTION_PAIRS)
                t = time.time()
                res = model(req)
                ans = res["answers"]["action"]
                choice = ans["choice"]
                conf = ans["confidence"]
                lat.append((time.time() - t) * 1000.0)
                diag = {"reason": "jev"}
            if shield:
                safe_choice, sh_reason = apply_shield(env, st, choice)
                if safe_choice != choice:
                    shield_overrides += 1
                    diag = {"reason": sh_reason, "raw_choice": choice}
                    choice = safe_choice
            choices[choice] += 1
            history.append({
                "step": step, "choice": choice, "conf": conf, "state": st, "diag": diag,
                "near": _near_objects(env),
            })
            history = history[-6:]
            obs, terminated, truncated, info = drv.step_option(choice)
            step += HOLD_STEPS
            if terminated or truncated:
                done = True
                break
        dist = float(np.linalg.norm(np.asarray(env.vehicle.position) - p0))
        flags = {k: bool(info.get(k)) for k in CRASH_KEYS}
        final_st = extract_state(env)
        crash_ctx = None
        if flags.get("crash"):
            crash_ctx = {
                "step": step, "state": final_st, "near": _near_objects(env, 6),
                "final_choice": history[-1]["choice"] if history else None,
                "recent": history,
            }
        rec = {
            "seed": seed, "policy": policy, "checkpoint": checkpoint, "traffic": traffic,
            "decisions": sum(choices.values()), "steps": step, "done": done,
            "dist_m": round(dist, 1), **flags,
            "safe": not (flags["crash"] or flags["out_of_road"]),
            "shield": shield, "shield_overrides": shield_overrides,
            "choices": dict(choices),
            "latency_ms_median": round(float(np.median(lat)), 1) if lat else None,
            "crash_ctx": crash_ctx,
        }
        return rec
    finally:
        env.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=["expert", "jev"], required=True)
    ap.add_argument("--checkpoint", default="runs/drive_sft_v2")
    ap.add_argument("--scenario", default="dev")
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--traffic", type=float, default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--shield", action="store_true", help="apply deterministic safety shield on top of policy choice")
    ap.add_argument("--out", default="results/loop")
    args = ap.parse_args()

    cfg = resolve(args.scenario, args.seeds, args.traffic, args.max_steps)
    tag = args.tag or f"{args.policy}_{args.scenario}"
    os.makedirs(args.out, exist_ok=True)
    frames_dir = os.path.join(args.out, "_frames_" + tag)
    os.makedirs(frames_dir, exist_ok=True)

    model = None
    if args.policy == "jev":
        model = load_model(adapter=args.checkpoint)
        print("model loaded", flush=True)

    rows = []
    t0 = time.time()
    for seed in cfg["seeds"]:
        ckpt = args.checkpoint if args.policy == "jev" else None
        rec = run_seed(args.policy, seed, cfg["traffic"], cfg["max_steps"], model, ckpt, frames_dir, args.shield)
        rec["scenario"] = args.scenario
        rows.append(rec)
        print(json.dumps({k: v for k, v in rec.items() if k != "crash_ctx"}, ensure_ascii=False), flush=True)

    safe = sum(1 for r in rows if r["safe"])
    crashed = [r["seed"] for r in rows if r["crash"]]
    oor = [r["seed"] for r in rows if r["out_of_road"]]
    summary = {
        "tag": tag, "policy": args.policy, "checkpoint": args.checkpoint if args.policy == "jev" else None,
        "scenario": args.scenario, "traffic": cfg["traffic"], "max_steps": cfg["max_steps"],
        "n": len(rows), "safe": safe, "crashes": crashed, "out_of_road": oor,
        "mean_dist_m": round(float(np.mean([r["dist_m"] for r in rows])), 1) if rows else 0.0,
        "elapsed_s": round(time.time() - t0, 1),
        "failure_ctx": {str(r["seed"]): r["crash_ctx"] for r in rows if r["crash"]},
    }
    with open(os.path.join(args.out, tag + ".jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(args.out, tag + ".summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("SUMMARY", json.dumps({k: v for k, v in summary.items() if k != "failure_ctx"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
