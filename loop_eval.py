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
from md_common import (
    HOLD_STEPS, OPTIONS, collision_partner, extract_state, frame_from_obs, make_env, state_to_text,
)
from local_traffic import LocalTraffic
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


def run_seed(policy, seed, traffic, max_steps, model=None, checkpoint=None, frames_dir=None, shield=False,
             map_config=None, horizon=None, continuous=False, local_traffic=False, speed_limit=None):
    env = make_env(
        seed=seed, traffic=0.0 if local_traffic else traffic, with_idm=False, map_config=map_config,
        horizon=horizon if horizon is not None else max(400, max_steps + 100),
        crash_done=not continuous,
    )
    obs, _ = env.reset()
    traffic_mgr = LocalTraffic(env, target=int(round(6 + traffic * 30))) if local_traffic else None
    terrain = env.engine.terrain if map_config is not None else None
    terrain_center = np.array([0.0, 0.0])
    drv = LaneDriver(env, max_cruise=speed_limit)
    p0 = np.asarray(env.vehicle.position, dtype=float).copy()
    prev_pos = p0.copy()
    path_m = 0.0
    choices = Counter()
    lat = []
    done = False
    info = {}
    history = []
    shield_overrides = 0
    collision_events = []
    end_reason = "horizon"
    step = 0
    try:
        while step < max_steps:
            st = extract_state(env, drv)
            text = state_to_text(st)
            frame_path = None
            if policy != "expert" or continuous:
                frame_path = os.path.join(frames_dir, f"s{seed}_t{step:04d}.jpg")
                Image.fromarray(frame_from_obs(obs)).save(frame_path, quality=92)
            if policy == "expert":
                choice, diag = expert_choose(env, st)
                conf = None
            else:
                req = build_request(text, frame_path, OPTION_PAIRS)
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
            if traffic_mgr is not None:
                traffic_mgr.step()
            if terrain is not None:
                # Keep MetaDrive's finite terrain window centered near ego on long routes, so road
                # texture / lane markings stay rendered instead of dropping beyond +/-1024 m.
                pos2 = np.asarray(env.vehicle.position, dtype=float)[:2]
                if np.linalg.norm(pos2 - terrain_center) > 650.0:
                    try:
                        terrain.reset([float(pos2[0]), float(pos2[1])])
                        sky = getattr(env.engine, "sky_box", None)
                        if sky is not None:
                            sky.set_position([float(pos2[0]), float(pos2[1])])
                    except Exception:  # noqa: BLE001
                        pass
                    terrain_center = pos2.copy()
            step += HOLD_STEPS
            cur_pos = np.asarray(env.vehicle.position, dtype=float)
            path_m += float(np.linalg.norm(cur_pos - prev_pos))
            prev_pos = cur_pos
            if continuous and (info.get("crash") or info.get("crash_vehicle") or info.get("crash_object")):
                partner = collision_partner(env)
                collision_events.append({
                    "step": step, "t_s": round(step / 10.0, 2),
                    "flags": {k: bool(info.get(k)) for k in CRASH_KEYS},
                    "partner": partner,
                    "hit_by_other": bool(partner and partner.get("hit_by_other")),
                    "choice": history[-1]["choice"] if history else None,
                })
                # MetaDrive crash flags are sticky; clear them so later contacts are separate events.
                try:
                    env.vehicle.crash_vehicle = False
                    env.vehicle.crash_object = False
                    env.vehicle.crash_building = False
                    env.vehicle.crash_human = False
                except Exception:  # noqa: BLE001
                    pass
            if terminated or truncated:
                done = True
                if info.get("out_of_road"):
                    end_reason = "out_of_road"
                elif info.get("arrive_dest"):
                    end_reason = "arrive_dest"
                else:
                    end_reason = "terminated"
                break
        dist = float(np.linalg.norm(np.asarray(env.vehicle.position) - p0))
        flags = {k: bool(info.get(k)) for k in CRASH_KEYS}
        final_st = extract_state(env)
        crash_ctx = None
        if flags.get("crash") or collision_events or not (flags["out_of_road"] is False):
            partner = collision_partner(env, final_st)
            crash_ctx = {
                "step": step, "state": final_st, "near": _near_objects(env, 6),
                "final_choice": history[-1]["choice"] if history else None,
                "recent": history,
                "partner": partner,
                "hit_by_other": bool(partner and partner["hit_by_other"]),
                "collisions": collision_events,
            }
        if continuous:
            crashed = len(collision_events) > 0
            flags["crash"] = crashed
            flags["crash_vehicle"] = any(ev["flags"].get("crash_vehicle") for ev in collision_events)
            flags["crash_object"] = any(ev["flags"].get("crash_object") for ev in collision_events)
        rec = {
            "seed": seed, "policy": policy, "checkpoint": checkpoint, "traffic": traffic,
            "decisions": sum(choices.values()), "steps": step, "done": done, "end_reason": end_reason,
            "dist_m": round(dist, 1), "path_m": round(path_m, 1), **flags,
            "safe": not (flags["crash"] or flags["out_of_road"]),
            "shield": shield, "shield_overrides": shield_overrides,
            "choices": dict(choices),
            "latency_ms_median": round(float(np.median(lat)), 1) if lat else None,
            "crash_ctx": crash_ctx,
            "collision_events": collision_events,
            "hit_by_other": sum(1 for ev in collision_events if ev["hit_by_other"]),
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
        rec = run_seed(
            args.policy, seed, cfg["traffic"], cfg["max_steps"], model, ckpt, frames_dir, args.shield,
            map_config=cfg.get("map"), horizon=cfg.get("horizon"), continuous=bool(cfg.get("continuous")),
            local_traffic=bool(cfg.get("local_traffic")), speed_limit=cfg.get("speed_limit"),
        )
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
        "mean_path_m": round(float(np.mean([r["path_m"] for r in rows])), 1) if rows else 0.0,
        "hit_by_other": sum(int(r.get("hit_by_other", 0)) for r in rows),
        "collision_events": sum(len(r.get("collision_events", [])) for r in rows),
        "duration_s": round(float(np.mean([r["steps"] / 10.0 for r in rows])), 1) if rows else 0.0,
        "elapsed_s": round(time.time() - t0, 1),
        "failure_ctx": {str(r["seed"]): r["crash_ctx"] for r in rows if r.get("crash_ctx")},
    }
    with open(os.path.join(args.out, tag + ".jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(args.out, tag + ".summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("SUMMARY", json.dumps({k: v for k, v in summary.items() if k != "failure_ctx"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
