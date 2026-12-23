"""Replay a closed-loop seed with detailed scene logging to diagnose a crash."""
import argparse
import json
import os

import numpy as np
from PIL import Image

from jev_local import build_request, load_model
from driver import LaneDriver
from expert_policy import expert_choose, percieve
from md_common import HOLD_STEPS, OPTIONS, extract_state, frame_from_obs, make_env, state_to_text

OPTION_PAIRS = [(k, d) for k, d, _, _ in OPTIONS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=201)
    ap.add_argument("--checkpoint", default="runs/drive_sft_v2")
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--traffic", type=float, default=0.3)
    ap.add_argument("--out", default="out/crash_diag")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    model = load_model(adapter=args.checkpoint)
    env = make_env(seed=args.seed, traffic=args.traffic, with_idm=False)
    obs, _ = env.reset()
    drv = LaneDriver(env)
    log = []
    try:
        step = 0
        while step < args.max_steps:
            st = extract_state(env, drv)
            text = state_to_text(st)
            frame = frame_from_obs(obs)
            fpath = os.path.join(args.out, f"s{args.seed}_t{step:04d}.jpg")
            Image.fromarray(frame).save(fpath, quality=92)
            req = build_request(text, fpath, OPTION_PAIRS)
            res = model(req)
            ans = res["answers"]["action"]
            choice = ans["choice"]
            exp_choice, exp_diag = expert_choose(env, st)
            v = env.vehicle
            objs = sorted(percieve(env), key=lambda o: abs(o["fwd"]) + abs(o["lat"]))
            near = [
                {k: (round(o[k], 1) if isinstance(o[k], float) else o[k]) for k in ("type", "fwd", "lat", "speed", "is_vehicle")}
                for o in objs[:4]
            ]
            rec = {
                "step": step, "speed_kmh": st.get("speed_kmh"), "lane": st.get("lane_index"),
                "off": st.get("lateral_offset_m"), "herr": st.get("lane_heading_err_deg"),
                "choice": choice, "conf": round(ans["confidence"], 3),
                "probs": {k: round(v, 3) for k, v in ans["probabilities"].items()},
                "expert_choice": exp_choice, "expert_diag": exp_diag, "near": near,
                "state_text": text,
            }
            log.append(rec)
            obs, terminated, truncated, info = drv.step_option(choice)
            step += HOLD_STEPS
            if terminated or truncated:
                print("DONE", step, info.get("crash"), info.get("out_of_road"), "pos", np.round(v.position, 1))
                break
    finally:
        env.close()
    with open(os.path.join(args.out, f"diag_s{args.seed}.json"), "w", encoding="utf-8") as f:
        json.dump(log, f, ensure_ascii=False, indent=1)
    print("decisions:", len(log), "saved", args.out)


if __name__ == "__main__":
    main()
