"""Drive with the rule expert + IDM-style lane following; report stats."""
import argparse
from collections import Counter
import numpy as np
from driver import LaneDriver
from expert_policy import expert_choose
from md_common import HOLD_STEPS, extract_state, make_env

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", default="100,101,102")
ap.add_argument("--max-steps", type=int, default=300)
ap.add_argument("--traffic", type=float, default=0.3)
args = ap.parse_args()
for seed in [int(s) for s in args.seeds.split(",")]:
    env = make_env(seed=seed, traffic=args.traffic, with_idm=False)
    env.reset()
    drv = LaneDriver(env)
    p0 = np.asarray(env.vehicle.position, dtype=float).copy()
    choices = Counter(); speeds = []; done = False; info = {}
    try:
        step = 0
        while step < args.max_steps:
            st = extract_state(env, drv)
            choice, diag = expert_choose(env, st)
            choices[choice] += 1
            obs, terminated, truncated, info = drv.step_option(choice)
            step += HOLD_STEPS
            speeds.append(float(env.vehicle.speed_km_h))
            if terminated or truncated:
                done = True
                break
        dist = float(np.linalg.norm(np.asarray(env.vehicle.position) - p0))
        print(f"seed {seed}: steps={step} done={done} dist={dist:.1f}m avg={np.mean(speeds):.1f} max={np.max(speeds):.1f} "
              f"crash={info.get('crash')} out_of_road={info.get('out_of_road')} arrive={info.get('arrive_dest')} choices={dict(choices)}", flush=True)
    finally:
        env.close()
