"""Drive with the rule expert in MetaDrive and report basic behaviour stats."""
import argparse
import time
from collections import Counter

import numpy as np

from expert_policy import expert_choose
from md_common import HOLD_STEPS, OPTION_MAP, extract_state, make_env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="100,101,102")
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--traffic", type=float, default=0.3)
    args = ap.parse_args()
    for seed in [int(s) for s in args.seeds.split(",")]:
        env = make_env(seed=seed, traffic=args.traffic, with_idm=False)
        obs, _ = env.reset()
        p0 = np.asarray(env.vehicle.position, dtype=float).copy()
        choices = Counter()
        speeds = []
        done = False
        last_info = {}
        choice = "keep_lane"
        try:
            for step in range(args.max_steps):
                if step % HOLD_STEPS == 0:
                    st = extract_state(env)
                    choice, diag = expert_choose(env, st)
                    choices[choice] += 1
                obs, reward, terminated, truncated, last_info = env.step(OPTION_MAP[choice]["action"])
                speeds.append(float(env.vehicle.speed_km_h))
                if terminated or truncated:
                    done = True
                    break
            dist = float(np.linalg.norm(np.asarray(env.vehicle.position) - p0))
            print(
                f"seed {seed}: steps={step if done else args.max_steps} done={done} dist={dist:.1f}m "
                f"avg_speed={np.mean(speeds):.1f}km/h max_speed={np.max(speeds):.1f} "
                f"info={ {k: v for k, v in last_info.items() if k in ('cost','crash','out_of_road','arrive_dest')} } choices={dict(choices)}",
                flush=True,
            )
        finally:
            env.close()


if __name__ == "__main__":
    t0 = time.time()
    main()
    print("elapsed", round(time.time() - t0, 1))
