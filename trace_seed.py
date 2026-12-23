"""Trace one seed with the expert policy: per-decision state, all nearby objects, chosen action."""
import argparse

import numpy as np

from driver import LaneDriver
from expert_policy import expert_choose, percieve
from md_common import HOLD_STEPS, extract_state, make_env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--traffic", type=float, default=0.3)
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--every", type=int, default=1, help="print every N decisions")
    ap.add_argument("--from-step", type=int, default=0)
    ap.add_argument("--to-step", type=int, default=10 ** 9)
    args = ap.parse_args()

    env = make_env(seed=args.seed, traffic=args.traffic, with_idm=False)
    obs, _ = env.reset()
    drv = LaneDriver(env)
    p0 = np.asarray(env.vehicle.position, dtype=float).copy()
    try:
        step = 0
        dec = 0
        while step < args.max_steps:
            st = extract_state(env, drv)
            choice, diag = expert_choose(env, st)
            objs = sorted(percieve(env), key=lambda o: o["fwd"])
            objs = [o for o in objs if -8 <= o["fwd"] <= 45 and abs(o["lat"]) <= 8]
            if dec % args.every == 0 and args.from_step <= step <= args.to_step:
                otext = " ".join(
                    f"{o['type'][:2]}({o['fwd']:.1f},{o['lat']:.1f},v{o['speed']:.1f},{o['length']:.1f}x{o['width']:.1f})"
                    for o in objs[:5]
                )
                print(
                    f"t={step:3d} {choice:12s} v={st.get('speed_kmh', 0):5.1f} L{st.get('lane_index')}/{st.get('lane_num')} "
                    f"tgt{st.get('target_lane_index')} off={st.get('lateral_offset_m'):+.2f} h={st.get('lane_heading_err_deg'):+.1f} "
                    f"| fg={diag['front_gap']} fs={diag['front_speed']} cl={diag['closing']} tc={diag['t_coll']} ar={diag['a_req']} L={int(diag['can_left'])} R={int(diag['can_right'])} "
                    f"| {otext}",
                    flush=True,
                )
            _, terminated, truncated, info = drv.step_option(choice)
            step += HOLD_STEPS
            dec += 1
            if terminated or truncated:
                print(f"END step={step} crash={info.get('crash')} veh={info.get('crash_vehicle')} "
                      f"obj={info.get('crash_object')} bld={info.get('crash_building')} sidewalk={info.get('crash_sidewalk')} "
                      f"oor={info.get('out_of_road')} arr={info.get('arrive_dest')} dist={np.linalg.norm(np.asarray(env.vehicle.position) - p0):.1f}",
                      flush=True)
                break
        else:
            print(f"DONE dist={np.linalg.norm(np.asarray(env.vehicle.position) - p0):.1f}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
