import numpy as np
from driver import step_option, lane_feedback
from expert_policy import expert_choose
from md_common import HOLD_STEPS, extract_state, make_env
import math
env = make_env(seed=100, traffic=0.3, with_idm=False)
env.reset()
try:
    step = 0
    while step < 300:
        st = extract_state(env)
        v = env.vehicle
        lat, herr = lane_feedback(env)
        choice, diag = expert_choose(env, st)
        if step % 30 == 0 or choice not in ("keep_lane",):
            print(f"t={step} pos={np.round(v.position,1)} spd={v.speed_km_h:.1f} lane={v.lane.index} lat={lat:+.2f} herr={math.degrees(herr):+.1f} choice={choice} front={diag['front_gap']} fspd={diag['front_speed']} reason={diag['reason']}", flush=True)
        obs, te, tr, info = step_option(env, choice)
        step += HOLD_STEPS
        if te or tr:
            print("DONE", step, info, "pos", np.round(v.position,1), "lane", v.lane.index, "speed", v.speed_km_h, "lat/herr", lat, math.degrees(herr), flush=True)
            break
finally:
    env.close()
