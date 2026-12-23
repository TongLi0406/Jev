from driver import LaneDriver
from expert_policy import expert_choose
from md_common import HOLD_STEPS, extract_state, make_env
import numpy as np
env = make_env(seed=106, traffic=0.3, with_idm=False)
env.reset(); drv = LaneDriver(env)
try:
    step = 0
    while step < 200:
        st = extract_state(env)
        choice, diag = expert_choose(env, st)
        print(f"t={step} spd={st.get('speed_kmh')} lane={st.get('lane_index')} off={st.get('lateral_offset_m')} herr={st.get('lane_heading_err_deg')} choice={choice} front={diag['front_gap']} fspd={diag['front_speed']} close={diag['closing']} L={diag['left_gap']} R={diag['right_gap']} {diag['reason']}", flush=True)
        obs, te, tr, info = drv.step_option(choice)
        step += HOLD_STEPS
        if te or tr:
            print("DONE", step, info, flush=True)
            break
finally:
    env.close()
