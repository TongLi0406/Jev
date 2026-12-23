import numpy as np
from md_common import make_env

env = make_env(seed=100, traffic=0.3, with_idm=True)
obs, _ = env.reset()
for _ in range(30):
    obs, *_ = env.step([0.0, 0.0])
objs = env.engine.get_objects()
print("num objects:", len(objs))
for k, o in list(objs.items())[:8]:
    print(k, type(o).__name__, "pos", np.round(o.position, 1), "vel", np.round(getattr(o, "velocity", np.zeros(2)), 1), "is_vehicle", getattr(o, "is_vehicle", None), "lane", getattr(getattr(o, "lane", None), "index", None))
v = env.vehicle
print("ego", "pos", np.round(v.position, 1), "speed", round(v.speed_km_h, 1), "lane", v.lane.index)
for i, lane in enumerate(v.navigation.current_ref_lanes):
    print("ref", i, lane.index, "p0", np.round(lane.position(0, 0), 1))
env.close()
