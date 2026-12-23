import numpy as np
from md_common import make_env

env = make_env(seed=100, traffic=0.2, with_idm=True)
obs, _ = env.reset()
v = env.vehicle
nav = v.navigation
print("nav.current_lane:", type(nav.current_lane), getattr(nav.current_lane, "index", None))
for i in range(40):
    obs, *_ = env.step([0.0, 0.0])
lane = v.lane
print("v.lane.index:", lane.index)
l, lat = lane.local_coordinates(v.position)
print("long,lat:", round(l, 2), round(lat, 2))
for d in (10, 20, 30):
    p = lane.position(l + d, 0)
    rel = np.asarray(p) - np.asarray(v.position)
    print("ahead", d, "rel", np.round(rel, 2), "speed", round(v.speed_km_h, 1))
cp1, cp2 = nav.get_checkpoints()
print("cp1 rel:", np.round(np.asarray(cp1) - np.asarray(v.position), 2))
print("cp2 rel:", np.round(np.asarray(cp2) - np.asarray(v.position), 2))
env.close()
