import numpy as np
from metadrive import MetaDriveEnv
from metadrive.component.sensors.rgb_camera import RGBCamera
from metadrive.policy.idm_policy import IDMPolicy

cfg = {
    "use_render": False,
    "image_observation": True,
    "vehicle_config": {"image_source": "rgb_camera"},
    "sensors": {"rgb_camera": (RGBCamera, 320, 180)},
    "traffic_density": 0.2,
    "num_scenarios": 2,
    "start_seed": 100,
    "log_level": 50,
    "agent_policy": IDMPolicy,
    "show_interface": False,
    "show_logo": False,
}
env = MetaDriveEnv(cfg)
obs, info = env.reset()
v = env.vehicle
nav = v.navigation
print("nav methods:", [m for m in dir(nav) if not m.startswith("_") and ("lane" in m or "check" in m or "navi" in m or "current" in m or "way" in m)])
print("veh attrs:", [a for a in dir(v) if a in ("speed", "steering", "heading_theta", "yaw_rate", "velocity", "position", "wheelbase", "LENGTH", "WIDTH")])
print("get_navi_info:", nav.get_navi_info())
print("current_lane_index:", getattr(nav, "current_lane_index", None))
print("lane num:", nav.get_current_lane_num(), "lane width:", nav.get_current_lane_width())
print("lane heading:", nav.get_current_lane_heading())
print("behavior:", getattr(v, "behavior", None), type(env.engine.get_policy(v.name)))
h0 = v.heading_theta
for i in range(10):
    obs, r, d, t, _ = env.step([0, 0])
    if d or t:
        print("done at", i)
        break
print("after 10 steps: speed", round(v.speed, 2), "steer", v.steering, "heading", h0, "->", v.heading_theta, "pos", np.round(v.position, 2))
print("navi now:", np.round(nav.get_navi_info(), 2))
# test steering sign with manual action
env.agent_policy = None if False else env.agent_policy
env.close()
