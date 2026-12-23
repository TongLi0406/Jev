import faulthandler
import time

faulthandler.dump_traceback_later(40, exit=True)
t0 = time.time()
from metadrive import MetaDriveEnv
from metadrive.component.sensors.rgb_camera import RGBCamera

print("imported", round(time.time() - t0, 1), flush=True)
cfg = {
    "use_render": False,
    "image_observation": True,
    "vehicle_config": {"image_source": "rgb_camera"},
    "sensors": {"rgb_camera": (RGBCamera, 320, 180)},
    "traffic_density": 0.2,
    "num_scenarios": 3,
    "start_seed": 100,
    "log_level": 50,
}
env = MetaDriveEnv(cfg)
print("env created", round(time.time() - t0, 1), flush=True)
obs, info = env.reset()
print("reset done", round(time.time() - t0, 1), flush=True)
print("obs keys", list(obs.keys()), flush=True)
for i in range(5):
    obs, reward, terminated, truncated, info = env.step([0.0, 0.3])
    print("step", i, env.vehicle.speed, flush=True)
    if terminated or truncated:
        break
rgb = env.engine.get_sensor("rgb_camera").get_cam_img()
print("rgb", rgb.shape, rgb.dtype, flush=True)
import os
from PIL import Image
os.makedirs("out", exist_ok=True)
Image.fromarray(rgb).save("out/smoke_frame.png")
env.close()
print("done", round(time.time() - t0, 1), flush=True)
