import os
import time

import numpy as np
from PIL import Image

from metadrive import MetaDriveEnv
from metadrive.component.sensors.rgb_camera import RGBCamera


def main():
    t0 = time.time()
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
    obs, info = env.reset()
    print("reset", round(time.time() - t0, 2), "obs keys:", list(obs.keys()))
    print("obs image:", np.asarray(obs["image"]).shape, np.asarray(obs["image"]).dtype)
    print("obs state:", np.asarray(obs["state"]).shape, np.round(np.asarray(obs["state"])[:5], 3))
    for i in range(10):
        obs, reward, terminated, truncated, info = env.step([0.0, 0.4])
        if terminated or truncated:
            break
    rgb = np.asarray(obs["image"])[..., -1]
    rgb = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
    print("latest image:", rgb.shape, rgb.dtype, "speed:", round(float(env.vehicle.speed), 2))
    os.makedirs("out", exist_ok=True)
    Image.fromarray(rgb).save("out/smoke_frame.png")
    print("saved out/smoke_frame.png")
    print("navi:", env.vehicle.navigation.get_current_lane_num() if hasattr(env.vehicle, "navigation") else "n/a")
    env.close()
    print("done", round(time.time() - t0, 2))


if __name__ == "__main__":
    main()
