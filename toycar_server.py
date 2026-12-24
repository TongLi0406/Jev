"""JSON-lines IPC server wrapping ToycarEnv for the .venv Jev runner.

Spawned by toycar_jev.py with the system Python 3.14 (mujoco available there).
Protocol (one JSON object per line on stdin/stdout):
  {"cmd":"reset","scene":...,"render":true,"fovy":48,"cam_pitch":0.10,"seed":0,"frame":path?}
  {"cmd":"frame","path":...}
  {"cmd":"step","steer":..,"throttle":..,"pan":..,"frame":path?}
  {"cmd":"run_option","choice":"keep_lane","pan":0.0,"steps":3,"frame":path?}
  {"cmd":"expert_option","pan":0.0,"steps":3,"frame":path?}   # privileged rule teacher
  {"cmd":"quit"}
"""
import json
import sys
import traceback

import toycar_env as T
import toycar_percept as P


def main():
    env = None
    driver = None
    percept = None
    st = None
    info = None
    out = sys.stdout

    def send(obj):
        out.write(json.dumps(obj, ensure_ascii=False) + "\n")
        out.flush()

    def make_resp(extra=None):
        if percept is not None:
            text = T.toy_state_text(percept.last, percept.last)
        else:
            text = T.toy_state_text(st, info)
        resp = {
            "ok": True, "state": st, "info": info,
            "state_text": text,
        }
        if percept is not None:
            resp["est"] = percept.last
        if extra:
            resp.update(extra)
        return resp

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            cmd = req.get("cmd")
            if cmd == "reset":
                if env is not None:
                    env.close()
                percept = None
                scene_key = req["scene"]
                if req.get("over"):
                    # evaluation-only variant: copy scene dict, override fields, register under a temp key
                    base = dict(T.SCENES[req["scene"]]())
                    for k, v in req["over"].items():
                        base[k] = v
                    scene_key = req["scene"] + "__variant"
                    T.SCENES[scene_key] = lambda base=base: dict(base)
                sensor_mode = bool(req.get("percept", False))
                env = T.ToycarEnv(
                    scene_key, render=bool(req.get("render", True)) or sensor_mode,
                    fovy=float(req.get("fovy", 48.0)), cam_pitch=float(req.get("cam_pitch", 0.10)),
                    seed=int(req.get("seed", 0)),
                )
                if sensor_mode:
                    g = env.cam_geom
                    cam = P.GroundCamera(width=g["width"], height=g["height"], fovy=g["fovy"],
                                         cam_pos=g["cam_pos"], pitch_down=g["pitch_down"])
                    percept = P.Perceptor(cam, pan_gain=float(req.get("pan_gain", 0.97)),
                                          seed=int(req.get("seed", 0)))
                    percept.update(env.render(), 0.0, env.imu, 0.0)
                driver = T.ToyOptionDriver(env, percept=percept)
                st = env.state()
                front = env.obstacle_front()
                info = {
                    "obstacle_gap_m": None if front is None else round(front["gap_m"], 4),
                    "obstacle_fwd_m": None if front is None else round(front["fwd_m"], 4),
                    "obstacle_lat_m": None if front is None else round(front["lat_right_m"], 4),
                    "out_of_road": False, "reached_goal": False, "collision": False,
                    "motor_current_A": 0.0, "peak_current_A": 0.0, "servo_force_Nm": 0.0,
                }
                if req.get("frame"):
                    img_path = req["frame"]
                    # reuse the same frame the percept already saw in sensor mode
                    T.write_png(img_path, env.render())
                send(make_resp({
                    "lane_half": env.lane_half, "route_len": env.route.length,
                    "goal_s": env.scene.get("goal_s"), "oracle": env.scene["oracle"],
                    "scene": scene_key, "max_time": env.scene.get("max_time"),
                    "pan_speed": float(env.scene.get("pan_speed", 0.0)),
                }))
            elif cmd == "frame":
                T.write_png(req["path"], env.render())
                send({"ok": True})
            elif cmd == "step":
                pan_cmd = float(req.get("pan", 0.0))
                st, info = env.step(req.get("steer", 0.0), req.get("throttle", 0.0), pan_cmd)
                if percept is not None:
                    percept.update(env.render(), env.STEP_DT, env.imu, pan_cmd)
                if req.get("frame"):
                    T.write_png(req["frame"], env.render())
                send(make_resp())
            elif cmd == "run_option":
                choice = req["choice"]
                st, info = driver.run_option(st, choice, pan=float(req.get("pan", 0.0)),
                                             steps=int(req.get("steps", 3)))
                if req.get("frame"):
                    T.write_png(req["frame"], env.render())
                send(make_resp({"choice": choice}))
            elif cmd == "expert_option":
                choice = T.expert_choose_option(env, st, info)
                st, info = driver.run_option(st, choice, pan=float(req.get("pan", 0.0)),
                                             steps=int(req.get("steps", 3)))
                if req.get("frame"):
                    T.write_png(req["frame"], env.render())
                send(make_resp({"choice": choice}))
            elif cmd == "quit":
                send({"ok": True})
                break
            else:
                send({"ok": False, "error": "unknown cmd"})
        except Exception as exc:  # noqa: BLE001
            send({"ok": False, "error": f"{exc}\n{traceback.format_exc()}"})
    if env is not None:
        env.close()


if __name__ == "__main__":
    main()
