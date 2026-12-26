"""无车道空间第三阶段 JSON-lines 服务器（系统 Python / MuJoCo）：给 .venv 里的 Jev 客户端调用。

协议（每行一个 JSON）：
  {"cmd":"space_reset","seed":100,"max_time":80,"guard":true,"look_around":true,"frame":path?}
  {"cmd":"space_apply","choice":"left","frame":next_frame_path?}
  {"cmd":"space_expert"}
  {"cmd":"space_frame","path":...}
  {"cmd":"quit"}
"""
import json
import os
import sys
import traceback

from toycar_space_agent import SpaceSession
from toycar_env import write_png


def send(obj):
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def public_state(ds):
    return {
        "seed": ds["seed"], "x": ds["x"], "y": ds["y"], "yaw": ds["yaw"],
        "v": ds["v"], "t": ds["t"], "goal_dist": ds["goal_dist"],
        "goal_bearing_deg": ds["goal_bearing_deg"], "goal_label": ds["goal_label"],
        "n_looks": ds["n_looks"], "pan": ds["pan"], "docking": ds["docking"],
        "peds": ds.get("peds", []), "dynamic": ds.get("dynamic"),
    }


def main():
    session = None
    try:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
                cmd = req.get("cmd")
                if cmd == "space_reset":
                    if session is not None:
                        session.close()
                    arena = None
                    if req.get("arena_file"):
                        # 长路线/微型城市场地（例如 data/osm/anting_city_anting_2700.json）
                        from toycar_space_city import load_city_arena
                        arena = load_city_arena(req["arena_file"])
                    session = SpaceSession(
                        int(req.get("seed", 0)),
                        max_time=float(req.get("max_time", 80.0)),
                        guard=bool(req.get("guard", True)),
                        look_around=bool(req.get("look_around", True)),
                        noise_sigma=float(req.get("noise_sigma", 0.004)),
                        arena=arena,
                        map_prior=req.get("map_prior"),
                        dynamic_map=req.get("dynamic_map"),
                        ttc_brake=(True if req.get("ttc_brake") is None
                                   else bool(req.get("ttc_brake"))),
                    )
                    ds = session.decision_state()
                    frame = req.get("frame")
                    if frame:
                        os.makedirs(os.path.dirname(os.path.abspath(frame)), exist_ok=True)
                        write_png(frame, session.env.render())
                    send({
                        "ok": True, "state": public_state(ds),
                        "state_text": ds["state_text"],
                        "expert_choice": ds["expert_choice"],
                        "expert_meta": ds["expert_meta"],
                        "scan_time_s": session.scan_time_s,
                        "map_prior": bool(session.map_prior),
                        "dynamic_map": bool(session.dynamic_map),
                        "goal": [float(session.goal[0]), float(session.goal[1])],
                        "rich_x": ds.get("rich_x"),
                        "arena": {
                            "seed": int(session.arena["seed"]),
                            "name": session.arena.get("name"),
                            "kind": session.arena.get("kind"),
                            "dynamic_map": bool(session.dynamic_map),
                            "pedestrians": session.arena.get("pedestrians", []),
                            "start": [float(v) for v in session.arena["start"]],
                            "start_yaw": float(session.arena.get("start_yaw", 0.0)),
                            "goal": [float(v) for v in session.arena["goal"]],
                            "bounds": [[float(v) for v in b] for b in session.arena["bounds"]],
                            "map_bounds": [float(v) for v in session.arena.get("map_bounds", [])],
                            "route": session.arena.get("route"),
                            "route_len_m": session.arena.get("route_len_m"),
                            "real_route_m": session.arena.get("real_route_m"),
                            "scale": session.arena.get("scale"),
                            "n_buildings": session.arena.get("n_buildings"),
                            "obstacles": [
                                {k: (float(v) if isinstance(v, (int, float)) else
                                     ([float(t) for t in v] if isinstance(v, (list, tuple)) else v))
                                 for k, v in ob.items()
                                 if k in ("kind", "x", "y", "half", "r", "yaw", "wall", "building",
                                          "furniture", "prior", "rgba")}
                                for ob in session.arena["obstacles"]
                            ],
                        },
                        "frame": frame,
                        "result": session.result(),
                    })
                elif cmd == "space_apply":
                    if session is None:
                        raise RuntimeError("session not reset")
                    choice = req.get("choice", "straight")
                    session.apply_choice(choice)
                    term = session.terminal()
                    out = {
                        "ok": True, "choice": choice, "terminal": bool(term),
                        "result": session.result(),
                    }
                    frame = req.get("frame")
                    if not term:
                        ds = session.decision_state()
                        if frame:
                            os.makedirs(os.path.dirname(os.path.abspath(frame)), exist_ok=True)
                            write_png(frame, session.env.render())
                        out.update({
                            "state": public_state(ds),
                            "state_text": ds["state_text"],
                            "expert_choice": ds["expert_choice"],
                            "expert_meta": ds["expert_meta"],
                            "rich_x": ds.get("rich_x"),
                            "frame": frame,
                        })
                    send(out)
                elif cmd == "space_expert":
                    if session is None:
                        raise RuntimeError("session not reset")
                    ds = session.decision_state()
                    send({"ok": True, "state": public_state(ds),
                          "state_text": ds["state_text"],
                          "expert_choice": ds["expert_choice"],
                          "expert_meta": ds["expert_meta"]})
                elif cmd == "space_frame":
                    if session is None:
                        raise RuntimeError("session not reset")
                    path = req["path"]
                    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
                    write_png(path, session.env.render())
                    send({"ok": True, "path": path})
                elif cmd == "quit":
                    send({"ok": True})
                    break
                else:
                    raise ValueError("unknown cmd: %r" % (cmd,))
            except Exception as exc:  # noqa: BLE001
                send({"ok": False, "error": "%s\n%s" % (exc, traceback.format_exc())})
    finally:
        if session is not None:
            session.close()


if __name__ == "__main__":
    main()
