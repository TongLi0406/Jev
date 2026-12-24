"""Closed-loop Jev / option-teacher evaluation on the physical-scale MuJoCo toycar.

Run with the .venv (torch ROCm + Jev); it spawns toycar_server.py with the system
Python 3.14 (mujoco) and talks JSON lines over stdin/stdout.

    .venv\\Scripts\\python.exe toycar_jev.py --policy expert --scenes all --tag optexpert_v1 --frames
    .venv\\Scripts\\python.exe toycar_jev.py --policy jev --checkpoint runs/drive_sft_v4 \
        --scenes straight,obstacle_stop --tag jev4_zeroshot_v1 --frames
"""
import argparse
import json
import math
import os
import subprocess
import time
from collections import Counter

from jev_local import build_request, load_model
from toycar_domain import sample_domain

HERE = os.path.dirname(os.path.abspath(__file__))
SYS_PY = r"C:\Python314\python.exe"
SERVER = os.path.join(HERE, "toycar_server.py")
OUT_DEFAULT = "results/toycar"

OPTION_PAIRS = [
    ("keep_lane", "保持当前车道，维持车速"),
    ("accelerate", "保持当前车道，踩油门加速"),
    ("coast", "保持当前车道，松开油门滑行减速"),
    ("brake", "保持当前车道，踩刹车减速"),
    ("nudge_left", "向左小幅转动方向盘，保持车速（轻微左偏）"),
    ("nudge_right", "向右小幅转动方向盘，保持车速（轻微右偏）"),
]
ALL_SCENES = ["straight", "straight_offset", "obstacle_stop", "obstacle_pass",
              "turn90_left", "turn90_right", "pan_scan"]
DECISION_DT = 0.3

# held-out evaluation variants (never in the toy training set): new obstacle positions / start offsets
HELDOUT_VARIANTS = [
    ("ho_straight_lat", "straight", dict(start_lat=-0.10, start_yaw_off=0.07)),
    ("ho_stop_far", "obstacle_stop", dict(obstacles=[dict(s=3.2, lat=-0.02, half=(0.05, 0.05, 0.05),
                                                        rgba=(0.85, 0.13, 0.10, 1))])),
    ("ho_stop_near", "obstacle_stop", dict(obstacles=[dict(s=2.1, lat=0.0, half=(0.05, 0.05, 0.05),
                                                           rgba=(0.85, 0.13, 0.10, 1))])),
    ("ho_pass_off", "obstacle_pass", dict(obstacles=[dict(s=3.15, lat=0.21, half=(0.05, 0.05, 0.05),
                                                          rgba=(0.85, 0.40, 0.08, 1))])),
    ("ho_turn_left", "turn90_left", dict(start_lat=0.05, start_yaw_off=-0.06)),
    ("ho_turn_right", "turn90_right", dict(start_lat=-0.05, start_yaw_off=0.06)),
]


class ToyServer:
    def __init__(self):
        self.proc = subprocess.Popen(
            [SYS_PY, SERVER], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, encoding="utf-8", bufsize=1, cwd=HERE,
        )

    def call(self, req):
        self.proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError("toycar server exited: " + err[-2000:])
        resp = json.loads(line)
        if not resp.get("ok"):
            raise RuntimeError(resp.get("error"))
        return resp

    def close(self):
        try:
            self.call({"cmd": "quit"})
        except Exception:  # noqa: BLE001
            pass
        try:
            self.proc.wait(timeout=5)
        except Exception:  # noqa: BLE001
            self.proc.kill()


def run_episode(server, scene, policy, model=None, out_dir="results/toycar", tag="run",
                frames=True, max_time=None, seed=0, max_decisions=1400, fovy=48.0, cam_pitch=0.10,
                over=None, label=None, percept=False, pan_gain=0.97, domain=None):
    ep_name = label or scene
    ep_tag = f"{tag}_{ep_name}"
    frames_dir = os.path.join(out_dir, "_frames_" + ep_tag)
    if frames:
        os.makedirs(frames_dir, exist_ok=True)
    frame_path = os.path.join(frames_dir, "d00000.png") if frames else None
    eff_pan_gain = pan_gain if domain is None else float(domain["pan_gain"])
    resp = server.call({
        "cmd": "reset", "scene": scene, "over": over, "render": bool(frames), "fovy": fovy,
        "cam_pitch": cam_pitch, "seed": seed, "frame": frame_path,
        "percept": bool(percept), "pan_gain": eff_pan_gain, "domain": domain,
    })
    st = resp["state"]
    info = resp["info"]
    text = resp["state_text"]
    est = resp.get("est")
    est_err = {"lat": [], "heading_deg": [], "v": [], "gap": [], "obs_lat": [], "pan": []}

    def _log_est(est_d, st_d, info_d):
        if est_d is None:
            return
        est_err["lat"].append(abs(est_d["lat"] - st_d["lat"]))
        est_err["heading_deg"].append(abs(math.degrees(est_d["heading_err"] - st_d["heading_err"])))
        est_err["v"].append(abs(est_d["v"] - st_d["v"]))
        est_err["pan"].append(abs(est_d["pan_rad"] - st_d["pan_rad"]))
        if est_d.get("obstacle_gap_m") is not None and info_d.get("obstacle_gap_m") is not None:
            est_err["gap"].append(abs(est_d["obstacle_gap_m"] - info_d["obstacle_gap_m"]))
        if est_d.get("obstacle_lat_m") is not None and info_d.get("obstacle_lat_m") is not None:
            est_err["obs_lat"].append(abs(est_d["obstacle_lat_m"] - info_d["obstacle_lat_m"]))
    goal_s = resp.get("goal_s")
    oracle = resp.get("oracle")
    scene_max_time = resp.get("max_time")
    t_limits = [float(x) for x in (max_time, scene_max_time) if x is not None]
    t_limit = min(t_limits) if t_limits else None

    choices = Counter()
    trace = []
    lat_ms = []
    t0 = time.time()
    min_gap = None
    max_abs_lat = 0.0
    lat_sum = 0.0
    n_lat = 0
    max_speed = 0.0
    max_peak_current = 0.0
    max_servo = 0.0
    collisions = 0
    first_collision_t = None
    out_of_road_t = None
    stopped_for = 0.0
    end_reason = "timeout"
    dec = 0
    pan = float(resp.get("pan_speed", 0.0))

    while dec < max_decisions:
        if policy == "jev":
            req = build_request(text, frame_path, OPTION_PAIRS)
            t_req = time.time()
            res = model(req)
            ans = res["answers"]["action"]
            choice = ans["choice"]
            conf = ans.get("confidence")
            lat_ms.append((time.time() - t_req) * 1000.0)
        else:
            choice, conf = None, None
        gap = info.get("obstacle_gap_m")
        st_pre, text_pre = dict(st), text
        est_pre = dict(est) if est else None
        if est_pre is not None:
            _log_est(est_pre, st_pre, info)
        if choice is not None:
            choices[choice] += 1
        if gap is not None:
            min_gap = gap if min_gap is None else min(min_gap, gap)
        max_abs_lat = max(max_abs_lat, abs(st["lat"]))
        lat_sum += abs(st["lat"]); n_lat += 1
        max_speed = max(max_speed, max(st["v"], 0.0))
        next_frame = os.path.join(frames_dir, f"d{dec + 1:05d}.png") if frames else None
        if policy == "jev":
            resp = server.call({
                "cmd": "run_option", "choice": choice, "pan": pan, "steps": 3, "frame": next_frame,
            })
        else:
            resp = server.call({
                "cmd": "expert_option", "pan": pan, "steps": 3, "frame": next_frame,
            })
        st = resp["state"]
        info = resp["info"]
        text = resp["state_text"]
        est = resp.get("est")
        if policy != "jev":
            choice = resp.get("choice")
            choices[choice] += 1
        tr_row = {
            "decision": dec, "t": st_pre["t"], "s": st_pre["s"], "lat": st_pre["lat"],
            "heading_err": st_pre["heading_err"], "v": st_pre["v"], "gap": gap,
            "state_text": text_pre, "choice": choice, "conf": conf,
        }
        if est_pre is not None:
            tr_row["est"] = est_pre
        trace.append(tr_row)
        dec += 1
        frame_path = next_frame
        max_peak_current = max(max_peak_current, float(info.get("peak_current_A", 0.0)))
        max_servo = max(max_servo, float(info.get("servo_force_Nm", 0.0)))
        if info.get("collision"):
            collisions += 1
            if first_collision_t is None:
                first_collision_t = round(st["t"], 2)
            end_reason = "collision"
            break
        if info.get("out_of_road"):
            out_of_road_t = round(st["t"], 2)
            end_reason = "out_of_road"
            break
        if info.get("reached_goal"):
            end_reason = "arrive_dest"
            break
        gap2 = info.get("obstacle_gap_m")
        if oracle == "stop_for_obstacle" and st["v"] <= 0.02 and gap2 is not None:
            stopped_for += DECISION_DT
            if stopped_for >= 0.6:
                progress = st["s"] - 0.5
                ok_stop = (0.03 <= gap2 <= 1.10) and progress >= 0.5
                end_reason = "stopped_before_obstacle" if ok_stop else "stalled_far"
                break
        else:
            stopped_for = 0.0
        if t_limit is not None and st["t"] >= t_limit:
            end_reason = "timeout"
            break

    safe = False
    if collisions == 0 and out_of_road_t is None:
        if end_reason in ("arrive_dest", "stopped_before_obstacle"):
            safe = True
    result = {
        "scene": ep_name, "policy": policy, "tag": tag, "seed": seed,
        "end_reason": end_reason, "safe": bool(safe),
        "decisions": dec, "time_s": round(st["t"], 2), "dist_s_m": round(st["s"] - 0.5, 3),
        "path_m": round(st["s"], 2),
        "max_abs_lat_m": round(max_abs_lat, 4),
        "mean_abs_lat_m": round(lat_sum / max(n_lat, 1), 4),
        "final_lat_m": round(st["lat"], 4),
        "min_obstacle_gap_m": None if min_gap is None else round(float(min_gap), 3),
        "final_obstacle_gap_m": info.get("obstacle_gap_m"),
        "max_speed_mps": round(max_speed, 4),
        "collisions": collisions, "first_collision_t": first_collision_t,
        "out_of_road_t": out_of_road_t,
        "max_peak_current_A": round(max_peak_current, 3),
        "max_servo_force_Nm": round(max_servo, 4),
        "choices": dict(choices),
        "latency_ms_median": round(float(sorted(lat_ms)[len(lat_ms) // 2]), 1) if lat_ms else None,
        "elapsed_s": round(time.time() - t0, 1),
        "frames": dec + 1 if frames else 0,
    }
    if percept:
        def _stat(vals):
            if not vals:
                return None
            a = sorted(vals)
            return {"mean": round(sum(a) / len(a), 4), "max": round(a[-1], 4), "n": len(a)}
        result["percept"] = {
            "lat_m": _stat(est_err["lat"]),
            "heading_deg": _stat(est_err["heading_deg"]),
            "v_mps": _stat(est_err["v"]),
            "gap_m": _stat(est_err["gap"]),
            "obs_lat_m": _stat(est_err["obs_lat"]),
            "pan_rad": _stat(est_err["pan"]),
        }
    if domain is not None:
        result["domain"] = {"level": domain["level"], "seed": domain["seed"],
                            "pan_gain": round(eff_pan_gain, 4),
                            "latency_s": round(float(domain["latency_s"]), 4)}
    return result, trace


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=["expert", "jev"], default="expert")
    ap.add_argument("--checkpoint", default="runs/drive_sft_v4")
    ap.add_argument("--scenes", default="all")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--frames", action="store_true")
    ap.add_argument("--max-time", type=float, default=None)
    ap.add_argument("--max-decisions", type=int, default=600)
    ap.add_argument("--fovy", type=float, default=48.0)
    ap.add_argument("--cam-pitch", type=float, default=0.10)
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--traces", action="store_true", help="also dump per-decision trace jsonl")
    ap.add_argument("--variants", action="store_true", help="also run the held-out evaluation variants")
    ap.add_argument("--percept", action="store_true",
                    help="sensor-only mode: state text + option executor use camera+IMU estimates")
    ap.add_argument("--pan-gain", type=float, default=0.97,
                    help="dead-reckoned pan rate gain factor (no pan angle feedback)")
    ap.add_argument("--domain", choices=["none", "mild", "hard"], default="none",
                    help="perception/control domain randomisation level")
    ap.add_argument("--dr-seed", type=int, default=0, help="domain randomisation seed")
    args = ap.parse_args()

    names = ALL_SCENES if args.scenes == "all" else ([s.strip() for s in args.scenes.split(",")] if args.scenes and args.scenes != "none" else [])
    tag = args.tag or f"{args.policy}_toy_v1"
    os.makedirs(args.out, exist_ok=True)
    domain = sample_domain(args.domain, args.dr_seed)
    if domain is not None:
        print("domain", json.dumps({"level": domain["level"], "seed": domain["seed"],
                                    "pan_gain": round(domain["pan_gain"], 4),
                                    "latency_s": round(domain["latency_s"], 4),
                                    "imu": domain["imu"]}, ensure_ascii=False), flush=True)
    model = None
    if args.policy == "jev":
        model = load_model(adapter=args.checkpoint)
        print("model loaded", flush=True)
    server = ToyServer()
    rows = []
    t0 = time.time()
    episodes = [(n, None, n) for n in names]
    if args.variants:
        episodes += [(label, base, label) for label, base, _ in HELDOUT_VARIANTS]
    overrides = {label: over for label, _, over in HELDOUT_VARIANTS}
    try:
        for sc, _base, label in episodes:
            res, trace = run_episode(
                server, _base or sc, args.policy, model=model, out_dir=args.out, tag=tag,
                frames=args.frames, max_time=args.max_time, max_decisions=args.max_decisions,
                fovy=args.fovy, cam_pitch=args.cam_pitch,
                over=overrides.get(label), label=label,
                percept=args.percept, pan_gain=args.pan_gain, domain=domain,
            )
            with open(os.path.join(args.out, f"{tag}_{label}.json"), "w", encoding="utf-8") as f:
                json.dump(res, f, ensure_ascii=False, indent=2)
            if args.traces:
                with open(os.path.join(args.out, f"{tag}_{label}.jsonl"), "w", encoding="utf-8") as f:
                    for row in trace:
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
            rows.append(res)
            print(
                f"{label:16s} {res['end_reason']:24s} safe={res['safe']} t={res['time_s']:6.2f}s "
                f"dist={res['dist_s_m']:5.2f}m maxlat={res['max_abs_lat_m']:.3f} "
                f"gap={res['min_obstacle_gap_m']} coll={res['collisions']} "
                f"dec={res['decisions']} {res['choices']}",
                flush=True,
            )
    finally:
        server.close()
    summary = {
        "tag": tag, "policy": args.policy,
        "checkpoint": args.checkpoint if args.policy == "jev" else None,
        "scenes": [r["scene"] for r in rows], "n": len(rows),
        "safe": sum(1 for r in rows if r["safe"]),
        "elapsed_s": round(time.time() - t0, 1), "rows": rows,
    }
    if domain is not None:
        summary["domain"] = {"level": domain["level"], "seed": domain["seed"],
                             "pan_gain": round(float(domain["pan_gain"]), 4),
                             "latency_s": round(float(domain["latency_s"]), 4),
                             "imu": domain["imu"],
                             "visual": domain["visual"]}
    with open(os.path.join(args.out, tag + ".summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("SUMMARY", json.dumps({k: v for k, v in summary.items() if k != "rows"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
