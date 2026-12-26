"""无车道空间第三阶段：Jev 高层空间策略闭环评测（.venv / PyTorch）。

    .venv\\Scripts\\python.exe toycar_space_jev.py --policy jev --checkpoint runs/space_jev_v1 --seeds 0-19 --tag space_jev_v1_eval
    .venv\\Scripts\\python.exe toycar_space_jev.py --policy expert --seeds 0-19 --tag space_jev_expert_srv
    .venv\\Scripts\\python.exe toycar_space_jev.py --policy jev --checkpoint runs/space_jev_v1 --seeds 100-107 --dagger-out data/space_dagger_v1

Jev 输入：前视 RGB 图（160×120，4:3；对齐实车 Orbbec Astra Mini S）+ 车辆状态/目标方位/8 扇区 360° 深度记忆文本 +
记忆路径引导 + 7 个候选方向在记忆地图上的净空/导航势能/目标缩短评估；
输出：7 个方向选项之一（hard_left/left/slight_left/straight/slight_right/right/hard_right）。
低层（系统 Python MuJoCo 服务器）执行固定世界目标点纯追踪 + 记忆安全校验 + 终点归位。
"""
import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
SYS_PY = os.environ.get("TOYCAR_SYS_PYTHON", r"C:\Python314\python.exe")
SERVER_SCRIPT = os.path.join(HERE, "toycar_space_server.py")

from toycar_space_choices import OPTION_PAIRS, OPTION_KEYS  # noqa: E402

import numpy as np  # noqa: E402


class NumpyMLP:
    """纯 NumPy 轻量空间决策模型（7 方向选择），权重由 toycar_space_policy_train.py 导出。"""

    def __init__(self, path):
        w = np.load(path)
        self.mean = w["mean"].astype(np.float32)
        self.std = w["std"].astype(np.float32)
        self.layers = [(w["0_weight"].astype(np.float32), w["0_bias"].astype(np.float32)),
                       (w["3_weight"].astype(np.float32), w["3_bias"].astype(np.float32)),
                       (w["5_weight"].astype(np.float32), w["5_bias"].astype(np.float32))]

    def predict(self, x):
        h = (np.asarray(x, dtype=np.float32) - self.mean) / self.std
        for i, (W, b) in enumerate(self.layers):
            h = h @ W.T + b
            if i < len(self.layers) - 1:
                h = np.maximum(h, 0.0)
        e = np.exp(h - h.max())
        p = e / e.sum()
        k = int(p.argmax())
        return OPTION_KEYS[k], float(p[k])


class SpaceServer:
    def __init__(self):
        self.proc = subprocess.Popen(
            [SYS_PY, SERVER_SCRIPT], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, encoding="utf-8", bufsize=1, cwd=HERE,
        )

    def call(self, req):
        self.proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("space server exited")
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


def parse_seeds(spec):
    out = []
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def make_request(state_text, image_path):
    return {
        "state": state_text,
        "media": [{"type": "image", "uri": image_path}],
        "questions": {
            "action": {
                "type": "choice",
                "instructions": "此刻最合适的行驶方向是？",
                "criteria": dict(OPTION_PAIRS),
            }
        },
    }


def run_episode(server, seed, policy, model=None, mlp=None, max_time=80.0, guard=True,
                save_frames_dir=None, dagger_frames_dir=None, dagger_writer=None,
                dagger_split="dagger", arena_file=None, map_prior=None, dynamic_map=None,
                ttc_brake=None):
    if save_frames_dir:
        os.makedirs(save_frames_dir, exist_ok=True)
        frame0 = os.path.join(save_frames_dir, "d00000.png")
    elif dagger_frames_dir:
        os.makedirs(dagger_frames_dir, exist_ok=True)
        frame0 = os.path.join(dagger_frames_dir, f"{dagger_split}_s{seed:03d}_d00000.png")
    else:
        tmpdir = os.path.join(tempfile.gettempdir(), "toycar_space_jev")
        os.makedirs(tmpdir, exist_ok=True)
        frame0 = os.path.join(tmpdir, f"rolling_s{seed:03d}.png")
    req = {
        "cmd": "space_reset", "seed": int(seed), "max_time": float(max_time),
        "guard": bool(guard), "look_around": True, "frame": frame0,
    }
    if arena_file:
        req["arena_file"] = arena_file
    if map_prior is not None:
        req["map_prior"] = bool(map_prior)
    if dynamic_map is not None:
        req["dynamic_map"] = bool(dynamic_map)
    if ttc_brake is not None:
        req["ttc_brake"] = bool(ttc_brake)
    resp = server.call(req)
    arena = resp.get("arena")
    arena_map_prior = resp.get("map_prior")
    arena_dynamic_map = resp.get("dynamic_map")
    st = resp["state"]
    text = resp["state_text"]
    frame_cur = frame0
    row_trace = []
    choices = Counter()
    lat_ms = []
    decisions = 0
    t0 = time.time()
    ranged = False
    prev_result = dict(resp.get("result", {}))
    expert_agreed = 0
    expert_compared = 0
    guard_override_events = 0
    look_events = 0
    reverse_events = 0
    while True:
        expert_choice = resp.get("expert_choice", "straight")
        if policy == "jev":
            t_req = time.time()
            ans = model(make_request(text, frame_cur))["answers"]["action"]
            lat_ms.append((time.time() - t_req) * 1000.0)
            choice = ans.get("choice")
            conf = ans.get("confidence")
            if choice not in OPTION_KEYS:
                choice = "straight"
        elif policy == "mlp":
            t_req = time.time()
            x = resp.get("rich_x")
            if x is None:
                choice, conf = "straight", None
            else:
                choice, conf = mlp.predict(x)
            lat_ms.append((time.time() - t_req) * 1000.0)
        else:
            choice = expert_choice
            conf = None
        choices[choice] += 1
        expert_compared += 1
        if choice == expert_choice:
            expert_agreed += 1
        if dagger_writer is not None:
            expert_choice = resp.get("expert_choice", "straight")
            uri = f"frames/{os.path.basename(frame_cur)}"
            rec = {
                "state": text,
                "media": [{"type": "image", "uri": uri}],
                "questions": {"action": {
                    "type": "choice",
                    "instructions": "此刻最合适的行驶方向是？",
                    "criteria": dict(OPTION_PAIRS),
                    "label": expert_choice,
                }},
            }
            dagger_writer.write(json.dumps(rec, ensure_ascii=False) + "\n")
            dagger_writer.flush()
        decisions += 1
        # 下一决策帧路径：当轮动作执行完由服务器写出
        if save_frames_dir:
            next_frame = os.path.join(save_frames_dir, f"d{decisions:05d}.png")
        elif dagger_frames_dir:
            next_frame = os.path.join(dagger_frames_dir,
                                      f"{dagger_split}_s{seed:03d}_d{decisions:05d}.png")
        else:
            next_frame = frame_cur  # 滚动覆盖同一个暂存帧
        resp = server.call({"cmd": "space_apply", "choice": choice, "frame": next_frame})
        result = resp["result"]
        d_ovr = int(result.get("guard_overrides", 0) - prev_result.get("guard_overrides", 0))
        d_look = int(result.get("n_looks", 0) - prev_result.get("n_looks", 0))
        d_rev = int(result.get("reverse_steps", 0) - prev_result.get("reverse_steps", 0))
        d_dock = int(result.get("docking_steps", 0) - prev_result.get("docking_steps", 0))
        d_ttc = int(result.get("ttc_brake_events", 0) - prev_result.get("ttc_brake_events", 0))
        row_trace.append({
            "decision": decisions,
            "t": st["t"], "x": st["x"], "y": st["y"], "yaw": st["yaw"],
            "goal_dist": st["goal_dist"], "goal_bearing": st["goal_bearing_deg"],
            "choice": choice, "expert": expert_choice, "agreed": bool(choice == expert_choice),
            "conf": conf, "guard_override_delta": d_ovr,
            "look_delta": d_look, "reverse_delta": d_rev, "dock_delta": d_dock,
            "ttc_brake_delta": d_ttc,
            "t_after": result["time_s"],
            "peds": st.get("peds", []), "dynamic": st.get("dynamic"),
            "ped_min_clearance": result.get("ped_min_clearance_m"),
            "dyn_cleared_cells": result.get("dyn_cleared_cells"),
        })
        guard_override_events += 1 if d_ovr > 0 else 0
        look_events += 1 if d_look > 0 else 0
        reverse_events += 1 if d_rev > 0 else 0
        prev_result = dict(result)
        if resp["terminal"]:
            result = resp["result"]
            break
        st = resp["state"]
        text = resp["state_text"]
        frame_cur = next_frame
        ranged = True
    result = dict(result)
    result.update({
        "seed": int(seed), "policy": policy, "guard": bool(guard),
        "decision_calls": decisions, "choices": dict(choices),
        "expert_agreed": expert_agreed, "expert_compared": expert_compared,
        "expert_agreement_rate": (round(expert_agreed / expert_compared, 4)
                                  if expert_compared else None),
        "looks": result.get("n_looks", 0),
        "look_events": look_events,
        "reverse_steps": result.get("reverse_steps", 0),
        "reverse_events": reverse_events,
        "guard_overrides": result.get("guard_overrides", 0),
        "guard_override_events": guard_override_events,
        "latency_ms_median": (round(float(sorted(lat_ms)[len(lat_ms) // 2]), 1)
                              if lat_ms else None),
        "elapsed_s": round(time.time() - t0, 1),
        "frames": int(ranged),
        "map_prior": arena_map_prior,
        "dynamic_map": (bool(arena_dynamic_map) if arena_dynamic_map is not None
                        else bool(result.get("dynamic_map"))),
        "arena": arena,
        "trace": row_trace,
    })
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=["jev", "expert", "mlp"], default="jev")
    ap.add_argument("--checkpoint", default="runs/space_jev_v1")
    ap.add_argument("--mlp-weights", default="results/toycar_space/space_policy_mlp.npz")
    ap.add_argument("--seeds", default="0-19")
    ap.add_argument("--tag", default="space_jev_v1_eval")
    ap.add_argument("--out-dir", default="results/toycar_space")
    ap.add_argument("--max-time", type=float, default=80.0)
    ap.add_argument("--no-guard", action="store_true", help="关闭低层记忆安全校验（原始 Jev 对照）")
    ap.add_argument("--frames", action="store_true", help="保存每步前视图像（用于视频/演示）")
    ap.add_argument("--dagger-out", default=None, help="DAgger 输出目录：按 Jev 策略运行但用专家标签重标注")
    ap.add_argument("--max-decisions", type=int, default=600)
    ap.add_argument("--arena-file", default=None,
                    help="使用指定场地的 JSON（长路线/微型城市，如 data/osm/anting_city_anting_2700.json）")
    ap.add_argument("--no-map-prior", action="store_true",
                    help="关闭城市场地的静态地图先验（消融：仅靠 360° 深度记忆探索）")
    ap.add_argument("--no-dynamic-map", action="store_true",
                    help="关闭动态分层地图（房间行人场景基线：沿用只增不减的静态记忆）")
    ap.add_argument("--no-ttc-brake", action="store_true",
                    help="关闭动态场景的 TTC 刹停规则（消融：只保留动态分层地图 + 原护栏）")
    args = ap.parse_args()
    seeds = parse_seeds(args.seeds)
    guard = not args.no_guard
    model = None
    mlp = None
    if args.policy == "jev":
        from jev_local import load_model
        ckpt = args.checkpoint if os.path.isabs(args.checkpoint) else os.path.join(HERE, args.checkpoint)
        model = load_model(adapter=ckpt)
        print("model loaded", ckpt, flush=True)
    elif args.policy == "mlp":
        wpath = args.mlp_weights if os.path.isabs(args.mlp_weights) else os.path.join(HERE, args.mlp_weights)
        mlp = NumpyMLP(wpath)
        print("mlp loaded", wpath, flush=True)
    server = SpaceServer()
    rows = []
    t_all = time.time()
    dagger_writer = None
    dagger_dir = None
    if args.dagger_out:
        dagger_dir = args.dagger_out if os.path.isabs(args.dagger_out) else os.path.join(HERE, args.dagger_out)
        os.makedirs(os.path.join(dagger_dir, "frames"), exist_ok=True)
        dagger_writer = open(os.path.join(dagger_dir, "dagger.jsonl"), "w", encoding="utf-8")
    try:
        for seed in seeds:
            frames_dir = None
            if args.frames:
                frames_dir = os.path.join(HERE, args.out_dir, f"_frames_{args.tag}_seed{seed:02d}")
            res = run_episode(
                server, seed, args.policy, model=model, mlp=mlp, max_time=args.max_time,
                guard=guard, save_frames_dir=frames_dir,
                dagger_frames_dir=(os.path.join(dagger_dir, "frames") if dagger_writer else None),
                dagger_writer=dagger_writer, dagger_split=args.tag,
                arena_file=args.arena_file,
                map_prior=(False if args.no_map_prior else None),
                dynamic_map=(False if args.no_dynamic_map else None),
                ttc_brake=(False if args.no_ttc_brake else None),
            )
            rows.append(res)
            extra = ""
            if res["latency_ms_median"] is not None:
                extra = f" lat={res['latency_ms_median']:.0f}ms"
            if res.get("ped_min_clearance_m") is not None:
                extra += (f" ped_clr={res['ped_min_clearance_m']}"
                          f" ped_hit={res.get('ped_contact')}")
            if res.get("ttc_brake_events"):
                extra += f" ttc_brake={res['ttc_brake_events']}/{res.get('ttc_brake_steps')}"
            print(f"{args.policy:6s} seed{seed:2d} {res['end_reason']:14s} safe={res['safe']} "
                  f"t={res['time_s']:5.2f}s dec={res['decision_calls']:3d} looks={res['looks']} "
                  f"ovr={res['guard_overrides']:2d} rev={res['reverse_steps']} "
                  f"clr={res['min_clearance_m']}{extra}", flush=True)
    finally:
        server.close()
        if dagger_writer is not None:
            dagger_writer.close()
    times = [r["time_s"] for r in rows]
    agreed = sum(r["expert_agreed"] for r in rows)
    compared = sum(r["expert_compared"] for r in rows)
    summary = {
        "tag": args.tag, "policy": args.policy, "guard": bool(guard),
        "checkpoint": (args.checkpoint if args.policy == "jev" else
                       (args.mlp_weights if args.policy == "mlp" else None)),
        "seeds": seeds, "n": len(rows), "safe": sum(1 for r in rows if r["safe"]),
        "mean_time_s": round(statistics.mean(times), 2) if times else None,
        "min_time_s": min(times) if times else None,
        "max_time_s": max(times) if times else None,
        "min_clearance_m": min((r["min_clearance_m"] for r in rows
                                if r.get("min_clearance_m") is not None), default=None),
        "total_looks": sum(r["looks"] for r in rows),
        "total_look_events": sum(r.get("look_events", 0) for r in rows),
        "total_reverse_steps": sum(r["reverse_steps"] for r in rows),
        "total_reverse_events": sum(r.get("reverse_events", 0) for r in rows),
        "total_guard_overrides": sum(r["guard_overrides"] for r in rows),
        "total_guard_override_events": sum(r.get("guard_override_events", 0) for r in rows),
        "total_ped_contacts": sum(1 for r in rows if r.get("ped_contact")),
        "min_ped_clearance_m": min((r["ped_min_clearance_m"] for r in rows
                                    if r.get("ped_min_clearance_m") is not None), default=None),
        "total_ttc_brake_events": sum(r.get("ttc_brake_events", 0) for r in rows),
        "total_ttc_brake_steps": sum(r.get("ttc_brake_steps", 0) for r in rows),
        "dynamic_map": bool(rows[0].get("dynamic_map")) if rows else False,
        "expert_agreed": agreed, "expert_compared": compared,
        "expert_agreement_rate": round(agreed / compared, 4) if compared else None,
        "latency_ms_median": (round(float(statistics.median(
            [r["latency_ms_median"] for r in rows if r["latency_ms_median"] is not None])), 1)
            if any(r["latency_ms_median"] is not None for r in rows) else None),
        "rows": rows, "elapsed_s": round(time.time() - t_all, 1),
    }
    out_dir = os.path.join(HERE, args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    out_json = os.path.join(out_dir, f"{args.tag}.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"SUMMARY {args.policy} {summary['safe']}/{summary['n']} safe "
          f"mean_t={summary['mean_time_s']}s looks={summary['total_looks']} "
          f"overrides={summary['total_guard_overrides']} "
          f"lat={summary['latency_ms_median']}ms", flush=True)
    print("saved", out_json)


if __name__ == "__main__":
    main()
