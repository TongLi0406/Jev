"""无车道空间闭环评测（系统 Python）：真值 / 深度 / RGB 小网络 + 同一局部规划器。

    C:\\Python314\\python.exe toycar_space_eval.py --modes oracle,depth --seeds 0-9 --tag space_eval_v1
"""
import argparse
import json
import math
import os
import time

import numpy as np

from toycar_space_env import SpaceEnv, sample_arena, GOAL_RADIUS
from toycar_space_planner import (
    gt_bev, depth_to_bev, plan_local, space_summary, car_to_world, GRID_SHAPE,
)

HERE = os.path.dirname(os.path.abspath(__file__))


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


def drive_episode(mode, seed, rgb_np=None, max_time=40.0, save_trace=False):
    arena = sample_arena(seed)
    env = SpaceEnv(arena=arena, render=True)
    st = env.reset()
    goal = arena["goal"]
    prev_s = 0.0
    i_v = 0.0
    env_rng = np.random.default_rng(7000 + int(seed))
    trace = []
    t0 = time.time()
    last_progress_t = 0.0
    last_x, last_y = env.x, env.y
    end_reason = "timeout"
    safe = False
    min_clr = 99.0
    recover_steps = 0
    recover_dir = 1.0
    homing = False
    while True:
        x, y, yaw = env.x, env.y, env.yaw
        goal_dist = math.hypot(goal[0] - x, goal[1] - y)
        occ_n = 0
        if recover_steps > 0:
            # 所有候选都被堵死时带转向倒车脱困（交替左右打方向，改变航向）
            steer, throttle = recover_dir * 0.8, -0.65
            v_t, clr, ok = -0.08, 0.0, False
            recover_steps -= 1
            homing = False
        elif goal_dist < 0.75:
            # 近目标：直接朝目标点的反馈归位，避免局部弧长过冲/绕圈
            gf, gl = (math.cos(yaw) * (goal[0] - x) + math.sin(yaw) * (goal[1] - y),
                      -math.sin(yaw) * (goal[0] - x) + math.cos(yaw) * (goal[1] - y))
            bearing = math.atan2(gl, gf)
            gain = 2.4 if goal_dist >= 0.5 else 1.1
            steer = float(np.clip(gain * bearing, -1.0, 1.0))
            clr, ok, homing = 1.0, True, True
            if abs(bearing) > 1.15:
                # 目标在侧后方：倒车并朝目标方向修正，避免在最小转弯半径外绕圈
                v_t = -0.06
                throttle = -0.55 if env.v_fwd > -0.045 else (0.0 if env.v_fwd < -0.085 else -0.2)
            else:
                if goal_dist < 0.5:
                    v_t = 0.06
                else:
                    v_t = 0.085 if abs(bearing) < 0.8 else 0.055
                err = v_t - env.v_fwd
                i_v = float(np.clip(i_v + err * env.STEP_DT, -0.3, 0.6))
                ff = 0.72 * v_t / 0.20
                throttle = float(np.clip(ff + 5.0 * err + 6.0 * i_v, -1.0, 1.0))
        else:
            homing = False
            if mode == "oracle":
                occ = gt_bev(arena, x, y, yaw)
                unknown = None
                block_unknown = False
            elif mode == "depth":
                depth = env.render_depth()
                cpos, crot, fovy = env.camera_extrinsics()
                occ, free = depth_to_bev(depth, cpos, crot, env.width, env.height, fovy,
                                         x, y, yaw, noise_sigma=0.004, rng=env_rng)
                unknown = ~(occ | free)
                block_unknown = True
            elif mode == "rgb":
                img = env.render()
                occ = rgb_np.predict(img) if rgb_np is not None else np.zeros(GRID_SHAPE, dtype=bool)
                unknown = None
                block_unknown = False
            else:
                raise ValueError(mode)
            occ_n = int(occ.sum())
            steer, v_t, clr, ok = plan_local(x, y, yaw, goal, occ, unknown,
                                             prev_steer=prev_s, block_unknown=block_unknown)
            if not ok:
                recover_steps = 14
                steer, throttle = recover_dir * 0.9, -0.65
                v_t = -0.08
                last_progress_t = env.time
                last_x, last_y = env.x, env.y
            else:
                err = v_t - env.v_fwd
                i_v = float(np.clip(i_v + err * env.STEP_DT, -0.3, 0.6))
                ff = 0.72 * v_t / 0.20
                throttle = float(np.clip(ff + 5.0 * err + 6.0 * i_v, -1.0, 1.0))
        prev_s = steer if not homing else prev_s
        if save_trace:
            trace.append({"t": round(env.time, 2), "x": round(x, 3), "y": round(y, 3),
                          "yaw": round(yaw, 3), "v": round(env.v_fwd, 3),
                          "steer": round(steer, 2), "v_t": round(v_t, 2),
                          "clr": round(clr, 3), "ok": bool(ok), "homing": bool(homing),
                          "occ": occ_n})
        st, info = env.step(steer, throttle)
        min_clr = min(min_clr, clr if ok else 0.0)
        if info["collision"]:
            end_reason = "collision"
            break
        if info["out_of_bounds"]:
            end_reason = "out_of_bounds"
            break
        if info["reached_goal"]:
            end_reason = "reached_goal"
            safe = True
            break
        if env.time >= max_time:
            end_reason = "timeout"
            break
        # 卡死检测：连续 8 s 几乎没有位移（倒车脱困过程中不计时）
        moved = math.hypot(env.x - last_x, env.y - last_y)
        if moved > 0.30:
            last_progress_t = env.time
            last_x, last_y = env.x, env.y
            recover_dir = 1.0 if prev_s >= 0 else -1.0
            recover_steps = min(recover_steps, 0)
        elif recover_steps == 0 and env.time - last_progress_t > 8.0:
            end_reason = "stalled"
            break
    row = {
        "scene": f"seed{seed}", "mode": mode, "seed": seed,
        "end_reason": end_reason, "safe": bool(safe),
        "time_s": round(env.time, 2), "goal_dist": round(st["goal_dist"], 3),
        "min_clearance_m": round(min_clr, 3),
        "peak_current_A": info.get("peak_current_A"),
        "elapsed_s": round(time.time() - t0, 2),
    }
    if save_trace:
        row["trace"] = trace
    env.close()
    return row


class NumpyCNN:
    """极简 NumPy 前向（权重由 toycar_space_train.py 导出 npz）。"""

    def __init__(self, npz_path):
        d = np.load(npz_path)
        self.layers = []
        for k in range(4):
            self.layers.append((d[f"conv{k}_w"].astype(np.float32),
                                d[f"conv{k}_b"].astype(np.float32)))
        self.fc0_w = d["fc0_w"].astype(np.float32)
        self.fc0_b = d["fc0_b"].astype(np.float32)
        self.fc1_w = d["fc1_w"].astype(np.float32)
        self.fc1_b = d["fc1_b"].astype(np.float32)
        self.n_f = int(d["n_f"][0])
        self.n_l = int(d["n_l"][0])
        self.thresh = float(d["thresh"][0]) if "thresh" in d else 0.5

    @staticmethod
    def _conv(x, w, b, stride=2, pad=1):
        from numpy.lib.stride_tricks import sliding_window_view
        h, ww, c = x.shape
        kh, kw, _, co = w.shape
        xp = np.pad(x, ((pad, pad), (pad, pad), (0, 0)), mode="constant")
        win = sliding_window_view(xp, (kh, kw), axis=(0, 1))[::stride, ::stride]
        ho, wo = win.shape[0], win.shape[1]
        flat = win.transpose(0, 1, 3, 4, 2).reshape(ho * wo, kh * kw * c)
        out = flat @ w.reshape(kh * kw * c, co) + b
        return out.reshape(ho, wo, co)

    def predict(self, img):
        x = np.asarray(img, dtype=np.float32) / 255.0 - 0.5
        for i, (w, b) in enumerate(self.layers):
            x = self._conv(x, w, b, stride=2, pad=1)
            if i < len(self.layers) - 1 or True:
                x = np.maximum(x, 0.0)
        feat = x.reshape(-1)
        h = feat @ self.fc0_w + self.fc0_b
        h = np.maximum(h, 0.0)
        logit = (h @ self.fc1_w + self.fc1_b).reshape(self.n_f, self.n_l)
        prob = 1.0 / (1.0 + np.exp(-np.clip(logit, -20.0, 20.0)))
        return prob > self.thresh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default="oracle,depth")
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--tag", default="space_eval_v1")
    ap.add_argument("--rgb-net", default=None)
    ap.add_argument("--save-trace", action="store_true")
    ap.add_argument("--max-time", type=float, default=40.0)
    args = ap.parse_args()
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    seeds = parse_seeds(args.seeds)
    rgb_np = NumpyCNN(args.rgb_net) if args.rgb_net else None
    out_dir = os.path.join(HERE, "results", "toycar_space")
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for mode in modes:
        print(f"=== mode {mode} seeds {seeds} ===", flush=True)
        for seed in seeds:
            row = drive_episode(mode, seed, rgb_np=rgb_np, max_time=args.max_time,
                                save_trace=args.save_trace)
            rows.append(row)
            print(f"{mode:7s} seed{seed:2d} {row['end_reason']:14s} safe={row['safe']} "
                  f"t={row['time_s']:5.2f}s dist={row['goal_dist']:.2f} clr={row['min_clearance_m']:.2f}",
                  flush=True)
    summary = {
        "tag": args.tag, "modes": modes, "seeds": seeds, "rows": rows,
        "elapsed_s": round(sum(r["elapsed_s"] for r in rows), 2),
    }
    for mode in modes:
        sub = [r for r in rows if r["mode"] == mode]
        summary[f"safe_{mode}"] = sum(1 for r in sub if r["safe"])
        summary[f"n_{mode}"] = len(sub)
        print(f"SUMMARY {mode}: {summary[f'safe_{mode}']}/{summary[f'n_{mode}']} safe")
    with open(os.path.join(out_dir, f"{args.tag}.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("saved", os.path.join(out_dir, f"{args.tag}.json"))


if __name__ == "__main__":
    main()
