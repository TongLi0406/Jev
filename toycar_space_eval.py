"""无车道空间闭环评测（系统 Python）：真值 / 深度（360° 记忆）/ 旧深度 / RGB 小网络 + 局部规划器。

    C:\\Python314\\python.exe toycar_space_eval.py --modes oracle,depth --seeds 0-19 --tag space_eval_v2 --max-time 75

第二阶段（depth）：
- 出发前云台物理转满 360° 做深度预扫描（12 视角），投影到持久世界占据/自由地图；
- 行驶中每步把当前视角深度继续写入记忆；规划直接在世界地图上评估前进+倒车候选弧；
- 倒车前停在原地把相机转到车后（后视），倒车全程用后视深度更新记忆并保持云台朝后；
- 右转（规划持续请求右打舵）前停稳，相机先看左 60° 再看右 60° 再回正（左/右视角也写入记忆）。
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
from toycar_space_memory import WorldMemory, plan_memory, build_nav_field, follow_nav

HERE = os.path.dirname(os.path.abspath(__file__))
NOISE_SIGMA = 0.004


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


def _wrap_pi(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _update_memory(env, mem, rng, noise_sigma=NOISE_SIGMA):
    depth = env.render_depth()
    cpos, crot, fovy = env.camera_extrinsics()
    mem.update(depth, cpos, crot, env.width, env.height, fovy,
               car_xy=(env.x, env.y), noise_sigma=noise_sigma, rng=rng)


def _look_sequence(env, mem, rng, angles):
    """停稳时依次转动云台到各相对角，每个视角深度都写入记忆。"""
    for a in angles:
        env.pan_to(a, speed=1.0, tol=0.055)
        _update_memory(env, mem, rng)


def _settle_stop(env, max_steps=4, steer=0.0, pan=0.0):
    """收油门滑行到停稳（摩擦下约 2 步 / 5 cm 内停下）。"""
    for _ in range(max_steps):
        if abs(env.v_fwd) < 0.025:
            break
        env.step(steer, 0.0, pan=pan)


def drive_episode(mode, seed, rgb_np=None, max_time=40.0, save_trace=False):
    arena = sample_arena(seed)
    env = SpaceEnv(arena=arena, render=True)
    st = env.reset()
    goal = arena["goal"]
    use_mem = (mode == "depth")
    env_rng = np.random.default_rng(7000 + int(seed))
    mem = WorldMemory() if use_mem else None
    trace = []
    t0 = time.time()
    last_progress_t = 0.0
    last_x, last_y = env.x, env.y
    end_reason = "timeout"
    safe = False
    min_clr = 99.0
    recover_steps = 0
    recover_dir = 1.0
    recover_steer = 0.8
    homing = False
    prev_s = 0.0
    i_v = 0.0
    prev_dir = 1
    last_exec_dir = 1
    right_streak = 0
    right_armed = True
    look_cooldown_until = -99.0
    n_looks = 0
    n_reverse = 0
    scan_time_s = 0.0
    nav_field = None
    nav_age = 0
    rev_commit_steps = 0
    rev_steer = 0.0

    # ---- 出发前先「环视一圈」：云台物理转满 360° 深度预扫描并写入记忆 ----
    if use_mem:
        t_scan = env.time
        views = env.scan_panorama(n_views=12)
        for v in views:
            mem.update(v["depth"], v["cam_pos"], v["cam_rot"], env.width, env.height,
                       v["fovy"], car_xy=(v["x"], v["y"]),
                       noise_sigma=NOISE_SIGMA, rng=env_rng)
        scan_time_s = round(env.time - t_scan, 2)
        nav_field = build_nav_field(mem, goal)
        last_progress_t = env.time
        last_x, last_y = env.x, env.y

    while True:
        x, y, yaw = env.x, env.y, env.yaw
        goal_dist = math.hypot(goal[0] - x, goal[1] - y)
        occ_n = 0
        plan_round = 0
        direction = 1
        kind = "none"
        throttle = None
        if use_mem:
            # 当前视角深度持续写入记忆（前视/后视/侧视都进同一张世界地图）
            _update_memory(env, mem, env_rng)
            occ_n = int(mem.occ.sum())
            nav_age += 1
            if nav_age % 8 == 0:
                nav_field = build_nav_field(mem, goal)

        if recover_steps > 0:
            # 所有候选都被堵死时带转向倒车脱困（记忆模式下会先转后视）
            rev_commit_steps = 0
            direction = -1
            steer = recover_steer if use_mem else recover_dir * 0.8
            v_t = -0.07 if use_mem else -0.08
            throttle = -0.55 if use_mem else -0.65
            clr, ok, homing, kind = 0.0, False, False, "recover"
            recover_steps -= 1
        elif goal_dist < 0.75:
            # 近目标：直接朝目标点的反馈归位，避免局部弧长过冲/绕圈
            rev_commit_steps = 0
            gf, gl = (math.cos(yaw) * (goal[0] - x) + math.sin(yaw) * (goal[1] - y),
                      -math.sin(yaw) * (goal[0] - x) + math.cos(yaw) * (goal[1] - y))
            bearing = math.atan2(gl, gf)
            gain = 2.4 if goal_dist >= 0.5 else 1.1
            steer = float(np.clip(gain * bearing, -1.0, 1.0))
            clr, ok, homing, kind = 1.0, True, True, "homing"
            if abs(bearing) > 1.15:
                # 目标在侧后方：倒车并朝目标方向修正，避免在最小转弯半径外绕圈
                v_t = -0.06
                direction = -1
                throttle = -0.55 if env.v_fwd > -0.045 else (0.0 if env.v_fwd < -0.085 else -0.2)
            else:
                if use_mem:
                    v_t = 0.09 if goal_dist < 0.5 else (0.12 if abs(bearing) < 0.8 else 0.075)
                else:
                    v_t = 0.06 if goal_dist < 0.5 else (0.085 if abs(bearing) < 0.8 else 0.055)
                direction = 1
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
                occ_n = int(occ.sum())
                steer, v_t, clr, ok = plan_local(x, y, yaw, goal, occ, unknown,
                                                 prev_steer=prev_s, block_unknown=block_unknown)
                kind = "plan"
            elif mode == "depth_nomem":
                depth = env.render_depth()
                cpos, crot, fovy = env.camera_extrinsics()
                occ, free = depth_to_bev(depth, cpos, crot, env.width, env.height, fovy,
                                         x, y, yaw, noise_sigma=NOISE_SIGMA, rng=env_rng)
                unknown = ~(occ | free)
                block_unknown = True
                occ_n = int(occ.sum())
                steer, v_t, clr, ok = plan_local(x, y, yaw, goal, occ, unknown,
                                                 prev_steer=prev_s, block_unknown=block_unknown)
                kind = "plan"
            elif mode == "rgb":
                img = env.render()
                occ = rgb_np.predict(img) if rgb_np is not None else np.zeros(GRID_SHAPE, dtype=bool)
                unknown = None
                block_unknown = False
                occ_n = int(occ.sum())
                steer, v_t, clr, ok = plan_local(x, y, yaw, goal, occ, unknown,
                                                 prev_steer=prev_s, block_unknown=block_unknown)
                kind = "plan"
            elif mode == "depth":
                if rev_commit_steps > 0:
                    # 倒车脱困承诺：连续倒几拍再重新跟随路径，避免一格前进/倒车抖动
                    direction = -1
                    steer, v_t, clr = rev_steer, -0.08, 0.0
                    ok, plan_round, kind = True, 0, "reverse_commit"
                else:
                    follow = follow_nav(x, y, yaw, mem, nav_field)
                    if follow.get("ok"):
                        ok, steer, v_t, clr = True, follow["steer"], follow["v_t"], follow["clr"]
                        direction, plan_round, kind = 1, int(follow["round"]), "follow"
                    else:
                        res = plan_memory(x, y, yaw, goal, mem, prev_steer=prev_s,
                                          prev_dir=prev_dir, nav_field=nav_field)
                        ok = bool(res["ok"])
                        steer, v_t, clr = res["steer"], res["v_t"], res["clr"]
                        direction = int(res["direction"])
                        plan_round = int(res["round"])
                        kind = "plan"
                        if ok and direction < 0:
                            rev_commit_steps = 5
                            rev_steer = float(steer)
                        if not ok:
                            # 无解：应急倒车脱困（倒车前仍先转后视）
                            direction = -1
                            recover_steps = 10
                            recover_steer = 0.8 if prev_s >= 0 else -0.8
                            steer, v_t, clr = recover_steer, -0.07, 0.0
                            throttle = -0.55
                            kind = "escape"
            else:
                raise ValueError(mode)

            if not ok and mode in ("oracle", "depth_nomem", "rgb"):
                recover_steps = 14
                recover_dir = 1.0 if prev_s >= 0 else -1.0
                recover_steer = recover_dir * 0.9
                steer, throttle = recover_steer, -0.65
                v_t = -0.08
                direction = -1
                kind = "recover"
                last_progress_t = env.time
                last_x, last_y = env.x, env.y

        # ---- 主动视觉调度（第二阶段）：运动方向与相机朝向对齐；右转先看左再看右 ----
        pan_cmd = 0.0
        if use_mem:
            want_pan = math.pi if direction < 0 else 0.0
            if abs(_wrap_pi(env.pan - want_pan)) > 0.12:
                # 倒车 -> 先把相机转到车后；恢复前进 -> 先转回车头
                _settle_stop(env)
                _look_sequence(env, mem, env_rng, [want_pan])
                prev_dir = direction
                last_progress_t = env.time
                last_x, last_y = env.x, env.y
                continue
            if kind in ("plan", "follow") and direction > 0:
                if steer < -0.32:
                    right_streak += 1
                else:
                    right_streak = 0
                if steer >= -0.12:
                    right_armed = True
                if (right_armed and right_streak >= 2 and not homing
                        and env.time > scan_time_s + 3.0
                        and env.time > look_cooldown_until and v_t > 0.0):
                    # 右转前：停稳，先看左 60° 再看右 60° 再回正，侧视深度写入记忆
                    _settle_stop(env)
                    _look_sequence(env, mem, env_rng, [1.05, -1.05, 0.0])
                    right_armed = False
                    right_streak = 0
                    look_cooldown_until = env.time + 3.5
                    n_looks += 1
                    last_progress_t = env.time
                    last_x, last_y = env.x, env.y
                    continue
            else:
                right_streak = 0
            if direction != last_exec_dir:
                i_v = 0.0
            pan_cmd = env.pan_cmd_toward(want_pan)
            if direction < 0:
                n_reverse += 1

        if throttle is None:
            if direction < 0:
                err = v_t - env.v_fwd
                i_v = float(np.clip(i_v + err * env.STEP_DT, -0.25, 0.25))
                throttle = float(np.clip(2.5 * err + 4.0 * i_v, -0.65, 0.65))
            else:
                err = v_t - env.v_fwd
                i_v = float(np.clip(i_v + err * env.STEP_DT, -0.3, 0.6))
                ff = 0.72 * v_t / 0.20
                throttle = float(np.clip(ff + 5.0 * err + 6.0 * i_v, -1.0, 1.0))

        prev_dir = direction
        last_exec_dir = direction
        prev_s = steer if not homing else prev_s
        if save_trace:
            trace.append({
                "t": round(env.time, 2), "x": round(x, 3), "y": round(y, 3),
                "yaw": round(yaw, 3), "v": round(env.v_fwd, 3),
                "steer": round(steer, 2), "v_t": round(v_t, 2),
                "clr": round(clr, 3), "ok": bool(ok), "homing": bool(homing),
                "occ": occ_n, "pan": round(env.pan, 2), "dir": int(direction),
                "kind": kind, "round": int(plan_round),
                "mem_occ": int(mem.occ.sum()) if mem is not None else 0,
                "looks": int(n_looks),
            })
        if use_mem and kind == "reverse_commit" and rev_commit_steps > 0:
            rev_commit_steps -= 1
        st, info = env.step(steer, throttle, pan=pan_cmd)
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
        # 卡死检测：连续 8 s 几乎没有位移（倒车脱困/转头观察期间不计时）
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
        "scan_time_s": scan_time_s,
        "n_looks": int(n_looks),
        "pan_views": int(mem.n_views) if mem is not None else 0,
        "reverse_steps": int(n_reverse),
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
    ap.add_argument("--tag", default="space_eval_v2")
    ap.add_argument("--rgb-net", default=None)
    ap.add_argument("--save-trace", action="store_true")
    ap.add_argument("--max-time", type=float, default=70.0)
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
            extra = ""
            if mode == "depth":
                extra = (f" scan={row['scan_time_s']:.1f}s looks={row['n_looks']} "
                         f"rev={row['reverse_steps']} views={row['pan_views']}")
            print(f"{mode:10s} seed{seed:2d} {row['end_reason']:14s} safe={row['safe']} "
                  f"t={row['time_s']:5.2f}s dist={row['goal_dist']:.2f} "
                  f"clr={row['min_clearance_m']:.2f}{extra}", flush=True)
    summary = {
        "tag": args.tag, "modes": modes, "seeds": seeds, "rows": rows,
        "max_time_s": args.max_time,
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
