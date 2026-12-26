"""无车道空间第三阶段：可复用的空间记忆会话（高层离散选项 + 低层记忆安全执行 + 文本摘要）。

系统 Python（MuJoCo）侧组件，供：
- 专家数据采集 / 专家高层基线评测（toycar_space_collect.py，直接调用本类）
- Jev 闭环评测服务器（toycar_space_server.py，包装本类为 JSON-lines 服务）

高层每 0.3 s 选择一个方向选项（7 个方向，见 toycar_space_choices.py）；低层把选项映射为
车体前方 0.55–0.80 m 的世界目标点，用纯追踪连续打舵，并在 360° 深度记忆上做 0.50 m 短弧
安全校验（必要时改用最近安全转向/记忆弧规划/倒车脱困）。距终点 <0.75 m 后自动进入
第二阶段视觉伺服归位并停到目标点内。
"""
import math

import numpy as np

from toycar_space_env import SpaceEnv, sample_arena, GOAL_RADIUS
import toycar_space_memory as space_mem
from toycar_space_memory import (
    WorldMemory, plan_memory, build_nav_field, follow_nav, pure_pursuit,
    dilate_world, world_clearance, sample_world, _arc_points_dir, nav_path,
    SAFE_RADIUS,
)
from toycar_space_planner import CAND_STEERS, car_to_world, obstacle_mask
from toycar_space_choices import OPTION_KEYS, OPTION_TARGETS, bin_steer

NOISE_SIGMA = 0.004
DECISION_STEPS = 3          # 每个高层选项执行 3 个 0.1 s 低层控制步
DOCK_DIST = 0.75            # 进入该距离后交给低层视觉伺服归位
# 动态场景 TTC 刹停规则（仅 dynamic_map + guard）：预测命中自车前方走廊或 TTC 过短即停车让行
TTC_BRAKE_S = 3.0           # 相对自车 TTC ≤ 该值（s）则刹停
TTC_BRAKE_NEAR_M = 0.95     # 动态目标贴近该距离（m）且在前方/侧前方也刹停
TTC_BRAKE_HORIZON_S = 0.9   # 沿目标速度前推检查自车走廊的时长（s）
TTC_BRAKE_HOLD_S = 0.6      # 危险消失后的短保持，避免点刹/立即起步抖动
TTC_BRAKE_LAT_M = 0.45      # 前方走廊半宽（车体半宽 + 余量）
TTC_BRAKE_FWD_M = 1.15      # 前方走廊长度
TTC_VERIFY_CLEAR_M = 1.8    # 刹停释放前需左右观察确认该范围内无动态目标
TTC_VERIFY_COOLDOWN_S = 1.0 # 等待期间每 1 s 重新左右观察一次
SECTORS = [
    (0, "正前"), (45, "左前"), (90, "正左"), (135, "左后"),
    (180, "正后"), (-135, "右后"), (-90, "正右"), (-45, "右前"),
]


def _wrap_pi(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _wrap_deg(a):
    return (a + 180.0) % 360.0 - 180.0


def _sector_label(angle_deg):
    a = _wrap_deg(float(angle_deg))
    best = min(SECTORS, key=lambda s: abs(_wrap_deg(a - s[0])))
    return best[1]


class SpaceSession:
    """单个无车道场地上的空间记忆交互会话。"""

    def __init__(self, seed, max_time=80.0, guard=True, noise_sigma=NOISE_SIGMA,
                 look_around=True, seed_rng=None, arena=None, map_prior=None,
                 dynamic_map=None, ttc_brake=True):
        self.arena = arena if arena is not None else sample_arena(int(seed))
        self.seed = int(self.arena.get("seed", seed))
        self.map_prior = (bool(self.arena.get("map_prior", False))
                          if map_prior is None else bool(map_prior))
        self.dynamic_map = (bool(self.arena.get("dynamic_map", False))
                            if dynamic_map is None else bool(dynamic_map))
        self.ttc_brake_enabled = bool(ttc_brake)
        self.max_time = float(max_time)
        self.guard = bool(guard)
        self.noise_sigma = float(noise_sigma)
        self.look_around = bool(look_around)
        # 世界记忆地图范围随场地切换（默认 5.8×3.4 m；长路线/微型城市场地自带 map_bounds）
        mb = self.arena.get("map_bounds") or space_mem.DEFAULT_MAP_BOUNDS
        space_mem.set_map_bounds(*mb)
        self.map_x0, self.map_x1, self.map_y0, self.map_y1 = [float(v) for v in mb]
        self.map_res = float(space_mem.MAP_RES)
        self.map_nx, self.map_ny = int(space_mem.MAP_NX), int(space_mem.MAP_NY)
        self.env = SpaceEnv(arena=self.arena, render=True)
        self.st = self.env.reset()
        self.goal = self.arena["goal"]
        self.rng = np.random.default_rng(int(seed_rng if seed_rng is not None else 7000 + self.seed))
        self.mem = WorldMemory(dynamic=self.dynamic_map)
        if self.map_prior:
            self._seed_map_prior()

        # 出发前环视一圈：真实云台转满 360° 写入 12 帧深度记忆
        t_scan = self.env.time
        self.scan_views = self.env.scan_panorama(n_views=12)
        for v in self.scan_views:
            self.mem.update(v["depth"], v["cam_pos"], v["cam_rot"], self.env.width,
                            self.env.height, v["fovy"], car_xy=(v["x"], v["y"]),
                            noise_sigma=self.noise_sigma, rng=self.rng,
                            now=float(v.get("t", 0.0)), scan=True)
        self.scan_time_s = round(self.env.time - t_scan, 2)
        self.nav_field = build_nav_field(self.mem, self.goal)

        # 低层/主动视觉状态
        self.nav_age = 0
        self.prev_s = 0.0
        self.prev_dir = 1
        self.i_v = 0.0
        self.right_streak = 0
        self.right_armed = True
        self.look_cooldown_until = -99.0
        self.n_looks = 0
        self.n_reverse_steps = 0
        self.guard_overrides = 0
        self.ttc_brake_events = 0
        self.ttc_brake_steps = 0
        self.ttc_brake_active = False
        self.ttc_hold_until = -1.0
        self.ttc_verify_pending = False
        self.ttc_verify_cooldown_until = -1.0
        self.ttc_verify_looks = 0
        self.docking_steps = 0
        self.docking = False
        self.fresh_memory = True
        self.min_clr = 99.0
        self.last_progress_t = self.env.time
        self.last_x, self.last_y = self.env.x, self.env.y
        self.end_reason = None
        self.peak_current = 0.0
        self._decision_cache = None
        self._last_info = {"peak_current_A": 0.0}
        self.n_steps = 0
        self.n_decisions = 0

    def _seed_map_prior(self):
        """长路线城市地图先验：把场地里静态建筑/边界墙写入世界记忆（相当于已知城市地图），
        随机小障碍不在先验里，仍需 360° 深度相机实际观测后才进入记忆。"""
        xs = self.map_x0 + (np.arange(self.map_nx, dtype=np.float32) + 0.5) * self.map_res
        ys = self.map_y0 + (np.arange(self.map_ny, dtype=np.float32) + 0.5) * self.map_res
        XX, YY = np.meshgrid(xs, ys, indexing="ij")
        static = [ob for ob in self.arena["obstacles"]
                  if ob.get("building") or ob.get("wall") or ob.get("prior")]
        occ = np.zeros((self.map_nx, self.map_ny), dtype=bool)
        if static:
            occ = obstacle_mask({"obstacles": static}, XX, YY, margin=0.0)
        self.mem.seed_static(occ)
        self.mem.free |= ~occ
        self.mem.free &= ~self.mem.occ

    # ---------------- basic helpers ----------------
    def close(self):
        try:
            self.env.close()
        except Exception:  # noqa: BLE001
            pass

    def terminal(self):
        return self.end_reason is not None

    def _wrap_pan_ok(self, target, tol=0.12):
        return abs(_wrap_pi(self.env.pan - float(target))) <= tol

    def _update_memory(self):
        depth = self.env.render_depth()
        cpos, crot, fovy = self.env.camera_extrinsics()
        self.mem.update(depth, cpos, crot, self.env.width, self.env.height, fovy,
                        car_xy=(self.env.x, self.env.y), noise_sigma=self.noise_sigma,
                        rng=self.rng, now=self.env.time,
                        ego=(self.env.x, self.env.y, self.env.yaw, self.env.v_fwd))
        self.nav_age += 1
        # 动态场景每 0.3 s 决策都重建导航势场；静态场景保持每 8 次更新重建
        if self.dynamic_map or self.nav_age % 8 == 0:
            self.nav_field = build_nav_field(self.mem, self.goal)
        self.fresh_memory = True

    def _ensure_memory(self):
        if not self.fresh_memory:
            self._update_memory()

    def _settle_stop(self, max_steps=4):
        for _ in range(max_steps):
            if abs(self.env.v_fwd) < 0.025:
                break
            _st, info = self.env.step(0.0, 0.0, pan=0.0)
            self._last_info = info
            self._fresh_after_step()

    def _look_sequence(self, angles):
        for a in angles:
            self.env.pan_to(a, speed=1.0, tol=0.055)
            self._update_memory()

    def _reset_progress(self):
        self.last_progress_t = self.env.time
        self.last_x, self.last_y = self.env.x, self.env.y

    def _fresh_after_step(self):
        self.fresh_memory = False
        self._decision_cache = None

    def _check_arc(self, x, y, yaw, steer, direction, length, block, clr_field, unknown):
        pts = _arc_points_dir(steer, direction=direction, length=length)
        arr = np.asarray(pts, dtype=np.float32)
        wxs, wys = car_to_world(x, y, yaw, arr[:, 0], arr[:, 1])
        ix = np.floor((wxs - self.map_x0) / self.map_res).astype(np.int32)
        iy = np.floor((wys - self.map_y0) / self.map_res).astype(np.int32)
        inb = (ix >= 0) & (ix < self.map_nx) & (iy >= 0) & (iy < self.map_ny)
        if not np.all(inb):
            return False, 0.0, 1.0
        if np.any(block[ix, iy]):
            return False, 0.0, 1.0
        clr = float(np.min(clr_field[ix, iy]))
        unk_vals, _ = sample_world(unknown, wxs, wys, default=False)
        return True, clr, float(unk_vals.mean())

    def _dynamic_clear_around(self, x, y):
        """刹停释放前的安全确认：1.8 m 内是否还有近期观测到的动态轨迹。"""
        now = self.env.time
        for tr in self.mem.tracks:
            if now - float(tr.get("last_seen", -99.0)) > 0.75:
                continue
            if math.hypot(float(tr["x"]) - x, float(tr["y"]) - y) <= TTC_VERIFY_CLEAR_M:
                return False
        return True

    def _ttc_brake_needed(self, x, y, yaw, now):
        """动态场景 TTC 刹停规则（仅 dynamic_map + guard 生效）。

        对记忆里的动态轨迹（0.9 s 内观测到）计算：
        1) 相对自车 TTC：closing = -(r·(v_obj-v_ego))/|r|，TTC=(|r|-R车-R物)/closing；
           TTC ≤ TTC_BRAKE_S 即视为危险；
        2) 沿目标速度前推 0~0.9 s，若进入自车前方走廊（长 1.15 m、半宽 0.45 m）也危险
           （覆盖横穿/静止人这类 TTC 不稳的情况）；
        3) 动态目标贴近 ≤0.95 m 且位于前方/侧前方也危险。
        危险出现后输出停车指令，并在危险消失后保持 TTC_BRAKE_HOLD_S 再释放。
        """
        if not (self.dynamic_map and self.guard and self.ttc_brake_enabled
                and getattr(self.mem, "dynamic_enabled", False)):
            return False, None
        tracks = [t for t in self.mem.tracks
                  if now - float(t.get("last_seen", -99.0)) <= 0.9]
        if not tracks:
            return False, None
        c, s = math.cos(yaw), math.sin(yaw)
        v_ego = max(float(self.env.v_fwd), 0.0)
        evx, evy = v_ego * c, v_ego * s
        hazard = False
        info = None
        for tr in tracks:
            dx = float(tr["x"]) - x
            dy = float(tr["y"]) - y
            dist = math.hypot(dx, dy)
            if dist > 2.2:
                continue
            fwd = c * dx + s * dy
            left = -s * dx + c * dy
            vx, vy = float(tr["vx"]), float(tr["vy"])
            rvx, rvy = vx - evx, vy - evy
            closing = -(dx * rvx + dy * rvy) / max(dist, 1e-4)
            clr = max(0.0, dist - 0.12 - float(tr.get("radius", 0.10)))
            ttc = (clr / closing) if closing > 0.02 else None
            h = bool(ttc is not None and ttc <= TTC_BRAKE_S)
            if not h:
                for dt in (0.0, 0.3, 0.6, 0.9):
                    fx = dx + vx * dt
                    fy = dy + vy * dt
                    pf = c * fx + s * fy
                    pl = -s * fx + c * fy
                    if -0.10 <= pf <= TTC_BRAKE_FWD_M and abs(pl) <= TTC_BRAKE_LAT_M:
                        h = True
                        break
            if (not h and dist <= TTC_BRAKE_NEAR_M and fwd >= -0.15
                    and abs(left) <= 0.65):
                h = True
            if h:
                hazard = True
                cand = {"dist": round(dist, 2), "fwd": round(fwd, 2),
                        "left": round(left, 2), "ttc": (None if ttc is None else round(ttc, 2))}
                if info is None or dist < info["dist"]:
                    info = cand
        if hazard:
            self.ttc_hold_until = max(self.ttc_hold_until, now + TTC_BRAKE_HOLD_S)
        brake = bool(hazard or (now < self.ttc_hold_until))
        return brake, info

    def _guard_steer(self, s_ref):
        """在记忆地图上校验 0.50 m 前瞻弧；被挡时选安全转向，返回字典或 None。

        正常半径档（0.18 m）仍取最近安全转向；降级档（0.15 m）取安全转向区间的中部，
        避免在窄街道里贴着禁区边界打方向、下一步所有弧都被判死而原地倒车死锁。
        """
        x, y, yaw = self.env.x, self.env.y, self.env.yaw
        occ = self.mem.occ
        unknown = ~self.mem.known()
        clr_field = world_clearance(occ)
        block = dilate_world(occ, SAFE_RADIUS)
        ok, clr, unk = self._check_arc(x, y, yaw, s_ref, 1, 0.50, block, clr_field, unknown)
        if ok:
            return {"ok": True, "steer": float(s_ref), "clr": clr, "unk": unk,
                    "round": 0, "override": False, "block": block,
                    "clr_field": clr_field, "unknown": unknown}
        for rnd, rad in enumerate((SAFE_RADIUS, 0.15)):
            blk = block if rnd == 0 else dilate_world(occ, rad)
            safe = []
            for cand in sorted(CAND_STEERS, key=lambda a: abs(a - s_ref)):
                ok2, clr2, unk2 = self._check_arc(x, y, yaw, cand, 1, 0.50,
                                                  blk, clr_field, unknown)
                if not ok2:
                    continue
                if rnd == 0:
                    return {"ok": True, "steer": float(cand), "clr": clr2, "unk": unk2,
                            "round": rnd, "override": True, "block": blk,
                            "clr_field": clr_field, "unknown": unknown}
                safe.append((cand, clr2, unk2))
            if safe:
                mid = 0.5 * (safe[0][0] + safe[-1][0])
                cand, clr2, unk2 = min(safe, key=lambda t: (abs(t[0] - mid), -t[1]))
                return {"ok": True, "steer": float(cand), "clr": clr2, "unk": unk2,
                        "round": rnd, "override": True, "block": blk,
                        "clr_field": clr_field, "unknown": unknown}
        return None

    def _speed_for_steer(self, steer, info, s_ref):
        x, y, yaw = self.env.x, self.env.y, self.env.yaw
        ok_l, clr_l, unk_l = self._check_arc(
            x, y, yaw, steer, 1, 0.90, info["block"], info["clr_field"], info["unknown"])
        clr_use = clr_l if ok_l else info["clr"]
        unk_use = unk_l if ok_l else info["unk"]
        v_t = 0.17
        if not ok_l:
            v_t = 0.10
        if info["round"] > 0:
            v_t = min(v_t, 0.08)
        if clr_use < 0.24:
            v_t = min(v_t, 0.12)
        if abs(steer) > 0.8:
            v_t = min(v_t, 0.10)
        if unk_use > 0.6:
            v_t = min(v_t, 0.14)
        return float(v_t), float(clr_use)

    def _forward_throttle(self, v_t):
        err = v_t - self.env.v_fwd
        self.i_v = float(np.clip(self.i_v + err * self.env.STEP_DT, -0.3, 0.6))
        ff = 0.72 * v_t / 0.20
        return float(np.clip(ff + 5.0 * err + 6.0 * self.i_v, -1.0, 1.0))

    def _reverse_throttle(self, v_t):
        err = v_t - self.env.v_fwd
        self.i_v = float(np.clip(self.i_v + err * self.env.STEP_DT, -0.25, 0.25))
        return float(np.clip(2.5 * err + 4.0 * self.i_v, -0.65, 0.65))

    def _handle_terminal(self, info):
        if info.get("ped_contact"):
            self.end_reason = "pedestrian_collision"
        elif info.get("collision"):
            self.end_reason = "collision"
        elif info.get("out_of_bounds"):
            self.end_reason = "out_of_bounds"
        elif info.get("reached_goal"):
            self.end_reason = "reached_goal"
        elif self.env.time >= self.max_time:
            self.end_reason = "timeout"
        self.peak_current = max(self.peak_current, float(info.get("peak_current_A", 0.0)))
        if self.end_reason is not None:
            return True
        if self.ttc_brake_active:
            # 停车让行期间不计入“原地卡死”超时，由 max_time 兜底
            self.last_progress_t = self.env.time
            return False
        moved = math.hypot(self.env.x - self.last_x, self.env.y - self.last_y)
        if moved > 0.30:
            self._reset_progress()
        elif self.env.time - self.last_progress_t > 10.0:
            self.end_reason = "stalled"
            return True
        return False

    def _track_clearance(self, clr):
        if clr is not None:
            self.min_clr = min(self.min_clr, float(clr))

    # ---------------- spatial summary / state text ----------------
    def _ray_length(self, x, y, ang_world, max_len=2.5, step=0.04):
        c, s = math.cos(ang_world), math.sin(ang_world)
        n = int(max_len / step)
        for k in range(1, n + 1):
            d = k * step
            ix = int(math.floor((x + d * c - self.map_x0) / self.map_res))
            iy = int(math.floor((y + d * s - self.map_y0) / self.map_res))
            if ix < 0 or ix >= self.map_nx or iy < 0 or iy >= self.map_ny:
                return (k - 1) * step
            if self.mem.occ[ix, iy]:
                return (k - 1) * step
        return max_len

    def spatial_features(self):
        x, y, yaw = self.env.x, self.env.y, self.env.yaw
        sectors = []
        for ang, label in SECTORS:
            ray = self._ray_length(x, y, yaw + math.radians(ang))
            sectors.append({"angle": int(ang), "label": label,
                            "ray_m": round(float(ray), 2), "obs_m": None})
        # 扇区最近障碍 + 最近障碍列表
        ij = np.argwhere(self.mem.occ)
        nearest = []
        if len(ij):
            ox = self.map_x0 + (ij[:, 0] + 0.5) * self.map_res
            oy = self.map_y0 + (ij[:, 1] + 0.5) * self.map_res
            dx = ox - x
            dy = oy - y
            dist = np.hypot(dx, dy)
            c, s = math.cos(yaw), math.sin(yaw)
            fwd = c * dx + s * dy
            left = -s * dx + c * dy
            bearing = np.degrees(np.arctan2(left, fwd))
            within = dist <= 2.0
            for idx in np.where(within)[0]:
                label = _sector_label(bearing[idx])
                for sec in sectors:
                    if sec["label"] == label:
                        d = float(dist[idx])
                        if sec["obs_m"] is None or d < sec["obs_m"]:
                            sec["obs_m"] = round(d, 2)
                        break
            near = np.where(dist <= 1.6)[0]
            order = near[np.argsort(dist[near])]
            for idx in order:
                b = float(bearing[idx])
                # 角度间隔 >35° 才另列，避免同一障碍表面重复
                if any(abs(_wrap_deg(b - n["bearing"])) < 35.0 for n in nearest):
                    continue
                nearest.append({"bearing": round(b, 1),
                                "label": _sector_label(b),
                                "dist": round(float(dist[idx]), 2)})
                if len(nearest) >= 3:
                    break
        return {"sectors": sectors, "nearest": nearest}

    def goal_relative(self):
        x, y, yaw = self.env.x, self.env.y, self.env.yaw
        dx, dy = self.goal[0] - x, self.goal[1] - y
        dist = math.hypot(dx, dy)
        c, s = math.cos(yaw), math.sin(yaw)
        gf = c * dx + s * dy
        gl = -s * dx + c * dy
        bearing = math.degrees(math.atan2(gl, gf))
        return float(dist), float(bearing), _sector_label(bearing)

    def spatial_summary(self):
        """记忆地图上的 7 个候选方向评估 + 记忆路径引导（状态文本与轻量决策特征共用同一份结果）。

        候选选项沿车头到 0.8 m 目标点直线采样 4 点：路径最小净空、目标净空、目标导航势能、
        势能改善量（当前势能 - 目标点势能）、目标距离缩短量、路径平均势能。
        """
        x, y, yaw = self.env.x, self.env.y, self.env.yaw
        goal_dist, _, _ = self.goal_relative()
        clr = world_clearance(self.mem.occ)
        nav = self.nav_field
        gx, gy = float(self.goal[0]), float(self.goal[1])

        def sample(arr, px, py):
            ix = int(np.clip((px - self.map_x0) / self.map_res, 0, self.map_nx - 1))
            iy = int(np.clip((py - self.map_y0) / self.map_res, 0, self.map_ny - 1))
            return float(arr[ix, iy])

        cur_nav = sample(nav, x, y)
        if not math.isfinite(cur_nav) or cur_nav > 29.0:
            cur_nav = 30.0
        options = []
        for key in OPTION_KEYS:
            fwd_t, left_t = OPTION_TARGETS[key]
            tx, ty = car_to_world(x, y, yaw, fwd_t, left_t)
            clr_samples = []
            nav_samples = []
            for frac in (0.25, 0.5, 0.75, 1.0):
                px = x + (tx - x) * frac
                py = y + (ty - y) * frac
                clr_samples.append(sample(clr, px, py))
                nv = sample(nav, px, py)
                nav_samples.append(nv if math.isfinite(nv) and nv <= 29.0 else 30.0)
            nav_target = nav_samples[-1]
            options.append({
                "key": key,
                "min_clr_path": min(clr_samples),
                "clr_target": clr_samples[-1],
                "nav_target": nav_target,
                "nav_gain": max(-30.0, min(30.0, cur_nav - nav_target)),
                "goal_prog": goal_dist - math.hypot(tx - gx, ty - gy),
                "nav_mean": sum(nav_samples) / len(nav_samples),
            })
        # 记忆连通方向（全局导航势场路径的前视点方位与剩余路径长度；不是专家安全修正后的舵角）
        pp = pure_pursuit(nav, x, y, yaw, lookahead=0.45, gain=2.0)
        if pp.get("ok") and float(pp.get("target_fwd", 0.0)) >= -0.05:
            pp_item = {"ok": True, "bearing": float(pp.get("bearing", 0.0)),
                       "path_len": float(pp.get("path_len", 10.0))}
        else:
            pp_item = {"ok": False, "bearing": 0.0, "path_len": 10.0}
        return {"cur_nav": cur_nav, "options": options, "pp": pp_item}

    def rich_features(self, summary=None):
        """可选方向评估特征：供轻量「空间决策模型」使用的主感知特征（不含专家转向/导航路径方向）。

        - 基础：车速、目标距离、目标方位 sin/cos；
        - 360° 记忆：8 扇区射线可通行/最近障碍 + 最近 3 个障碍(距离/方位)；
        - 7 个候选选项：沿候选目标点采样路径的最小净空、目标净空、目标导航势能、
          势能改善量、目标点相对当前的目标距离缩短量、路径平均势能。
        """
        x, y, yaw = self.env.x, self.env.y, self.env.yaw
        goal_dist, goal_bearing, _ = self.goal_relative()
        feat = self.spatial_features()
        summary = summary if summary is not None else self.spatial_summary()
        vals = [float(self.env.v_fwd), float(goal_dist),
                math.sin(math.radians(goal_bearing)),
                math.cos(math.radians(goal_bearing))]
        for sec in feat["sectors"]:
            vals.extend([float(sec["ray_m"]),
                         float(sec["obs_m"]) if sec["obs_m"] is not None else 2.0])
        for i in range(3):
            if i < len(feat["nearest"]):
                n = feat["nearest"][i]
                vals.extend([float(n["dist"]), math.radians(float(n["bearing"])) / math.pi])
            else:
                vals.extend([2.0, 0.0])
        for opt in summary["options"]:
            vals.extend([opt["min_clr_path"], opt["clr_target"], opt["nav_target"],
                         opt["nav_gain"], opt["goal_prog"], opt["nav_mean"]])
        pp = summary["pp"]
        if pp["ok"]:
            bear = pp["bearing"]
            vals.extend([1.0, math.sin(bear), math.cos(bear),
                         min(pp["path_len"], 10.0) / 10.0])
        else:
            vals.extend([0.0, 0.0, 1.0, 1.0])
        return vals

    @staticmethod
    def format_state_text(goal_dist, goal_bearing, goal_label, speed, feat, plan=None):
        speed = 0.0 if abs(float(speed)) < 0.005 else float(speed)
        lines = [
            "任务：没有车道线，在障碍物之间的自由空间行驶到绿色目标点。",
            f"车速 {speed:.2f} m/s；目标距离 {goal_dist:.2f} m，位于{goal_label}"
            f"（相对车头方位 {goal_bearing:+.0f}°，左正右负）。",
            "360°深度记忆（以车头为 0°，左正右负；射线=沿该方向到最近障碍/边界距离，最近障碍=±22.5°内）：",
        ]
        for sec in feat["sectors"]:
            obs = "2.0 m 内无" if sec["obs_m"] is None else f"{sec['obs_m']:.2f} m"
            lines.append(f"{sec['label']} {sec['angle']:+d}°：射线 {sec['ray_m']:.2f} m，"
                         f"最近障碍 {obs}")
        if feat["nearest"]:
            items = [f"{n['label']} {n['bearing']:+.0f}° {n['dist']:.2f} m"
                     for n in feat["nearest"]]
            lines.append("当前较近障碍：" + "；".join(items))
        if plan is not None:
            pp = plan["pp"]
            if pp["ok"]:
                bear_deg = _wrap_deg(math.degrees(pp["bearing"]))
                lines.append(
                    f"记忆路径引导（360°记忆地图上到目标的全局最短路径）：前视方向"
                    f"{_sector_label(bear_deg)}（相对车头 {bear_deg:+.0f}°），"
                    f"剩余路径 {min(pp['path_len'], 10.0):.2f} m。")
            else:
                lines.append("记忆路径引导：当前记忆地图上没有可直接前进通向目标的路径"
                             "（可能需要倒车或继续探索）。")
            lines.append(
                "候选方向评估（hard_left 左转到 hard_right 右转；净空/势能单位 m，净空≥0.50 安全；"
                "势能=记忆地图到目标最短路径，越低越好；改善=当前势能−势能；"
                f"目标缩短=目标点更接近目标的距离，正值更好；当前势能 {plan['cur_nav']:.2f} m）：")
            for opt in plan["options"]:
                lines.append(
                    f"{opt['key']}：最小净空 {opt['min_clr_path']:.2f}，"
                    f"目标净空 {opt['clr_target']:.2f}，势能 {opt['nav_target']:.2f}，"
                    f"改善 {opt['nav_gain']:+.2f}，目标缩短 {opt['goal_prog']:+.2f}。")
        return "\n".join(lines)

    # ---------------- expert label (continuous memory+navigation teacher) ----------------
    def _expert_choice(self):
        x, y, yaw = self.env.x, self.env.y, self.env.yaw
        res = follow_nav(x, y, yaw, self.mem, self.nav_field)
        src = "follow"
        if not res.get("ok"):
            res = plan_memory(x, y, yaw, self.goal, self.mem, prev_steer=self.prev_s,
                              prev_dir=1, nav_field=self.nav_field)
            src = "plan" if res.get("ok") else "none"
        if res.get("ok") and int(res.get("direction", 1)) > 0:
            steer = float(res["steer"])
            v_t = float(res["v_t"])
            choice = bin_steer(steer)
            meta = {"steer": steer, "v_t": v_t, "clr": float(res.get("clr", 0.0)),
                    "direction": 1, "source": src}
        else:
            # 前进无解（需要倒车/脱困）或规划失败：方向选项给直行，低层安全兜底会处理
            choice = "straight"
            meta = {"steer": float(res.get("steer", 0.0)), "v_t": float(res.get("v_t", 0.0)),
                    "clr": 0.0, "direction": int(res.get("direction", 1)), "source": src}
        return choice, meta

    def decision_state(self):
        if self._decision_cache is not None:
            return self._decision_cache
        self._ensure_memory()
        goal_dist, goal_bearing, goal_label = self.goal_relative()
        feat = self.spatial_features()
        plan = self.spatial_summary()
        text = self.format_state_text(goal_dist, goal_bearing, goal_label,
                                      self.env.v_fwd, feat, plan=plan)
        dyn = self.mem.dynamic_summary(self.env.time)
        if self.dynamic_map and dyn.get("tracks"):
            x0, y0, yaw0 = self.env.x, self.env.y, self.env.yaw
            parts = []
            for tr in dyn["tracks"][:3]:
                dx, dy = tr["x"] - x0, tr["y"] - y0
                dist = math.hypot(dx, dy)
                bearing = math.degrees(math.atan2(
                    -math.sin(yaw0) * dx + math.cos(yaw0) * dy,
                    math.cos(yaw0) * dx + math.sin(yaw0) * dy))
                lab = _sector_label(bearing)
                if tr.get("ttc") is not None:
                    parts.append(f"{lab} {dist:.2f} m，TTC {tr['ttc']:.1f} s")
                else:
                    parts.append(f"{lab} {dist:.2f} m，速度 {tr['v']:.2f} m/s")
            text = text + "\n动态障碍（360°深度在线检测，会移动，按 TTC 预测）：" + "；".join(parts)
        choice, meta = self._expert_choice()
        x, y, yaw = self.env.x, self.env.y, self.env.yaw
        ds = {
            "seed": self.seed,
            "x": round(x, 4), "y": round(y, 4), "yaw": round(yaw, 4),
            "v": round(self.env.v_fwd, 4), "t": round(self.env.time, 2),
            "goal_dist": round(goal_dist, 3),
            "goal_bearing_deg": round(goal_bearing, 1),
            "goal_label": goal_label,
            "state_text": text,
            "features": feat,
            "rich_x": self.rich_features(plan),
            "expert_choice": choice,
            "expert_meta": meta,
            "n_looks": int(self.n_looks),
            "pan": round(self.env.pan, 2),
            "docking": bool(self.docking),
            "peds": self.env.ped_state() if getattr(self.env, "ped_specs", None) else [],
            "dynamic": dyn,
        }
        self._decision_cache = ds
        return ds

    # ---------------- low-level execution ----------------
    def _reverse_escape(self):
        """短距离倒车脱困：停稳→云台转后视并更新记忆→倒车 4 步→回正。"""
        self._settle_stop()
        if not self._wrap_pan_ok(math.pi):
            self._look_sequence([math.pi])
        self.nav_field = build_nav_field(self.mem, self.goal)
        x, y, yaw = self.env.x, self.env.y, self.env.yaw
        res = plan_memory(x, y, yaw, self.goal, self.mem, prev_steer=self.prev_s,
                          prev_dir=-1, nav_field=self.nav_field)
        steer = float(res["steer"]) if res.get("ok") else 0.0
        self.i_v = 0.0
        for _ in range(4):
            self._update_memory()
            if self.terminal():
                break
            v_t = -0.08
            throttle = self._reverse_throttle(v_t)
            pan_cmd = self.env.pan_cmd_toward(math.pi)
            _st, info = self.env.step(steer, throttle, pan=pan_cmd)
            self._last_info = info
            self.n_reverse_steps += 1
            self.n_steps += 1
            self._fresh_after_step()
            if self._handle_terminal(info):
                break
        if not self.terminal():
            self._settle_stop()
            if not self._wrap_pan_ok(0.0):
                self._look_sequence([0.0])
            self.nav_field = build_nav_field(self.mem, self.goal)
        self._reset_progress()

    def _dock_to_goal(self):
        """距终点 <0.75 m 后沿用第二阶段视觉伺服归位，直到进入目标半径/超时。"""
        self.docking = True
        self._reset_progress()
        while not self.terminal() and self.docking_steps < 140:
            if self.docking_steps % 2 == 0:
                self._ensure_memory()
            x, y, yaw = self.env.x, self.env.y, self.env.yaw
            dx, dy = self.goal[0] - x, self.goal[1] - y
            goal_dist = math.hypot(dx, dy)
            gf = math.cos(yaw) * dx + math.sin(yaw) * dy
            gl = -math.sin(yaw) * dx + math.cos(yaw) * dy
            bearing = math.atan2(gl, gf)
            gain = 2.4 if goal_dist >= 0.5 else 1.1
            steer = float(np.clip(gain * bearing, -1.0, 1.0))
            if abs(bearing) > 1.15:
                direction = -1
                v_t = -0.06
                throttle = -0.55 if self.env.v_fwd > -0.045 else (
                    0.0 if self.env.v_fwd < -0.085 else -0.2)
            else:
                direction = 1
                v_t = 0.09 if goal_dist < 0.5 else (0.12 if abs(bearing) < 0.8 else 0.075)
                throttle = self._forward_throttle(v_t)
            want_pan = math.pi if direction < 0 else 0.0
            if not self._wrap_pan_ok(want_pan, tol=0.14):
                self._settle_stop()
                self._look_sequence([want_pan])
                self._reset_progress()
                continue
            pan_cmd = self.env.pan_cmd_toward(want_pan)
            _st, info = self.env.step(steer, throttle, pan=pan_cmd)
            self._last_info = info
            self.docking_steps += 1
            self.n_steps += 1
            self._fresh_after_step()
            if self._handle_terminal(info):
                break
        if self.terminal():
            self.docking = False
        self._reset_progress()

    def _option_target(self, choice, x, y, yaw):
        """把高层方向选项映射为低层纯追踪目标点。

        普通路段沿用原设计：车头前方 0.80 m + 选项横向偏移（与原第三阶段完全一致）。
        长路线/微型城市的 90° 急弯里，固定 0.8 m 车头目标会落进弯角建筑（选项最大方位仅
        26°，车在弯前 0.8 m 内任何选项目标都在走廊外）；此时改用「记忆导航路径 0.45 m
        前视点 + 选项相对路径的横向偏移」，让低层能跟着记忆地图的街道绕过弯角。
        是否进入弯道由记忆路径 0.80 m 前视方位判断（>~20° 或与选项方位差 >~32°）。
        """
        fwd_t, left_t = OPTION_TARGETS[choice]
        tx, ty = car_to_world(x, y, yaw, fwd_t, left_t)
        # 仅长路线/微型城市场地启用急弯路径前视回退；原 5.8×3.4 m 随机场地保持原行为（历史结果可复现）
        if self.arena.get("kind") != "city" or self.nav_field is None:
            return tx, ty
        path = nav_path(self.nav_field, (x, y), max_pts=120)
        if len(path) < 3:
            return tx, ty
        dx = path[:, 0].astype(np.float64) - x
        dy = path[:, 1].astype(np.float64) - y
        seg = np.hypot(np.diff(path[:, 0]), np.diff(path[:, 1]))
        d0 = float(np.hypot(dx[0], dy[0]))
        cum = np.concatenate([[d0], d0 + np.cumsum(seg)])
        k8 = min(max(int(np.searchsorted(cum, fwd_t)), 1), len(path) - 1)
        px8, py8 = float(path[k8, 0]), float(path[k8, 1])
        gf8 = math.cos(yaw) * (px8 - x) + math.sin(yaw) * (py8 - y)
        gl8 = -math.sin(yaw) * (px8 - x) + math.cos(yaw) * (py8 - y)
        bear_path = math.atan2(gl8, gf8)
        bear_opt = math.atan2(left_t, fwd_t)
        if abs(bear_path) <= 0.35 and abs(bear_path - bear_opt) <= 0.55:
            return tx, ty
        # 弯道模式：前视距离缩短到 0.45 m（与专家纯追踪一致），0.8 m 前视在 0.93 m 宽
        # 街道里会过早转向切进内侧墙角；0.45 m 让圆弧刚好从弯前 ~0.35 m 起转。
        look_c = 0.45
        k = min(max(int(np.searchsorted(cum, look_c)), 1), len(path) - 1)
        px, py = float(path[k, 0]), float(path[k, 1])
        # 路径前视点处的切向（取前后 4 个栅格点估计）
        ka = max(k - 4, 0)
        kb = min(k + 4, len(path) - 1)
        tan_x = float(path[kb, 0] - path[ka, 0])
        tan_y = float(path[kb, 1] - path[ka, 1])
        tn = math.hypot(tan_x, tan_y)
        if tn < 1e-6:
            return tx, ty
        tan_x /= tn
        tan_y /= tn
        nlx, nly = -tan_y, tan_x   # 路径切向的左侧法向
        return px + nlx * left_t, py + nly * left_t

    def apply_choice(self, choice):
        """执行一个高层方向选项（0.3 s 低层控制），必要时做右转左右观察/安全兜底/终点归位。"""
        if self.terminal():
            return self.result()
        if choice not in OPTION_KEYS:
            choice = "straight"
        self.n_decisions += 1
        goal_dist, _, _ = self.goal_relative()

        # 右转前先看左 60° 再看右 60° 再回正（连续两次选择右转选项才触发）
        dyn_recent = (self.dynamic_map and self.guard and self.ttc_brake_enabled
                      and getattr(self.mem, "dynamic_enabled", False)
                      and any(self.env.time - float(t.get("last_seen", -99.0)) <= 1.5
                              for t in self.mem.tracks))
        if choice in ("right", "hard_right"):
            self.right_streak = 0 if dyn_recent else self.right_streak + 1
        else:
            self.right_streak = 0
            self.right_armed = True
        if (self.look_around and self.right_armed and self.right_streak >= 2
                and not dyn_recent
                and goal_dist > DOCK_DIST + 0.2
                and self.env.time > self.scan_time_s + 3.0
                and self.env.time > self.look_cooldown_until):
            self._settle_stop()
            self._look_sequence([1.05, -1.05, 0.0])
            self.right_armed = False
            self.right_streak = 0
            self.look_cooldown_until = self.env.time + 3.5
            self.n_looks += 1
            self._reset_progress()

        # TTC 刹停后的释放验证：危险消失不立刻起步，先停稳并左右 60° 观察确认附近无动态目标；
        # 确认前持续停车（过程中每 1 s 复扫一次），避免行人刚离开前视视野就从盲区折返撞上。
        if self.ttc_verify_pending:
            if self.env.time >= self.ttc_verify_cooldown_until:
                self._settle_stop()
                self._look_sequence([1.05, -1.05, 0.0])
                self.n_looks += 1
                self.ttc_verify_looks += 1
                self.ttc_verify_cooldown_until = self.env.time + TTC_VERIFY_COOLDOWN_S
                self._reset_progress()
                if self._dynamic_clear_around(self.env.x, self.env.y):
                    self.ttc_verify_pending = False
                    self.ttc_hold_until = -1.0
                    self.ttc_brake_active = False
            if self.ttc_verify_pending:
                for _ in range(DECISION_STEPS):
                    if self.terminal():
                        break
                    throttle = self._forward_throttle(0.0)
                    _st, info = self.env.step(0.0, throttle, pan=self.env.pan_cmd_toward(0.0))
                    self._last_info = info
                    self.prev_s = 0.0
                    self.prev_dir = 1
                    self.ttc_brake_active = True
                    self.ttc_brake_steps += 1
                    self.n_steps += 1
                    self._fresh_after_step()
                    if self._handle_terminal(info):
                        break
                self._reset_progress()
                return self.result()

        # 选项 -> 世界目标点（0.3 s 内纯追踪平滑收敛；急弯时沿记忆路径前视点绕弯）
        self._ensure_memory()
        x0, y0, yaw0 = self.env.x, self.env.y, self.env.yaw
        tx, ty = self._option_target(choice, x0, y0, yaw0)

        steps_done = 0
        while steps_done < DECISION_STEPS and not self.terminal():
            # 记忆在每个 0.3 s 高层决策边界更新一次（3 cm 内不会因 0.2 s 陈旧漏障）
            x, y, yaw = self.env.x, self.env.y, self.env.yaw
            dx, dy = tx - x, ty - y
            gf = math.cos(yaw) * dx + math.sin(yaw) * dy
            gl = -math.sin(yaw) * dx + math.cos(yaw) * dy
            bearing = math.atan2(gl, gf)
            s_ref = float(np.clip(2.0 * bearing, -1.0, 1.0))
            # 动态场景新增：TTC 刹停让行（优先级高于选向/护栏；危险消失后短保持再释放）
            ttc_brake, _ttc_info = self._ttc_brake_needed(x, y, yaw, self.env.time)
            if ttc_brake:
                if not self.ttc_brake_active:
                    self.ttc_brake_events += 1
                self.ttc_brake_active = True
                self.ttc_verify_pending = True
                self.ttc_brake_steps += 1
                self.prev_s = 0.0
                self.prev_dir = 1
                throttle = self._forward_throttle(0.0)
                pan_cmd = self.env.pan_cmd_toward(0.0)
                _st, info = self.env.step(0.0, throttle, pan=pan_cmd)
                self._last_info = info
                steps_done += 1
                self.n_steps += 1
                self._fresh_after_step()
                if self._handle_terminal(info):
                    break
                continue
            self.ttc_brake_active = False
            if self.guard:
                info = self._guard_steer(s_ref)
                if info is None:
                    # 短弧全部被挡：尝试记忆弧规划/倒车脱困
                    res = plan_memory(x, y, yaw, self.goal, self.mem,
                                      prev_steer=self.prev_s, prev_dir=self.prev_dir,
                                      nav_field=self.nav_field)
                    if res.get("ok") and int(res["direction"]) > 0:
                        steer = float(res["steer"])
                        v_t = float(res["v_t"])
                        clr = float(res.get("clr", 0.0))
                        self.guard_overrides += 1
                    else:
                        self.prev_dir = -1
                        self._reverse_escape()
                        steps_done = DECISION_STEPS
                        break
                else:
                    steer = info["steer"]
                    if info["override"]:
                        self.guard_overrides += 1
                    v_t, clr = self._speed_for_steer(steer, info, s_ref)
                self._track_clearance(clr)
            else:
                steer = s_ref
                v_t = 0.17
                # 原始 Jev 对照：只在记忆里记录车身附近净空用于统计
                clr_map = world_clearance(self.mem.occ)
                ix = int(np.clip((x - self.map_x0) / self.map_res, 0, self.map_nx - 1))
                iy = int(np.clip((y - self.map_y0) / self.map_res, 0, self.map_ny - 1))
                self._track_clearance(float(clr_map[ix, iy]))
            throttle = self._forward_throttle(v_t)
            pan_cmd = self.env.pan_cmd_toward(0.0)
            self.prev_s = steer
            self.prev_dir = 1
            _st, info = self.env.step(steer, throttle, pan=pan_cmd)
            self._last_info = info
            steps_done += 1
            self.n_steps += 1
            self._fresh_after_step()
            if self._handle_terminal(info):
                break

        # 进入终点接近区：自动视觉伺服归位
        if not self.terminal():
            goal_dist, _, _ = self.goal_relative()
            if goal_dist < DOCK_DIST:
                self._dock_to_goal()
        self._reset_progress()
        return self.result()

    def result(self):
        st = self.env.state() if hasattr(self.env, "state") else {}
        goal_dist = math.hypot(self.goal[0] - self.env.x, self.goal[1] - self.env.y)
        has_peds = bool(getattr(self.env, "ped_specs", None))
        min_ped = getattr(self.env, "min_ped_clearance", None)
        return {
            "seed": self.seed,
            "end_reason": self.end_reason or "running",
            "safe": bool(self.end_reason == "reached_goal"),
            "time_s": round(self.env.time, 2),
            "goal_dist": round(float(goal_dist), 3),
            "min_clearance_m": None if self.min_clr > 50 else round(float(self.min_clr), 3),
            "scan_time_s": self.scan_time_s,
            "n_decisions": int(self.n_decisions),
            "n_looks": int(self.n_looks),
            "look_around_events": int(self.n_looks),
            "reverse_steps": int(self.n_reverse_steps),
            "guard_overrides": int(self.guard_overrides),
            "ttc_brake_enabled": bool(self.ttc_brake_enabled),
            "ttc_brake_events": int(self.ttc_brake_events),
            "ttc_brake_steps": int(self.ttc_brake_steps),
            "ttc_verify_looks": int(self.ttc_verify_looks),
            "docking_steps": int(self.docking_steps),
            "n_steps": int(self.n_steps),
            "peak_current_A": round(float(self.peak_current), 3),
            "pan_views": int(self.mem.n_views),
            "mem_occ_cells": int(self.mem.occ.sum()),
            "static_occ_cells": int(getattr(self.mem, "static_occ", self.mem.occ).sum()),
            "dyn_cells_final": (int(self.mem.dyn.sum())
                                if getattr(self.mem, "dynamic_enabled", False) else 0),
            "dynamic_map": bool(self.dynamic_map),
            "ped_min_clearance_m": (None if (not has_peds or min_ped is None or min_ped > 50)
                                    else round(float(min_ped), 3)),
            "ped_contact": bool(getattr(self.env, "ped_contact_ever", False)),
            "ped_contact_steps": int(getattr(self.env, "ped_contact_steps", 0)),
            "dyn_cleared_cells": int(getattr(self.mem, "n_dyn_cleared", 0)),
            "dyn_peak_cells": int(getattr(self.mem, "peak_dyn_cells", 0)),
            "dyn_ttc_alerts": int(getattr(self.mem, "n_ttc_alerts", 0)),
            "dyn_min_ttc": (None if getattr(self.mem, "min_ttc_ever", None) is None
                            else round(float(self.mem.min_ttc_ever), 2)),
            "final": {"x": round(self.env.x, 3), "y": round(self.env.y, 3),
                      "yaw": round(self.env.yaw, 3)},
        }
