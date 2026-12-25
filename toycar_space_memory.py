"""360° 主动视觉深度记忆地图与记忆规划（无车道空间第二阶段）。

核心思想：
- 深度相机可以云台转动（预扫描 360° / 倒车看后方 / 转弯看左右），每一帧深度按真实相机
  外参反投影到**世界坐标**，累加成持久的占据 + 自由空间地图（障碍物不会“离开视野就忘记”）。
- 规划直接在世界地图上评估前进/倒车候选弧，不再受前置相机视野裁剪；倒车与绕过侧后方
  障碍时也能用同一张地图做安全判定。
"""
import heapq
import math

import numpy as np

from toycar_space_planner import (
    car_to_world, CAND_STEERS, FS, LS, FG, LG, GRID_SHAPE,
    FWD_MIN, CELL, N_F, N_L, LAT_HALF, VIS_ROW0,
)

# 世界地图（m）：比场地四壁略大一圈，便于把墙外也视为不可通行。
# 默认范围对应原 5.8×3.4 m 随机场地；长路线/微型城市场地在 SpaceSession 初始化时
# 通过 set_map_bounds() 切换到 arena["map_bounds"]（原地更新全局变量，缩短/长路线同一套代码）。
MAP_RES = 0.05
DEFAULT_MAP_BOUNDS = (-0.55, 5.55, -1.95, 1.95)
MAP_X0, MAP_X1, MAP_Y0, MAP_Y1 = DEFAULT_MAP_BOUNDS
MAP_NX = int(round((MAP_X1 - MAP_X0) / MAP_RES))
MAP_NY = int(round((MAP_Y1 - MAP_Y0) / MAP_RES))


def set_map_bounds(x0, x1, y0, y1, res=None):
    """切换世界记忆地图范围（原地更新本模块全局变量；调用方需保证不与旧世界混用）。"""
    global MAP_RES, MAP_X0, MAP_X1, MAP_Y0, MAP_Y1, MAP_NX, MAP_NY
    if res is not None:
        MAP_RES = float(res)
    MAP_X0, MAP_X1, MAP_Y0, MAP_Y1 = float(x0), float(x1), float(y0), float(y1)
    MAP_NX = int(round((MAP_X1 - MAP_X0) / MAP_RES))
    MAP_NY = int(round((MAP_Y1 - MAP_Y0) / MAP_RES))
    _OFFSET_CACHE.clear()

OBS_H = 0.045          # 高于此高度视为障碍点（与 stage1 depth_to_bev 一致）
SAFE_RADIUS = 0.18     # 车体中心到障碍物单元的安全半径（车体半对角线约 0.12 + 余量）
FWD_LEN = 1.40
REV_LEN = 0.85

_OFFSET_CACHE = {}


def _offsets_for(radius_m):
    key = round(float(radius_m), 4)
    if key not in _OFFSET_CACHE:
        r = int(math.ceil(radius_m / MAP_RES - 1e-9))
        lim = (radius_m / MAP_RES) ** 2 + 1e-9
        offs = [(dx, dy) for dx in range(-r, r + 1) for dy in range(-r, r + 1)
                if dx * dx + dy * dy <= lim]
        _OFFSET_CACHE[key] = offs
    return _OFFSET_CACHE[key]


def _shift_dst_src(dx, dy):
    """目标单元 (i,j) 取源单元 (i+dx, j+dy) 时的切片。"""
    src_x0 = max(0, dx)
    src_x1 = MAP_NX - max(0, -dx)
    dst_x0 = max(0, -dx)
    dst_x1 = MAP_NX - max(0, dx)
    src_y0 = max(0, dy)
    src_y1 = MAP_NY - max(0, -dy)
    dst_y0 = max(0, -dy)
    dst_y1 = MAP_NY - max(0, dy)
    return (dst_x0, dst_x1, dst_y0, dst_y1), (src_x0, src_x1, src_y0, src_y1)


def dilate_world(mask, radius_m):
    """世界栅格圆形膨胀（半径内任一单元为真则目标为真）。"""
    out = np.zeros_like(mask, dtype=bool)
    for dx, dy in _offsets_for(radius_m):
        (dx0, dx1, dy0, dy1), (sx0, sx1, sy0, sy1) = _shift_dst_src(dx, dy)
        out[dx0:dx1, dy0:dy1] |= mask[sx0:sx1, sy0:sy1]
    return out


def world_clearance(occ, max_dist=0.55):
    """世界栅格到最近障碍单元中心的近似距离场（8 邻域 chamfer，截断 max_dist）。"""
    inf = 9.0
    d = np.where(occ, 0.0, inf).astype(np.float32)
    n_iter = int(math.ceil(max_dist / MAP_RES))
    nbrs = [(dx, dy, MAP_RES * (1.4142 if dx and dy else 1.0))
            for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]
    for _ in range(n_iter):
        old = d
        nd = d.copy()
        for dx, dy, w in nbrs:
            (dx0, dx1, dy0, dy1), (sx0, sx1, sy0, sy1) = _shift_dst_src(dx, dy)
            np.minimum(nd[dx0:dx1, dy0:dy1], old[sx0:sx1, sy0:sy1] + w,
                       out=nd[dx0:dx1, dy0:dy1])
        if np.array_equal(nd, d):
            break
        d = nd
    return np.minimum(d, max_dist)


def sample_world(grid, wx, wy, default=0.0):
    """在采样点处读取世界栅格；地图外返回 default。"""
    wx = np.asarray(wx, dtype=np.float32)
    wy = np.asarray(wy, dtype=np.float32)
    ix = np.floor((wx - MAP_X0) / MAP_RES).astype(np.int32)
    iy = np.floor((wy - MAP_Y0) / MAP_RES).astype(np.int32)
    inb = (ix >= 0) & (ix < MAP_NX) & (iy >= 0) & (iy < MAP_NY)
    vals = np.full(wx.shape, default, dtype=grid.dtype)
    vals[inb] = grid[ix[inb], iy[inb]]
    return vals, inb


def depth_to_world(depth, cam_pos, cam_rot, width, height, fovy,
                   noise_sigma=0.0, rng=None, car_xy=None, min_car_dist=0.15):
    """把一帧模拟深度按相机外参反投影为世界点云（滤掉车体自身与过远点）。"""
    depth = np.asarray(depth, dtype=np.float32)
    if noise_sigma > 0.0:
        rr = rng if rng is not None else np.random.default_rng(0)
        depth = depth + rr.normal(0.0, noise_sigma, size=depth.shape).astype(np.float32)
    f = (height / 2.0) / math.tan(math.radians(fovy) / 2.0)
    cx, cy = width / 2.0, height / 2.0
    vv, uu = np.meshgrid(np.arange(height, dtype=np.float32),
                         np.arange(width, dtype=np.float32), indexing="ij")
    # Orbbec Astra Mini S 有效深度 0.40–2.00 m；0/超界为盲区或远距无效点
    ok = np.isfinite(depth) & (depth >= 0.40) & (depth <= 2.00)
    zz = np.where(ok, depth, 1.0)
    pc = np.stack([(uu - cx) / f * zz, -(vv - cy) / f * zz, -zz], axis=-1)
    pw = pc.reshape(-1, 3) @ np.asarray(cam_rot, dtype=np.float32).T \
        + np.asarray(cam_pos, dtype=np.float32).reshape(1, 3)
    okf = ok.reshape(-1) & (pw[:, 2] < 5.0)
    pw = pw[okf]
    if car_xy is not None and len(pw):
        # 云台转向后方时会看到自身底盘/支架：剔除车体附近点
        dcar = np.hypot(pw[:, 0] - float(car_xy[0]), pw[:, 1] - float(car_xy[1]))
        pw = pw[dcar > min_car_dist]
    return pw


class WorldMemory:
    """持久的 360° 世界占据/自由地图。"""

    def __init__(self):
        self.nx, self.ny = MAP_NX, MAP_NY
        self.occ = np.zeros((self.nx, self.ny), dtype=bool)
        self.free = np.zeros((self.nx, self.ny), dtype=bool)
        self.n_views = 0

    def update(self, depth, cam_pos, cam_rot, width, height, fovy,
               car_xy=None, noise_sigma=0.0, rng=None):
        pw = depth_to_world(depth, cam_pos, cam_rot, width, height, fovy,
                            noise_sigma=noise_sigma, rng=rng, car_xy=car_xy)
        if len(pw) == 0:
            self.n_views += 1
            return 0, 0
        ix = np.floor((pw[:, 0] - MAP_X0) / MAP_RES).astype(np.int32)
        iy = np.floor((pw[:, 1] - MAP_Y0) / MAP_RES).astype(np.int32)
        inb = (ix >= 0) & (ix < MAP_NX) & (iy >= 0) & (iy < MAP_NY)
        ix, iy, h = ix[inb], iy[inb], pw[inb, 2]
        obs = h > OBS_H
        gnd = (h <= OBS_H) & (h > -0.06)
        if np.any(obs):
            self.occ[ix[obs], iy[obs]] = True
        if np.any(gnd):
            self.free[ix[gnd], iy[gnd]] = True
        if np.any(obs):
            self.free &= ~self.occ
        self.n_views += 1
        return int(obs.sum()), int(gnd.sum())

    def known(self):
        return self.occ | self.free

    def ego_bev(self, x, y, yaw):
        """把世界地图采样回车体 BEV 栅格（用于空间摘要/可视化/兼容旧接口）。"""
        wx, wy = car_to_world(x, y, yaw, FG, LG)
        occ, inb = sample_world(self.occ, wx, wy, default=False)
        known, _ = sample_world(self.known(), wx, wy, default=False)
        occ = np.asarray(occ, dtype=bool).reshape(GRID_SHAPE)
        known = np.asarray(known, dtype=bool).reshape(GRID_SHAPE)
        known &= inb.reshape(GRID_SHAPE)
        unknown = ~known
        unknown[:VIS_ROW0, :] = False
        return occ, unknown, known & ~occ

    def stats(self):
        known = self.known()
        return {
            "map_cells": int(self.nx * self.ny),
            "occ_cells": int(self.occ.sum()),
            "free_cells": int(self.free.sum()),
            "known_ratio": round(float(known.mean()), 3),
            "views": int(self.n_views),
        }


def _arc_points_dir(steer, direction=1, length=FWD_LEN, ds=CELL):
    """按固定曲率生成带方向（+1 前进 / -1 倒车）的候选弧（局部车体系）。"""
    delta = 0.42 * float(steer)
    kappa = math.tan(delta) / 0.16
    n = max(1, int(round(length / ds)))
    ds_signed = ds * float(direction)
    pts = []
    px = py = th = 0.0
    for _ in range(n):
        th_mid = th + 0.5 * kappa * ds_signed
        px += ds_signed * math.cos(th_mid)
        py += ds_signed * math.sin(th_mid)
        th += kappa * ds_signed
        pts.append((px, py))
    return pts


def build_nav_field(mem, goal, block_radius=0.19, unknown_weight=2.0):
    """在记忆地图上从终点做 Dijkstra，得到每个单元的「到终点代价」导航势场。

    - 障碍/墙按 block_radius 膨胀后不可通行；
    - 未知单元可通行但代价乘 (1+unknown_weight)，已观测到的清晰自由空间优先；
    - 靠近障碍的单元额外加代价，使全局路径尽量走通道中间。
    """
    occ = mem.occ
    unknown = ~mem.known()
    clr = world_clearance(occ)
    block = dilate_world(occ, block_radius)
    gx = int(np.clip((goal[0] - MAP_X0) / MAP_RES, 0, MAP_NX - 1))
    gy = int(np.clip((goal[1] - MAP_Y0) / MAP_RES, 0, MAP_NY - 1))
    if block[gx, gy]:
        best = None
        for r in range(1, 8):
            for di in range(-r, r + 1):
                for dj in range(-r, r + 1):
                    ni, nj = gx + di, gy + dj
                    if 0 <= ni < MAP_NX and 0 <= nj < MAP_NY and not block[ni, nj]:
                        d = di * di + dj * dj
                        if best is None or d < best[0]:
                            best = (d, ni, nj)
            if best is not None:
                break
        if best is not None:
            gx, gy = best[1], best[2]
    weight = (1.0
              + 2.0 * np.clip((0.35 - clr) / 0.35, 0.0, 1.0)
              + unknown_weight * unknown.astype(np.float32))
    dist = np.full((MAP_NX, MAP_NY), np.inf, dtype=np.float32)
    dist[gx, gy] = 0.0
    heap = [(0.0, gx, gy)]
    nbrs = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
            (1, 1, 1.41421356), (1, -1, 1.41421356),
            (-1, 1, 1.41421356), (-1, -1, 1.41421356)]
    while heap:
        d, i, j = heapq.heappop(heap)
        if d > dist[i, j] + 1e-6:
            continue
        for di, dj, step in nbrs:
            ni, nj = i + di, j + dj
            if ni < 0 or ni >= MAP_NX or nj < 0 or nj >= MAP_NY:
                continue
            if block[ni, nj]:
                continue
            nd = d + step * MAP_RES * float(weight[ni, nj])
            if nd < dist[ni, nj] - 1e-6:
                dist[ni, nj] = nd
                heapq.heappush(heap, (nd, ni, nj))
    return dist


def plan_memory(x, y, yaw, goal, mem, prev_steer=0.0, prev_dir=1,
                allow_reverse=True, nav_field=None):
    """在世界深度记忆地图上规划：前进 + 倒车候选弧，返回规划结果字典。

    nav_field 为 build_nav_field 的导航势场（推荐）；没有时退化为弧端到目标距离。
    返回 ``ok=False`` 表示两轮安全半径都没有无碰撞候选。
    """
    occ = mem.occ
    unknown = ~mem.known()
    clr_field = world_clearance(occ)

    # 两轮：0.18 m 安全半径 → 0.15 m 应急半径；未知区域不作为硬阻挡（由导航势场软惩罚）。
    # 前进优先：只有所有轮次都找不到前进弧时才考虑倒车弧，避免前进/倒车来回抖动。
    rounds = [SAFE_RADIUS, 0.15]

    def _eval_direction(direction):
        for rnd, rad in enumerate(rounds):
            block = dilate_world(occ, rad)
            best_local = None
            length = FWD_LEN if direction > 0 else REV_LEN
            for steer in CAND_STEERS:
                pts = _arc_points_dir(steer, direction=direction, length=length)
                arr = np.asarray(pts, dtype=np.float32)
                f_pts, l_pts = arr[:, 0], arr[:, 1]
                wxs, wys = car_to_world(x, y, yaw, f_pts, l_pts)
                d_goal_pts = np.sqrt((goal[0] - wxs) ** 2 + (goal[1] - wys) ** 2)
                near_goal = np.where(d_goal_pts <= 0.30)[0]
                end = int(near_goal[0]) + 1 if len(near_goal) else len(pts)
                end = max(1, min(end, len(pts)))
                f_pts = f_pts[:end]
                l_pts = l_pts[:end]
                wxs = wxs[:end]
                wys = wys[:end]
                d_goal_pts = d_goal_pts[:end]
                ix = np.floor((wxs - MAP_X0) / MAP_RES).astype(np.int32)
                iy = np.floor((wys - MAP_Y0) / MAP_RES).astype(np.int32)
                inb = (ix >= 0) & (ix < MAP_NX) & (iy >= 0) & (iy < MAP_NY)
                if not np.all(inb):
                    # 弧出了世界地图（已远在场地墙外）视为不可行
                    bad = True
                else:
                    bad = bool(np.any(block[ix, iy]))
                if bad:
                    continue
                clr = float(np.min(clr_field[ix, iy]))
                unk_vals, _ = sample_world(unknown, wxs, wys, default=False)
                unk_frac = float(unk_vals.mean())
                d_goal = float(np.min(d_goal_pts))
                if nav_field is not None:
                    nav_vals, _ = sample_world(nav_field, wxs, wys, default=np.inf)
                    nav_end = float(nav_vals[-1])
                    if not np.isfinite(nav_end):
                        continue
                    cost = nav_end
                    cost += 0.22 * abs(steer)
                    cost += 0.38 * abs(steer - prev_steer)
                    cost += 0.12 if direction != prev_dir else 0.0
                    cost += 1.2 * max(0.0, 0.35 - clr)
                    cost += 0.15 * unk_frac
                else:
                    cost = d_goal
                    cost += 0.28 * abs(steer)
                    cost += 0.42 * abs(steer - prev_steer)
                    cost += 0.12 if direction != prev_dir else 0.0
                    cost += 3.0 * max(0.0, 0.45 - clr)
                if best_local is None or cost < best_local[0]:
                    best_local = (cost, steer, clr, direction, d_goal, unk_frac)
            if best_local is not None:
                return best_local, rnd
        return None, None

    best, used_round = _eval_direction(1)
    if best is None and allow_reverse:
        best, used_round = _eval_direction(-1)

    if best is None:
        return {
            "ok": False, "steer": 0.0, "v_t": 0.0, "clr": 0.0,
            "direction": 1, "round": len(rounds), "goal_dist": None,
            "unknown_frac": 0.0,
        }
    _, steer, clr, direction, d_goal, unk_frac = best
    if direction > 0:
        v_t = 0.17
        if clr < 0.24:
            v_t = 0.12
        if abs(steer) > 0.8:
            v_t = min(v_t, 0.10)
        if used_round > 0:
            v_t = min(v_t, 0.09)
        if unk_frac > 0.6:
            v_t = min(v_t, 0.14)
    else:
        v_t = -0.08
        if clr < 0.30:
            v_t = -0.06
        if abs(steer) > 0.65:
            v_t = -0.065
        if used_round > 0:
            v_t = max(v_t, -0.06)
    return {
        "ok": True, "steer": float(steer), "v_t": float(v_t), "clr": float(clr),
        "direction": int(direction), "round": int(used_round),
        "goal_dist": float(d_goal), "unknown_frac": float(unk_frac),
    }


def nav_path(nav_field, start_xy, max_pts=360):
    """沿导航势场梯度下降，从当前位姿提取到终点的世界路径点（栅格中心）。"""
    sx, sy = float(start_xy[0]), float(start_xy[1])
    ci = int(np.clip((sx - MAP_X0) / MAP_RES, 0, MAP_NX - 1))
    cj = int(np.clip((sy - MAP_Y0) / MAP_RES, 0, MAP_NY - 1))
    if not np.isfinite(nav_field[ci, cj]):
        best = None
        for r in range(1, 7):
            for di in range(-r, r + 1):
                for dj in range(-r, r + 1):
                    ni, nj = ci + di, cj + dj
                    if 0 <= ni < MAP_NX and 0 <= nj < MAP_NY and np.isfinite(nav_field[ni, nj]):
                        d = di * di + dj * dj
                        if best is None or d < best[0]:
                            best = (d, ni, nj)
            if best is not None:
                break
        if best is None:
            return np.zeros((0, 2), dtype=np.float32)
        ci, cj = best[1], best[2]
    nbrs = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
    path = []
    i, j = ci, cj
    for _ in range(int(max_pts)):
        path.append((MAP_X0 + (i + 0.5) * MAP_RES, MAP_Y0 + (j + 0.5) * MAP_RES))
        cur = float(nav_field[i, j])
        if cur <= 1e-4:
            break
        best = None
        for di, dj in nbrs:
            ni, nj = i + di, j + dj
            if ni < 0 or ni >= MAP_NX or nj < 0 or nj >= MAP_NY:
                continue
            v = float(nav_field[ni, nj])
            if not np.isfinite(v) or v >= cur - 1e-6:
                continue
            if best is None or v < best[0]:
                best = (v, ni, nj)
        if best is None:
            break
        i, j = best[1], best[2]
    return np.asarray(path, dtype=np.float32)


def pure_pursuit(nav_field, x, y, yaw, lookahead=0.45, gain=2.0):
    """在导航路径上取前视点，返回纯追踪转向与目标方位。"""
    path = nav_path(nav_field, (x, y))
    if len(path) == 0:
        return {"ok": False, "reason": "no_path"}
    dx = path[:, 0] - x
    dy = path[:, 1] - y
    c, s = math.cos(yaw), math.sin(yaw)
    fwd = c * dx + s * dy
    left = -s * dx + c * dy
    seg = np.hypot(np.diff(path[:, 0]), np.diff(path[:, 1]))
    cum = np.concatenate([[float(np.hypot(dx[0], dy[0]))],
                          float(np.hypot(dx[0], dy[0])) + np.cumsum(seg)])
    k = int(np.searchsorted(cum, lookahead))
    if k >= len(path):
        k = len(path) - 1
    bearing = math.atan2(float(left[k]), float(fwd[k]))
    steer = float(np.clip(gain * bearing, -1.0, 1.0))
    return {
        "ok": True, "steer": steer, "bearing": float(bearing),
        "target_fwd": float(fwd[k]), "target": (float(path[k, 0]), float(path[k, 1])),
        "path_len": float(cum[-1]),
    }


def follow_nav(x, y, yaw, mem, nav_field, lookahead=0.45, short_len=0.50,
               speed_len=0.90):
    """全局导航势场 + 纯追踪跟随 + 记忆安全校验（前瞻弧碰撞检测）。"""
    if nav_field is None:
        return {"ok": False, "reason": "no_field"}
    pp = pure_pursuit(nav_field, x, y, yaw, lookahead=lookahead)
    if not pp["ok"] or pp["target_fwd"] < -0.05:
        return {"ok": False, "reason": "path_behind"}
    occ = mem.occ
    unknown = ~mem.known()
    clr_field = world_clearance(occ)
    block = dilate_world(occ, SAFE_RADIUS)

    def check(steer, length, blk):
        pts = _arc_points_dir(steer, direction=1, length=length)
        arr = np.asarray(pts, dtype=np.float32)
        wxs, wys = car_to_world(x, y, yaw, arr[:, 0], arr[:, 1])
        ix = np.floor((wxs - MAP_X0) / MAP_RES).astype(np.int32)
        iy = np.floor((wys - MAP_Y0) / MAP_RES).astype(np.int32)
        inb = (ix >= 0) & (ix < MAP_NX) & (iy >= 0) & (iy < MAP_NY)
        if not np.all(inb):
            return False, 0.0, 1.0
        if np.any(blk[ix, iy]):
            return False, 0.0, 1.0
        clr = float(np.min(clr_field[ix, iy]))
        unk_vals, _ = sample_world(unknown, wxs, wys, default=False)
        return True, clr, float(unk_vals.mean())

    ok, clr, unk = check(pp["steer"], short_len, block)
    chosen = float(pp["steer"])
    used_round = 0
    if not ok:
        for rnd, rad in enumerate((SAFE_RADIUS, 0.15)):
            blk = block if rnd == 0 else dilate_world(occ, rad)
            for cand in sorted(CAND_STEERS, key=lambda a: abs(a - pp["steer"])):
                ok2, clr2, unk2 = check(cand, short_len, blk)
                if ok2:
                    chosen, ok, clr, unk = float(cand), True, clr2, unk2
                    used_round = rnd
                    break
            if ok:
                break
    if not ok:
        return {"ok": False, "reason": "blocked"}
    ok_l, clr_l, unk_l = check(chosen, speed_len, block)
    clr_use = clr_l if ok_l else clr
    unk_use = unk_l if ok_l else unk
    v_t = 0.17
    if not ok_l:
        v_t = 0.10
    if clr_use < 0.24:
        v_t = min(v_t, 0.12)
    if abs(chosen) > 0.8:
        v_t = min(v_t, 0.10)
    if unk_use > 0.6:
        v_t = min(v_t, 0.14)
    if used_round > 0:
        v_t = min(v_t, 0.08)
    return {
        "ok": True, "steer": float(chosen), "v_t": float(v_t), "clr": float(clr_use),
        "direction": 1, "round": int(used_round), "goal_dist": float(pp["path_len"]),
        "unknown_frac": float(unk_use), "bearing": float(pp["bearing"]),
    }
