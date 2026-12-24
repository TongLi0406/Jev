"""无车道可通行空间：BEV 栅格、真值/深度投影、局部规划与纯 NumPy 小网络推理。

约定：车体坐标系 x 向前、y 向左；BEV 栅格行 = 前向距离，列 = 横向（左正）。
"""
import math

import numpy as np

# BEV 栅格（单位 m）：覆盖车体近区（相机画面底边看不到近地，但近处高障碍可见）
FWD_MIN = 0.0
CELL = 0.07
N_F = 28
N_L = 20
FWD_MAX = FWD_MIN + N_F * CELL
LAT_HALF = 0.5 * N_L * CELL
GRID_SHAPE = (N_F, N_L)
# 地面开始可见的距离（其内侧单元只信任障碍检测，不把“未知”当阻塞）
VIS_MIN = 0.40
VIS_ROW0 = int(round((VIS_MIN - FWD_MIN) / CELL))


def grid_axes():
    fs = FWD_MIN + (np.arange(N_F, dtype=np.float32) + 0.5) * CELL
    ls = -LAT_HALF + (np.arange(N_L, dtype=np.float32) + 0.5) * CELL
    return fs, ls


FS, LS = grid_axes()
FG, LG = np.meshgrid(FS, LS, indexing="ij")


def car_to_world(x, y, yaw, fwd, left):
    c, s = math.cos(yaw), math.sin(yaw)
    return x + c * fwd - s * left, y + s * fwd + c * left


def world_to_car(x, y, yaw, wx, wy):
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = wx - x, wy - y
    return c * dx + s * dy, -s * dx + c * dy


def obstacle_mask(arena, wx, wy, margin=0.0):
    """Vectorized point-in-obstacle test (world frame). Obstacles are boxes/cylinders."""
    wx = np.asarray(wx, dtype=np.float32)
    wy = np.asarray(wy, dtype=np.float32)
    out = np.zeros(wx.shape, dtype=bool)
    for ob in arena["obstacles"]:
        if ob["kind"] == "box":
            dx = wx - ob["x"]
            dy = wy - ob["y"]
            c, s = math.cos(ob["yaw"]), math.sin(ob["yaw"])
            lx = c * dx + s * dy
            ly = -s * dx + c * dy
            hx, hy, _ = ob["half"]
            out |= (np.abs(lx) <= hx + margin) & (np.abs(ly) <= hy + margin)
        else:
            d2 = (wx - ob["x"]) ** 2 + (wy - ob["y"]) ** 2
            out |= d2 <= (ob["r"] + margin) ** 2
    return out


def gt_bev(arena, x, y, yaw):
    """场景真值占据栅格（单元内 3x3 子采样，避免细障碍漏标）。"""
    offs = (-0.28 * CELL, 0.0, 0.28 * CELL)
    occ = np.zeros(GRID_SHAPE, dtype=bool)
    for df in offs:
        for dl in offs:
            wx, wy = car_to_world(x, y, yaw, FG + df, LG + dl)
            occ |= obstacle_mask(arena, wx, wy)
    return occ


def depth_to_bev(depth, cam_pos, cam_rot, width, height, fovy, x, y, yaw,
                 noise_sigma=0.0, rng=None):
    """把模拟深度相机（MuJoCo 深度 = 光轴方向距离）投影为 BEV 占据 + 可见自由空间。"""
    depth = np.asarray(depth, dtype=np.float32)
    if noise_sigma > 0.0:
        rr = rng if rng is not None else np.random.default_rng(0)
        depth = depth + rr.normal(0.0, noise_sigma, size=depth.shape).astype(np.float32)
    f = (height / 2.0) / math.tan(math.radians(fovy) / 2.0)
    cx, cy = width / 2.0, height / 2.0
    vv, uu = np.meshgrid(np.arange(height, dtype=np.float32),
                         np.arange(width, dtype=np.float32), indexing="ij")
    z = depth
    ok = np.isfinite(z) & (z > 0.06) & (z < 4.5)
    zz = np.where(ok, z, 1.0)
    pc = np.stack([(uu - cx) / f * zz, -(vv - cy) / f * zz, -zz], axis=-1)
    pw = pc.reshape(-1, 3) @ cam_rot.T + np.asarray(cam_pos, dtype=np.float32).reshape(1, 3)
    okf = ok.reshape(-1)
    pw = pw[okf]
    # 跳过天空/极远背景
    okf2 = pw[:, 2] < 5.0
    pw = pw[okf2]
    dx = pw[:, 0] - x
    dy = pw[:, 1] - y
    c, s = math.cos(yaw), math.sin(yaw)
    fwd = c * dx + s * dy
    left = -s * dx + c * dy
    h = pw[:, 2]
    in_grid = (fwd >= FWD_MIN) & (fwd < FWD_MAX) & (left >= -LAT_HALF) & (left < LAT_HALF)
    if not np.any(in_grid):
        return np.zeros(GRID_SHAPE, dtype=bool), np.zeros(GRID_SHAPE, dtype=bool)
    fwd, left, h = fwd[in_grid], left[in_grid], h[in_grid]
    row = np.clip(((fwd - FWD_MIN) / CELL).astype(np.int32), 0, N_F - 1)
    col = np.clip(((left + LAT_HALF) / CELL).astype(np.int32), 0, N_L - 1)
    occ = np.zeros(GRID_SHAPE, dtype=bool)
    free = np.zeros(GRID_SHAPE, dtype=bool)
    obs_pts = h > 0.045
    gnd_pts = h <= 0.045
    if np.any(obs_pts):
        occ[row[obs_pts], col[obs_pts]] = True
    if np.any(gnd_pts):
        free[row[gnd_pts], col[gnd_pts]] = True
    free &= ~occ
    return occ, free


def _dilate(mask, radius_cells):
    out = np.zeros_like(mask, dtype=bool)
    r = int(math.ceil(radius_cells))
    for dr in range(-r, r + 1):
        for dc in range(-r, r + 1):
            if dr * dr + dc * dc > radius_cells * radius_cells:
                continue
            src_r0 = max(0, -dr); src_r1 = N_F - max(0, dr)
            src_c0 = max(0, -dc); src_c1 = N_L - max(0, dc)
            dst_r0 = max(0, dr); dst_r1 = N_F - max(0, -dr)
            dst_c0 = max(0, dc); dst_c1 = N_L - max(0, -dc)
            out[dst_r0:dst_r1, dst_c0:dst_c1] |= mask[src_r0:src_r1, src_c0:src_c1]
    return out


def _arc_points(steer, length=1.40, ds=CELL):
    """从车体当前位置按固定曲率生成候选弧（局部车体系 fwd/left）。"""
    delta = 0.42 * float(steer)
    kappa = math.tan(delta) / 0.16  # 轴距 0.16 m
    n = max(1, int(round(length / ds)))
    pts = []
    x = y = th = 0.0
    for _ in range(n):
        th_mid = th + 0.5 * kappa * ds
        x += ds * math.cos(th_mid)
        y += ds * math.sin(th_mid)
        th += kappa * ds
        pts.append((x, y))
    return pts


CAND_STEERS = (-1.0, -0.75, -0.5, -0.28, -0.12, 0.0, 0.12, 0.28, 0.5, 0.75, 1.0)


def plan_local(x, y, yaw, goal, occ, unknown=None, prev_steer=0.0,
               block_unknown=True):
    """在预测/深度 BEV 上评估候选弧，返回 (steer, target_speed, clearance, ok)。"""
    occ = np.asarray(occ, dtype=bool)
    occ_coords = None
    if np.any(occ):
        occ_coords = np.stack([FG[occ], LG[occ]], axis=-1)
    # 第一轮：严格集合（障碍 2.35 单元膨胀 + 可见范围外未知 1.2 单元膨胀）；
    # 若全被未知区域/过保守余量挡死，第二轮放宽（仅障碍 1.5 单元膨胀、忽略未知）。
    unk_infl = None
    if block_unknown and unknown is not None:
        unk = np.asarray(unknown, dtype=bool).copy()
        unk[:VIS_ROW0, :] = False
        unk_infl = _dilate(unk, 1.2)
    best = None
    for strict in (True, False):
        # 障碍膨胀在松弛轮也保持 2.7 单元（约 0.19 m），松弛只放宽未知区域/视线边界
        blk_infl = _dilate(occ, 2.7)
        if strict and unk_infl is not None:
            blk_infl |= unk_infl
        best = None
        for steer in CAND_STEERS:
            pts = _arc_points(steer)
            bad = False
            min_clr = 2.0
            f_pts = np.asarray([p[0] for p in pts], dtype=np.float32)
            l_pts = np.asarray([p[1] for p in pts], dtype=np.float32)
            wxs, wys = car_to_world(x, y, yaw, f_pts, l_pts)
            d_goal_pts = np.sqrt((goal[0] - wxs) ** 2 + (goal[1] - wys) ** 2)
            # 目标点之前的弧段才参与碰撞/间隙评估，避免目标后的墙把正确路径判死
            near_goal = np.where(d_goal_pts <= 0.32)[0]
            end = int(near_goal[0]) + 1 if len(near_goal) else len(pts)
            end = max(1, min(end, len(pts)))
            f_pts = f_pts[:end]; l_pts = l_pts[:end]; d_goal_pts = d_goal_pts[:end]
            rows = np.floor((f_pts - FWD_MIN) / CELL).astype(np.int32)
            cols = np.floor((l_pts + LAT_HALF) / CELL).astype(np.int32)
            inside = (rows >= 0) & (rows < N_F) & (cols >= 0) & (cols < N_L)
            if strict and block_unknown:
                off_lat = (np.abs(l_pts) > LAT_HALF - 0.5 * CELL) & (f_pts < 1.1) & (f_pts >= VIS_MIN)
                if np.any(off_lat):
                    bad = True
            if np.any(inside & blk_infl[np.clip(rows, 0, N_F - 1), np.clip(cols, 0, N_L - 1)]):
                bad = True
            if occ_coords is not None and not bad:
                d = np.sqrt((f_pts[:, None] - occ_coords[None, :, 0]) ** 2
                            + (l_pts[:, None] - occ_coords[None, :, 1]) ** 2)
                min_clr = float(d.min())
            if bad:
                continue
            d_goal = float(d_goal_pts.min())
            cost = d_goal + 0.30 * abs(steer) + 0.45 * abs(steer - prev_steer)
            cost += 2.2 * max(0.0, 0.58 - min_clr)
            if best is None or cost < best[0]:
                best = (cost, steer, min_clr, strict)
        if best is not None:
            break
    if best is None:
        return 0.0, 0.0, 0.0, False
    _, steer, clr, strict = best
    v_t = 0.17
    if clr < 0.30:
        v_t = 0.11
    if abs(steer) > 0.65:
        v_t = min(v_t, 0.09)
    if clr < 0.09:
        v_t = 0.0
    if not strict:
        v_t = min(v_t, 0.09)
    return float(steer), float(v_t), float(clr), True


# ---------------------------------------------------------------------------
# 结构信息摘要：给高层策略 / Jev 下一步使用的空间 token
# ---------------------------------------------------------------------------
def space_summary(occ, free=None):
    """将 BEV 占据压缩为可读空间摘要（9 个前向扇区的可通行比例/障碍距离）。"""
    occ = np.asarray(occ, dtype=bool)
    edges = (0.0, 0.35, 0.70, 1.05, 1.40, 1.75, 2.00)
    sectors = []
    for i in range(len(edges) - 1):
        f0, f1 = edges[i], edges[i + 1]
        m = (FG >= f0) & (FG < f1)
        sub = occ[m]
        blocked = float(sub.mean()) if sub.size else 0.0
        center_m = m & (np.abs(LG) <= 0.22)
        center_blocked = float(occ[center_m].mean()) if center_m.any() else 0.0
        sectors.append({"fwd": [f0, f1], "blocked": round(blocked, 3),
                        "center_blocked": round(center_blocked, 3)})
    return sectors
