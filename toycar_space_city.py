"""微型城市长路线场地：把真实 OSM 路线 + 道路两侧真实建筑轮廓微缩成玩具车尺度街道。

设计（2026-12 新增）：
- 路线：取 `data/osm/anting_route_loop.json` 前 prefix_m 米真实道路（保留真实转弯顺序/几何），
  等比缩放（默认 1:160）后旋转 90° 横排；
- 建筑：真实建筑 footprint -> 最小面积外接矩形（OBB），统一缩放到临街立面后方作背景/地标；
  沿路线两侧连续生成临街立面，急弯外侧放圆形转角塔楼，起终点封口，并自动补缝塔楼保证街道封闭；
- 通道：路线两侧 corridor_half（默认 0.42 m，略大于 Astra 0.4 m 盲区）内清空建筑，
  约 0.84 m 宽街道，可走 90° 弯；
- 障碍：临街一侧随机放箱子/圆桶（默认最多 14，BFS 校验 0.19 m 规划净空下起点→终点仍可达）；
- 场地自带 `map_bounds` 与静态建筑先验 `map_prior=True`（空间记忆用 `set_map_bounds` 动态扩图），
  随机小障碍不在先验内，需由 360° 深度相机实时观测。

用法（系统 Python）：
    C:\\Python314\\python.exe toycar_space_city.py --build --name anting_2700 --prefix-m 2700 --scale 160 `
        --out data/osm/anting_city_anting_2700.json --preview results/toycar_space/space_city_anting_2700_map.png
"""
import argparse
import collections
import json
import math
import os

import numpy as np

from toycar_space_env import OBSTACLE_PALETTE, PATCH_PALETTE
from toycar_space_planner import obstacle_mask
from toycar_env import write_png

HERE = os.path.dirname(os.path.abspath(__file__))
R_EARTH = 6371000.0

# 建筑颜色（偏暖灰/砖红/蓝灰，与训练期彩色小障碍区分）
BUILDING_COLORS = [
    (0.74, 0.68, 0.60, 1), (0.62, 0.66, 0.72, 1), (0.78, 0.72, 0.62, 1),
    (0.66, 0.60, 0.55, 1), (0.56, 0.63, 0.66, 1), (0.80, 0.77, 0.72, 1),
    (0.70, 0.62, 0.58, 1), (0.58, 0.60, 0.64, 1),
]


# ---------------- 基础几何 ----------------
def _hav(a, b):
    p1, p2 = math.radians(a[0]), math.radians(b[0])
    dl = math.radians(b[1] - a[1])
    x = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R_EARTH * math.asin(math.sqrt(x))


def _project(points_ll, lat0, lon0):
    """经纬度 -> 以 (lat0, lon0) 为原点的局部平面米。"""
    kx = math.cos(math.radians(lat0)) * 111320.0
    ky = 110540.0
    return np.array([[(p[1] - lon0) * kx, (p[0] - lat0) * ky] for p in points_ll],
                    dtype=np.float64)


def _convex_hull(P):
    pts = sorted(set((round(float(x), 5), round(float(y), 5)) for x, y in P))
    if len(pts) <= 2:
        return np.asarray(pts, dtype=np.float64)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.asarray(lower[:-1] + upper[:-1], dtype=np.float64)


def _min_area_obb(P):
    """最小面积外接矩形：返回 (cx, cy, hx, hy, yaw) 或 None。"""
    hull = _convex_hull(P)
    if len(hull) < 3:
        return None
    best = None
    n = len(hull)
    for i in range(n):
        e = hull[(i + 1) % n] - hull[i]
        L = math.hypot(float(e[0]), float(e[1]))
        if L < 1e-9:
            continue
        ux, uy = float(e[0]) / L, float(e[1]) / L
        vx, vy = -uy, ux
        pu = hull[:, 0] * ux + hull[:, 1] * uy
        pv = hull[:, 0] * vx + hull[:, 1] * vy
        umin, umax = float(pu.min()), float(pu.max())
        vmin, vmax = float(pv.min()), float(pv.max())
        w, h = umax - umin, vmax - vmin
        area = w * h
        if best is None or area < best[0] - 1e-12:
            uc, vc = 0.5 * (umin + umax), 0.5 * (vmin + vmax)
            cx = uc * ux + vc * vx
            cy = uc * uy + vc * vy
            yaw = math.atan2(uy, ux)
            if h > w:   # 让 hx >= hy，便于后续判断
                w, h = h, w
                yaw += 0.5 * math.pi
            best = (area, cx, cy, 0.5 * w, 0.5 * h, yaw)
    if best is None:
        return None
    return best[1], best[2], best[3], best[4], best[5]


def _obb_boundary(cx, cy, hx, hy, yaw, step=0.16, include_center=True):
    """外接矩形边界的采样点（世界坐标，沿边每 step m 一点 + 四角 + 中心）。"""
    c, s = math.cos(yaw), math.sin(yaw)
    local = []
    ny = max(1, int(math.ceil(2 * hy / step)))
    nx = max(1, int(math.ceil(2 * hx / step)))
    for k in range(ny + 1):
        y = -hy + 2 * hy * k / ny
        local.append((hx, y))
        local.append((-hx, y))
    for k in range(nx + 1):
        x = -hx + 2 * hx * k / nx
        local.append((x, hy))
        local.append((x, -hy))
    if include_center:
        local.append((0.0, 0.0))
    arr = np.asarray(local, dtype=np.float64)
    wx = cx + c * arr[:, 0] - s * arr[:, 1]
    wy = cy + s * arr[:, 0] + c * arr[:, 1]
    return np.stack([wx, wy], axis=1)


def _resample_polyline(pts, step=0.04):
    """把折线按固定步长重采样（保留端点）。"""
    pts = np.asarray(pts, dtype=np.float64)
    out = [pts[0]]
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        d = float(np.hypot(*(b - a)))
        if d < 1e-9:
            continue
        n = max(1, int(math.ceil(d / step)))
        for k in range(1, n + 1):
            out.append(a + (b - a) * (k / n))
    return np.asarray(out, dtype=np.float64)


def _min_dist_to_route(pts, rpts):
    """pts[:,None] 到 rpts 的最近距离；返回 (最小距离, 最近路线点索引)。"""
    d2 = ((pts[:, None, 0] - rpts[None, :, 0]) ** 2
          + (pts[:, None, 1] - rpts[None, :, 1]) ** 2)
    ij = np.unravel_index(int(np.argmin(d2)), d2.shape)
    return math.sqrt(float(d2[ij])), int(ij[1])


def _route_at_s(dense, cum, s):
    """按弧长 s 取折线上的点与单位切向。"""
    s = float(np.clip(s, 0.0, cum[-1]))
    k = int(np.searchsorted(cum, s))
    k = min(max(k, 1), len(dense) - 1)
    a, b = dense[k - 1], dense[k]
    seg = float(cum[k] - cum[k - 1])
    t = 0.0 if seg < 1e-9 else (s - cum[k - 1]) / seg
    p = a + (b - a) * t
    d = b - a
    L = float(np.hypot(*d))
    tang = d / max(L, 1e-9)
    return p, tang


def _parse_real_height(tags):
    if "height" in tags:
        raw = str(tags["height"]).lower().replace("m", "").strip()
        try:
            v = float(raw)
            if v > 2.0:
                return v
        except Exception:  # noqa: BLE001
            pass
    if "building:levels" in tags:
        try:
            lv = float(str(tags["building:levels"]).strip())
            if lv > 0:
                return lv * 3.2
        except Exception:  # noqa: BLE001
            pass
    kind = str(tags.get("building", "yes")).lower()
    return {
        "apartments": 18.0, "residential": 15.0, "house": 8.0,
        "commercial": 15.0, "office": 16.0, "industrial": 12.0,
        "retail": 12.0, "transportation": 14.0, "roof": 6.0,
    }.get(kind, 10.0)


def _load_buildings(paths):
    seen = {}
    for p in paths:
        if not os.path.exists(p):
            continue
        d = json.load(open(p, encoding="utf-8"))
        for e in d.get("elements", []):
            if e.get("type") == "way" and e.get("geometry") and e["id"] not in seen:
                seen[e["id"]] = e
    return list(seen.values())


def _route_prefix(route, prefix_m):
    pts = route["points"]
    cum = [0.0]
    for i in range(1, len(pts)):
        cum.append(cum[-1] + _hav(pts[i - 1], pts[i]))
    out = []
    for i, p in enumerate(pts):
        if cum[i] <= prefix_m:
            out.append(tuple(p))
        else:
            prev = pts[i - 1]
            seg = cum[i] - cum[i - 1]
            frac = 0.0 if seg < 1e-9 else (prefix_m - cum[i - 1]) / seg
            out.append((prev[0] + (pts[i][0] - prev[0]) * frac,
                        prev[1] + (pts[i][1] - prev[1]) * frac))
            break
    total = sum(_hav(out[i - 1], out[i]) for i in range(1, len(out)))
    return out, total


# ---------------- 可达性 BFS ----------------
def _bfs_reachable(block, start, goal, res, x0, y0):
    nx, ny = block.shape
    def cell(p):
        return (int(np.clip((p[0] - x0) / res, 0, nx - 1)),
                int(np.clip((p[1] - y0) / res, 0, ny - 1)))
    s0, g0 = cell(start), cell(goal)
    if block[s0] or block[g0]:
        return False
    dq = collections.deque([s0])
    seen = np.zeros_like(block, dtype=bool)
    seen[s0] = True
    while dq:
        i, j = dq.popleft()
        if (i, j) == g0:
            return True
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1),
                       (1, 1), (1, -1), (-1, 1), (-1, -1)):
            ni, nj = i + di, j + dj
            if 0 <= ni < nx and 0 <= nj < ny and not block[ni, nj] and not seen[ni, nj]:
                seen[ni, nj] = True
                dq.append((ni, nj))
    return False


# ---------------- 场地生成 ----------------
def build_city_arena(name="anting_2700", route_path="data/osm/anting_route_loop.json",
                     building_paths=None, prefix_m=2700.0, scale=160.0, band_m=1.8,
                     corridor_half=0.42, n_obstacles=16, seed=9001, obstacle_seed=7,
                     margin=0.30, facade=True, facade_depth=0.40):
    """生成微型城市场地 dict（结构完全兼容 SpaceEnv / SpaceSession 的 arena）。"""
    route_path = route_path if os.path.isabs(route_path) else os.path.join(HERE, route_path)
    if building_paths is None:
        building_paths = ["data/osm/anting_buildings.json", "data/osm/anting_buildings_sw.json"]
    bp_abs = [p if os.path.isabs(p) else os.path.join(HERE, p) for p in building_paths]
    route = json.load(open(route_path, encoding="utf-8"))

    pts_ll, real_len = _route_prefix(route, prefix_m)
    lats = [p[0] for p in pts_ll]
    lons = [p[1] for p in pts_ll]
    lat0, lon0 = sum(lats) / len(lats), sum(lons) / len(lons)

    def to_model(ll):
        xy = _project(ll, lat0, lon0) / float(scale)
        if rot_deg:
            c, s = math.cos(rot_deg), math.sin(rot_deg)
            xy = np.stack([c * xy[:, 0] - s * xy[:, 1],
                           s * xy[:, 0] + c * xy[:, 1]], axis=1)
        return xy

    # 统一旋转成横向（x 方向长边），便于俯视图/视频排版
    raw = _project(pts_ll, lat0, lon0) / float(scale)
    rot_deg = 0.0 if np.ptp(raw[:, 0]) >= np.ptp(raw[:, 1]) else 0.5 * math.pi
    route_pts = to_model(pts_ll)
    route_dense = _resample_polyline(route_pts, step=0.04)

    # ---- 建筑：真实 footprint -> OBB -> 选带内 -> 退到街道界面之后作为背景/地标 ----
    facade_inner = corridor_half + 0.045
    real_min_dist = facade_inner + float(facade_depth) + 0.035 if facade else corridor_half + 0.02
    buildings = []
    dropped_shift = 0
    for e in _load_buildings(bp_abs):
        g = e.get("geometry") or []
        if len(g) < 4:
            continue
        ll = [(q["lat"], q["lon"]) for q in g[:-1]]
        P = to_model(ll)
        area_real = 0.5 * abs(float(np.dot(P[:, 0], np.roll(P[:, 1], 1))
                                     - np.dot(P[:, 1], np.roll(P[:, 0], 1)))) * scale * scale
        if area_real < 40.0:
            continue
        obb = _min_area_obb(P)
        if obb is None:
            continue
        cx, cy, hx, hy, yaw = obb
        hx, hy = max(float(hx), 0.042), max(float(hy), 0.036)
        boundary = _obb_boundary(cx, cy, hx, hy, yaw, step=0.16, include_center=True)
        d0, _ = _min_dist_to_route(boundary, route_dense)
        if d0 > band_m:
            continue
        # 与街道界面/走廊冲突：沿远离最近路线点方向平移到界面之后（保留为背景/地标）
        shifted = 0.0
        ok_shift = False
        for _ in range(8):
            boundary = _obb_boundary(cx, cy, hx, hy, yaw, step=0.16, include_center=True)
            d, ridx = _min_dist_to_route(boundary, route_dense)
            if d >= real_min_dist:
                ok_shift = True
                break
            v = np.array([cx, cy]) - route_dense[ridx]
            nv = float(np.hypot(v[0], v[1]))
            if nv < 1e-4:
                # 建筑中心恰好压在路线上：用路线法向任选一侧
                k = min(ridx + 2, len(route_dense) - 1)
                tang = route_dense[k] - route_dense[max(ridx - 2, 0)]
                v = np.array([-tang[1], tang[0]])
                nv = float(np.hypot(v[0], v[1])) or 1.0
            v = v / nv
            step = (real_min_dist + 0.01 - d)
            if shifted + step > 1.30:
                break
            cx += float(v[0]) * step
            cy += float(v[1]) * step
            shifted += step
        if not ok_shift:
            dropped_shift += 1
            continue
        tags = e.get("tags", {})
        h_real = _parse_real_height(tags)
        h_total = float(np.clip(3.0 * h_real / float(scale), 0.30, 0.70))
        col = BUILDING_COLORS[int(e["id"]) % len(BUILDING_COLORS)]
        buildings.append(dict(
            kind="box", x=float(cx), y=float(cy),
            half=(float(hx), float(hy), float(h_total / 2.0)), yaw=float(yaw),
            rgba=col, building=True, name=str(tags.get("name", "")),
            shifted_m=round(shifted, 3),
        ))

    # ---- 街道界面：两侧连续临街建筑 + 两端封口，形成一条封闭的微缩街道 ----
    before_infill = len(buildings)
    n_repair = 0
    if facade:
        # 路线两端各沿切线延长 0.8 m 再布临街建筑，和两端封口墙严密搭接（否则端点旁漏缝）
        s0 = route_dense[0]
        e0 = route_dense[-1]
        k0 = min(5, len(route_dense) - 1)
        ke = max(len(route_dense) - 6, 0)
        t0 = route_dense[k0] - route_dense[0]
        t0 = t0 / max(float(np.hypot(t0[0], t0[1])), 1e-9)
        t1 = route_dense[-1] - route_dense[ke]
        t1 = t1 / max(float(np.hypot(t1[0], t1[1])), 1e-9)
        pre = np.array([s0 - t0 * d for d in np.arange(0.80, 0.0, -0.04)], dtype=np.float64)
        post = np.array([e0 + t1 * d for d in np.arange(0.04, 0.81, 0.04)], dtype=np.float64)
        route_ext = np.vstack([pre, route_dense, post])
        facades = _build_street_facades(route_ext, corridor_half,
                                        rng=np.random.default_rng(int(seed) + 17),
                                        facade_depth=real_min_dist - facade_inner - 0.035)
        buildings.extend(facades)
        plugs = _turn_plugs(route_ext, corridor_half,
                            rng=np.random.default_rng(int(seed) + 23))
        buildings.extend(plugs)
        # 起点背后封口 + 终点前方封口（街道两端封闭，防止掉头/绕行抄近路）
        for cc, tt, nm in ((s0 - t0 * 0.47, t0, "起点封口"),
                           (e0 + t1 * 0.72, t1, "终点封口")):
            buildings.append(dict(
                kind="box", x=float(cc[0]), y=float(cc[1]),
                half=(0.17, 0.92, 0.225), yaw=float(math.atan2(tt[1], tt[0])),
                rgba=BUILDING_COLORS[3], building=True, infill=True,
                name=nm, shifted_m=0.0))
        # 自动封堵残留漏缝（弯角、立面接缝等）
        n_repair = _seal_street_leaks(route_dense, buildings, corridor_half,
                                      rng=np.random.default_rng(int(seed) + 29))

    # ---- 平移使场地从 (0,0) 开始（四周留 margin） ----
    all_pts = [route_pts]
    for ob in buildings:
        if ob["kind"] == "box":
            all_pts.append(_obb_boundary(ob["x"], ob["y"], ob["half"][0], ob["half"][1],
                                         ob["yaw"], step=0.25, include_center=False))
        else:
            all_pts.append(np.array([[ob["x"] + ob["r"] * math.cos(t),
                                      ob["y"] + ob["r"] * math.sin(t)]
                                     for t in np.linspace(0, 2 * math.pi, 24, endpoint=False)]))
    cat = np.concatenate(all_pts, axis=0)
    minx, maxx = float(cat[:, 0].min()), float(cat[:, 0].max())
    miny, maxy = float(cat[:, 1].min()), float(cat[:, 1].max())
    ox, oy = margin - minx, margin - miny
    route_pts = route_pts + np.array([ox, oy])
    route_dense = route_dense + np.array([ox, oy])
    for ob in buildings:
        ob["x"] += ox
        ob["y"] += oy
    W = (maxx - minx) + 2.0 * margin
    H = (maxy - miny) + 2.0 * margin
    start = [float(route_pts[0][0]), float(route_pts[0][1])]
    goal = [float(route_pts[-1][0]), float(route_pts[-1][1])]
    d0 = route_pts[1] - route_pts[0]
    start_yaw = float(math.atan2(d0[1], d0[0]))

    # ---- 街道障碍：不堵死通道，BFS 校验起点→终点仍可达 ----
    rng = np.random.default_rng(int(obstacle_seed) + 1000 * int(seed % 97) + 31)
    cum = [0.0]
    for i in range(1, len(route_dense)):
        cum.append(cum[-1] + float(np.hypot(*(route_dense[i] - route_dense[i - 1]))))
    route_len = float(cum[-1])
    res = 0.07
    plan_margin = 0.19     # 与导航势场 block_radius 一致：校验规划层面仍可通行
    xs = np.arange(0.5 * res, W, res)
    ys = np.arange(0.5 * res, H, res)
    XX, YY = np.meshgrid(xs, ys, indexing="ij")
    base_block = (XX < plan_margin) | (XX > W - plan_margin) | (YY < plan_margin) | (YY > H - plan_margin)
    for ob in buildings:
        base_block |= obstacle_mask({"obstacles": [ob]}, XX, YY, margin=plan_margin)

    # 弯道前后 0.8 m 内不放小障碍（0.93 m 宽街道转弯会用到内侧/外侧净空，放障碍会把弯堵死）
    corner_s = []
    win = 8
    for i in range(win, len(route_dense) - win):
        t_a = route_dense[i] - route_dense[i - win]
        t_b = route_dense[i + win] - route_dense[i]
        ang = abs(math.atan2(t_a[0] * t_b[1] - t_a[1] * t_b[0],
                             t_a[0] * t_b[0] + t_a[1] * t_b[1]))
        if ang > math.radians(20.0):
            corner_s.append(cum[i])
    corners = []
    for s in corner_s:
        if not corners or s - corners[-1] > 0.45:
            corners.append(s)

    small = []
    s_used = []
    attempts = 0
    obs_block = np.zeros_like(base_block)
    while len(small) < int(n_obstacles) and attempts < int(n_obstacles) * 120:
        attempts += 1
        s = float(rng.uniform(0.9, route_len - 1.0))
        if any(abs(s - q) < 0.45 for q in s_used):
            continue
        if any(abs(s - sc) < 0.80 for sc in corners):
            continue
        p, tang = _route_at_s(route_dense, cum, s)
        normal = np.array([-tang[1], tang[0]])
        rgba = OBSTACLE_PALETTE[int(rng.integers(0, len(OBSTACLE_PALETTE)))]
        if rng.random() < 0.6:
            hx = float(rng.uniform(0.045, 0.085))
            hy = float(rng.uniform(0.045, 0.075))
            hz = float(rng.uniform(0.07, 0.13))
            yaw = float(math.atan2(tang[1], tang[0]) + rng.uniform(-0.35, 0.35))
            r_eff = math.hypot(hx, hy)
            is_box = True
        else:
            r_eff = float(rng.uniform(0.055, 0.09))
            hz = float(rng.uniform(0.07, 0.13))
            is_box = False
        # 障碍靠街道一侧放置，另一侧留出 ≥0.52 m 通道（规划净空 0.19 m 下仍可绕行）
        side = 1.0 if rng.random() < 0.5 else -1.0
        lat = side * (r_eff + float(rng.uniform(0.08, 0.13)))
        cxy = p + normal * lat
        if is_box:
            cand = dict(kind="box", x=float(cxy[0]), y=float(cxy[1]),
                        half=(hx, hy, hz), yaw=yaw, rgba=rgba)
        else:
            cand = dict(kind="cylinder", x=float(cxy[0]), y=float(cxy[1]),
                        r=r_eff, hz=hz, rgba=rgba)
        if cand["x"] - r_eff < 0.16 or cand["x"] + r_eff > W - 0.16:
            continue
        if cand["y"] - r_eff < 0.16 or cand["y"] + r_eff > H - 0.16:
            continue
        if math.hypot(cand["x"] - start[0], cand["y"] - start[1]) < 1.0:
            continue
        if math.hypot(cand["x"] - goal[0], cand["y"] - goal[1]) < 1.1:
            continue
        if any(math.hypot(cand["x"] - o["x"], cand["y"] - o["y"])
               < r_eff + _obs_radius(o) + 0.20 for o in small):
            continue
        # 不与建筑重叠
        probe = np.array([[cand["x"] + r_eff * math.cos(a), cand["y"] + r_eff * math.sin(a)]
                          for a in np.linspace(0, 2 * math.pi, 9, endpoint=False)] + [cxy])
        bmask = obstacle_mask({"obstacles": buildings}, probe[:, 0], probe[:, 1], margin=0.02)
        if np.any(bmask):
            continue
        # BFS 校验（规划净空 0.19 m）：把已接受的小障碍一起算上，确保联合仍能到终点
        cand_block = obstacle_mask({"obstacles": [cand]}, XX, YY, margin=plan_margin)
        block = base_block | obs_block | cand_block
        if not _bfs_reachable(block, start, goal, res, float(xs[0]), float(ys[0])):
            continue
        small.append(cand)
        s_used.append(s)
        obs_block |= cand_block
    # 精确 BFS 校验（可选打印）
    block_final = base_block | obs_block
    reachable = _bfs_reachable(block_final, start, goal, res, float(xs[0]), float(ys[0]))

    # ---- 边界墙、地面纹理块、光照（与随机场地同一套视觉风格） ----
    wall_rgba = (0.55, 0.52, 0.48, 1)
    walls = [
        dict(kind="box", x=-0.04, y=0.5 * H, half=(0.04, 0.5 * H + 0.08, 0.17),
             yaw=0.0, rgba=wall_rgba, wall=True),
        dict(kind="box", x=W + 0.04, y=0.5 * H, half=(0.04, 0.5 * H + 0.08, 0.17),
             yaw=0.0, rgba=wall_rgba, wall=True),
        dict(kind="box", x=0.5 * W, y=-0.04, half=(0.5 * W + 0.08, 0.04, 0.17),
             yaw=0.0, rgba=wall_rgba, wall=True),
        dict(kind="box", x=0.5 * W, y=H + 0.04, half=(0.5 * W + 0.08, 0.04, 0.17),
             yaw=0.0, rgba=wall_rgba, wall=True),
    ]
    patches = []
    for _ in range(12):
        col = PATCH_PALETTE[int(rng.integers(0, len(PATCH_PALETTE)))]
        patches.append(dict(x=float(rng.uniform(0.3, W - 0.3)),
                            y=float(rng.uniform(0.3, H - 0.3)),
                            r=float(rng.uniform(0.25, 0.65)), rgba=col))
    lrng = np.random.default_rng(int(seed) + 131)
    lighting = dict(
        sun_diffuse=tuple(float(v) for v in lrng.uniform(0.40, 0.62, 3)),
        sun_ambient=tuple(float(v) for v in lrng.uniform(0.18, 0.32, 3)),
        sun_dir=(float(lrng.uniform(0.15, 0.35)), float(lrng.uniform(-0.45, -0.25)), -1.0),
        fill_diffuse=tuple(float(v) for v in lrng.uniform(0.10, 0.22, 3)),
        sky_rgb1=tuple(float(v) for v in lrng.uniform([0.35, 0.45, 0.55], [0.55, 0.65, 0.78])),
        sky_rgb2=tuple(float(v) for v in lrng.uniform(0.04, 0.10, 3)),
        ground_rgb1=tuple(float(v) for v in lrng.uniform(0.38, 0.62, 3)),
        ground_rgb2=tuple(float(v) for v in lrng.uniform(0.28, 0.50, 3)),
        shadows=bool(lrng.random() < 0.8),
    )

    # 地图范围：场地四壁外再留 0.15 m，并取整到 0.05 m 栅格
    mres = 0.05
    mx0 = math.floor((0.0 - 0.15) / mres) * mres
    my0 = math.floor((0.0 - 0.15) / mres) * mres
    mx1 = math.ceil((W + 0.15) / mres) * mres
    my1 = math.ceil((H + 0.15) / mres) * mres

    # 路线绘图点（约 0.12 m 一点）
    stride = max(1, int(round(0.12 / 0.04)))
    route_draw = [[round(float(p[0]), 4), round(float(p[1]), 4)]
                  for p in route_dense[::stride]]
    if not np.allclose(route_draw[-1], route_dense[-1]):
        route_draw.append([round(float(route_dense[-1][0]), 4),
                           round(float(route_dense[-1][1]), 4)])

    arena = {
        "seed": int(seed), "name": name, "kind": "city",
        "start": start, "start_yaw": round(start_yaw, 5), "goal": goal,
        "bounds": [[0.0, round(W, 4)], [0.0, round(H, 4)]],
        "map_bounds": [round(mx0, 4), round(mx1, 4), round(my0, 4), round(my1, 4)],
        "obstacles": walls + buildings + small,
        "patches": patches, "lighting": lighting,
        "route": route_draw,
        "route_len_m": round(route_len, 2),
        "real_route_m": round(real_len, 1),
        "prefix_m": float(prefix_m),
        "scale": float(scale),
        "band_m": float(band_m),
        "corridor_half": float(corridor_half),
        "n_buildings": len(buildings),
        "map_prior": True,   # 静态城市地图（建筑/墙）作为已知地图先验；小障碍仍需深度观测
        "n_real_buildings": before_infill,
        "n_infill_buildings": len(buildings) - before_infill,
        "n_repair_buildings": int(n_repair),
        "n_small_obstacles": len(small),
        "dropped_shift": int(dropped_shift),
        "reachable_bfs": bool(reachable),
        "source": {
            "route": os.path.relpath(route_path, HERE).replace("\\", "/"),
            "buildings": [os.path.relpath(p, HERE).replace("\\", "/") for p in bp_abs],
            "lat0": lat0, "lon0": lon0, "rot_deg": round(math.degrees(rot_deg), 1),
            "obstacle_seed": int(obstacle_seed),
        },
    }
    return arena


def _obb_corners(cx, cy, hx, hy, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    local = [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)]
    return np.array([[cx + c * x - s * y, cy + s * x + c * y] for x, y in local])


def _obb_overlap(a, b, margin=0.015):
    """两个 OBB 是否重叠（SAT；a=(cx,cy,hx,hy,yaw)）。margin>0 时先各扩 margin。"""
    ca = _obb_corners(a[0], a[1], a[2] + margin, a[3] + margin, a[4])
    cb = _obb_corners(b[0], b[1], b[2] + margin, b[3] + margin, b[4])
    axes = []
    for yaw in (a[4], b[4]):
        axes.append((math.cos(yaw), math.sin(yaw)))
        axes.append((-math.sin(yaw), math.cos(yaw)))
    for ax in axes:
        pa = ca[:, 0] * ax[0] + ca[:, 1] * ax[1]
        pb = cb[:, 0] * ax[0] + cb[:, 1] * ax[1]
        if pa.max() < pb.min() + 1e-9 or pb.max() < pa.min() + 1e-9:
            return False
    return True


def _build_street_facades(route_dense, corridor_half, rng, facade_depth=0.40):
    """沿路线两侧连续布置「街道界面」建筑（0.36–0.55 m 开间、0.32–0.40 m 进深），
    内立面离路线中心 corridor_half+0.045 m，仅留 2.5–6 cm 细缝（小车过不去），
    使街道两侧形成连续城市界面；真实 OSM 建筑全部退到界面临街面之后作为背景/地标。
    这样长路线只能沿真实街道走，不会出现废弃空地直线穿越，也更像微缩城市。"""
    cum = [0.0]
    for i in range(1, len(route_dense)):
        cum.append(cum[-1] + float(np.hypot(*(route_dense[i] - route_dense[i - 1]))))
    route_len = float(cum[-1])
    inner = corridor_half + 0.045
    facades = []
    for side in (1.0, -1.0):
        s = 0.0
        while s < route_len - 0.06:
            Lb = float(rng.uniform(0.36, 0.55))
            Db = float(rng.uniform(0.32, facade_depth))
            seam = float(rng.uniform(0.025, 0.06))
            sc = s + 0.5 * Lb
            if sc > route_len - 0.04:
                break
            p, tang = _route_at_s(route_dense, cum, sc)
            normal = np.array([-tang[1], tang[0]])
            cxy = p + normal * (side * (inner + 0.5 * Db))
            yaw = float(math.atan2(tang[1], tang[0]))
            cand = (float(cxy[0]), float(cxy[1]), 0.5 * Lb, 0.5 * Db, yaw)
            boundary = _obb_boundary(cand[0], cand[1], cand[2], cand[3], cand[4],
                                     step=0.12, include_center=False)
            dmin, _ = _min_dist_to_route(boundary, route_dense)
            if dmin >= corridor_half + 0.025:
                h_total = float(rng.uniform(0.30, 0.58))
                col = BUILDING_COLORS[int(rng.integers(0, len(BUILDING_COLORS)))]
                ob = dict(kind="box", x=cand[0], y=cand[1],
                          half=(cand[2], cand[3], h_total / 2.0), yaw=cand[4],
                          rgba=col, building=True, infill=True, name="", shifted_m=0.0)
                facades.append(ob)
                s = sc + 0.5 * Lb + seam
            else:
                # 弯道内侧会侵入走廊：跳过一点，沿街继续
                s += 0.12
    return facades


def _turn_plugs(route_dense, corridor_half, rng, win=8, thresh_deg=25.0):
    """在路线急弯的「外侧空隙」放圆形转角塔楼，补上两段临街立面之间的楔形缺口
    （否则小车可沿墙角外侧切出去、绕到建筑背后的空地抄近路）。
    圆塔中心在弯角外侧方向 (tin - tout) 上，圆边界离转弯中心 ≥ corridor_half+0.05，
    不侵入可行驶走廊。"""
    n = len(route_dense)
    if n < 2 * win + 2:
        return []
    ang = np.zeros(n)
    for i in range(win, n - win):
        t1 = route_dense[i] - route_dense[i - win]
        t2 = route_dense[i + win] - route_dense[i]
        a1 = math.atan2(float(t1[1]), float(t1[0]))
        a2 = math.atan2(float(t2[1]), float(t2[0]))
        ang[i] = abs((a2 - a1 + math.pi) % (2 * math.pi) - math.pi)
    thr = math.radians(thresh_deg)
    clusters = []
    i = win
    while i < n - win:
        if ang[i] >= thr:
            j = i
            while j + 1 < n - win and ang[j + 1] >= thr * 0.6:
                j += 1
            clusters.append((i, j))
            i = j + 1
        else:
            i += 1
    plugs = []
    for a, b in clusters:
        idx = max(range(a, b + 1), key=lambda k: ang[k])
        c = route_dense[idx]
        t1 = route_dense[idx] - route_dense[max(0, idx - win)]
        t2 = route_dense[min(n - 1, idx + win)] - route_dense[idx]
        t1 = t1 / max(float(np.hypot(*t1)), 1e-9)
        t2 = t2 / max(float(np.hypot(*t2)), 1e-9)
        delta = math.atan2(t1[0] * t2[1] - t1[1] * t2[0], t1[0] * t2[0] + t1[1] * t2[1])
        if abs(delta) < math.radians(20.0):
            continue
        u = t1 - t2   # 弯角外侧方向
        nu = float(np.hypot(*u))
        if nu < 0.25:
            continue
        u = u / nu
        placed = False
        for rf in (0.42, 0.36, 0.30):
            dist = corridor_half + 0.05 + rf
            cx, cy = float(c[0] + u[0] * dist), float(c[1] + u[1] * dist)
            probe = np.array([[cx + rf * math.cos(t), cy + rf * math.sin(t)]
                              for t in np.linspace(0, 2 * math.pi, 24, endpoint=False)])
            dmin, _ = _min_dist_to_route(probe, route_dense)
            if dmin < corridor_half + 0.03:
                continue
            h_total = float(rng.uniform(0.42, 0.62))
            col = BUILDING_COLORS[int(rng.integers(0, len(BUILDING_COLORS)))]
            plugs.append(dict(kind="cylinder", x=cx, y=cy, r=rf, hz=h_total / 2.0,
                              rgba=col, building=True, infill=True,
                              name="转角塔楼", shifted_m=0.0))
            placed = True
            break
        if not placed:
            continue
    return plugs


def _seal_street_leaks(route_dense, buildings, corridor_half, rng, max_iter=30,
                       clearance=0.08, grid_res=0.06):
    """自动封堵街道界面残留的漏缝：在静态图上从起点做 BFS（按物理净空 0.08 m 判通行），
    若可达区域跑出路线走廊（> corridor_half+0.12 m），就在第一次漏出的位置放一座
    贴着走廊边界的圆形塔楼，直到街道完全封闭（或达到迭代上限）。
    只补静态建筑，不改变可行驶走廊（圆塔边界始终离路线 ≥ corridor_half+0.02 m）。"""
    added = 0
    for _ in range(int(max_iter)):
        all_pts = [route_dense]
        for ob in buildings:
            if ob["kind"] == "box":
                all_pts.append(_obb_boundary(ob["x"], ob["y"], ob["half"][0], ob["half"][1],
                                             ob["yaw"], step=0.30, include_center=False))
            else:
                all_pts.append(np.array([[ob["x"] + ob["r"] * math.cos(t),
                                          ob["y"] + ob["r"] * math.sin(t)]
                                         for t in np.linspace(0, 2 * math.pi, 16, endpoint=False)]))
        cat = np.concatenate(all_pts, axis=0)
        x0, x1 = float(cat[:, 0].min()) - 0.5, float(cat[:, 0].max()) + 0.5
        y0, y1 = float(cat[:, 1].min()) - 0.5, float(cat[:, 1].max()) + 0.5
        xs = np.arange(x0 + 0.5 * grid_res, x1, grid_res)
        ys = np.arange(y0 + 0.5 * grid_res, y1, grid_res)
        XX, YY = np.meshgrid(xs, ys, indexing="ij")
        block = obstacle_mask({"obstacles": buildings}, XX, YY, margin=clearance)
        # 路线走廊附近单元（圆柱并集近似距离 ≤ corridor_half+0.12）
        near = np.zeros(block.shape, dtype=bool)
        reach = corridor_half + 0.12
        rr = int(math.ceil(reach / grid_res))
        offs = [(di, dj) for di in range(-rr, rr + 1) for dj in range(-rr, rr + 1)
                if (di * grid_res) ** 2 + (dj * grid_res) ** 2 <= reach * reach]
        for p in route_dense[::2]:
            ci = int(round((p[0] - xs[0]) / grid_res))
            cj = int(round((p[1] - ys[0]) / grid_res))
            for di, dj in offs:
                ii, jj = ci + di, cj + dj
                if 0 <= ii < block.shape[0] and 0 <= jj < block.shape[1]:
                    near[ii, jj] = True
        def cell(p):
            return (int(np.clip(round((p[0] - xs[0]) / grid_res), 0, block.shape[0] - 1)),
                    int(np.clip(round((p[1] - ys[0]) / grid_res), 0, block.shape[1] - 1)))
        s0 = cell(route_dense[0])
        g0 = cell(route_dense[-1])
        dist = np.full(block.shape, -1, dtype=np.int32)
        prev = {}
        dq = collections.deque([s0])
        dist[s0] = 0
        while dq:
            i, j = dq.popleft()
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1),
                           (1, 1), (1, -1), (-1, 1), (-1, -1)):
                ni, nj = i + di, j + dj
                if (0 <= ni < block.shape[0] and 0 <= nj < block.shape[1]
                        and not block[ni, nj] and dist[ni, nj] < 0):
                    dist[ni, nj] = dist[i, j] + 1
                    prev[(ni, nj)] = (i, j)
                    dq.append((ni, nj))
        if dist[g0] < 0:
            # 街道被堵死：不应发生（说明约束过紧），停止封堵
            break
        far = (dist >= 0) & (~near)
        if not far.any():
            break
        # 最先漏出的远端单元
        cand = np.argwhere(far)
        k = int(np.argmin(dist[far]))
        target = (int(cand[k, 0]), int(cand[k, 1]))
        path = [target]
        while path[-1] != s0:
            path.append(prev[path[-1]])
        path.reverse()
        leave = None
        for idx in range(1, len(path)):
            i, j = path[idx]
            if not near[i, j]:
                leave = (i, j)
                break
        if leave is None:
            break
        lx = float(xs[leave[0]])
        ly = float(ys[leave[1]])
        pl = np.array([lx, ly])
        d2 = np.sum((route_dense - pl[None, :]) ** 2, axis=1)
        c_near = route_dense[int(np.argmin(d2))]
        u = pl - c_near
        nu = float(np.hypot(u[0], u[1]))
        if nu < 1e-3:
            break
        u = u / nu
        placed = False
        # 标准档：圆塔边界离路线 ≥ corridor_half+0.02；若弯角处各半径都放不下，
        # 松弛档允许圆塔贴着走廊边界（最窄仍 ≥ corridor_half-0.015，约 0.81 m 宽）
        for need, radii in ((corridor_half + 0.02, (0.36, 0.30, 0.24, 0.20)),
                            (corridor_half - 0.015,
                             (0.50, 0.42, 0.36, 0.30, 0.24, 0.20, 0.16, 0.14, 0.12))):
            for rf in radii:
                dist_c = corridor_half + 0.03 + rf
                cx, cy = float(c_near[0] + u[0] * dist_c), float(c_near[1] + u[1] * dist_c)
                probe = np.array([[cx + rf * math.cos(t), cy + rf * math.sin(t)]
                                  for t in np.linspace(0, 2 * math.pi, 24, endpoint=False)])
                dmin, _ = _min_dist_to_route(probe, route_dense)
                if dmin < need:
                    continue
                h_total = float(rng.uniform(0.44, 0.62))
                col = BUILDING_COLORS[int(rng.integers(0, len(BUILDING_COLORS)))]
                buildings.append(dict(kind="cylinder", x=cx, y=cy, r=rf, hz=h_total / 2.0,
                                      rgba=col, building=True, infill=True, repair=True,
                                      name="补缝塔楼", shifted_m=0.0))
                placed = True
                added += 1
                break
            if placed:
                break
        if not placed:
            break
    return added


def _obs_radius(o):
    if o["kind"] == "box":
        return math.hypot(o["half"][0], o["half"][1])
    return float(o["r"])


def load_city_arena(path):
    """读取已生成的城市场地 JSON（相对路径基于 jev-drive 根目录）。"""
    p = path if os.path.isabs(path) else os.path.join(HERE, path)
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def save_city_arena(arena, path):
    p = path if os.path.isabs(path) else os.path.join(HERE, path)
    os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(arena, f, ensure_ascii=False)
    return p


# ---------------- 俯视预览图（纯 numpy + write_png，不依赖 PIL） ----------------
def render_topdown(arena, out_path, px_per_m=72):
    bx0, bx1 = arena["bounds"][0]
    by0, by1 = arena["bounds"][1]
    W = int(round((bx1 - bx0) * px_per_m))
    H = int(round((by1 - by0) * px_per_m))
    img = np.full((H, W, 3), (238, 238, 232), dtype=np.uint8)

    def to_px(x, y):
        return (x - bx0) * px_per_m, H - 1 - (y - by0) * px_per_m

    # 地面纹理块
    yy, xx = np.mgrid[0:H, 0:W]
    wx = bx0 + (xx + 0.5) / px_per_m
    wy = by0 + (H - 1 - yy + 0.5) / px_per_m
    for pt in arena.get("patches", []):
        m = (wx - pt["x"]) ** 2 + (wy - pt["y"]) ** 2 <= pt["r"] ** 2
        col = np.array(pt["rgba"][:3]) * 255.0
        img[m] = (0.55 * img[m] + 0.45 * col).astype(np.uint8)
    # 障碍/建筑
    for ob in arena["obstacles"]:
        rad = _obs_radius(ob)
        x0 = max(0, int((ob["x"] - rad - bx0) * px_per_m) - 2)
        x1 = min(W, int((ob["x"] + rad - bx0) * px_per_m) + 3)
        y0 = max(0, int(H - (ob["y"] + rad - by0) * px_per_m) - 2)
        y1 = min(H, int(H - (ob["y"] - rad - by0) * px_per_m) + 3)
        if x1 <= x0 or y1 <= y0:
            continue
        sub_wx = bx0 + (np.arange(x0, x1)[None, :] + 0.5) / px_per_m
        sub_wy = by0 + (H - 1 - np.arange(y0, y1)[:, None] + 0.5) / px_per_m
        if ob["kind"] == "box":
            dx = sub_wx - ob["x"]
            dy = sub_wy - ob["y"]
            c, s = math.cos(ob["yaw"]), math.sin(ob["yaw"])
            lx = c * dx + s * dy
            ly = -s * dx + c * dy
            m = (np.abs(lx) <= ob["half"][0]) & (np.abs(ly) <= ob["half"][1])
        else:
            m = (sub_wx - ob["x"]) ** 2 + (sub_wy - ob["y"]) ** 2 <= ob["r"] ** 2
        if ob.get("wall"):
            col = (150, 145, 140)
        elif ob.get("building"):
            col = tuple(int(255 * v) for v in ob["rgba"][:3])
        else:
            col = tuple(int(255 * v) for v in ob["rgba"][:3])
        img[y0:y1, x0:x1][m] = col
    # 路线（蓝色细线）
    rp = arena.get("route") or []
    for i in range(len(rp) - 1):
        ax, ay = to_px(*rp[i])
        bx, by = to_px(*rp[i + 1])
        n = max(1, int(max(abs(bx - ax), abs(by - ay))))
        for k in range(n + 1):
            t = k / n
            px, py = int(ax + (bx - ax) * t), int(ay + (by - ay) * t)
            for ddx, ddy in ((0, 0), (1, 0), (0, 1), (1, 1)):
                qx, qy = px + ddx, py + ddy
                if 0 <= qx < W and 0 <= qy < H:
                    img[qy, qx] = (70, 150, 230)
    # 起点（红）与终点（绿）
    sx, sy = to_px(*arena["start"])
    gx, gy = to_px(*arena["goal"])
    rr = max(4, int(0.14 * px_per_m))
    for cx, cy, col in ((sx, sy, (220, 60, 60)), (gx, gy, (40, 190, 80))):
        m = (xx - cx) ** 2 + (yy - cy) ** 2 <= rr * rr
        img[m] = col
    yaw = float(arena.get("start_yaw", 0.0))
    ex, ey = sx + math.cos(yaw) * 0.35 * px_per_m, sy - math.sin(yaw) * 0.35 * px_per_m
    for k in range(30):
        t = k / 29.0
        px, py = int(sx + (ex - sx) * t), int(sy + (ey - sy) * t)
        if 0 <= px < W and 0 <= py < H:
            img[max(0, py - 2):min(H, py + 3), max(0, px - 2):min(W, px + 3)] = (220, 60, 60)
    out_path = out_path if os.path.isabs(out_path) else os.path.join(HERE, out_path)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    write_png(out_path, img)
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--name", default="anting_2700")
    ap.add_argument("--route", default="data/osm/anting_route_loop.json")
    ap.add_argument("--buildings", default="data/osm/anting_buildings.json,data/osm/anting_buildings_sw.json")
    ap.add_argument("--prefix-m", type=float, default=2700.0)
    ap.add_argument("--scale", type=float, default=160.0)
    ap.add_argument("--band-m", type=float, default=1.8)
    ap.add_argument("--corridor-half", type=float, default=0.42)
    ap.add_argument("--n-obstacles", type=int, default=14)
    ap.add_argument("--seed", type=int, default=9001)
    ap.add_argument("--obstacle-seed", type=int, default=7)
    ap.add_argument("--out", default=None)
    ap.add_argument("--preview", default=None)
    ap.add_argument("--load", default=None, help="读取已有场地 JSON 只做预览")
    args = ap.parse_args()

    if args.load:
        arena = load_city_arena(args.load)
        out_json = os.path.join(HERE, args.load)
    elif args.build:
        arena = build_city_arena(
            name=args.name, route_path=args.route,
            building_paths=[p.strip() for p in args.buildings.split(",") if p.strip()],
            prefix_m=args.prefix_m, scale=args.scale, band_m=args.band_m,
            corridor_half=args.corridor_half, n_obstacles=args.n_obstacles,
            seed=args.seed, obstacle_seed=args.obstacle_seed)
        out_json = args.out or f"data/osm/anting_city_{args.name}.json"
        out_json = save_city_arena(arena, out_json)
    else:
        raise SystemExit("需要 --build 或 --load")

    W = arena["bounds"][0][1] - arena["bounds"][0][0]
    H = arena["bounds"][1][1] - arena["bounds"][1][0]
    mx0, mx1, my0, my1 = arena["map_bounds"]
    print(f"city {arena.get('name')} -> {out_json}")
    print(f"  real route {arena.get('real_route_m'):.0f} m @ 1:{arena.get('scale'):.0f} -> "
          f"model route {arena.get('route_len_m'):.2f} m (prefix {arena.get('prefix_m'):.0f} m)")
    print(f"  arena {W:.2f} x {H:.2f} m; map grid "
          f"{int(round((mx1 - mx0) / 0.05))} x {int(round((my1 - my0) / 0.05))} "
          f"= {int(round((mx1 - mx0) / 0.05)) * int(round((my1 - my0) / 0.05))} cells")
    print(f"  buildings {arena.get('n_buildings')} (real {arena.get('n_real_buildings')} + "
          f"facade/plug/closure {arena.get('n_infill_buildings')}, repair {arena.get('n_repair_buildings')}, "
          f"dropped_shift={arena.get('dropped_shift')}), "
          f"small obstacles {arena.get('n_small_obstacles')}, "
          f"reachable_bfs={arena.get('reachable_bfs')}")
    print(f"  start {[round(v, 2) for v in arena['start']]} yaw={math.degrees(arena['start_yaw']):.0f}deg "
          f"goal {[round(v, 2) for v in arena['goal']]}")
    if args.preview:
        p = render_topdown(arena, args.preview)
        print("  preview ->", p)


if __name__ == "__main__":
    main()
