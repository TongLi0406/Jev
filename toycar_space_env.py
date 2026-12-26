"""无车道随机空间场景（MuJoCo，系统 Python）：障碍物之间的自由空间 + 可行到目标的场地。

与 toycar_env.py 的固定车道场景不同：这里没有车道线/暗灰路面语义，地面全是可通行区域，
障碍物是随机形状/颜色/位置的三维体积，终点由导航给定。XML 源文件只读，不修改用户文件。
"""
import collections
import math
import re

import mujoco
import numpy as np

from toycar_env import (
    XML_SRC, IMG_W, IMG_H, GRAV, WHEELBASE,
    TAU_STALL_AXLE, OMEGA0_AXLE, TAU_CURRENT_LIMIT, steering_cmd, motor_current,
    PAN_NO_LOAD_SPEED, PAN_TORQUE_MAX, PAN_SPEED_KP, PAN_FRICTION_FF, PAN_DAMPING,
    wrap_pi,
)
from toycar_space_planner import obstacle_mask, world_to_car

# 场地边界（m）
PLAY_X = (-0.40, 5.40)
PLAY_Y = (-1.70, 1.70)
GOAL_RADIUS = 0.22

OBSTACLE_PALETTE = [
    (0.85, 0.15, 0.12, 1), (0.90, 0.45, 0.10, 1), (0.25, 0.55, 0.30, 1),
    (0.20, 0.40, 0.78, 1), (0.58, 0.58, 0.62, 1), (0.48, 0.33, 0.20, 1),
    (0.88, 0.86, 0.78, 1), (0.75, 0.25, 0.62, 1), (0.18, 0.18, 0.20, 1),
]
PATCH_PALETTE = [
    (0.46, 0.39, 0.25, 1), (0.25, 0.43, 0.22, 1), (0.55, 0.53, 0.49, 1),
    (0.38, 0.34, 0.28, 1), (0.42, 0.46, 0.52, 1), (0.50, 0.44, 0.36, 1),
]


def _gen_arena(seed):
    rng = np.random.default_rng(int(seed) & 0x7FFFFFFF)
    start = (0.35, float(rng.uniform(-0.55, 0.55)))
    goal = (4.78, float(rng.uniform(-1.15, 1.15)))
    obstacles = []
    # 四周可见低墙（也参与占据/碰撞）
    wall_rgba = (0.55, 0.52, 0.48, 1)
    obstacles.extend([
        dict(kind="box", x=PLAY_X[0] - 0.04, y=0.0, half=(0.04, 1.78, 0.17),
             yaw=0.0, rgba=wall_rgba, wall=True),
        dict(kind="box", x=PLAY_X[1] + 0.04, y=0.0, half=(0.04, 1.78, 0.17),
             yaw=0.0, rgba=wall_rgba, wall=True),
        dict(kind="box", x=2.5, y=PLAY_Y[1] + 0.05, half=(2.98, 0.05, 0.17),
             yaw=0.0, rgba=wall_rgba, wall=True),
        dict(kind="box", x=2.5, y=PLAY_Y[0] - 0.05, half=(2.98, 0.05, 0.17),
             yaw=0.0, rgba=wall_rgba, wall=True),
    ])
    n_obs = int(rng.integers(6, 10))
    tries = 0
    while len(obstacles) < 4 + n_obs and tries < 400:
        tries += 1
        x = float(rng.uniform(1.05, 4.35))
        y = float(rng.uniform(-1.25, 1.25))
        if math.hypot(x - start[0], y - start[1]) < 0.95:
            continue
        if math.hypot(x - goal[0], y - goal[1]) < 0.75:
            continue
        col = OBSTACLE_PALETTE[int(rng.integers(0, len(OBSTACLE_PALETTE)))]
        if rng.random() < 0.65:
            hx = float(rng.uniform(0.055, 0.22))
            hy = float(rng.uniform(0.055, 0.22))
            hz = float(rng.uniform(0.06, 0.19))
            yaw = float(rng.uniform(-1.2, 1.2))
            ob = dict(kind="box", x=x, y=y, half=(hx, hy, hz), yaw=yaw, rgba=col)
            rad = math.hypot(hx, hy)
        else:
            r = float(rng.uniform(0.055, 0.20))
            hz = float(rng.uniform(0.06, 0.19))
            ob = dict(kind="cylinder", x=x, y=y, r=r, hz=hz, rgba=col)
            rad = r
        ok = True
        for prev in obstacles[4:]:
            prad = (math.hypot(prev["half"][0], prev["half"][1])
                    if prev["kind"] == "box" else prev["r"])
            if math.hypot(x - prev["x"], y - prev["y"]) < rad + prad + 0.18:
                ok = False
                break
        if ok:
            obstacles.append(ob)
    # 非碰撞地面纹理块：草地/泥土/地砖等，全部可通行（测试不依赖固定地面颜色）
    patches = []
    for _ in range(int(rng.integers(4, 8))):
        col = PATCH_PALETTE[int(rng.integers(0, len(PATCH_PALETTE)))]
        patches.append(dict(x=float(rng.uniform(0.0, 5.0)), y=float(rng.uniform(-1.5, 1.5)),
                            r=float(rng.uniform(0.25, 0.75)), rgba=col))
    # 光照/地面基色随机
    lighting = dict(
        sun_diffuse=tuple(float(v) for v in rng.uniform(0.40, 0.62, 3)),
        sun_ambient=tuple(float(v) for v in rng.uniform(0.18, 0.32, 3)),
        sun_dir=(float(rng.uniform(0.15, 0.35)), float(rng.uniform(-0.45, -0.25)), -1.0),
        fill_diffuse=tuple(float(v) for v in rng.uniform(0.10, 0.22, 3)),
        sky_rgb1=tuple(float(v) for v in rng.uniform([0.35, 0.45, 0.55], [0.55, 0.65, 0.78])),
        sky_rgb2=tuple(float(v) for v in rng.uniform(0.04, 0.10, 3)),
        ground_rgb1=tuple(float(v) for v in rng.uniform(0.38, 0.62, 3)),
        ground_rgb2=tuple(float(v) for v in rng.uniform(0.28, 0.50, 3)),
        shadows=bool(rng.random() < 0.8),
    )
    return dict(seed=int(seed), start=start, goal=goal, obstacles=obstacles,
                patches=patches, lighting=lighting, bounds=(PLAY_X, PLAY_Y))


def _reachable(arena, margin=0.16, res=0.09):
    """粗栅格 BFS 检查 start->goal 是否存在可行路径（考虑车体安全余量）。"""
    xs = np.arange(PLAY_X[0] + 0.05, PLAY_X[1] - 0.05 + 1e-6, res)
    ys = np.arange(PLAY_Y[0] + 0.05, PLAY_Y[1] - 0.05 + 1e-6, res)
    XX, YY = np.meshgrid(xs, ys, indexing="ij")
    blocked = obstacle_mask(arena, XX, YY, margin=margin)
    block = {(i, j) for i in range(len(xs)) for j in range(len(ys)) if blocked[i, j]}

    def nearest(p):
        i = int(np.clip(round((p[0] - xs[0]) / res), 0, len(xs) - 1))
        j = int(np.clip(round((p[1] - ys[0]) / res), 0, len(ys) - 1))
        return i, j

    s0, g0 = nearest(arena["start"]), nearest(arena["goal"])
    if s0 in block or g0 in block:
        return False
    dq = collections.deque([s0])
    seen = {s0}
    while dq:
        i, j = dq.popleft()
        if (i, j) == g0:
            return True
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            ni, nj = i + di, j + dj
            if 0 <= ni < len(xs) and 0 <= nj < len(ys) and (ni, nj) not in block and (ni, nj) not in seen:
                seen.add((ni, nj))
                dq.append((ni, nj))
    return False


def sample_arena(seed=0):
    """确定性生成一个可达的无车道场地；若随机布局堵死则用偏移种子重采样。"""
    for attempt in range(60):
        sd = int(seed) + 7919 * attempt
        arena = _gen_arena(sd)
        # 墙内起点/终点不出界
        if _reachable(arena):
            arena["seed"] = int(seed)
            return arena
    raise RuntimeError(f"cannot sample reachable arena for seed={seed}")


# Orbbec Astra Mini S 实车 RGB-D 相机参数（2026-12-25 对齐）
ASTRA_WIDTH, ASTRA_HEIGHT = 160, 120   # 4:3（原生 640×480 下采样），水平/垂直 FOV 与实车一致
ASTRA_FOVY = 45.5                      # 垂直 FOV（H58.4°×V45.5°，宽高比 4:3）
ASTRA_DEPTH_MIN = 0.40                 # m；<0.4 m 为结构光盲区（输出无有效深度）
ASTRA_DEPTH_MAX = 2.00                 # m；>2 m 无有效深度（远距由 TF-Luna 补盲）
ASTRA_DROPOUT = 0.015                  # 结构光反光/黑色/边缘丢点比例
ASTRA_CAM_PITCH = 0.10                 # rad；新支架固定下俯 5.73°
ASTRA_MASS = 0.060                     # kg；估（到货称重后校正）


def build_arena_xml(arena, fovy=ASTRA_FOVY, cam_pitch=ASTRA_CAM_PITCH):
    with open(XML_SRC, "r", encoding="utf-8") as f:
        xml = f.read()
    lg = arena["lighting"]
    # 长路线/微型城市场地：扩大地面平面（默认 6×6 只覆盖原随机场地）；小场地保持原 XML 不变
    bx0, bx1 = arena["bounds"][0]
    by0, by1 = arena["bounds"][1]
    gcx, gcy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
    ghalf_x = 0.5 * (bx1 - bx0) + 2.0
    ghalf_y = 0.5 * (by1 - by0) + 2.0
    if abs(gcx) + ghalf_x > 6.0 or abs(gcy) + ghalf_y > 6.0:
        old_ground = '<geom name="ground" type="plane" size="6 6 0.1"'
        if old_ground not in xml:
            raise RuntimeError("ground geom pattern not found in toycar XML")
        xml = xml.replace(
            old_ground,
            f'<geom name="ground" type="plane" pos="{gcx:.3f} {gcy:.3f} 0" '
            f'size="{ghalf_x:.3f} {ghalf_y:.3f} 0.1"',
            1,
        )
        old_mat = '<material name="grid_mat" texture="grid" texrepeat="10 10" reflectance="0.1"/>'
        if old_mat in xml:
            xml = xml.replace(
                old_mat,
                f'<material name="grid_mat" texture="grid" '
                f'texrepeat="{10.0 * ghalf_x / 6.0:.2f} {10.0 * ghalf_y / 6.0:.2f}" reflectance="0.1"/>',
                1,
            )
    old_grid = 'rgb1="0.85 0.85 0.85" rgb2="0.70 0.70 0.70"'
    new_grid = (f'rgb1="{lg["ground_rgb1"][0]:.3f} {lg["ground_rgb1"][1]:.3f} '
                f'{lg["ground_rgb1"][2]:.3f}" rgb2="{lg["ground_rgb2"][0]:.3f} '
                f'{lg["ground_rgb2"][1]:.3f} {lg["ground_rgb2"][2]:.3f}"')
    if old_grid not in xml:
        raise RuntimeError("ground checker texture pattern not found")
    xml = xml.replace(old_grid, new_grid, 1)
    # 相机：Orbbec Astra Mini S 版支架（相机中心前移到 global x=110.0 mm，机身 84.9×20×19.6 mm，质量估 60 g）
    old_body = '<body name="camera" pos="0.014 0 0.0347">'
    new_body = '<body name="camera" pos="0.0365 0 0.0347">'   # pan_rot 局部：73.5+36.5=110.0 mm
    if old_body not in xml:
        raise RuntimeError("camera body pattern not found in toycar XML")
    xml = xml.replace(old_body, new_body, 1)
    old_cam_geom = '<geom name="camera_mass" type="box" size="0.006 0.015 0.015" mass="0.012"'
    new_cam_geom = ('<geom name="camera_mass" type="box" size="0.010 0.04245 0.0099" '
                    f'mass="{ASTRA_MASS:.3f}"')
    if old_cam_geom not in xml:
        raise RuntimeError("camera_mass geom pattern not found in toycar XML")
    xml = xml.replace(old_cam_geom, new_cam_geom, 1)
    br_pat = r'<geom name="camera_bracket_mass"[^>]*/>'
    if len(re.findall(br_pat, xml)) != 1:
        raise RuntimeError("camera_bracket_mass geom pattern not found in toycar XML")
    new_br_geom = ('<geom name="camera_bracket_mass" type="box" size="0.033 0.0455 0.0289" '
                   'pos="0.015 0 0.0436" mass="0.022" contype="0" conaffinity="0" material="petg"/>')
    xml = re.sub(br_pat, lambda m: new_br_geom, xml, count=1)
    cam = (
        f'<camera name="frontcam" pos="0.0100 0.0000 0.0000" '
        f'xyaxes="0.000000 -1.000000 0.000000 0.000000 0.000000 1.000000" '
        f'fovy="{float(fovy):.1f}"/>'
    )
    pat = r'<geom name="camera_lens"[^>]*/>'
    if len(re.findall(pat, xml)) != 1:
        raise RuntimeError("could not find camera_lens geom in toycar XML")
    xml = re.sub(pat, lambda m: m.group(0) + "\n          " + cam, xml, count=1)

    sun_cast = 'castshadow="true"' if lg["shadows"] else 'castshadow="false"'
    geoms = [
        f'<light name="sun" pos="0 0 4" dir="{lg["sun_dir"][0]:.4f} {lg["sun_dir"][1]:.4f} '
        f'{lg["sun_dir"][2]:.4f}" directional="true" {sun_cast} '
        f'diffuse="{lg["sun_diffuse"][0]:.3f} {lg["sun_diffuse"][1]:.3f} {lg["sun_diffuse"][2]:.3f}" '
        f'ambient="{lg["sun_ambient"][0]:.3f} {lg["sun_ambient"][1]:.3f} {lg["sun_ambient"][2]:.3f}" '
        f'specular="0.1 0.1 0.1"/>',
        f'<light name="fill" pos="0 0 2" dir="-0.6 0.4 -1" directional="true" '
        f'diffuse="{lg["fill_diffuse"][0]:.3f} {lg["fill_diffuse"][1]:.3f} {lg["fill_diffuse"][2]:.3f}" '
        f'ambient="0.05 0.05 0.05" specular="0 0 0"/>',
    ]
    # 终点标记（非碰撞视觉圆盘）
    gx, gy = arena["goal"]
    geoms.append(
        f'<geom name="goal_mark" type="cylinder" pos="{gx:.4f} {gy:.4f} 0.0020" '
        f'size="0.14 0.002" rgba="0.10 0.85 0.30 1" contype="0" conaffinity="0"/>'
    )
    # 地面纹理块（非碰撞）
    for k, pt in enumerate(arena["patches"]):
        rgba = pt["rgba"]
        geoms.append(
            f'<geom name="patch_{k}" type="cylinder" pos="{pt["x"]:.4f} {pt["y"]:.4f} 0.0012" '
            f'size="{pt["r"]:.4f} 0.001" rgba="{rgba[0]} {rgba[1]} {rgba[2]} {rgba[3]}" '
            f'contype="0" conaffinity="0"/>'
        )
    # 障碍物 + 边界墙（可碰撞）
    for k, ob in enumerate(arena["obstacles"]):
        rgba = ob["rgba"]
        if ob["kind"] == "box":
            hx, hy, hz = ob["half"]
            geoms.append(
                f'<geom name="obs_{k}" type="box" pos="{ob["x"]:.4f} {ob["y"]:.4f} {hz:.4f}" '
                f'euler="0 0 {ob.get("yaw", 0.0):.4f}" size="{hx:.4f} {hy:.4f} {hz:.4f}" '
                f'rgba="{rgba[0]} {rgba[1]} {rgba[2]} {rgba[3]}" friction="0.85 0.05 0.001" condim="3"/>'
            )
        else:
            geoms.append(
                f'<geom name="obs_{k}" type="cylinder" pos="{ob["x"]:.4f} {ob["y"]:.4f} {ob["hz"]:.4f}" '
                f'size="{ob["r"]:.4f} {ob["hz"]:.4f}" '
                f'rgba="{rgba[0]} {rgba[1]} {rgba[2]} {rgba[3]}" friction="0.85 0.05 0.001" condim="3"/>'
            )
    # 动态行人：mocap 运动学刚体（不受力、可碰撞，位置由 SpaceEnv 每物理步写入）
    for k, ped in enumerate(arena.get("pedestrians", []) or []):
        r = float(ped.get("radius", 0.085))
        z0, z1 = ped.get("torso_z", (0.10, 0.55))
        head_z = float(ped.get("head_z", 0.63))
        head_r = float(ped.get("head_r", 0.060))
        rgba = ped.get("rgba", (1.00, 0.42, 0.08, 1))
        px0 = float(ped.get("hidden_x", ped["x"]))
        py0 = float(ped.get("hidden_y", max(ped["y_start"], ped["y_end"]) + 1.2))
        head_rgb = (min(1.0, rgba[0] * 0.75 + 0.22), min(1.0, rgba[1] * 0.7 + 0.22),
                    min(1.0, rgba[2] * 0.7 + 0.20))
        geoms.append(
            f'<body name="ped_{k}" mocap="true" pos="{px0:.4f} {py0:.4f} 0">\n'
            f'      <geom name="ped_{k}_torso" type="capsule" '
            f'fromto="0 0 {float(z0):.4f} 0 0 {float(z1):.4f}" size="{r:.4f}" '
            f'rgba="{rgba[0]:.3f} {rgba[1]:.3f} {rgba[2]:.3f} {rgba[3]:.3f}" '
            f'friction="0.8 0.05 0.001" condim="3"/>\n'
            f'      <geom name="ped_{k}_head" type="sphere" pos="0 0 {head_z:.4f}" '
            f'size="{head_r:.4f}" rgba="{head_rgb[0]:.3f} {head_rgb[1]:.3f} {head_rgb[2]:.3f} 1" '
            f'friction="0.8 0.05 0.001" condim="3"/>\n'
            f'    </body>'
        )
    xml = xml.replace("</worldbody>", "\n    " + "\n    ".join(geoms) + "\n  </worldbody>")
    xml = xml.replace(
        '<asset>', '<asset>\n    <texture type="skybox" name="skybox" builtin="gradient" '
                   f'rgb1="{lg["sky_rgb1"][0]:.3f} {lg["sky_rgb1"][1]:.3f} {lg["sky_rgb1"][2]:.3f}" '
                   f'rgb2="{lg["sky_rgb2"][0]:.3f} {lg["sky_rgb2"][1]:.3f} {lg["sky_rgb2"][2]:.3f}" '
                   'width="512" height="3072"/>', 1
    )
    return xml


class SpaceEnv:
    """lane-free 空间环境；默认 160×120（4:3）、fovy 45.5°、0.4–2.0 m 有效深度，对齐实车 Astra Mini S。"""
    STEP_DT = 0.1

    def __init__(self, seed=0, arena=None, render=True, width=ASTRA_WIDTH, height=ASTRA_HEIGHT,
                 fovy=ASTRA_FOVY, cam_pitch=ASTRA_CAM_PITCH):
        self.arena = arena if arena is not None else sample_arena(seed)
        self.seed = int(self.arena["seed"])
        self.width, self.height = int(width), int(height)
        self.cam_pitch = float(cam_pitch)
        self.fovy = float(fovy)
        xml = build_arena_xml(self.arena, fovy=fovy, cam_pitch=cam_pitch)
        self.m = mujoco.MjModel.from_xml_string(xml)
        self.d = mujoco.MjData(self.m)
        self.dt = self.m.opt.timestep

        def bid(name):
            return mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, name)

        def jid(name):
            return mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, name)

        def gid(name):
            return mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, name)

        def aid(name):
            return mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_ACTUATOR, name)

        self.CHASSIS = bid("chassis")
        self.AXLE_D = self.m.jnt_dofadr[jid("axle")]
        self.PAN_Q = self.m.jnt_qposadr[jid("pan_yaw")]
        self.PAN_D = self.m.jnt_dofadr[jid("pan_yaw")]
        self.CAM_Q = self.m.jnt_qposadr[jid("camera_pitch")]
        self.STEER_L_Q = self.m.jnt_qposadr[jid("steer_L")]
        self.STEER_R_Q = self.m.jnt_qposadr[jid("steer_R")]
        self.ACT_L = aid("steer_L_act")
        self.ACT_R = aid("steer_R_act")
        self.TIRE_GEOMS = {gid(n) for n in ("tire_FL", "tire_FR", "tire_RL", "tire_RR")}
        self.obstacle_geoms = set()
        for g in range(self.m.ngeom):
            nm = mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
            if nm.startswith(("obs_",)):
                self.obstacle_geoms.add(g)
        self.car_geoms = set()
        for g in range(self.m.ngeom):
            b = int(self.m.geom_bodyid[g])
            while b != 0:
                if b == self.CHASSIS:
                    self.car_geoms.add(g)
                    break
                b = int(self.m.body_parentid[b])
        self.car_body_geoms = self.car_geoms - self.TIRE_GEOMS
        self.ground_gid = gid("ground")
        self.ped_geoms = set()
        for g in range(self.m.ngeom):
            nm = mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
            if nm.startswith("ped_"):
                self.ped_geoms.add(g)
        self.ped_specs = []
        for k, spec in enumerate(self.arena.get("pedestrians", []) or []):
            ped_bid = bid(f"ped_{k}")
            if ped_bid < 0:
                continue
            self.ped_specs.append({
                "spec": dict(spec), "body": int(ped_bid),
                "mocap": int(self.m.body_mocapid[ped_bid]),
                "id": spec.get("id", f"ped{k}"),
            })
        self.ped_now = []
        self.min_ped_clearance = 99.0
        self.ped_contact_ever = False
        self.ped_contact_steps = 0
        self.renderer = mujoco.Renderer(self.m, self.height, self.width) if render else None
        self.time = 0.0
        self.i_v = 0.0
        self.u_ramp = 0.0
        self._render_cache = None
        self.reset()

    # ---------- 动态行人（mocap 运动学刚体，真值只用于物理/评测，不直接喂给控制器） ----------
    def _ped_pose(self, spec, t):
        start = float(spec.get("start_time", 0.0))
        x = float(spec.get("x", 0.0))
        y0, y1 = float(spec["y_start"]), float(spec["y_end"])
        hidden_y = float(spec.get("hidden_y", max(y0, y1) + 1.2))
        if t < start:
            return x, hidden_y, 0.0
        v = float(spec.get("speed", 0.55))
        span = abs(y1 - y0)
        if span < 1e-6:
            return x, y0, 0.0
        if spec.get("mode", "pingpong") == "once":
            # 单次横穿：可选在 pause_y 停留 pause_s（行人犹豫/观察），走完后从下方离场
            sgn = 1.0 if y1 >= y0 else -1.0
            pause_s = float(spec.get("pause_s", 0.0))
            pause_y = float(spec.get("pause_y", 0.0))
            use_pause = pause_s > 0.0 and min(y0, y1) <= pause_y <= max(y0, y1)
            el = float(t) - start
            if use_pause:
                t1 = abs(pause_y - y0) / v
                t2 = pause_s
                t3 = abs(y1 - pause_y) / v
                if el < t1:
                    return x, y0 + sgn * v * el, sgn * v
                if el < t1 + t2:
                    return x, pause_y, 0.0
                if el < t1 + t2 + t3:
                    return x, pause_y + sgn * v * (el - t1 - t2), sgn * v
            elif el * v < span:
                return x, y0 + sgn * v * el, sgn * v
            if spec.get("exit_after", True):
                return x, -abs(hidden_y), 0.0
            return x, y1, 0.0
        s = (float(t) - start) * v
        period = 2.0 * span
        u = s % period
        if u <= span:
            return x, y0 + (y1 - y0) * (u / span), (y1 - y0) / span * v
        return x, y1 + (y0 - y1) * ((u - span) / span), (y0 - y1) / span * v

    def _update_pedestrians(self, t):
        self.ped_now = []
        for ent in self.ped_specs:
            spec = ent["spec"]
            x, y, vy = self._ped_pose(spec, float(t))
            if ent["mocap"] >= 0:
                self.d.mocap_pos[ent["mocap"], :] = (x, y, 0.0)
                self.d.mocap_quat[ent["mocap"], :] = (1.0, 0.0, 0.0, 0.0)
            inside = abs(float(y)) <= 1.55
            self.ped_now.append({
                "id": ent["id"], "x": float(x), "y": float(y), "vx": 0.0,
                "vy": float(vy),
                "active": bool(float(t) >= float(spec.get("start_time", 0.0)) and inside),
                "radius": float(spec.get("radius", 0.085)),
            })

    def ped_state(self):
        return [dict(p) for p in self.ped_now]

    def _update_ped_clearance(self, cx, cy):
        if not self.ped_specs:
            return
        for p in self.ped_now:
            if not p.get("active", True):
                continue
            clr = math.hypot(cx - p["x"], cy - p["y"]) - 0.12 - float(p.get("radius", 0.085))
            if clr < self.min_ped_clearance:
                self.min_ped_clearance = float(clr)

    # ---------- helpers ----------
    def _apply(self, steer_s, throttle, pan_speed_cmd=0.0):
        sl, sr = steering_cmd(steer_s)
        self.d.ctrl[self.ACT_L] = sl
        self.d.ctrl[self.ACT_R] = sr
        w = float(self.d.qvel[self.AXLE_D])
        if abs(throttle) < 1e-4:
            tau = 0.0
        else:
            tau = throttle * TAU_STALL_AXLE - (TAU_STALL_AXLE / max(OMEGA0_AXLE, 1e-6)) * w
            tau = float(np.clip(tau, -TAU_CURRENT_LIMIT, TAU_CURRENT_LIMIT))
        self.d.qfrc_applied[self.AXLE_D] = tau
        # MG90S 360 连续舵机云台速度环（与 toycar_env 一致，每物理步刷力矩）；
        # 指令为 0 时与第一阶段一致完全断电滑行，保证旧模式（oracle/rgb）物理完全可复现。
        if abs(pan_speed_cmd) < 1e-9:
            taup = 0.0
        else:
            wp = float(self.d.qvel[self.PAN_D])
            taup = PAN_SPEED_KP * (pan_speed_cmd * PAN_NO_LOAD_SPEED - wp)
            taup += math.copysign(PAN_FRICTION_FF, pan_speed_cmd) + PAN_DAMPING * pan_speed_cmd * PAN_NO_LOAD_SPEED
            taup = float(np.clip(taup, -PAN_TORQUE_MAX, PAN_TORQUE_MAX))
        self.d.qfrc_applied[self.PAN_D] = taup
        return tau

    def _update_kin(self):
        q = self.d.qpos
        self.x, self.y, self.z = float(q[0]), float(q[1]), float(q[2])
        w, qx, qy, qz = float(q[3]), float(q[4]), float(q[5]), float(q[6])
        self.yaw = math.atan2(2.0 * (w * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        vx_w, vy_w = float(self.d.qvel[0]), float(self.d.qvel[1])
        self.v_fwd = math.cos(self.yaw) * vx_w + math.sin(self.yaw) * vy_w
        self.v_lat = -math.sin(self.yaw) * vx_w + math.cos(self.yaw) * vy_w
        self.pan = float(q[self.PAN_Q])
        self.pan_rate = float(self.d.qvel[self.PAN_D])

    def reset(self, x=None, y=None, yaw=None, settle=True):
        sc = self.arena
        if x is None:
            x, y = sc["start"]
            if yaw is None:
                yaw = float(sc.get("start_yaw", 0.0))
        elif yaw is None:
            yaw = 0.0
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[0] = float(x)
        self.d.qpos[1] = float(y)
        self.d.qpos[2] = 0.0
        self.d.qpos[3] = math.cos(float(yaw) / 2.0)
        self.d.qpos[4] = 0.0
        self.d.qpos[5] = 0.0
        self.d.qpos[6] = math.sin(float(yaw) / 2.0)
        self.d.qpos[self.CAM_Q] = self.cam_pitch
        self.d.qvel[:] = 0.0
        self.time = 0.0
        self.i_v = 0.0
        self.u_ramp = 0.0
        self._render_cache = None
        self.min_ped_clearance = 99.0
        self.ped_contact_ever = False
        self.ped_contact_steps = 0
        self._update_pedestrians(0.0)
        if settle:
            for _ in range(120):
                self._apply(0.0, 0.0)
                mujoco.mj_step(self.m, self.d)
        mujoco.mj_forward(self.m, self.d)
        self._update_kin()
        self._update_ped_clearance(self.x, self.y)
        return self.state()

    def set_pose(self, x, y, yaw):
        """直接摆放到指定位姿（用于离线数据集采样，不做物理沉降）。"""
        self.reset(x=x, y=y, yaw=yaw, settle=False)

    def state(self):
        gx, gy = self.arena["goal"]
        dist = math.hypot(gx - self.x, gy - self.y)
        return {
            "t": round(self.time, 3), "x": round(self.x, 4), "y": round(self.y, 4),
            "yaw": round(self.yaw, 4), "v": round(self.v_fwd, 4),
            "pan": round(self.pan, 4),
            "goal_x": gx, "goal_y": gy, "goal_dist": round(dist, 4),
        }

    def contacts(self):
        obs_contact = False
        chassis_ground = False
        ped_contact = False
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 in self.obstacle_geoms and g2 in self.car_geoms) or (
                    g2 in self.obstacle_geoms and g1 in self.car_geoms):
                obs_contact = True
            if (g1 == self.ground_gid and g2 in self.car_body_geoms) or (
                    g2 == self.ground_gid and g1 in self.car_body_geoms):
                chassis_ground = True
            if (g1 in self.ped_geoms and g2 in self.car_geoms) or (
                    g2 in self.ped_geoms and g1 in self.car_geoms):
                ped_contact = True
        return obs_contact, chassis_ground, ped_contact

    def outlier(self):
        bx, by = self.arena["bounds"]
        return not (bx[0] <= self.x <= bx[1] and by[0] <= self.y <= by[1])

    def step(self, steer=0.0, throttle=0.0, pan=0.0):
        steer = float(np.clip(steer, -1.0, 1.0))
        throttle = float(np.clip(throttle, -1.0, 1.0))
        pan = float(np.clip(pan, -1.0, 1.0))
        n_steps = int(round(self.STEP_DT / self.dt))
        lim = 3.0 * self.dt
        max_cur = 0.0
        for _ in range(n_steps):
            # 软启动：与 toycar_env 一致，限制油门变化率
            du = throttle - self.u_ramp
            self.u_ramp += float(np.clip(du, -lim, lim))
            tau = self._apply(steer, self.u_ramp, pan)
            max_cur = max(max_cur, motor_current(tau))
            t_next = self.time + self.dt
            if self.ped_specs:
                self._update_pedestrians(t_next)
            mujoco.mj_step(self.m, self.d)
            self.time = t_next
            if self.ped_specs:
                self._update_ped_clearance(float(self.d.qpos[0]), float(self.d.qpos[1]))
        self._update_kin()
        obs_contact, chassis_ground, ped_contact = self.contacts()
        if ped_contact:
            self.ped_contact_ever = True
            self.ped_contact_steps += 1
        gx, gy = self.arena["goal"]
        dist = math.hypot(gx - self.x, gy - self.y)
        info = {
            "t": round(self.time, 3),
            "obs_contact": bool(obs_contact),
            "chassis_contact": bool(chassis_ground),
            "ped_contact": bool(ped_contact),
            "collision": bool(obs_contact or chassis_ground or ped_contact),
            "out_of_bounds": bool(self.outlier()),
            "reached_goal": bool(dist <= GOAL_RADIUS),
            "goal_dist": round(dist, 4),
            "peak_current_A": round(max_cur, 3),
            "ped_min_clearance": (None if self.min_ped_clearance > 50
                                  else round(self.min_ped_clearance, 3)),
        }
        return self.state(), info

    # ---------- rendering ----------
    def _ensure_renderer(self):
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.m, self.height, self.width)
        return self.renderer

    def render(self):
        key = round(float(self.time), 6)
        if self._render_cache is not None and self._render_cache[0] == key:
            return self._render_cache[1]
        r = self._ensure_renderer()
        r.update_scene(self.d, camera="frontcam")
        img = r.render().copy()
        self._render_cache = (key, img)
        return img

    def render_depth(self):
        """模拟 Astra Mini S 结构光深度：仅 0.40–2.00 m 有效，约 1.5% 像素随机丢点（0），
        其余保持米制 z-buffer 值；距离噪声由 WorldMemory.update 的 noise_sigma 注入。"""
        r = self._ensure_renderer()
        r.update_scene(self.d, camera="frontcam")
        r.enable_depth_rendering()
        raw = r.render().copy().astype(np.float32)
        r.disable_depth_rendering()
        valid = np.isfinite(raw) & (raw >= ASTRA_DEPTH_MIN) & (raw <= ASTRA_DEPTH_MAX)
        tick = int(round(float(self.time) * 1000.0))
        rng = np.random.default_rng((int(self.seed) * 7919 + tick * 104729 + 17) & 0xFFFFFFFF)
        keep = valid & (rng.random(raw.shape) >= ASTRA_DROPOUT)
        return np.where(keep, raw, 0.0).astype(np.float32)

    def camera_extrinsics(self):
        cid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_CAMERA, "frontcam")
        mujoco.mj_forward(self.m, self.d)
        pos = np.array(self.d.cam_xpos[cid], dtype=np.float32)
        rot = np.array(self.d.cam_xmat[cid], dtype=np.float32).reshape(3, 3)
        return pos, rot, float(self.m.cam_fovy[cid])

    # ---------- pan / active vision ----------
    def pan_cmd_toward(self, target_rel, gain=1.8, min_cmd=0.0, deadband=0.006):
        """朝向目标相对角（rad，wrap 到 [-pi,pi]）的云台速度指令。

        原实现 min_cmd=0.25（0.8 rad/s，0.1 s 控制步至少转 4.6°）配 0.02 rad 死区，
        回中时必然过冲反向，形成 ±2–3° 极限环（镜头持续左右晃）。
        改为纯比例速度指令（无最小速度）+ 0.006 rad（约 0.34°）死区：
        步进量随误差缩小，进入死区后断电靠关节摩擦保持，不再反复反打。
        """
        err = wrap_pi(float(target_rel) - self.pan)
        if abs(err) < deadband:
            return 0.0
        mag = min(1.0, max(float(min_cmd), float(gain) * abs(err)))
        return math.copysign(mag, err)

    def pan_to(self, target_rel, speed=1.0, tol=0.05, max_steps=60,
               steer=0.0, throttle=0.0):
        """物理转动云台到相对车身的目标角，返回残余误差（rad）。"""
        for _ in range(int(max_steps)):
            err = wrap_pi(float(target_rel) - self.pan)
            if abs(err) <= tol:
                break
            cmd = self.pan_cmd_toward(target_rel) * float(speed)
            self.step(steer, throttle, pan=cmd)
        return wrap_pi(float(target_rel) - self.pan)

    def scan_panorama(self, n_views=12, speed=1.0, on_view=None):
        """出发前「环视一圈」：车停住，云台连续匀速转满 360° 并采 n_views 帧深度。

        返回视图列表（每项含 pan、depth、cam_pos、cam_rot、fovy 与当时车位姿）。
        旋转过程是真实物理伺服匀速转动（约 2 s）；每帧外参取实际关节角，投影无近似。
        结束时云台回到车头前方（关节角归一化到 [-pi, pi)）。
        """
        start = float(self.pan)
        end = start + 2.0 * math.pi
        n_views = int(n_views)
        views = []

        def capture():
            depth = self.render_depth()
            cpos, crot, fovy = self.camera_extrinsics()
            item = {
                "pan": float(self.pan), "depth": depth, "cam_pos": cpos,
                "cam_rot": crot, "fovy": fovy,
                "x": float(self.x), "y": float(self.y), "yaw": float(self.yaw),
                "t": float(self.time),
            }
            views.append(item)
            if on_view is not None:
                on_view(item)

        capture()
        next_k = 1
        for _ in range(160):
            if next_k >= n_views and self.pan >= end - 0.03:
                break
            self.step(0.0, 0.0, pan=float(speed))
            while next_k < n_views and self.pan >= start + 2.0 * math.pi * next_k / n_views:
                capture()
                next_k += 1
        # 已转满 2π：直接归一化回起始朝向（物理上同一朝向），避免后续角度累计
        self.d.qpos[self.PAN_Q] = wrap_pi(start)
        mujoco.mj_forward(self.m, self.d)
        self._update_kin()
        return views

    def close(self):
        if self.renderer is not None:
            try:
                self.renderer.close()
            except Exception:
                pass
            self.renderer = None


if __name__ == "__main__":
    # 快速冒烟：渲染一帧 RGB/深度并打印深度统计
    env = SpaceEnv(seed=0, render=True)
    env.reset()
    img = env.render()
    depth = env.render_depth()
    print("arena", env.arena["seed"], "goal", env.arena["goal"], "n_obs", len(env.arena["obstacles"]))
    print("rgb", img.shape, img.dtype, "depth", depth.shape, float(depth.min()), float(depth.max()),
          float(np.median(depth)))
    pos, rot, fy = env.camera_extrinsics()
    print("cam", pos, "fovy", fy)
    env.close()
