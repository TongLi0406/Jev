"""Physical-scale closed-loop MuJoCo environment for the toycar.

The dynamics come from toycar/sim/toycar_mujoco.xml (Rev v5, 812 g, wheel r=44 mm,
wheelbase 160 mm, 28.11/22.77 deg steering, N20 + 2.5:1 belt, MG90S 360 pan).
This module only *reads* that XML and injects (at load time, in memory) a front
camera, road geometry and obstacles; the user's XML file is never modified.

Runs with the system Python 3.14 (mujoco 4.2.0), NOT the .venv:
    C:\\Python314\\python.exe toycar_env.py --smoke
"""
import argparse
import collections
import json
import math
import os
import struct
import zlib

import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
XML_SRC = r"d:\models\toycar\sim\toycar_mujoco.xml"

# ---------- toycar physical parameters (same values as toycar/sim/run_tests.py) ----------
WHEEL_R = 0.044
WHEELBASE = 0.160
TRACK = 0.164
CAR_HALF_W = 0.095          # includes wheels (y=+/-82 mm +/- 13 mm)
CAR_HALF_L = 0.125          # plates x=-125..+125 mm
STEER_INNER = math.radians(28.11)
STEER_OUTER = math.radians(22.77)

# N20 + 2.5:1 GT2 belt, 2S 7.4 V
N20_NO_LOAD_RPM = 150.0
BELT_RATIO = 2.5
BELT_EFF = 0.90
MOTOR_STALL_TORQUE = 0.35
MOTOR_STALL_CURRENT = 2.2
MOTOR_NO_LOAD_CURRENT = 0.06
OMEGA0_AXLE = (N20_NO_LOAD_RPM * 2 * math.pi / 60.0) / BELT_RATIO
TAU_STALL_AXLE = MOTOR_STALL_TORQUE * BELT_RATIO * BELT_EFF
KT_AXLE = TAU_STALL_AXLE / MOTOR_STALL_CURRENT
# TB6612 single channel: 1.2 A continuous -> firmware current limit
CURRENT_LIMIT_A = 1.2
TAU_CURRENT_LIMIT = max(0.0, (CURRENT_LIMIT_A - MOTOR_NO_LOAD_CURRENT) * KT_AXLE)

# MG90S 360 continuous servo on pan (2.5:1 belt)
PAN_NO_LOAD_SPEED = 3.2
PAN_TORQUE_MAX = 0.40
PAN_SPEED_KP = 0.04
PAN_FRICTION_FF = 0.004
PAN_DAMPING = 0.001

GRAV = np.array([0.0, 0.0, -9.81])
IMG_W, IMG_H = 640, 360


def wrap_pi(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def steering_cmd(s):
    """s in [-1,1]: + = left turn -> (steer_L, steer_R) joint targets in rad."""
    s = float(np.clip(s, -1.0, 1.0))
    if s >= 0:
        return +STEER_INNER * s, +STEER_OUTER * s
    a = -s
    return -STEER_OUTER * a, -STEER_INNER * a


def motor_current(tau_axle):
    return MOTOR_NO_LOAD_CURRENT + abs(tau_axle) / KT_AXLE


def write_png(path, rgb):
    """Minimal RGB PNG writer (system Python has no PIL)."""
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 6))
        + chunk(b"IEND", b"")
    )
    with open(path, "wb") as f:
        f.write(png)


# ---------------------------------------------------------------------------
# Route (centerline) built from line / arc primitives, starting at (0,0,heading=0)
# ---------------------------------------------------------------------------
class Route:
    def __init__(self, prims, lane_width=0.6, ds=0.01):
        self.prims = list(prims)
        self.lane_width = float(lane_width)
        self.ds = ds
        xs, ys, hs, ss, ks = [0.0], [0.0], [0.0], [0.0], [0.0]
        x, y, th, s = 0.0, 0.0, 0.0, 0.0
        for p in self.prims:
            if p[0] == "line":
                L = float(p[1])
                n = max(1, int(round(L / ds)))
                dss = L / n
                for _ in range(n):
                    x += dss * math.cos(th)
                    y += dss * math.sin(th)
                    s += dss
                    xs.append(x); ys.append(y); hs.append(th); ss.append(s); ks.append(0.0)
            elif p[0] == "arc":
                R, deg = float(p[1]), float(p[2])  # deg>0 = left turn (CCW)
                L = abs(math.radians(deg)) * R
                n = max(2, int(round(L / ds)))
                dth = math.radians(deg) / n
                dss = L / n
                k = math.copysign(1.0 / R, deg)
                for _ in range(n):
                    th_mid = th + 0.5 * dth
                    x += dss * math.cos(th_mid)
                    y += dss * math.sin(th_mid)
                    th += dth
                    s += dss
                    xs.append(x); ys.append(y); hs.append(th); ss.append(s); ks.append(k)
            else:
                raise ValueError(p)
        self.xs = np.asarray(xs); self.ys = np.asarray(ys)
        self.ss = np.asarray(ss); self.ks = np.asarray(ks)
        hs = np.asarray(hs)
        # heading from central differences of the sampled curve (chord direction)
        if len(xs) > 2:
            dx = np.gradient(np.asarray(self.xs)); dy = np.gradient(np.asarray(self.ys))
            hs = np.arctan2(dy, dx)
        self.hs = np.unwrap(hs)
        self.length = float(self.ss[-1])

    def pose_at(self, s):
        s = float(np.clip(s, 0.0, self.length))
        x = float(np.interp(s, self.ss, self.xs))
        y = float(np.interp(s, self.ss, self.ys))
        h = float(np.interp(s, self.ss, self.hs))
        k = float(np.interp(s, self.ss, self.ks))
        return x, y, h, k

    def point(self, s, lat=0.0):
        """World point at arc length s and lateral offset lat (+ = right)."""
        x, y, h, _ = self.pose_at(s)
        return x + lat * math.sin(h), y - lat * math.cos(h)

    def project(self, px, py, yaw, s_hint):
        i0 = int(np.searchsorted(self.ss, s_hint - 1.5))
        i1 = int(np.searchsorted(self.ss, s_hint + 1.5))
        i0 = max(0, i0); i1 = min(len(self.ss), max(i1, i0 + 1))
        seg_x = self.xs[i0:i1]; seg_y = self.ys[i0:i1]
        d2 = (seg_x - px) ** 2 + (seg_y - py) ** 2
        i = i0 + int(np.argmin(d2))
        h = float(self.hs[i])
        relx, rely = px - float(self.xs[i]), py - float(self.ys[i])
        along = relx * math.cos(h) + rely * math.sin(h)
        lat = relx * math.sin(h) - rely * math.cos(h)
        s = float(self.ss[i]) + along
        return s, lat, wrap_pi(yaw - h), float(self.ks[i]), h


# ---------------------------------------------------------------------------
# Scene definitions (all physical toycar scale, units: m, m/s)
# ---------------------------------------------------------------------------
def _scene_straight():
    return dict(
        name="straight", prims=[("line", 6.0)], lane_width=0.6, start_s=0.5, start_lat=0.0,
        start_yaw_off=0.0, max_time=45.0, oracle="cruise", v_cruise=0.19, goal_s=5.4,
    )


def _scene_straight_offset():
    return dict(
        name="straight_offset", prims=[("line", 6.0)], lane_width=0.6, start_s=0.5, start_lat=0.16,
        start_yaw_off=0.12, max_time=45.0, oracle="cruise", v_cruise=0.19, goal_s=5.4,
    )


def _scene_obstacle_stop():
    return dict(
        name="obstacle_stop", prims=[("line", 6.0)], lane_width=0.6, start_s=0.5, start_lat=0.0,
        start_yaw_off=0.0, max_time=45.0, oracle="stop_for_obstacle", v_cruise=0.19, goal_s=None,
        stop_gap=0.10,
        obstacles=[dict(s=2.6, lat=0.0, half=(0.05, 0.05, 0.05), rgba=(0.85, 0.13, 0.10, 1))],
    )


def _scene_obstacle_pass():
    return dict(
        name="obstacle_pass", prims=[("line", 6.0)], lane_width=0.6, start_s=0.5, start_lat=0.0,
        start_yaw_off=0.0, max_time=50.0, oracle="pass_obstacle", v_cruise=0.17, goal_s=5.4,
        pass_lat=-0.15, pass_side=+1,  # +1 => obstacle on the right -> pass on the left (lat<0)
        obstacles=[dict(s=2.8, lat=0.22, half=(0.05, 0.05, 0.05), rgba=(0.85, 0.40, 0.08, 1))],
    )


def _scene_turn90():
    return dict(
        name="turn90_left", prims=[("line", 1.5), ("arc", 1.0, 90.0), ("line", 2.0)],
        lane_width=0.6, start_s=0.5, start_lat=0.0, start_yaw_off=0.0, max_time=60.0,
        oracle="cruise", v_cruise=0.17, v_curve=0.125, goal_s=None,
        obstacles=[],
    )


def _scene_turn90_right():
    return dict(
        name="turn90_right", prims=[("line", 1.5), ("arc", 1.0, -90.0), ("line", 2.0)],
        lane_width=0.6, start_s=0.5, start_lat=0.0, start_yaw_off=0.0, max_time=60.0,
        oracle="cruise", v_cruise=0.17, v_curve=0.125, goal_s=None,
        obstacles=[],
    )


def _scene_pan_scan():
    return dict(
        name="pan_scan", prims=[("line", 6.0)], lane_width=0.6, start_s=0.5, start_lat=0.0,
        start_yaw_off=0.0, max_time=45.0, oracle="cruise", v_cruise=0.17, goal_s=5.4,
        pan_speed=0.25, obstacles=[],
    )


SCENES = {
    "straight": _scene_straight,
    "straight_offset": _scene_straight_offset,
    "obstacle_stop": _scene_obstacle_stop,
    "obstacle_pass": _scene_obstacle_pass,
    "turn90_left": _scene_turn90,
    "turn90_right": _scene_turn90_right,
    "pan_scan": _scene_pan_scan,
}


def _cam_xyaxes(dyaw=0.0, dpitch=0.0, droll=0.0):
    """frontcam base xyaxes=(0,-1,0),(0,0,1) perturbed by mount yaw/pitch/roll."""
    cz, sz = math.cos(dyaw), math.sin(dyaw)
    cy, sy = math.cos(dpitch), math.sin(dpitch)
    cx, sx = math.cos(droll), math.sin(droll)
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    R = Rz @ Ry @ Rx
    xa = R @ np.array([0.0, -1.0, 0.0])
    ya = R @ np.array([0.0, 0.0, 1.0])
    return xa, ya


def build_scene_xml(scene, fovy=48.0, cam_pos=(0.012, 0.0, 0.0), domain=None):
    """Inject front camera + road markings + obstacles into the user's toycar XML."""
    with open(XML_SRC, "r", encoding="utf-8") as f:
        xml = f.read()
    vis = None if domain is None else domain["visual"]
    cpos = [float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2])]
    cfovy = float(fovy)
    xa, ya = np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, 1.0])
    road_rgba = (0.20, 0.21, 0.24, 1.0)
    edge_rgba = (1.0, 0.98, 0.95, 1.0)
    dash_rgba = (0.88, 0.86, 0.55, 1.0)
    sky_rgb1, sky_rgb2 = (0.42, 0.58, 0.74), (0.06, 0.08, 0.11)
    if vis is not None:
        cpos = [cpos[i] + float(vis["cam_dpos"][i]) for i in range(3)]
        cfovy = cfovy * float(vis["fovy_scale"])
        xa, ya = _cam_xyaxes(float(vis["cam_dyaw"]), float(vis["cam_dpitch"]),
                             float(vis["cam_droll"]))
        road_rgba = tuple(vis["road_rgba"]) + (1.0,)
        edge_rgba = tuple(vis["edge_rgba"]) + (1.0,)
        dash_rgba = tuple(vis["dash_rgba"]) + (1.0,)
        sky_rgb1, sky_rgb2 = tuple(vis["sky_rgb1"]), tuple(vis["sky_rgb2"])
        old_grid = 'rgb1="0.85 0.85 0.85" rgb2="0.70 0.70 0.70"'
        new_grid = (f'rgb1="{vis["ground_rgb1"][0]:.3f} {vis["ground_rgb1"][1]:.3f} '
                    f'{vis["ground_rgb1"][2]:.3f}" rgb2="{vis["ground_rgb2"][0]:.3f} '
                    f'{vis["ground_rgb2"][1]:.3f} {vis["ground_rgb2"][2]:.3f}"')
        if old_grid not in xml:
            raise RuntimeError("ground checker texture pattern not found")
        xml = xml.replace(old_grid, new_grid, 1)
    cam = (
        f'<camera name="frontcam" pos="{cpos[0]:.4f} {cpos[1]:.4f} {cpos[2]:.4f}" '
        f'xyaxes="{xa[0]:.6f} {xa[1]:.6f} {xa[2]:.6f} {ya[0]:.6f} {ya[1]:.6f} {ya[2]:.6f}" '
        f'fovy="{cfovy:.1f}"/>'
    )
    import re
    pat = r'<geom name="camera_lens"[^>]*/>'
    if len(re.findall(pat, xml)) != 1:
        raise RuntimeError("could not find camera_lens geom in toycar XML")
    xml = re.sub(pat, lambda m: m.group(0) + "\n          " + cam, xml, count=1)

    route = Route(scene["prims"], scene["lane_width"])
    lw = float(scene["lane_width"])
    half = lw / 2.0
    if vis is None:
        sun_d, sun_dir, sun_amb = (0.52, 0.52, 0.52), (0.25, -0.35, -1.0), (0.28, 0.28, 0.28)
        fill_d = (0.16, 0.16, 0.16)
        sun_cast = 'castshadow="true"'
    else:
        sun_d = tuple(vis["sun_diffuse"])
        sun_dir = tuple(vis["sun_dir"])
        sun_amb = tuple(vis["sun_ambient"])
        fill_d = tuple(vis["fill_diffuse"])
        sun_cast = 'castshadow="true"' if vis["shadows"] else 'castshadow="false"'
    geoms = [
        f'<light name="sun" pos="0 0 4" dir="{sun_dir[0]:.4f} {sun_dir[1]:.4f} {sun_dir[2]:.4f}" '
        f'directional="true" {sun_cast} diffuse="{sun_d[0]:.3f} {sun_d[1]:.3f} {sun_d[2]:.3f}" '
        f'ambient="{sun_amb[0]:.3f} {sun_amb[1]:.3f} {sun_amb[2]:.3f}" '
        f'specular="0.1 0.1 0.1"/>',
        f'<light name="fill" pos="0 0 2" dir="-0.6 0.4 -1" directional="true" '
        f'diffuse="{fill_d[0]:.3f} {fill_d[1]:.3f} {fill_d[2]:.3f}" '
        f'ambient="0.05 0.05 0.05" specular="0 0 0"/>',
    ]

    def ribbon_mesh(name, bands, z, ds=0.05):
        """Triangle-strip ribbon(s) along the route: bands = list of (lat_lo, lat_hi) runs
        given as a list of s-ranges; returns (xml_asset, xml_geom)."""
        verts = []
        faces = []
        for s0, s1, lat_lo, lat_hi in bands:
            n = max(1, int(round((s1 - s0) / ds)))
            base = len(verts) // 3
            for i in range(n + 1):
                s = s0 + (s1 - s0) * i / n
                x0, y0 = route.point(s, lat_lo)
                x1, y1 = route.point(s, lat_hi)
                verts.extend((x0, y0, z, x1, y1, z))
            for i in range(n):
                a = base + 2 * i
                b = a + 1
                c = a + 2
                d2 = a + 3
                # CCW seen from above (+z normal)
                faces.extend((a, b, c, b, d2, c))
        vstr = " ".join(f"{v:.5f}" for v in verts)
        fstr = " ".join(str(f) for f in faces)
        asset = f'<mesh name="{name}" vertex="{vstr}" face="{fstr}" inertia="shell"/>'
        return asset, name

    assets = []
    # road surface (full width), solid edge lines, dashed center line
    road_bands = [(0.0, route.length, -half, half)]
    edge_bands = [(0.0, route.length, -half, -half + 0.020), (0.0, route.length, half - 0.020, half)]
    dash_bands = []
    s = 0.25
    while s < route.length - 0.16:
        dash_bands.append((s, s + 0.13, -0.010, 0.010))
        s += 0.40
    for name, bands, z in (("roadmesh", road_bands, 0.0012), ("edgemesh", edge_bands, 0.0022),
                           ("dashmesh", dash_bands, 0.0022)):
        asset, _ = ribbon_mesh(name, bands, z)
        assets.append(asset)
    geoms.extend([
        f'<geom name="road_surface" type="mesh" mesh="roadmesh" contype="0" conaffinity="0" '
        f'rgba="{road_rgba[0]:.4f} {road_rgba[1]:.4f} {road_rgba[2]:.4f} {road_rgba[3]:.4f}"/>',
        f'<geom name="edge_lines" type="mesh" mesh="edgemesh" contype="0" conaffinity="0" '
        f'rgba="{edge_rgba[0]:.4f} {edge_rgba[1]:.4f} {edge_rgba[2]:.4f} {edge_rgba[3]:.4f}"/>',
        f'<geom name="dash_lines" type="mesh" mesh="dashmesh" contype="0" conaffinity="0" '
        f'rgba="{dash_rgba[0]:.4f} {dash_rgba[1]:.4f} {dash_rgba[2]:.4f} {dash_rgba[3]:.4f}"/>',
    ])
    # obstacles (physical)
    for k, ob in enumerate(scene.get("obstacles", [])):
        ox, oy = route.point(ob["s"], ob.get("lat", 0.0))
        hx, hy, hz = ob["half"]
        rgba = ob.get("rgba", (0.85, 0.13, 0.10, 1))
        geoms.append(
            f'<geom name="obs_{k}" type="box" pos="{ox:.4f} {oy:.4f} {hz:.4f}" '
            f'size="{hx:.4f} {hy:.4f} {hz:.4f}" rgba="{rgba[0]} {rgba[1]} {rgba[2]} {rgba[3]}" '
            f'friction="0.85 0.05 0.001" condim="3"/>'
        )
    xml = xml.replace("</asset>", "\n    " + "\n    ".join(assets) + "\n  </asset>")
    xml = xml.replace("</worldbody>", "\n    " + "\n    ".join(geoms) + "\n  </worldbody>")
    xml = xml.replace(
        '<quality shadowsize="2048"/>', '<quality shadowsize="2048" offsamples="4"/>', 1
    )
    xml = xml.replace(
        '<asset>', '<asset>\n    <texture type="skybox" name="skybox" builtin="gradient" '
                   f'rgb1="{sky_rgb1[0]:.3f} {sky_rgb1[1]:.3f} {sky_rgb1[2]:.3f}" '
                   f'rgb2="{sky_rgb2[0]:.3f} {sky_rgb2[1]:.3f} {sky_rgb2[2]:.3f}" '
                   'width="512" height="3072"/>', 1
    )
    return xml, route


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------
class ToycarEnv:
    """Step = 0.1 s of simulated time (same cadence as MetaDrive's env.step)."""

    STEP_DT = 0.1
    DECISION_DT = 0.3  # 3 env steps per Jev-style decision (matches HOLD_STEPS)

    def __init__(self, scene_name, render=False, fovy=48.0, cam_pitch=0.10, seed=None, domain=None):
        self.scene = SCENES[scene_name]() if scene_name in SCENES else None
        if self.scene is None:
            raise KeyError(scene_name)
        self.scene_name = scene_name
        self.cam_pitch = float(cam_pitch)
        self.domain = domain
        self.rng = np.random.default_rng(0 if seed is None else seed)
        self.dr_rng = np.random.default_rng(900001 + 31 * int(0 if seed is None else seed))
        self.calib_rng = np.random.default_rng(424242 + int(0 if seed is None else seed))
        self.post = None if domain is None else dict(domain["visual"]["post"])
        self._dr_lut = None
        self._dr_vig = None
        if self.post is not None:
            p = self.post
            xs = np.arange(256, dtype=np.float32) / 255.0
            cs = np.asarray(p.get("color_gain", [1.0, 1.0, 1.0]), dtype=np.float32)
            gamma = float(p.get("gamma", 1.0))
            expo = float(p.get("exposure", 1.0))
            lut = np.zeros((3, 256), dtype=np.float32)
            for c in range(3):
                lut[c, :] = 255.0 * np.power(np.clip(xs * expo * cs[c], 0.0, 1.0), gamma)
            self._dr_lut = lut
            vig = float(p.get("vignette", 0.0))
            if vig > 0.0:
                yy = np.linspace(-1.0, 1.0, IMG_H, dtype=np.float32)[:, None]
                xx = np.linspace(-1.0, 1.0, IMG_W, dtype=np.float32)[None, :]
                self._dr_vig = (1.0 - vig * np.clip((xx * xx + yy * yy) / 2.0, 0.0, 1.0))[..., None]
        self._prev_raw_img = None
        self._render_cache = None

        xml, route = build_scene_xml(self.scene, fovy=fovy, domain=domain)
        self.route = route
        self.lane_half = route.lane_width / 2.0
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
        self.OBSTACLES = []
        for k in range(len(self.scene.get("obstacles", []))):
            self.OBSTACLES.append({
                "geom": gid(f"obs_{k}"),
                "s": self.scene["obstacles"][k]["s"],
                "lat": self.scene["obstacles"][k].get("lat", 0.0),
                "half": self.scene["obstacles"][k]["half"],
            })
        self.road_geoms = set()
        for g in range(self.m.ngeom):
            nm = mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
            if nm.startswith(("road_", "edge_", "dash_")):
                self.road_geoms.add(g)
        # all geoms rigidly attached to the chassis (walk body parent chain)
        self.car_geoms = set()
        for g in range(self.m.ngeom):
            b = int(self.m.geom_bodyid[g])
            while b != 0:
                if b == self.CHASSIS:
                    self.car_geoms.add(g)
                    break
                b = int(self.m.body_parentid[b])
        self.car_body_geoms = self.car_geoms - self.TIRE_GEOMS
        self.ground_gid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, "ground")
        self.renderer = mujoco.Renderer(self.m, IMG_H, IMG_W) if render else None
        self.render_enabled = bool(render)
        self.cam_geom = None
        self.imu = {"accel_fwd": 0.0, "accel_left": 0.0, "accel_up": 0.0, "gyro_z": 0.0}
        self.delay_steps = (int(round(float(domain["latency_s"]) / self.dt))
                            if domain is not None else 0)
        self.cmd_q = None
        self.reset()

    # ---------- physics helpers ----------
    def reset(self):
        self.scene = SCENES[self.scene_name]()
        sc = self.scene
        s0 = float(sc["start_s"])
        lat0 = float(sc.get("start_lat", 0.0))
        x0, y0 = self.route.point(s0, lat0)
        _, _, h0, _ = self.route.pose_at(s0)
        yaw0 = h0 + float(sc.get("start_yaw_off", 0.0))
        mujoco.mj_resetData(self.m, self.d)
        self.m.opt.gravity[:] = GRAV
        self.d.qpos[0] = x0; self.d.qpos[1] = y0; self.d.qpos[2] = 0.0
        self.d.qpos[3] = math.cos(yaw0 / 2.0); self.d.qpos[4] = 0.0
        self.d.qpos[5] = 0.0; self.d.qpos[6] = math.sin(yaw0 / 2.0)
        self.d.qpos[self.CAM_Q] = self.cam_pitch
        self.d.qvel[:] = 0.0
        self.u_ramp = 0.0
        self.time = 0.0
        self.s_hint = s0
        self.path_m = 0.0
        self.prev_xy = None
        # let the car settle on its tires with zero commands
        tau, taup = self._apply(0.0, 0.0, 0.0)
        for _ in range(200):
            self._apply(0.0, 0.0, 0.0)
            mujoco.mj_step(self.m, self.d)
        self._update_kin()
        self.prev_xy = np.array([self.x, self.y])
        if self.domain is None:
            self.gyro_bias = float(self.rng.normal(0.0, 0.0008))
            self.accel_bias = 0.0
            sig_acc, sig_gyr = 0.015, 0.003
        else:
            self.gyro_bias = float(self.domain["imu"]["gyro_bias"])
            self.accel_bias = float(self.domain["imu"]["accel_bias"])
            sig_acc = float(self.domain["imu"]["accel_noise"])
            sig_gyr = float(self.domain["imu"]["gyro_noise"])
        # IMU start-up calibration at standstill (averaged zero-rate / zero-g samples):
        # removes the constant residual bias; bias random walk / scale error remain.
        n_cal = 200
        self.imu_calib_accel = (self.accel_bias
                                + float(np.mean(self.calib_rng.normal(0.0, sig_acc, n_cal))))
        self.imu_calib_gyro = (self.gyro_bias
                               + float(np.mean(self.calib_rng.normal(0.0, sig_gyr, n_cal))))
        self.imu = {"accel_fwd": 0.0, "accel_left": 0.0, "accel_up": 0.0,
                    "gyro_z": self.gyro_bias - self.imu_calib_gyro}
        self.cmd_q = collections.deque([(0.0, 0.0, 0.0)] * self.delay_steps) if self.delay_steps > 0 else None
        self._prev_raw_img = None
        self._render_cache = None
        self._init_camera_geom()
        self.start_state = self.state()
        return self.state()

    def _init_camera_geom(self):
        """Camera intrinsics/extrinsics in the car frame (calibration constants)."""
        cid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_CAMERA, "frontcam")
        mujoco.mj_forward(self.m, self.d)
        pos_w = np.array(self.d.cam_xpos[cid], dtype=float)
        rot_w = self.d.cam_xmat[cid].reshape(3, 3)
        fwd_w = -rot_w[:, 2]
        c, s = math.cos(self.yaw), math.sin(self.yaw)

        def to_car(v):
            return np.array([c * v[0] + s * v[1], -s * v[0] + c * v[1], v[2]])

        pos_rel = to_car(pos_w - np.array([self.x, self.y, 0.0]))
        fwd_c = to_car(fwd_w)
        self.cam_geom = {
            "fovy": float(self.m.cam_fovy[cid]),
            "width": IMG_W, "height": IMG_H,
            "cam_pos": (float(pos_rel[0]), float(pos_rel[1]), float(pos_rel[2])),
            "pitch_down": float(math.asin(max(-1.0, min(1.0, -fwd_c[2])))),
        }

    def _apply(self, steer_s, throttle, pan_speed_cmd):
        sl, sr = steering_cmd(steer_s)
        self.d.ctrl[self.ACT_L] = sl
        self.d.ctrl[self.ACT_R] = sr
        w = float(self.d.qvel[self.AXLE_D])
        if abs(throttle) < 1e-4:
            tau = 0.0  # H-bridge off -> coast
        else:
            tau = throttle * TAU_STALL_AXLE - (TAU_STALL_AXLE / max(OMEGA0_AXLE, 1e-6)) * w
            tau = float(np.clip(tau, -TAU_CURRENT_LIMIT, TAU_CURRENT_LIMIT))
        self.d.qfrc_applied[self.AXLE_D] = tau
        wp = float(self.d.qvel[self.PAN_D])
        taup = PAN_SPEED_KP * (pan_speed_cmd * PAN_NO_LOAD_SPEED - wp)
        if abs(pan_speed_cmd) > 1e-9:
            taup += math.copysign(PAN_FRICTION_FF, pan_speed_cmd) + PAN_DAMPING * pan_speed_cmd * PAN_NO_LOAD_SPEED
        taup = float(np.clip(taup, -PAN_TORQUE_MAX, PAN_TORQUE_MAX))
        self.d.qfrc_applied[self.PAN_D] = taup
        return tau, taup

    def _update_kin(self):
        q = self.d.qpos
        self.x, self.y, self.z = float(q[0]), float(q[1]), float(q[2])
        w, qx, qy, qz = float(q[3]), float(q[4]), float(q[5]), float(q[6])
        self.yaw = math.atan2(2.0 * (w * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        # roll/pitch from rotation matrix
        R = self.d.xmat[self.CHASSIS].reshape(3, 3)
        self.roll = math.atan2(-R[2, 1], R[2, 2])
        self.pitch = math.atan2(R[2, 0], math.hypot(R[0, 0], R[1, 0]))
        vx_w, vy_w = float(self.d.qvel[0]), float(self.d.qvel[1])
        self.v_fwd = math.cos(self.yaw) * vx_w + math.sin(self.yaw) * vy_w
        self.v_lat = -math.sin(self.yaw) * vx_w + math.cos(self.yaw) * vy_w
        self.yaw_rate = float(self.d.qvel[5])
        self.steerL = float(q[self.STEER_L_Q])
        self.steerR = float(q[self.STEER_R_Q])
        self.pan = float(q[self.PAN_Q])
        self.pan_rate = float(self.d.qvel[self.PAN_D])
        self.axle_rate = float(self.d.qvel[self.AXLE_D])
        # route coordinates
        self.s, self.lat, self.heading_err, self.curv, self.lane_heading = self.route.project(
            self.x, self.y, self.yaw, self.s_hint
        )
        self.s_hint = max(self.s_hint, self.s) if abs(self.s - self.s_hint) < 1.0 else self.s_hint

    # ---------- sensing ----------
    def contacts(self):
        """Return (obstacle_collision, chassis_ground_contact, n_tire_ground)."""
        obs_contact = False
        chassis_ground = False
        n_tire = 0
        ground = self.ground_gid
        obs_geoms = {o["geom"] for o in self.OBSTACLES}
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            # obstacle vs any car geom
            if g1 in obs_geoms and g2 in self.car_geoms:
                obs_contact = True
            if g2 in obs_geoms and g1 in self.car_geoms:
                obs_contact = True
            # tires on ground
            if (g1 in self.TIRE_GEOMS and g2 == ground) or (g2 in self.TIRE_GEOMS and g1 == ground):
                n_tire += 1
            # chassis plate/body touching ground (exclude tires)
            if (g1 == ground and g2 in self.car_body_geoms) or (g2 == ground and g1 in self.car_body_geoms):
                chassis_ground = True
        return obs_contact, chassis_ground, n_tire

    def obstacle_gaps(self):
        """Signed clearance from car front box to each obstacle along route/lateral (approx)."""
        out = []
        for o in self.OBSTACLES:
            ox, oy = self.route.point(o["s"], o["lat"])
            # in ego frame
            dx, dy = ox - self.x, oy - self.y
            c, s = math.cos(self.yaw), math.sin(self.yaw)
            fwd = c * dx + s * dy
            lat = -s * dx + c * dy
            hx, hy = o["half"][0], o["half"][1]
            # approximate gap between ego box and obstacle AABB in ego frame
            gf = max(0.0, abs(fwd) - (CAR_HALF_L + hx))
            gl = max(0.0, abs(lat) - (CAR_HALF_W + hy))
            gap = math.hypot(gf, gl) if (gf > 0 or gl > 0) else 0.0
            out.append({
                "gap_m": float(gap), "fwd_m": float(fwd), "lat_m": float(lat),
                "s": o["s"], "lat": o["lat"], "in_path": bool(abs(lat) < CAR_HALF_W + hy + 0.02),
            })
        return out

    def obstacle_gap_ahead(self):
        """Minimum gap among obstacles that are ahead of the car center."""
        gaps = [g["gap_m"] for g in self.obstacle_gaps() if g["fwd_m"] > -0.05]
        return min(gaps) if gaps else None

    def obstacle_front(self):
        """Nearest obstacle ahead: gap, ego-frame forward distance and right-positive lateral offset."""
        best = None
        for g in self.obstacle_gaps():
            if g["fwd_m"] <= -0.05:
                continue
            if best is None or g["gap_m"] < best["gap_m"]:
                best = g
        if best is None:
            return None
        return {
            "gap_m": float(best["gap_m"]),
            "fwd_m": float(best["fwd_m"]),
            "lat_right_m": float(-best["lat_m"]),  # obstacle_gaps lat is left-positive
            "in_path": bool(best["in_path"]),
        }

    def render(self, camera="frontcam"):
        key = (round(float(self.time), 6), camera)
        if self._render_cache is not None and self._render_cache[0] == key:
            return self._render_cache[1]
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.m, IMG_H, IMG_W)
        self.renderer.update_scene(self.d, camera=camera)
        img = self.renderer.render()
        if self.post is not None:
            img = self._postprocess(img)
        self._render_cache = (key, img)
        return img

    def _postprocess(self, img):
        """Simulated sensor degradation: motion blur, exposure/colour cast, gamma,
        lens blur, vignette and sensor noise (deterministic per env seed)."""
        p = self.post
        raw = img.astype(np.float32)
        cur = raw
        w = float(p.get("blur_prev", 0.0))
        if self._prev_raw_img is not None and w > 0.0:
            cur = raw * (1.0 - w) + self._prev_raw_img * w
        self._prev_raw_img = raw.copy()
        sigma = float(p.get("blur_sigma", 0.0))
        if sigma > 0.35:
            r = min(2, max(1, int(round(2.0 * sigma))))
            xs = np.arange(-r, r + 1, dtype=np.float32)
            k = np.exp(-0.5 * (xs / sigma) ** 2)
            k /= k.sum()
            h, ww = cur.shape[:2]
            pad = np.pad(cur, ((0, 0), (r, r), (0, 0)), mode="edge")
            tmp = np.zeros_like(cur)
            for i, kv in enumerate(k):
                tmp += kv * pad[:, i:i + ww, :]
            pad2 = np.pad(tmp, ((r, r), (0, 0), (0, 0)), mode="edge")
            out = np.zeros_like(cur)
            for i, kv in enumerate(k):
                out += kv * pad2[i:i + h, :, :]
            cur = out
        idx = np.clip(cur, 0.0, 255.0).astype(np.uint8)
        cur = np.stack([self._dr_lut[c][idx[..., c]] for c in range(3)], axis=-1).astype(np.float32)
        if self._dr_vig is not None:
            cur = cur * self._dr_vig
        ns = float(p.get("noise_sigma", 0.0))
        if ns > 0.0:
            cur = cur + self.dr_rng.normal(0.0, ns, size=cur.shape[:2] + (1,)).astype(np.float32)
        return np.clip(np.rint(cur), 0, 255).astype(np.uint8)

    def state(self):
        st = {
            "t": round(self.time, 3),
            "s": round(self.s, 3),
            "lat": round(self.lat, 4),
            "heading_err": round(self.heading_err, 4),
            "v": round(self.v_fwd, 4),
            "v_lat": round(self.v_lat, 4),
            "yaw": round(self.yaw, 4),
            "yaw_rate": round(self.yaw_rate, 4),
            "roll": round(self.roll, 4),
            "pitch": round(self.pitch, 4),
            "steer_L_deg": round(math.degrees(self.steerL), 2),
            "steer_R_deg": round(math.degrees(self.steerR), 2),
            "pan_rad": round(self.pan, 4),
            "pan_rate": round(self.pan_rate, 4),
            "axle_rate": round(self.axle_rate, 3),
            "x": round(self.x, 4),
            "y": round(self.y, 4),
            "speed_kmh": round(self.v_fwd * 3.6, 3),
        }
        return st

    # ---------- stepping ----------
    def step(self, steer=0.0, throttle=0.0, pan=0.0):
        """Advance STEP_DT (0.1 s) with held commands; returns (state, info)."""
        steer = float(np.clip(steer, -1.0, 1.0))
        throttle = float(np.clip(throttle, -1.0, 1.0))
        pan = float(np.clip(pan, -1.0, 1.0))
        sc = self.scene
        n_steps = int(round(self.STEP_DT / self.dt))
        max_dcur = 0.0
        max_servo = 0.0
        tau_last = 0.0
        lim = 3.0 * self.dt
        v_w_prev = np.array(self.d.qvel[0:3], dtype=float)
        # control torques must be refreshed every physics step: the pan turntable inertia is
        # only ~8e-6 kg m^2, so holding a torque over a 5 ms chunk makes the speed loop unstable
        for _ in range(n_steps):
            if self.delay_steps > 0:
                self.cmd_q.append((steer, throttle, pan))
                steer_d, throttle_d, pan_d = self.cmd_q.popleft()
            else:
                steer_d, throttle_d, pan_d = steer, throttle, pan
            # throttle soft-start / current-safe ramp (TB6612 firmware guard)
            du = throttle_d - self.u_ramp
            self.u_ramp += float(np.clip(du, -lim, lim))
            tau, _ = self._apply(steer_d, self.u_ramp, pan_d)
            tau_last = tau
            mujoco.mj_step(self.m, self.d)
            self.time += self.dt
            max_dcur = max(max_dcur, motor_current(tau))
            max_servo = max(max_servo, abs(float(self.d.actuator_force[self.ACT_L])),
                            abs(float(self.d.actuator_force[self.ACT_R])))
        self._update_kin()
        if self.prev_xy is not None:
            self.path_m += float(np.hypot(self.x - self.prev_xy[0], self.y - self.prev_xy[1]))
        self.prev_xy = np.array([self.x, self.y])
        # IMU: body-frame specific force (accelerometer) + yaw rate (gyro), with sensor noise
        rot = self.d.xmat[self.CHASSIS].reshape(3, 3)
        a_w = (np.array(self.d.qvel[0:3], dtype=float) - v_w_prev) / self.STEP_DT
        f_b = rot.T @ (a_w - GRAV)
        if self.domain is None:
            n_acc = float(self.rng.normal(0.0, 0.015))
            n_gyr = float(self.rng.normal(0.0, 0.003))
            self.imu = {
                "accel_fwd": float(f_b[0] + n_acc - self.imu_calib_accel),
                "accel_left": float(f_b[1]),
                "accel_up": float(f_b[2]),
                "gyro_z": float(self.yaw_rate + self.gyro_bias + n_gyr - self.imu_calib_gyro),
            }
        else:
            im = self.domain["imu"]
            self.accel_bias += float(self.rng.normal(0.0, im["accel_rw"] * math.sqrt(self.STEP_DT)))
            self.gyro_bias += float(self.rng.normal(0.0, im["gyro_rw"] * math.sqrt(self.STEP_DT)))
            n_acc = float(self.rng.normal(0.0, im["accel_noise"]))
            n_gyr = float(self.rng.normal(0.0, im["gyro_noise"]))
            self.imu = {
                "accel_fwd": float(f_b[0] * im["accel_scale"] + self.accel_bias + n_acc
                                   - self.imu_calib_accel),
                "accel_left": float(f_b[1]),
                "accel_up": float(f_b[2]),
                "gyro_z": float(self.yaw_rate * im["gyro_scale"] + self.gyro_bias + n_gyr
                                - self.imu_calib_gyro),
            }
        obs_contact, chassis_ground, n_tire = self.contacts()
        front = self.obstacle_front()
        info = {
            "t": round(self.time, 3),
            "obs_contact": obs_contact,
            "chassis_contact": chassis_ground,
            "n_tire_ground": n_tire,
            "motor_current_A": round(motor_current(tau_last), 3),
            "peak_current_A": round(max_dcur, 3),
            "servo_force_Nm": round(max_servo, 4),
            "obstacle_gap_m": None if front is None else round(front["gap_m"], 4),
            "obstacle_fwd_m": None if front is None else round(front["fwd_m"], 4),
            "obstacle_lat_m": None if front is None else round(front["lat_right_m"], 4),
        }
        # termination bookkeeping
        out_of_road = abs(self.lat) > self.lane_half
        reached = sc.get("goal_s") is not None and self.s >= float(sc["goal_s"])
        if sc.get("goal_s") is None:
            reached = self.s >= self.route.length - 0.35
        info.update({
            "out_of_road": bool(out_of_road),
            "reached_goal": bool(reached),
            "collision": bool(obs_contact or chassis_ground),
        })
        return self.state(), info

    def close(self):
        if self.renderer is not None:
            try:
                self.renderer.close()
            except Exception:  # noqa: BLE001
                pass
            self.renderer = None


# ---------------------------------------------------------------------------
# Rule-based expert (privileged oracle, plays the role of the MetaDrive teacher)
# ---------------------------------------------------------------------------
class ToyExpert:
    def __init__(self, env):
        self.env = env
        self.sc = env.scene
        self.i_v = 0.0
        self.stopped_for = 0.0

    def act(self, st, info, allow_pan=None):
        env = self.env
        sc = self.sc
        mode = sc["oracle"]
        v = st["v"]
        s = st["s"]
        lat = st["lat"]
        L = float(np.clip(0.32 + 0.35 * max(v, 0.0), 0.32, 0.55))
        lat_target = 0.0
        # speed intent
        k_now = env.curv
        k_ahead = env.route.pose_at(s + 0.45)[3]
        v_target = float(sc.get("v_cruise", 0.18))
        if max(abs(k_now), abs(k_ahead)) > 0.4:
            v_target = float(sc.get("v_curve", 0.125))
        obstacle_stop = False
        if mode == "stop_for_obstacle":
            gap = info.get("obstacle_gap_m")
            if gap is not None:
                if gap < 0.14:
                    obstacle_stop = True
                elif gap < 0.45:
                    v_target = min(v_target, max(0.0, 0.6 * (gap - 0.14)))
        elif mode == "pass_obstacle":
            side = float(sc.get("pass_lat", -0.22))
            # start shifting before the obstacle, return after passing it
            for o in env.OBSTACLES:
                if -0.35 < o["s"] - s < 1.05:
                    lat_target = side
                elif -0.95 < o["s"] - s <= -0.35:
                    lat_target = 0.0
            if any(-0.2 < o["s"] - s < 1.0 for o in env.OBSTACLES):
                v_target = min(v_target, float(sc.get("v_pass", 0.14)))
        # pure-pursuit steering toward the target point on the route
        tx, ty = env.route.point(min(s + L, env.route.length - 0.02), lat_target)
        alpha = wrap_pi(math.atan2(ty - st["y"], tx - st["x"]) - st["yaw"])
        steer = float(np.clip(2.6 * alpha, -1.0, 1.0))
        # speed controller (P + integral feed-forward for N20 sag)
        if obstacle_stop or (mode == "stop_for_obstacle" and v_target <= 0.0):
            if v < 0.02:
                throttle = 0.0
                self.stopped_for += ToycarEnv.STEP_DT
            else:
                throttle = -0.8
                self.stopped_for = 0.0
        else:
            err = v_target - v
            self.i_v = float(np.clip(self.i_v + err * ToycarEnv.STEP_DT, -0.4, 0.8))
            ff = 0.72 * v_target / 0.20
            throttle = float(np.clip(ff + 5.0 * err + 6.0 * self.i_v, -1.0, 1.0))
            if v_target <= 1e-4 and v > 0.02:
                throttle = -0.8
        pan = 0.0
        if allow_pan is not None:
            pan = allow_pan
        elif sc.get("pan_speed"):
            pan = float(sc["pan_speed"])
        return dict(steer=steer, throttle=throttle, pan=pan)


# ---------------------------------------------------------------------------
# Discrete option interface (same option keys/meaning as the MetaDrive Jev setup)
# ---------------------------------------------------------------------------
OPT_KEYS = ("keep_lane", "accelerate", "coast", "brake", "nudge_left", "nudge_right")
OPT_DESC = {
    "keep_lane": "保持当前车道，维持车速",
    "accelerate": "保持当前车道，踩油门加速",
    "coast": "保持当前车道，松开油门滑行减速",
    "brake": "保持当前车道，踩刹车减速",
    "nudge_left": "向左小幅转动方向盘，保持车速（轻微左偏）",
    "nudge_right": "向右小幅转动方向盘，保持车速（轻微右偏）",
}
# throttle is open-loop like MetaDrive's discrete options, rescaled to the toycar motor
# (full throttle ~0.23-0.24 m/s; keep_lane 0.65 -> ~0.17 m/s, accelerate 0.75 -> ~0.19 m/s
#  so the discrete accelerate option no longer overshoots into a coast/accelerate 2-cycle)
OPT_THROTTLE = {
    "keep_lane": 0.65, "accelerate": 0.75, "coast": 0.0, "brake": -0.8,
    "nudge_left": 0.60, "nudge_right": 0.60,
}
# lateral bias target (+ right), 0.6 m lane: ~18% of lane width, same relative scale as
# MetaDrive's 0.7 m bias in a 3.5 m lane
OPT_BIAS = {
    "keep_lane": 0.0, "accelerate": 0.0, "coast": 0.0, "brake": 0.0,
    "nudge_left": -0.11, "nudge_right": 0.11,
}


class ToyOptionDriver:
    """Low-level lane-keeping executor for a discrete option (no obstacle avoidance).

    Like MetaDrive's LaneDriver: steering follows the lane, option only sets a lateral
    bias + throttle; brake holds the car once stopped.  With `percept` attached, all
    feedback (lane offset/heading/lookahead, speed) comes from the camera+IMU estimate
    instead of privileged simulation coordinates.
    """

    def __init__(self, env, percept=None):
        self.env = env
        self.percept = percept

    def steer_for(self, st, choice, est=None):
        lat_target = OPT_BIAS.get(choice, 0.0)
        v = max(float(st["v"]), 0.0)
        L = min(0.55, max(0.32, 0.32 + 0.35 * v))
        if est is not None:
            # pure pursuit toward the estimated lane-center point at lookahead L
            target = float(est["cL"]) + lat_target
            return float(np.clip(2.6 * math.atan2(-target, L), -1.0, 1.0))
        # exact pure pursuit toward the world-frame lookahead point (includes road curvature;
        # the straight-line lane-frame approximation systematically under-steered in corners)
        route = self.env.route
        s_t = min(float(st["s"]) + L, route.length - 0.02)
        tx, ty = route.point(s_t, lat_target)
        alpha = wrap_pi(math.atan2(ty - float(st["y"]), tx - float(st["x"])) - float(st["yaw"]))
        return float(np.clip(2.6 * alpha, -1.0, 1.0))

    def throttle_for(self, st, choice, est=None):
        v = float(est["v"]) if est is not None else float(st["v"])
        if choice == "brake" and v <= 0.02:
            return 0.0  # hold, do not reverse
        return OPT_THROTTLE.get(choice, 0.0)

    def run_option(self, st, choice, pan=0.0, steps=3):
        info = {}
        for _ in range(steps):
            est = self.percept.last if self.percept is not None else None
            steer = self.steer_for(st, choice, est)
            throttle = self.throttle_for(st, choice, est)
            st, info = self.env.step(steer, throttle, pan)
            if self.percept is not None:
                self.percept.update(self.env.render(), self.env.STEP_DT, self.env.imu, pan)
            if info.get("collision") or info.get("out_of_road") or info.get("reached_goal"):
                break
        return st, info


def expert_choose_option(env, st, info, mem=None):
    """Privileged rule teacher: pick a discrete option for the current decision."""
    sc = env.scene
    mode = sc["oracle"]
    v = float(st["v"])
    s = float(st["s"])
    k_now = env.curv
    k_ahead = env.route.pose_at(s + 0.45)[3]
    v_target = float(sc.get("v_curve", 0.125)) if max(abs(k_now), abs(k_ahead)) > 0.4 else float(sc["v_cruise"])
    lat_target = 0.0
    if mode == "stop_for_obstacle":
        gap = info.get("obstacle_gap_m")
        if gap is not None:
            if v <= 0.02 and gap < 0.60:
                return "brake"  # hold stopped in front of the obstacle
            if v > 0.02 and gap < 0.22 + 1.6 * v:
                return "brake"
    elif mode == "pass_obstacle":
        side = float(sc.get("pass_lat", -0.15))
        obs = env.OBSTACLES
        if any(-0.30 < o["s"] - s < 1.25 for o in obs):
            lat_target = side
            v_target = min(v_target, float(sc.get("v_pass", 0.14)))
        elif any(-1.05 < o["s"] - s <= -0.30 for o in obs):
            lat_target = 0.0
    # steering intent needed to follow the desired lateral target
    L = min(0.55, max(0.32, 0.32 + 0.35 * max(v, 0.0)))
    tx, ty = env.route.point(min(s + L, env.route.length - 0.02), lat_target)
    alpha = wrap_pi(math.atan2(ty - float(st["y"]), tx - float(st["x"])) - float(st["yaw"]))
    steer_des = 2.6 * alpha
    if steer_des > 0.12:
        return "nudge_left"
    if steer_des < -0.12:
        return "nudge_right"
    if v < v_target - 0.028:
        return "accelerate"
    if v > v_target + 0.045:
        return "coast"
    return "keep_lane"


def toy_state_text(st, info):
    """Toycar state text in the same style as the MetaDrive Jev state text."""
    v = float(st["v"])
    v_show = max(v, 0.0)
    lat = float(st["lat"])
    if abs(lat) < 0.005:
        lat = 0.0
    herr = math.degrees(float(st["heading_err"]))
    if abs(herr) < 0.05:
        herr = 0.0
    parts = [f"当前车速 {v_show * 3.6:.1f} km/h"]
    parts.append(f"距本车道中心横向偏差 {lat:+.2f} m（正为偏右，负为偏左）")
    parts.append(f"车头相对车道方向偏差 {herr:+.1f}°（正为车头偏左，负为偏右）")
    gap = info.get("obstacle_gap_m")
    if gap is None:
        parts.append("本车道前方近距无有威胁障碍")
    else:
        g = float(gap)
        txt = f"本车道前方最近障碍距离 {g:.2f} m"
        lat_o = info.get("obstacle_lat_m")
        if lat_o is not None:
            lo = 0.0 if abs(float(lat_o)) < 0.005 else float(lat_o)
            txt += f"、横向偏差 {lo:+.2f} m（正为偏右，负为偏左）"
        txt += f"（障碍速度 0.0 km/h，接近速度 {v_show:.2f} m/s"
        if v_show > 0.02:
            txt += f"，预计 {g / v_show:.1f} s 后相撞"
        txt += "）"
        parts.append(txt)
    return "；".join(parts) + "。"


# ---------------------------------------------------------------------------
# Episode runner
# ---------------------------------------------------------------------------
def run_episode(scene_name, policy="expert", render=False, frames_dir=None, record_every=1,
                max_time=None, cam_pitch=0.10, fovy=48.0, seed=0, verbose=False):
    env = ToycarEnv(scene_name, render=render or bool(frames_dir), fovy=fovy, cam_pitch=cam_pitch, seed=seed)
    sc = env.scene
    if max_time is not None:
        sc["max_time"] = float(max_time)
    max_time = float(sc["max_time"])
    expert = ToyExpert(env)
    st = env.state()
    front = env.obstacle_front()
    info = {"obstacle_gap_m": None if front is None else front["gap_m"],
            "obstacle_fwd_m": None if front is None else front["fwd_m"],
            "obstacle_lat_m": None if front is None else front["lat_right_m"],
            "out_of_road": False, "reached_goal": False,
            "collision": False, "motor_current_A": 0.0, "peak_current_A": 0.0, "servo_force_Nm": 0.0}
    trace = []
    frames = []
    end_reason = "timeout"
    step_i = 0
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
    edge_steps = 0
    if frames_dir:
        os.makedirs(frames_dir, exist_ok=True)

    def snapshot(tag=None):
        if env.renderer is None:
            return None
        img = env.render()
        name = f"{tag or f't{int(round(env.time * 10)):05d}'}.png"
        path = os.path.join(frames_dir, name)
        write_png(path, img)
        frames.append(path)
        return img

    if frames_dir:
        snapshot("t00000")

    while env.time < max_time:
        if policy == "expert":
            act = expert.act(st, info)
        elif callable(policy):
            act = policy(env, st, info)
        else:
            raise ValueError(policy)
        st, info = env.step(act["steer"], act["throttle"], act.get("pan", 0.0))
        step_i += 1
        gap = info.get("obstacle_gap_m")
        if gap is not None:
            min_gap = gap if min_gap is None else min(min_gap, gap)
        max_abs_lat = max(max_abs_lat, abs(st["lat"]))
        lat_sum += abs(st["lat"]); n_lat += 1
        max_speed = max(max_speed, max(st["v"], 0.0))
        max_peak_current = max(max_peak_current, info["peak_current_A"])
        max_servo = max(max_servo, info["servo_force_Nm"])
        if abs(st["lat"]) > env.lane_half - CAR_HALF_W:
            edge_steps += 1
        if info["collision"] and first_collision_t is None:
            collisions += 1
            first_collision_t = round(env.time, 2)
        elif info["collision"]:
            collisions += 1
        if info["out_of_road"] and out_of_road_t is None:
            out_of_road_t = round(env.time, 2)
        rec = dict(st)
        rec.update({
            "steer_cmd": round(float(act["steer"]), 3),
            "throttle_cmd": round(float(act["throttle"]), 3),
            "motor_current_A": info["motor_current_A"],
            "obstacle_gap_m": None if gap is None else round(float(gap), 3),
        })
        trace.append(rec)
        if verbose and step_i % 10 == 0:
            print(json.dumps(rec), flush=True)
        if frames_dir and step_i % record_every == 0:
            snapshot()
        # terminate
        if info["collision"]:
            end_reason = "collision"
            break
        if info["out_of_road"]:
            end_reason = "out_of_road"
            break
        if info["reached_goal"]:
            end_reason = "arrive_dest"
            break
        if sc["oracle"] == "stop_for_obstacle" and expert.stopped_for >= 0.6:
            end_reason = "stopped_before_obstacle"
            break

    # success bookkeeping
    if end_reason in ("arrive_dest", "stopped_before_obstacle"):
        safe = collisions == 0 and out_of_road_t is None
    else:
        safe = False
    if end_reason == "timeout" and sc.get("goal_s") is not None and st["s"] >= float(sc["goal_s"]) - 0.05:
        safe = collisions == 0 and out_of_road_t is None
        end_reason = "arrive_dest"
    result = {
        "scene": scene_name, "policy": "expert" if policy == "expert" else "callable",
        "seed": seed, "end_reason": end_reason, "safe": bool(safe),
        "time_s": round(env.time, 2), "dist_s_m": round(st["s"] - sc["start_s"], 3),
        "path_m": round(env.path_m, 3), "final_speed_mps": round(st["v"], 4),
        "mean_speed_mps": round(env.path_m / max(env.time, 1e-6), 4),
        "max_abs_lat_m": round(max_abs_lat, 4),
        "mean_abs_lat_m": round(lat_sum / max(n_lat, 1), 4),
        "final_lat_m": round(st["lat"], 4),
        "edge_steps": edge_steps,
        "min_obstacle_gap_m": None if min_gap is None else round(float(min_gap), 3),
        "final_obstacle_gap_m": info.get("obstacle_gap_m"),
        "max_speed_mps": round(max_speed, 4),
        "collisions": collisions, "first_collision_t": first_collision_t,
        "out_of_road_t": out_of_road_t,
        "max_peak_current_A": round(max_peak_current, 3),
        "max_servo_force_Nm": round(max_servo, 4),
        "steps": step_i, "frames": len(frames),
        "trace": trace if len(trace) <= 2000 else trace[:2000],
    }
    env.close()
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="render one frame of each scene and run expert on straight")
    ap.add_argument("--scene", default="straight")
    ap.add_argument("--policy", default="expert")
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--frames-dir", default=None)
    ap.add_argument("--record-every", type=int, default=1)
    ap.add_argument("--max-time", type=float, default=None)
    ap.add_argument("--out", default="results/toycar")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    if args.smoke:
        os.makedirs(args.out, exist_ok=True)
        env = ToycarEnv("straight", render=True)
        img = env.render()
        write_png(os.path.join(args.out, "smoke_straight.png"), img)
        print("render ok", img.shape, "mean", round(float(img.mean()), 1))
        res = run_episode("straight", policy="expert", render=False, max_time=45.0)
        res.pop("trace", None)
        print(json.dumps(res, ensure_ascii=False))
        env.close()
        return

    tag = args.tag or f"{args.policy}_{args.scene}"
    frames_dir = args.frames_dir if args.frames_dir else os.path.join(args.out, "_frames_" + tag)
    res = run_episode(
        args.scene, policy=args.policy, render=args.render or bool(frames_dir), frames_dir=frames_dir,
        record_every=args.record_every, max_time=args.max_time,
    )
    os.makedirs(args.out, exist_ok=True)
    res.pop("trace", None)
    with open(os.path.join(args.out, tag + ".json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
