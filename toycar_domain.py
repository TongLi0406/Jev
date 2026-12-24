"""Domain randomization for the toycar perception / control stress test.

Numpy-only so both the system Python (MuJoCo env) and the .venv runner can use it.
`sample_domain(level, seed)` draws one fixed-per-episode parameter set; the env
applies it at build/reset/step/render time.  level="none" returns None (nominal
simulation, identical to the un-randomised baseline).
"""
import math

import numpy as np


def _u(rng, lo, hi):
    return float(rng.uniform(lo, hi))


def _logn(rng, sigma):
    return float(math.exp(rng.normal(0.0, sigma)))


def _clamp_rgb(rgb):
    return [float(min(1.0, max(0.0, v))) for v in rgb]


def sample_domain(level="mild", seed=0):
    level = str(level).lower()
    if level in ("none", "off", "0", ""):
        return None
    if level not in ("mild", "hard"):
        raise ValueError(f"unknown domain level: {level}")
    hard = level == "hard"
    rng = np.random.default_rng(int(seed) * 7919 + (17 if hard else 3) + 12345)
    sh = 1.0 if hard else 0.45

    # ---------------- lighting / sky / ground / markings ----------------
    az = 2.19 + _u(rng, -0.55 * sh, 0.55 * sh)
    el = 1.16 + _u(rng, -0.24 * sh, 0.24 * sh)
    sun_dir = [-math.cos(el) * math.cos(az), -math.cos(el) * math.sin(az), -math.sin(el)]
    sun_scale = _u(rng, 1.0 - 0.30 * sh, 1.0 + 0.25 * sh)
    sun_tint = np.array([_logn(rng, 0.07 * sh) for _ in range(3)])
    sun_diffuse = _clamp_rgb([0.52 * sun_scale * c for c in sun_tint])
    amb_scale = _u(rng, 1.0 - 0.40 * sh, 1.0 + 0.25 * sh)
    amb_tint = np.array([_logn(rng, 0.05 * sh) for _ in range(3)])
    sun_ambient = _clamp_rgb([0.28 * amb_scale * c for c in amb_tint])
    fill_diffuse = _clamp_rgb([0.16 * _u(rng, 1.0 - 0.45 * sh, 1.0 + 0.45 * sh)
                               * _logn(rng, 0.05 * sh) for _ in range(3)])
    shadows = True if not hard else bool(rng.uniform() > 0.45)
    if not hard and rng.uniform() < 0.15:
        shadows = False

    sky_scale = _u(rng, 1.0 - 0.35 * sh, 1.0 + 0.20 * sh)
    sky_tint = np.array([_logn(rng, 0.10 * sh) for _ in range(3)])
    sky_rgb1 = _clamp_rgb([0.42 * sky_scale * sky_tint[0], 0.58 * sky_scale * sky_tint[1],
                           0.74 * sky_scale * sky_tint[2]])
    sky_scale2 = _u(rng, 1.0 - 0.45 * sh, 1.0 + 0.70 * sh)
    sky_tint2 = np.array([_logn(rng, 0.14 * sh) for _ in range(3)])
    sky_rgb2 = _clamp_rgb([0.06 * sky_scale2 * sky_tint2[0], 0.08 * sky_scale2 * sky_tint2[1],
                           0.11 * sky_scale2 * sky_tint2[2]])

    # ground is a checker plane: pick a semantic surface palette (grass / dry dirt /
    # tile / concrete) and then perturb its brightness and colour cast
    palettes = [
        ((0.24, 0.36, 0.16), (0.17, 0.27, 0.11)),   # grass
        ((0.46, 0.40, 0.27), (0.36, 0.31, 0.21)),   # dry grass / dirt
        ((0.58, 0.50, 0.40), (0.46, 0.40, 0.32)),   # paving tiles
        ((0.56, 0.56, 0.54), (0.43, 0.43, 0.42)),   # light concrete
    ]
    gp = palettes[int(rng.integers(0, len(palettes)))]
    g_scale = _u(rng, 1.0 - 0.30 * sh, 1.0 + 0.30 * sh)
    g_tint = np.array([_logn(rng, 0.09 * sh) for _ in range(3)])
    ground_rgb1 = _clamp_rgb([gp[0][i] * g_scale * g_tint[i] for i in range(3)])
    ground_rgb2 = _clamp_rgb([gp[1][i] * g_scale * g_tint[i] for i in range(3)])

    road_base = 0.20 * _u(rng, 1.0 - 0.32 * sh, 1.0 + 0.32 * sh)
    road_tint = np.array([_logn(rng, 0.07 * sh) for _ in range(3)])
    road_rgba = [road_base * road_tint[0], 0.21 * _u(rng, 1.0 - 0.32 * sh, 1.0 + 0.32 * sh) * road_tint[1],
                 0.24 * _u(rng, 1.0 - 0.32 * sh, 1.0 + 0.32 * sh) * road_tint[2]]
    e_scale = _u(rng, 1.0 - 0.22 * sh, 1.0)
    e_tint = np.array([_logn(rng, 0.05 * sh) for _ in range(3)])
    edge_rgba = _clamp_rgb([1.0 * e_scale * e_tint[0], 0.98 * e_scale * e_tint[1],
                            0.95 * e_scale * e_tint[2]])
    d_scale = _u(rng, 1.0 - 0.18 * sh, 1.0 + 0.10 * sh)
    d_hue = _u(rng, -0.08 * sh, 0.08 * sh)  # +/- green/red balance -> orange/lemon
    dash_rgba = _clamp_rgb([(0.88 + d_hue) * d_scale, (0.86 - d_hue) * d_scale,
                            (0.55 + 0.4 * d_hue) * d_scale])

    # ---------------- camera mount + residual calibration error ----------------
    cam_dpos = [_u(rng, -0.006 * sh, 0.006 * sh), _u(rng, -0.004 * sh, 0.004 * sh),
                _u(rng, -0.005 * sh, 0.005 * sh)]
    cam_dyaw = _u(rng, -0.02 * sh, 0.02 * sh)
    cam_dpitch = _u(rng, -0.02 * sh, 0.02 * sh)
    cam_droll = _u(rng, -0.015 * sh, 0.015 * sh)
    fovy_scale = 1.0 + _u(rng, -0.04 * sh, 0.04 * sh)
    calib = {
        "dpitch": _u(rng, -0.006 * sh, 0.006 * sh),
        "dyaw": _u(rng, -0.006 * sh, 0.006 * sh),
        "dpos": [_u(rng, -0.003 * sh, 0.003 * sh), _u(rng, -0.003 * sh, 0.003 * sh),
                 _u(rng, -0.003 * sh, 0.003 * sh)],
        "fovy_scale": 1.0 + _u(rng, -0.015 * sh, 0.015 * sh),
    }

    # ---------------- sensor-side image degradation (per episode + per frame) ----------------
    post = {
        "exposure": _u(rng, 0.80, 1.22) if not hard else _u(rng, 0.62, 1.46),
        "gamma": _u(rng, 0.86, 1.16) if not hard else _u(rng, 0.72, 1.34),
        "color_gain": [_logn(rng, 0.06 * sh) for _ in range(3)],
        "noise_sigma": _u(rng, 2.0, 5.0) if not hard else _u(rng, 4.0, 10.0),
        "blur_prev": _u(rng, 0.10, 0.28) if not hard else _u(rng, 0.20, 0.42),
        "blur_sigma": _u(rng, 0.0, 0.6) if not hard else _u(rng, 0.2, 1.3),
        "vignette": _u(rng, 0.0, 0.12) if not hard else _u(rng, 0.05, 0.25),
    }

    # ---------------- IMU error model (post-calibration residuals) ----------------
    imu = {
        "accel_bias": float(rng.normal(0.0, 0.015 if not hard else 0.030)),
        "accel_rw": 0.0005 if not hard else 0.0020,
        "accel_scale": 1.0 + _u(rng, -0.01 * sh, 0.01 * sh),
        "accel_noise": _u(rng, 0.010, 0.025) if not hard else _u(rng, 0.015, 0.040),
        "gyro_bias": float(rng.normal(0.0, 0.0012 if not hard else 0.0025)),
        "gyro_rw": 0.00003 if not hard else 0.00015,
        "gyro_scale": 1.0 + _u(rng, -0.01 * sh, 0.01 * sh),
        "gyro_noise": _u(rng, 0.002, 0.005) if not hard else _u(rng, 0.003, 0.008),
    }

    latency = _u(rng, 0.0, 0.04) if not hard else _u(rng, 0.02, 0.08)
    pan_gain = _u(rng, 0.94, 1.02) if not hard else _u(rng, 0.90, 1.04)

    return {
        "level": level, "seed": int(seed),
        "visual": {
            "sun_diffuse": sun_diffuse, "sun_ambient": sun_ambient,
            "sun_dir": sun_dir, "fill_diffuse": fill_diffuse, "shadows": bool(shadows),
            "sky_rgb1": sky_rgb1, "sky_rgb2": sky_rgb2,
            "ground_rgb1": ground_rgb1, "ground_rgb2": ground_rgb2,
            "road_rgba": _clamp_rgb(road_rgba), "edge_rgba": edge_rgba, "dash_rgba": dash_rgba,
            "cam_dpos": cam_dpos, "cam_dyaw": cam_dyaw, "cam_dpitch": cam_dpitch,
            "cam_droll": cam_droll, "fovy_scale": fovy_scale,
            "calib": calib, "post": post,
        },
        "imu": imu,
        "latency_s": latency,
        "pan_gain": pan_gain,
    }
