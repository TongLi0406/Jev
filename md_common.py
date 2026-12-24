"""Shared MetaDrive helpers and discrete action options for Jev driving experiments."""
import math
import os

import numpy as np
from metadrive import MetaDriveEnv
from metadrive.component.sensors.rgb_camera import RGBCamera
from metadrive.constants import TerrainProperty
from metadrive.policy.idm_policy import IDMPolicy

IMG_W, IMG_H = 640, 360

INSTRUCTION = "你正在驾驶一辆汽车。请根据前视路况图像和车辆状态，选择此刻最安全、最合适的操作。"

# Each option is held for HOLD_STEPS env steps (env step = 0.1s by default -> 0.3s per decision).
# Steering sign in MetaDrive: positive turns left, negative turns right.
HOLD_STEPS = 3
DECISION_DT = 0.1 * HOLD_STEPS

OPTIONS = [
    ("keep_lane", "保持当前车道，维持车速", 0.0, 0.42),
    ("accelerate", "保持当前车道，踩油门加速", 0.0, 0.6),
    ("coast", "保持当前车道，松开油门滑行减速", 0.0, 0.0),
    ("brake", "保持当前车道，踩刹车减速", 0.0, -0.9),
    ("nudge_left", "向左小幅转动方向盘，保持车速（轻微左偏）", 0.28, 0.42),
    ("nudge_right", "向右小幅转动方向盘，保持车速（轻微右偏）", -0.28, 0.42),
    ("change_left", "向左打方向变道到左侧车道", 0.65, 0.42),
    ("change_right", "向右打方向变道到右侧车道", -0.65, 0.42),
]
OPTION_MAP = {
    key: {"desc": desc, "action": [steer, throttle]}
    for key, desc, steer, throttle in OPTIONS
}


def make_env(seed=100, traffic=0.2, with_idm=True, num_scenarios=1, map_config=None, horizon=400,
             crash_done=True, vehicle_config=None, speed_limit=None):
    vcfg = {"image_source": "rgb_camera"}
    if vehicle_config:
        vcfg.update(vehicle_config)
        if vcfg.get("vehicle_model") == "toycar":
            from toy_sim import register_toycar_vehicle
            register_toycar_vehicle()
    cfg = {
        "use_render": False,
        "image_observation": True,
        "vehicle_config": vcfg,
        "sensors": {"rgb_camera": (RGBCamera, IMG_W, IMG_H)},
        "traffic_density": traffic,
        "num_scenarios": num_scenarios,
        "start_seed": seed,
        "log_level": 50,
        "show_interface": False,
        "show_logo": False,
        "show_fps": False,
        "horizon": horizon,
    }
    if map_config is not None:
        cfg["map"] = map_config
    if not crash_done:
        # Long continuous driving: count collisions but keep the episode alive.
        cfg["crash_vehicle_done"] = False
        cfg["crash_object_done"] = False
        cfg["crash_human_done"] = False
    if with_idm:
        cfg["agent_policy"] = IDMPolicy
    env = MetaDriveEnv(cfg)
    if map_config is not None:
        # MetaDrive clips lane lines / sidewalks to a terrain region centered at (0, 0) with side
        # map_region_size (default 2048 -> only +/-1024 m). Long routes extend far beyond that, so
        # road geometry simply disappears after ~1 km. Terrain geometry is already built with the
        # configured size; expand the clipping region for the road construction done in reset().
        n_blocks = int(map_config) if isinstance(map_config, int) else len(str(map_config))
        route_est = max(1, n_blocks) * 70.0
        size = 2048
        while size < route_est * 2.0 + 256.0:
            size *= 2
        # Engine + terrain are created lazily on first reset using the configured 2048 terrain
        # size; initialize the engine first, then expand the clipping region used when the road
        # map is constructed during reset().
        env.lazy_init()
        TerrainProperty.map_region_size = size
    return env


def _angle_wrap(rad):
    return (rad + math.pi) % (2 * math.pi) - math.pi


def lane_geometry(env, pre_dist=20.0):
    """Return (in_curve, approaching_curve) for the ego's current lane.

    Curved/junction lanes are not StraightLane; a straight lane whose next reference lanes
    are curved counts as approaching when less than pre_dist remains.
    """
    from metadrive.component.lane.straight_lane import StraightLane

    v = env.vehicle
    lane = v.lane
    in_curve = not isinstance(lane, StraightLane)
    if in_curve:
        return True, True
    nxt = v.navigation.next_ref_lanes
    if nxt and any(not isinstance(l, StraightLane) for l in nxt):
        long_lat = lane.local_coordinates(v.position)
        if lane.length - long_lat[0] < pre_dist:
            return False, True
    return False, False


def junction_info(env):
    """Return (in_junction, junction_ahead, distance_to_junction_m).

    junction_ahead is True while driving on a straight lane whose next reference
    lane is curved (i.e. an intersection entry); distance is to the end of the
    current straight lane (= junction entry).
    """
    from metadrive.component.lane.straight_lane import StraightLane

    v = env.vehicle
    lane = v.lane
    if not isinstance(lane, StraightLane):
        return True, False, 0.0
    nxt = v.navigation.next_ref_lanes
    ahead = bool(nxt) and any(not isinstance(l, StraightLane) for l in nxt)
    if not ahead:
        return False, False, None
    long_lat = lane.local_coordinates(v.position)
    return False, True, float(lane.length - long_lat[0])


JUNCTION_ZONE_FWD_MIN = -4.0
JUNCTION_ZONE_FWD_MAX = 55.0
JUNCTION_ZONE_LAT = 20.0


def is_junction_conflict(o):
    """Moving cross/oncoming/turning vehicle that is heading across or toward ego's path."""
    moving = abs(o["speed"]) > 0.5 or abs(o["vlat"]) > 0.5
    if not moving:
        return False
    if o["speed"] > 0.8 and abs(o["vlat"]) < 0.6 and o["closing"] < 0.5:
        return False  # normal same-direction flow
    lat, vlat = o["lat"], o["vlat"]
    lateral_toward = abs(vlat) > 0.6 and (lat * vlat < 0.0)
    in_my_path = abs(lat) < 2.4 and o["speed"] < -0.5
    in_my_lane = abs(lat) < 2.2 and o["closing"] > 0.3
    return lateral_toward or in_my_path or in_my_lane


def junction_conflict(objs):
    """Nearest moving cross/turning vehicle inside the junction zone, or None."""
    best = None
    for o in objs:
        if o["fwd"] < JUNCTION_ZONE_FWD_MIN or o["fwd"] > JUNCTION_ZONE_FWD_MAX:
            continue
        if abs(o["lat"]) > JUNCTION_ZONE_LAT:
            continue
        if not is_junction_conflict(o):
            continue
        if best is None or o["fwd"] < best["fwd"]:
            best = o
    return best


HORIZON_S = 4.0
MARGIN_LAT = 0.3
MARGIN_LONG = 0.35


def _rotate_to_ego(vec, heading):
    c, s = math.cos(heading), math.sin(heading)
    fwd = c * vec[0] + s * vec[1]
    lat = -s * vec[0] + c * vec[1]  # positive = left
    return fwd, lat


def obj_dims(obj):
    length = getattr(obj, "top_down_length", None) or getattr(obj, "length", None) or 4.5
    width = getattr(obj, "top_down_width", None) or getattr(obj, "width", None) or 1.8
    return float(length), float(width)


def ego_dims(env):
    v = env.vehicle
    length = getattr(v, "top_down_length", None) or 4.6
    width = getattr(v, "top_down_width", None) or 1.9
    return float(length), float(width)


def scan_objects(env):
    """Ground-truth objects near ego in the ego frame (lat positive = left)."""
    v = env.vehicle
    pos = np.asarray(v.position, dtype=float)
    heading = float(v.heading_theta)
    ego_speed = float(v.speed)
    out = []
    for name, obj in env.engine.get_objects().items():
        if obj is v or not hasattr(obj, "position"):
            continue
        rel = np.asarray(obj.position, dtype=float) - pos
        fwd, lat = _rotate_to_ego(rel, heading)
        if fwd < -18 or fwd > 80 or abs(lat) > 18:
            continue
        raw_vel = getattr(obj, "velocity", None)
        if raw_vel is None:
            vfwd = vlat = 0.0
        else:
            vfwd, vlat = _rotate_to_ego(np.asarray(raw_vel, dtype=float), heading)
        length, width = obj_dims(obj)
        obj_heading = getattr(obj, "heading_theta", None)
        rel_heading = 0.0 if obj_heading is None else float(obj_heading) - heading
        out.append({
            "name": name,
            "type": type(obj).__name__,
            "fwd": float(fwd),
            "lat": float(lat),
            "speed": float(vfwd),
            "vlat": float(vlat),
            "closing": float(ego_speed - vfwd),  # positive = ego closing in
            "length": length,
            "width": width,
            "rel_heading": rel_heading,
            "is_vehicle": "Vehicle" in type(obj).__name__,
        })
    return out


def obj_extents_ego(o):
    """Half extents of the object's oriented box projected on the ego axes."""
    c = abs(math.cos(o["rel_heading"]))
    s = abs(math.sin(o["rel_heading"]))
    return 0.5 * (o["length"] * c + o["width"] * s), 0.5 * (o["length"] * s + o["width"] * c)


def collision_partner(env, st=None, max_gap=4.0):
    """Identify the vehicle that is in contact with ego and attribute the crash.

    Returns None if no other vehicle is close enough. Attribution is geometric/kinematic:
    ego-frame position + relative velocity of the nearest vehicle, classified into
    rear-end by ego / rear-ended by other / side hit by other / stationary hit by other.
    """
    v = env.vehicle
    ego_len, ego_w = ego_dims(env)
    ego_speed = float(getattr(v, "speed", 0.0))
    best, best_gap = None, 1e9
    for o in scan_objects(env):
        if not o["is_vehicle"]:
            continue
        hf, hl = obj_extents_ego(o)
        gf = max(0.0, abs(o["fwd"]) - (ego_len / 2.0 + hf))
        gl = max(0.0, abs(o["lat"]) - (ego_w / 2.0 + hl))
        gap = math.hypot(gf, gl)
        if gap < best_gap:
            best_gap, best = gap, o
    if best is None or best_gap > max_gap:
        return None
    dv_fwd = best["speed"] - ego_speed
    dv_lat = best["vlat"]
    other_speed = math.hypot(best["speed"], best["vlat"])
    if ego_speed < 0.8 and other_speed >= 0.8:
        kind, hit_by_other = "stationary_hit_by_other", True
    elif best["fwd"] < -0.5 and dv_fwd > 0.8:
        kind, hit_by_other = "rear_ended_by_other", True
    elif abs(best["lat"]) > 1.2 and abs(dv_lat) > 0.6 and best["lat"] * dv_lat < 0.0:
        kind, hit_by_other = "side_hit_by_other", True
    elif best["fwd"] > 0.5 and dv_fwd < -0.5:
        kind, hit_by_other = "rear_end_by_ego", False
    else:
        kind, hit_by_other = "other_vehicle_contact", False
    return {
        "kind": kind,
        "hit_by_other": bool(hit_by_other),
        "gap_m": round(float(best_gap), 2),
        "partner_name": best["name"],
        "partner_type": best["type"],
        "partner_fwd_m": round(best["fwd"], 2),
        "partner_lat_m": round(best["lat"], 2),
        "partner_speed_ms": round(other_speed, 2),
        "partner_vfwd_ms": round(best["speed"], 2),
        "partner_vlat_ms": round(best["vlat"], 2),
        "partner_rel_heading_deg": round(math.degrees(best["rel_heading"]), 1),
        "ego_speed_ms": round(ego_speed, 2),
        "dv_fwd_ms": round(dv_fwd, 2),
        "dv_lat_ms": round(dv_lat, 2),
    }


def _time_in_range(a, rate, lo, hi, horizon):
    """Time interval within [0, horizon] where lo <= a + rate * t <= hi, else None."""
    if abs(rate) < 1e-6:
        return (0.0, horizon) if lo <= a <= hi else None
    t_lo = (lo - a) / rate
    t_hi = (hi - a) / rate
    if t_lo > t_hi:
        t_lo, t_hi = t_hi, t_lo
    t0, t1 = max(0.0, t_lo), min(horizon, t_hi)
    return (t0, t1) if t0 <= t1 else None


def predict_collision(o, off, lane_half, ego_len, horizon=HORIZON_S):
    """Earliest time at which ego and object boxes may overlap, or None.

    Works in lane coordinates (lateral positive = right of lane center):
      y_lane = off - lat, drifting at -vlat.
    """
    obj_half_fwd, obj_half_lat = obj_extents_ego(o)
    half_long = ego_len / 2.0 + obj_half_fwd + MARGIN_LONG
    y_lane = off - o["lat"]
    y_rate = -o["vlat"]
    lat_band = lane_half + obj_half_lat + MARGIN_LAT
    tf = _time_in_range(o["fwd"], -o["closing"], -half_long, half_long, horizon)
    if tf is None:
        return None
    tl = _time_in_range(y_lane, y_rate, -lat_band, lat_band, horizon)
    if tl is None:
        return None
    t0 = max(tf[0], tl[0])
    t1 = min(tf[1], tl[1])
    return t0 if t0 <= t1 else None


def observe_surroundings(env, st):
    """Add privileged structured obstacle features to the state dict (teacher-feature stage)."""
    if "lateral_offset_m" not in st or "lane_index" not in st:
        return st
    off = float(st["lateral_offset_m"])
    lane_half = float(st.get("lane_width_m", 3.5)) / 2.0
    lane_width = lane_half * 2.0
    lane_idx = st.get("lane_index", 1)
    lane_num = st.get("lane_num", 3)
    ego_len, _ = ego_dims(env)
    objs = [o for o in scan_objects(env) if o["fwd"] >= -2.0]

    front = None
    for o in objs:
        half_fwd, half_lat = obj_extents_ego(o)
        if abs(off - o["lat"]) > lane_half + half_lat + MARGIN_LAT:
            continue
        gap = o["fwd"] - (ego_len / 2.0 + half_fwd)
        if gap < -1.5:
            continue
        if front is None or gap < front[0]:
            front = (gap, o)
    if front is not None:
        gap, o = front
        closing = max(0.0, o["closing"])
        st["front_gap_m"] = round(gap, 1)
        st["front_speed_kmh"] = round(o["speed"] * 3.6, 1)
        st["front_closing_ms"] = round(closing, 1)
        st["front_ttc_s"] = round(max(gap, 0.0) / closing, 1) if closing > 0.5 else None
    else:
        st["front_gap_m"] = None

    def lane_free(direction):
        if direction < 0 and lane_idx <= 0:
            return None
        if direction > 0 and lane_idx >= lane_num - 1:
            return None
        center = direction * lane_width
        for o in objs:
            _, half_lat = obj_extents_ego(o)
            if abs((off - o["lat"]) - center) > lane_half + half_lat + 0.4:
                continue
            if -12.0 <= o["fwd"] <= 20.0:
                return False
        return True

    st["left_lane_free"] = lane_free(-1)
    st["right_lane_free"] = lane_free(1)

    in_junction, junction_ahead, junction_dist = junction_info(env)
    st["in_junction"] = in_junction
    st["junction_ahead"] = junction_ahead
    st["junction_distance_m"] = round(junction_dist, 1) if junction_dist is not None else None
    jc = junction_conflict(scan_objects(env)) if (in_junction or junction_ahead) else None
    if jc is not None:
        st["junction_conflict_type"] = jc["type"]
        st["junction_conflict_fwd_m"] = round(jc["fwd"], 1)
        st["junction_conflict_lat_m"] = round(jc["lat"], 1)
        st["junction_conflict_speed_ms"] = round(jc["speed"], 1)
    else:
        st["junction_conflict_type"] = None

    preds = []
    for o in objs:
        tc = predict_collision(o, off, lane_half, ego_len)
        if tc is not None:
            preds.append((tc, o))
    if preds:
        preds.sort(key=lambda x: x[0])
        st["pred_t_coll_s"] = round(preds[0][0], 2)
        st["pred_coll_type"] = preds[0][1]["type"]
    else:
        st["pred_t_coll_s"] = None
        st["pred_coll_type"] = None
    return st


def extract_state(env, driver=None):
    v = env.vehicle
    nav = v.navigation
    st = {
        "speed_kmh": round(float(v.speed_km_h), 1),
        "steering": round(float(v.steering), 3),
    }
    if driver is not None:
        st["lane_change_pending"] = driver.change_target_idx is not None
        st["pending_target_lane"] = driver.change_target_idx
    try:
        lane = v.lane
        long_lat = lane.local_coordinates(v.position)
        st["lateral_offset_m"] = round(float(long_lat[1]), 2)
        st["lane_index"] = int(lane.index[-1])
        st["lane_heading_err_deg"] = round(
            math.degrees(_angle_wrap(float(v.heading_theta) - float(lane.heading_theta_at(long_lat[0])))), 1
        )
    except Exception:  # noqa: BLE001
        pass
    try:
        st["lane_num"] = int(nav.get_current_lane_num())
        st["lane_width_m"] = round(float(nav.get_current_lane_width()), 2)
    except Exception:  # noqa: BLE001
        pass
    try:
        st["target_lane_index"] = int(nav.current_lane.index[-1])
    except Exception:  # noqa: BLE001
        pass
    try:
        observe_surroundings(env, st)
    except Exception:  # noqa: BLE001
        pass
    return st


def state_to_text(st):
    parts = [f"当前车速 {st.get('speed_kmh', '?')} km/h"]
    if "lane_index" in st:
        parts.append(f"所在车道 {st['lane_index'] + 1}/{st.get('lane_num', '?')}")
    if "lateral_offset_m" in st:
        parts.append(f"距本车道中心横向偏差 {st['lateral_offset_m']:+.2f} m（正为偏右，负为偏左）")
    if "lane_heading_err_deg" in st:
        parts.append(f"车头相对车道方向偏差 {st['lane_heading_err_deg']:+.1f}°（正为车头偏左，负为偏右）")
    if "target_lane_index" in st and "lane_index" in st:
        diff = st["target_lane_index"] - st["lane_index"]
        if diff == 0:
            parts.append("当前已在导航目标车道")
        else:
            side = "右侧" if diff > 0 else "左侧"
            parts.append(f"导航目标车道在第 {st['target_lane_index'] + 1} 车道（本车道{side}，需变道 {abs(diff)} 条）")
    if st.get("lane_change_pending") and st.get("pending_target_lane") is not None:
        pt = st["pending_target_lane"]
        if pt == st.get("lane_index"):
            parts.append(f"已进入第 {pt + 1} 车道，正在回正车身完成变道")
        elif "lane_index" in st:
            side = "右侧" if pt > st["lane_index"] else "左侧"
            parts.append(f"正在向{side}变道至第 {pt + 1} 车道，尚未完成")
    if "front_gap_m" in st:
        if st.get("front_gap_m") is None:
            parts.append("本车道前方近距无有威胁障碍")
        else:
            txt = f"本车道前方最近障碍距离 {st['front_gap_m']:.1f} m"
            if st.get("front_speed_kmh") is not None:
                txt += f"（障碍速度 {st['front_speed_kmh']:.1f} km/h"
                if st.get("front_closing_ms") is not None:
                    txt += f"，接近速度 {st['front_closing_ms']:.1f} m/s"
                if st.get("front_ttc_s") is not None:
                    txt += f"，预计 {st['front_ttc_s']:.1f} s 后相撞"
                txt += "）"
            parts.append(txt)
    lane_bits = []
    if st.get("left_lane_free") is not None:
        lane_bits.append("左侧车道" + ("空闲" if st["left_lane_free"] else "有车"))
    if st.get("right_lane_free") is not None:
        lane_bits.append("右侧车道" + ("空闲" if st["right_lane_free"] else "有车"))
    if lane_bits:
        parts.append("；".join(lane_bits) + "（有车指该车道前后 12~20 m 内有车）")
    if st.get("pred_t_coll_s") is not None:
        parts.append(f"碰撞预警：预计 {st['pred_t_coll_s']:.1f} s 后可能与{st.get('pred_coll_type', '障碍')}相撞")
    if st.get("in_junction"):
        parts.append("本车当前处于路口范围内")
    elif st.get("junction_ahead"):
        if st.get("junction_distance_m") is not None:
            parts.append(f"前方 {st['junction_distance_m']:.1f} m 处为路口")
        else:
            parts.append("前方为路口")
    if st.get("junction_conflict_type"):
        parts.append(
            f"路口区域内有运动车辆：{st['junction_conflict_type']} 位于前方 {st['junction_conflict_fwd_m']:.1f} m、"
            f"横向 {st['junction_conflict_lat_m']:+.1f} m（正为左），速度 {st['junction_conflict_speed_ms']:.1f} m/s"
        )
    return "；".join(parts) + "。"


def frame_from_obs(obs):
    arr = np.asarray(obs["image"])[..., -1]
    return np.clip(arr * 255.0, 0, 255).astype(np.uint8)
