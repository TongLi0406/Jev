"""Deterministic safety shield applied on top of a driving policy's option choice.

The shield only overrides unsafe requests; it never initiates lane changes or new maneuvers.
Rules (same kinodynamics as the expert's collision check):
1. predicted collision within 1.2 s -> brake
2. front in-lane obstacle with gap_eff < 2 m, TTC < 1.4 s or required decel > 2.5 m/s^2 -> brake
3. predicted conflict within 3.2 s while requesting accelerate/change/nudge -> coast/keep
4. lane change requested but adjacent lane not clear or inside a curve -> keep_lane
"""
from md_common import (
    MARGIN_LAT,
    ego_dims,
    lane_geometry,
    obj_extents_ego,
    predict_collision,
    scan_objects,
)

LANE_CHANGE = {"change_left": -1, "change_right": 1}


def _lane_clear(objs, off, direction, lane_idx, lane_num, lane_width, ego_len, speed_ms):
    if direction < 0 and lane_idx <= 0:
        return False
    if direction > 0 and lane_idx >= lane_num - 1:
        return False
    center = direction * lane_width
    for o in objs:
        half_fwd, half_lat = obj_extents_ego(o)
        if abs((off - o["lat"]) - center) >= lane_width / 2.0 + half_lat + 0.4:
            continue
        gap = o["fwd"] - (ego_len / 2.0 + half_fwd)
        if gap >= 0:
            if gap < 10.0 + speed_ms * 1.5 + max(0.0, o["closing"]) * 1.5:
                return False
        elif -gap < 8.0 + max(0.0, -o["closing"]) * 2.0:
            return False
    return True


def apply_shield(env, st, choice):
    """Return (safe_choice, reason). reason is None when the original choice is kept."""
    v = env.vehicle
    speed_ms = float(v.speed)
    off = float(st.get("lateral_offset_m", 0.0))
    lane_idx = st.get("lane_index", 1)
    lane_num = st.get("lane_num", 3)
    lane_width = float(st.get("lane_width_m", 3.5))
    lane_half = lane_width / 2.0
    ego_len, _ = ego_dims(env)
    in_curve, _ = lane_geometry(env, pre_dist=20.0)
    objs = [o for o in scan_objects(env) if o["fwd"] >= -2.0]

    t_coll_min = None
    for o in objs:
        tc = predict_collision(o, off, lane_half, ego_len)
        if tc is not None and (t_coll_min is None or tc < t_coll_min):
            t_coll_min = tc

    front_gap = float("inf")
    front_speed = 0.0
    for o in objs:
        half_fwd, half_lat = obj_extents_ego(o)
        if abs(off - o["lat"]) > lane_half + half_lat + MARGIN_LAT:
            continue
        gap = o["fwd"] - (ego_len / 2.0 + half_fwd)
        if gap < -1.5:
            continue
        if gap < front_gap:
            front_gap, front_speed = gap, o["speed"]
    closing = max(0.0, speed_ms - front_speed) if front_gap < float("inf") else 0.0
    gap_eff = front_gap - closing * 0.3
    a_req = (closing * closing / (2.0 * max(gap_eff, 0.5))) if closing > 0.2 else 0.0
    ttc = (gap_eff / closing) if closing > 0.5 else float("inf")

    if choice == "brake":
        return choice, None
    if t_coll_min is not None and t_coll_min < 1.2:
        return "brake", f"shield: predicted collision in {t_coll_min:.1f}s"
    if gap_eff < 2.0 or ttc < 1.4 or a_req > 2.5:
        return "brake", "shield: front obstacle too close"

    if choice in LANE_CHANGE:
        direction = LANE_CHANGE[choice]
        if in_curve or not _lane_clear(objs, off, direction, lane_idx, lane_num, lane_width, ego_len, speed_ms):
            return "keep_lane", "shield: lane change not clear"
    elif choice == "accelerate":
        if (t_coll_min is not None and t_coll_min < 3.2) or front_gap < 12.0 + speed_ms * 2.0:
            return ("coast" if speed_ms > 1.0 else "keep_lane"), "shield: no safe acceleration"
    elif choice in ("nudge_left", "nudge_right"):
        if abs(off) < 0.4:
            return "keep_lane", "shield: no lateral correction needed"
    return choice, None
