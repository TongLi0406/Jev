"""Rule-based privileged expert (teacher/oracle) choosing among the discrete Jev options.

Uses simulator ground-truth object states only for labeling; never an input to Jev.
Collision checking is predictive: object boxes (oriented bounding box projected on the ego
axes) are propagated with constant relative velocity in the ego frame, so adjacent-lane
cut-ins, crossing traffic and oncoming turns are caught before they enter the ego corridor.
"""
from md_common import (
    MARGIN_LAT,
    OPTION_MAP,
    ego_dims,
    extract_state,
    junction_conflict,
    junction_info,
    lane_geometry,
    obj_extents_ego,
    predict_collision,
    scan_objects,
)

# Backwards-compatible name used by evaluation/diagnostic scripts.
percieve = scan_objects


def _lane_change_clear(objs, off, direction, lane_idx, lane_num, lane_width, ego_len, speed_ms, can_change):
    """Check whether the adjacent lane in `direction` (-1 left, +1 right) has room to enter."""
    if not can_change:
        return False
    if direction < 0 and lane_idx <= 0:
        return False
    if direction > 0 and lane_idx >= lane_num - 1:
        return False
    target_center = direction * lane_width  # y_lane coords (right positive)
    for o in objs:
        obj_half_fwd, obj_half_lat = obj_extents_ego(o)
        y = off - o["lat"]
        if abs(y - target_center) >= lane_width / 2.0 + obj_half_lat + 0.4:
            continue
        gap = o["fwd"] - (ego_len / 2.0 + obj_half_fwd)
        if gap >= 0:
            if gap < 10.0 + speed_ms * 1.5 + max(0.0, o["closing"]) * 1.5:
                return False
        else:
            if -gap < 8.0 + max(0.0, -o["closing"]) * 2.0:
                return False
    return True


def expert_choose(env, state=None):
    v = env.vehicle
    st = state or extract_state(env)
    speed_ms = float(v.speed)
    off = float(st.get("lateral_offset_m", 0.0))
    herr = float(st.get("lane_heading_err_deg", 0.0))
    lane_idx = st.get("lane_index", 1)
    lane_num = st.get("lane_num", 3)
    target_idx = st.get("target_lane_index", lane_idx)
    lane_width = float(st.get("lane_width_m", 3.5))
    lane_half = lane_width / 2.0
    ego_len, _ = ego_dims(env)
    in_curve, near_curve = lane_geometry(env, pre_dist=30.0)
    in_junction, junction_ahead, junction_dist = junction_info(env)
    changing = bool(st.get("lane_change_pending", False))
    objs = [o for o in scan_objects(env) if o["fwd"] >= -2.0]
    jc = junction_conflict(objs) if (in_junction or junction_ahead) else None

    # 1) Predictive collision check against every nearby object.
    conflicts = []
    for o in objs:
        t_coll = predict_collision(o, off, lane_half, ego_len)
        if t_coll is not None:
            obj_half_fwd, _ = obj_extents_ego(o)
            gap = o["fwd"] - (ego_len / 2.0 + obj_half_fwd)
            conflicts.append((t_coll, gap, o))
    conflicts.sort(key=lambda x: x[0])
    t_coll_min = conflicts[0][0] if conflicts else None
    conflict_obj = conflicts[0][2] if conflicts else None

    # 2) Nearest object currently occupying the ego lane corridor.
    front = None
    for o in objs:
        obj_half_fwd, obj_half_lat = obj_extents_ego(o)
        y_lane = off - o["lat"]
        if abs(y_lane) > lane_half + obj_half_lat + MARGIN_LAT:
            continue
        gap = o["fwd"] - (ego_len / 2.0 + obj_half_fwd)
        if gap < -1.5:
            continue
        if front is None or gap < front[0]:
            front = (gap, o)
    front_gap = front[0] if front else float("inf")
    front_speed = front[1]["speed"] if front else 0.0
    closing = max(0.0, speed_ms - front_speed)
    gap_eff = front_gap - closing * 0.3
    a_req = (closing * closing / (2.0 * max(gap_eff, 0.5))) if closing > 0.2 else 0.0
    front_ttc = (gap_eff / closing) if closing > 0.5 else float("inf")

    can_change = (not changing) and (not in_curve)
    can_left = _lane_change_clear(objs, off, -1, lane_idx, lane_num, lane_width, ego_len, speed_ms, can_change)
    can_right = _lane_change_clear(objs, off, 1, lane_idx, lane_num, lane_width, ego_len, speed_ms, can_change)

    def pick_change():
        if target_idx < lane_idx and can_left:
            return "change_left"
        if target_idx > lane_idx and can_right:
            return "change_right"
        if can_left and not can_right:
            return "change_left"
        if can_right and not can_left:
            return "change_right"
        return "change_left" if target_idx < lane_idx else "change_right"

    # 3) Decision tree.
    reason = ""
    if t_coll_min is not None and t_coll_min < 1.2:
        if speed_ms < 3.0 and front is not None and front_speed < 1.0 and (can_left or can_right):
            choice = pick_change()
            reason = "低速遇静止障碍，变道绕行"
        else:
            choice = "brake"
            reason = f"预测 {t_coll_min:.1f}s 内发生碰撞，制动"
    elif gap_eff < 2.0 or front_ttc < 1.4 or a_req > 2.5:
        if speed_ms < 3.0 and front is not None and front_speed < 1.0 and (can_left or can_right):
            choice = pick_change()
            reason = "低速遇静止障碍，变道绕行"
        else:
            choice = "brake"
            reason = "前车过近或快速接近，需要制动"
    elif front is not None and front_speed < 3.0 and front_gap < 8.0 + speed_ms * 2.0 and (can_left or can_right):
        choice = pick_change()
        reason = "前方慢车，提前变道绕行"
    elif ((not in_curve) and junction_ahead and junction_dist is not None and junction_dist <= 32.0
          and jc is not None and lane_idx == 0 and not changing and abs(off) < 0.45):
        # Leftmost lane borders oncoming/turning traffic cutting the corner: keep right inside
        # the lane while approaching the junction (defensive keep-right, no lane change needed).
        choice = "nudge_right"
        reason = "路口对向/转弯车辆靠近左侧车道，向本车道右侧靠拢避让"
    elif front_gap < 4.0 + speed_ms * 0.6 or a_req > 1.0 or front_ttc < 3.5:
        choice = "coast"
        reason = "前车距离偏近，松油门滑行"
    elif t_coll_min is not None and t_coll_min < 3.2:
        choice = "coast"
        reason = f"预测 {t_coll_min:.1f}s 后有冲突，提前松油门观察"
    elif not changing and abs(off) > 0.8:
        # lateral_offset_m positive = vehicle is to the RIGHT of lane center.
        choice = "nudge_left" if off > 0 else "nudge_right"
        reason = "横向偏离车道中心，向中心小幅纠正"
    elif not changing and abs(herr) > 7.0:
        # heading error positive = nose LEFT.
        choice = "nudge_right" if herr > 0 else "nudge_left"
        reason = "车头偏斜，小幅回正"
    elif (not changing and not near_curve and target_idx != lane_idx and speed_ms > 5.0
          and ((target_idx < lane_idx and can_left) or (target_idx > lane_idx and can_right))):
        choice = "change_left" if target_idx < lane_idx else "change_right"
        reason = "需要向导航目标车道变道"
    elif front_gap > 12.0 + speed_ms * 2.0 and speed_ms < 7.0:
        choice = "accelerate"
        reason = "前方通畅，适当加速"
    else:
        choice = "keep_lane"
        reason = "保持车道巡航"

    diag = {
        "front_gap": None if front_gap == float("inf") else round(front_gap, 1),
        "front_speed": round(front_speed, 1),
        "closing": round(closing, 1),
        "t_coll": None if t_coll_min is None else round(t_coll_min, 2),
        "conflict_type": None if conflict_obj is None else conflict_obj["type"],
        "a_req": round(a_req, 2),
        "can_left": can_left,
        "can_right": can_right,
        "in_curve": in_curve,
        "near_curve": near_curve,
        "junction_conflict": None if jc is None else jc["type"],
        "action": OPTION_MAP[choice]["action"],
        "reason": reason,
    }
    return choice, diag
