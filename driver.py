"""Low-level lane-following driver executing a discrete option; contains no collision avoidance.

- Steering follows the routing target lane with IDMPolicy heading/lateral PIDs (handles road
  transitions and junctions). change_left/change_right start a persistent lane change that
  keeps steering toward the adjacent lane until the vehicle reaches it (or a timeout), so the
  option means a real lane change rather than a 0.3 s nudge.
- Throttle follows the option's speed intent, capped by a road-geometry speed envelope:
  straight roads 8.5 m/s (~30 km/h), curves/junctions 4.5 m/s, and slowing before a curved
  segment ahead. No braking for traffic here: that is the policy's decision.
"""
import math

import numpy as np
from metadrive.policy.idm_policy import IDMPolicy
from metadrive.utils.math import wrap_to_pi

from md_common import HOLD_STEPS, lane_geometry

# lateral target bias in lane coordinates (positive = right of lane center)
TARGET_BIAS = {
    "keep_lane": 0.0,
    "accelerate": 0.0,
    "coast": 0.0,
    "brake": 0.0,
    "nudge_left": -0.7,
    "nudge_right": 0.7,
    "change_left": 0.0,
    "change_right": 0.0,
}
LANE_CHANGE_DELTA = {"change_left": -1, "change_right": 1}
SPEED_DELTA = {
    "keep_lane": 0.0,
    "accelerate": 2.0,
    "coast": 0.0,
    "brake": 0.0,
    "nudge_left": 0.0,
    "nudge_right": 0.0,
    "change_left": 0.0,
    "change_right": 0.0,
}
MAX_CRUISE_SPEED = 8.5  # ~30 km/h
CURVE_SPEED = 4.5  # ~16 km/h in junctions / curved lanes
PRE_CURVE_DIST = 32.0  # start slowing this far before a curved segment (cautious junction approach)
MIN_CREEP_SPEED = 2.0  # nudge options need some speed to steer when stopped
CHANGE_TIMEOUT_STEPS = 60
CHANGE_MAX_LAT_SPEED = 1.3  # m/s lateral approach speed during a lane change
CHANGE_SETTLE_LAT = 0.35  # lane change completes when within this of the target lane center


class LaneDriver:
    def __init__(self, env, max_cruise=None):
        self.env = env
        self.max_cruise = float(max_cruise) if max_cruise else MAX_CRUISE_SPEED
        self.policy = IDMPolicy(env.vehicle, 42)
        self.change_target_idx = None
        self.change_age = 0

    def _base_target_lane(self):
        self.policy.move_to_next_road()
        return self.policy.routing_target_lane

    @staticmethod
    def _lane_by_index(ref_lanes, idx):
        for lane in ref_lanes:
            if int(lane.index[-1]) == int(idx):
                return lane
        return None

    def _pending_lane(self):
        if self.change_target_idx is None:
            return None
        self.change_age += 1
        v = self.env.vehicle
        ref = list(v.navigation.current_ref_lanes)
        lane = self._lane_by_index(ref, self.change_target_idx)
        if lane is None or self.change_age > CHANGE_TIMEOUT_STEPS:
            self.change_target_idx = None
            return None
        _, lat = lane.local_coordinates(v.position)
        if abs(lat) < CHANGE_SETTLE_LAT:
            self.change_target_idx = None
            return None
        return lane

    def steering(self, choice):
        v = self.env.vehicle
        base = self._base_target_lane()
        if lane_geometry(self.env, pre_dist=0.0)[0] and getattr(v, "lane", None) is not None:
            # Inside a junction/curve follow the lane the vehicle is actually on, so a lane
            # change (or drift) there still tracks a valid curve instead of the stale route lane.
            base = v.lane
        in_curve, near_curve = lane_geometry(self.env, pre_dist=25.0)
        delta = LANE_CHANGE_DELTA.get(choice, 0)
        if delta and not (in_curve or near_curve):
            self.change_target_idx = int(base.index[-1]) + delta
            self.change_age = 0
        elif delta:
            # No lane changes inside/near curves or junctions (traffic rule + keeps the car on
            # the curved lane); ignore the request instead of initiating an unsafe maneuver.
            self.change_target_idx = None
        if self.change_target_idx is not None and (in_curve or near_curve):
            # Abort an unfinished lane change when entering a curve rather than steering toward
            # a stale straight-lane target while the road bends.
            self.change_target_idx = None
        pending = self._pending_lane()
        if pending is not None:
            # Gentle lane change: aim for a bounded lateral approach speed toward the target
            # lane center instead of a full lateral-offset step response.
            long, lat = pending.local_coordinates(v.position)
            lane_heading = pending.heading_theta_at(min(long + 1.0, pending.length))
            speed = max(float(v.speed), 2.0)
            v_lat = float(np.clip(-0.7 * lat, -CHANGE_MAX_LAT_SPEED, CHANGE_MAX_LAT_SPEED))
            desired_herr = -math.asin(max(-0.5, min(0.5, v_lat / speed)))
            heading_ref = lane_heading + desired_herr
            steer = self.policy.heading_pid.get_result(-wrap_to_pi(heading_ref - v.heading_theta))
            steer += 0.15 * lat
            return float(np.clip(steer, -1.0, 1.0))
        target_lane = base
        long, lat = target_lane.local_coordinates(v.position)
        lane_heading = target_lane.heading_theta_at(min(long + 1.0, target_lane.length))
        steer = self.policy.heading_pid.get_result(-wrap_to_pi(lane_heading - v.heading_theta))
        steer += self.policy.lateral_pid.get_result(-(lat - TARGET_BIAS[choice]))
        return float(np.clip(steer, -1.0, 1.0))

    def _speed_limit(self):
        in_curve, near_curve = lane_geometry(self.env, pre_dist=PRE_CURVE_DIST)
        if in_curve or near_curve:
            return min(CURVE_SPEED, self.max_cruise)
        return self.max_cruise

    def step_option(self, choice, steps=HOLD_STEPS):
        v0 = float(self.env.vehicle.speed)
        limit = self._speed_limit()
        target = v0 + SPEED_DELTA.get(choice, 0.0)
        if choice in ("nudge_left", "nudge_right"):
            target = max(target, MIN_CREEP_SPEED)
        elif self.change_target_idx is not None:
            # A pending lane change must be executable from standstill too (creep while steering).
            target = max(target, MIN_CREEP_SPEED)
        target = min(target, limit)
        obs = info = None
        terminated = truncated = False
        for _ in range(steps):
            v = float(self.env.vehicle.speed)
            if choice == "coast":
                throttle = 0.0
            elif choice == "brake":
                throttle = -0.9
            else:
                throttle = float(np.clip(0.5 * (target - v), -0.6, 0.8))
                if v > limit + 0.8:
                    throttle = min(throttle, -0.5)
            steer = self.steering(choice)
            obs, reward, terminated, truncated, info = self.env.step([steer, throttle])
            if terminated or truncated:
                break
        return obs, terminated, truncated, info
