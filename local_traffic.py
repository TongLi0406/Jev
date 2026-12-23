"""Local rolling traffic for long routes.

MetaDrive's built-in traffic manager pre-creates vehicles for every map block at reset. On a
15 km / 250-block route that means hundreds of simultaneously simulated vehicles, which makes
each env step ~5-15x slower. This helper clears those vehicles and maintains a small window of
IDM vehicles around ego (spawning ahead, despawning behind), keeping the per-step cost close to
a short scenario while still providing local traffic to react to.
"""
import math

import numpy as np
from metadrive.policy.idm_policy import IDMPolicy


class LocalTraffic:
    def __init__(self, env, target=15, ahead_min=40.0, ahead_max=230.0, behind_keep=70.0, max_ahead=320.0):
        self.env = env
        self.tm = env.engine.managers["traffic_manager"]
        self.target = int(target)
        self.ahead_min = ahead_min
        self.ahead_max = ahead_max
        self.behind_keep = behind_keep
        self.max_ahead = max_ahead
        seed = getattr(env.engine, "global_seed", env.engine.global_config.get("start_seed", 0))
        self.rng = np.random.RandomState(1234 + int(seed))
        # Explicit destination avoids MetaDrive's auto_assign_task mutating cached socket lists
        # (ValueError: list.remove(x) not in list) when many traffic vehicles are spawned.
        self.dest = None
        try:
            socks = env.current_map.blocks[-1].get_socket_list()
            self.dest = socks[0].positive_road.end_node
        except Exception:  # noqa: BLE001
            self.dest = None
        # drop the pre-created global traffic population and stop block-trigger spawning
        self.tm.block_triggered_vehicles = []
        for name, obj in list(env.engine.get_objects().items()):
            if obj is env.vehicle:
                continue
            if "Vehicle" in type(obj).__name__:
                self.tm.clear_objects([name])
        self.tm._traffic_vehicles = []
        self._fill()

    def _active(self):
        return [v for v in self.tm._traffic_vehicles if getattr(v, "on_lane", False)]

    def _spawn_on(self, lane, longitude):
        vtype = self.tm.random_vehicle_type()
        cfg = {"spawn_lane_index": lane.index, "spawn_longitude": float(longitude)}
        if self.dest is not None:
            cfg["destination"] = self.dest
        cfg.update(self.env.engine.global_config["traffic_vehicle_config"])
        v = self.tm.spawn_object(vtype, vehicle_config=cfg)
        self.tm.add_policy(v.id, IDMPolicy, v, self.tm.generate_seed())
        self.tm._traffic_vehicles.append(v)
        return v

    def _try_spawn_candidates(self, slots):
        v = self.env.vehicle
        nav = v.navigation
        cur_lanes = list(nav.current_ref_lanes)
        nxt_lanes = list(nav.next_ref_lanes) if nav.next_ref_lanes is not None else []
        cur_lane = nav.current_lane
        ego_long = float(cur_lane.local_coordinates(v.position)[0])
        cands = []
        for lane in cur_lanes:
            lo = ego_long + self.ahead_min
            hi = min(lane.length - 6.0, ego_long + self.ahead_max)
            if hi > lo:
                cands.append((lane, lo, hi))
        for lane in nxt_lanes:
            hi = min(lane.length - 6.0, self.ahead_max)
            if hi > 5.0:
                cands.append((lane, 8.0, hi))
        self.rng.shuffle(cands)
        active = self._active()
        positions = [np.asarray(o.position, dtype=float) for o in active]
        spawned = 0
        for lane, lo, hi in cands:
            if spawned >= slots:
                break
            for _ in range(2):
                lon = float(self.rng.uniform(lo, hi))
                try:
                    pos = np.asarray(lane.position(lon, 0.0), dtype=float)
                except Exception:  # noqa: BLE001
                    continue
                if any(np.linalg.norm(pos - p) < 20.0 for p in positions):
                    continue
                try:
                    self._spawn_on(lane, lon)
                except Exception:  # noqa: BLE001
                    continue
                positions.append(pos)
                spawned += 1
                break
        return spawned

    def _fill(self):
        active = self._active()
        missing = self.target - len(active)
        while missing > 0:
            got = self._try_spawn_candidates(min(missing, 4))
            if got == 0:
                break
            missing -= got

    def step(self):
        v = self.env.vehicle
        pos = np.asarray(v.position, dtype=float)
        heading = float(v.heading_theta)
        c, s = math.cos(heading), math.sin(heading)
        for tv in list(self.tm._traffic_vehicles):
            rel = np.asarray(tv.position, dtype=float) - pos
            fwd = c * rel[0] + s * rel[1]
            if (not getattr(tv, "on_lane", False)) or fwd < -self.behind_keep or fwd > self.max_ahead:
                try:
                    self.tm.clear_objects([tv.id])
                except Exception:  # noqa: BLE001
                    pass
                if tv in self.tm._traffic_vehicles:
                    self.tm._traffic_vehicles.remove(tv)
        self._fill()
