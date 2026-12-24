"""Scenario registry for the iterative 0-collision loop.

Every stage (expert self-check, data collection, closed-loop eval, final test) refers to
scenarios by name so that seeds/traffic/max_steps stay consistent across scripts.

MetaDrive block IDs used here: S straight, C curve, X intersection, T T-junction,
O roundabout. A string of block IDs is a continuous road sequence.
"""

DEV_SEEDS = list(range(200, 212))
TEST_SEEDS = list(range(300, 320))

# ---------------------------------------------------------------------------
# Approximate "Anting corridor" route (TOPOLOGY APPROXIMATION, not GIS data).
# Based on the main road structure around Anting / Jiading (Shanghai):
#   Moyu Rd -> Changji Rd junction -> Cao'an Hwy (G312) long straight ->
#   Moyu South Rd curve -> Boyuan Rd T-junction -> roundabout -> Xinyuan Rd cross.
# Even-length cycle repeated to form a long continuous drive.
ANTING_BASE = "SSSSSSSSCSSSSSXSSSTSSSSSS"
# Long corridor: straight cruising blocks with sparse junctions.
# 248 blocks -> ~14.9 km route; at the ~4 m/s average closed-loop speed this lasts ~1 hour.
# (Generation cost grows sharply with dense complex blocks: 248 blocks ~ 27 s; >300 blocks or
#  many T/O/roundabout blocks can take minutes, so keep the long corridor mostly straight.)
ANTING_LONG = ("SSSSSSSSSSSSSSSSSSSSSSSSSSSSSSX" * 8)

LONG_1H_STEPS = 36000  # 3600 s sim at 0.1 s per env step
LONG_HORIZON = 100000

# Real OSM Anting loop (data/osm/anting_route_loop.json, 18.68 km, 47 detected turns),
# first 1.6 km converted by osm_to_blocks.py: 5 real turns -> 5 Curve blocks, 26 blocks total.
# Synthetic PG blocks approximating the real turn order/spacing, NOT exact GIS geometry.
OSM_ANTING_SMOKE = "SSSSCSSSSSSSSCSSCSCSSCSSSS"
# Real OSM Anting loop prefix 7.2 km (osm_to_blocks.py --prefix-m 7200 --min-spacing-m 1300):
# 4 real turns at ~1.35/3.62/5.22/6.89 km -> 121 blocks, ~7.55 km. Longer real snippets with more
# turns made MetaDrive's big-map generator stall, so the 1 h real-turn scenario uses this validated
# 7.55 km segment with a reduced cruise speed (2.15 m/s) to fill a full 3600 s episode.
OSM_ANTING_LONG = (
    "SSSSSSSSSSSSSSSSSSSSSSCSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSCSSSSSSSSSSSSSSSSSSSSSSSSS"
    "SCSSSSSSSSSSSSSSSSSSSSSSSSSSSCSSSSS"
)

SCENARIOS = {
    "dev": {"seeds": DEV_SEEDS, "traffic": 0.3, "max_steps": 300},
    "dev_dense": {"seeds": DEV_SEEDS, "traffic": 0.5, "max_steps": 300},
    "test": {"seeds": TEST_SEEDS, "traffic": 0.3, "max_steps": 300},
    "test_dense": {"seeds": TEST_SEEDS, "traffic": 0.5, "max_steps": 300},
    # Long continuous driving (single episode, collisions are counted but do not end the episode)
    "anting_smoke": {"seeds": [400, 401], "traffic": 0.3, "max_steps": 300, "map": ANTING_BASE},
    # Real OSM-derived turns smoke: ~1.9 km, 5 curve blocks.
    "anting_osm_smoke": {
        "seeds": [400], "traffic": 0.3, "max_steps": 1800, "map": OSM_ANTING_SMOKE,
        "horizon": LONG_HORIZON, "continuous": True, "local_traffic": True, "speed_limit": 4.3,
    },
    # speed_limit 4.3 m/s (~15.5 km/h) keeps the 14.9 km corridor near ~1 hour driving time.
    "anting_1h": {
        "seeds": [400], "traffic": 0.3, "max_steps": LONG_1H_STEPS,
        "map": ANTING_LONG, "horizon": LONG_HORIZON, "continuous": True, "local_traffic": True,
        "speed_limit": 4.3,
    },
    # Short targeted curve test replicating the OSM 3rd turn (block #87, ~63 deg right curve).
    "osm_curve_short": {
        "seeds": [400], "traffic": 0.3, "max_steps": 3000, "map": "SSSSSSSSSSCCSSSSSSSSSS",
        "horizon": LONG_HORIZON, "continuous": True, "local_traffic": True, "speed_limit": 2.15,
    },
    # Real OSM-derived Anting segment with 4 real turns (~7.55 km); lower speed (2.15 m/s) so the
    # continuous episode spans ~1 hour.
    "anting_osm_1h": {
        "seeds": [400], "traffic": 0.3, "max_steps": LONG_1H_STEPS,
        "map": OSM_ANTING_LONG, "horizon": LONG_HORIZON, "continuous": True, "local_traffic": True,
        "speed_limit": 2.15,
    },
    "anting_1h_dense": {
        "seeds": [400], "traffic": 0.5, "max_steps": LONG_1H_STEPS,
        "map": ANTING_LONG, "horizon": LONG_HORIZON, "continuous": True, "local_traffic": True,
        "speed_limit": 4.3,
    },
}


def resolve(name, seeds=None, traffic=None, max_steps=None):
    cfg = dict(SCENARIOS[name])
    if seeds:
        cfg["seeds"] = [int(s) for s in str(seeds).split(",") if str(s).strip()]
    if traffic is not None:
        cfg["traffic"] = float(traffic)
    if max_steps is not None:
        cfg["max_steps"] = int(max_steps)
    cfg["name"] = name
    return cfg
