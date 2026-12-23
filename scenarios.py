"""Scenario registry for the iterative 0-collision loop.

Every stage (expert self-check, data collection, closed-loop eval, final test) refers to
scenarios by name so that seeds/traffic/max_steps stay consistent across scripts.
"""

DEV_SEEDS = list(range(200, 212))
TEST_SEEDS = list(range(300, 320))

SCENARIOS = {
    "dev": {"seeds": DEV_SEEDS, "traffic": 0.3, "max_steps": 300},
    "dev_dense": {"seeds": DEV_SEEDS, "traffic": 0.5, "max_steps": 300},
    "test": {"seeds": TEST_SEEDS, "traffic": 0.3, "max_steps": 300},
    "test_dense": {"seeds": TEST_SEEDS, "traffic": 0.5, "max_steps": 300},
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
