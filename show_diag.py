import json
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "out/crash_diag/diag_s201.json"
n = int(sys.argv[2]) if len(sys.argv) > 2 else 14
log = json.load(open(path, encoding="utf-8"))
for r in log[-n:]:
    top = sorted(r["probs"].items(), key=lambda kv: -kv[1])[:3]
    d = r["expert_diag"]
    print(
        f"t={r['step']} spd={r['speed_kmh']} lane={r['lane']} off={r['off']} herr={r['herr']} -> {r['choice']} "
        f"{[(k, round(v, 2)) for k, v in top]} | exp={r['expert_choice']} front={d['front_gap']} fspd={d['front_speed']} "
        f"close={d['closing']} L={d['left_gap']} R={d['right_gap']} canL={d['can_left']} canR={d['can_right']} | {d['reason']}"
    )
    print("   near:", r["near"][:3])
