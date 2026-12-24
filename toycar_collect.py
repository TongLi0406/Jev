"""Collect expert-option-labeled toycar (MuJoCo physical-scale) data in JevAny SFT format.

Runs with the system Python 3.14 (mujoco):
    C:\\Python314\\python.exe toycar_collect.py --out data/toy_sft_v1
Outputs:
    <out>/frames/<id>.png
    <out>/records_{split}.jsonl
    <out>/{split}.jsonl          JevAny choice records (media URI relative to <out>)
    <out>/stats.json
"""
import argparse
import json
import os
import time
from collections import Counter

import toycar_env as T

INSTRUCTION = "你正在驾驶一辆汽车。请根据前视路况图像和车辆状态，选择此刻最安全、最合适的操作。"
OPTION_PAIRS = [(k, T.OPT_DESC[k]) for k in T.OPT_KEYS]
RED = (0.85, 0.13, 0.10, 1)
ORANGE = (0.85, 0.40, 0.08, 1)


def _obs(s, lat, rgba):
    return dict(s=s, lat=lat, half=(0.05, 0.05, 0.05), rgba=rgba)


TRAIN_EPISODES = [
    ("straight", {}),
    ("straight", dict(start_lat=-0.07, start_yaw_off=-0.08)),
    ("straight", dict(start_lat=0.06, start_yaw_off=0.09)),
    ("straight_offset", {}),
    ("straight_offset", dict(start_lat=-0.14, start_yaw_off=-0.10)),
    ("obstacle_stop", dict(obstacles=[_obs(2.2, 0.0, RED)])),
    ("obstacle_stop", dict(obstacles=[_obs(2.6, 0.03, RED)])),
    ("obstacle_stop", dict(obstacles=[_obs(3.0, -0.03, RED)])),
    ("obstacle_stop", dict(start_lat=0.05, obstacles=[_obs(2.4, -0.02, RED)])),
    ("obstacle_stop", dict(start_lat=-0.04, v_cruise=0.20, obstacles=[_obs(2.9, 0.02, RED)])),
    ("obstacle_stop", dict(v_cruise=0.18, obstacles=[_obs(3.4, -0.04, RED)])),
    ("obstacle_pass", {}),
    ("obstacle_pass", dict(name="obstacle_pass_left", pass_lat=0.15,
                           obstacles=[_obs(2.8, -0.22, ORANGE)])),
    ("obstacle_pass", dict(obstacles=[_obs(3.1, 0.20, ORANGE)])),
    ("obstacle_pass", dict(obstacles=[_obs(2.5, 0.24, ORANGE)])),
    ("obstacle_pass", dict(name="obstacle_pass_left", pass_lat=0.15,
                           obstacles=[_obs(3.0, -0.21, ORANGE)])),
    ("obstacle_pass", dict(start_lat=-0.03, obstacles=[_obs(2.8, 0.22, ORANGE)])),
    ("turn90_left", {}),
    ("turn90_left", dict(start_lat=0.04)),
    ("turn90_right", {}),
    ("turn90_right", dict(start_lat=-0.04)),
    ("pan_scan", {}),
]

VAL_EPISODES = [
    ("straight", dict(start_lat=-0.04, start_yaw_off=0.05)),
    ("straight_offset", dict(start_lat=-0.13, start_yaw_off=-0.09)),
    ("obstacle_stop", dict(obstacles=[_obs(2.5, 0.0, RED)])),
    ("obstacle_stop", dict(obstacles=[_obs(3.2, 0.02, RED)])),
    ("obstacle_pass", dict(obstacles=[_obs(3.0, 0.20, ORANGE)])),
    ("obstacle_pass", dict(name="obstacle_pass_left", pass_lat=0.15,
                           obstacles=[_obs(2.9, -0.20, ORANGE)])),
    ("turn90_left", dict(start_lat=0.04)),
    ("turn90_right", dict(start_lat=-0.04)),
]


def register_variant(key, base, over):
    sc = dict(T.SCENES[base]())
    for k, v in over.items():
        if k == "obstacles":
            sc["obstacles"] = [dict(o) for o in v]
        else:
            sc[k] = v
    sc["name"] = key
    T.SCENES[key] = lambda sc=sc: dict(sc)


def jevany_record(frame_rel, state_text, label):
    return {
        "state": INSTRUCTION + "\n车辆状态：" + state_text,
        "media": [{"type": "image", "uri": frame_rel}],
        "questions": {
            "action": {
                "type": "choice",
                "instructions": "此刻最合适的操作是？",
                "criteria": {k: d for k, d in OPTION_PAIRS},
                "label": label,
            }
        },
    }


def collect_one(out_dir, split, ep_idx, base, over, frames_dir):
    key = f"{base}__{split}{ep_idx:02d}"
    register_variant(key, base, over)
    env = T.ToycarEnv(key, render=True)
    drv = T.ToyOptionDriver(env)
    sc = env.scene
    st = env.state()
    front = env.obstacle_front()
    info = {"obstacle_gap_m": None if front is None else front["gap_m"],
            "obstacle_fwd_m": None if front is None else front["fwd_m"],
            "obstacle_lat_m": None if front is None else front["lat_right_m"],
            "out_of_road": False, "reached_goal": False,
            "collision": False, "peak_current_A": 0.0, "servo_force_Nm": 0.0}
    records, jev_recs = [], []
    decisions = 0
    stopped_for = 0.0
    end_reason = "timeout"
    pan = float(sc.get("pan_speed", 0.0))
    while decisions < 700:
        text = T.toy_state_text(st, info)
        choice = T.expert_choose_option(env, st, info)
        sid = f"{split}_e{ep_idx:02d}_{base}_d{decisions:04d}"
        fpath = os.path.join(frames_dir, sid + ".png")
        T.write_png(fpath, env.render())
        rec = {
            "id": sid, "split": split, "episode": ep_idx, "scene": base, "decision": decisions,
            "t": st["t"], "frame": f"frames/{sid}.png", "state": st,
            "state_text": text, "label": choice, "gap": info.get("obstacle_gap_m"),
        }
        records.append(rec)
        jev_recs.append(jevany_record(rec["frame"], text, choice))
        decisions += 1
        st, info = drv.run_option(st, choice, pan=pan, steps=3)
        if info.get("collision"):
            end_reason = "collision"
            break
        if info.get("out_of_road"):
            end_reason = "out_of_road"
            break
        if info.get("reached_goal"):
            end_reason = "arrive_dest"
            break
        gap = info.get("obstacle_gap_m")
        if sc["oracle"] == "stop_for_obstacle" and st["v"] <= 0.02 and gap is not None:
            stopped_for += 0.3
            if stopped_for >= 1.2:
                end_reason = "stopped_before_obstacle" if gap <= 0.60 else "stalled_far"
                break
        else:
            stopped_for = 0.0
        if st["t"] >= float(sc["max_time"]):
            break
    env.close()
    outcome = {
        "split": split, "episode": ep_idx, "scene": base, "decisions": decisions,
        "end_reason": end_reason, "safe": end_reason in ("arrive_dest", "stopped_before_obstacle"),
    }
    return records, jev_recs, outcome


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/toy_sft_v1")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    frames_dir = os.path.join(args.out, "frames")
    os.makedirs(frames_dir, exist_ok=True)
    t0 = time.time()
    stats = {}
    for split, episodes in (("val", VAL_EPISODES), ("train", TRAIN_EPISODES)):
        records, jev_recs, outcomes = [], [], []
        for i, (base, over) in enumerate(episodes):
            r, j, oc = collect_one(args.out, split, i, base, over, frames_dir)
            records.extend(r); jev_recs.extend(j); outcomes.append(oc)
            print(f"[{split}] ep{i:02d} {base:18s} decisions={oc['decisions']:3d} end={oc['end_reason']} "
                  f"labels={dict(Counter(x['label'] for x in r))}", flush=True)
        with open(os.path.join(args.out, f"records_{split}.jsonl"), "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        with open(os.path.join(args.out, f"{split}.jsonl"), "w", encoding="utf-8") as f:
            for r in jev_recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        stats[split] = {
            "n": len(records),
            "labels": dict(Counter(r["label"] for r in records)),
            "outcomes": outcomes,
        }
        print(f"[{split}] total={len(records)} labels={stats[split]['labels']}", flush=True)
    stats["elapsed_s"] = round(time.time() - t0, 1)
    # class-balanced training file (resample with replacement, same idea as make_balanced.py)
    import random
    rng = random.Random(0)
    caps = {"keep_lane": 360, "accelerate": 360, "coast": 260, "nudge_left": 320,
            "nudge_right": 320, "brake": 300}
    with open(os.path.join(args.out, "records_train.jsonl"), encoding="utf-8") as f:
        train_records = [json.loads(l) for l in f if l.strip()]
    groups = {}
    for r in train_records:
        groups.setdefault(r["label"], []).append(r)
    balanced = []
    for lab, cap in caps.items():
        pool = groups.get(lab, [])
        if not pool:
            continue
        chosen = rng.sample(pool, cap) if len(pool) >= cap else [rng.choice(pool) for _ in range(cap)]
        balanced.extend(chosen)
    rng.shuffle(balanced)
    with open(os.path.join(args.out, "train_bal.jsonl"), "w", encoding="utf-8") as f:
        for r in balanced:
            f.write(json.dumps(jevany_record(r["frame"], r["state_text"], r["label"]), ensure_ascii=False) + "\n")
    stats["train_bal_n"] = len(balanced)
    stats["train_bal_labels"] = dict(Counter(r["label"] for r in balanced))
    with open(os.path.join(args.out, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print("DONE", json.dumps(stats, ensure_ascii=False)[:1200])


if __name__ == "__main__":
    main()
