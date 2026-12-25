"""轻量空间决策模型（MLP）的闭环 DAgger 数据采集（系统 Python / MuJoCo）。

    C:\\Python314\\python.exe toycar_space_policy_dagger.py ^
        --weights results/toycar_space/space_policy_mlp.npz --seeds 100-119 ^
        --out data/space_policy_v1/dagger_r1.jsonl

按当前策略在训练场地闭环行驶，每个决策状态用专家标签重标注（不写图像，单场地约 10-15 s）。
采集到的状态包含策略自身偏离专家后遇到的恢复状态，用于下一轮训练克服 covariate shift。
"""
import argparse
import json
import os
import time
from collections import Counter

import numpy as np

from toycar_space_agent import SpaceSession, DOCK_DIST
from toycar_space_choices import OPTION_KEYS
from toycar_space_jev import NumpyMLP

HERE = os.path.dirname(os.path.abspath(__file__))


def parse_seeds(spec):
    out = []
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="results/toycar_space/space_policy_mlp.npz")
    ap.add_argument("--seeds", default="100-119")
    ap.add_argument("--out", default="data/space_policy_v1/dagger_r1.jsonl")
    ap.add_argument("--max-time", type=float, default=80.0)
    ap.add_argument("--beta", type=float, default=0.0,
                    help="以概率 beta 采用专家动作（0=纯当前策略闭环，1=纯专家）")
    ap.add_argument("--seed-offset", type=int, default=0)
    args = ap.parse_args()
    wpath = args.weights if os.path.isabs(args.weights) else os.path.join(HERE, args.weights)
    out_path = args.out if os.path.isabs(args.out) else os.path.join(HERE, args.out)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    mlp = NumpyMLP(wpath)
    rng = np.random.default_rng(args.seed_offset)
    counts = Counter()
    n_rec = 0
    rows = []
    t_all = time.time()
    with open(out_path, "w", encoding="utf-8") as fout:
        for seed in parse_seeds(args.seeds):
            sess = SpaceSession(seed, max_time=args.max_time, guard=True)
            t0 = time.time()
            dec = 0
            while not sess.terminal():
                ds = sess.decision_state()
                if ds["goal_dist"] < DOCK_DIST:
                    sess._dock_to_goal()
                    break
                expert = ds["expert_choice"]
                choice, conf = mlp.predict(ds["rich_x"])
                if args.beta > 0.0 and rng.random() < args.beta:
                    choice = expert
                rec = {
                    "x": [round(float(v), 4) for v in ds["rich_x"]],
                    "label": expert, "label_idx": OPTION_KEYS.index(expert),
                    "seed": int(seed), "t": ds["t"], "goal_dist": ds["goal_dist"],
                    "goal_bearing": ds["goal_bearing_deg"],
                    "policy_choice": choice, "policy_conf": round(float(conf), 4),
                    "agreed": bool(choice == expert),
                    "expert_source": ds["expert_meta"].get("source", ""),
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                counts[expert] += 1
                n_rec += 1
                dec += 1
                sess.apply_choice(choice)
            r = sess.result()
            r["policy"] = "dagger_collect"
            r["records"] = dec
            r["real_s"] = round(time.time() - t0, 1)
            rows.append(r)
            print(f"[dagger] seed{seed:3d} {r['end_reason']:14s} safe={r['safe']} "
                  f"t={r['time_s']:5.1f}s dec={dec:3d} ovr={r['guard_overrides']:2d} "
                  f"rev={r['reverse_steps']} real={r['real_s']:.1f}s", flush=True)
            sess.close()
    meta = {"weights": wpath, "seeds": parse_seeds(args.seeds), "records": n_rec,
            "labels": dict(counts), "beta": args.beta,
            "safe": sum(1 for r in rows if r["safe"]), "n": len(rows),
            "rows": rows, "elapsed_s": round(time.time() - t_all, 1)}
    mpath = os.path.splitext(out_path)[0] + "_stats.json"
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"DAGGER {n_rec} records -> {out_path}; safe {meta['safe']}/{meta['n']}; "
          f"{meta['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
