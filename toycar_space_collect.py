"""无车道空间第三阶段（系统 Python）：采集 Jev 高层方向选项专家数据 + 专家高层基线评测。

    C:\\Python314\\python.exe toycar_space_collect.py --collect --train-seeds 100-121 --val-seeds 200-205
    C:\\Python314\\python.exe toycar_space_collect.py --eval-expert --eval-seeds 0-19

数据格式与玩具车 JevAny SFT 完全一致：state（任务+车速+目标方位+8 扇区 360° 深度记忆+近障碍+
记忆路径引导+7 个候选方向在记忆地图上的净空/导航势能/目标缩短评估）、
media（前视 RGB 图像 frames/xxx.png，160×120 4:3，对齐实车 Orbbec Astra Mini S）、
questions.action.criteria（7 个方向选项）、label。
专家标签来自第二阶段连续记忆导航规划器（follow_nav / plan_memory）的转向分箱。
"""
import argparse
import json
import os
import random
import statistics
import time
from collections import Counter

from toycar_space_agent import SpaceSession, DOCK_DIST
from toycar_space_choices import OPTION_PAIRS, OPTION_KEYS
from toycar_env import write_png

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


def make_record(state_text, frame_uri, label):
    return {
        "state": state_text,
        "media": [{"type": "image", "uri": frame_uri}],
        "questions": {
            "action": {
                "type": "choice",
                "instructions": "此刻最合适的行驶方向是？",
                "criteria": dict(OPTION_PAIRS),
                "label": label,
            }
        },
    }


def collect_split(out_dir, split, seeds, max_time, guard=True):
    frames_dir = os.path.join(out_dir, "frames")
    os.makedirs(frames_dir, exist_ok=True)
    jsonl_path = os.path.join(out_dir, f"{split}.jsonl")
    counts = Counter()
    records = 0
    rows = []
    t_all = time.time()
    with open(jsonl_path, "w", encoding="utf-8") as fout:
        for seed in seeds:
            sess = SpaceSession(seed, max_time=max_time, guard=guard)
            t0 = time.time()
            dec_idx = 0
            while not sess.terminal():
                ds = sess.decision_state()
                if ds["goal_dist"] < DOCK_DIST:
                    sess._dock_to_goal()
                    break
                img = sess.env.render()
                fname = f"{split}_s{seed:03d}_d{dec_idx:04d}.png"
                write_png(os.path.join(frames_dir, fname), img)
                uri = f"frames/{fname}"
                label = ds["expert_choice"]
                rec = make_record(ds["state_text"], uri, label)
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                counts[label] += 1
                records += 1
                dec_idx += 1
                sess.apply_choice(label)
            r = sess.result()
            r["split"] = split
            r["real_s"] = round(time.time() - t0, 1)
            r["records"] = dec_idx
            rows.append(r)
            print(f"[{split}] seed{seed:3d} {r['end_reason']:14s} safe={r['safe']} "
                  f"t={r['time_s']:5.1f}s dec={dec_idx:3d} looks={r['n_looks']} "
                  f"ovr={r['guard_overrides']:2d} rev={r['reverse_steps']} "
                  f"real={r['real_s']:.1f}s", flush=True)
            sess.close()
    stats = {
        "split": split, "seeds": seeds, "records": records,
        "labels": dict(counts), "rows": rows,
        "real_s": round(time.time() - t_all, 1),
        "safe": sum(1 for r in rows if r["safe"]), "n": len(rows),
    }
    return stats


FEATURE_NAMES = (
    ["speed", "goal_dist", "goal_bearing_sin", "goal_bearing_cos"]
    + [f"sector{a}_{k}" for a in ("0", "45", "90", "135", "180", "-135", "-90", "-45")
       for k in ("ray", "obs")]
    + [f"near{i}_{k}" for i in range(3) for k in ("dist", "bearing_pi")]
    + [f"opt_{o}_{k}" for o in OPTION_KEYS
       for k in ("min_clr_path", "clr_target", "nav_target", "nav_gain",
                 "goal_prog", "nav_mean")]
    + ["pp_ok", "pp_bearing_sin", "pp_bearing_cos", "pp_path_len_norm"]
)


def collect_feature_split(out_dir, split, seeds, max_time, guard=True, no_render=True):
    """只采集轻量决策模型特征与专家标签（不写 PNG，比完整 SFT 快）。"""
    path = os.path.join(out_dir, f"{split}_feat.jsonl")
    counts = Counter()
    records = 0
    rows = []
    t_all = time.time()
    with open(path, "w", encoding="utf-8") as fout:
        for seed in seeds:
            sess = SpaceSession(seed, max_time=max_time, guard=guard)
            t0 = time.time()
            dec_idx = 0
            while not sess.terminal():
                ds = sess.decision_state()
                if ds["goal_dist"] < DOCK_DIST:
                    sess._dock_to_goal()
                    break
                label = ds["expert_choice"]
                rec = {
                    "x": [round(float(v), 4) for v in ds["rich_x"]],
                    "label": label, "label_idx": OPTION_KEYS.index(label),
                    "seed": int(seed), "t": ds["t"], "goal_dist": ds["goal_dist"],
                    "goal_bearing": ds["goal_bearing_deg"],
                    "expert_steer": round(float(ds["expert_meta"].get("steer", 0.0)), 4),
                    "expert_source": ds["expert_meta"].get("source", ""),
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                counts[label] += 1
                records += 1
                dec_idx += 1
                sess.apply_choice(label)
            r = sess.result()
            r["split"] = split
            r["real_s"] = round(time.time() - t0, 1)
            r["records"] = dec_idx
            rows.append(r)
            print(f"[feat:{split}] seed{seed:3d} {r['end_reason']:14s} safe={r['safe']} "
                  f"t={r['time_s']:5.1f}s dec={dec_idx:3d} ovr={r['guard_overrides']:2d} "
                  f"real={r['real_s']:.1f}s", flush=True)
            sess.close()
    return {"split": split, "seeds": seeds, "records": records,
            "labels": dict(counts), "rows": rows,
            "safe": sum(1 for r in rows if r["safe"]), "n": len(rows),
            "real_s": round(time.time() - t_all, 1)}


def balance_train(out_dir, cap=300, seed=0, min_keep=0):
    """多数类下采样到 cap；少数类全部保留（默认不复制，保持真实分布）。"""
    src = os.path.join(out_dir, "train.jsonl")
    with open(src, encoding="utf-8") as f:
        recs = [json.loads(line) for line in f if line.strip()]
    by = {}
    for r in recs:
        by.setdefault(r["questions"]["action"]["label"], []).append(r)
    rng = random.Random(seed)
    kept = []
    counts = {}
    for k in OPTION_KEYS:
        arr = by.get(k, [])
        if len(arr) > cap:
            arr = rng.sample(arr, cap)
        if 0 < len(arr) < min_keep:
            extra = [rng.choice(arr) for _ in range(min_keep - len(arr))]
            arr = arr + extra
        rng.shuffle(arr)
        counts[k] = len(arr)
        kept.extend(arr)
    rng.shuffle(kept)
    dst = os.path.join(out_dir, "train_bal.jsonl")
    with open(dst, "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {"n": len(kept), "labels": counts, "cap": cap, "min_keep": min_keep}


def eval_expert(seeds, out_json, max_time=80.0, guard=True):
    rows = []
    t_all = time.time()
    for seed in seeds:
        sess = SpaceSession(seed, max_time=max_time, guard=guard)
        t0 = time.time()
        decisions = 0
        while not sess.terminal():
            ds = sess.decision_state()
            if ds["goal_dist"] < DOCK_DIST:
                sess._dock_to_goal()
                break
            decisions += 1
            sess.apply_choice(ds["expert_choice"])
        r = sess.result()
        r["policy"] = "hier_expert"
        r["decision_calls"] = decisions
        r["elapsed_s"] = round(time.time() - t0, 1)
        rows.append(r)
        print(f"[expert] seed{seed:2d} {r['end_reason']:14s} safe={r['safe']} "
              f"t={r['time_s']:5.2f}s dec={decisions:3d} looks={r['n_looks']} "
              f"ovr={r['guard_overrides']:2d} rev={r['reverse_steps']} "
              f"clr={r['min_clearance_m']} real={r['elapsed_s']:.1f}s", flush=True)
        sess.close()
    times = [r["time_s"] for r in rows]
    summary = {
        "policy": "hier_expert", "guard": bool(guard), "seeds": seeds,
        "safe": sum(1 for r in rows if r["safe"]), "n": len(rows),
        "mean_time_s": round(statistics.mean(times), 2) if times else None,
        "min_time_s": min(times) if times else None,
        "max_time_s": max(times) if times else None,
        "total_looks": sum(r["n_looks"] for r in rows),
        "total_reverse_steps": sum(r["reverse_steps"] for r in rows),
        "total_guard_overrides": sum(r["guard_overrides"] for r in rows),
        "rows": rows, "elapsed_s": round(time.time() - t_all, 1),
    }
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"SUMMARY hier_expert {summary['safe']}/{summary['n']} safe "
          f"mean_t={summary['mean_time_s']}s looks={summary['total_looks']} "
          f"overrides={summary['total_guard_overrides']}", flush=True)
    print("saved", out_json)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--collect-features", action="store_true")
    ap.add_argument("--eval-expert", action="store_true")
    ap.add_argument("--out", default="data/space_sft_v1")
    ap.add_argument("--feat-out", default="data/space_policy_v1")
    ap.add_argument("--train-seeds", default="100-121")
    ap.add_argument("--val-seeds", default="200-205")
    ap.add_argument("--feat-train-seeds", default="100-119")
    ap.add_argument("--feat-val-seeds", default="200-205")
    ap.add_argument("--eval-seeds", default="0-19")
    ap.add_argument("--max-time", type=float, default=80.0)
    ap.add_argument("--cap", type=int, default=260)
    ap.add_argument("--eval-json", default="results/toycar_space/space_hier_expert_eval.json")
    args = ap.parse_args()
    out_dir = args.out if os.path.isabs(args.out) else os.path.join(HERE, args.out)
    os.makedirs(out_dir, exist_ok=True)
    if args.collect:
        trains = parse_seeds(args.train_seeds)
        vals = parse_seeds(args.val_seeds)
        stats_train = collect_split(out_dir, "train", trains, args.max_time)
        stats_val = collect_split(out_dir, "val", vals, args.max_time)
        bal = balance_train(out_dir, cap=args.cap)
        stats = {
            "n": stats_train["records"] + stats_val["records"],
            "train": stats_train, "val": stats_val, "balanced": bal,
            "steps_per_epoch": (bal["n"] + 7) // 8,
        }
        with open(os.path.join(out_dir, "stats.json"), "w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)
        print("DATASET", out_dir, "train", stats_train["records"],
              "val", stats_val["records"], "bal", bal["n"], bal["labels"],
              "steps/epoch", stats["steps_per_epoch"])
    if args.collect_features:
        fdir = args.feat_out if os.path.isabs(args.feat_out) else os.path.join(HERE, args.feat_out)
        os.makedirs(fdir, exist_ok=True)
        st = collect_feature_split(fdir, "train", parse_seeds(args.feat_train_seeds), args.max_time)
        sv = collect_feature_split(fdir, "val", parse_seeds(args.feat_val_seeds), args.max_time)
        stats = {"n": st["records"] + sv["records"], "train": st, "val": sv,
                 "feature_names": FEATURE_NAMES, "feature_dim": len(FEATURE_NAMES)}
        with open(os.path.join(fdir, "stats.json"), "w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)
        print("FEATURES", fdir, "train", st["records"], "val", sv["records"],
              "dim", len(FEATURE_NAMES), "safe",
              f"{st['safe']}/{st['n']}+{sv['safe']}/{sv['n']}")
    if args.eval_expert:
        eval_expert(parse_seeds(args.eval_seeds), args.eval_json, max_time=args.max_time)


if __name__ == "__main__":
    main()
