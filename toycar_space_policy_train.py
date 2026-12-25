"""训练轻量「空间决策模型」（独特决策模型，高层 7 方向选择），并导出纯 NumPy 权重供闭环推理。

    .venv\\Scripts\\python.exe toycar_space_policy_train.py ^
        --data data/space_policy_v1 --out results/toycar_space/space_policy_mlp.npz

输入为 SpaceSession.rich_features()（车速/目标方位 + 8 扇区 360° 记忆 + 7 个候选方向在
记忆地图上的净空/导航势能/目标进展），标签为专家方向选项。与 Jev LoRA 互相对照：
LoRA 直接读文本+图像；本模型只读结构化几何特征，参数约几万，可毫秒级推理。
"""
import argparse
import json
import os
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F

from toycar_space_choices import OPTION_KEYS

HERE = os.path.dirname(os.path.abspath(__file__))


def load_jsonl(path):
    X, Y, meta = [], [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            X.append(r["x"])
            Y.append(OPTION_KEYS.index(r["label"]))
            meta.append(r)
    return np.asarray(X, dtype=np.float32), np.asarray(Y, dtype=np.int64), meta


def accuracy(model, x, y):
    with torch.no_grad():
        pred = model(x).argmax(1).cpu().numpy()
    exact = float((pred == y).mean())
    adjacent = float((np.abs(pred - y) <= 1).mean())
    return exact, adjacent, pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/space_policy_v1")
    ap.add_argument("--out", default="results/toycar_space/space_policy_mlp.npz")
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--weight-decay", type=float, default=2e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--class-weight", choices=["none", "inv", "sqrt"], default="sqrt")
    ap.add_argument("--extra", default="", help="额外 DAgger jsonl（相对数据目录，逗号分隔）")
    ap.add_argument("--dropout", type=float, default=0.05)
    args = ap.parse_args()
    ddir = args.data if os.path.isabs(args.data) else os.path.join(HERE, args.data)
    out_path = args.out if os.path.isabs(args.out) else os.path.join(HERE, args.out)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    xtr, ytr, _ = load_jsonl(os.path.join(ddir, "train_feat.jsonl"))
    for extra in [e.strip() for e in args.extra.split(",") if e.strip()]:
        ep = extra if os.path.isabs(extra) else os.path.join(ddir, extra)
        xe, ye, _ = load_jsonl(ep)
        print(f"extra {extra}: {len(ye)}")
        xtr = np.concatenate([xtr, xe], axis=0)
        ytr = np.concatenate([ytr, ye], axis=0)
    xva, yva, _ = load_jsonl(os.path.join(ddir, "val_feat.jsonl"))
    mean = xtr.mean(0)
    std = xtr.std(0) + 1e-6
    xtr_n = (xtr - mean) / std
    xva_n = (xva - mean) / std
    xt = torch.tensor(xtr_n)
    yt = torch.tensor(ytr)
    xv = torch.tensor(xva_n)
    print(f"train {xt.shape} val {xv.shape} dim={xt.shape[1]} labels={dict(Counter(ytr.tolist()))}")

    d = xt.shape[1]
    h = args.hidden
    model = torch.nn.Sequential(
        torch.nn.Linear(d, h), torch.nn.ReLU(), torch.nn.Dropout(args.dropout),
        torch.nn.Linear(h, h), torch.nn.ReLU(),
        torch.nn.Linear(h, len(OPTION_KEYS)),
    )
    counts = np.bincount(ytr, minlength=len(OPTION_KEYS)).astype(np.float32)
    if args.class_weight == "inv":
        cw = counts.sum() / (len(counts) * np.maximum(counts, 1.0))
    elif args.class_weight == "sqrt":
        cw = np.sqrt(counts.sum() / (len(counts) * np.maximum(counts, 1.0)))
    else:
        cw = np.ones_like(counts)
    cw_t = torch.tensor(cw / cw.mean(), dtype=torch.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best = None
    best_ep = -1
    for ep in range(1, args.epochs + 1):
        model.train()
        opt.zero_grad()
        logits = model(xt)
        loss = F.cross_entropy(logits, yt, weight=cw_t, label_smoothing=0.02)
        loss.backward()
        opt.step()
        sched.step()
        if ep % 10 == 0 or ep == args.epochs:
            model.eval()
            acc, adj, pred = accuracy(model, xv, yva)
            tr_acc, tr_adj, _ = accuracy(model, xt, ytr)
            score = acc + 0.25 * adj
            if best is None or score > best[0]:
                best = (score, acc, adj, ep, {k: v.detach().clone() for k, v in model.state_dict().items()})
                best_ep = ep
            if ep % 50 == 0 or ep == args.epochs:
                print(f"ep {ep:4d} loss {float(loss):.3f} train_acc {tr_acc:.3f} "
                      f"val_acc {acc:.3f} val_adj {adj:.3f}", flush=True)

    model.load_state_dict(best[4])
    model.eval()
    acc, adj, pred = accuracy(model, xv, yva)
    tr_acc, tr_adj, _ = accuracy(model, xt, ytr)
    cm = np.zeros((len(OPTION_KEYS), len(OPTION_KEYS)), dtype=int)
    for g, p in zip(yva, pred):
        cm[int(g), int(p)] += 1
    print(f"BEST ep {best_ep} train_acc {tr_acc:.3f} val_acc {acc:.3f} val_adj {adj:.3f}")
    for i, k in enumerate(OPTION_KEYS):
        print(f"  {k:12s} gold={int((yva == i).sum()):3d} pred={int((pred == i).sum()):3d} "
              f"acc={(cm[i, i] / max(1, cm[i].sum())):.2f}")

    # 导出纯 NumPy 权重
    sd = model.state_dict()
    arrays = {"mean": mean.astype(np.float32), "std": std.astype(np.float32)}
    for name in ("0.weight", "0.bias", "3.weight", "3.bias", "5.weight", "5.bias"):
        arrays[name.replace(".", "_")] = sd[name].cpu().numpy().astype(np.float32)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    np.savez(out_path, **arrays)
    metrics = {
        "model": "SpacePolicyMLP", "data": ddir, "n_train": int(len(ytr)),
        "n_val": int(len(yva)), "dim": int(d), "hidden": int(h),
        "epochs": args.epochs, "best_epoch": int(best_ep),
        "train_acc": round(tr_acc, 4), "val_acc": round(acc, 4),
        "val_adjacent_acc": round(adj, 4),
        "class_weight": args.class_weight, "labels": OPTION_KEYS,
        "confusion": cm.tolist(),
        "trivial_feature_mlp_val_acc": 0.3627,
    }
    mpath = os.path.splitext(out_path)[0] + "_metrics.json"
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print("saved", out_path, "metrics", mpath)


if __name__ == "__main__":
    main()
