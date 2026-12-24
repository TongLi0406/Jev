"""训练小型 RGB -> BEV 占据 CNN（.venv / PyTorch ROCm），并导出纯 NumPy 权重。

用法：
    .venv\\Scripts\\python.exe toycar_space_train.py --data data/space_v1 \
        --out results/toycar_space/space_cnn.npz
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from toycar_space_planner import N_F, N_L

HERE = os.path.dirname(os.path.abspath(__file__))


class TinyBEVNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.convs = nn.ModuleList([
            nn.Conv2d(3, 16, 3, stride=2, padding=1),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.Conv2d(64, 64, 3, stride=2, padding=1),
        ])
        # 160x96 -> 80x48 -> 40x24 -> 20x12 -> 10x6
        self.fc0 = nn.Linear(64 * 6 * 10, 256)
        self.fc1 = nn.Linear(256, N_F * N_L)

    def forward(self, x):
        for c in self.convs:
            x = F.relu(c(x))
        x = x.flatten(1)
        x = F.relu(self.fc0(x))
        return self.fc1(x).view(-1, N_F, N_L)


def batch_metrics(logits, y, thresh=0.5):
    prob = torch.sigmoid(logits)
    pred = prob > thresh
    tp = (pred & (y > 0.5)).sum().item()
    fp = (pred & (y <= 0.5)).sum().item()
    fn = ((~pred) & (y > 0.5)).sum().item()
    tn = ((~pred) & (y <= 0.5)).sum().item()
    acc = (tp + tn) / max(tp + tn + fp + fn, 1)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    iou = tp / max(tp + fp + fn, 1)
    frame_hit = 0.0
    if logits.shape[0] > 0:
        p = pred.reshape(pred.shape[0], -1)
        t = (y > 0.5).reshape(y.shape[0], -1)
        both = (p & t).sum(1) > 0
        any_t = t.sum(1) > 0
        frame_hit = float(both[any_t].float().mean()) if any_t.any() else 0.0
    return dict(acc=acc, precision=prec, recall=rec, f1=f1, iou=iou, frame_hit=frame_hit)


@torch.no_grad()
def evaluate(model, imgs, labels, device, bs=128):
    model.eval()
    probs, ys = [], []
    for i in range(0, len(imgs), bs):
        x = imgs[i:i + bs].to(device)
        logits = model(x)
        probs.append(torch.sigmoid(logits).cpu())
        ys.append(labels[i:i + bs].cpu())
    prob = torch.cat(probs, 0)
    y = torch.cat(ys, 0)
    best = None
    for th in np.linspace(0.1, 0.9, 17):
        m = batch_metrics(torch.logit(prob.clamp(1e-4, 1 - 1e-4)), y, thresh=float(th))
        m["thresh"] = float(th)
        if best is None or m["f1"] > best["f1"]:
            best = m
    m50 = batch_metrics(torch.logit(prob.clamp(1e-4, 1 - 1e-4)), y, thresh=0.5)
    m50["thresh"] = 0.5
    return best, m50


def export_npz(model, path, thresh):
    d = {}
    for k, conv in enumerate(model.convs):
        w = conv.weight.detach().cpu().numpy()  # O I H W
        d[f"conv{k}_w"] = w.transpose(2, 3, 1, 0).astype(np.float32)
        d[f"conv{k}_b"] = conv.bias.detach().cpu().numpy().astype(np.float32)
    d["fc0_w"] = model.fc0.weight.detach().cpu().numpy().T.astype(np.float32)
    d["fc0_b"] = model.fc0.bias.detach().cpu().numpy().astype(np.float32)
    d["fc1_w"] = model.fc1.weight.detach().cpu().numpy().T.astype(np.float32)
    d["fc1_b"] = model.fc1.bias.detach().cpu().numpy().astype(np.float32)
    d["n_f"] = np.array([N_F], dtype=np.int32)
    d["n_l"] = np.array([N_L], dtype=np.int32)
    d["thresh"] = np.array([thresh], dtype=np.float32)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, **d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "data", "space_v1"))
    ap.add_argument("--out", default=os.path.join(HERE, "results", "toycar_space", "space_cnn.npz"))
    ap.add_argument("--metrics", default=os.path.join(HERE, "results", "toycar_space", "space_cnn_metrics.json"))
    ap.add_argument("--epochs", type=int, default=22)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--pos-weight", type=float, default=4.0)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", device, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
    tr = np.load(os.path.join(args.data, "train.npz"))
    va = np.load(os.path.join(args.data, "val.npz"))
    x_train = torch.tensor(tr["imgs"]).permute(0, 3, 1, 2).float() / 255.0 - 0.5
    y_train = torch.tensor(tr["labels"]).float()
    x_val = torch.tensor(va["imgs"]).permute(0, 3, 1, 2).float() / 255.0 - 0.5
    y_val = torch.tensor(va["labels"]).float()
    print("train", x_train.shape, "val", x_val.shape, flush=True)

    torch.manual_seed(0)
    model = TinyBEVNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    pw = torch.tensor([args.pos_weight], device=device)
    rng = np.random.default_rng(0)
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        perm = rng.permutation(len(x_train))
        tot, nbatch = 0.0, 0
        for i in range(0, len(perm), args.bs):
            idx = perm[i:i + args.bs]
            xb = x_train[idx].to(device)
            yb = y_train[idx].to(device)
            # 数据增强：随机水平翻转（BEV 列同步翻转）、亮度扰动
            flip = torch.rand(xb.shape[0], device=device) < 0.5
            if flip.any():
                xb[flip] = torch.flip(xb[flip], dims=[3])
                yb[flip] = torch.flip(yb[flip], dims=[2])
            gain = (0.85 + 0.30 * torch.rand(xb.shape[0], 1, 1, 1, device=device))
            xb = xb * gain
            logits = model(xb)
            bce = F.binary_cross_entropy_with_logits(logits, yb, pos_weight=pw)
            prob = torch.sigmoid(logits)
            inter = (prob * yb).sum(dim=(1, 2))
            dice = 1.0 - (2.0 * inter + 1.0) / (prob.sum(dim=(1, 2)) + yb.sum(dim=(1, 2)) + 1.0)
            loss = bce + 0.5 * dice.mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.item()); nbatch += 1
        sched.step()
        if ep % 4 == 0 or ep == args.epochs - 1:
            best, m50 = evaluate(model, x_val, y_val, device)
            print(f"ep {ep:02d} loss {tot / nbatch:.4f} val_acc {m50['acc']:.3f} "
                  f"f1@.5 {m50['f1']:.3f} iou@.5 {m50['iou']:.3f} "
                  f"best_f1 {best['f1']:.3f}@{best['thresh']:.2f} frame_hit {m50['frame_hit']:.3f} "
                  f"({time.time() - t0:.1f}s)", flush=True)
    best, m50 = evaluate(model, x_val, y_val, device)
    thresh = float(best["thresh"]) if best["f1"] >= m50["f1"] else 0.5
    export_npz(model, args.out, thresh)
    metrics = {
        "n_train": int(len(x_train)), "n_val": int(len(x_val)),
        "epochs": args.epochs, "pos_weight": args.pos_weight,
        "best_val": best, "val_at_0.5": m50, "export_thresh": thresh,
        "elapsed_s": round(time.time() - t0, 1), "out": args.out,
    }
    with open(args.metrics, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print("exported", args.out, "thresh", thresh)
    print("metrics", metrics)


if __name__ == "__main__":
    main()
