"""在无车道随机场地中自动生成 RGB -> BEV 占据栅格监督数据。

用法：
    C:\\Python314\\python.exe toycar_space_data.py --out data/space_v1
"""
import argparse
import os
import time

import numpy as np

from toycar_space_env import SpaceEnv, sample_arena
from toycar_space_planner import gt_bev, obstacle_mask

HERE = os.path.dirname(os.path.abspath(__file__))


def collect_split(out_path, arena_seeds, n_per_arena, max_tries_factor=8):
    imgs, ys = [], []
    for arena_seed in arena_seeds:
        arena = sample_arena(arena_seed)
        env = SpaceEnv(arena=arena, render=True)
        rng = np.random.default_rng(9000 + arena_seed)
        pos, neg = [], []
        tries = 0
        # 每块场地采样 n_per_arena 帧，尽量保持约 55% 帧含障碍（平衡标签）
        while len(pos) + len(neg) < n_per_arena and tries < n_per_arena * max_tries_factor:
            tries += 1
            x = float(rng.uniform(0.45, 4.85))
            y = float(rng.uniform(-1.40, 1.40))
            yaw = float(rng.uniform(-1.25, 1.25))
            # 车体附近 0.15 m 不与障碍/墙重叠
            if obstacle_mask(arena, np.array([x]), np.array([y]), margin=0.16)[0]:
                continue
            if not (arena["bounds"][0][0] + 0.18 <= x <= arena["bounds"][0][1] - 0.18):
                continue
            if not (arena["bounds"][1][0] + 0.18 <= y <= arena["bounds"][1][1] - 0.18):
                continue
            env.set_pose(x, y, yaw)
            ylabels = gt_bev(arena, x, y, yaw)
            img = env.render()
            if ylabels.any():
                if len(pos) < int(n_per_arena * 0.60):
                    pos.append((img, ylabels))
            else:
                if len(neg) < n_per_arena:
                    neg.append((img, ylabels))
        target_pos = min(len(pos), int(n_per_arena * 0.60))
        picks = pos[:target_pos]
        need = n_per_arena - len(picks)
        used_neg = min(len(neg), need)
        picks += neg[:used_neg]
        if len(picks) < n_per_arena:
            picks += pos[target_pos:][:n_per_arena - len(picks)]
        if len(picks) < n_per_arena:
            picks += neg[used_neg:][:n_per_arena - len(picks)]
        perm = rng.permutation(len(picks))
        for i in perm:
            im, yl = picks[i]
            imgs.append(im)
            ys.append(yl.astype(np.uint8))
        env.close()
        print(f"arena {arena_seed}: collected {len(picks)} frames (pos={len(pos)} neg={len(neg)})", flush=True)
    imgs = np.stack(imgs, 0).astype(np.uint8)
    ys = np.stack(ys, 0).astype(np.uint8)
    np.savez_compressed(out_path, imgs=imgs, labels=ys)
    pos_rate = float((ys.sum(axis=(1, 2)) > 0).mean())
    print(f"saved {out_path}: imgs={imgs.shape} labels={ys.shape} pos_frame_rate={pos_rate:.3f} "
          f"pos_cell_rate={ys.mean():.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "data", "space_v1"))
    ap.add_argument("--n-train-arenas", type=int, default=24)
    ap.add_argument("--n-train-poses", type=int, default=96)
    ap.add_argument("--n-val-arenas", type=int, default=6)
    ap.add_argument("--n-val-poses", type=int, default=64)
    ap.add_argument("--seed", type=int, default=1000)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    train_seeds = [args.seed + i for i in range(args.n_train_arenas)]
    val_seeds = [args.seed + 5000 + i for i in range(args.n_val_arenas)]
    collect_split(os.path.join(args.out, "train.npz"), train_seeds, args.n_train_poses)
    collect_split(os.path.join(args.out, "val.npz"), val_seeds, args.n_val_poses)
    print(f"done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
