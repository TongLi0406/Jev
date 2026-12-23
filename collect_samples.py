"""Collect zero-shot evaluation frames from MetaDrive while an IDM teacher drives."""
import argparse
import json
import os
import time

from PIL import Image

from md_common import HOLD_STEPS, extract_state, frame_from_obs, make_env, state_to_text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="100,101,102")
    ap.add_argument("--max-steps", type=int, default=120)
    ap.add_argument("--stride", type=int, default=HOLD_STEPS)
    ap.add_argument("--traffic", type=float, default=0.2)
    ap.add_argument("--out", default="data/zeroshot_v0")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    os.makedirs(os.path.join(args.out, "frames"), exist_ok=True)
    samples = []
    t0 = time.time()
    for seed in seeds:
        env = make_env(seed=seed, traffic=args.traffic, with_idm=True)
        obs, _ = env.reset()
        steps = 0
        try:
            for step in range(args.max_steps):
                obs, reward, terminated, truncated, info = env.step([0.0, 0.0])
                if step % args.stride == 0 and step > 0:
                    frame = frame_from_obs(obs)
                    sid = f"s{seed}_t{step:04d}"
                    fpath = os.path.join(args.out, "frames", sid + ".jpg")
                    Image.fromarray(frame).save(fpath, quality=92)
                    st = extract_state(env)
                    samples.append({
                        "id": sid,
                        "seed": seed,
                        "step": step,
                        "sim_time_s": round(step * 0.1, 1),
                        "frame": fpath.replace("\\", "/"),
                        "state": st,
                        "state_text": state_to_text(st),
                    })
                    steps += 1
                if terminated or truncated:
                    break
        finally:
            env.close()
        print(f"seed {seed}: {steps} samples", flush=True)
    with open(os.path.join(args.out, "samples.jsonl"), "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"total {len(samples)} samples in {round(time.time() - t0, 1)}s -> {args.out}")


if __name__ == "__main__":
    main()
