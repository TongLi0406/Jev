"""Encode saved toycar PNG frames into mp4 videos (run with the .venv for cv2).

    .venv\\Scripts\\python.exe toycar_video.py --pattern "_frames_toy_v1_eval_*" --fps 4
"""
import argparse
import glob
import os

import cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/toycar")
    ap.add_argument("--pattern", default="_frames_*")
    ap.add_argument("--fps", type=float, default=4.0)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    out_dir = args.out_dir or args.root
    os.makedirs(out_dir, exist_ok=True)
    for d in sorted(glob.glob(os.path.join(args.root, args.pattern))):
        if not os.path.isdir(d):
            continue
        files = sorted(glob.glob(os.path.join(d, "*.png")))
        if not files:
            continue
        name = os.path.basename(d).replace("_frames_", "")
        out = os.path.join(out_dir, name + ".mp4")
        img = cv2.imread(files[0])
        if img is None:
            continue
        h, w = img.shape[:2]
        vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
        for f in files:
            frame = cv2.imread(f)
            if frame is not None:
                vw.write(cv2.resize(frame, (w, h)))
        vw.release()
        print(f"{name}: {len(files)} frames -> {out} ({os.path.getsize(out)} bytes)")


if __name__ == "__main__":
    main()
