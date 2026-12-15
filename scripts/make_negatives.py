"""Turn plain photos into background-only samples (empty mask) for training.

The model's measured false positives are all non-wall content - people, rooms,
posters - plus brick walls where the mortar grid was mistaken for a crack.
Feeding those scenes back with an EMPTY label is what teaches "nothing here".

Usage:
    python scripts/make_negatives.py --src fine_dataset/raw_scene --out fine_dataset/raw_synth --lit sc
    python scripts/make_negatives.py --src fine_dataset/raw_brick --out fine_dataset/raw_synth --lit bw
"""
import argparse
import glob
import os
import sys

import cv2
import numpy as np


def fit(img, size):
    h, w = img.shape[:2]
    scale = size / float(min(h, w))
    nw, nh = max(size, int(round(w * scale))), max(size, int(round(h * scale)))
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    return img[(nh - size) // 2:(nh - size) // 2 + size,
               (nw - size) // 2:(nw - size) // 2 + size]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", default="fine_dataset/raw_synth")
    ap.add_argument("--lit", default="neg")
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--max", type=int, default=0, help="0 = all")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    photos = sorted(p for p in glob.glob(os.path.join(args.src, "*"))
                    if p.lower().endswith((".jpg", ".jpeg", ".png", ".webp")))
    if args.max:
        photos = photos[:args.max]

    n = 0
    for src in photos:
        img = cv2.imread(src, cv2.IMREAD_COLOR)
        if img is None or min(img.shape[:2]) < 320:
            continue
        img = fit(img, args.size)
        cv2.imwrite(os.path.join(args.out, f"{args.lit}_{n:05d}.jpg"), img)
        cv2.imwrite(os.path.join(args.out, f"{args.lit}_{n:05d}_mask.png"),
                    np.zeros(img.shape[:2], np.uint8))
        n += 1

    print(f"wrote {n} empty-mask samples from {args.src} -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
