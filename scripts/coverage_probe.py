"""How much of each image the model claims is crack?

A "true positive" where the mask covers most of the frame is not a located
crack - it is the network firing everywhere and the measurement gates keeping a
fragment. This prints raw coverage next to the gated length so that distinction
is visible for the images a candidate model misses.

Usage: python scripts/coverage_probe.py --weights foo.pt --files a.jpg b.jpg
"""
import argparse
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import app as A  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=None)
    ap.add_argument("--files", nargs="+", required=True)
    args = ap.parse_args()

    if args.weights:
        A.model = A.YOLO(args.weights)
        A.AI_READY = True
        print(f"weights: {args.weights}")

    print(f"{'file':44s} {'size':>11s} {'raw_px':>8s} {'raw%':>6s} {'gated':>7s}")
    for f in args.files:
        img = cv2.imread(f, cv2.IMREAD_COLOR)
        if img is None:
            print(f"{os.path.basename(f)[:44]:44s}  unreadable")
            continue
        h, w = img.shape[:2]
        _, _, m = A._detect_static(img, tiled=True)
        if m is None or m.shape[:2] != (h, w):
            m = np.zeros((h, w), np.uint8)
        raw = int((m > 0).sum())
        gated = sum(r[2] for r in A.measure_combined_mask(m, frame=img))
        print(f"{os.path.basename(f)[:44]:44s} {f'{w}x{h}':>11s} {raw:8d} "
              f"{raw / (h * w) * 100:5.1f}% {gated:7.0f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
