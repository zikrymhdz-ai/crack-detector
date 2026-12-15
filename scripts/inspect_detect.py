"""Per-image detection report: raw mask pixels vs. post-gate measured length.

A false negative has two very different causes and they need different fixes:

  raw=0        the network itself predicts nothing -> the weights lost the
               feature (over-suppression);
  raw>0, len<30 the network fires but measure_combined_mask rejects the shape
               (too thick, not elongated, mortar-trimmed) -> a gate problem.

Usage:
    python scripts/inspect_detect.py --weights crack_fine.pt --files a.jpg b.jpg
    python scripts/inspect_detect.py --weights x.pt --dir fine_dataset/holdout_pos
"""
import argparse
import glob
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
    ap.add_argument("--files", nargs="*", default=[])
    ap.add_argument("--dir", default=None)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    if args.weights:
        A.model = A.YOLO(args.weights)
        A.AI_READY = True
        print(f"weights: {args.weights}")

    files = list(args.files)
    if args.dir:
        files += sorted(p for p in glob.glob(os.path.join(args.dir, "*"))
                        if p.lower().endswith((".jpg", ".png", ".jpeg", ".webp"))
                        and "_mask" not in p.lower())
    if args.limit:
        files = files[:args.limit]
    if not files:
        print("nothing to inspect")
        return 1

    print(f"{'file':50s} {'raw_px':>8s} {'comps':>5s} {'len':>7s} {'pred':>4s}")
    for path in files:
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            print(f"{os.path.basename(path)[:50]:50s}  (unreadable)")
            continue
        _, _, mask = A._detect_static(img, tiled=True)
        raw = int((mask > 0).sum()) if mask is not None else 0
        if mask is None or mask.shape[:2] != img.shape[:2]:
            mask = np.zeros(img.shape[:2], np.uint8)
        res = A.measure_combined_mask(mask, frame=img)
        total = sum(r[2] for r in res)
        print(f"{os.path.basename(path)[:50]:50s} {raw:8d} {len(res):5d} "
              f"{total:7.0f} {'YES' if total >= 30 else 'no':>4s}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
