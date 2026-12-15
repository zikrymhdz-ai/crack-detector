"""Probe how a checkpoint's response varies with the detection confidence.

A false negative that is not a gate rejection (raw mask = 0) is often a
detection sitting just under INFER_CONF rather than a feature the network has
lost. That distinction decides the fix: lower the confidence, or retrain.

Prints, per confidence, the raw mask pixels and the gated length, so it is
visible whether re-enabling an image also revives the false positives.

Usage:
    python scripts/conf_probe.py --weights weights/soup_v2_a50.pt \
        --files "uploads/images (15).jpg" "uploads/signature.png"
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
    ap.add_argument("--confs", nargs="*", default=["0.20", "0.15", "0.10", "0.05"])
    ap.add_argument("--note", default="")
    args = ap.parse_args()

    if args.weights:
        A.model = A.YOLO(args.weights)
        A.AI_READY = True
    if args.note:
        print(f"# {args.note}")

    start = A.INFER_CONF
    header = "".join(f"{('c=' + c):>16s}" for c in args.confs)
    print(f"{'file':44s}{header}")
    try:
        for path in args.files:
            img = cv2.imread(path, cv2.IMREAD_COLOR)
            if img is None:
                print(f"{os.path.basename(path)[:44]:44s}  unreadable")
                continue
            cells = []
            for c in args.confs:
                A.INFER_CONF = float(c)
                _, _, mask = A._detect_static(img, tiled=True)
                raw = int((mask > 0).sum()) if mask is not None else 0
                if mask is None or mask.shape[:2] != img.shape[:2]:
                    mask = np.zeros(img.shape[:2], np.uint8)
                total = sum(r[2] for r in A.measure_combined_mask(mask, frame=img))
                cells.append(f"{raw:6d}/{total:5.0f}{'*' if total >= 30 else ' '}")
            print(f"{os.path.basename(path)[:44]:44s}" + "".join(f"{c:>16s}" for c in cells))
    finally:
        A.INFER_CONF = start
    print("\ncell = raw_mask_px / gated_len, '*' means it counts as a detection")
    return 0


if __name__ == "__main__":
    sys.exit(main())
