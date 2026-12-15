"""Build a labelled contact sheet so a dataset folder can be checked by eye.

Category dumps always contain some wrong content (a car in "brick walls", a
cracked wall labelled as a negative). Training on that silently teaches the
wrong thing, so this renders numbered thumbnails that can be inspected before
the build.

Usage:
    python scripts/contact_sheet.py --src fine_dataset/raw_brick --out sheet_brick.jpg --cols 8
"""
import argparse
import glob
import os
import sys

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", default="contact_sheet.jpg")
    ap.add_argument("--cols", type=int, default=8)
    ap.add_argument("--thumb", type=int, default=180)
    args = ap.parse_args()

    files = sorted(p for p in glob.glob(os.path.join(args.src, "*"))
                   if p.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
                   and "_mask" not in p.lower())
    if not files:
        print("no images")
        return 1

    cols = args.cols
    rows = (len(files) + cols - 1) // cols
    t = args.thumb
    sheet = np.full((rows * (t + 18), cols * t, 3), 32, np.uint8)

    for i, p in enumerate(files):
        img = cv2.imread(p)
        if img is None:
            continue
        img = cv2.resize(img, (t, t), interpolation=cv2.INTER_AREA)
        r, c = divmod(i, cols)
        y, x = r * (t + 18), c * t
        sheet[y:y + t, x:x + t] = img
        cv2.putText(sheet, str(i), (x + 4, y + t + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

    cv2.imwrite(args.out, sheet)
    print(f"{len(files)} images -> {args.out} ({sheet.shape[1]}x{sheet.shape[0]})")
    for i, p in enumerate(files):
        print(f"{i:4d}  {os.path.basename(p)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
