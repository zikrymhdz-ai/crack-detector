"""Composite pixel-exact synthetic cracks onto REAL masonry photos.

Why this exists
---------------
The old generator (synth_cracks.py) drew cracks on procedural stucco, so the
model never saw a crack crossing a mortar joint - and it learned to fire on the
joint itself. This script keeps the same crack renderer but uses real brick /
block / tile photos as the background, so each positive sample is:

    real masonry texture + thin dark crack + exact binary mask

and every source photo is ALSO emitted as a negative (no crack) by default, so
the model is explicitly told "mortar grid alone is not a crack".

Usage:
    python scripts/synth_on_photos.py --src fine_dataset/raw_brick \
        --out fine_dataset/raw_synth --per-photo 2 --neg-frac 0.45
"""
import argparse
import glob
import importlib.util
import os
import random
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("synth_cracks", os.path.join(HERE, "synth_cracks.py"))
synth = importlib.util.module_from_spec(spec)
spec.loader.exec_module(synth)


def fit(img, size):
    """Resize so the short side is `size`, then centre-crop to size x size."""
    h, w = img.shape[:2]
    scale = size / float(min(h, w))
    nw, nh = max(size, int(round(w * scale))), max(size, int(round(h * scale)))
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    x = (nw - size) // 2
    y = (nh - size) // 2
    return img[y:y + size, x:x + size]


def crack_strokes(h, w, rng):
    """Renderer from synth_cracks, with a masonry-specific bias.

    Cracks on brick tend to run more vertically and longer than the stucco
    random walk, and they often step along a joint. Reuse the generator but
    favour long, mostly-vertical paths.
    """
    for _ in range(12):
        mask, strokes = synth.render_crack(h, w, rng)
        ys, xs = np.nonzero(mask)
        if len(xs) < 40:
            continue
        span = max(int(np.ptp(xs)), int(np.ptp(ys)))
        if span >= 0.35 * max(h, w):
            return mask, strokes
    return mask, strokes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="fine_dataset/raw_brick")
    ap.add_argument("--out", default="fine_dataset/raw_synth")
    ap.add_argument("--per-photo", type=int, default=2)
    ap.add_argument("--neg-frac", type=float, default=0.45)
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--seed", type=int, default=31)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    photos = sorted(p for p in glob.glob(os.path.join(args.src, "*"))
                    if p.lower().endswith((".jpg", ".jpeg", ".png", ".webp")))
    if not photos:
        print(f"no photos in {args.src}")
        return 1

    rng = random.Random(args.seed)
    idx = 0
    n_pos = n_neg = 0

    for src in photos:
        img = cv2.imread(src, cv2.IMREAD_COLOR)
        if img is None or min(img.shape[:2]) < 320:
            continue
        img = fit(img, args.size)

        # 1) the untouched photo as a hard negative
        if rng.random() < args.neg_frac:
            cv2.imwrite(os.path.join(args.out, f"br_{idx:05d}.jpg"), img)
            cv2.imwrite(os.path.join(args.out, f"br_{idx:05d}_mask.png"),
                        np.zeros(img.shape[:2], np.uint8))
            idx += 1
            n_neg += 1

        # 2) one or more synthetic cracks on the same texture
        for _ in range(max(1, args.per_photo)):
            mask, _ = crack_strokes(img.shape[0], img.shape[1], rng)
            if mask.sum() == 0:
                continue
            comp = synth.compose(img.astype(np.float32), mask, rng)
            cv2.imwrite(os.path.join(args.out, f"br_{idx:05d}.jpg"), comp)
            cv2.imwrite(os.path.join(args.out, f"br_{idx:05d}_mask.png"), mask)
            idx += 1
            n_pos += 1

    print(f"wrote {idx} samples ({n_pos} positive, {n_neg} negative) -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
