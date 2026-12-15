"""Score the model on the held-out test split, split by material.

eval_set.json has no uncracked masonry, and the earlier synthetic-on-brick set
was only a proxy. The dataset builder reserves 10% of every source as `test`,
which training never sees, so this measures real, human-masked cracks:

    sy_*  masonry (YTU historic masonry + UK inspection photos + wall negatives)
    pb_*  concrete / asphalt (public segmentation data)

Reported per group:
  hit-rate      fraction of cracked images where the gated length says "crack"
                (same >= 30 px rule as scripts/score.py);
  mean IoU      predicted mask vs. ground-truth mask, on the images that fire;
  FP-rate       fraction of crack-free images that wrongly fire.

Usage:
    python scripts/eval_holdout.py --split test
    python scripts/eval_holdout.py --split test --weights weights/soup.pt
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


def label_to_mask(txt, w, h):
    mask = np.zeros((h, w), np.uint8)
    if not os.path.exists(txt):
        return mask
    for ln in open(txt, encoding="utf-8", errors="replace"):
        parts = ln.split()
        if len(parts) < 7:
            continue
        xy = np.array([float(v) for v in parts[1:]], dtype=np.float32)
        if xy.size % 2:
            xy = xy[:-1]
        pts = (xy.reshape(-1, 2) * np.array([w, h], dtype=np.float32)).astype(np.int32)
        cv2.fillPoly(mask, [pts], 255)
    return mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--group", nargs="*", default=["sy", "pb"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--conf", type=float, default=None)
    args = ap.parse_args()

    if args.weights:
        A.model = A.YOLO(args.weights)
        A.AI_READY = True
        print(f"weights: {args.weights}")
    if getattr(args, "conf", None) is not None:
        A.INFER_CONF = float(args.conf)
        print(f"INFER_CONF={A.INFER_CONF}")

    img_dir = os.path.join("fine_dataset", "images", args.split)
    lbl_dir = os.path.join("fine_dataset", "labels", args.split)
    files = sorted(glob.glob(os.path.join(img_dir, "*.jpg")))
    if args.limit:
        files = files[:args.limit]

    for g in args.group:
        sel = [p for p in files if os.path.basename(p).startswith(g + "_")]
        if not sel:
            print(f"{g}: no files")
            continue
        pos_hit = pos_n = 0
        neg_fire = neg_n = 0
        ious = []
        for p in sel:
            stem = os.path.splitext(os.path.basename(p))[0]
            img = cv2.imread(p, cv2.IMREAD_COLOR)
            if img is None:
                continue
            h, w = img.shape[:2]
            gt = label_to_mask(os.path.join(lbl_dir, stem + ".txt"), w, h)
            is_pos = cv2.countNonZero(gt) > 0
            _, _, pm = A._detect_static(img, tiled=True)
            if pm is None or pm.shape[:2] != (h, w):
                pm = np.zeros((h, w), np.uint8)
            total = sum(r[2] for r in A.measure_combined_mask(pm, frame=img))
            fires = total >= 30
            if is_pos:
                pos_n += 1
                if fires:
                    pos_hit += 1
                    inter = np.logical_and(pm > 0, gt > 0).sum()
                    union = np.logical_or(pm > 0, gt > 0).sum()
                    if union:
                        ious.append(inter / union)
            else:
                neg_n += 1
                if fires:
                    neg_fire += 1

        hit = pos_hit / max(1, pos_n)
        fp = neg_fire / max(1, neg_n)
        miou = float(np.mean(ious)) if ious else 0.0
        print(f"{g}: cracked n={pos_n:4d}  hit-rate={hit:.3f}  "
              f"meanIoU={miou:.3f}  |  intact n={neg_n:4d}  FP-rate={fp:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
