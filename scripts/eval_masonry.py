"""Measure the model on masonry that was NOT used for training.

eval_set.json already has 9 brick positives, but no uncracked brick wall - so it
cannot show whether the model still flags mortar joints. This scores a held-out
slice of the Commons photos instead:

  * uncracked walls  -> any detection is a FALSE POSITIVE (the mortar-grid case)
  * wall + synthetic crack -> a detection is a HIT (does a crack across mortar
    still get found)

The threshold matches scripts/score.py (total measured length >= 30 px) and the
same measure_combined_mask gates are used, so the numbers are comparable.

Usage:  python scripts\eval_masonry.py
"""
import glob
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import app as A  # noqa: E402

NEG_DIR = "fine_dataset/holdout_neg"
POS_DIR = "fine_dataset/holdout_pos"


def run(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        return None, 0
    boxes, confs, mask = A._detect_static(img, tiled=True)
    if mask is None:
        return img, 0
    res = A.measure_combined_mask(mask, frame=img)
    return img, sum(r[2] for r in res)


def main():
    if "--weights" in sys.argv:
        path = sys.argv[sys.argv.index("--weights") + 1]
        A.model = A.YOLO(path)
        A.AI_READY = True
        print(f"scoring with {path}")
    if "--conf" in sys.argv:
        A.INFER_CONF = float(sys.argv[sys.argv.index("--conf") + 1])
        print(f"INFER_CONF={A.INFER_CONF}")

    out = {}
    for tag, folder, want_hit in (("neg", NEG_DIR, False), ("pos", POS_DIR, True)):
        files = sorted(glob.glob(os.path.join(folder, "*")))
        files = [f for f in files if f.lower().endswith((".jpg", ".png", ".webp"))
                 and "_mask" not in f]
        if not files:
            print(f"{tag}: no files in {folder} (skipped)")
            continue
        hits = blew = 0
        lengths = []
        for f in files:
            _, total = run(f)
            pred = 1 if total >= 30 else 0
            lengths.append(total)
            if pred == int(want_hit):
                hits += 1
            else:
                blew += 1
        score = hits / max(1, len(files))
        label = "recall" if want_hit else "specificity"
        out[tag] = {"n": len(files), label: round(score, 3)}
        print(f"{tag:4s} n={len(files):3d}  {label}={score:.3f}  "
              f"mean_len={np.mean(lengths):7.1f}  max_len={max(lengths):7.0f}")

    if out:
        dest = "masonry_eval.json"
        if "--out" in sys.argv:
            dest = sys.argv[sys.argv.index("--out") + 1]
        with open(dest, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1)
        print(f"wrote {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
