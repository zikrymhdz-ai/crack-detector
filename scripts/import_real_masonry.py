"""Import real, pixel-labelled masonry crack datasets into the training layout.

The synthetic brick generator could only teach "thin dark line on brick", and a
fine-tune on it erased real brick cracks (raw mask output dropped to 0 px on
images the shipped model detects). What was missing is masonry cracks with
human-drawn masks, so the model sees the real morphology and the real
backgrounds together.

Sources (both CC BY, no login):
  * zenodo 18458458 - 100 masonry inspection photos, pixel masks
    (image masonry_crack_001.jpg + masonry_crack_001_mask.png);
  * zenodo 19051849 - YTU-CrackIS, 2.3k 640px masonry patches from a historic
    church, YOLO polygon labels;
  * zenodo 8014150  - Brickwork Cracks Dataset, 700 images labelled cracked /
    not cracked. Only the "no cracks" half is used: without masks the cracked
    half cannot teach segmentation, but the intact half is exactly the hard
    negative that stops mortar joints counting as cracks.

Output matches scripts/synth_on_photos.py (``<stem>.jpg`` + ``<stem>_mask.png``)
so scripts/build_fine_dataset.py ingests it with no changes.

Usage:
    python scripts/import_real_masonry.py --zip fine_dataset/real/YTU-CrackIS.zip
    python scripts/import_real_masonry.py --dir fine_dataset/real/ytucrackis --kinds yolo
    python scripts/import_real_masonry.py --dir fine_dataset/real/x --kinds pairs
    python scripts/import_real_masonry.py --dir fine_dataset/real/y --kinds negatives
"""
import argparse
import glob
import os
import sys
import zipfile

import cv2
import numpy as np

IMG_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
MAX_SIDE = 1280


def extract(zip_path, dest):
    if not os.path.exists(zip_path):
        raise SystemExit(f"missing {zip_path}")
    os.makedirs(dest, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(dest)
    return dest


def shrink(img, mask):
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest <= MAX_SIDE:
        return img, mask
    s = MAX_SIDE / float(longest)
    nw, nh = max(1, int(w * s)), max(1, int(h * s))
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    if mask is not None:
        mask = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
    return img, mask


def find_files(root, pattern="*"):
    return glob.glob(os.path.join(root, "**", pattern), recursive=True)


def crack_class_index(root):
    """Index of the 'crack' class in a YOLO data.yaml, if one is present."""
    for y in find_files(root, "data.yaml") + find_files(root, "*.yaml"):
        try:
            with open(y, encoding="utf-8", errors="replace") as fh:
                lines = fh.read().splitlines()
        except Exception:
            continue
        names = {}
        for ln in lines:
            s = ln.strip()
            if ":" not in s:
                continue
            k, v = s.split(":", 1)
            k, v = k.strip(), v.strip()
            if k.isdigit():
                names[int(k)] = v.strip("'\" ")
        for idx, name in names.items():
            if name.lower() in ("crack", "cracks"):
                return idx, y
    return 0, None


def yolo_polys_to_mask(txt, w, h, cls_keep):
    mask = np.zeros((h, w), np.uint8)
    for ln in open(txt, encoding="utf-8", errors="replace"):
        parts = ln.split()
        if len(parts) < 7:
            continue
        try:
            cls = int(float(parts[0]))
        except ValueError:
            continue
        if cls != cls_keep:
            continue
        xy = np.array([float(v) for v in parts[1:]], dtype=np.float32)
        if xy.size % 2:
            xy = xy[:-1]
        pts = xy.reshape(-1, 2) * np.array([w, h], dtype=np.float32)
        cv2.fillPoly(mask, [pts.astype(np.int32)], 255)
    return mask


def emit_pairs(root, out, tag, counter):
    """Images beside an explicit <stem>_mask.png."""
    n = 0
    for p in find_files(root):
        low = p.lower()
        if not low.endswith(IMG_EXT) or "_mask" in os.path.basename(low):
            continue
        stem = os.path.splitext(p)[0]
        mpath = None
        for cand in (stem + "_mask.png", stem + "_mask.jpg", stem + "-mask.png"):
            if os.path.exists(cand):
                mpath = cand
                break
        if mpath is None:
            continue
        img = cv2.imread(p, cv2.IMREAD_COLOR)
        msk = cv2.imread(mpath, cv2.IMREAD_GRAYSCALE)
        if img is None or msk is None:
            continue
        if msk.shape[:2] != img.shape[:2]:
            msk = cv2.resize(msk, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        img, msk = shrink(img, msk)
        msk = ((msk > 127).astype(np.uint8) * 255)
        if msk.sum() == 0:
            continue
        base = f"{tag}_{counter[0]:05d}"
        counter[0] += 1
        cv2.imwrite(os.path.join(out, base + ".jpg"), img)
        cv2.imwrite(os.path.join(out, base + "_mask.png"), msk)
        n += 1
    return n


def emit_yolo(root, out, tag, counter):
    """YOLO segmentation labels (polygons) -> raster masks."""
    cls_keep, yaml_path = crack_class_index(root)
    if yaml_path:
        print(f"  crack class {cls_keep} from {os.path.relpath(yaml_path, root)}")
    n = 0
    for p in find_files(root):
        if not p.lower().endswith(IMG_EXT):
            continue
        parts = os.path.normpath(p).split(os.sep)
        if "images" not in parts:
            continue
        parts = list(parts)
        parts[parts.index("images")] = "labels"
        lp = os.path.splitext(os.sep.join(parts))[0] + ".txt"
        if not os.path.exists(lp):
            continue
        img = cv2.imread(p, cv2.IMREAD_COLOR)
        if img is None:
            continue
        h, w = img.shape[:2]
        msk = yolo_polys_to_mask(lp, w, h, cls_keep)
        if msk.sum() == 0:
            continue
        img, msk = shrink(img, msk)
        base = f"{tag}_{counter[0]:05d}"
        counter[0] += 1
        cv2.imwrite(os.path.join(out, base + ".jpg"), img)
        cv2.imwrite(os.path.join(out, base + "_mask.png"), msk)
        n += 1
    return n


def emit_negatives(root, out, tag, counter, keyword=r"neg|no.?crack|background|intact"):
    """Class-folder dataset: keep the intact folder as empty-label samples."""
    import re
    kw = re.compile(keyword, re.I)
    n = 0
    for p in find_files(root):
        if not p.lower().endswith(IMG_EXT):
            continue
        rel = os.path.relpath(p, root)
        if not kw.search(rel):
            continue
        img = cv2.imread(p, cv2.IMREAD_COLOR)
        if img is None:
            continue
        img, _ = shrink(img, None)
        base = f"{tag}_{counter[0]:05d}"
        counter[0] += 1
        cv2.imwrite(os.path.join(out, base + ".jpg"), img)
        cv2.imwrite(os.path.join(out, base + "_mask.png"),
                    np.zeros(img.shape[:2], np.uint8))
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", nargs="+", default=None,
                    help="extract these archives first (all into one folder, so an "
                         "images zip and its masks zip land side by side)")
    ap.add_argument("--dest", default=None, help="folder to extract --zip into")
    ap.add_argument("--dir", nargs="+", default=None, help="folder(s) to import")
    ap.add_argument("--kinds", nargs="+", default=["pairs", "yolo", "negatives"])
    ap.add_argument("--tag", default="rm")
    ap.add_argument("--out", default="fine_dataset/raw_synth")
    args = ap.parse_args()

    roots = list(args.dir or [])
    if args.zip:
        dest = args.dest or os.path.join(
            "fine_dataset", "real",
            os.path.splitext(os.path.basename(args.zip[0]))[0])
        for z in args.zip:
            extract(z, dest)
        roots.insert(0, dest)
    if not roots:
        raise SystemExit("need --zip or --dir")

    os.makedirs(args.out, exist_ok=True)
    counter = [0]
    total = 0
    for root in roots:
        for kind in args.kinds:
            if kind == "pairs":
                n = emit_pairs(root, args.out, args.tag, counter)
            elif kind == "yolo":
                n = emit_yolo(root, args.out, args.tag, counter)
            elif kind == "negatives":
                n = emit_negatives(root, args.out, args.tag, counter)
            else:
                raise SystemExit(f"unknown kind {kind}")
            print(f"{kind:10s} {n:5d} from {root}")
            total += n

    print(f"total {total} samples -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
