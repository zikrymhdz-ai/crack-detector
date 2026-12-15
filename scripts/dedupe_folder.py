"""Deduplicate a photo folder by content hash and write an index listing.

Commons returns the same file under several titles, and two fetch runs use
different name prefixes, so the same wall can appear as both bw_0012_x.jpg and
br_0040_y.jpg. Training on duplicates leaks identical pixels across the
train/val split, so collapse them first.

Usage: python scripts/dedupe_folder.py --src fine_dataset/raw_brick --list brick_index.txt
"""
import argparse
import hashlib
import os
import sys

IMG = (".jpg", ".jpeg", ".png", ".webp")


def digest(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--list", default="index.txt")
    ap.add_argument("--keep", default="", help="comma-separated indices to KEEP; others are deleted")
    args = ap.parse_args()

    files = sorted(p for p in os.listdir(args.src) if p.lower().endswith(IMG))
    seen, unique, dropped = {}, [], []
    for name in files:
        p = os.path.join(args.src, name)
        try:
            d = digest(p)
        except Exception:
            continue
        if d in seen:
            dropped.append(name)
            continue
        seen[d] = name
        unique.append(name)

    for name in dropped:
        try:
            os.remove(os.path.join(args.src, name))
        except Exception:
            pass

    with open(args.list, "w", encoding="utf-8") as fh:
        for i, name in enumerate(unique):
            fh.write(f"{i}\t{name}\n")

    print(f"{len(files)} files -> {len(unique)} unique, {len(dropped)} duplicates removed")
    print(f"index -> {args.list}")

    if args.keep:
        keep = {int(x) for x in args.keep.split(",") if x.strip() != ""}
        removed = 0
        for i, name in enumerate(unique):
            if i in keep:
                continue
            try:
                os.remove(os.path.join(args.src, name))
                removed += 1
            except Exception:
                pass
        print(f"kept {len(keep & set(range(len(unique))))}, deleted {removed}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
