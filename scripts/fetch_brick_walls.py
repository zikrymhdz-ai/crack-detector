"""Fetch free-licence background photos from Wikimedia Commons.

Two jobs in the fine-tune, both as HARD NEGATIVES (empty label):

  --profile brick   real brick / block / tile / masonry walls with mortar
                    joints and no crack. This is the content the model confuses
                    with cracks, so every one of these is an explicit
                    "mortar grid alone is not a crack" example.
  --profile scene   indoor rooms, people and cluttered interiors. The measured
                    false positives in eval_set.json are all of this kind, not
                    walls, so the model needs generic "not a crack" scenes too.

Brick photos are reused by synth_on_photos.py as backgrounds for synthetic
cracks, so the model also sees a crack crossing a mortar joint.

Commons files are freely licensed (CC / public domain) and need no API key.
Downloads are 1280 px thumbnails, plenty for 640 px training.

Usage:
    python scripts/fetch_brick_walls.py --profile brick --limit 140
    python scripts/fetch_brick_walls.py --profile scene --limit 120
"""
import argparse
import os
import re
import sys
import time

import requests

API = "https://commons.wikimedia.org/w/api.php"
UA = "CrackScan-dataset-builder/1.0 (model training; local research)"
DELAY = 0.55                 # Wikimedia asks for a polite rate; 429s cost more time

PROFILES = {
    "brick": {
        "categories": ["Category:Brick walls", "Category:Brickwork",
                       "Category:Masonry", "Category:Roof tiles"],
        "keywords": r"brick|brickwork|masonry|mortar|wall|tile|roof|block|stone",
    },
    "scene": {
        "categories": ["Category:Interiors", "Category:Living rooms",
                       "Category:People in rooms", "Category:Indoor scenes"],
        "keywords": None,
    },
}


def safe(text):
    """Windows consoles are cp1252; Commons titles are not."""
    return str(text).encode("ascii", "replace").decode("ascii")


def api_get(params, tries=4):
    p = dict(params)
    p.update({"format": "json", "formatversion": "2"})
    for attempt in range(tries):
        try:
            r = requests.get(API, params=p, headers={"User-Agent": UA}, timeout=45)
            if r.status_code == 429:
                time.sleep(3.0 * (attempt + 1))
                continue
            r.raise_for_status()
            return r.json()
        except Exception as e:
            print(f"  ! api {safe(e)[:80]}")
            time.sleep(2.0 * (attempt + 1))
    return {}


def category_files(cat, want):
    pages, cont = [], {}
    while len(pages) < want:
        params = {
            "action": "query",
            "generator": "categorymembers",
            "gcmtitle": cat,
            "gcmtype": "file",
            "gcmlimit": "100",
            "prop": "imageinfo",
            "iiprop": "url|size|mime",
            "iiurlwidth": "1280",
        }
        params.update(cont)
        data = api_get(params)
        if not data:
            break
        pages.extend((data.get("query") or {}).get("pages") or [])
        cont = data.get("continue") or {}
        if not cont:
            break
        time.sleep(DELAY)
    return pages


def download(url, dest, tries=3):
    for attempt in range(tries):
        try:
            r = requests.get(url, headers={"User-Agent": UA}, timeout=90)
            if r.status_code == 429:
                time.sleep(4.0 * (attempt + 1))
                continue
            r.raise_for_status()
            if len(r.content) < 25000:
                return False
            with open(dest, "wb") as fh:
                fh.write(r.content)
            return True
        except Exception as e:
            print(f"  ! dl {safe(e)[:70]}")
            time.sleep(2.0 * (attempt + 1))
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=sorted(PROFILES), default="brick")
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=140)
    ap.add_argument("--per-category", type=int, default=110)
    args = ap.parse_args()

    prof = PROFILES[args.profile]
    out = args.out or os.path.join("fine_dataset", f"raw_{args.profile}")
    os.makedirs(out, exist_ok=True)
    kw = re.compile(prof["keywords"], re.I) if prof["keywords"] else None

    saved = skipped = 0
    seen = set()

    for cat in prof["categories"]:
        if saved >= args.limit:
            break
        print(f"[{args.profile}] {cat}")
        for pg in category_files(cat, args.per_category):
            if saved >= args.limit:
                break
            title = pg.get("title") or ""
            if kw and not kw.search(title):
                skipped += 1
                continue
            info = (pg.get("imageinfo") or [{}])[0]
            url = info.get("thumburl") or info.get("url")
            mime = info.get("mime") or ""
            if not url or "image/" not in mime or (info.get("width") or 0) < 600:
                skipped += 1
                continue
            key = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")[-58:]
            if key in seen:
                continue
            seen.add(key)
            ext = ".png" if "png" in mime else ".jpg"
            dest = os.path.join(out, f"{args.profile[:2]}_{saved:04d}_{key}{ext}")
            if os.path.exists(dest) and os.path.getsize(dest) > 25000:
                saved += 1
                continue
            if download(url, dest):
                saved += 1
                if saved % 20 == 0:
                    print(f"  saved {saved}")
            else:
                skipped += 1
            time.sleep(DELAY)

    print(f"[{args.profile}] done: {saved} saved, {skipped} skipped -> {out}")
    with open(os.path.join(out, "SOURCES.txt"), "w", encoding="utf-8") as fh:
        fh.write(
            f"Profile: {args.profile}\n"
            "Source: Wikimedia Commons (https://commons.wikimedia.org) via the\n"
            "MediaWiki API. Files are freely licensed (CC-BY / CC-BY-SA / CC0 / PD)\n"
            "per their individual file pages. Fetched for model fine-tuning as\n"
            "background-only (no-crack) examples.\n"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
