"""Fetch the crack segmentation weights during a cloud build.

`crack_fine.pt` is ~23 MB and is not committed to git (see .gitignore), so the
deployed copy has to pull it during the build. The weights are published as a
GitHub release asset on this repository.

    MODEL_URL   direct download URL. Defaults to the release asset below.
    MODEL_OUT   output file name. Defaults to crack_fine.pt.

Idempotent: does nothing when the file already exists and looks complete. Exits
non-zero when it cannot fetch the weights, so the deploy fails loudly instead of
quietly shipping an Edge-Only server that flags no cracks.
"""

import os
import sys
import urllib.request

DEFAULT_URL = (
    "https://github.com/zikrymhdz-ai/crack-detector/releases/download/"
    "weights/crack_fine.pt"
)
# Sanity floor only. The shipped checkpoint is ~23 MB, but older or
# cut-down variants are smaller, so keep this well below the real size and
# rely on Content-Length below to catch a truncated transfer.
MIN_BYTES = 8 * 1024 * 1024


def human(n):
    return f"{n / (1024 * 1024):.1f} MB"


def main():
    out = os.environ.get("MODEL_OUT", "crack_fine.pt").strip() or "crack_fine.pt"
    url = (os.environ.get("MODEL_URL") or DEFAULT_URL).strip()

    if os.path.exists(out):
        size = os.path.getsize(out)
        if size >= MIN_BYTES:
            print(f"[model] {out} already present ({human(size)}) - skipping")
            return 0
        print(f"[model] {out} looks truncated ({human(size)}) - re-downloading")

    print(f"[model] downloading {url}")
    tmp = out + ".part"
    total = 0
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "crackscan-build"})
        with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as fh:
            total = int(resp.headers.get("Content-Length") or 0)
            done = 0
            while True:
                chunk = resp.read(1024 * 512)
                if not chunk:
                    break
                fh.write(chunk)
                done += len(chunk)
                if total:
                    pct = 100.0 * done / total
                    print(f"\r[model]   {human(done)} / {human(total)}  {pct:5.1f}%",
                          end="", flush=True)
            print()
    except Exception as e:
        print(f"[model] download failed: {e}")
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except Exception:
            pass
        return 1

    size = os.path.getsize(tmp)
    if total and size != total:
        print(f"[model] incomplete download ({human(size)} of {human(total)}) - aborting")
        try:
            os.remove(tmp)
        except Exception:
            pass
        return 1
    if size < MIN_BYTES:
        print(f"[model] downloaded file is too small ({human(size)}) - aborting")
        os.remove(tmp)
        return 1

    os.replace(tmp, out)
    print(f"[model] saved {out} ({human(size)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
