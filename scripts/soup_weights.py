"""Blend two checkpoints of the SAME architecture (model soup).

Why: a fine-tune that reduces false positives also tends to flatten the
sensitivity the detector relies on - measured directly as raw mask pixels
dropping to zero on images the shipped weights detect. Averaging the fine-tune
with the original keeps part of the original's response, so the mortar
suppression can be dialled in with one number instead of a whole retrain.

    w = (1 - alpha) * original + alpha * finetuned

alpha=0 is the original, alpha=1 is the fine-tune, 0.5 is halfway. BatchNorm
running statistics and convolution weights are both averaged, which is the
standard recipe (they stay in the same basin because the fine-tune started from
the original weights).

Usage:
    python scripts/soup_weights.py --a crack_fine.pt --b runs/finetune/v3/weights/best.pt \
        --alpha 0.5 --out weights/soup_v3_a50.pt
"""
import argparse
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_ckpt(path):
    """Return (checkpoint_dict_or_None, module).

    Ultralytics stores either {'model': module, 'ema': module} or a mixture
    where one of the two is None, so resolve the module the same way the
    loader does (ema first, then model) and keep the dict itself for saving.
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        return None, ckpt
    for key in ("ema", "model"):
        mod = ckpt.get(key)
        if mod is not None and hasattr(mod, "state_dict"):
            return ckpt, mod
    raise SystemExit(f"{path}: no module under 'model'/'ema'")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="crack_fine.pt")
    ap.add_argument("--b", required=True)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if not 0.0 <= args.alpha <= 1.0:
        raise SystemExit("--alpha must be within [0, 1]")

    ck_a, ma = load_ckpt(args.a)
    _, mb = load_ckpt(args.b)
    sa, sb = ma.float().state_dict(), mb.float().state_dict()

    missing = [k for k in sa if k not in sb]
    if missing:
        raise SystemExit(f"checkpoints differ; {len(missing)} keys only in {args.a}: {missing[:3]}")

    a = args.alpha
    merged, skipped = {}, []
    for k, va in sa.items():
        vb = sb[k]
        if va.shape != vb.shape:
            raise SystemExit(f"shape mismatch on {k}: {tuple(va.shape)} vs {tuple(vb.shape)}")
        if va.is_floating_point():
            merged[k] = va.mul(1.0 - a).add(vb.float(), alpha=a)
        else:
            # Integer buffers (e.g. counters) cannot be interpolated; keep the
            # original unless alpha is a full swap.
            merged[k] = vb.clone() if a >= 0.5 else va.clone()
            skipped.append(k)

    if any(torch.isnan(v).any() for v in merged.values() if v.is_floating_point()):
        raise SystemExit("merge produced NaN - the two checkpoints are not compatible")

    ma.load_state_dict(merged, strict=True)
    ma.float()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    if ck_a is not None:
        # Keep the original checkpoint layout (names, args, version) so the
        # Ultralytics loader sees exactly the file it expects; only the weights
        # change. Optimizer/scaler belong to a training state we no longer have.
        out_ckpt = dict(ck_a)
        out_ckpt.pop("optimizer", None)
        out_ckpt.pop("scaler", None)
        out_ckpt["model"] = ma
        out_ckpt["ema"] = ma
        torch.save(out_ckpt, args.out)
    else:
        torch.save({"model": ma}, args.out)
    print(f"wrote {args.out}  (alpha={a}, {len(merged)} tensors"
          f"{', %d int buffers kept whole' % len(skipped) if skipped else ''})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
