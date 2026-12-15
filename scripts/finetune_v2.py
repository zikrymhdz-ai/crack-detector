"""Fine-tune the shipped segmenter on concrete + masonry data.

Starts from crack_fine.pt (transfer learning) rather than yolov8s-seg.pt, so the
concrete behaviour that already works is kept and only nudged:

  * low LR (8e-4) and cosine decay - a fresh schedule at 1e-2 would wipe the
    pretrained masks in the first few epochs;
  * mixed data - ~2.5k public concrete/asphalt cracks plus ~700 real-masonry
    samples, so brick exposure does not come at the cost of concrete recall;
  * hard negatives - uncracked brick/block/tile photos with empty labels, which
    is what teaches "mortar grid is not a crack".

Usage:
    python scripts/finetune_v2.py                 # train
    python scripts/finetune_v2.py --epochs 20

When it finishes, best.pt is reported; copy it to crack_fine.pt only after
scripts/score.py --refresh confirms no regression.
"""
import argparse
import os

from ultralytics import YOLO

DATA = os.path.join("fine_dataset", "data.yaml")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="crack_fine.pt")
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--lr0", type=float, default=0.0008)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--device", default="0")     # GPU 0; "cpu" works but is ~10x slower
    ap.add_argument("--name", default="v2")
    args = ap.parse_args()

    if not os.path.exists(args.data):
        raise SystemExit(f"missing {args.data} - run scripts/build_fine_dataset.py first")
    if not os.path.exists(args.weights):
        raise SystemExit(f"missing starting weights {args.weights}")

    model = YOLO(args.weights)
    model.train(
        data=args.data,
        project=os.path.abspath("runs/finetune"),
        name=args.name,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=0,                # Windows dataloader workers are slower than they save here
        epochs=args.epochs,
        patience=args.patience,
        device=args.device,
        seed=20,
        optimizer="AdamW",
        lr0=args.lr0,
        lrf=0.01,
        warmup_epochs=1.0,
        cos_lr=True,
        close_mosaic=5,
        pretrained=True,
        exist_ok=True,
        plots=False,
        verbose=True,
    )
    print(f"\nDONE -> runs/finetune/{args.name}/weights/best.pt")
    print("Next: python scripts\\score.py --refresh   (compare with the backup)")


if __name__ == "__main__":
    main()
