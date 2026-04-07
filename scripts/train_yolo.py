"""Train YOLO model for Balatro entity detection.

Usage:
    python scripts/train_yolo.py                          # auto-detect device
    python scripts/train_yolo.py --device cpu --epochs 50  # CPU with fewer epochs
    python scripts/train_yolo.py --device 0 --epochs 200   # GPU
"""

from __future__ import annotations

import argparse
import os
import shutil

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Balatro YOLO detector")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--model", type=str, default="yolo11n.pt")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--project", type=str, default="vision_data/yolo/runs")
    parser.add_argument("--name", type=str, default="balatro_detector")
    args = parser.parse_args()

    if args.device is None:
        import torch
        device = "0" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    print(f"Device:     {device}")
    print(f"Base model: {args.model}")
    print(f"Epochs:     {args.epochs}")
    print(f"Image size: {args.imgsz}")
    print(f"Batch size: {args.batch}")
    print(f"Patience:   {args.patience}")
    print()

    model = YOLO(args.model)

    results = model.train(
        data="vision_data/yolo/dataset.yaml",
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        patience=args.patience,
        project=args.project,
        name=args.name,

        # Augmentation — tuned for Balatro's consistent visual style
        hsv_h=0.01,
        hsv_s=0.3,
        hsv_v=0.3,
        degrees=0.0,
        translate=0.1,
        scale=0.3,
        flipud=0.0,
        fliplr=0.0,
        mosaic=0.5,
        mixup=0.1,

        # Optimizer
        lr0=0.01,
        lrf=0.01,
        warmup_epochs=5,
        weight_decay=0.0005,

        verbose=True,
        plots=True,
    )

    print("\nTraining complete!")
    best_pt = os.path.join(str(results.save_dir), "weights", "best.pt")
    print(f"Best model at: {best_pt}")

    os.makedirs("models", exist_ok=True)
    dest = "models/balatro_yolo.pt"
    shutil.copy2(best_pt, dest)
    print(f"Copied to: {dest}")


if __name__ == "__main__":
    main()
