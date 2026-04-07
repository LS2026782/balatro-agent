"""Validate the exported YOLO dataset before training.

Checks label format, coordinate ranges, image-label pairing, and
generates verification images with drawn bounding boxes.

Usage:
    python scripts/validate_yolo_dataset.py
"""

from __future__ import annotations

import os
import random
from collections import Counter
from pathlib import Path

import cv2
import yaml

CLASS_NAMES = [
    "playing_card", "joker_card", "booster_pack", "voucher",
    "tarot_card", "planet_card", "spectral_card", "ui_button",
]

COLORS = {
    0: (0, 0, 255),     # playing_card: red
    1: (255, 0, 0),     # joker_card: blue
    2: (0, 255, 0),     # booster_pack: green
    3: (128, 0, 128),   # voucher: purple
    4: (0, 165, 255),   # tarot_card: orange
    5: (255, 255, 0),   # planet_card: cyan
    6: (255, 0, 255),   # spectral_card: magenta
    7: (0, 255, 255),   # ui_button: yellow
}

DATASET_DIR = Path("vision_data/yolo")
VERIFICATION_DIR = DATASET_DIR / "verification"


def validate_label_file(label_path: Path) -> tuple[int, list[str]]:
    """Validate a single YOLO label file. Returns (box_count, errors)."""
    errors: list[str] = []
    box_count = 0

    with open(label_path) as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue

            parts = line.split()
            if len(parts) != 5:
                errors.append(
                    f"{label_path.name}:{line_num} — expected 5 values, got {len(parts)}"
                )
                continue

            try:
                cls_idx = int(parts[0])
                coords = [float(p) for p in parts[1:]]
            except ValueError:
                errors.append(f"{label_path.name}:{line_num} — non-numeric values")
                continue

            if cls_idx < 0 or cls_idx > 7:
                errors.append(
                    f"{label_path.name}:{line_num} — class index {cls_idx} out of range 0-7"
                )

            for i, val in enumerate(coords):
                if val < 0.0 or val > 1.0:
                    coord_names = ["x_center", "y_center", "width", "height"]
                    errors.append(
                        f"{label_path.name}:{line_num} — {coord_names[i]}={val:.4f} out of [0,1]"
                    )

            box_count += 1

    return box_count, errors


def draw_boxes(img_path: str, label_path: str, output_path: str) -> None:
    """Draw YOLO bounding boxes on an image for visual verification."""
    img = cv2.imread(img_path)
    if img is None:
        return
    h, w = img.shape[:2]

    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            cls_idx = int(parts[0])
            xc, yc, bw, bh = (float(p) for p in parts[1:])

            x1 = int((xc - bw / 2) * w)
            y1 = int((yc - bh / 2) * h)
            x2 = int((xc + bw / 2) * w)
            y2 = int((yc + bh / 2) * h)

            color = COLORS.get(cls_idx, (255, 255, 255))
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            label_text = CLASS_NAMES[cls_idx] if cls_idx < len(CLASS_NAMES) else str(cls_idx)
            cv2.putText(
                img, label_text, (x1, max(y1 - 5, 12)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1,
            )

    cv2.imwrite(output_path, img)


def main() -> None:
    yaml_path = DATASET_DIR / "dataset.yaml"
    if not yaml_path.exists():
        print(f"ERROR: {yaml_path} not found")
        return

    with open(yaml_path) as f:
        cfg = yaml.safe_load(f)

    print(f"Dataset path: {cfg.get('path')}")
    print(f"Classes ({cfg.get('nc')}): {list(cfg.get('names', {}).values())}")
    print()

    total_images = 0
    total_labels = 0
    total_boxes = 0
    all_errors: list[str] = []
    class_counter: Counter[int] = Counter()
    boxes_per_image: list[int] = []
    all_pairs: list[tuple[str, str]] = []

    for split in ("train", "val"):
        img_dir = DATASET_DIR / split / "images"
        lbl_dir = DATASET_DIR / split / "labels"

        if not img_dir.exists() or not lbl_dir.exists():
            print(f"WARNING: {split} directories missing")
            continue

        images = sorted(img_dir.glob("*.png"))
        labels = sorted(lbl_dir.glob("*.txt"))
        img_stems = {p.stem for p in images}
        lbl_stems = {p.stem for p in labels}

        missing_labels = img_stems - lbl_stems
        missing_images = lbl_stems - img_stems

        if missing_labels:
            all_errors.append(f"{split}: {len(missing_labels)} images without labels")
        if missing_images:
            all_errors.append(f"{split}: {len(missing_images)} labels without images")

        split_boxes = 0
        for lbl_path in labels:
            box_count, errors = validate_label_file(lbl_path)
            split_boxes += box_count
            all_errors.extend(errors)

            with open(lbl_path) as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) == 5:
                        class_counter[int(parts[0])] += 1

            img_path = img_dir / f"{lbl_path.stem}.png"
            if img_path.exists():
                all_pairs.append((str(img_path), str(lbl_path)))
                boxes_per_image.append(box_count)

        total_images += len(images)
        total_labels += len(labels)
        total_boxes += split_boxes

        print(f"  {split}: {len(images)} images, {len(labels)} labels, {split_boxes} boxes")

    print()
    print("=" * 55)
    print("VALIDATION SUMMARY")
    print("=" * 55)
    print(f"  Total images: {total_images}")
    print(f"  Total labels: {total_labels}")
    print(f"  Total boxes:  {total_boxes}")
    if boxes_per_image:
        avg = sum(boxes_per_image) / len(boxes_per_image)
        print(f"  Avg boxes/image: {avg:.1f}")
        print(f"  Min/Max boxes: {min(boxes_per_image)} / {max(boxes_per_image)}")
    print()
    print("  Per-class distribution:")
    for idx in range(8):
        name = CLASS_NAMES[idx]
        count = class_counter.get(idx, 0)
        print(f"    [{idx}] {name}: {count}")
    print()

    if all_errors:
        print(f"  ERRORS FOUND: {len(all_errors)}")
        for err in all_errors[:20]:
            print(f"    - {err}")
        if len(all_errors) > 20:
            print(f"    ... and {len(all_errors) - 20} more")
    else:
        print("  No errors found — dataset is clean.")

    # Generate verification images
    VERIFICATION_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)
    samples = rng.sample(all_pairs, min(5, len(all_pairs)))

    print(f"\n  Generating {len(samples)} verification images...")
    for i, (img_p, lbl_p) in enumerate(samples):
        out_path = str(VERIFICATION_DIR / f"verify_{i + 1}.png")
        draw_boxes(img_p, lbl_p, out_path)
        print(f"    Saved {out_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()
