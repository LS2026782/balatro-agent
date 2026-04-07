"""Export Label Studio annotations to YOLO format for training.

Retrieves only tasks with completed annotations, converts bounding boxes
from Label Studio percentage format to YOLO normalized format, and
organizes into train/val splits.

Usage:
    python scripts/export_yolo_dataset.py
"""

from __future__ import annotations

import os
import random
import shutil
import sys
from pathlib import Path

from PIL import Image
from tqdm import tqdm

from balatro.vision.api_client import LabelStudioClient

SCREENSHOTS_DIR = Path("vision_data/screenshots")
OUTPUT_DIR = "vision_data/yolo"

CLASS_NAMES = [
    "playing_card",     # 0
    "joker_card",       # 1
    "booster_pack",     # 2
    "voucher",          # 3
    "tarot_card",       # 4
    "planet_card",      # 5
    "spectral_card",    # 6
    "ui_button",        # 7
]

CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}


# -------------------------------------------------------------------
# Conversion
# -------------------------------------------------------------------

def convert_annotation_to_yolo(annotation: dict) -> list[str]:
    """Convert a Label Studio annotation to YOLO format lines."""
    results = annotation.get("result", [])
    yolo_lines: list[str] = []

    for result in results:
        if result.get("type") != "rectanglelabels":
            continue

        value = result.get("value", {})
        labels = value.get("rectanglelabels", [])
        if not labels:
            continue

        label = labels[0]
        class_idx = CLASS_TO_IDX.get(label)
        if class_idx is None:
            continue

        x_pct = value.get("x", 0)
        y_pct = value.get("y", 0)
        w_pct = value.get("width", 0)
        h_pct = value.get("height", 0)

        x_center = (x_pct + w_pct / 2) / 100.0
        y_center = (y_pct + h_pct / 2) / 100.0
        width = w_pct / 100.0
        height = h_pct / 100.0

        x_center = max(0.0, min(1.0, x_center))
        y_center = max(0.0, min(1.0, y_center))
        width = max(0.001, min(1.0, width))
        height = max(0.001, min(1.0, height))

        yolo_lines.append(
            f"{class_idx} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"
        )

    return yolo_lines


# -------------------------------------------------------------------
# Image sourcing — copy from local screenshots dir
# -------------------------------------------------------------------

def copy_task_image(
    task: dict, dest_path: str, client: LabelStudioClient,
) -> bool:
    """Copy the screenshot for a task to the destination path."""
    image_url = task.get("data", {}).get("image", "")
    if not image_url:
        return False

    filename = os.path.basename(
        image_url.split("?")[-1] if "?" in image_url else image_url
    )

    local_path = SCREENSHOTS_DIR / filename
    if local_path.exists():
        shutil.copy2(str(local_path), dest_path)
        return True

    headers = client.api_headers()
    base = client._cfg.url
    if image_url.startswith("/"):
        url = f"{base}{image_url}"
    elif image_url.startswith("http"):
        url = image_url
    else:
        url = f"{base}/{image_url}"

    r = client.session.get(url, headers=headers, stream=True)
    if r.status_code == 200:
        with open(dest_path, "wb") as f:
            for chunk in r.iter_content(8192):
                f.write(chunk)
        return True
    return False


# -------------------------------------------------------------------
# Split
# -------------------------------------------------------------------

def split_ids(
    task_ids: list[int], train_ratio: float = 0.8, seed: int = 42,
) -> tuple[list[int], list[int]]:
    """Split task IDs into train and val sets deterministically."""
    rng = random.Random(seed)
    shuffled = task_ids.copy()
    rng.shuffle(shuffled)
    split_idx = int(len(shuffled) * train_ratio)
    return shuffled[:split_idx], shuffled[split_idx:]


# -------------------------------------------------------------------
# dataset.yaml
# -------------------------------------------------------------------

def create_dataset_yaml(output_dir: str) -> str:
    abs_path = os.path.abspath(output_dir).replace("\\", "/")
    yaml_content = f"""# Balatro Entity Detection Dataset
path: {abs_path}
train: train/images
val: val/images

names:
  0: playing_card
  1: joker_card
  2: booster_pack
  3: voucher
  4: tarot_card
  5: planet_card
  6: spectral_card
  7: ui_button

nc: 8
"""
    yaml_path = os.path.join(output_dir, "dataset.yaml")
    with open(yaml_path, "w") as f:
        f.write(yaml_content)
    return yaml_path


# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------

def main() -> None:
    print("Connecting to Label Studio...")
    client = LabelStudioClient()
    print()

    print("Retrieving annotated tasks...")
    tasks = client.get_annotated_tasks()
    print(f"Found {len(tasks)} annotated tasks")

    if not tasks:
        print("ERROR: No annotated tasks found.")
        sys.exit(1)

    for split in ("train", "val"):
        os.makedirs(os.path.join(OUTPUT_DIR, split, "images"), exist_ok=True)
        os.makedirs(os.path.join(OUTPUT_DIR, split, "labels"), exist_ok=True)

    task_ids = [t["id"] for t in tasks]
    train_ids, val_ids = split_ids(task_ids)
    train_set = set(train_ids)
    print(f"Split: {len(train_ids)} train, {len(val_ids)} val\n")

    class_counts = {name: 0 for name in CLASS_NAMES}
    total_boxes = 0
    success = 0
    failed = 0

    for task in tqdm(tasks, desc="Exporting"):
        task_id = task["id"]
        split = "train" if task_id in train_set else "val"
        img_name = f"{task_id:05d}.png"

        img_path = os.path.join(OUTPUT_DIR, split, "images", img_name)
        if not copy_task_image(task, img_path, client):
            failed += 1
            continue

        annotation = task["annotations"][-1]
        yolo_lines = convert_annotation_to_yolo(annotation)

        for line in yolo_lines:
            cls_idx = int(line.split()[0])
            class_counts[CLASS_NAMES[cls_idx]] += 1
        total_boxes += len(yolo_lines)

        label_path = os.path.join(OUTPUT_DIR, split, "labels", f"{task_id:05d}.txt")
        with open(label_path, "w") as f:
            f.write("\n".join(yolo_lines))

        success += 1

    yaml_path = create_dataset_yaml(OUTPUT_DIR)

    train_imgs = len(os.listdir(os.path.join(OUTPUT_DIR, "train", "images")))
    train_lbls = len(os.listdir(os.path.join(OUTPUT_DIR, "train", "labels")))
    val_imgs = len(os.listdir(os.path.join(OUTPUT_DIR, "val", "images")))
    val_lbls = len(os.listdir(os.path.join(OUTPUT_DIR, "val", "labels")))

    print()
    print("=" * 55)
    print("EXPORT COMPLETE")
    print("=" * 55)
    print(f"  Tasks exported: {success}  (failed: {failed})")
    print(f"  Train: {train_imgs} images, {train_lbls} labels")
    print(f"  Val:   {val_imgs} images, {val_lbls} labels")
    print(f"  Total bounding boxes: {total_boxes}")
    print(f"  Dataset config: {yaml_path}")
    print()
    print("  Class distribution:")
    for name, count in sorted(
        class_counts.items(), key=lambda x: x[1], reverse=True
    ):
        print(f"    {name}: {count}")
    print()
    print("  File verification:")
    print(f"    Train: {train_imgs} imgs / {train_lbls} lbls  "
          f"{'OK' if train_imgs == train_lbls else 'MISMATCH!'}")
    print(f"    Val:   {val_imgs} imgs / {val_lbls} lbls  "
          f"{'OK' if val_imgs == val_lbls else 'MISMATCH!'}")


if __name__ == "__main__":
    main()
