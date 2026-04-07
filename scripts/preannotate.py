"""Pre-annotate Balatro screenshots and push results to Label Studio.

Combines three detection strategies:
  A) AIRI pre-trained YOLO models (entities + UI)
  B) Heuristic region-based detection for known UI layout
  C) OpenCV edge detection for card-shaped rectangles

Usage:
    python scripts/preannotate.py
"""

from __future__ import annotations

import glob
import os
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm
from ultralytics import YOLO

from balatro.vision.api_client import LabelStudioClient, LabelStudioConfig
from balatro.vision.vision_utils import scale_coords

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

SCREENSHOT_DIR = Path("vision_data/screenshots")
ENTITIES_MODEL_PATH = Path(
    "vision_data/airi_models/games-balatro-2024-yolo-entities-detection/model.pt"
)
UI_MODEL_PATH = Path(
    "vision_data/airi_models/games-balatro-2024-yolo-ui-detection/model.pt"
)

REF_W = 1920
REF_H = 1020

# ---------------------------------------------------------------------------
# AIRI -> our class mapping
# ---------------------------------------------------------------------------

ENTITIES_CLASS_MAPPING: dict[str, str | None] = {
    "card_description": None,
    "card_pack": "booster_pack",
    "joker_card": "joker_card",
    "planet_card": "planet_card",
    "poker_card_back": "playing_card",
    "poker_card_description": None,
    "poker_card_front": "playing_card",
    "poker_card_stack": "playing_card",
    "spectral_card": "spectral_card",
    "tarot_card": "tarot_card",
}

UI_CLASS_MAPPING: dict[str, str | None] = {
    "button_back": "ui_button",
    "button_card_pack_skip": "ui_button",
    "button_cash_out": "ui_button",
    "button_discard": "ui_button",
    "button_level_select": "ui_button",
    "button_level_skip": "ui_button",
    "button_main_menu": "ui_button",
    "button_main_menu_play": "ui_button",
    "button_new_run": "ui_button",
    "button_new_run_play": "ui_button",
    "button_options": "ui_button",
    "button_play": "ui_button",
    "button_purchase": "ui_button",
    "button_run_info": "ui_button",
    "button_sell": "ui_button",
    "button_sort_hand_rank": "ui_button",
    "button_sort_hand_suits": "ui_button",
    "button_store_next_round": "ui_button",
    "button_store_reroll": "ui_button",
    "button_use": "ui_button",
    "ui_card_value": None,
    "ui_data_cash": None,
    "ui_data_discards_left": None,
    "ui_data_hands_left": None,
    "ui_round_ante_current": None,
    "ui_round_ante_left": None,
    "ui_round_round_current": None,
    "ui_round_round_left": None,
    "ui_score_chips": None,
    "ui_score_current": None,
    "ui_score_mult": None,
    "ui_score_round_score": None,
    "ui_score_target_score": None,
}

# ---------------------------------------------------------------------------
# Heuristic constants — calibrated from AIRI detections at 1920x1020
# ---------------------------------------------------------------------------

HAND_Y_REF = 355
HAND_H_REF = 240
HAND_CARD_W_REF = 185
HAND_START_X_REF = 507
HAND_SPACING_REF = 130

JOKER_Y_REF = 48
JOKER_H_REF = 230
JOKER_CARD_W_REF = 170
JOKER_START_X_REF = 520
JOKER_SPACING_REF = 170

BUTTON_COORDS_REF: list[tuple[int, int, int, int]] = [
    (582, 393, 810, 519),
    (582, 528, 810, 662),
]


# ===================================================================
# Strategy A — AIRI YOLO model detection
# ===================================================================

def detect_with_airi(
    image_path: str,
    model: YOLO,
    class_mapping: dict[str, str | None],
) -> list[dict]:
    """Run an AIRI YOLO model and map detections to our label set."""
    results = model(image_path, conf=0.25, verbose=False)
    detections: list[dict] = []

    for result in results:
        for box in result.boxes:
            cls_id = int(box.cls[0])
            cls_name = result.names[cls_id]
            confidence = float(box.conf[0])

            our_class = class_mapping.get(cls_name)
            if our_class is None:
                continue

            x1, y1, x2, y2 = box.xyxy[0].tolist()
            detections.append({
                "class": our_class,
                "confidence": confidence,
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "source": "airi_model",
            })

    return detections


# ===================================================================
# Strategy B — Heuristic region detection
# ===================================================================

def detect_with_heuristics(
    img_width: int,
    img_height: int,
) -> list[dict]:
    """Generate bounding boxes from known Balatro UI layout."""
    detections: list[dict] = []
    sx, sy = scale_coords(REF_W, REF_H, img_width, img_height)

    hand_y = int(HAND_Y_REF * sy)
    hand_h = int(HAND_H_REF * sy)
    card_w = int(HAND_CARD_W_REF * sx)
    hand_start = int(HAND_START_X_REF * sx)
    hand_spacing = int(HAND_SPACING_REF * sx)

    for i in range(8):
        x1 = hand_start + i * hand_spacing
        detections.append({
            "class": "playing_card",
            "confidence": 0.5,
            "x1": x1, "y1": hand_y,
            "x2": x1 + card_w, "y2": hand_y + hand_h,
            "source": "heuristic",
        })

    joker_y = int(JOKER_Y_REF * sy)
    joker_h = int(JOKER_H_REF * sy)
    joker_w = int(JOKER_CARD_W_REF * sx)
    joker_start = int(JOKER_START_X_REF * sx)
    joker_spacing = int(JOKER_SPACING_REF * sx)

    for i in range(5):
        x1 = joker_start + i * joker_spacing
        detections.append({
            "class": "joker_card",
            "confidence": 0.4,
            "x1": x1, "y1": joker_y,
            "x2": x1 + joker_w, "y2": joker_y + joker_h,
            "source": "heuristic",
        })

    for bx1, by1, bx2, by2 in BUTTON_COORDS_REF:
        detections.append({
            "class": "ui_button",
            "confidence": 0.4,
            "x1": int(bx1 * sx), "y1": int(by1 * sy),
            "x2": int(bx2 * sx), "y2": int(by2 * sy),
            "source": "heuristic",
        })

    return detections


# ===================================================================
# Strategy C — Edge detection for card-shaped rectangles
# ===================================================================

def detect_cards_with_edges(
    image_path: str,
    region: tuple[int, int, int, int],
    target_class: str = "playing_card",
) -> list[dict]:
    """Use contour detection to find card-shaped rectangles in a region."""
    img = cv2.imread(image_path)
    if img is None:
        return []

    rx, ry, rw, rh = region
    h_img, w_img = img.shape[:2]
    rx = max(0, min(rx, w_img))
    ry = max(0, min(ry, h_img))
    rw = min(rw, w_img - rx)
    rh = min(rh, h_img - ry)
    if rw <= 0 or rh <= 0:
        return []

    cropped = img[ry : ry + rh, rx : rx + rw]
    gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)

    contours, _ = cv2.findContours(
        edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    detections: list[dict] = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        aspect_ratio = w / h if h > 0 else 0
        area = w * h

        if 0.5 < aspect_ratio < 1.0 and area > 3000:
            detections.append({
                "class": target_class,
                "confidence": 0.35,
                "x1": rx + x,
                "y1": ry + y,
                "x2": rx + x + w,
                "y2": ry + y + h,
                "source": "edge_detection",
            })

    return detections


# ===================================================================
# Merging — IoU-based non-maximum suppression
# ===================================================================

def compute_iou(a: dict, b: dict) -> float:
    """Compute Intersection over Union between two bounding boxes."""
    x1 = max(a["x1"], b["x1"])
    y1 = max(a["y1"], b["y1"])
    x2 = min(a["x2"], b["x2"])
    y2 = min(a["y2"], b["y2"])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (a["x2"] - a["x1"]) * (a["y2"] - a["y1"])
    area_b = (b["x2"] - b["x1"]) * (b["y2"] - b["y1"])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def merge_detections(
    all_detections: list[dict],
    iou_threshold: float = 0.5,
) -> list[dict]:
    """Merge overlapping detections, keeping highest-confidence per entity."""
    if not all_detections:
        return []

    sorted_dets = sorted(
        all_detections, key=lambda d: d["confidence"], reverse=True
    )
    kept: list[dict] = []

    for det in sorted_dets:
        is_duplicate = False
        for kept_det in kept:
            if (
                det["class"] == kept_det["class"]
                and compute_iou(det, kept_det) > iou_threshold
            ):
                is_duplicate = True
                break
        if not is_duplicate:
            kept.append(det)

    return kept


# ===================================================================
# Label Studio format conversion
# ===================================================================

def detection_to_label_studio(
    det: dict, img_width: int, img_height: int
) -> dict:
    """Convert a detection dict to Label Studio prediction result format."""
    x_pct = (det["x1"] / img_width) * 100
    y_pct = (det["y1"] / img_height) * 100
    w_pct = ((det["x2"] - det["x1"]) / img_width) * 100
    h_pct = ((det["y2"] - det["y1"]) / img_height) * 100

    x_pct = max(0.0, min(100.0, x_pct))
    y_pct = max(0.0, min(100.0, y_pct))
    w_pct = max(0.0, min(100.0 - x_pct, w_pct))
    h_pct = max(0.0, min(100.0 - y_pct, h_pct))

    return {
        "from_name": "label",
        "to_name": "image",
        "type": "rectanglelabels",
        "value": {
            "x": round(x_pct, 4),
            "y": round(y_pct, 4),
            "width": round(w_pct, 4),
            "height": round(h_pct, 4),
            "rotation": 0,
            "rectanglelabels": [det["class"]],
        },
        "score": round(det["confidence"], 4),
    }


# ===================================================================
# Main pipeline
# ===================================================================

def load_models() -> tuple[YOLO | None, YOLO | None]:
    """Load the AIRI YOLO models, returning None for any that fail."""
    entities_model = None
    ui_model = None

    if ENTITIES_MODEL_PATH.exists():
        try:
            entities_model = YOLO(str(ENTITIES_MODEL_PATH))
            print(f"Loaded entities model: {len(entities_model.names)} classes")
        except Exception as e:
            print(f"WARNING: Could not load entities model: {e}")

    if UI_MODEL_PATH.exists():
        try:
            ui_model = YOLO(str(UI_MODEL_PATH))
            print(f"Loaded UI model: {len(ui_model.names)} classes")
        except Exception as e:
            print(f"WARNING: Could not load UI model: {e}")

    return entities_model, ui_model


def process_image(
    img_path: str,
    img_width: int,
    img_height: int,
    entities_model: YOLO | None,
    ui_model: YOLO | None,
) -> list[dict]:
    """Run all three strategies on a single image and merge results."""
    all_detections: list[dict] = []

    if entities_model is not None:
        all_detections.extend(
            detect_with_airi(img_path, entities_model, ENTITIES_CLASS_MAPPING)
        )
    if ui_model is not None:
        all_detections.extend(
            detect_with_airi(img_path, ui_model, UI_CLASS_MAPPING)
        )

    all_detections.extend(detect_with_heuristics(img_width, img_height))

    sx, sy = scale_coords(REF_W, REF_H, img_width, img_height)

    hand_region = (
        int(400 * sx),
        int(600 * sy),
        int(1300 * sx),
        int(350 * sy),
    )
    all_detections.extend(
        detect_cards_with_edges(img_path, hand_region, "playing_card")
    )

    joker_region = (
        int(400 * sx),
        int(30 * sy),
        int(1100 * sx),
        int(280 * sy),
    )
    all_detections.extend(
        detect_cards_with_edges(img_path, joker_region, "joker_card")
    )

    return merge_detections(all_detections, iou_threshold=0.5)


def main() -> None:
    """Run the full pre-annotation pipeline."""
    skip_existing = "--skip-existing" in sys.argv

    print("=" * 60)
    print("BALATRO PRE-ANNOTATION PIPELINE")
    print("=" * 60)
    print()

    entities_model, ui_model = load_models()
    if entities_model is None and ui_model is None:
        print("WARNING: No AIRI models loaded — using heuristics + edges only")
    print()

    client = LabelStudioClient()
    print()

    tasks = client.get_all_tasks()
    print(f"Found {len(tasks)} tasks in Label Studio project {client._cfg.project_id}")

    filename_to_task: dict[str, int] = {}
    tasks_with_predictions: set[int] = set()
    for task in tasks:
        image_url = task.get("data", {}).get("image", "")
        filename = os.path.basename(image_url)
        filename_to_task[filename] = task["id"]
        if task.get("predictions"):
            tasks_with_predictions.add(task["id"])

    if skip_existing and tasks_with_predictions:
        print(f"Skipping {len(tasks_with_predictions)} tasks with existing predictions")

    screenshots = sorted(glob.glob(str(SCREENSHOT_DIR / "*.png")))
    print(f"Found {len(screenshots)} screenshots on disk")
    print()

    predictions_by_task: dict[int, list[dict]] = {}
    class_counter: Counter = Counter()
    source_counter: Counter = Counter()
    total_boxes = 0
    skipped = 0

    for img_path in tqdm(screenshots, desc="Pre-annotating"):
        filename = os.path.basename(img_path)
        task_id = filename_to_task.get(filename)
        if task_id is None:
            skipped += 1
            continue
        if skip_existing and task_id in tasks_with_predictions:
            skipped += 1
            continue

        with Image.open(img_path) as img:
            img_width, img_height = img.size

        merged = process_image(
            img_path, img_width, img_height, entities_model, ui_model
        )

        ls_results = [
            detection_to_label_studio(det, img_width, img_height)
            for det in merged
        ]

        if ls_results:
            predictions_by_task[task_id] = ls_results
            total_boxes += len(ls_results)
            for det in merged:
                class_counter[det["class"]] += 1
                source_counter[det["source"]] += 1

    print()
    print("=" * 60)
    print("PRE-ANNOTATION STATISTICS")
    print("=" * 60)
    print(f"  Tasks with predictions: {len(predictions_by_task)}")
    print(f"  Tasks skipped (no match): {skipped}")
    print(f"  Total boxes: {total_boxes}")
    if predictions_by_task:
        avg = total_boxes / len(predictions_by_task)
        print(f"  Avg boxes per image: {avg:.1f}")
    print()
    print("  By class:")
    for cls, count in class_counter.most_common():
        print(f"    {cls}: {count}")
    print()
    print("  By source:")
    for src, count in source_counter.most_common():
        print(f"    {src}: {count}")
    print()

    print("Pushing predictions to Label Studio...")
    ok, errors = client.push_predictions(predictions_by_task)
    print(f"\nPushed predictions: {ok} ok, {errors} errors")

    if client.enable_show_predictions():
        print("Enabled 'show predictions to annotators' in project settings")

    print()
    pid = client._cfg.project_id
    print(f"Done! Open http://localhost:8080/projects/{pid}/ to review annotations.")


if __name__ == "__main__":
    main()
