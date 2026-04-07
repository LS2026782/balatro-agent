"""Test updated OCR regions against saved screenshots."""
import os
os.environ.setdefault("FLAGS_use_mkldnn", "0")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

import cv2
import numpy as np

os.makedirs("vision_data/debug", exist_ok=True)

from balatro.vision.ocr import BalatroOCR
from balatro.vision.regions import REGIONS, scale_regions, ScreenRegion

ocr = BalatroOCR()
print(f"PaddleOCR: {ocr.is_available}\n")

OCR_KEYS = [
    "score_display", "blind_target", "money_display",
    "hands_remaining", "discards_remaining", "ante_display",
]

def test_on_image(path: str, expected: dict):
    """Test OCR regions on a screenshot."""
    img = cv2.imread(path)
    if img is None:
        print(f"Cannot read {path}")
        return
    h, w = img.shape[:2]
    print(f"=== {os.path.basename(path)} ({w}x{h}) ===")
    print(f"Expected: {expected}\n")

    # Scale regions to match this image's resolution
    if (w, h) != (1920, 1080):
        regions = scale_regions(w, h)
    else:
        regions = REGIONS

    # Draw overlay
    overlay = img.copy()
    colors = {
        "score_display": (0, 255, 255),
        "blind_target": (255, 0, 255),
        "money_display": (0, 255, 0),
        "hands_remaining": (255, 128, 0),
        "discards_remaining": (0, 128, 255),
        "ante_display": (128, 255, 0),
    }

    for key in OCR_KEYS:
        region = regions[key]
        color = colors.get(key, (255, 255, 255))
        cv2.rectangle(
            overlay,
            (region.x, region.y),
            (region.x + region.width, region.y + region.height),
            color, 2,
        )
        cv2.putText(
            overlay, key,
            (region.x, region.y - 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1,
        )

        # Run OCR
        text = ocr.read_text(img, region)
        num = ocr.read_number(img, region)
        exp = expected.get(key, "?")
        match = "OK" if str(num) == str(exp) or (num is None and exp == "?") else "MISS"
        print(f"  {key:25s}  text={text!r:20s}  num={num!r:8s}  expected={exp!r:8s}  [{match}]")

        # Save crop
        crop = img[region.y:region.y+region.height, region.x:region.x+region.width]
        cv2.imwrite(f"vision_data/debug/final_crop_{key}.png", crop)

    # Save overlay
    base = os.path.splitext(os.path.basename(path))[0]
    overlay_path = f"vision_data/debug/ocr_regions_overlay_{base}.png"
    cv2.imwrite(overlay_path, overlay)
    print(f"\n  Overlay: {overlay_path}\n")

# Test on shop screenshot
test_on_image(
    "vision_data/screenshots/balatro_1774794834633.png",
    {"score_display": 0, "blind_target": "?", "money_display": 50,
     "hands_remaining": 4, "discards_remaining": 4, "ante_display": "?"},
)

# Test on another shop screenshot
test_on_image(
    "vision_data/screenshots/balatro_1774794806636.png",
    {"score_display": 0, "blind_target": "?", "money_display": 44,
     "hands_remaining": 4, "discards_remaining": 4, "ante_display": "?"},
)
